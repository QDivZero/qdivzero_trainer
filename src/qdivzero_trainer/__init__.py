"""Python client for QDivZero Trainer."""

import hashlib
import json
import math
import tempfile
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID, uuid4

import httpx


@dataclass(frozen=True)
class Checkpoint:
    id: str
    path: str
    local_path: Path | None = None


class CheckpointDownloadError(RuntimeError):
    """The remote save succeeded; download can be retried without saving again."""

    def __init__(self, checkpoint: Checkpoint):
        self.checkpoint = checkpoint
        super().__init__(f"Checkpoint {checkpoint.id} saved remotely; local download failed")


class TrainingClient:
    """One sequential training session per dedicated trainer."""

    def __init__(self, base_url: str, token: str, base_model: str, *, transport=None, timeout: float = 900):
        self._http = httpx.Client(
            base_url=base_url.rstrip("/") + "/api/v1/",
            headers={"Authorization": f"Bearer {token}"},
            transport=transport, timeout=30, trust_env=False,
        )
        self.base_model = base_model
        self.model_id = None
        self._timeout = timeout
        self._sequence = 0
        self._session = None
        self._heartbeat_at = 0.0
        self._detector = None
        self._llm = None
        self._load_failed = False
        self._source_selected = False

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        self._http.close()

    def _post(self, operation, **payload):
        return self._http.post(operation, json=payload).raise_for_status().json()

    def _heartbeat(self):
        if time.monotonic() >= self._heartbeat_at:
            self._post("session_heartbeat", session_id=self._session)
            self._heartbeat_at = time.monotonic() + 60

    def _submit(self, operation, **payload):
        self._heartbeat()
        request_id = self._post(operation, **payload)["request_id"]
        return self._wait(request_id).json()

    def _wait(self, request_id):
        deadline = time.monotonic() + self._timeout
        while time.monotonic() < deadline:
            self._heartbeat()
            response = self._http.post("retrieve_future", json={"request_id": request_id})
            if response.status_code != 408:
                return response.raise_for_status()
        raise TimeoutError(f"request {request_id} may still be running")

    def replace_layer(self, name: str, *, type: str, num_classes: int | None = None,
                      out_features: int | None = None, pooling: str = "last_token",
                      freeze_backbone: bool = True):
        """Create a fresh supervised model and wait for its optimizer to be ready."""
        replacement = {
            "name": name, "type": type, "num_classes": num_classes, "out_features": out_features,
            "pooling": pooling, "freeze_backbone": freeze_backbone,
        }
        return self._create("replace_layer", replacement=replacement)

    def open_model(self, *, task: str = "text", new_classes: list[str] | None = None,
                   model: str | None = None, filename: str | None = None, rank: int | None = None):
        """Open the deployed model. YOLO labels index new_classes when supplied."""
        if self.model_id is not None:
            raise RuntimeError("this client already has a model")
        if filename is not None and not model:
            raise ValueError("filename requires a Hugging Face model")
        if task == "llm":
            from . import _llm

            rank = 8 if rank is None else rank
            if type(rank) is not int or not 1 <= rank <= 32 or new_classes is not None or model is not None:
                raise ValueError("LLM training requires a deployed trainer and LoRA rank 1–32")
            self._create("create_model", lora_config={"rank": rank, "train_mlp": True,
                                                      "train_attn": True, "train_unembed": False})
            self._llm = _llm
            return self
        if rank is not None:
            raise ValueError("rank requires task='llm'")
        if task == "yolo":
            from ._yolo import Detector, download_hf

            detector = Detector(new_classes)
            if model is not None:
                source = self._post("resolve_yolo", model=model, filename=filename or "")
                if not source.get("bundled"):
                    with tempfile.TemporaryDirectory() as folder:
                        path = Path(folder) / "model.pt"
                        download_hf(self._http, source, path)
                        self._open_detector(detector)
                        self.load(path)
                    return self
            info = self._open_detector(detector)
            if model is not None and info.get("model_name") != source["model"]:
                self._load_failed = True
                raise ValueError("select a trainer deployed with the bundled YOLO model")
            self._source_selected = model is not None
            return self
        if task != "text" or new_classes is not None or model is not None:
            raise ValueError("use task='text', 'llm' or 'yolo' (optionally with new_classes)")
        return self._create("create_model", model_role="supervised", lora_config={"rank": 0})

    def _open_detector(self, detector):
        train_base = not detector.names
        metadata = {"yolo_new_classes": json.dumps(detector.names)} if detector.names else {}
        self._create("create_model", user_metadata=metadata, lora_config={
            "rank": 8, "train_mlp": train_base, "train_attn": train_base, "train_unembed": train_base,
        })
        self._detector = detector
        self._load_failed = True
        info = self._post("get_info", model_id=self.model_id)["model_data"]
        detector.bind(info)
        self._load_failed = False
        return info

    def _create(self, operation, **payload):
        if self.model_id is not None:
            raise RuntimeError("this client already has a model")
        session = self._http.post(
            "create_session", headers={"X-Idempotency-Key": str(uuid4())},
            json={"tags": ["replace_layer"], "sdk_version": "qdivzero-trainer-0.2.0"},
        ).raise_for_status().json()
        if operation == "create_model":
            payload["model_seq_id"] = 0
        self._session = session["session_id"]
        self._heartbeat_at = time.monotonic() + 60
        result = self._submit(operation, session_id=self._session, base_model=self.base_model, **payload)
        self.model_id = result["model_id"]
        return self

    def _model_request(self, operation, **payload):
        if self._load_failed:
            raise RuntimeError("model load failed; start a fresh session")
        if self.model_id is None:
            raise RuntimeError("call open_model or replace_layer first")
        self._sequence += 1
        return self._submit(operation, model_id=self.model_id, seq_id=self._sequence, **payload)

    def _forward_backward(self, body):
        self._heartbeat()
        self._sequence += 1
        request = self._http.post("forward_backward", content=body,
                                  headers={"Content-Type": "application/x-protobuf"})
        return self._wait(request.raise_for_status().json()["request_id"]).content

    def score(self, tokens: list[list[int]], labels: list[list[int]]) -> list[list[float]]:
        """Return log probabilities per completion token without an optimizer step."""
        if self._llm is None:
            raise RuntimeError("score requires open_model(task='llm')")
        return self._llm.run(self, tokens, labels, score_only=True)

    def train_step(self, tokens: list[list[int]] | None = None,
                   labels: list[int | float] | list[list[int]] | list[list[tuple[int, float, float, float, float]]] | None = None, *,
                   images: list[bytes | str | Path] | None = None, learning_rate: float = 1e-3,
                   logprobs: list[list[float]] | None = None, advantages: list[list[float]] | None = None):
        """LLM labels are completion tokens. Pass old logprobs and advantages together for PPO."""
        if self._llm is not None:
            if images is not None or not math.isfinite(learning_rate) or learning_rate <= 0:
                raise ValueError("LLM training requires text and a positive finite learning rate")
            return self._llm.run(self, tokens, labels, learning_rate=learning_rate,
                                 logprobs=logprobs, advantages=advantages)
        if logprobs is not None or advantages is not None:
            raise ValueError("policy updates require task='llm'")
        if self._detector is not None:
            if self._load_failed:
                raise RuntimeError("model load failed; start a fresh session")
            if tokens is not None or not images or not labels:
                raise ValueError("YOLO requires images and labels")
            if not math.isfinite(learning_rate) or learning_rate <= 0:
                raise ValueError("learning_rate must be positive and finite")
            body = self._detector.encode(self.model_id, self._sequence + 1, images, labels)
            loss = self._detector.loss(self._forward_backward(body))
            self._model_request("optim_step", adam_params={"learning_rate": learning_rate})
            return {"loss": loss}
        if images is not None or tokens is None or labels is None:
            raise ValueError("text training requires tokens and labels")
        batch = {"tokens": tokens, "labels": labels, "learning_rate": learning_rate}
        return self._model_request("layer_step", batch=batch)

    def transform_layer(self, name: str, *, dtype: str, mode: str = "ptq"):
        """Enable weight-only QAT or permanently finalize training for packed PTQ."""
        if self._detector is not None or self._llm is not None:
            raise RuntimeError("transform_layer requires a supervised text model")
        if self.model_id is None:
            self.open_model()
        return self._model_request("transform_layer", transform={"name": name, "dtype": dtype, "mode": mode})

    def predict(self, tokens: list[list[int]]) -> list[int | float]:
        """Return one class index or regression value per unpadded sequence."""
        if self._detector is not None or self._llm is not None:
            raise RuntimeError("predict requires a supervised text model")
        return self._model_request("layer_predict", tokens=tokens)["predictions"]

    def save(self, name: str, *, download_to: str | Path | None = None) -> Checkpoint:
        """Wait for durable storage and optionally stream a verified local copy."""
        path = self._model_request("save_weights", path=name)["path"]
        prefix = f"tinker://{self.model_id}/weights/"
        if not path.startswith(prefix):
            raise ValueError("unexpected checkpoint owner")
        checkpoint = Checkpoint(str(UUID(path[len(prefix):])), path)
        if download_to is None:
            return checkpoint
        try:
            local_path = self.download(checkpoint.id, download_to)
        except Exception as exc:
            raise CheckpointDownloadError(checkpoint) from exc
        return Checkpoint(checkpoint.id, path, local_path)

    def load(self, checkpoint_id: str | Path, *, resume: bool = False) -> None:
        """Load managed state or a local YOLO .pt. Set resume for YOLO optimizer state."""
        if self._llm is not None:
            raise RuntimeError("LoRA LLM checkpoints support saving and downloading only")
        if self._sequence or self._source_selected or self._load_failed:
            raise RuntimeError("load must be the first operation on a fresh model")
        path = Path(checkpoint_id) if str(checkpoint_id).lower().endswith(".pt") else None
        if path is not None:
            if resume:
                raise ValueError("resume requires a managed YOLO training checkpoint")
            if not 0 < path.stat().st_size <= 512 << 20:
                raise ValueError("expected a non-empty .pt file up to 512 MiB")
        else:
            checkpoint_id = str(UUID(str(checkpoint_id)))
            if self.model_id is None:
                meta = self._http.get(f"checkpoints/{checkpoint_id}/archive").raise_for_status().json()
                if meta.get("id") != checkpoint_id or not meta.get("yolo"):
                    raise RuntimeError("open the matching text model before loading its checkpoint")
        if self.model_id is None:
            self.open_model(task="yolo")
        if self._detector is None and (path is not None or resume):
            raise ValueError("local weights and resume=True require a YOLO detector")
        options = {}
        try:
            if self._detector is not None:
                options["yolo_mode"] = "resume" if resume else "weights"
                if path is not None:
                    from ._yolo import upload_weights

                    checkpoint_id = upload_weights(self, path)
                    options["yolo_mode"] = "import"
            result = self._model_request("restore_checkpoint", checkpoint_id=checkpoint_id, **options)
            if result.get("checkpoint_id") != checkpoint_id or result.get("type") != "load_weights":
                raise ValueError("unexpected checkpoint restore result")
            if self._detector is not None:
                info = self._post("get_info", model_id=self.model_id)["model_data"]
                if resume and info.get("yolo_new_classes"):
                    if self._detector.names and self._detector.names != info["yolo_new_classes"]:
                        raise ValueError("restored class layout differs from requested classes")
                    self._detector.names = info["yolo_new_classes"]
                self._detector.bind(info)
        except Exception:
            self._load_failed = True
            raise

    def stream(self, checkpoint_id: str, *, chunk_size: int = 1024 * 1024) -> Iterator[bytes]:
        """Yield archive bytes. Integrity is confirmed only when iteration finishes."""
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        checkpoint_id = str(UUID(checkpoint_id))
        meta = self._http.get(f"checkpoints/{checkpoint_id}/archive").raise_for_status().json()
        if meta["id"] != checkpoint_id or meta["size_bytes"] <= 0:
            raise ValueError("invalid checkpoint metadata")
        # A standalone request bypasses all client headers, credentials and cookies.
        request = httpx.Request("GET", meta["url"], headers={"Accept-Encoding": "identity"})
        if request.url.scheme != "https" and not (
            request.url.scheme == "http" and request.url.host in {"localhost", "127.0.0.1", "::1"}
        ):
            raise ValueError("insecure checkpoint URL")
        response = self._http.send(request, stream=True, auth=None, follow_redirects=False)
        try:
            if response.status_code != 200:
                raise ValueError(f"checkpoint storage returned HTTP {response.status_code}")
            digest = hashlib.sha256()
            size = 0
            for chunk in response.iter_bytes(chunk_size):
                size += len(chunk)
                if size > meta["size_bytes"]:
                    raise ValueError("checkpoint exceeds expected size")
                digest.update(chunk)
                yield chunk
            if size != meta["size_bytes"] or digest.hexdigest() != meta["sha256"]:
                raise ValueError("checkpoint size or SHA-256 mismatch")
        finally:
            response.close()

    def download(self, checkpoint_id: str, directory: str | Path) -> Path:
        """Atomically write a verified archive without loading it into memory."""
        checkpoint_id = str(UUID(checkpoint_id))
        destination = Path(directory) / f"{checkpoint_id}.tar"
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=destination.parent) as stage:
            archive = Path(stage) / "state.tar"
            with archive.open("wb") as file:
                for chunk in self.stream(checkpoint_id):
                    file.write(chunk)
            archive.replace(destination)
        return destination
