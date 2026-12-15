"""Python client for QDivZero Trainer."""

import hashlib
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
        deadline = time.monotonic() + self._timeout
        while time.monotonic() < deadline:
            self._heartbeat()
            response = self._http.post("retrieve_future", json={"request_id": request_id})
            if response.status_code != 408:
                return response.raise_for_status().json()
        raise TimeoutError(f"request {request_id} may still be running")

    def replace_layer(self, name: str, *, type: str, num_classes: int | None = None,
                      out_features: int | None = None, pooling: str = "last_token",
                      freeze_backbone: bool = True):
        """Create a fresh supervised model and wait for its optimizer to be ready."""
        replacement = dict(name=name, type=type, num_classes=num_classes, out_features=out_features,
                           pooling=pooling, freeze_backbone=freeze_backbone)
        return self._create("replace_layer", replacement=replacement)

    def open_model(self):
        """Open the deployed causal LM without reinitializing any layers."""
        return self._create("create_model", model_role="supervised", lora_config={"rank": 0})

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
        if self.model_id is None:
            raise RuntimeError("call open_model or replace_layer first")
        self._sequence += 1
        return self._submit(operation, model_id=self.model_id, seq_id=self._sequence, **payload)

    def train_step(self, tokens: list[list[int]], labels: list[int | float], *, learning_rate: float = 1e-3):
        """Run one optimizer step and return mean loss and pre-update predictions."""
        batch = dict(tokens=tokens, labels=labels, learning_rate=learning_rate)
        return self._model_request("layer_step", batch=batch)

    def transform_layer(self, name: str, *, dtype: str, mode: str = "ptq"):
        """Enable weight-only QAT or permanently finalize training for packed PTQ."""
        if self.model_id is None:
            self.open_model()
        return self._model_request("transform_layer", transform=dict(name=name, dtype=dtype, mode=mode))

    def predict(self, tokens: list[list[int]]) -> list[int | float]:
        """Return one class index or regression value per unpadded sequence."""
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

    def load(self, checkpoint_id: str) -> None:
        """Restore into a freshly opened model with the same architecture."""
        if self._sequence:
            raise RuntimeError("load must be the first operation on a fresh model")
        checkpoint_id = str(UUID(checkpoint_id))
        result = self._model_request("restore_checkpoint", checkpoint_id=checkpoint_id)
        if result.get("checkpoint_id") != checkpoint_id or result.get("type") != "load_weights":
            raise ValueError("unexpected checkpoint restore result")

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
