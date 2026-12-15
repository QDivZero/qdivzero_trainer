"""Python client for QDivZero Trainer."""

import time

import httpx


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
        session = self._post("create_session", tags=["replace_layer"], sdk_version="qdivzero-trainer-0.1.0")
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
