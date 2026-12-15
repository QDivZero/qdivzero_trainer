import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from uuid import uuid4

import httpx

from qdivzero_trainer import TrainingClient


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.model = str(uuid4())
        self.checkpoint = str(uuid4())
        self.path = f"tinker://{self.model}/weights/{self.checkpoint}"
        self.calls = []
        self.archive = b"checkpoint"

    def handle(self, request):
        if request.url.host == "storage.example":
            self.assertNotIn("authorization", request.headers)
            self.assertNotIn("cookie", request.headers)
            return httpx.Response(200, content=self.archive)
        self.assertEqual(request.headers["Authorization"], "Bearer key")
        route = request.url.path.removeprefix("/api/v1/")
        body = json.loads(request.content or b"{}")
        self.calls.append((route, body))
        if route == "create_session":
            self.assertTrue(request.headers["X-Idempotency-Key"])
            result = {"session_id": "session"}
        elif route == "retrieve_future":
            result = {
                "create_model": {"model_id": self.model},
                "save_weights": {"path": self.path},
                "restore_checkpoint": {"type": "load_weights", "checkpoint_id": self.checkpoint},
            }[body["request_id"]]
        elif route == f"checkpoints/{self.checkpoint}/archive":
            result = {"id": self.checkpoint, "size_bytes": 10, "sha256": hashlib.sha256(b"checkpoint").hexdigest(),
                      "url": "https://storage.example/file?sig=secret"}
        else:
            result = {"request_id": route}
        return httpx.Response(200, json=result)

    def connect(self):
        return TrainingClient("https://api.qdiv0.com", "key", "trainer", transport=httpx.MockTransport(self.handle))

    def test_save_restore_and_download(self):
        with self.connect() as model:
            model.open_model()
            cp = model.save("my-ptq")
            self.assertEqual(cp.id, self.checkpoint)
            self.assertEqual(cp.path, self.path)
            self.assertEqual(self.calls[1][1]["model_seq_id"], 0)
            self.assertEqual(self.calls[3], ("save_weights", {"model_id": self.model, "path": "my-ptq", "seq_id": 1}))
            with self.assertRaises(RuntimeError):
                model.load(cp.id)
        with self.connect() as model, tempfile.TemporaryDirectory() as directory:
            model.open_model()
            model.load(cp.id)
            self.assertEqual(self.calls[-2], ("restore_checkpoint", {
                "model_id": self.model, "checkpoint_id": cp.id, "seq_id": 1}))
            self.assertEqual(model.download(cp.id, directory).read_bytes(), self.archive)

    def test_corrupt_download_does_not_replace_existing_file(self):
        with self.connect() as model, tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / f"{self.checkpoint}.tar"
            path.write_bytes(b"keep")
            for archive in (b"short", b"0123456789", b"too many bytes"):
                self.archive = archive
                with self.assertRaises(ValueError):
                    model.download(self.checkpoint, directory)
                self.assertEqual(path.read_bytes(), b"keep")
                self.assertEqual(list(path.parent.iterdir()), [path])

    def test_save_with_streamed_copy(self):
        with self.connect() as model, tempfile.TemporaryDirectory() as directory:
            cp = model.open_model().save("step-1", download_to=directory)
            self.assertEqual(cp.local_path.read_bytes(), self.archive)
            self.assertEqual(list(model.stream(cp.id, chunk_size=4)), [b"chec", b"kpoi", b"nt"])
            self.assertEqual(sum(route == "save_weights" for route, _ in self.calls), 1)
