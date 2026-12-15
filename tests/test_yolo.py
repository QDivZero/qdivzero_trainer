import json
import unittest
from uuid import uuid4

import httpx

from qdivzero_trainer import TrainingClient

try:
    from tinker.proto import tinker_public_pb2 as pb
except ImportError:
    pb = None


@unittest.skipIf(pb is None, "install the yolo extra")
class YoloTest(unittest.TestCase):
    def test_detector_step_and_save(self):
        for names in (None, ["pallet", "carton"]):
            with self.subTest(names=names):
                self.run_detector(names)

    def run_detector(self, names):
        model_id, checkpoint = str(uuid4()), str(uuid4())
        sequences = []

        def handle(request):
            self.assertEqual(request.headers["Authorization"], "Bearer key")
            op = request.url.path.split("/")[-1]
            if op == "forward_backward":
                self.assertEqual(request.headers["Content-Type"], "application/x-protobuf")
                batch = pb.ForwardBackwardRequest.FromString(request.content)
                self.assertEqual(batch.model_id, model_id)
                self.assertEqual(batch.loss_fn, "yolo_detection")
                sequences.append(batch.seq_id)
                self.assertEqual(len(batch.data), 1)
                ids = batch.data[0].loss_fn_inputs["class_ids"].dense
                self.assertEqual(int.from_bytes(ids, "little"), 1 if names else 0)
                return httpx.Response(200, json={"request_id": op})
            data = json.loads(request.content)
            if op == "create_session":
                return httpx.Response(200, json={"session_id": "session"})
            if op == "create_model":
                self.assertEqual(data["lora_config"]["train_mlp"], not names)
                if names:
                    self.assertEqual(json.loads(data["user_metadata"]["yolo_new_classes"]), names)
            if op == "get_info":
                return httpx.Response(
                    200,
                    json={
                        "model_data": {
                            "arch": "YOLOForObjectDetection",
                            "class_names": ["person"] + (names or []),
                        }
                    },
                )
            if op == "retrieve_future":
                if data["request_id"] == "forward_backward":
                    out = pb.ForwardBackwardOutput(metrics={"loss:mean": 0.25})
                    return httpx.Response(
                        200,
                        content=out.SerializeToString(),
                        headers={"Content-Type": "application/x-protobuf"},
                    )
                return httpx.Response(
                    200,
                    json={
                        "create_model": {"model_id": model_id},
                        "optim_step": {"metrics": {}},
                        "save_weights": {"path": f"tinker://{model_id}/weights/{checkpoint}"},
                    }[data["request_id"]],
                )
            if op in ("optim_step", "save_weights"):
                sequences.append(data["seq_id"])
            return httpx.Response(200, json={"request_id": op})

        with TrainingClient(
            "https://api.example", "key", "detector", transport=httpx.MockTransport(handle)
        ) as model:
            model.open_model(task="yolo", new_classes=names)
            with self.assertRaises(ValueError):
                model.train_step(images=[b"\xff\xd8\xff"], labels=[[(99, 0.5, 0.5, 0.2, 0.2)]])
            result = model.train_step(images=[b"\xff\xd8\xff"], labels=[[(0, 0.5, 0.5, 0.2, 0.2)]])
            self.assertEqual(result["loss"], 0.25)
            self.assertEqual(model.save("epoch-1").id, checkpoint)
            self.assertEqual(sequences, [1, 2, 3])
