import importlib.util
import json
import struct
import unittest

import httpx

from qdivzero_trainer import TrainingClient


@unittest.skipUnless(importlib.util.find_spec("tinker"), "install the llm extra")
class LLMTest(unittest.TestCase):
    def test_masked_sft_and_group_update(self):
        from tinker.proto import tinker_public_pb2 as pb

        batches, updates = [], []

        def handle(request):
            op = request.url.path.split("/")[-1]
            if op == "forward_backward":
                batch = pb.ForwardBackwardRequest.FromString(request.content)
                batches.append(batch)
                return httpx.Response(200, json={"request_id": op})
            data = json.loads(request.content)
            if op == "create_session":
                return httpx.Response(200, json={"session_id": "s"})
            if op == "create_model":
                self.assertEqual(data["lora_config"]["rank"], 8)
                self.assertFalse(data["lora_config"]["train_unembed"])
            if op == "optim_step":
                updates.append(data["seq_id"])
            if op == "retrieve_future":
                if data["request_id"] == "forward_backward":
                    out = pb.ForwardBackwardOutput()
                    for row in batches[-1].data:
                        n = row.loss_fn_inputs["target_tokens"].shape[0]
                        field = out.loss_fn_outputs.add(num_datums=1).fields["logprobs"]
                        field.dtype = pb.DTYPE_FLOAT32
                        field.data = struct.pack(f"<{n}f", *([-3.0] * (n - 1) + [-1.0]))
                        field.offsets = struct.pack("<2q", 0, n * 4)
                    return httpx.Response(200, content=out.SerializeToString())
                return httpx.Response(200, json={"model_id": "m"})
            return httpx.Response(200, json={"request_id": op})

        with TrainingClient(
            "https://gateway.test", "key", "llm", transport=httpx.MockTransport(handle)
        ) as model:
            model.open_model(task="llm")
            result = model.train_step([[10, 11, 12]], [[13, 14]], learning_rate=1e-4)
            self.assertEqual(result["loss"], 2.0)
            sft = batches[0].data[0].loss_fn_inputs
            self.assertEqual(struct.unpack("<4q", sft["target_tokens"].dense), (11, 12, 13, 14))
            self.assertEqual(struct.unpack("<4f", sft["weights"].dense), (0, 0, 1, 1))
            scores = model.score([[10, 11]] * 2, [[12], [13]])
            self.assertEqual(scores, [[-1.0], [-1.0]])
            self.assertEqual(updates, [2])
            self.assertEqual(batches[1].data[0].loss_fn_inputs["weights"].dense, bytes(8))
            model.train_step(
                [[10, 11]] * 2,
                [[12], [13]],
                logprobs=scores,
                advantages=[[1.0], [-1.0]],
                learning_rate=1e-5,
            )
            self.assertEqual(batches[-1].loss_fn, "ppo")
            rl = batches[-1].data[1].loss_fn_inputs
            self.assertEqual(struct.unpack("<2f", rl["advantages"].dense), (0, -1))
            self.assertEqual(struct.unpack("<2f", rl["logprobs"].dense), (0, -1))
            self.assertEqual(updates, [2, 5])
