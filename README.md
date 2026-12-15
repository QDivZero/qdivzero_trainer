# QDivZero Trainer

Python client for QDivZero Trainer. Train a classifier, regressor or YOLO
detector, replace a projection, or quantize a text model after training. The model
and optimizer run on the trainer. The client needs Python 3.10+ and HTTPX.

```sh
pip install qdivzero-trainer
```

## Train a classifier

For the managed gateway use `https://api.qdiv0.com` (without `/api/v1`),
your QDivZero account API key and the **training name** from the console.
For a direct trainer tunnel use its local URL, dedicated bearer token and
deployed model ID instead. Managed checkpoints require the gateway.
Set `QDIVZERO_TRAINER_URL`,
`QDIVZERO_TRAINER_TOKEN` and `QDIVZERO_BASE_MODEL` in your environment.
The examples assume a causal LM with an `lm_head` projection.

```python
import os
from qdivzero_trainer import TrainingClient

def connect():
    return TrainingClient(
        base_url=os.environ["QDIVZERO_TRAINER_URL"],
        token=os.environ["QDIVZERO_TRAINER_TOKEN"],
        base_model=os.environ["QDIVZERO_BASE_MODEL"],
    )

# Use the deployed model's tokenizer to produce unpadded sequences.
tokens = [[1, 42, 17], [1, 15]]
with connect() as model:
    model.replace_layer("lm_head", type="classification", num_classes=3)
    print(model.train_step(tokens, labels=[2, 0], learning_rate=0.001))
    print(model.predict(tokens))
```

`train_step` returns the mean loss and predictions before the update.
The trainer accepts up to 128 sequences and 8192 tokens per step. Send
one zero-based class index per sequence, or one numeric target for regression.

## Fine-tuning from a dataset

See [example setup and dataset formats](examples/README.md) for dependencies,
trainer selection and labels. Run one script per fresh managed session
from the repository root.

| Task | Dataset | Run |
| --- | --- | --- |
| [LLM instruction tuning (LoRA SFT)](examples/llm_sft.py) | [Prompt/response JSONL](examples/instructions.jsonl) | `python examples/llm_sft.py` |
| [LLM reinforcement learning (GRPO)](examples/llm_grpo.py) | Generated arithmetic problems | `python examples/llm_grpo.py` |
| [News classification](examples/ag_news.py) | Hugging Face AG News | `python examples/ag_news.py` |
| [Score regression](examples/regression.py) | [Local CSV](examples/scores.csv) | `python examples/regression.py` |
| [YOLO detection](examples/yolo_coco8.py) | COCO8 | `python examples/yolo_coco8.py coco8` |
| [YOLO custom classes](examples/yolo_warehouse.py) | Pallet and carton labels | `python examples/yolo_warehouse.py warehouse` |

### Fine-tune a causal LLM

Use Python 3.11+, `python -m pip install -e '.[llm]'` and a managed
`Qwen/Qwen3-0.6B` trainer. The LLM examples keep the language modeling
head and train LoRA adapters. The classification and regression examples
instead replace the output head.

```python
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", revision="c1899de289a04d12100db370d81485cdf75e47ca")
prompt = tokenizer.apply_chat_template(
    [{"role": "user", "content": "What is 3 + 4?"}],
    tokenize=False, add_generation_prompt=True, enable_thinking=False,
)
with connect() as model:
    model.open_model(task="llm", rank=8)
    result = model.train_step(
        tokens=[tokenizer.encode(prompt, add_special_tokens=False)],
        labels=[tokenizer.encode("7", add_special_tokens=False) + [tokenizer.eos_token_id]],
        learning_rate=1e-4,
    )
    print(result["loss"])
    model.save("math-sft", download_to="./checkpoints")
```

For RL, [the GRPO example](examples/llm_grpo.py) samples groups of eight
one-token answers using `model.score()`, checks each answer and updates
the policy with group-relative advantages. See [training details and
limitations](examples/README.md#llm-fine-tuning-with-lora).

### YOLO

YOLO uses the same client with the optional `yolo` extra (Python 3.11+).
Install it with `python -m pip install -e '.[yolo]'` and point `connect()`
at a managed detector. For custom classes, local IDs start at zero:

```python
with connect() as model:
    model.open_model(task="yolo", new_classes=["pallet", "carton"])
    result = model.train_step(
        images=["warehouse/images/train/scene.jpg"],
        labels=[[(0, 0.30, 0.60, 0.40, 0.50), (1, 0.75, 0.35, 0.20, 0.25)]],
        learning_rate=1e-4,
    )
    print(result["loss"])
    saved = model.save("warehouse-1", download_to="./checkpoints")
    print(saved.id, saved.local_path)
```

Omit `new_classes` for original class IDs. Each image accepts a path or
JPEG/PNG bytes and a list of `(class_id, center_x, center_y, width, height)`
annotations with normalized coordinates. `predict` and `transform_layer`
currently require a text model.

### Load YOLO weights or resume a run

Use a **fresh managed YOLO trainer** with checkpoint storage enabled.
`QDIVZERO_BASE_MODEL` is still the trainer name. Choose one source per
session, before training or saving:

```python
with connect() as model:
    model.load("./best.pt")
    # Alternatives to the line above:
    # model.open_model(task="yolo", model="Ultralytics/YOLO26n")
    # model.open_model(task="yolo", model="SPatel02/pothole-detection-yolo11", filename="best.pt")
    # model.load(checkpoint.id)               # new optimizer
    # model.load(checkpoint.id, resume=True)  # restore optimizer and adapters
    result = model.train_step(images=images, labels=labels, learning_rate=1e-4)
    print(result["loss"])
    saved = model.save("next-step", download_to="./checkpoints")
```

Use the bundled option on a trainer deployed with YOLO26n. For other public
Hugging Face repositories, the gateway pins a revision; specify `filename`
if there are multiple detection files. The client downloads the selected
file to temporary storage and uploads it like a local `.pt` (512 MiB maximum).
The trainer checks its SHA-256 before loading. See the [complete script](examples/yolo_load.py).

Managed checkpoints require a matching trainer model, revision and file.
Weights-only loading starts from the merged `yolo.pt` with the detector's
full class IDs. To add new classes, call `open_model(task="yolo",
new_classes=[...])` before loading weights. `resume=True` requires a managed
checkpoint with training state and restores the original class mapping.
Older exports and local files support weights only. Resume does not restore
your dataset position; choose the next batch in your own training loop.

## Layer replacement

Choose one operation per fresh trainer before training:

- `model.open_model()` preserves the original weights and trains on next-token
  indices. Without a replacement, the whole model is trainable.
- `model.replace_layer("lm_head", type="regression", pooling="mean")` uses a
  single output and mean squared error. `pooling` defaults to `"last_token"`.
- `model.replace_layer("model.layers.0.mlp.down_proj", type="linear", out_features=4096)`
  replaces a linear layer. Internal projections must preserve the original
  output width; adapt the example to your model.

Replacement freezes the backbone by default. Pass `freeze_backbone=False`
to train it as well. Use one client sequentially per dedicated trainer.
Closing the context closes the HTTP connection, not the deployment.

## Quantization

On a fresh trainer, reuse `connect()` and `tokens` from the first example:

```python
with connect() as model:
    model.replace_layer("lm_head", type="classification", num_classes=3)
    model.transform_layer("lm_head", dtype="int8", mode="qat")
    model.train_step(tokens, labels=[2, 0])
    report = model.transform_layer("lm_head", dtype="int8", mode="ptq")
    print(report["original_bytes"], report["stored_bytes"])
    print(model.predict(tokens))
```

QAT simulates weight quantization while retaining trainable weights.
**PTQ ends training for the session** and packs the selected weights for
inference. You can still pack other layers. Calling `transform_layer` first
opens the original model automatically. For example, on a fresh endpoint:

```python
with connect() as model:
    print(model.transform_layer("model.layers.*.mlp", dtype="nvfp4"))
```

Supported weight formats: `int8`, `fp8` (alias `fp8_e4m3`), `fp8_e5m2`,
`nvfp4` (input width divisible by 16), and `bitnet` (ternary weights, input
width divisible by four). Reported bytes cover the selected projections,
including scales and biases. They do not measure peak GPU memory or latency.

## Managed checkpoints (0.2.0)

Use the gateway with checkpoint storage enabled. Each save needs a fresh
name in the session. Save before PTQ to resume training, or after PTQ to
preserve the packed inference model.

```python
with connect() as model:
    model.replace_layer("lm_head", type="classification", num_classes=3)
    model.train_step(tokens, [2, 0])
    model.transform_layer("lm_head", dtype="int8")
    checkpoint = model.save("int8-final", download_to="./models")
    print(checkpoint.id, checkpoint.local_path)
```

Omit `download_to` for remote storage only. The optional local copy streams
after the remote object and manifest are confirmed. If that copy fails,
`CheckpointDownloadError.checkpoint` keeps the saved ID. After releasing
the GPU, downloads still work with the same account:

```python
with connect() as client:
    archive = client.download(checkpoint.id, "./models")
    # Or consume one block at a time; exhaust the iterator for verification.
    for block in client.stream(checkpoint.id):
        print(len(block))
```

`download` atomically replaces `<id>.tar` after size and SHA-256 verification.
These are native checkpoints (up to 4 GiB), not standalone model exports.
Restore on a **fresh** managed session with matching model revision and
layer settings, before prediction, transformation or training:

```python
with connect() as model:
    model.replace_layer("lm_head", type="classification", num_classes=3)
    model.load(checkpoint.id)
    print(model.predict(tokens))
```

## Errors and development

HTTP errors raise `httpx.HTTPStatusError`. The client waits up to 900 seconds
by default for each queued operation. A `TimeoutError` does not cancel the
remote operation; check its status before repeating a training step.

```sh
python -m pip install -e .
python -m unittest discover -s tests -v
```

Licensed under [Apache-2.0](LICENSE).
