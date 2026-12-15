# QDivZero Trainer

Python client for a dedicated QDivZero Trainer endpoint. Train a classifier or
regressor, replace a projection, or quantize a model after training. The model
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

These are supervised **head-only** examples: the backbone is frozen and
only the new output projection learns. Use a fresh managed trainer for
each example. The examples use the `connect()` helper above with a trainer
deployed from `Qwen/Qwen3-0.6B`. The gateway takes the trainer's name;
the tokenizer takes the original Hugging Face model ID and revision.

Install the extra libraries locally. Only token IDs and labels are sent
to the trainer. The checkpoint examples require client 0.2.0 or later.

```sh
python -m pip install datasets transformers
```

Run this shared setup after defining `connect()`:

```python
from datasets import load_dataset
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(
    "Qwen/Qwen3-0.6B", revision="c1899de289a04d12100db370d81485cdf75e47ca"
)

def batches(dataset, target, batch_size=8):
    for start in range(0, len(dataset), batch_size):
        rows = dataset[start:start + batch_size]
        inputs = tokenizer(rows["text"], truncation=True, max_length=256, padding=False)
        yield inputs["input_ids"], rows[target]
```

### Example 1: news classification with Hugging Face AG News

Train on 256 articles and evaluate on 64 held-out examples. AG News
labels are `0` World, `1` Sports, `2` Business and `3` Sci/Tech.

```python
news = load_dataset("fancyzhx/ag_news", revision="eb185aade064a813bc0b7f42de02595523103ca4")
train = news["train"].shuffle(seed=42).select(range(256))
test = news["test"].shuffle(seed=42).select(range(64))

with connect() as model:
    model.replace_layer("lm_head", type="classification", num_classes=4, pooling="mean")
    for epoch in range(2):
        total_loss = 0.0
        for ids, labels in batches(train.shuffle(seed=epoch), "label"):
            result = model.train_step(ids, labels, learning_rate=0.001)
            total_loss += result["loss"] * len(labels)
        print(f"epoch {epoch + 1}: loss={total_loss / len(train):.4f}")

    correct = 0
    for ids, labels in batches(test, "label"):
        correct += sum(p == y for p, y in zip(model.predict(ids), labels, strict=True))
    print(f"test accuracy: {correct / len(test):.1%}")
    saved = model.save("ag-news-epoch-2", download_to="./checkpoints")
    print(saved.id, saved.local_path)
```

### Example 2: predicting a score from a local CSV

Create `scores.csv` with non-empty text and numeric scores. These rows
demonstrate the input format; use a larger dataset for meaningful metrics.

```csv
text,score
Delivery was fast and everything works,0.95
The item arrived damaged,0.05
Instructions were hard to follow,0.35
Exactly what I needed,1.0
It works but the packaging was poor,0.55
The replacement never arrived,0.1
Customer support solved my problem,0.85
The experience was average,0.5
```

Run on a new trainer, reusing the shared setup:

```python
scores = load_dataset("csv", data_files="scores.csv", split="train")
split = scores.train_test_split(test_size=0.25, seed=42)

with connect() as model:
    model.replace_layer("lm_head", type="regression", pooling="mean")
    for epoch in range(3):
        for ids, targets in batches(split["train"].shuffle(seed=epoch), "score", batch_size=2):
            model.train_step(ids, targets, learning_rate=0.0001)

    errors = []
    for ids, targets in batches(split["test"], "score"):
        errors.extend(abs(p - y) for p, y in zip(model.predict(ids), targets, strict=True))
    print(f"test MAE: {sum(errors) / len(errors):.4f}")
    print(model.save("scores-epoch-3").id)
```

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
