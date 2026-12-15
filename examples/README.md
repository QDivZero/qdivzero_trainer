# Training examples

Run commands from the repository root with Python 3.10+ and a managed
trainer. Install the checkout and configure the account key and training name:

```sh
python -m pip install -e .
export QDIVZERO_TRAINER_URL=https://api.qdiv0.com
export QDIVZERO_BASE_MODEL=my-text-trainer
```

Set `QDIVZERO_TRAINER_TOKEN` to your QDivZero account API key in the environment.
Each script starts a real training session. Stop the GPU in the console when finished.

## LLM fine-tuning with LoRA

Use Python 3.11+ and a fresh managed trainer deployed from `Qwen/Qwen3-0.6B`
for **each** run. The scripts use the matching tokenizer and disable thinking.
Install from the repository root:

```sh
python -m pip install -e '.[llm]'
```

### Supervised fine-tuning (SFT)

```sh
python examples/llm_sft.py
# Or supply your own prompt/response pairs:
python examples/llm_sft.py orders.jsonl
```

[llm_sft.py](llm_sft.py) teaches a chat model to turn order descriptions
into JSON. [instructions.jsonl](instructions.jsonl) contains ten examples
for a small smoke run. Use one JSON object per line, for example:

```json
{"prompt":"Convert this order into JSON with item and quantity: two mugs.","response":"{\"item\":\"mug\",\"quantity\":2}"}
```

The final two rows are held out. The script trains for three epochs, masking
the prompt and supervising the response plus the end-of-turn token. It reports
mean negative log likelihood (NLL) per response token before training and
after each epoch. Lower held-out NLL means the model assigns higher probability
to the reference responses. Use more data for a meaningful evaluation.

### Reinforcement learning with verifiable rewards (GRPO)

```sh
python examples/llm_grpo.py
```

[llm_grpo.py](llm_grpo.py) generates addition problems modulo four. The
gateway supports scoring but not free-form generation, so each action is a
single digit from `0` to `3`. No external model or labeled dataset is needed.

1. `model.score()` returns per-token log probabilities from the current policy.
   The example normalizes the four scores and samples eight answers with replacement.
2. The reward is 1 for the correct digit and 0 otherwise. Subtract the group
   mean and divide by its population standard deviation. Skip constant rewards.
3. Pass the sampled tokens, original log probabilities and normalized advantages
   to `train_step`. This uses the PPO loss with group-relative advantages,
   one update per fresh group, no critic and no reference KL penalty.
4. Compare the mean probability of the correct digit on four held-out prompts
   before and after the run. This metric is conditional on the four choices.

The single update matters: the choice normalization term cancels at the
sampling policy because advantages sum to zero. Do not reuse the batch for
multiple optimizer steps with these full-vocabulary log probabilities.

Both scripts save the adapter checkpoint remotely and stream a verified copy
to `./checkpoints`. Managed LLM LoRA checkpoints currently support saving
and downloading, not `model.load()`.

## Fine-tuning a classification or regression head

These are supervised **head-only** examples: the backbone is frozen and
only the new output projection learns. Use a fresh managed trainer for
each example. Set `QDIVZERO_BASE_MODEL` to the name of a trainer
deployed from `Qwen/Qwen3-0.6B`. The gateway takes the trainer's name;
the tokenizer takes the original Hugging Face model ID and revision.

Install the extra libraries locally. Only token IDs and labels are sent
to the trainer. The checkpoint examples require client 0.2.0 or later.

```sh
python -m pip install datasets transformers
```

Shared tokenizer and batching: [`_text.py`](_text.py).

### Example 1: news classification with Hugging Face AG News

```sh
python examples/ag_news.py
```

Train on 256 articles and evaluate on 64 held-out examples. AG News
labels are `0` World, `1` Sports, `2` Business and `3` Sci/Tech.

### Example 2: predicting a score from a local CSV

Use the included [scores.csv](scores.csv) or create a CSV with non-empty text and numeric scores. These rows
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

```sh
python examples/regression.py  # bundled scores.csv
python examples/regression.py /path/to/your.csv  # alternative dataset
```

## YOLO object detection from a dataset

YOLO uses the same `TrainingClient` and requires Python 3.11+ for the
optional image encoder. Deploy **YOLO26n** as `detector` in the console
and set `QDIVZERO_BASE_MODEL=detector`. Run **one** example per fresh trainer session.

```sh
python -m pip install -e '.[yolo]'
export QDIVZERO_BASE_MODEL=detector
```

### Dataset layout for both detectors

[`_yolo.py`](_yolo.py) pairs each image with its labels. Each script trains
for one epoch and downloads the checkpoint.

Pair `images/train/scene.jpg` with `labels/train/scene.txt`. Each line is
`class_id center_x center_y width height`, with coordinates normalized
to the image dimensions. Export **detection** labels, not segmentation
polygons. This example expects at least one annotated object per image.

The gateway accepts up to eight images and **1 MiB per request**, including
the labels and protocol overhead. The examples use one image per step.
Resize or compress large images before uploading, preserving the aspect ratio.

### Example 1: fine-tune the original COCO classes

```sh
python examples/yolo_coco8.py
```

Unzip [COCO8](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco8.zip)
in your working directory. Its four training images use the same 80 class
IDs as the COCO-pretrained YOLO26n, so no remapping is needed.

### Example 2: add pallet and carton classes

```sh
python examples/yolo_warehouse.py
```

Use an unfused detector and a `warehouse` dataset with local IDs `0` for
pallet and `1` for carton. For example, `warehouse/labels/train/scene.txt`
could describe two objects in `warehouse/images/train/scene.jpg`:

```text
0 0.30 0.60 0.40 0.50
1 0.75 0.35 0.20 0.25
```

Train only the new class outputs. The gateway appends new names after the
original classes. The SDK maps local IDs to the new outputs automatically.

### Example 3: start from weights or resume training

Choose **one** command for [yolo_load.py](yolo_load.py). Use a dataset
whose labels match the loaded detector. A merged weights export uses
the full class list; resume restores the new-class mapping if applicable.

```sh
python examples/yolo_load.py --weights ./best.pt coco8
python examples/yolo_load.py --model Ultralytics/YOLO26n coco8
python examples/yolo_load.py --model SPatel02/pothole-detection-yolo11 --filename best.pt potholes
python examples/yolo_load.py --weights "$CHECKPOINT_ID" coco8
python examples/yolo_load.py --resume "$CHECKPOINT_ID" warehouse
```

### Output

The archive contains `yolo.pt` with the merged weights and class names.
All scripts stream the signed URL without sending your account key to storage.
The SDK verifies the size and SHA-256 before writing `checkpoints/<id>.tar`.
