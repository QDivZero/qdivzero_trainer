"""Instruction tuning with LoRA. Train only on assistant tokens, including EOS."""

import argparse
import json
import random
from pathlib import Path

from _chat import prompt_tokens
from _common import connect
from _text import tokenizer


def read_pairs(path):
    pairs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        prompt = prompt_tokens(row["prompt"])
        answer = tokenizer.encode(row["response"], add_special_tokens=False)
        if not answer or len(prompt) + len(answer) + 1 > 1024:
            raise ValueError("Expected a nonempty answer and at most 1024 tokens per example")
        pairs.append((prompt, answer + [tokenizer.eos_token_id]))
    if len(pairs) < 3:
        raise ValueError("Provide at least three examples; the last two are held out")
    return pairs


def evaluate(model, held_out):
    prompts, answers = zip(*held_out)
    scores = model.score(list(prompts), list(answers))
    return -sum(map(sum, scores)) / sum(map(len, scores))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dataset", type=Path, nargs="?", default=Path(__file__).with_name("instructions.jsonl")
    )
    args = parser.parse_args()
    pairs = read_pairs(args.dataset)
    train, held_out = pairs[:-2], pairs[-2:]
    rng = random.Random(42)
    with connect() as model:
        model.open_model(task="llm", rank=8)
        print("Initial validation NLL:", evaluate(model, held_out))
        for epoch in range(3):
            rng.shuffle(train)
            for start in range(0, len(train), 4):
                prompts, answers = zip(*train[start : start + 4])
                result = model.train_step(list(prompts), list(answers), learning_rate=1e-4)
                print(f"epoch={epoch + 1} response NLL={result['loss']:.4f}")
            print("Validation NLL:", evaluate(model, held_out))
        saved = model.save("orders-sft", download_to="./checkpoints")
        print(saved.id, saved.local_path)


if __name__ == "__main__":
    main()
