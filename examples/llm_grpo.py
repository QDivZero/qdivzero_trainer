"""One-step GRPO with a verifiable reward and four possible next tokens."""

import math
import random
import statistics

from _chat import prompt_tokens
from _common import connect
from _text import tokenizer


def probabilities(scores):
    peak = max(scores)
    weights = [math.exp(score - peak) for score in scores]
    total = sum(weights)
    return [weight / total for weight in weights]


def group_advantages(rewards):
    mean = statistics.mean(rewards)
    std = statistics.pstdev(rewards)
    if std == 0:
        return None  # Equal rewards give no learning signal.
    return [(reward - mean) / std for reward in rewards]


def rollout(model, a, b, choices):
    prompt = prompt_tokens(f"What is ({a} + {b}) modulo 4? Answer with one digit: 0, 1, 2 or 3.")
    scores = model.score([prompt] * len(choices), choices)
    probs = probabilities([row[0] for row in scores])
    return prompt, scores, probs


def evaluate(model, choices):
    held_out = [(31, 20), (42, 18), (33, 12), (47, 21)]
    return statistics.mean(rollout(model, a, b, choices)[2][(a + b) % 4] for a, b in held_out)


def main():
    rng = random.Random(42)
    choices = [tokenizer.encode(str(i), add_special_tokens=False) for i in range(4)]
    if any(len(ids) != 1 for ids in choices):
        raise ValueError("This exercise requires single-token digits")

    with connect() as model:
        model.open_model(task="llm", rank=8)
        print("Initial held-out P(correct):", evaluate(model, choices))
        updates = 0
        for step in range(24):
            a, b = rng.randrange(10, 30), rng.randrange(10, 30)
            prompt, scores, probs = rollout(model, a, b, choices)
            actions = rng.choices(range(4), weights=probs, k=8)
            rewards = [float(action == (a + b) % 4) for action in actions]
            advantages = group_advantages(rewards)
            print(f"group={step + 1} mean reward={statistics.mean(rewards):.3f}")
            if advantages is None:
                continue
            # One on-policy update per group, no KL penalty. Use full-vocabulary
            # logprobs on both sides of the ratio. At the sampling policy the
            # choice-normalizer gradient cancels because advantages sum to zero.
            model.train_step(
                [prompt] * len(actions),
                [choices[i] for i in actions],
                logprobs=[scores[i] for i in actions],
                advantages=[[adv] for adv in advantages],
                learning_rate=1e-5,
            )
            updates += 1
        if not updates:
            raise RuntimeError("No mixed-reward groups. Try more prompts or a larger group.")
        print("Optimizer updates:", updates)
        print("Final held-out P(correct):", evaluate(model, choices))
        saved = model.save("modulo-grpo", download_to="./checkpoints")
        print(saved.id, saved.local_path)


if __name__ == "__main__":
    main()
