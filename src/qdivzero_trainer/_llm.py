"""Causal language model batches for the managed LoRA trainer."""

import math

try:
    from tinker import types
    from tinker.proto.request_conv import forward_backward_request_to_proto
    from tinker.proto.response_conv import deserialize_forward_backward_output
except ImportError as exc:
    raise ImportError(
        "LLM training requires Python 3.11+ and pip install 'qdivzero-trainer[llm]'"
    ) from exc


def _tensor(values, dtype="float32"):
    return types.TensorData(data=values, dtype=dtype, shape=[len(values)])


def run(
    client, prompts, answers, *, score_only=False, learning_rate=None, logprobs=None, advantages=None
):
    if not prompts or not answers or len(prompts) != len(answers):
        raise ValueError("provide one completion per prompt")
    policy = advantages is not None or logprobs is not None
    if policy and any(rows is None or len(rows) != len(prompts) for rows in (logprobs, advantages)):
        raise ValueError("provide logprobs and advantages for every completion")
    data = []
    for i, (prompt, answer) in enumerate(zip(prompts, answers)):
        if not isinstance(prompt, list) or not isinstance(answer, list) or not prompt or not answer:
            raise ValueError("prompts and completions must be nonempty lists of token IDs")
        ids = prompt + answer
        if any(type(token) is not int or token < 0 for token in ids):
            raise ValueError("expected nonnegative integer token IDs")
        # The last prompt token predicts the first response token.
        mask = [0.0] * (len(prompt) - 1)
        fields = {
            "target_tokens": _tensor(ids[1:], "int64"),
            "weights": _tensor(mask + [0.0 if score_only else 1.0] * len(answer)),
        }
        if policy:
            for name, row in (("logprobs", logprobs[i]), ("advantages", advantages[i])):
                if len(row) != len(answer) or not all(math.isfinite(x) for x in row):
                    raise ValueError(f"{name} must have one finite value per completion token")
                fields[name] = _tensor(mask + row)
        data.append(types.Datum(model_input=types.ModelInput.from_ints(ids[:-1]), loss_fn_inputs=fields))
    request = types.ForwardBackwardRequest(
        model_id=client.model_id,
        seq_id=client._sequence + 1,
        forward_backward_input=types.ForwardBackwardInput(
            data=data, loss_fn="ppo" if policy else "cross_entropy"
        ),
    )
    body = forward_backward_request_to_proto(request).SerializeToString()
    if len(body) > 1 << 20:
        raise ValueError("LLM batch exceeds 1 MiB; use fewer or shorter sequences")
    output = deserialize_forward_backward_output(client._forward_backward(body))
    if policy:
        result = {"metrics": output.metrics}
    else:
        scores = []
        for row, answer in zip(output.loss_fn_outputs, answers, strict=True):
            values = [float(v) for v in row["logprobs"].data[-len(answer) :]]
            if len(values) != len(answer) or not all(map(math.isfinite, values)):
                raise ValueError("missing or nonfinite completion scores")
            scores.append(values)
        if score_only:
            return scores
        result = {"loss": -sum(map(sum, scores)) / sum(map(len, scores))}
    client._model_request(
        "optim_step", adam_params={"learning_rate": learning_rate, "grad_clip_norm": 1.0}
    )
    return result
