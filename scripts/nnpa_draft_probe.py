# Copyright 2026 The Spyre-Inference Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Measure a host-resident draft with its linears on the zDNN NNPA.

This is the go/no-go probe for the NNPA draft: it loads the draft with
Transformers, swaps every ``nn.Linear`` for the zDNN-backed projection, and times
prefill plus batched greedy decode. Everything except the linears stays on the
host, which is the layout the vLLM speculator will use.

Run inside the spyre-inference venv on the Spyre host::

    python scripts/nnpa_draft_probe.py --baseline
    python scripts/nnpa_draft_probe.py --batch-size 4 --tokens 8
"""

from __future__ import annotations

import argparse
import time

import torch
import torch.nn as nn

from spyre_inference.custom_ops.nnpa_linear import (
    nnpa_linear_available,
    nnpa_linear_forward,
    pack_nnpa_weight,
)


class NnpaLinear(nn.Module):
    """``nn.Linear`` whose matmul runs through the packed zDNN weight."""

    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.weight = linear.weight
        self.bias = linear.bias
        self.register_buffer(
            "nnpa_packed_weight",
            pack_nnpa_weight(linear.weight, linear.bias),
            persistent=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return nnpa_linear_forward(x, self.nnpa_packed_weight, self.out_features)


def replace_linears(module: nn.Module) -> int:
    replaced = 0
    for name, child in module.named_children():
        if isinstance(child, nn.Linear):
            setattr(module, name, NnpaLinear(child))
            replaced += 1
        else:
            replaced += replace_linears(child)
    return replaced


def timed(fn, repeats: int) -> tuple[float, object]:
    # One untimed call warms the packed weights and any lazy host kernels.
    result = fn()
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        result = fn()
        best = min(best, time.perf_counter() - start)
    return best * 1000.0, result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="ibm-granite/granite-4.1-3b")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--tokens", type=int, default=8)
    parser.add_argument("--prompt-tokens", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument(
        "--dtype", choices=("float16", "float32", "bfloat16"), default="float16"
    )
    parser.add_argument("--baseline", action="store_true")
    args = parser.parse_args()

    if not args.baseline and not nnpa_linear_available():
        raise SystemExit(
            "zDNN NNPA is unavailable: build spyre_inference._C with libzdnn on s390x"
        )

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=getattr(torch, args.dtype),
        trust_remote_code=True,
    )
    model.eval()

    if not args.baseline:
        count = replace_linears(model)
        print(f"replaced {count} host linears with zDNN projections")

    prompt = "The quick brown fox jumps over the lazy dog. " * (
        args.prompt_tokens // 9 + 1
    )
    prompts = [prompt] * args.batch_size
    encoded = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=args.prompt_tokens,
    )

    def prefill():
        with torch.inference_mode():
            return model(
                input_ids=encoded["input_ids"],
                attention_mask=encoded["attention_mask"],
                use_cache=True,
            )

    def prefill_state():
        out = prefill()
        next_token = out.logits[:, -1].argmax(dim=-1, keepdim=True)
        return out.past_key_values, next_token, encoded["attention_mask"]

    def decode_loop(past, next_token, mask):
        with torch.inference_mode():
            for _ in range(args.tokens):
                mask = torch.cat(
                    [mask, torch.ones((mask.shape[0], 1), dtype=mask.dtype)], dim=1
                )
                out = model(
                    input_ids=next_token,
                    attention_mask=mask,
                    past_key_values=past,
                    use_cache=True,
                )
                past = out.past_key_values
                next_token = out.logits[:, -1].argmax(dim=-1, keepdim=True)
            return next_token

    def decode():
        past, next_token, mask = prefill_state()
        return decode_loop(past, next_token, mask)

    prefill_ms, _ = timed(prefill, args.repeats)
    if args.profile:
        past, next_token, mask = prefill_state()
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU],
            record_shapes=False,
        ) as prof:
            decode_loop(past, next_token, mask)
        print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=40))
        decode_ms = 0.0
    else:
        decode_total_ms, _ = timed(decode, args.repeats)
        decode_ms = max(0.0, decode_total_ms - prefill_ms)
    generated = args.tokens
    per_token = decode_ms / max(generated, 1)
    per_request = per_token / max(args.batch_size, 1)
    print(
        f"batch={args.batch_size} prompt={encoded['input_ids'].shape[1]} "
        f"prefill={prefill_ms:.1f} ms decode={decode_ms:.1f} ms "
        f"new_tokens={generated} per_token={per_token:.1f} ms "
        f"per_request_token={per_request:.1f} ms"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
