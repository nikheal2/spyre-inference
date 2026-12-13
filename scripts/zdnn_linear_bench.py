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

"""Time the zDNN packed linear against torch for one shape."""

from __future__ import annotations

import argparse
import time

import torch
import torch.nn.functional as F

from spyre_inference.custom_ops.nnpa_linear import (
    nnpa_linear_available,
    nnpa_linear_forward,
    pack_nnpa_weight,
)


def best_ms(fn, iters: int) -> float:
    fn()
    best = float("inf")
    for _ in range(iters):
        start = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - start)
    return best * 1000.0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m", type=int, default=4)
    parser.add_argument("--k", type=int, default=2048)
    parser.add_argument("--n", type=int, default=2048)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument(
        "--dtype", choices=("float16", "float32", "bfloat16"), default="float16"
    )
    args = parser.parse_args()

    if not nnpa_linear_available():
        raise SystemExit("zDNN NNPA is unavailable")
    dtype = getattr(torch, args.dtype)

    weight = torch.randn((args.n, args.k), dtype=dtype)
    bias = torch.randn((args.n,), dtype=dtype)
    x = torch.randn((args.m, args.k), dtype=dtype)
    packed = pack_nnpa_weight(weight, bias)

    zdnn_ms = best_ms(lambda: nnpa_linear_forward(x, packed, args.n), args.iters)
    torch_ms = best_ms(lambda: F.linear(x, weight, bias), args.iters)
    print(
        f"dtype={args.dtype} M={args.m} K={args.k} N={args.n} "
        f"zdnn={zdnn_ms:.3f} ms torch={torch_ms:.3f} ms "
        f"ratio={zdnn_ms / torch_ms:.2f}x"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
