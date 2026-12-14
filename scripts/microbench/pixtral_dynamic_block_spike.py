#!/usr/bin/env python3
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

"""Spike for #1473: one Pixtral vision block compiled once over a declared patch-count range.

Runs ``pixtral_block_dynamic`` on one set of device buffers declared at the maximum, resized
to each image's padded patch count, and checks for every image:

- that one graph serves every size (no recompile),
- the real patches against an fp32 CPU reference of today's block,
- first-call and steady-state time, and with ``--static-baseline`` the same for today's
  static block compiled at exactly that size (a lower bound on a budget's cost).

Images are patch grids ``HPxWP`` with even sides, laid out offset-major with each of the
four merge groups padded at its own tail, as ``SpyrePixtralForConditionalGeneration`` does.
Defaults are Ministral-3's vision tower.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
import warnings
from functools import partial

os.environ.setdefault("VLLM_PLUGINS", "spyre_inference")

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

MERGE_GROUPS = 4  # spatial_merge_size 2


def _weights(hidden, heads, inter, head_dim, seed):
    """fp32 host weights, the same on every rank."""
    from spyre_inference.models._vision_dynamic import PixtralBlockWeights
    from spyre_inference.multimodal.utils import rope_perm_matrix

    gen = torch.Generator().manual_seed(seed)

    def proj(rows, cols):
        return torch.randn(rows, cols, generator=gen) * 0.02

    def norm():
        return 1.0 + torch.randn(hidden, generator=gen) * 0.05

    width = heads * head_dim
    return PixtralBlockWeights(
        attention_norm=norm(),
        wqkv=proj(hidden, 3 * width),
        wo=proj(width, hidden),
        ffn_norm=norm(),
        w_gate_up=proj(hidden, 2 * inter),
        w_down=proj(inter, hidden),
        rope_perm=rope_perm_matrix("pair", head_dim, torch.device("cpu"), torch.float32),
    )


def _shard(w, rank, tp):
    """This rank's shards, as vLLM's QKV, merged-column and row-parallel linears hold them."""
    width, inter = w.wo.shape[0], w.w_down.shape[0]

    def cols(t, parts, size):
        step = size // tp
        return torch.cat([p[:, rank * step : (rank + 1) * step] for p in t.chunk(parts, dim=1)], 1)

    def rows(t, size):
        step = size // tp
        return t[rank * step : (rank + 1) * step]

    return w._replace(
        wqkv=cols(w.wqkv, 3, width),
        wo=rows(w.wo, width),
        w_gate_up=cols(w.w_gate_up, 2, inter),
        w_down=rows(w.w_down, inter),
    )


def reference_block(x, key_pad, cos, sin, w, *, num_heads, eps=1e-5):
    """Today's ``SpyrePixtralTransformerBlock`` as plain ops on ``[P, D]``."""
    from spyre_inference.models._vision_dynamic import rms_norm
    from spyre_inference.multimodal.utils import padded_sdpa, rope_rotate_matmul

    rows = x.shape[0]
    head_dim = cos.shape[-1]

    def heads(t):
        return t.reshape(1, rows, num_heads, head_dim).transpose(1, 2)

    h = rms_norm(x, w.attention_norm, eps, upcast=True)
    q, k, v = (heads(t) for t in (h @ w.wqkv).chunk(3, dim=-1))
    q = rope_rotate_matmul(q, cos, sin, w.rope_perm)
    k = rope_rotate_matmul(k, cos, sin, w.rope_perm)
    attn = padded_sdpa(q, k, v, key_pad.to(q.dtype)[None, None, None, :])
    h = x + attn.transpose(1, 2).reshape(rows, -1) @ w.wo
    n = rms_norm(h, w.ffn_norm, eps, upcast=True)
    gate, up = (n @ w.w_gate_up).chunk(2, dim=-1)
    return h + (F.silu(gate) * up) @ w.w_down


def _host_inputs(hp, wp, rows, max_rows, hidden, tables, seed):
    """``[max_rows, ...]`` host buffers for one image, padded to ``rows`` slots, then to the max."""
    from spyre_inference.models._vision_encoder import MASK_MIN, offset_major

    cos_table, sin_table, max_side = tables
    real = hp * wp // MERGE_GROUPS
    group = rows // MERGE_GROUPS
    grid = torch.arange(hp)[:, None] * max_side + torch.arange(wp)[None, :]
    positions = torch.zeros(MERGE_GROUPS, group, dtype=torch.int64)
    positions[:, :real] = offset_major(grid, 2)
    key_pad = torch.zeros(MERGE_GROUPS, group)
    key_pad[:, real:] = MASK_MIN

    def to_max(t):
        return F.pad(t, (0, 0) * (t.dim() - 1) + (0, max_rows - t.shape[0]))

    positions = positions.flatten()
    gen = torch.Generator().manual_seed(seed)
    return {
        "x": torch.randn(max_rows, hidden, generator=gen),
        "key_pad": to_max(key_pad.flatten()[:, None]),
        "cos": to_max(cos_table[positions]),
        "sin": to_max(sin_table[positions]),
    }


def _real_rows(out, rows, real_patches):
    return out.reshape(MERGE_GROUPS, rows // MERGE_GROUPS, -1)[
        :, : real_patches // MERGE_GROUPS
    ].flatten(0, 1)


def _timed(fn, iters):
    torch.spyre.synchronize()
    start = time.perf_counter()
    out = fn()
    torch.spyre.synchronize()
    first = time.perf_counter() - start
    samples = []
    for _ in range(iters):
        start = time.perf_counter()
        fn()
        torch.spyre.synchronize()
        samples.append((time.perf_counter() - start) * 1e3)
    return out, first, statistics.median(samples)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--images", default="16x16,32x48,64x64,110x110")
    parser.add_argument("--max-tokens", type=int, default=3040, help="largest budget today")
    parser.add_argument("--tile", type=int, default=256, help="rows per trip, the granularity")
    parser.add_argument("--hidden", type=int, default=1024)
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--intermediate", type=int, default=4096)
    parser.add_argument("--max-side", type=int, default=110, help="image_size // patch_size")
    parser.add_argument("--rope-theta", type=float, default=10000.0)
    parser.add_argument(
        "--no-upcast", action="store_true", help="fp16 RMSNorm, to sidestep torch-spyre#6453"
    )
    parser.add_argument("--static-baseline", action="store_true")
    parser.add_argument(
        "--reduce",
        choices=("body", "between"),
        default="body",
        help="under torchrun: all-reduce inside each loop trip, or between split loops",
    )
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--json", help="write the rows here as well")
    args = parser.parse_args()

    from torch._dynamo.utils import counters
    from torch_spyre.ops.fallbacks import FallbackWarning

    from spyre_inference.models._vision_dynamic import pixtral_block_dynamic
    from spyre_inference.models.pixtral import pixtral_rope_tables
    from spyre_inference.multimodal.utils import align_up

    warnings.simplefilter("error", FallbackWarning)
    # Under `torchrun --nproc-per-node N`, the block is sharded over N cards, as
    # torch-spyre's tests/distributed/test_all_reduce_compiled.py sets them up.
    tp, rank, group_name = int(os.environ.get("WORLD_SIZE", "1")), 0, None
    device = torch.device("spyre")
    if tp > 1:
        import torch.distributed as dist
        from torch.distributed._functional_collectives import _resolve_group_name

        if args.static_baseline:
            parser.error("--static-baseline is single-card only")
        if args.heads % tp or args.intermediate % tp:
            parser.error(f"--heads and --intermediate must divide by {tp} ranks")
        rank = int(os.environ["RANK"])
        device = torch.device(f"spyre:{os.environ.get('LOCAL_RANK', rank)}")
        torch.spyre._impl._lazy_init()
        dist.init_process_group("cpu:gloo,spyre:spyreccl")
        group_name = _resolve_group_name(dist.group.WORLD)

    def report(line):
        if rank == 0:
            print(line, flush=True)

    head_dim = args.hidden // args.heads
    tile = args.tile
    if tile % 64 or tile % MERGE_GROUPS:
        parser.error("--tile must be a multiple of the 64-element stick")
    max_rows = align_up(args.max_tokens * MERGE_GROUPS, tile)
    if max_rows // tile > 256:
        parser.error(f"{max_rows // tile} tiles exceed torch-spyre's MAX_BUCKETS of 256")
    spec = {"min": tile, "max": max_rows, "granularity": tile}

    cos_table, sin_table = pixtral_rope_tables(head_dim, args.max_side, args.rope_theta)
    tables = (cos_table, sin_table, args.max_side)
    w_cpu = _weights(args.hidden, args.heads, args.intermediate, head_dim, 0)
    w_local = w_cpu if tp == 1 else _shard(w_cpu, rank, tp)
    w_dev = w_local._make(t.contiguous().to(device=device, dtype=torch.float16) for t in w_local)

    block = partial(
        pixtral_block_dynamic,
        num_heads=args.heads // tp,
        tile=tile,
        max_rows=max_rows,
        upcast=not args.no_upcast,
        group_name=group_name,
        reduce=args.reduce,
    )
    report(f"tp={tp} reduce={args.reduce if tp > 1 else 'none'} tile={tile}")
    compiled = torch.compile(block, fullgraph=True)
    static = torch.compile(
        partial(reference_block, num_heads=args.heads), fullgraph=True, dynamic=False
    )

    results = []
    for i, image in enumerate(args.images.split(",")):
        hp, wp = (int(s) for s in image.split("x"))
        if hp % 2 or wp % 2 or hp > args.max_side or wp > args.max_side:
            parser.error(f"{image}: sides must be even and at most {args.max_side}")
        patches = hp * wp
        rows = align_up(patches, tile)
        host = _host_inputs(hp, wp, rows, max_rows, args.hidden, tables, seed=i + 1)

        # Pad on the host, copy whole, then resize: a partial copy into a declared buffer is
        # slow (torch-spyre#6026).
        dev = {}
        for key, value in host.items():
            dev[key] = value.half().to(device, dynamic={0: spec})
            dev[key].resize_((rows, *value.shape[1:]))

        graphs = counters["stats"]["unique_graphs"]
        out, first, step = _timed(
            partial(compiled, dev["x"], dev["key_pad"], dev["cos"], dev["sin"], w_dev), args.iters
        )
        row = {
            "image": image,
            "patches": patches,
            "rows": rows,
            "trips": rows // tile,
            "new_graphs": counters["stats"]["unique_graphs"] - graphs,
            "first_call_s": round(first, 2),
            "step_ms": round(step, 2),
        }

        x, key_pad, cos, sin = (host[k][:rows] for k in ("x", "key_pad", "cos", "sin"))
        key_pad = key_pad[:, 0]
        want = reference_block(x, key_pad, cos, sin, w_cpu, num_heads=args.heads)
        got = _real_rows(out.cpu().float(), rows, patches)
        want = _real_rows(want, rows, patches)
        row["cosine"] = round(F.cosine_similarity(got.flatten(), want.flatten(), dim=0).item(), 6)
        row["max_abs"] = round((got - want).abs().max().item(), 4)
        if tp > 1:
            # Every rank should hold the same reduced output; a stale or rank-local all-reduce
            # (torch-spyre#6062) shows up as a low worst-rank cosine.
            worst = torch.tensor([row["cosine"]])
            dist.all_reduce(worst, op=dist.ReduceOp.MIN)
            row["worst_rank_cosine"] = round(worst.item(), 6)
        report(json.dumps(row))

        if args.static_baseline:
            static_in = [t.half().to(device) for t in (x, key_pad, cos, sin)]
            try:
                _, s_first, s_step = _timed(partial(static, *static_in, w=w_dev), args.iters)
                row["static_first_call_s"] = round(s_first, 2)
                row["static_step_ms"] = round(s_step, 2)
            except Exception as e:  # the baseline is a comparison point, not the spike
                row["static_error"] = f"{type(e).__name__}: {str(e).splitlines()[0]}"
            print(json.dumps({"image": image, **{k: v for k, v in row.items() if "static" in k}}))
        results.append(row)

    dynamic_graphs = sum(r["new_graphs"] for r in results)
    report(f"dynamic block: {dynamic_graphs} graph(s) for {len(results)} sizes (want 1)")
    if args.json and rank == 0:
        with open(args.json, "w") as f:
            json.dump({"args": vars(args), "tp": tp, "rows": results}, f, indent=2)
    if tp > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
