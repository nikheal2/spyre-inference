"""Pixtral vision attention: static padded SDPA vs a page walk over only the real keys.

The block stays at its token budget's padded size, as on main. Only attention changes: the
decoder's ``page_attn_prefill_kernel`` walks the key/value pages that hold real patches, with
the page count declared dynamic, so one compiled kernel serves every image size.

Single card. ``--heads 4`` is one rank's share of Ministral-3's 16 heads at TP=4; attention
needs no collective, so this is what each rank runs.

    python scripts/microbench/pixtral_dynamic_attn_spike.py --budget 2048
    python scripts/microbench/pixtral_dynamic_attn_spike.py --budget 2048 --heads 4
"""

import argparse
import math
import statistics
import time
import warnings

import torch
import torch.nn.functional as F

PAGE = 64  # keys per page: one fp16 stick
MERGE_GROUPS = 4  # patches per output token (2x2 spatial merge)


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


def _cosine(a, b):
    return F.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item()


def main() -> None:
    parser = argparse.ArgumentParser(description="Pixtral static vs page-walk vision attention")
    parser.add_argument("--budget", type=int, default=2048, help="token budget (patches / 4)")
    parser.add_argument(
        "--tokens", default="256,512,1024,2048", help="real image token counts to run"
    )
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--head-dim", type=int, default=64)
    parser.add_argument(
        "--granularity", type=int, default=8, help="pages per step of the declared page range"
    )
    parser.add_argument("--no-static", action="store_true", help="skip the static baseline")
    parser.add_argument("--iters", type=int, default=5)
    args = parser.parse_args()

    from torch._dynamo.utils import counters
    from torch_spyre.ops.fallbacks import FallbackWarning

    from spyre_inference.models._vision_encoder import MASK_MIN
    from spyre_inference.multimodal.utils import padded_sdpa
    from spyre_inference.v1.attention.backends.spyre_attn import (
        _page_attn_prefill_compiled,
        _prefill_page_group_for_range,
        _run_with_capped_cores,
        _to_device_with_page_range,
    )
    from spyre_inference.v1.attention.ops.layout import INT32_ELEMS_PER_STICK
    from spyre_inference.v1.attention.spyre_attn_bucketer import DynamicRange

    warnings.simplefilter("error", FallbackWarning)
    device = torch.device("spyre")
    heads, d = args.heads, args.head_dim
    rows = args.budget * MERGE_GROUPS  # the block's padded patch count
    gran = args.granularity
    if rows % (PAGE * gran):
        parser.error(f"--budget x {MERGE_GROUPS} must be a multiple of {PAGE * gran}")
    max_pages = rows // PAGE
    page_range = DynamicRange(min=gran, max=max_pages, granularity=gran)
    page_group = _prefill_page_group_for_range(page_range, heads, d)
    scale = d**-0.5
    print(
        f"rows={rows} heads={heads} head_dim={d} pages<= {max_pages} "
        f"granularity={gran} page_group={page_group}",
        flush=True,
    )

    torch.manual_seed(0)
    q_cpu, k_cpu, v_cpu = (torch.randn(rows, heads, d, dtype=torch.float16) for _ in range(3))
    q = q_cpu.to(device)
    row_index = torch.arange(rows, dtype=torch.int32).to(device)

    # [P, H*d] -> head-major pages [P/64, H, 64, d], the layout the kernel gathers from. In
    # the block this runs once per layer for k and for v, at the static padded size.
    def to_pages(t):
        return t.reshape(max_pages, PAGE, heads, d).transpose(1, 2).contiguous()

    pages_fn = torch.compile(to_pages, dynamic=False, fullgraph=True)
    k_flat = k_cpu.reshape(rows, heads * d).to(device)
    v_flat = v_cpu.reshape(rows, heads * d).to(device)
    k_pages, _, relayout_ms = _timed(lambda: pages_fn(k_flat), args.iters)
    v_pages = pages_fn(v_flat)

    static_fn = torch.compile(
        lambda q, k, v, m: padded_sdpa(q, k, v, m, scale=scale), dynamic=False, fullgraph=True
    )
    q_s, k_s, v_s = (t.transpose(0, 1).unsqueeze(0).to(device) for t in (q_cpu, k_cpu, v_cpu))

    results = []
    graphs_before = counters["stats"]["unique_graphs"]
    for tokens in (int(t) for t in args.tokens.split(",")):
        real = tokens * MERGE_GROUPS
        if real > rows:
            parser.error(f"{tokens} tokens exceed the {args.budget}-token budget")
        real_pages = math.ceil(real / PAGE)
        n = math.ceil(real_pages / gran) * gran

        # Pages past the real ones repeat the last real page, as the decoder pads, and are
        # masked whole; inside the last real page, keys past `real` are masked.
        table = torch.zeros(n, INT32_ELEMS_PER_STICK, dtype=torch.int32)
        table[:, 0] = torch.tensor(list(range(real_pages)) + [real_pages - 1] * (n - real_pages))
        key = torch.arange(n * PAGE).reshape(n, 1, PAGE)
        mask = torch.where(key < real, 0.0, MASK_MIN).to(torch.float16)

        def upload(table=table, mask=mask):
            return (
                _to_device_with_page_range(table, page_range, device),
                _to_device_with_page_range(mask, page_range, device),
            )

        (table_dev, mask_dev), _, upload_ms = _timed(upload, args.iters)

        def dynamic(table_dev=table_dev, mask_dev=mask_dev):
            return _run_with_capped_cores(
                heads * rows,
                _page_attn_prefill_compiled,
                query=q,
                query_row_index=row_index,
                k_pages=k_pages,
                v_pages=v_pages,
                page_index_table=table_dev,
                mask_stack=mask_dev,
                scale=scale,
                page_range=page_range,
                padded_query_len=rows,
                num_heads=heads,
                num_kv_heads=heads,
                head_size=d,
                page_group=page_group,
            )

        out_dyn, dyn_first, dyn_ms = _timed(dynamic, args.iters)

        q_r, k_r, v_r = (t[:real].transpose(0, 1).float() for t in (q_cpu, k_cpu, v_cpu))
        ref = F.scaled_dot_product_attention(q_r, k_r, v_r, scale=scale).transpose(0, 1)
        row = {
            "tokens": tokens,
            "pages": f"{real_pages}->{n}",
            "dyn_ms": dyn_ms,
            "dyn_first_s": dyn_first,
            "upload_ms": upload_ms,
            "dyn_cos": _cosine(out_dyn.cpu()[:real], ref),
        }
        if not args.no_static:
            key_pad = torch.where(torch.arange(rows) < real, 0.0, MASK_MIN).to(torch.float16)
            m = key_pad[None, None, None, :].to(device)
            out_s, _, static_ms = _timed(lambda m=m: static_fn(q_s, k_s, v_s, m), args.iters)
            row["static_ms"] = static_ms
            row["static_cos"] = _cosine(out_s.cpu()[0].transpose(0, 1)[:real], ref)
            row["speedup"] = static_ms / (dyn_ms + 2 * relayout_ms)
        results.append(row)
        print(row, flush=True)

    print(f"k/v page relayout: {relayout_ms:.3f} ms each, per layer")
    print(
        f"compiled graphs over {len(results)} sizes: "
        f"{counters['stats']['unique_graphs'] - graphs_before}"
        + ("" if args.no_static else " (dynamic 1 + static 1 expected)")
    )


if __name__ == "__main__":
    main()
