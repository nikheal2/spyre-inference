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

from types import SimpleNamespace
from typing import cast

import pytest
import torch
import torch.nn.functional as F
from vllm.v1.kv_cache_interface import AttentionSpec

from spyre_inference.custom_ops.nnpa_linear import nnpa_attention, nnpa_attention_available
from spyre_inference.v1.attention.backends import host_attn
from spyre_inference.v1.attention.backends.host_attn import (
    HostAttentionBackendImpl,
    HostAttentionMetadata,
)


def test_decode_gqa_matches_sdpa_reference():
    impl = HostAttentionBackendImpl(
        num_heads=2,
        head_size=2,
        scale=0.5,
        num_kv_heads=1,
        kv_cache_dtype="auto",
    )
    spec = SimpleNamespace(block_size=2, num_kv_heads=1, head_size=2, dtype=torch.float32)
    key_cache, value_cache = impl.allocate_pages(1, spec, torch.device("cpu"))

    # Token 0 is already in the page; the forward writes token 1 at slot 1.
    key_cache[0, 0] = torch.tensor([[1.0, 0.0]])
    value_cache[0, 0] = torch.tensor([[1.0, 0.0]])
    key = torch.tensor([[[0.0, 1.0]]])
    value = torch.tensor([[[0.0, 1.0]]])
    query = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    output = torch.empty(1, 2, 2)

    metadata = HostAttentionMetadata(
        num_actual_tokens=1,
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
        seq_lens=torch.tensor([2], dtype=torch.int32),
        block_table=torch.tensor([[0]], dtype=torch.int32),
        slot_mapping=torch.tensor([1], dtype=torch.int64),
        max_query_len=1,
    )
    impl.forward(None, query, key, value, (key_cache, value_cache), metadata, output)

    # Use expanded KV heads for the reference: enable_gqa itself is the broken
    # path on this CPU build, so it cannot be the oracle. The KV tensor is
    # [batch, kv_head, sequence, head].
    kv = (
        torch.stack([torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0])], dim=0)
        .unsqueeze(0)
        .unsqueeze(1)
    )
    kv = kv.repeat_interleave(2, dim=1)
    expected = F.scaled_dot_product_attention(query.view(1, 2, 1, 2), kv, kv, scale=0.5).squeeze(2)
    torch.testing.assert_close(output, expected)


def _run_mixed_batch(use_nnpa: bool, sliding_window: int | None):
    # GQA (4 query heads on 2 KV heads); request 0 decodes one token after 6,
    # request 1 prefills 3 tokens after 2 cached ones, across 4-slot pages.
    torch.manual_seed(0)
    num_heads, num_kv_heads, head_size, block_size = 4, 2, 8, 4
    impl = HostAttentionBackendImpl(
        num_heads=num_heads,
        head_size=head_size,
        scale=head_size**-0.5,
        num_kv_heads=num_kv_heads,
        sliding_window=sliding_window,
        use_nnpa=use_nnpa,
    )
    spec = SimpleNamespace(
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        dtype=torch.float32,
    )
    key_cache, value_cache = impl.allocate_pages(4, cast(AttentionSpec, spec), torch.device("cpu"))
    key_cache.normal_()
    value_cache.normal_()

    num_tokens = 4
    query = torch.randn(num_tokens, num_heads, head_size)
    key = torch.randn(num_tokens, num_kv_heads, head_size)
    value = torch.randn(num_tokens, num_kv_heads, head_size)
    output = torch.zeros(num_tokens, num_heads, head_size)
    metadata = HostAttentionMetadata(
        num_actual_tokens=num_tokens,
        query_start_loc=torch.tensor([0, 1, 4], dtype=torch.int32),
        seq_lens=torch.tensor([7, 5], dtype=torch.int32),
        block_table=torch.tensor([[0, 1], [2, 3]], dtype=torch.int32),
        slot_mapping=torch.tensor([6, 10, 11, 12], dtype=torch.int64),
        max_query_len=3,
    )
    impl.forward(None, query, key, value, (key_cache, value_cache), metadata, output)

    # Per-token oracle over the written cache: token at position p sees keys
    # [max(0, p + 1 - window), p] of its own request.
    keys = key_cache.view(2, 8, num_kv_heads, head_size)
    values = value_cache.view(2, 8, num_kv_heads, head_size)
    expected = torch.empty_like(output)
    for token, (req, pos) in enumerate([(0, 6), (1, 2), (1, 3), (1, 4)]):
        first = max(0, pos + 1 - sliding_window) if sliding_window else 0
        k = keys[req, first : pos + 1].repeat_interleave(2, dim=1).transpose(0, 1)
        v = values[req, first : pos + 1].repeat_interleave(2, dim=1).transpose(0, 1)
        expected[token] = F.scaled_dot_product_attention(
            query[token].unsqueeze(1), k, v, scale=head_size**-0.5
        ).squeeze(1)
    return output, expected


def _reference_attention(q, kt, v, mask):
    return torch.softmax(q @ kt + mask.unsqueeze(1), dim=-1) @ v


@pytest.mark.parametrize("sliding_window", [None, 3])
def test_nnpa_rows_match_oracle_with_reference_kernel(monkeypatch, sliding_window):
    # Checks the row expansion, GQA stacking and masks around the zDNN op
    # on any host by standing a torch reference in for the kernel.
    monkeypatch.setattr(host_attn, "nnpa_attention_available", lambda: True)
    monkeypatch.setattr(host_attn, "nnpa_attention", _reference_attention)
    actual, expected = _run_mixed_batch(use_nnpa=True, sliding_window=sliding_window)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def _run_single_decode(sliding_window: int | None):
    # One request decoding one token after 5 cached ones: takes the
    # single-row path that casts straight into the operand.
    torch.manual_seed(0)
    num_heads, num_kv_heads, head_size, block_size = 4, 2, 8, 4
    impl = HostAttentionBackendImpl(
        num_heads=num_heads,
        head_size=head_size,
        scale=head_size**-0.5,
        num_kv_heads=num_kv_heads,
        sliding_window=sliding_window,
        use_nnpa=True,
    )
    spec = SimpleNamespace(
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        dtype=torch.float32,
    )
    key_cache, value_cache = impl.allocate_pages(2, cast(AttentionSpec, spec), torch.device("cpu"))
    key_cache.normal_()
    value_cache.normal_()

    query = torch.randn(1, num_heads, head_size)
    key = torch.randn(1, num_kv_heads, head_size)
    value = torch.randn(1, num_kv_heads, head_size)
    output = torch.zeros(1, num_heads, head_size)
    metadata = HostAttentionMetadata(
        num_actual_tokens=1,
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
        seq_lens=torch.tensor([6], dtype=torch.int32),
        block_table=torch.tensor([[0, 1]], dtype=torch.int32),
        slot_mapping=torch.tensor([5], dtype=torch.int64),
        max_query_len=1,
    )
    impl.forward(None, query, key, value, (key_cache, value_cache), metadata, output)

    keys = key_cache.view(1, 8, num_kv_heads, head_size)
    values = value_cache.view(1, 8, num_kv_heads, head_size)
    first = max(0, 6 - sliding_window) if sliding_window else 0
    k = keys[0, first:6].repeat_interleave(2, dim=1).transpose(0, 1)
    v = values[0, first:6].repeat_interleave(2, dim=1).transpose(0, 1)
    expected = F.scaled_dot_product_attention(
        query[0].unsqueeze(1), k, v, scale=head_size**-0.5
    ).squeeze(1)
    return output[0], expected


@pytest.mark.parametrize("sliding_window", [None, 3])
def test_nnpa_single_decode_matches_oracle(monkeypatch, sliding_window):
    monkeypatch.setattr(host_attn, "nnpa_attention_available", lambda: True)
    monkeypatch.setattr(host_attn, "nnpa_attention", _reference_attention)
    actual, expected = _run_single_decode(sliding_window)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not nnpa_attention_available(), reason="zDNN NNPA is unavailable")
@pytest.mark.parametrize("sliding_window", [None, 3])
def test_nnpa_attention_matches_oracle(sliding_window):
    actual, expected = _run_mixed_batch(use_nnpa=True, sliding_window=sliding_window)
    # DLFLOAT16 keeps about 9 mantissa bits through every stage.
    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(not nnpa_attention_available(), reason="zDNN NNPA is unavailable")
def test_zdnn_attention_kernel_matches_torch_beyond_stick_sizes():
    # W and D cross the 64-column stick and G is not a multiple of the
    # 32-row stick, so this exercises the padded layouts.
    torch.manual_seed(0)
    stacks, group, head_size, width = 5, 3, 128, 300
    q = torch.randn(stacks, group, head_size) * head_size**-0.5
    kt = torch.randn(stacks, head_size, width)
    v = torch.randn(stacks, width, head_size)
    mask = torch.zeros(stacks, width)
    mask[:, 250:] = -30000.0
    actual = nnpa_attention(q, kt, v, mask)
    torch.testing.assert_close(actual, _reference_attention(q, kt, v, mask), atol=2e-2, rtol=2e-2)
