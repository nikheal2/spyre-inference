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

import pytest
import torch
import torch.nn.functional as F

from spyre_inference.custom_ops.nnpa_linear import (
    nnpa_linear_available,
    nnpa_linear_forward,
    nnpa_linear_forward_gated,
    nnpa_linear_forward_normed,
    pack_nnpa_weight,
)


def _normed_ref(x, w, wn, eps):
    h = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)
    return (h * wn.float()) @ w.float().t()


@pytest.mark.skipif(not nnpa_linear_available(), reason="zDNN NNPA is unavailable")
def test_zdnn_linear_matches_torch_for_unaligned_m_and_large_n():
    # M is not a multiple of the 32-row stick, and N is wider than one zDNN
    # column chunk, so this exercises padding and N splitting.
    weight = torch.randn(8192, 2560, dtype=torch.float16)
    bias = torch.randn(8192, dtype=torch.float16)
    x = torch.randn(3, 2560, dtype=torch.float16)

    packed = pack_nnpa_weight(weight, bias)
    actual = nnpa_linear_forward(x, packed, 8192)
    expected = F.linear(x, weight, bias)

    torch.testing.assert_close(actual, expected, atol=1.0, rtol=0.02)


@pytest.mark.skipif(not nnpa_linear_available(), reason="zDNN NNPA is unavailable")
def test_zdnn_normed_linear_folds_rmsnorm():
    torch.manual_seed(0)
    M, K, N, eps = 3, 2560, 2048, 1e-5
    x = torch.randn(M, K, dtype=torch.float16)
    norm = torch.rand(K, dtype=torch.float16) + 0.5
    weight = torch.randn(N, K, dtype=torch.float16) * 0.02

    packed = pack_nnpa_weight(weight, None, norm)
    actual = nnpa_linear_forward_normed(x, packed, N, eps)
    expected = _normed_ref(x, weight, norm, eps).to(torch.float16)

    torch.testing.assert_close(actual, expected, atol=0.2, rtol=0.03)


@pytest.mark.skipif(not nnpa_linear_available(), reason="zDNN NNPA is unavailable")
def test_zdnn_gated_linear_fuses_silu():
    torch.manual_seed(0)
    M, K, H, eps = 3, 2560, 2048, 1e-5
    x = torch.randn(M, K, dtype=torch.float16)
    norm = torch.rand(K, dtype=torch.float16) + 0.5
    gate = torch.randn(H, K, dtype=torch.float16) * 0.02
    up = torch.randn(H, K, dtype=torch.float16) * 0.02

    packed = pack_nnpa_weight(torch.cat([gate, up], 0), None, norm)
    actual = nnpa_linear_forward_gated(x, packed, 2 * H, eps)

    h = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)
    h = h * norm.float()
    expected = (F.silu(h @ gate.float().t()) * (h @ up.float().t())).to(torch.float16)
    torch.testing.assert_close(actual, expected, atol=0.2, rtol=0.03)
