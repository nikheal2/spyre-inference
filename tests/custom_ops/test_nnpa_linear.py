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
    pack_nnpa_weight,
)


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
