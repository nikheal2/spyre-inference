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

"""Host-resident linear layers that offload their matmuls to the NNPA via zDNN.

The draft model loaded by the NNPA speculator stays on the host: its weights, KV
cache, normalization and RoPE never enter a Spyre or NNPA tensor. The linear
projections call zDNN, which packs each ``[out, in]`` weight once and then runs
``x [tokens, in] @ Wᵀ``. The zDNN kernel keeps the weight packed and runs every
row count, including the short decode batches, on the NNPA. With
``draft_attention='nnpa'`` the host attention backend also calls
:func:`nnpa_attention`.
"""

from typing import cast

import torch
from vllm.model_executor.layers.linear import UnquantizedLinearMethod


def _ensure_extension() -> None:
    ops = getattr(torch.ops, "_spyre_zdnn", None)
    if ops is not None and hasattr(ops, "zdnn_is_available"):
        return
    try:
        import spyre_inference._C_ZDNN  # noqa: F401  # ty: ignore[unresolved-import]
    except ImportError:
        return


def nnpa_linear_available() -> bool:
    """True when ``spyre_inference._C`` was built against zDNN and the NNPA exists."""
    _ensure_extension()
    ops = getattr(torch.ops, "_spyre_zdnn", None)
    if ops is None or not hasattr(ops, "zdnn_is_available"):
        return False
    return bool(ops.zdnn_is_available())


def nnpa_attention_available() -> bool:
    return nnpa_linear_available() and hasattr(torch.ops._spyre_zdnn, "zdnn_attention")


def nnpa_attention(
    q: torch.Tensor, kt: torch.Tensor, v: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Stacked ``softmax(q @ kt + mask) @ v`` on the NNPA.

    ``q`` is ``[S, G, D]`` and already scaled, ``kt`` ``[S, D, W]``, ``v``
    ``[S, W, D]`` and ``mask`` ``[S, W]`` an additive bias; all fp32.
    """
    return torch.ops._spyre_zdnn.zdnn_attention(q, kt, v, mask)


def pack_nnpa_weight(weight: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
    """Pack a host ``[out, in]`` weight and optional bias once for repeated GEMMs."""
    if not nnpa_linear_available():
        raise RuntimeError("zDNN NNPA linear is unavailable")
    return torch.ops._spyre_zdnn.zdnn_convert_weight_packed(weight.detach().contiguous(), bias)


def nnpa_linear_forward(x: torch.Tensor, packed: torch.Tensor, out_features: int) -> torch.Tensor:
    """``x @ Wᵀ + b`` with ``packed`` from :func:`pack_nnpa_weight`."""
    shape = x.shape[:-1]
    flat = x.reshape(-1, x.shape[-1]).contiguous()
    out = torch.empty((flat.shape[0], out_features), dtype=x.dtype, device=x.device)
    torch.ops._spyre_zdnn.zdnn_weight_packed_linear(out, flat, packed, out_features)
    return out.view(*shape, out_features)


class NnpaLinearMethod(UnquantizedLinearMethod):
    """Unquantized linear method whose matmul runs through the zDNN NNPA kernel."""

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        super().process_weights_after_loading(layer)
        if not nnpa_linear_available():
            raise RuntimeError(
                "NnpaLinearMethod requires spyre_inference._C built with zDNN and an NNPA device"
            )

        weight = cast(torch.Tensor, layer.weight).detach()
        # The Spyre linear methods store Wᵀ in ``weight``; the LM head keeps the
        # checkpoint layout and writes a separate ``padded_weight_t``.
        is_lm_head = hasattr(layer, "padded_weight_t")
        if is_lm_head:
            padded = cast(torch.Tensor, layer.padded_weight_t)
            if padded.shape[0] == weight.shape[1]:
                delattr(layer, "padded_weight_t")
        elif getattr(layer, "spyre_row_padding", None) is not None:
            weight = weight.t().contiguous()

        weight = weight.contiguous()
        bias = cast(torch.Tensor | None, getattr(layer, "bias", None))
        # Logits routinely exceed fp16's range; run the LM head in fp32 so the
        # zDNN output unstick cannot saturate them. Hidden-state projections
        # stay in the model dtype.
        compute_dtype = torch.float32 if is_lm_head else weight.dtype
        weight = weight.to(compute_dtype)
        if bias is not None:
            bias = bias.to(compute_dtype)
        packed = torch.ops._spyre_zdnn.zdnn_convert_weight_packed(weight, bias)
        if hasattr(layer, "nnpa_packed_weight"):
            delattr(layer, "nnpa_packed_weight")
        layer.register_buffer("nnpa_packed_weight", packed, persistent=False)
        layer.nnpa_out_features = weight.shape[0]
        layer.nnpa_compute_dtype = compute_dtype

        # The packed tensor is the only copy the forward reads. Keep the LM-head
        # parameter, which may be tied to the embedding matrix.
        if not is_lm_head and not getattr(layer, "tied", False):
            weight_param = cast(torch.Tensor, layer.weight)
            weight_param.data = torch.empty(0, dtype=weight_param.dtype)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if x.device.type != "cpu":
            raise RuntimeError(f"NnpaLinearMethod expects a host activation, got {x.device}")
        packed = cast(torch.Tensor, layer.nnpa_packed_weight)
        out_features = cast(int, layer.nnpa_out_features)
        compute_dtype = cast(torch.dtype, getattr(layer, "nnpa_compute_dtype", x.dtype))
        if x.dtype != compute_dtype:
            x = x.to(compute_dtype)
        return nnpa_linear_forward(x, packed, out_features)
