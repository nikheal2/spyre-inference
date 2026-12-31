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

"""HF-format Mistral3 (e.g. Ministral-3 with ``--config-format hf``) on Spyre.

Keeps upstream's ``Mistral3ForConditionalGeneration`` model, processor and weight loading,
and replaces its HF Pixtral vision tower's blocks with the Spyre ones and wires the
``SpyreVisionEncoderMixin`` hooks through the shared Pixtral helpers.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from vllm.model_executor.models import mistral3, pixtral

from spyre_inference.models.pixtral import (
    _SpyrePixtralVision,
    fold_merge_layer,
    fold_patch_conv,
    unpermute_hf_vision_rope,
)

if TYPE_CHECKING:
    from transformers import PretrainedConfig
    from vllm.config import VllmConfig
    from vllm.engine.arg_utils import EngineArgs


def force_hf_tokenizer(engine_args: EngineArgs, hf_config: PretrainedConfig | None) -> None:
    """Use the HF tokenizer with the HF Mistral3 config path.

    vLLM's ``auto`` tokenizer mode picks mistral-common for a repo that ships
    ``tekken.json``; ``Mistral3MultiModalProcessor`` drives transformers'
    ``PixtralProcessor``, whose tokenizer maps ``[IMG]`` to the image token id while
    mistral-common does not, leaving the processor with no image placeholders.
    """
    if getattr(hf_config, "model_type", None) != "mistral3":
        return
    if getattr(engine_args, "tokenizer_mode", "auto") == "auto":
        engine_args.tokenizer_mode = "hf"


def _vision_args(config: PretrainedConfig) -> pixtral.VisionEncoderArgs:
    vision = config.vision_config
    rope_theta = (getattr(vision, "rope_parameters", None) or {}).get(
        "rope_theta", getattr(vision, "rope_theta", 10000.0)
    )
    return pixtral.VisionEncoderArgs(
        hidden_size=vision.hidden_size,
        num_channels=vision.num_channels,
        image_size=vision.image_size,
        patch_size=vision.patch_size,
        intermediate_size=vision.intermediate_size,
        num_hidden_layers=vision.num_hidden_layers,
        num_attention_heads=vision.num_attention_heads,
        rope_theta=float(rope_theta),
        image_token_id=config.image_token_index,
        adapter_bias=config.multimodal_projector_bias,
        spatial_merge_size=config.spatial_merge_size,
        add_pre_mm_projector_layer_norm=True,
        mm_projector_id="patch_merge",
    )


class SpyreMistral3ForConditionalGeneration(
    _SpyrePixtralVision, mistral3.Mistral3ForConditionalGeneration
):
    """Upstream HF Mistral3 with its Pixtral HF vision tower compiled per token budget."""

    vision_pixels_key = "pixel_values"
    _vision_tower_name = "vision_tower"

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self.vision_args = _vision_args(self.config)
        self._init_spyre_vision(prefix)

    def _vision_tower_module(self) -> nn.Module:
        return self.vision_tower

    def _has_vision_tower(self) -> bool:
        return isinstance(self.vision_tower, pixtral.PixtralHFVisionModel)

    def load_weights(self, weights) -> set[str]:
        if self._has_vision_tower():
            weights = unpermute_hf_vision_rope(weights, self.vision_args)
        return super().load_weights(weights)

    def process_weights_after_loading(self) -> None:
        if not self._has_vision_tower():
            return
        fold_patch_conv(self.vision_tower, self._patch_width)
        fold_merge_layer(self.multi_modal_projector.patch_merger.merging_layer, self._merge)

    def vision_project(self, x: torch.Tensor, taps: list[torch.Tensor]) -> torch.Tensor:
        x = x.squeeze(0)
        projector = self.multi_modal_projector
        x = projector.norm(x)
        x = self._merge_patches(x, projector.patch_merger.merging_layer)
        hidden_states, _ = projector.linear_1(x)
        hidden_states = projector.act(hidden_states)
        hidden_states, _ = projector.linear_2(hidden_states)
        return hidden_states
