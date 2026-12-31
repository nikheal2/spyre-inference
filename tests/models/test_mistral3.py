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

"""``SpyreMistral3ForConditionalGeneration``'s HF Pixtral vision pipeline against upstream.

``--config-format hf`` gives vLLM's ``Mistral3ForConditionalGeneration`` and its HF
``PixtralHFVisionModel``; the Spyre subclass swaps in the same compiled blocks as the
Mistral-format Pixtral path. These tests pin the HF weight loading (rotate-half q/k order)
and the encoder/projector math on CPU.
"""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

pixtral = pytest.importorskip("vllm.model_executor.models.pixtral")
mistral3 = pytest.importorskip("vllm.model_executor.models.mistral3")
PATCH = 7  # 3 * 7 * 7 = 147 values per patch: exercises the patch-width padding to 192
MERGE = 2


@pytest.fixture(autouse=True)
def _engine_ir_dispatch():
    """Trace vLLM IR ops such as ``RMSNorm`` inline, as the worker does under
    STOCK_TORCH_COMPILE; the wrapped op fails a layout check the engine never reaches."""
    import vllm.ir

    with vllm.ir.enable_torch_wrap(False):
        yield


def _config():
    vision = pixtral.PixtralVisionConfig(
        hidden_size=128,
        num_channels=3,
        image_size=112,
        patch_size=PATCH,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=2,  # head_dim 64
        hidden_act="silu",
        rope_parameters={"rope_type": "axial", "rope_theta": 10000.0},
    )
    return SimpleNamespace(
        vision_config=vision,
        text_config=SimpleNamespace(hidden_size=128),
        spatial_merge_size=MERGE,
        image_token_index=10,
        multimodal_projector_bias=False,
    )


def _modules(config):
    torch.manual_seed(0)
    vision = pixtral.PixtralHFVisionModel(config.vision_config, quant_config=None)
    projector = mistral3.Mistral3MultiModalProjector(
        vision_hidden_size=config.vision_config.hidden_size,
        text_hidden_size=config.text_config.hidden_size,
        spatial_merge_size=config.spatial_merge_size,
        patch_size=config.vision_config.patch_size,
        projector_hidden_act="gelu",
        multimodal_projector_bias=False,
    )
    for module in (vision, projector):
        for p in module.parameters():
            p.data.normal_(std=0.05)
        for name, p in module.named_parameters():
            if name.endswith("norm.weight") or name.endswith("ln_pre.weight"):
                p.data.add_(1.0)
    return vision, projector


def _finish_weight_loading(module: nn.Module) -> None:
    from vllm.model_executor.layers.linear import LinearBase

    for m in module.modules():
        if isinstance(m, LinearBase):
            m.quant_method.process_weights_after_loading(m)


def _hf_checkpoint(config, vision, projector) -> dict[str, torch.Tensor]:
    """HF-format keys as the checkpoint ships them: q/k in rotate-half order."""
    heads = config.vision_config.num_attention_heads
    checkpoint = {
        f"vision_tower.{name}": p.detach().clone() for name, p in vision.named_parameters()
    }
    for name, p in list(vision.named_parameters()):
        if name.endswith(".qkv_proj.weight"):
            del checkpoint[f"vision_tower.{name}"]
            base = f"vision_tower.{name.removesuffix('.qkv_proj.weight')}"
            for shard, w in zip(("q", "k", "v"), p.detach().chunk(3), strict=True):
                if shard != "v":
                    w = w.view(heads, -1, 2, w.shape[1]).transpose(1, 2).reshape(w.shape)
                checkpoint[f"{base}.{shard}_proj.weight"] = w.clone()
        elif name.endswith(".gate_up_proj.weight"):
            del checkpoint[f"vision_tower.{name}"]
            base = f"vision_tower.{name.removesuffix('.gate_up_proj.weight')}"
            for shard, w in zip(("gate", "up"), p.detach().chunk(2), strict=True):
                checkpoint[f"{base}.{shard}_proj.weight"] = w.clone()
    for name, p in projector.named_parameters():
        checkpoint[f"multi_modal_projector.{name}"] = p.detach().clone()
    return checkpoint


class _LanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.LayerNorm(8)

    def load_weights(self, weights):
        params = dict(self.named_parameters())
        loaded = set()
        for name, w in weights:
            params[name].data.copy_(w)
            loaded.add(name)
        return loaded


def _spyre_model(config, dtype=torch.float16):
    from spyre_inference.models.mistral3 import (
        SpyreMistral3ForConditionalGeneration,
        _vision_args,
    )

    model = SpyreMistral3ForConditionalGeneration.__new__(SpyreMistral3ForConditionalGeneration)
    nn.Module.__init__(model)
    model.config = config
    model.vision_args = _vision_args(config)
    model.vision_tower = pixtral.PixtralHFVisionModel(config.vision_config, quant_config=None)
    model.multi_modal_projector = mistral3.Mistral3MultiModalProjector(
        vision_hidden_size=config.vision_config.hidden_size,
        text_hidden_size=config.text_config.hidden_size,
        spatial_merge_size=config.spatial_merge_size,
        patch_size=config.vision_config.patch_size,
        projector_hidden_act="gelu",
        multimodal_projector_bias=False,
    )
    model.language_model = _LanguageModel()
    for p in model.language_model.parameters():
        nn.init.normal_(p)
    model._init_spyre_vision(prefix="")

    reference_tower, reference_projector = _modules(config)
    expected = _hf_checkpoint(config, reference_tower, reference_projector)
    expected |= {
        f"language_model.{n}": p.detach().clone()
        for n, p in model.language_model.named_parameters()
    }
    loaded = model.load_weights(expected.items())
    assert loaded == {name for name, _ in model.named_parameters()}
    _finish_weight_loading(model)
    model.process_weights_after_loading()
    return model.to(dtype), reference_tower, reference_projector


def _images() -> list[torch.Tensor]:
    torch.manual_seed(1)
    # Non-square, 96 + 24 = 120 patches: off the 64 stick, so padding slots are live.
    return [torch.randn(3, 8 * PATCH, 12 * PATCH), torch.randn(3, 6 * PATCH, 4 * PATCH)]


def _reference(tower, projector, images) -> list[torch.Tensor]:
    _finish_weight_loading(tower)
    _finish_weight_loading(projector)
    features = tower(images)
    image_sizes = [(img.shape[-2], img.shape[-1]) for img in images]
    merged = projector(torch.cat(features), image_sizes)
    return list(torch.split(merged, [f.shape[0] // MERGE**2 for f in features]))


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return torch.nn.functional.cosine_similarity(
        a.float().flatten(), b.float().flatten(), dim=0
    ).item()


@pytest.mark.parametrize("num_images", [1, 2])
def test_hf_vision_pipeline_matches_upstream(tp_group, num_images):
    config = _config()
    images = _images()[:num_images]
    model, tower, projector = _spyre_model(config)
    with torch.inference_mode():
        expected = _reference(tower, projector, images)
        actual = model.embed_multimodal(pixel_values=images)
    assert [t.shape for t in actual] == [t.shape for t in expected]
    for got, want in zip(actual, expected, strict=True):
        assert got.device.type == "cpu"
        assert _cosine(got, want) > 0.999


def test_hf_loaded_vision_weights_are_reshaped_in_place(tp_group):
    config = _config()
    model, _, _ = _spyre_model(config)
    tower, merger = model.vision_tower, model.multi_modal_projector.patch_merger
    from spyre_inference.custom_ops.conv import SpyreConv2d

    assert not isinstance(tower.patch_conv, SpyreConv2d)
    assert tower.patch_conv.weight.shape == (model._patch_width, 128)
    assert merger.merging_layer.weight.shape == (MERGE**2, 128, 128)
    names = {name for name, _ in model.named_parameters()} | {n for n, _ in model.named_buffers()}
    assert not any("spyre_patch_weight" in n or "spyre_merge_weight" in n for n in names)


def test_registry_resolves_to_spyre_class():
    from spyre_inference.models import spyre_models
    from spyre_inference.models.mistral3 import SpyreMistral3ForConditionalGeneration

    assert (
        spyre_models()["Mistral3ForConditionalGeneration"]
        == "spyre_inference.models.mistral3:SpyreMistral3ForConditionalGeneration"
    )
    assert issubclass(
        SpyreMistral3ForConditionalGeneration, mistral3.Mistral3ForConditionalGeneration
    )
