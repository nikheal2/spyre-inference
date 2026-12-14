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

"""MRV2 standalone AR speculator with the draft executed on the host and its
linears offloaded to the NNPA through zDNN.

The draft is a normal vLLM model loaded on the host. Every module that spyre-
inference replaces out of tree is retyped to its upstream implementation, the
attention layers get the plain-PyTorch paged backend, and every linear gets
``NnpaLinearMethod``. Only integer token ids leave the draft; the target stays
on Spyre.
"""

from __future__ import annotations

import contextlib
import os
from typing import Any, Iterator

import torch
import torch.nn as nn
from vllm.config import VllmConfig, replace
from vllm.config.compilation import CUDAGraphMode
from vllm.logger import init_logger
from vllm.model_executor.layers.attention.attention import Attention
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.model_loader import get_model
from vllm.v1.attention.backend import AttentionType
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.spec_decode.standalone_ar import speculator as standalone_ar

from spyre_inference.custom_ops.nnpa_linear import NnpaLinearMethod
from spyre_inference.v1.attention.backends.host_attn import (
    HostAttentionBackend,
    HostAttentionBackendImpl,
)
from spyre_inference.v1.spec_decode.config import draft_attention_on_nnpa

logger = init_logger(__name__)


def _size_host_threads(vllm_config: VllmConfig) -> None:
    """Give the rank that runs the host draft a real share of the host CPUs.

    Spyre's ``configure_threading`` divides the host core budget across the TP
    workers (16 cores / 4 workers -> 4 threads each). Only rank 0 executes the
    draft ``propose``; the other ranks just broadcast its result, so they leave
    their host CPUs idle. A 3B decode on 4 threads is memory-bound and starves,
    while the box has ~16 usable cores. Raise the pool on the draft rank only,
    so the other workers keep their small pools and do not oversubscribe it.
    ``SPYRE_DRAFT_THREADS`` overrides the default (half the physical cores).
    """
    try:
        available = len(os.sched_getaffinity(0))
    except AttributeError:
        available = os.cpu_count() or torch.get_num_threads()
    current = torch.get_num_threads()
    target = int(os.environ.get("SPYRE_DRAFT_THREADS", "0")) or max(current, available // 2)
    target = min(target, available) if available else target
    rank = getattr(vllm_config.parallel_config, "rank", 0)
    logger.info(
        "host draft rank=%d torch_threads=%d target=%d cpu_count=%s affinity=%d OMP_NUM_THREADS=%s",
        rank,
        current,
        target,
        os.cpu_count(),
        available,
        os.environ.get("OMP_NUM_THREADS"),
    )
    if rank == 0 and target > current:
        torch.set_num_threads(target)


class _SingleTPGroup:
    """A one-rank TP view for building the unsharded draft model."""

    world_size = 1
    rank_in_group = 0
    ranks = (0,)
    cpu_group = None
    device_group = None
    local_rank = 0

    def all_reduce(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        return x

    def all_gather(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> list[torch.Tensor]:
        return [x]

    def broadcast(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        return x


@contextlib.contextmanager
def _single_tp() -> Iterator[None]:
    """Build the draft without the target's TP sharding.

    vLLM's parallel layers read the process-wide TP group, not the draft's
    ``ParallelConfig``. The draft is replicated on every target rank, so the
    layers must see a one-rank group while they are constructed; after that the
    layers hold ``tp_size=1`` and perform no collectives.
    """
    import vllm.distributed.parallel_state as parallel_state

    original = parallel_state.get_tp_group
    parallel_state.get_tp_group = lambda: _SingleTPGroup()  # type: ignore[assignment]
    try:
        yield
    finally:
        parallel_state.get_tp_group = original


def _host_class(cls: type[nn.Module]) -> type[nn.Module] | None:
    for base in cls.__mro__[1:]:
        if base.__module__.startswith("spyre_inference"):
            continue
        if issubclass(base, nn.Module):
            return base
    return None


def _hostify_attention(model: nn.Module, use_nnpa: bool) -> None:
    for module in list(model.modules()):
        if not isinstance(module, Attention):
            continue
        old = module.impl
        if isinstance(old, HostAttentionBackendImpl):
            continue
        module.attn_backend = HostAttentionBackend
        # The host model has no vLLM PrivateUse1 kernels; call the Python
        # attention function directly instead of the registered torch op.
        module.use_direct_call = True
        module.impl = HostAttentionBackendImpl(
            num_heads=old.num_heads,
            head_size=old.head_size,
            scale=old.scale,
            num_kv_heads=old.num_kv_heads,
            alibi_slopes=getattr(old, "alibi_slopes", None),
            sliding_window=getattr(old, "sliding_window", None),
            kv_cache_dtype=getattr(old, "kv_cache_dtype", "auto"),
            logits_soft_cap=getattr(old, "logits_soft_cap", None),
            attn_type=getattr(old, "attn_type", AttentionType.DECODER),
            kv_sharing_target_layer_name=getattr(old, "kv_sharing_target_layer_name", None),
            sinks=getattr(old, "sinks", None),
            use_nnpa=use_nnpa,
        )


def _fold_granite_norms(model: nn.Module) -> None:
    """Fold each Granite layer's pre-norm into the projection that reads it.

    For a decoder layer with the plain Granite pattern -- separate
    ``input_layernorm`` / ``post_attention_layernorm`` feeding a bias-free
    ``qkv_proj`` / ``gate_up_proj`` -- the RMSNorm's per-channel weight is folded
    into the linear weight at pack time and its per-row 1/rms into the linear's
    output. The norm modules become identities, and the MLP's ``SiluAndMul``
    folds into the gated projection.
    """
    for module in list(model.modules()):
        inorm = getattr(module, "input_layernorm", None)
        post = getattr(module, "post_attention_layernorm", None)
        attn = getattr(module, "self_attn", None)
        mlp = getattr(module, "mlp", None)
        if inorm is None or post is None or attn is None or mlp is None:
            continue
        qkv = getattr(attn, "qkv_proj", None)
        gu = getattr(mlp, "gate_up_proj", None)
        if qkv is None or gu is None or not hasattr(mlp, "act_fn"):
            continue
        if getattr(qkv, "bias", None) is not None or getattr(gu, "bias", None) is not None:
            continue
        if not (hasattr(inorm, "weight") and hasattr(post, "weight")):
            continue
        qkv.nnpa_fold_scale = inorm.weight.detach().clone()
        qkv.nnpa_fold_eps = float(inorm.variance_epsilon)
        gu.nnpa_fold_scale = post.weight.detach().clone()
        gu.nnpa_fold_eps = float(post.variance_epsilon)
        gu.nnpa_gated = True
        module.input_layernorm = nn.Identity()
        module.post_attention_layernorm = nn.Identity()
        mlp.act_fn = nn.Identity()


def hostify_draft(
    model: nn.Module, nnpa_attention: bool = False, fold_norms: bool = False
) -> nn.Module:
    """Turn a vLLM draft built through Spyre's OOT hooks into a host model."""
    for module in list(model.modules()):
        cls = type(module)
        if not cls.__module__.startswith("spyre_inference.custom_ops"):
            continue
        host = _host_class(cls)
        if host is not None:
            module.__class__ = host
            # CustomOp binds its dispatch target at __init__; rebind it to the
            # retyped class so it reaches forward_native instead of forward_oot.
            if hasattr(module, "_forward_method"):
                module._forward_method = module.dispatch_forward(  # type: ignore[attr-defined]
                    compile_native=False
                )

    model.to(device="cpu")
    model.eval()
    if fold_norms:
        _fold_granite_norms(model)

    for module in list(model.modules()):
        if isinstance(module, (LinearBase, ParallelLMHead)):
            module.quant_method = NnpaLinearMethod()
            module.quant_method.process_weights_after_loading(module)

    _hostify_attention(model, nnpa_attention)
    return model


def _torch_prepare_prefill_inputs(
    input_buffers,
    input_batch,
    last_sampled: torch.Tensor,
    num_rejected: torch.Tensor,
    expanded_input_ids: torch.Tensor,
    expanded_positions: torch.Tensor,
    last_token_indices: torch.Tensor,
    max_num_reqs: int,
    max_model_len: int,
) -> int:
    """Host equivalent of standalone AR's Triton prefill-input kernel."""
    num_reqs = input_batch.num_reqs
    qsl = input_batch.query_start_loc.tolist()
    seq_lens = input_batch.seq_lens.tolist()
    rejected = num_rejected.reshape(-1).tolist()
    sampled = last_sampled.reshape(-1).tolist()
    idx_mapping = input_batch.idx_mapping.reshape(-1).tolist()
    input_ids = input_batch.input_ids.tolist()
    positions = input_batch.positions.tolist()

    for req in range(num_reqs):
        q_start, q_next = int(qsl[req]), int(qsl[req + 1])
        seq_len = int(seq_lens[req])
        num_valid = q_next - q_start - int(rejected[req])
        out_start = q_start + req
        total_out = q_next - q_start + 1
        start_pos = int(positions[q_start])
        correction = int(sampled[idx_mapping[req]])
        for j in range(total_out):
            out_idx = out_start + j
            if j < num_valid:
                token = int(input_ids[q_start + j])
            elif j == num_valid:
                token = correction
            else:
                token = 0
            expanded_input_ids[out_idx] = token
            expanded_positions[out_idx] = min(start_pos + j, max_model_len - 1)
        last_token_indices[req] = out_start + num_valid
        input_buffers.query_start_loc[req] = out_start
        input_buffers.seq_lens[req] = min(seq_len + 1, max_model_len)

    total_expanded = input_batch.num_tokens + num_reqs
    input_buffers.query_start_loc[num_reqs] = total_expanded
    input_buffers.query_start_loc[num_reqs + 1 :] = total_expanded
    input_buffers.seq_lens[num_reqs:] = 0
    last_token_indices[num_reqs:] = 0
    return total_expanded


class _EagerDraftBatchDispatch:
    """Stand-in for a CUDA-graph manager: the draft runs every step eagerly.

    Upstream's speculator always asks a cudagraph manager to size the batch and
    dispatches its prefill/decode through ``dispatch_cg_and_sync_dp``. Spyre has
    no CUDA graphs, so this returns an eager descriptor and never replays."""

    def dispatch(
        self,
        num_reqs: int,
        num_tokens: int,
        uniform_token_count: int | None,
        num_active_loras: int = 0,
        max_query_len: int | None = None,
    ) -> BatchExecutionDescriptor:
        return BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.NONE,
            num_tokens=num_tokens,
            num_reqs=num_reqs,
            num_active_loras=num_active_loras,
        )

    def specialize_spec_tokens(
        self, desc: BatchExecutionDescriptor, num_speculative_tokens: int
    ) -> BatchExecutionDescriptor:
        return desc

    def run_pw_graph(self, *args: Any, **kwargs: Any) -> None:
        raise AssertionError("the Spyre draft does not replay CUDA graphs")

    def run_fullgraph(self, *args: Any, **kwargs: Any) -> None:
        raise AssertionError("the Spyre draft does not replay CUDA graphs")


class SpyreNnpaDraftSpeculator(standalone_ar.StandaloneARSpeculator):
    """Standalone AR draft on the host, with its linears on the NNPA."""

    def __init__(self, vllm_config: VllmConfig, device: torch.device) -> None:
        _size_host_threads(vllm_config)
        super().__init__(vllm_config, device)
        self._tp_group: Any = None
        self._tp_rank = 0
        self._tp_size = 1
        self._tp_src = 0
        self._draft_vllm_config: VllmConfig | None = None

    @property
    def attn_vllm_config(self) -> VllmConfig:
        assert self._draft_vllm_config is not None
        return self._draft_vllm_config

    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
        # Upstream builds CUDA-graph managers here; Spyre runs the draft eagerly,
        # so install stubs that dispatch an eager batch descriptor instead.
        self.prefill_cudagraph_manager = _EagerDraftBatchDispatch()  # ty: ignore[invalid-assignment]
        self.decode_cudagraph_manager = _EagerDraftBatchDispatch()  # ty: ignore[invalid-assignment]

    def capture(self) -> None:
        pass

    def _prefill(self, *args: Any, **kwargs: Any):
        # Upstream looks the kernel up at call time. Patch it only for this
        # call so importing this module does not change another speculator.
        original = standalone_ar.prepare_prefill_inputs
        standalone_ar.prepare_prefill_inputs = _torch_prepare_prefill_inputs
        try:
            return super()._prefill(*args, **kwargs)
        finally:
            standalone_ar.prepare_prefill_inputs = original

    def load_draft_model(
        self, target_model: nn.Module, target_attn_layer_names: set[str]
    ) -> nn.Module:
        spec = self.speculative_config
        assert spec is not None
        cache_config = self.vllm_config.cache_config
        if spec.kv_cache_dtype is not None:
            cache_config = replace(cache_config, cache_dtype=spec.kv_cache_dtype)

        draft_parallel = replace(
            spec.draft_parallel_config,
            tensor_parallel_size=1,
            rank=self.vllm_config.parallel_config.rank,
        )
        draft_vllm_config = replace(
            self.vllm_config,
            model_config=self.draft_model_config,
            quant_config=None,
            cache_config=cache_config,
            parallel_config=draft_parallel,
        )
        draft_vllm_config.parallel_config.data_parallel_index = (
            self.vllm_config.parallel_config.data_parallel_index
        )
        self._draft_vllm_config = draft_vllm_config

        from vllm.compilation.backends import set_model_tag

        with set_model_tag("draft_model"), _single_tp():
            model = get_model(vllm_config=draft_vllm_config, prefix="draft_model")
        archs = self.draft_model_config.architectures or []
        fold_norms = any("GraniteForCausalLM" in a for a in archs)
        return hostify_draft(model, draft_attention_on_nnpa(self.vllm_config), fold_norms)

    def _tp(self) -> tuple[Any, int, int, int]:
        if self._tp_group is None:
            from vllm.distributed.parallel_state import get_tp_group

            group = get_tp_group()
            self._tp_group = group
            self._tp_rank = group.rank_in_group
            self._tp_size = group.world_size
            self._tp_src = group.ranks[0]
        return self._tp_group, self._tp_rank, self._tp_size, self._tp_src

    def propose(
        self,
        input_batch,
        attn_metadata: dict[str, Any],
        slot_mappings: dict[str, torch.Tensor],
        last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        last_sampled: torch.Tensor,
        next_prefill_tokens: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        dp_sync_state: Any = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
        is_profile: bool = False,
        num_speculative_tokens: int | None = None,
    ) -> torch.Tensor:
        num_reqs = input_batch.num_reqs
        tp_group, tp_rank, tp_size, tp_src = self._tp()
        if tp_size > 1 and tp_rank != 0:
            out = self.draft_tokens[:num_reqs]
            torch.distributed.broadcast(out, src=tp_src, group=tp_group.cpu_group)
            return out
        out = super().propose(
            input_batch=input_batch,
            attn_metadata=attn_metadata,
            slot_mappings=slot_mappings,
            last_hidden_states=last_hidden_states,
            aux_hidden_states=aux_hidden_states,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
            last_sampled=last_sampled,
            next_prefill_tokens=next_prefill_tokens,
            temperature=temperature,
            seeds=seeds,
            dp_sync_state=dp_sync_state,
            dummy_run=dummy_run,
            skip_attn_for_dummy_run=skip_attn_for_dummy_run,
            mm_inputs=mm_inputs,
            is_profile=is_profile,
            num_speculative_tokens=num_speculative_tokens,
        )
        if tp_size > 1:
            torch.distributed.broadcast(out, src=tp_src, group=tp_group.cpu_group)
        return out
