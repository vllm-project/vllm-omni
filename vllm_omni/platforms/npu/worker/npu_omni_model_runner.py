# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Omni autoregressive and generation runners on Ascend Model Runner V2.

``OmniARModelRunner`` owns the speech lifecycle (frame outputs, connectors).
``NPUModelRunner`` owns Ascend input state (``AscendRequestState``,
``AscendInputBuffers``, ``AscendInputBatch``) and puts ``attn_state`` plus
``seq_lens_np`` on that batch. The model's NPU state reads those fields when
it builds attention metadata, and the forward runs under
``set_ascend_forward_context`` so MoE communication and Ascend attention see
the same step.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

import numpy as np
from vllm.logger import init_logger
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.worker.gpu import model_runner as gpu_runner
from vllm_ascend.worker.v2 import model_runner as ascend_runner
from vllm_ascend.worker.v2.model_runner import NPUModelRunner

from vllm_omni.worker.ngram_adapter import (
    add_ngram_single_token_graphs,
    scheduler_ngram_factory,
    use_scheduler_ngram,
)
from vllm_omni.worker.omni_ar_model_runner import OmniARModelRunner
from vllm_omni.worker.omni_model_runner import OmniGPUModelRunner

if TYPE_CHECKING:
    from vllm.config import CompilationConfig
    from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm_ascend.worker.v2.input_batch import AscendInputBuffers

    from vllm_omni.distributed.omni_connectors.utils.kv_utils import LayerKV

logger = init_logger(__name__)


def _bound_kv_caches_for_transfer(
    static_forward_context: Mapping[str, AttentionLayerBase],
    kv_cache_config: KVCacheConfig,
    shared_kv_cache_layers: Mapping[str, str],
) -> list[LayerKV]:
    """Export logical attention layers, preserving each bound Ascend K/V pair.

    MRv2's flat ``kv_caches`` list is for page copying: Ascend contributes K
    and V as separate entries. Attention bindings retain both the pairing and
    the logical layer order, including layers that share another layer's KV.
    """
    names = {name for group in kv_cache_config.kv_cache_groups for name in group.layer_names}
    names.update(shared_kv_cache_layers)
    return [
        tuple(layer.kv_cache) if isinstance(layer.kv_cache, list) else layer.kv_cache
        for name, layer in static_forward_context.items()
        if name in names
    ]


# GPUModelRunner initializes a speculator first. NPUModelRunner rebuilds
# it with Ascend request state. Each constructor imports its own factory.
gpu_runner.init_speculator = scheduler_ngram_factory(gpu_runner.init_speculator)
ascend_runner.init_speculator = scheduler_ngram_factory(ascend_runner.init_speculator)


def _call_without_unknown_kwargs(function: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Drop keyword arguments ``function`` does not accept.

    vLLM 0.32 takes graph-support info as ``additional_attn_cg_support``.
    vLLM-Ascend v0.30 also passed ``attn_cg_support``, a different object
    (the narrowed backend support). That name is obsolete and is dropped.
    Renaming it onto ``additional_attn_cg_support`` would overwrite the tuple
    the caller already passes under the accepted name.
    """
    import inspect

    accepted = inspect.signature(function).parameters
    if any(parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in accepted.values()):
        return function(*args, **kwargs)
    return function(*args, **{name: value for name, value in kwargs.items() if name in accepted})


def _install_pcp_partition_stub() -> None:
    """No-op PCP partition when this vLLM build has no helper.

    Ascend's V2 ``prepare_inputs`` always calls
    ``pcp.maybe_partition_pcp_batch``. Drama 3 does not use prefill context
    parallel, so returning the batch unchanged is the right behavior when the
    helper is absent.
    """
    import vllm.v1.worker.gpu.model_runner as model_runner

    pcp = getattr(model_runner, "pcp", None)
    if pcp is None or hasattr(pcp, "maybe_partition_pcp_batch"):
        return

    def maybe_partition_pcp_batch(pcp_manager: Any, input_batch: Any, batch_desc: Any = None) -> Any:
        del pcp_manager, batch_desc
        return input_batch

    pcp.maybe_partition_pcp_batch = maybe_partition_pcp_batch


def v2_extra_forward_attr(ctx: Any, name: str, extra_attrs: tuple[str, ...]) -> Any:
    """Read an Ascend extra from the V2 dict, then from the context object.

    ``set_ascend_forward_context`` assigns ``moe_comm_type`` on the forward
    context. Model Runner V2's proxy only consults ``additional_kwargs``, so
    expert-parallel MoE sees no communication method while an ACL graph is
    captured and aborts. A value stored in the dict still wins.
    """
    if name not in extra_attrs:
        raise AttributeError(
            f"{name} is not extra forward context attribute, please get/set it from vllm's _forward_context directly."
        )
    extra = getattr(ctx, "additional_kwargs", None)
    if isinstance(extra, dict) and name in extra:
        return extra[name]
    return getattr(ctx, name, None)


def resolve_registered_moe_comm_method(
    methods: dict[tuple[Any, tuple[int, ...]], Any],
    moe_comm_type: Any,
    expert_shape: tuple[int, ...],
) -> Any:
    """Find the comm implementation for this expert shape.

    The forward context asks before it has a layer, so the shape is ``(0, 0)``.
    One registered shape for that communication type is unambiguous. Several
    shapes stay unresolved and the layer looks itself up with its own config.
    """
    found = methods.get((moe_comm_type, expert_shape))
    if found is not None or expert_shape != (0, 0):
        return found
    matches = [method for (comm_type, _shape), method in methods.items() if comm_type == moe_comm_type]
    if len(matches) == 1:
        return matches[0]
    return None


def _install_v2_moe_comm_context() -> None:
    """Let V2 reads see MoE fields assigned on the forward context."""
    import vllm_ascend.ops.fused_moe.moe_comm_method as moe_comm
    from vllm_ascend.ascend_forward_context import _ExtraForwardContextProxy

    if not getattr(_ExtraForwardContextProxy.__getattr__, "_omni_moe_comm_fallback", False):
        extra_attrs = _ExtraForwardContextProxy.extra_attrs

        def _proxy_getattr(self: Any, name: str) -> Any:
            return v2_extra_forward_attr(self._ctx(), name, extra_attrs)

        _proxy_getattr._omni_moe_comm_fallback = True  # type: ignore[attr-defined]
        _ExtraForwardContextProxy.__getattr__ = _proxy_getattr  # type: ignore[method-assign]

    if getattr(moe_comm.get_moe_comm_method, "_omni_shape_fallback", False):
        return
    original = moe_comm.get_moe_comm_method

    def get_moe_comm_method(moe_comm_type: Any, moe_config: Any = None) -> Any:
        resolved = original(moe_comm_type, moe_config)
        if resolved is not None or moe_config is not None:
            return resolved
        return resolve_registered_moe_comm_method(moe_comm._MoECommMethods, moe_comm_type, (0, 0))

    get_moe_comm_method._omni_shape_fallback = True  # type: ignore[attr-defined]
    moe_comm.get_moe_comm_method = get_moe_comm_method


def _default_ascend_decode_graph_flag() -> None:
    """Ascend's input batch predates vLLM's required ``decode_graph_eligible``."""
    from vllm_ascend.worker.v2.input_batch import AscendInputBatch

    init = AscendInputBatch.__init__
    if getattr(init, "_omni_default_graph_flag", False):
        return

    def wrapped(self, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("decode_graph_eligible", False)
        init(self, *args, **kwargs)

    wrapped._omni_default_graph_flag = True  # type: ignore[attr-defined]
    AscendInputBatch.__init__ = wrapped  # type: ignore[method-assign]


class NPUOmniV2RunnerMixin:
    """Ascend input buffers, batches and forward context for Omni V2 runners."""

    input_buffers: AscendInputBuffers
    compilation_config: CompilationConfig
    kv_cache_config: KVCacheConfig

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        from vllm_omni.platforms.npu.mamba_compat import apply_fast_gdn_state_index_patch

        _default_ascend_decode_graph_flag()
        _install_pcp_partition_stub()
        _install_v2_moe_comm_context()
        apply_fast_gdn_state_index_patch()
        super().__init__(*args, **kwargs)

    def prepare_inputs(
        self,
        scheduler_output: Any,
        batch_req_state: Any,
        batch_desc: Any,
        num_active_loras: int = 0,
    ) -> Any:
        # vLLM 0.32's Ascend batch builder takes the LoRA count itself.
        return NPUModelRunner.prepare_inputs(
            self,
            scheduler_output,
            batch_req_state,
            batch_desc,
            num_active_loras,
        )

    def _make_dummy_input_batch(
        self,
        num_reqs: int,
        num_tokens: int,
        *,
        max_query_len: int | None,
        is_padding: bool,
    ) -> Any:
        del is_padding  # Ascend's dummy batch marks itself and fills seq_lens_np.
        from vllm_ascend.worker.v2.input_batch import AscendInputBatch

        return AscendInputBatch.make_dummy(
            num_reqs,
            num_tokens,
            self.input_buffers,
            max_query_len=max_query_len,
        )

    def _forward_context(self, attn_metadata: Any, vllm_config: Any, **kwargs: Any):
        from vllm_ascend.ascend_forward_context import set_ascend_forward_context

        if "cudagraph_runtime_mode" in kwargs:
            kwargs["aclgraph_runtime_mode"] = kwargs.pop("cudagraph_runtime_mode")
        # Slot maps live in the Ascend attention metadata, not this context.
        kwargs.pop("slot_mapping", None)
        kwargs.pop("is_padding", None)
        kwargs.setdefault("model_instance", getattr(self, "model", None))
        return set_ascend_forward_context(attn_metadata, vllm_config, **kwargs)

    def initialize_kv_cache(self, kv_cache_config: Any, *args: Any, **kwargs: Any) -> None:
        import vllm.v1.worker.gpu.model_runner as model_runner

        original = model_runner.maybe_create_adaptive_verification_manager

        def _compatible(*call_args: Any, **call_kwargs: Any) -> Any:
            return _call_without_unknown_kwargs(original, *call_args, **call_kwargs)

        model_runner.maybe_create_adaptive_verification_manager = _compatible
        try:
            NPUModelRunner.initialize_kv_cache(self, kv_cache_config, *args, **kwargs)
        finally:
            model_runner.maybe_create_adaptive_verification_manager = original
        self._omni_kv_caches_for_transfer = _bound_kv_caches_for_transfer(
            self.compilation_config.static_forward_context,
            self.kv_cache_config,
            getattr(self, "shared_kv_cache_layers", {}),
        )

    def _close_omni_aux_output(self) -> None:
        """V1 aux-output streams are not used by this runner."""


def _install_sliced_prompt_logprobs(worker: Any) -> None:
    """Compute prompt logits only for rows at or after ``prompt_logprob_start``.

    Upstream ``PromptLogprobsWorker.compute_prompt_logprobs`` evaluates
    ``logits_fn`` across every scheduled token in the batch before slicing to
    ``[prompt_logprob_start, end_idx)``. When requests only score a short suffix
    (e.g. one-pass greedy verbatim verification), gathering only the scored
    rows avoids ~7-8x redundant LM-head GEMM, TP all-gather, and top-k work.
    """
    if worker is None or getattr(worker, "_omni_sliced_prompt_logprobs", False):
        return
    if not all(
        hasattr(worker, attr)
        for attr in (
            "uses_prompt_logprobs",
            "num_prompt_logprobs",
            "prompt_logprob_start",
            "in_progress_prompt_logprobs",
            "logprobs_mode",
            "compute_prompt_logprobs",
        )
    ):
        return
    try:
        from vllm.v1.outputs import LogprobsTensors
        from vllm.v1.worker.gpu.sample.prompt_logprob import (
            compute_prompt_logprobs_with_chunking,
            get_prompt_logprobs_token_ids,
        )
    except ImportError:
        return

    import torch

    original = worker.compute_prompt_logprobs

    def compute_sliced(
        logits_fn: Callable[[Any], Any],
        hidden_states: Any,
        input_batch: Any,
        all_token_ids: Any,
        num_computed_tokens: Any,
        prompt_lens: np.ndarray,
    ) -> dict[str, Any]:
        idx_mapping_np = input_batch.idx_mapping_np
        needs = worker.uses_prompt_logprobs[idx_mapping_np]
        if not np.any(needs):
            return {}
        num_plp = worker.num_prompt_logprobs[idx_mapping_np]
        plp_start = worker.prompt_logprob_start[idx_mapping_np]
        batch_prompt_lens = prompt_lens[idx_mapping_np]
        computed_prefill = input_batch.num_computed_prefill_tokens_np
        includes_prompt = computed_prefill < batch_prompt_lens
        resumed_after_prompt = batch_prompt_lens < input_batch.prefill_len_np
        needs = needs & includes_prompt & ~resumed_after_prompt
        if not np.any(needs):
            return {}
        # Delegate unchanged requests directly to upstream unless at least one
        # active request skips prefix rows via prompt_logprob_start.
        if not np.any(plp_start[needs] > computed_prefill[needs]):
            return original(
                logits_fn,
                hidden_states,
                input_batch,
                all_token_ids,
                num_computed_tokens,
                prompt_lens,
            )

        pos_after_step = computed_prefill + input_batch.num_scheduled_tokens
        is_prompt_chunked = pos_after_step < batch_prompt_lens
        query_start_loc_np = input_batch.query_start_loc_np

        spans: list[tuple[str, int, int, bool, int]] = []
        slices: list[np.ndarray] = []
        total_kept = 0
        for i, req_id in enumerate(input_batch.req_ids):
            if not needs[i]:
                continue
            req_chunked = bool(is_prompt_chunked[i])
            req_num = int(num_plp[i])
            start_idx = int(query_start_loc_np[i])
            end_idx = int(query_start_loc_np[i + 1])
            assert start_idx < end_idx, f"start_idx ({start_idx}) >= end_idx ({end_idx})"
            if not req_chunked:
                end_idx -= 1
            start_idx += max(int(plp_start[i]) - int(computed_prefill[i]), 0)
            count = max(0, end_idx - start_idx)
            spans.append((req_id, total_kept, total_kept + count, req_chunked, req_num))
            if count > 0:
                slices.append(np.arange(start_idx, end_idx, dtype=np.int64))
                total_kept += count

        if total_kept >= int(input_batch.num_tokens):
            return original(
                logits_fn,
                hidden_states,
                input_batch,
                all_token_ids,
                num_computed_tokens,
                prompt_lens,
            )

        prompt_token_ids = prompt_logprobs = prompt_ranks = None
        if total_kept > 0:
            requested = num_plp[needs]
            max_num = -1 if np.any(requested == -1) else int(requested.max())
            plp_token_ids = get_prompt_logprobs_token_ids(
                input_batch.num_tokens,
                input_batch.query_start_loc,
                input_batch.idx_mapping,
                num_computed_tokens,
                all_token_ids,
            )
            kept = torch.from_numpy(np.concatenate(slices)).to(hidden_states.device, non_blocking=True)
            prompt_token_ids, prompt_logprobs, prompt_ranks = compute_prompt_logprobs_with_chunking(
                plp_token_ids[kept],
                hidden_states[kept],
                logits_fn,
                max_num,
                worker.logprobs_mode,
            )

        prompt_logprobs_dict: dict[str, Any] = {}
        for req_id, lo, hi, req_chunked, req_num in spans:
            if hi > lo and prompt_token_ids is not None and prompt_logprobs is not None and prompt_ranks is not None:
                width = prompt_logprobs.shape[1] if req_num == -1 else req_num + 1
                logprobs: Any = LogprobsTensors(
                    logprob_token_ids=prompt_token_ids[lo:hi, :width],
                    logprobs=prompt_logprobs[lo:hi, :width],
                    selected_token_ranks=prompt_ranks[lo:hi],
                )
            else:
                logprobs = None

            in_progress = worker.in_progress_prompt_logprobs[req_id]
            if logprobs is not None and (req_chunked or in_progress):
                in_progress.append(logprobs)
            if req_chunked:
                continue
            if in_progress:
                logprobs = LogprobsTensors.cat(in_progress)
                in_progress.clear()
            if logprobs is None:
                continue
            prompt_logprobs_dict[req_id] = logprobs
        return prompt_logprobs_dict

    worker.compute_prompt_logprobs = compute_sliced
    worker._omni_sliced_prompt_logprobs = True


class NPUOmniARModelRunner(NPUOmniV2RunnerMixin, OmniARModelRunner, NPUModelRunner):
    """NPU autoregressive models with Ascend attention metadata."""

    _scheduler_ngram = False

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._scheduler_ngram = use_scheduler_ngram(self.vllm_config)

    def prepare_inputs(self, scheduler_output, batch_req_state, batch_desc, num_active_loras=0):
        drafts = scheduler_output.scheduled_spec_decode_tokens
        if self._scheduler_ngram and drafts:
            # Upload the scheduler's drafts as one batch.
            draft_ids = np.zeros(self.req_states.draft_tokens.shape, dtype=np.int64)
            for req_id, tokens in drafts.items():
                row = self.req_states.req_id_to_index[req_id]
                draft_ids[row, : len(tokens)] = tokens
            async_tensor_h2d(draft_ids, out=self.req_states.draft_tokens)
        return super().prepare_inputs(scheduler_output, batch_req_state, batch_desc, num_active_loras)

    def _can_skip_spec_cpu_length_sync(self) -> bool:
        # The synchronous scheduler already supplies rejection-adjusted lengths.
        return self._scheduler_ngram or super()._can_skip_spec_cpu_length_sync()

    def _propose_draft_tokens(self, input_batch, draft, num_sampled, num_rejected, mm_inputs):
        if self._scheduler_ngram:
            # Return request IDs so the scheduler can draft after committing this step.
            self.draft_tokens_handler.set_draft_tokens(
                input_batch, self.req_states.draft_tokens[: input_batch.num_reqs, :0]
            )
            return
        return super()._propose_draft_tokens(input_batch, draft, num_sampled, num_rejected, mm_inputs)

    def initialize_kv_cache(self, kv_cache_config: Any, *args: Any, **kwargs: Any) -> None:
        # ``_scheduler_ngram`` defaults to False as a class attribute and is only
        # set once ``__init__`` has run, so read ``speculative_config`` behind it:
        # the flag is the precondition that the config carries a speculator to
        # narrow, and reading it first would fail on runners built without
        # ``__init__`` (unit tests use ``object.__new__``).
        spec = self.speculative_config if self._scheduler_ngram else None
        if spec is not None and not spec.uses_dynamic_speculative_decoding():
            # Capture ordinary decode and full-width verification.
            spec.num_speculative_tokens_per_batch_size = [
                (1, 1, 0),
                (2, 2, self.num_speculative_steps),
            ]
            try:
                super().initialize_kv_cache(kv_cache_config, *args, **kwargs)
            finally:
                spec.num_speculative_tokens_per_batch_size = None
            if (
                self.num_speculative_steps == 7
                and (self.vllm_config.additional_config or {}).get("ngram_single_token_graphs") is True
            ):
                self._extend_thinker_graphs()
        else:
            super().initialize_kv_cache(kv_cache_config, *args, **kwargs)
        is_profiling = bool(kwargs.get("is_profiling", args[0] if args else False))
        _install_sliced_prompt_logprobs(getattr(self, "prompt_logprobs_worker", None))
        self._init_omni_prefix_cache(is_profiling=is_profiling)
        if self.omni_prefix_cache is not None:
            logger.info("NPU MRv2 stage-output prefix cache initialized.")

    def _extend_thinker_graphs(self) -> None:
        # FA3 registers capture sizes in its metadata builder and refreshes tiling
        # before replay. Other backends may bind update tasks by token count alone.
        # Inspect the selected backend without importing the optional FA3 package.
        groups = [group for layer_groups in self.attn_groups for group in layer_groups]
        backends = {group.backend.full_cls_name() for group in groups}
        if backends != {("vllm_ascend.attention.flash_attention_v3", "AscendFlashAttentionBackend")}:
            return

        manager = self.cudagraph_manager
        if manager is None:
            return

        try:
            from vllm_ascend.worker.v2 import aclgraph_utils
        except ImportError:
            return

        collect_sizes = None
        if hasattr(aclgraph_utils, "collect_sorted_captured_token_sizes"):
            collect_sizes = aclgraph_utils.collect_sorted_captured_token_sizes
            if not callable(collect_sizes) or not isinstance(getattr(manager, "capture_sizes", None), list):
                return
        else:
            # Both generations have _updatable_graph_replay. Only the per-graph
            # task path removed the host size list and the legacy relay (#23671).
            manager_cls = getattr(aclgraph_utils, "ModelAclGraphManager", None)
            if (
                not isinstance(manager_cls, type)
                or not isinstance(manager, manager_cls)
                or hasattr(manager, "capture_sizes")
                or hasattr(manager, "_graph_relay")
                or not isinstance(getattr(manager, "graphs", None), dict)
                or not callable(getattr(manager, "_updatable_graph_replay", None))
                or getattr(manager, "update_stream", None) is None
            ):
                return
            for group in groups:
                builders = getattr(group, "metadata_builders", None)
                if not isinstance(builders, list) or not builders:
                    return
                if any(
                    not callable(getattr(builder, "build_for_cudagraph_capture", None))
                    or not isinstance(getattr(builder, "capture_sizes", None), set)
                    or not isinstance(getattr(builder, "scheduler_buffers", None), dict)
                    for builder in builders
                ):
                    return

        if not add_ngram_single_token_graphs(manager):
            return
        if collect_sizes is not None:
            manager.capture_sizes = collect_sizes(manager._capture_descs)
        logger.info(
            "MiniCPM-o: added single-token B2/B4/B8 graphs alongside Ngram verification (%s)",
            "legacy host size list" if collect_sizes is not None else "per-graph updates",
        )

    def load_model(self, *args: Any, **kwargs: Any) -> None:
        OmniGPUModelRunner.load_model(self, *args, **kwargs)
        _install_sliced_prompt_logprobs(getattr(self, "prompt_logprobs_worker", None))
        if not getattr(self.model_state, "uses_ascend_attn_metadata", False):
            raise NotImplementedError(
                "NPU Model Runner V2 needs a model state that builds Ascend attention "
                f"metadata; {type(self.model_state).__name__} does not. Provide "
                "an NPU-compatible model state before enabling this stage."
            )
        # Ascend uses model_memory_usage as the persistent component of the KV budget.
        prepare = getattr(self.model, "prepare_duplex_audio_before_kv_sizing", None)
        if callable(prepare):
            self.model_memory_usage += prepare()
        logger.info(
            "NPU Model Runner V2 loaded %s with Ascend attention metadata.",
            type(self.model).__name__,
        )
