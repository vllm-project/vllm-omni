# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Omni v2 GPU model runner hooks."""

from __future__ import annotations

import inspect
import threading
from collections.abc import Iterable, Sequence
from contextlib import nullcontext
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
from torch.utils._pytree import tree_flatten, tree_unflatten
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import (
    in_piecewise_cudagraph,
    set_forward_context,
)
from vllm.logger import init_logger
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.worker.gpu.dp_utils import dispatch_cg_and_sync_dp
from vllm.v1.worker.gpu.input_batch import InputBatch, set_dummy_context
from vllm.v1.worker.gpu.lora_utils import get_num_active_loras_for_dispatch
from vllm.v1.worker.gpu.mm.lora import set_active_mm_loras
from vllm.v1.worker.gpu.model_runner import (
    BatchDescriptor,
    BatchExecutionDescriptor,
    ExecuteModelState,
    GPUModelRunner,
    IntermediateTensors,
    build_slot_mappings_by_layer,
)
from vllm.v1.worker.gpu.sample.bad_words import BadWordsState
from vllm.v1.worker.gpu.sample.logit_bias import LogitBiasState
from vllm.v1.worker.gpu.sample.penalties import PenaltiesState
from vllm.v1.worker.gpu.sample.sampler import Sampler

from vllm_omni.core.sched.duplex_stage_work import perf_chunk_from_buffer
from vllm_omni.core.sched.omni_scheduling_coordinator import (
    uses_native_mrv2_data_plane,
)
from vllm_omni.model_executor.mm_request_rng import supports_mm_request_rng
from vllm_omni.model_executor.models.interfaces import SupportsMRv2MultiFrameDecode, supports_multi_frame_decode
from vllm_omni.model_executor.models.output_templates import OmniOutput
from vllm_omni.platforms import current_omni_platform
from vllm_omni.worker import staged_writes
from vllm_omni.worker.mm_request_rng import MMRequestRNGState
from vllm_omni.worker.model_states import init_omni_model_state
from vllm_omni.worker.model_states.intermediate_buffer import (
    _resolve_additional_information,
)
from vllm_omni.worker.model_states.omni_model_state import OmniModelState
from vllm_omni.worker.omni_data_plane import OmniRunnerDataPlane
from vllm_omni.worker.prefix_cache import MRv2PrefixCacheMixin
from vllm_omni.worker.runner_assisted_metadata import RunnerAssistedFullAttentionMetadataRequest
from vllm_omni.worker.sampling_utils import sanitize_sampling_params_min_tokens_stop_ids
from vllm_omni.worker.warmup import is_warmup_request

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache

    from vllm_omni.distributed.weight_sharing.adapters import WeightSharingAdapter
    from vllm_omni.outputs import OmniModelRunnerOutput
    from vllm_omni.worker.native_output_worker import NativeOutputWorker

logger = init_logger(__name__)

_model_state_patch_lock = threading.RLock()
_NP_INT64_MIN = np.iinfo(np.int64).min
_NP_INT64_MAX = np.iinfo(np.int64).max


def _runner_assisted_batch_descriptor(
    batch_desc: BatchExecutionDescriptor,
    request: RunnerAssistedFullAttentionMetadataRequest,
    num_reqs: int,
    max_num_seqs: int,
) -> BatchExecutionDescriptor | None:
    bucket = request.num_reqs_padded
    tokens = request.num_tokens_padded if request.num_tokens_padded is not None else bucket
    if not (num_reqs <= bucket <= max_num_seqs and batch_desc.num_tokens <= tokens and tokens >= bucket):
        return None
    return replace(batch_desc, num_reqs=bucket, num_tokens=tokens)


def _needs_capture_tensor_unwrap(model: Any) -> bool:
    if getattr(model, "_returns_tuple", False):
        return True
    # Native drafters own their (hidden states, target layers) tuple.
    if getattr(model, "mrv2_forward_returns_native_aux", False) is True:
        return False
    # Some models build multimodal outputs from the live batch after replay.
    return bool(getattr(model, "have_multimodal_outputs", False)) and (
        getattr(model, "mrv2_forward_returns_tensor", False) is not True
    )


def _supports_full_graph_aux_outputs(model: Any) -> bool:
    """Tuple-returning model whose auxiliary output FULL graphs may replay.

    The model declares ``supports_mrv2_full_graph_aux_outputs`` when its
    auxiliary output is a tensor-only pytree with the same structure for every
    batch shape and each leaf's leading dimension is the token axis.
    """
    return _needs_capture_tensor_unwrap(model) and bool(getattr(model, "supports_mrv2_full_graph_aux_outputs", False))


class OmniGPUModelRunner(MRv2PrefixCacheMixin, GPUModelRunner):
    """Thin layer over v2 ``GPUModelRunner`` for Omni lifecycle hooks."""

    supports_mm_inputs: bool
    encoder_cache: EncoderCache | None
    _native_output_materializer: NativeOutputWorker | None
    model_state: OmniModelState
    _mm_rng_state: MMRequestRNGState | None = None
    # Request IDs that opted into last-layer hidden-state return (RL teacher
    # rollouts). Tracked in add_requests; only these rows pay the copy.
    _hidden_state_req_ids: set[str] | None = None
    vocab_size: int
    # Speculative decoding state; the upstream __init__ sets the real values.
    use_aux_hidden_state_outputs: bool = False
    speculator: Any = None
    num_speculative_steps: int = 0
    _kstep_frames: int = 0
    _last_aux_output: Any
    _last_multimodal_outputs: dict[str, Any] | None
    _model_returns_tuple: bool
    _model_has_structured_output: bool
    # FULL-graph aux-output contract (see _configure_cudagraph_output_contract).
    _full_graph_aux_outputs = False
    _aux_output_spec: Any = None
    # `_call_model` inspects the model signature once so legacy Omni-only
    # inputs are not passed to a fixed core-style forward().
    _forward_signature_resolved: bool = False
    _forward_accepts_var_kwargs: bool = False
    _forward_param_names: frozenset[str] | None = None

    def _configure_cudagraph_output_contract(self) -> None:
        """Select the CUDA graph output contract declared by the model."""
        self._model_returns_tuple = bool(getattr(self.model, "_returns_tuple", False))
        self._model_has_structured_output = _needs_capture_tensor_unwrap(self.model)
        # FULL replay returns what capture stored: the hidden states and, for a
        # declared tuple model, its auxiliary pytree flattened to leaves.
        self._full_graph_aux_outputs = _supports_full_graph_aux_outputs(self.model)
        self._aux_output_spec = None
        self._exclude_full_graph = (self._model_has_structured_output and not self._full_graph_aux_outputs) or hasattr(
            self.model, "_last_captured_layers"
        )

    def _shares_drafter_aux_output(self) -> bool:
        return (
            self.use_aux_hidden_state_outputs
            and getattr(self.model, "supports_speculative_payload", False) is True
            and callable(getattr(self.model, "extract_aux_hidden_states", None))
        )

    def _shared_drafter_aux(self, hidden_states, payload):
        _, layers = self.model.extract_aux_hidden_states(
            OmniOutput(text_hidden_states=hidden_states, multimodal_outputs=payload)
        )
        return layers

    def _aux_hidden_state_contract_conflicts(self) -> bool:
        """Whether a target-hidden-layer drafter conflicts with the model output.

        ``_returns_tuple`` declares a model-owned auxiliary tuple. The
        drafter-owned ``(hidden, aux layers)`` tuple is managed separately by
        upstream MRv2 and must remain available to speculative decoding.
        """
        return bool(
            self.use_aux_hidden_state_outputs
            and (self._model_returns_tuple or hasattr(self.model, "_last_captured_layers"))
        )

    def _split_fullgraph_output(self, replayed: Any) -> tuple[Any, Any]:
        """FULL replay output -> ``(hidden_states, aux pytree or None)``."""
        if self._full_graph_aux_outputs and isinstance(replayed, tuple):
            hidden, leaves = replayed
            return hidden, tree_unflatten(list(leaves), self._aux_output_spec)
        return replayed, None

    def _flatten_capture_aux_output(self, model_output: Any) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """``(hidden, aux pytree)`` -> ``(hidden, leaves)`` for the graph manager's aux buffers."""
        hidden, aux = model_output
        leaves, spec = tree_flatten(aux)
        num_tokens = hidden.shape[0]
        if not leaves or any(not isinstance(leaf, torch.Tensor) or leaf.shape[:1] != (num_tokens,) for leaf in leaves):
            raise RuntimeError(
                f"{type(self.model).__name__} declares supports_mrv2_full_graph_aux_outputs, but its auxiliary "
                "output is not a non-empty tensor pytree on the token axis"
            )
        if self._aux_output_spec is None:
            self._aux_output_spec = spec
        elif spec != self._aux_output_spec:
            raise RuntimeError(f"{type(self.model).__name__} auxiliary output structure changed between captures")
        return hidden, leaves

    @staticmethod
    def _prepare_cudagraph_capture_output(model_output: Any) -> Any:
        """Unwrap model outputs for the upstream PIECEWISE capture warmup."""
        if isinstance(model_output, OmniOutput):
            return model_output.text_hidden_states
        if isinstance(model_output, tuple) and len(model_output) == 2:
            return model_output[0]
        return model_output

    def _add_legacy_forward_inputs(self, model_inputs: dict[str, Any], input_batch: Any) -> None:
        """Supply forward-only metadata for pipelines not on the native plane.

        The three legacy keys are only meaningful to Omni pipelines, so they are
        dropped here rather than inside a single dispatch path: PIECEWISE graph
        replay and the K-step frame loop call ``self.model`` directly and would
        otherwise hand a fixed core-style forward() keywords it cannot bind.
        Only these injected keys are filtered; inputs produced by the model
        state or the caller are left untouched.
        """
        if self._omni_data_plane is not None:
            return
        self._resolve_forward_signature()
        legacy_inputs: dict[str, Any] = {
            "sampling_metadata": getattr(input_batch, "sampling_metadata", None),
            "logits_index": getattr(
                input_batch,
                "logits_indices",
                getattr(input_batch, "logits_index", None),
            ),
            "sampler": self.sampler,
        }
        if not self._forward_accepts_var_kwargs and self._forward_param_names is not None:
            legacy_inputs = {name: value for name, value in legacy_inputs.items() if name in self._forward_param_names}
        for name, value in legacy_inputs.items():
            model_inputs.setdefault(name, value)

    def _resolve_forward_signature(self) -> None:
        """Cache which keyword arguments the model's forward() accepts.

        A model with a fixed core-style signature rejects the legacy inputs,
        while a model that declares ``**kwargs`` (or whose signature cannot be
        inspected) keeps receiving every input.
        """
        if self._forward_signature_resolved:
            return
        try:
            forward = getattr(self.model, "forward", None)
            if forward is None:
                self._forward_accepts_var_kwargs = True
                self._forward_signature_resolved = True
                return
            parameters = list(inspect.signature(forward).parameters.values())
        except Exception:
            # A model may expose forward through a descriptor that raises, or
            # one inspect cannot read. Keep the previous behaviour: send
            # everything. Catching broadly is deliberate -- the descriptor can
            # raise anything, and a probe failing must not break the first
            # forward. Do not cache: the model may be inspectable later (for
            # example once capture_model has restored the real forward).
            self._forward_accepts_var_kwargs = True
            return
        self._forward_signature_resolved = True
        self._forward_accepts_var_kwargs = any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters
        )
        self._forward_param_names = frozenset(
            parameter.name
            for parameter in parameters
            if parameter.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        )

    def _get_mm_embeddings(
        self,
        scheduled_encoder_inputs: dict[str, list[int]],
        input_batch: Any,
    ) -> torch.Tensor:
        """Call the native vLLM multimodal embedding contract."""
        rng_scope = (
            self._mm_rng_state.tagged_inputs(scheduled_encoder_inputs, self.encoder_cache)
            if self._mm_rng_state is not None and self.encoder_cache is not None
            else nullcontext()
        )
        with rng_scope:
            return self.model_state.prepare_inputs_embeds(
                scheduled_encoder_inputs,
                input_batch,
                self.req_states,
            )

    def _prepare_mm_inputs(
        self,
        scheduler_output: SchedulerOutput,
        input_batch: Any,
        *,
        dummy_run: bool,
    ) -> tuple[Any, torch.Tensor | None, Any]:
        """Prepare native vLLM multimodal model inputs."""
        input_ids = input_batch.input_ids
        inputs_embeds = None
        ec_connector_output = None
        if not self.supports_mm_inputs or not self.is_first_pp_rank:
            return input_ids, inputs_embeds, ec_connector_output

        if dummy_run:
            inputs_embeds = self.model_state.dummy_inputs_embeds(input_batch.num_tokens_after_padding)
        else:
            scheduled_encoder_inputs = scheduler_output.scheduled_encoder_inputs
            if self.lora_config is not None:
                set_active_mm_loras(
                    model=self.model,
                    lora_manager=self.lora_manager,
                    encoder_cache=self.encoder_cache,
                    req_id_to_index=self.req_states.req_id_to_index,
                    lora_state=self.lora_state,
                    scheduled_encoder_inputs=scheduled_encoder_inputs,
                )
            with self.ec_connector.maybe_get_output(scheduler_output) as ec_connector_output:
                inputs_embeds = self._get_mm_embeddings(
                    scheduled_encoder_inputs,
                    input_batch,
                )
        if inputs_embeds is not None and not self.model.requires_raw_input_tokens:
            input_ids = None
        return input_ids, inputs_embeds, ec_connector_output

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        # Before the runner builds its staged-write state tensors.
        staged_writes.install()
        self._staged_writes = staged_writes.StagedWrites()
        with self._staged_writes.activate():
            super().__init__(*args, **kwargs)
        self._validate_parallel_support()
        self._hidden_state_req_ids = set()
        self._resumable_append_cache: dict[
            str, tuple[int, int, tuple[Any, ...], list[int], tuple[list[int], ...], tuple[Any, Any]]
        ] = {}
        self._resumable_computed_highwater: dict[str, int] = {}
        self._same_step_resumed_req_ids: set[str] = set()
        self._same_step_resumed_matches: dict[
            str, tuple[int, int, tuple[Any, ...], list[int], tuple[list[int], ...], tuple[Any, Any]]
        ] = {}
        self._omni_data_plane = (
            OmniRunnerDataPlane(self.vllm_config, self.model_config)
            if uses_native_mrv2_data_plane(self.model_config)
            else None
        )

    def _validate_parallel_support(self) -> None:
        parallel_config = self.vllm_config.parallel_config
        if parallel_config.pipeline_parallel_size > 1:
            raise NotImplementedError(
                "Omni Model Runner V2 does not support pipeline parallel; set pipeline_parallel_size=1"
            )
        if getattr(parallel_config, "prefill_context_parallel_size", 1) > 1:
            raise NotImplementedError(
                "Omni Model Runner V2 does not support prefill context parallelism; set prefill_context_parallel_size=1"
            )

    @staticmethod
    def _resumable_sampling_signature(sp: Any) -> tuple[Any, ...] | None:
        if sp is None:
            return None
        stop_ids = getattr(sp, "all_stop_token_ids", getattr(sp, "stop_token_ids", None))
        if getattr(sp, "logits_processors", None):
            return None
        if getattr(sp, "extra_args", None):
            return None
        if getattr(sp, "logprobs", None) is not None or getattr(sp, "prompt_logprobs", None) is not None:
            return None
        if getattr(sp, "logprob_token_ids", None) or getattr(sp, "prompt_logprob_token_ids", None) is not None:
            return None
        if getattr(sp, "logit_bias", None) or getattr(sp, "bad_words_token_ids", None):
            return None
        if getattr(sp, "seed", None) is not None and getattr(sp, "temperature", 0.0) != 0.0:
            return None
        if (
            getattr(sp, "thinking_token_budget", None) is not None
            or getattr(sp, "structured_outputs", None) is not None
        ):
            return None
        allowed = getattr(sp, "allowed_token_ids", None)
        return (
            getattr(sp, "temperature", None),
            getattr(sp, "top_p", None),
            getattr(sp, "top_k", None),
            getattr(sp, "min_p", None),
            getattr(sp, "repetition_penalty", None),
            getattr(sp, "frequency_penalty", None),
            getattr(sp, "presence_penalty", None),
            getattr(sp, "seed", None),
            getattr(sp, "max_tokens", None),
            tuple(sorted(stop_ids)) if isinstance(stop_ids, set) else tuple(stop_ids or ()),
            getattr(sp, "ignore_eos", None),
            getattr(sp, "min_tokens", None),
            tuple(sorted(allowed)) if isinstance(allowed, set) else tuple(allowed) if allowed else None,
            getattr(sp, "output_kind", None),
        )

    def _can_use_resumable_append_fast_path(self, static_staged_writes: bool) -> bool:
        if not static_staged_writes:
            return False
        model_state = getattr(self, "model_state", None)
        if not isinstance(model_state, OmniModelState):
            return False
        sampler = getattr(self, "sampler", None)
        if getattr(sampler, "trace_replay_state", None) is not None:
            return False
        if (
            getattr(self, "adaptive_verification", None) is not None
            or getattr(self, "speculator", None) is not None
            or getattr(self, "pooling_runner", None) is not None
            or getattr(self.req_states, "num_speculative_steps", 0) != 0
            or getattr(getattr(self, "vllm_config", None), "kv_transfer_config", None) is not None
            or callable(getattr(self.model, "apply_text_input_update", None))
            or getattr(model_state, "prefix_caching", False)
            or getattr(model_state, "prompt_embeds_state", None) is not None
            or getattr(model_state, "_has_mtp", False)
            or getattr(self.model, "uses_canvas_positions_for_duplex", False) is not True
            or getattr(self, "pp_handler", None) is not None
            or self.block_tables.redirect_writes_to_null_block
            or not getattr(self, "is_last_pp_rank", True)
        ):
            return False
        return True

    def _resumable_duplex_identity(self, req: Any) -> tuple[Any, Any] | None:
        """Limit prefix reuse to stable, uninterrupted native duplex sessions."""
        if (
            not getattr(req, "resumable", False)
            or req.lora_request is not None
            or req.mm_features
            or getattr(req, "prompt_embeds", None) is not None
            or getattr(req, "additional_information", None) is not None
            or not self.model_state._is_duplex_data_plane_request(req)
        ):
            return None
        duplex = req.model_intermediate_buffer["duplex"]
        payload = duplex.get("payload")
        window = duplex.get("stage0_window")
        if (
            not isinstance(payload, dict)
            or payload.get("duplex_interruption") is True
            or payload.get("interruption") is True
            or duplex.get("stage0_reanchor") is not None
            or (
                isinstance(window, dict)
                and (
                    window.get("replace")
                    or window.get("tail_rollback") is not None
                    or window.get("replay_cut") is not None
                )
            )
        ):
            return None
        return duplex.get("session_id"), duplex.get("epoch")

    def _static_staged_writes_enabled(self) -> bool:
        sampler = getattr(self, "sampler", None)
        return (type(sampler) is Sampler or getattr(sampler, "omni_static_staged_writes", False)) and [
            type(p) for p in getattr(sampler, "logits_processors", ())
        ] == [LogitBiasState, PenaltiesState, BadWordsState]

    def _matches_resumable_append_cache(
        self, new_req_data: Any, *, pop_on_mismatch: bool = False
    ) -> tuple[int, int, tuple[Any, ...], list[int], tuple[list[int], ...], tuple[Any, Any]] | None:
        """Check whether ``new_req_data`` strictly extends its live cached resumable prefix."""
        cache = getattr(self, "_resumable_append_cache", None)
        if not cache:
            return None
        req_id = new_req_data.req_id
        cached = cache.get(req_id)
        if cached is None:
            return None
        cached_idx, prev_prefill_len, prev_sp_sig, prev_tokens, prev_blocks, identity = cached
        req_index = self.req_states.req_id_to_index.get(req_id)
        sampling_params = new_req_data.sampling_params
        if (
            req_index != cached_idx
            or self._resumable_duplex_identity(new_req_data) != identity
            or self._resumable_sampling_signature(sampling_params) != prev_sp_sig
        ):
            if pop_on_mismatch:
                cache.pop(req_id, None)
            return None
        all_token_ids = new_req_data.prefill_token_ids
        prompt_len = int(new_req_data.prompt_len)
        prefill_len = len(all_token_ids)
        num_computed = int(new_req_data.num_computed_tokens)
        highwater = getattr(self, "_resumable_computed_highwater", None)
        min_computed = int(self.req_states.num_computed_tokens_np[req_index])
        if highwater:
            min_computed = max(min_computed, int(highwater.get(req_id, 0)))
        if (
            prev_prefill_len <= 0
            or prefill_len != prompt_len
            or self.req_states.prefill_len.np[req_index] != prev_prefill_len
            or not prev_prefill_len <= num_computed < prefill_len
            or num_computed < min_computed
            or all_token_ids[:prev_prefill_len] != prev_tokens
        ):
            if pop_on_mismatch:
                cache.pop(req_id, None)
                if highwater is not None:
                    highwater.pop(req_id, None)
            return None
        return cached

    def _same_step_resumable_preempted_ids(
        self,
        scheduler_output: SchedulerOutput,
        preempted: set[str],
        finished: set[str],
        release_req_ids: set[str] | frozenset[str] = frozenset(),
    ) -> set[str]:
        """Return leading parked duplex req_ids being resumed in-place in the same step.

        When a duplex Stage-0 session parks at the end of a LISTEN unit and its
        next chunk arrives before the next step, the scheduler lists ``req_id``
        in both ``preempted_req_ids`` and ``scheduled_new_reqs``. Skipping the
        redundant slot teardown lets ``add_requests`` update only the suffix in
        place while preserving exact slot-cap safety (net slot delta = 0) and
        full teardown for real KV preemptions or truly parked requests.
        """
        if not preempted or not scheduler_output.scheduled_new_reqs:
            return set()
        if getattr(scheduler_output, "total_num_scheduled_tokens", 0) <= 0:
            return set()
        if not getattr(self, "_resumable_append_cache", None):
            return set()
        checkpoint_ops = getattr(scheduler_output, "omni_checkpoint_ops", None)
        if checkpoint_ops and any(op.op != "save" for op in checkpoint_ops):
            return set()
        if not self._can_use_resumable_append_fast_path(self._static_staged_writes_enabled()):
            return set()
        excluded = finished | release_req_ids if release_req_ids else finished
        candidates = preempted - excluded
        if not candidates:
            return set()
        reused: set[str] = set()
        matches: dict[str, tuple[int, int, tuple[Any, ...], list[int], tuple[list[int], ...], tuple[Any, Any]]] = {}
        for req in scheduler_output.scheduled_new_reqs:
            if req.req_id in excluded:
                break
            matched = self._matches_resumable_append_cache(req)
            if matched is None:
                # add_requests() stops in-place reuse at the first non-resumable
                # request and hands the remaining slice to super().add_requests(),
                # which allocates fresh slots and requires prior teardown.
                break
            if req.req_id in candidates:
                reused.add(req.req_id)
                matches[req.req_id] = matched
        self._same_step_resumed_matches = matches
        return reused

    def _teardown_same_step_resumed(
        self,
        scheduler_output: SchedulerOutput,
        fallback_reqs: Sequence[Any] | None = None,
        *,
        pending_ids: set[str] | None = None,
    ) -> None:
        """Defensively tear down any same-step resumed slots before stock admission or on error."""
        pending = getattr(self, "_same_step_resumed_req_ids", None)
        if not pending:
            return
        if pending_ids is not None:
            stale = pending & pending_ids
        elif fallback_reqs:
            stale = pending & {req.req_id for req in fallback_reqs}
        else:
            return
        if not stale:
            return
        pending.difference_update(stale)
        matches = getattr(self, "_same_step_resumed_matches", None)
        if matches:
            for req_id in stale:
                matches.pop(req_id, None)
        suspend_state = getattr(self.model_state, "on_request_preempted", None)
        if callable(suspend_state):
            for req_id in stale:
                idx = self.req_states.req_id_to_index.get(req_id)
                if idx is not None:
                    suspend_state(req_id, idx)
        cache = getattr(self, "_resumable_append_cache", None)
        highwater = getattr(self, "_resumable_computed_highwater", None)
        if cache is not None:
            for req_id in stale:
                cache.pop(req_id, None)
                if highwater is not None:
                    highwater.pop(req_id, None)
        for req_id in stale:
            idx = self.req_states.req_id_to_index.get(req_id)
            if idx is not None:
                self.model_state.remove_request(idx)
        super().finish_requests(replace(scheduler_output, finished_req_ids=set(), preempted_req_ids=stale))

    def _try_resumable_append_in_place(self, new_req_data: Any) -> bool:
        """Validate the full prefix on CPU, then stage only changed token and block suffixes."""
        req_id = new_req_data.req_id
        matches = getattr(self, "_same_step_resumed_matches", None)
        cached = matches.pop(req_id, None) if matches else None
        if cached is not None:
            # Sanitization in _prepare_request_admission can only alter out-of-vocab stop_token_ids.
            if self._resumable_sampling_signature(new_req_data.sampling_params) != cached[2]:
                cached = None
        if cached is None:
            cached = self._matches_resumable_append_cache(new_req_data, pop_on_mismatch=True)
        if cached is None:
            return False
        cache = self._resumable_append_cache
        req_index, prev_prefill_len, prev_sp_sig, prev_tokens, prev_blocks, identity = cached
        sampling_params = new_req_data.sampling_params
        all_token_ids = new_req_data.prefill_token_ids
        prompt_len = int(new_req_data.prompt_len)
        prefill_len = len(all_token_ids)
        num_computed = int(new_req_data.num_computed_tokens)

        self.model_state.remove_request(req_id)
        self.draft_tokens_handler.discard(req_id)
        self.req_states.max_seq_len[req_index] = prompt_len + sampling_params.max_tokens
        self.req_states.prompt_len.np[req_index] = prompt_len
        self.req_states.prefill_len.np[req_index] = prefill_len
        self.req_states.total_len.stage_write_elem(req_index, prefill_len)
        delta_tokens = all_token_ids[prev_prefill_len:]
        self.req_states.all_token_ids.stage_write(req_index, prev_prefill_len, delta_tokens)
        prev_tokens.extend(delta_tokens)
        self.req_states.num_computed_prefill_tokens[req_index] = num_computed
        self.req_states.num_computed_tokens_np[req_index] = num_computed
        self.req_states.num_computed_tokens.stage_write_elem(req_index, num_computed)

        self.model_state.add_request(req_index, new_req_data)
        delta = self.model_state.get_mrope_position_delta(req_index)
        if delta is not None:
            self.kv_connector.record_mrope_position_delta(req_id, delta)

        # Delta-append block IDs when the existing block prefix is unchanged.
        new_block_ids = new_req_data.block_ids
        num_groups = self.block_tables.num_kv_cache_groups
        counts = self.block_tables.num_blocks.np
        if len(new_block_ids) == num_groups == len(prev_blocks) and all(
            counts[g, req_index] >= len(old) and new_block_ids[g][: len(old)] == old
            for g, old in enumerate(prev_blocks)
        ):
            # Decode may have appended blocks beyond the last verified prefix.
            suffixes = tuple(group[len(old) :] for group, old in zip(new_block_ids, prev_blocks, strict=True))
            for g, old in enumerate(prev_blocks):
                counts[g, req_index] = len(old)
            if any(suffixes):
                self.block_tables.append_block_ids(req_index, suffixes, overwrite=False)
                for old, suffix in zip(prev_blocks, suffixes, strict=True):
                    old.extend(suffix)
        else:
            self.block_tables.append_block_ids(req_index, new_block_ids, overwrite=True)
            prev_blocks = tuple(list(g) for g in new_block_ids)

        # Admission refreshes unseeded RNG, prompt-relative stop masks and penalty counts.
        assert self.sampler is not None and self.prompt_logprobs_worker is not None
        if not (
            getattr(self, "_in_resumable_add_requests", False)
            and self._try_skip_resumable_sampler_admission(req_index, prompt_len, sampling_params)
        ):
            self._resumable_sampler_full_dirty = True
            self.sampler.add_request(req_index, sampling_params)
            self.prompt_logprobs_worker.remove_request(req_id)
            self.prompt_logprobs_worker.add_request(req_id, req_index, sampling_params)
        cache[req_id] = (req_index, prefill_len, prev_sp_sig, prev_tokens, prev_blocks, identity)
        return True

    def _try_skip_resumable_sampler_admission(
        self,
        req_index: int,
        prompt_len: int,
        sampling_params: Any,
    ) -> bool:
        """Reuse unchanged sampler and prompt-logprobs slot state on a resumable append."""
        sampler = self.sampler
        base = sampler
        while hasattr(base, "base_sampler"):
            base = base.base_sampler
        if type(base) is not Sampler or base.trace_replay_state is not None:
            return False
        if getattr(sampling_params, "min_tokens", 0) != 0:
            return False
        if base.penalties_state.use_penalty[req_index]:
            return False
        sampler_add = getattr(type(sampler), "add_request", None)
        if sampler is not base and sampler_add not in (None, Sampler.add_request):
            duplex_sampler = getattr(self.model, "_mrv2_duplex_sampler", None)
            if sampler is not duplex_sampler:
                return False
        if sampling_params.seed is None:
            base.sampling_states.seeds.np[req_index] = np.random.randint(_NP_INT64_MIN, _NP_INT64_MAX)
            self._resumable_sampler_seeds_dirty = True
        logit_bias = base.logits_processors[0]
        if isinstance(logit_bias, LogitBiasState):
            logit_bias.min_lens.np[req_index] = prompt_len
            if logit_bias.num_stop_token_ids.np[req_index] > 0:
                self._resumable_sampler_min_lens_dirty = True
        duplex_sampler = getattr(self.model, "_mrv2_duplex_sampler", None)
        mark_duplex_slot = getattr(duplex_sampler, "mark_native_duplex_slot", None)
        if callable(mark_duplex_slot):
            mark_duplex_slot(req_index, False)
        return True

    def _record_resumable_append_cache(self, new_reqs: Sequence[Any]) -> None:
        cache = getattr(self, "_resumable_append_cache", None)
        highwater = getattr(self, "_resumable_computed_highwater", None)
        if cache is None:
            cache = self._resumable_append_cache = {}
        if highwater is None:
            highwater = self._resumable_computed_highwater = {}
        for new_req_data in new_reqs:
            req_id = new_req_data.req_id
            identity = self._resumable_duplex_identity(new_req_data)
            if identity is None:
                cache.pop(req_id, None)
                highwater.pop(req_id, None)
                continue
            req_index = self.req_states.req_id_to_index.get(req_id)
            sp_sig = self._resumable_sampling_signature(new_req_data.sampling_params)
            if req_index is None or sp_sig is None or not new_req_data.prefill_token_ids:
                cache.pop(req_id, None)
                highwater.pop(req_id, None)
                continue
            cache[req_id] = (
                req_index,
                len(new_req_data.prefill_token_ids),
                sp_sig,
                list(new_req_data.prefill_token_ids),
                tuple(list(g) for g in new_req_data.block_ids),
                identity,
            )
            highwater[req_id] = max(
                int(new_req_data.num_computed_tokens),
                int(self.req_states.num_computed_tokens_np[req_index]),
            )

    def _remove_request(self, req_id: str) -> bool:
        cache = getattr(self, "_resumable_append_cache", None)
        if cache is not None:
            cache.pop(req_id, None)
        highwater = getattr(self, "_resumable_computed_highwater", None)
        if highwater is not None:
            highwater.pop(req_id, None)
        return super()._remove_request(req_id)

    def _prepare_request_admission(self, scheduler_output: SchedulerOutput) -> tuple[bool, bool] | None:
        # The upstream Sampler stages static parameters only in add_request.
        # With no new requests, its UVA snapshots remain valid and immutable.
        # Keep the upstream path for custom/speculative samplers, whose staged
        # writes may have a different lifecycle.
        static_staged_writes = self._static_staged_writes_enabled()
        hidden_state_req_ids = self._hidden_state_req_ids
        if hidden_state_req_ids is None:
            # object.__new__-constructed runners (unit-test doubles) skip __init__.
            hidden_state_req_ids = self._hidden_state_req_ids = set()
        for request_data in scheduler_output.scheduled_new_reqs:
            if getattr(request_data, "return_hidden_states", False):
                hidden_state_req_ids.add(request_data.req_id)
        hidden_state_req_ids.difference_update(scheduler_output.finished_req_ids)
        cache = getattr(self, "_resumable_append_cache", None)
        checkpoint_ops = getattr(scheduler_output, "omni_checkpoint_ops", None)
        has_non_save_checkpoint_ops = False
        if checkpoint_ops:
            for op in checkpoint_ops:
                if op.op != "save":
                    has_non_save_checkpoint_ops = True
                    if cache:
                        cache.pop(op.request_id, None)
        if not scheduler_output.scheduled_new_reqs and static_staged_writes:
            return None
        if self._mm_rng_state is not None:
            for request_data in scheduler_output.scheduled_new_reqs:
                self._mm_rng_state.add_request(request_data.req_id, request_data.mm_features)
        logits_processor = getattr(self.model, "logits_processor", None)
        logits_vocab = getattr(logits_processor, "vocab_size", None)
        if logits_vocab is None:
            # Narrow model heads without a vLLM LogitsProcessor (codec heads).
            logits_vocab = getattr(self.model, "logits_vocab_size", None)
        if isinstance(logits_vocab, int) and logits_vocab > 0:
            for request_data in scheduler_output.scheduled_new_reqs:
                sampling_params = request_data.sampling_params
                if sampling_params is not None:
                    sanitize_sampling_params_min_tokens_stop_ids(
                        sampling_params,
                        logits_vocab,
                    )
        # Custom processors may read request tokens in apply_staged_writes;
        # preserve upstream's request-state flush before their callback.
        # Post-forward "save" checkpoints only snapshot GPU state after forward
        # and do not mutate admission state; only non-save ops (e.g. restore)
        # force stock admission.
        can_fast = not has_non_save_checkpoint_ops and self._can_use_resumable_append_fast_path(static_staged_writes)
        return static_staged_writes, can_fast

    @staged_writes.runner_context
    def add_requests(self, scheduler_output: SchedulerOutput) -> None:
        try:
            admission = self._prepare_request_admission(scheduler_output)
            if admission is None:
                return
            static_staged_writes, can_fast = admission
            with self._staged_writes.deferred() if static_staged_writes else nullcontext():
                if can_fast and scheduler_output.scheduled_new_reqs:
                    # Keep sampler RNG draws in scheduler order. Stock admission flushes
                    # all staged rows once, including any successful leading appends.
                    new_reqs = scheduler_output.scheduled_new_reqs
                    # Retain reused IDs until the entire staged batch commits:
                    # a later row or the final flush can still fail.
                    self._in_resumable_add_requests = True
                    self._resumable_sampler_full_dirty = False
                    self._resumable_sampler_seeds_dirty = False
                    self._resumable_sampler_min_lens_dirty = False
                    try:
                        for i, req in enumerate(new_reqs):
                            if not self._try_resumable_append_in_place(req):
                                remaining = new_reqs[i:]
                                self._teardown_same_step_resumed(scheduler_output, remaining)
                                super().add_requests(
                                    replace(scheduler_output, scheduled_new_reqs=remaining) if i else scheduler_output
                                )
                                self._record_resumable_append_cache(remaining)
                                break
                        else:
                            self.req_states.apply_staged_writes()
                            self.model_state.apply_staged_writes()
                            assert self.sampler is not None
                            if self._resumable_sampler_full_dirty:
                                self.sampler.apply_staged_writes()
                            elif self._resumable_sampler_seeds_dirty or self._resumable_sampler_min_lens_dirty:
                                base = self.sampler
                                while hasattr(base, "base_sampler"):
                                    base = base.base_sampler
                                if self._resumable_sampler_seeds_dirty:
                                    base.sampling_states.seeds.copy_to_uva()
                                if self._resumable_sampler_min_lens_dirty:
                                    logit_bias = base.logits_processors[0]
                                    if isinstance(logit_bias, LogitBiasState):
                                        logit_bias.min_lens.copy_to_uva()
                    finally:
                        self._in_resumable_add_requests = False
                        self._resumable_sampler_full_dirty = False
                        self._resumable_sampler_seeds_dirty = False
                        self._resumable_sampler_min_lens_dirty = False
                else:
                    self._teardown_same_step_resumed(scheduler_output, scheduler_output.scheduled_new_reqs)
                    super().add_requests(scheduler_output)
        except BaseException:
            pending_same_step = getattr(self, "_same_step_resumed_req_ids", None)
            if pending_same_step:
                self._teardown_same_step_resumed(scheduler_output, pending_ids=set(pending_same_step))
            raise
        finally:
            pending_same_step = getattr(self, "_same_step_resumed_req_ids", None)
            if pending_same_step:
                pending_same_step.clear()
            matches = getattr(self, "_same_step_resumed_matches", None)
            if matches:
                matches.clear()

        apply_update = getattr(self.model, "apply_text_input_update", None)
        if callable(apply_update):
            for data in scheduler_output.scheduled_new_reqs:
                payload = getattr(data, "model_intermediate_buffer", None)
                if payload:
                    req_idx = self.req_states.req_id_to_index[data.req_id]
                    apply_update(self.model_state.intermediate_buffer.buffers[req_idx], payload, replace=True)

    def shutdown(self) -> None:
        cache = getattr(self, "_resumable_append_cache", None)
        if cache is not None:
            cache.clear()
        pending_same_step = getattr(self, "_same_step_resumed_req_ids", None)
        if pending_same_step:
            pending_same_step.clear()
        if self._mm_rng_state is not None:
            self._mm_rng_state.clear()
        # Every owner must release its resources even if an earlier drain fails.
        try:
            state = getattr(self, "model_state", None)
            close = getattr(state, "close_first_audio_sender", None)
            if close is not None:
                close()
        finally:
            try:
                worker = getattr(self, "_native_output_materializer", None)
                if worker is not None:
                    worker.close()
            finally:
                self._native_output_materializer = None
                try:
                    if self._omni_data_plane is not None:
                        self._omni_data_plane.close()
                finally:
                    try:
                        close_model = getattr(getattr(self, "model", None), "close", None)
                        if callable(close_model):
                            close_model()
                    finally:
                        super().shutdown()

    def _prepare_native_data_plane(self, scheduler_output: SchedulerOutput) -> None:
        plane = getattr(self, "_omni_data_plane", None)
        if plane is None:
            return
        commits = getattr(scheduler_output, "chunk_commits", ())
        if commits:
            plane.commit_resumable_outputs(commits)
        receivers = getattr(scheduler_output, "resume_chunk_receivers", ())
        if receivers:
            plane.resume_chunk_receivers(receivers)
        for request_data in getattr(scheduler_output, "scheduled_new_reqs", []):
            if is_warmup_request(request_data.req_id):
                continue
            plane.register_request(request_data)
        plane.register_receivers(list(getattr(scheduler_output, "pending_input_registrations", [])))
        if not getattr(self.model_config, "async_chunk", False):
            plane.recv_full_payload_inputs(scheduler_output)
        discarded_req_ids = set(getattr(scheduler_output, "discarded_req_ids", set()) or ())
        natural_terminal_req_ids = set(getattr(scheduler_output, "data_plane_terminal_req_ids", set())).difference(
            discarded_req_ids
        )
        aborted_req_ids = set(getattr(scheduler_output, "finished_req_ids", set())).difference(natural_terminal_req_ids)
        if natural_terminal_req_ids:
            plane.request_terminal(natural_terminal_req_ids)
        if aborted_req_ids:
            plane.abort_requests(aborted_req_ids)

    def _sync_native_data_plane_payloads(
        self,
        scheduler_output: SchedulerOutput,
    ) -> None:
        plane = getattr(self, "_omni_data_plane", None)
        if plane is None:
            return
        gpu_keys: set[tuple[str, str]] = getattr(self.model, "gpu_resident_buffer_keys", set())
        for req_id in scheduler_output.num_scheduled_tokens:
            req_idx = self.req_states.req_id_to_index.get(req_id)
            if req_idx is None:
                continue
            payload = plane.pop_local_stage_payload(req_id)
            if isinstance(payload, dict) and payload:
                self.model_state.intermediate_buffer.update(
                    req_idx,
                    payload,
                    gpu_keys,
                )

    def _uses_native_output_materializer(self) -> bool:
        parallel = getattr(getattr(self, "vllm_config", None), "parallel_config", None)
        # Multi-rank executors already consume outputs asynchronously and choose
        # the replying rank themselves. Preserve that ownership contract.
        return getattr(parallel, "tensor_parallel_size", 1) == 1 and getattr(self, "_omni_data_plane", None) is not None

    def _materialize_native_output(self, output: Any) -> Any:
        from vllm_omni.worker.native_output_worker import NativeOutputWorker

        worker = getattr(self, "_native_output_materializer", None)
        if worker is None:
            worker = NativeOutputWorker(getattr(self.vllm_config, "max_concurrent_batches", 2), self.device)
            self._native_output_materializer = worker
        return worker.submit(output, self._omni_data_plane)

    def _finalize_native_data_plane_output(self, output: Any) -> Any:
        plane = getattr(self, "_omni_data_plane", None)
        if plane is None or output is None:
            return output
        # MRv2's data plane consumes the host-materialized token lists from
        # the runner output.  Do not let a future connector path fall back to
        # reading sampler tensors and synchronizing the device here.
        if hasattr(output, "sampled_token_ids_materialized") and getattr(output, "sampled_token_ids", None) is not None:
            if not output.sampled_token_ids_materialized:
                raise RuntimeError("MRv2 native data plane received non-materialized sampled_token_ids")
        plane.publish_output(output)
        output.omni_connector_output = plane.get_omni_connector_output()
        return output

    def release_omni_shm_resources(self, request_ids: list[str]) -> int:
        plane = getattr(self, "_omni_data_plane", None)
        return 0 if plane is None else plane.release_shm_resources(request_ids)

    def _reserve_native_data_plane_outputs(self, output: OmniModelRunnerOutput) -> None:
        plane = getattr(self, "_omni_data_plane", None)
        if plane is not None:
            # The materializer and transport can run after the next scheduler
            # update. Bind each tag to this output while its model step is live.
            buffers = self.model_state.intermediate_buffer.buffers
            output._duplex_perf_chunks = {
                req_id: chunk
                for req_id in output.req_ids
                if (req_idx := self.req_states.req_id_to_index.get(req_id)) is not None
                and (chunk := perf_chunk_from_buffer(buffers[req_idx])) is not None
            }
            plane.reserve_outputs(output.req_ids)

    def _attach_native_data_plane_signals(self, output: Any) -> Any:
        plane = getattr(self, "_omni_data_plane", None)
        if plane is None:
            return output
        return plane.attach_omni_connector_output(output)

    def load_model(self, *args: Any, **kwargs: Any) -> None:
        # Shared weights allow only one load attempt per worker lifetime.
        # Reload requires full sharing-group teardown and worker recreation.
        if getattr(self, "_weight_share_backend", None) is not None:
            raise RuntimeError(
                "A weight-sharing load was already attempted; tear down the sharing group before retrying."
            )
        import vllm.v1.worker.gpu.model_runner as _mr_module

        def _init_model_state(vllm_config: Any, model: Any, encoder_cache: Any, device: Any) -> Any:
            # Runs after the model is built and before the sampler is: a model
            # whose logits head is narrower than its HF config reports (the
            # MiniCPM-o codec Talker's config has no vocab_size at all) sizes
            # the MRv2 sampler and request state by that head.
            self._adopt_model_logits_vocab(model)
            return init_omni_model_state(vllm_config, model, encoder_cache, device)

        with _model_state_patch_lock:
            _orig = _mr_module.init_model_state
            _mr_module.init_model_state = _init_model_state
            try:
                # Upstream's model-construction scope ends before custom_sampler.
                # Collect kernels selected by that hook in this runner's registry.
                with self.jit_warmup_registry.activate():
                    super().load_model(*args, **kwargs)
            finally:
                _mr_module.init_model_state = _orig
        self._kstep_frames = self._resolve_talker_kstep_frames()
        self._last_aux_output = None
        self._last_multimodal_outputs = None
        self._configure_cudagraph_output_contract()
        if self._aux_hidden_state_contract_conflicts() and not self._shares_drafter_aux_output():
            # Both would use the forward's tuple output slot.
            raise NotImplementedError(
                f"{type(self.model).__name__} returns its own auxiliary output; a drafter that "
                "reads target hidden layers is not supported with it on MRv2 yet"
            )

        # Preprocess models own embedding buffers; encoder_runner sizing would
        # mismatch unless the model builds its preprocess on the encoder output.
        if (
            getattr(self.model, "has_preprocess", False)
            and self.supports_mm_inputs
            and not getattr(self.model_state, "preprocess_keeps_mm_inputs", False)
        ):
            self.supports_mm_inputs = False
            self.encoder_cache = None
        self._mm_rng_state = MMRequestRNGState(self.model) if supports_mm_request_rng(self.model) else None

        self._publish_shared_backbone_if_configured()
        # After model ``__init__`` (which may set cudagraph_specialize_moe_routing).
        # Fail fast if a model requests unsupported MoE routing specialization
        # on this runner (#9911).
        from vllm_omni.cudagraph.moe_routing_compat import (
            ensure_moe_specialty_runner_compatible,
        )

        ensure_moe_specialty_runner_compatible(self)

    def reload_weights(
        self,
        weights_iterator: Iterable[tuple[str, torch.Tensor]] | None = None,
        weights_path: str | None = None,
        is_checkpoint_format: bool = True,
    ) -> None:
        """Preserve upstream reload arguments, but reject updates to shared weights."""
        if getattr(self, "_weight_share_backend", None) is not None:
            raise RuntimeError(
                "A weight-sharing load was already attempted; "
                "weight updates require full sharing-group teardown and worker recreation."
            )
        if weights_iterator is not None and not is_checkpoint_format:
            retired = getattr(self.model, "retired_weight_names", None)
            if retired:
                weights_iterator = ((name, tensor) for name, tensor in weights_iterator if name not in retired)
        super().reload_weights(weights_iterator, weights_path=weights_path, is_checkpoint_format=is_checkpoint_format)

    def _publish_shared_backbone_if_configured(self) -> None:
        """Publish finalized AR backbone weights when this rank is a provider.

        Read this TP rank's bootstrap from additional_config after the model
        and all post-load transforms are complete. Keep the backend and export
        session alive until sharing-group teardown.
        """
        from vllm_omni.distributed.weight_sharing.worker_session import resolve_worker_sharing

        sharing = resolve_worker_sharing(self.vllm_config, role="provider")
        if sharing is None:
            return
        group, _ = sharing
        if getattr(self, "_weight_share_session", None) is not None:
            return  # Already published; step-3 owns teardown, do not re-export.
        if getattr(self, "_weight_share_backend", None) is not None:
            raise RuntimeError(
                "A previous weight-sharing publish attempt did not complete; "
                "tear down the sharing group before retrying."
            )
        get_adapter = getattr(self.model, "get_weight_sharing_adapter", None)
        if not callable(get_adapter):
            raise ValueError(
                f"weight sharing requested for a provider rank, but {type(self.model).__name__} "
                "has no get_weight_sharing_adapter hook"
            )
        adapter: WeightSharingAdapter = get_adapter()
        from vllm_omni.distributed.weight_sharing import TorchIpcBackend
        from vllm_omni.platforms import current_omni_platform

        device_index = current_omni_platform.current_device()
        expected_device = current_omni_platform.get_torch_device(device_index)
        if self.device.type not in ("cpu", "meta") and (
            self.device.type != expected_device.type or self.device.index not in (None, device_index)
        ):
            raise ValueError(
                f"Weight-sharing target device {self.device} does not match current device {expected_device}"
            )
        backend = TorchIpcBackend()
        # Retain partial exports and their diagnostics if publish raises. The
        # session ID remains queryable once the backend registers the session.
        self._weight_share_backend = backend
        self._weight_share_session_id = group.session_id
        self._weight_share_session = adapter.publish_backbone(
            backend, self.model, group=group, device_index=device_index
        )
        logger.info("Published shared backbone weights for sharing group %s", getattr(group, "group_id", None))

    def _adopt_model_logits_vocab(self, model: Any) -> None:
        vocab = getattr(model, "logits_vocab_size", None)
        if not isinstance(vocab, int) or vocab <= 0 or vocab == self.vocab_size:
            return
        logger.info("Sizing the MRv2 sampler by the model's logits head: vocab %s -> %d", self.vocab_size, vocab)
        self.vocab_size = vocab
        self.req_states.vocab_size = vocab
        # Kernel warmup sizes its structured-output bitmask from the config.
        arch_config = getattr(self.model_config, "model_arch_config", None)
        if arch_config is not None and getattr(arch_config, "vocab_size", vocab) != vocab:
            arch_config.vocab_size = vocab

    # ------------------------------------------------------------------
    # CUDA Graph: conditionally exclude FULL mode
    # ------------------------------------------------------------------

    def _exclude_unsupported_full_graphs(self) -> None:
        # Keep both native token- and request-keyed dispatch tables aligned
        # with the capture plan. Uniform decode tables contain FULL graphs.
        manager = self.cudagraph_manager
        assert manager is not None
        manager._capture_descs.pop(CUDAGraphMode.FULL, None)
        manager._decode_descs.clear()
        manager._candidates = {
            key: [desc for desc in candidates if desc.cg_mode != CUDAGraphMode.FULL]
            for key, candidates in manager._candidates.items()
        }
        logger.info("Excluded FULL CUDA graph capture for Omni model. PIECEWISE graphs will still be captured.")

    @staged_writes.runner_context
    def capture_model(self, *, profile_only: bool = False) -> int:
        """Handle CUDA graph capture for Omni models.

        Structured-output models use PIECEWISE graphs; FULL replay requires a
        tensor output unless the model declares the auxiliary-output contract.

        For PIECEWISE capture, the warmup pass runs with
        ``CUDAGraphMode.NONE`` which hits ``torch.empty_like(hidden_states)``
        in the cudagraph framework. If the model returns a tuple or
        ``OmniOutput``, that call crashes. We temporarily wrap the model's
        forward to extract only the tensor part during capture, then restore
        the original forward.
        """
        if self._exclude_full_graph:
            self._exclude_unsupported_full_graphs()

        # Wrap model forward during capture so structured returns don't crash
        # torch.empty_like() in the PIECEWISE warmup pass. A model with the FULL
        # aux-output contract instead hands the graph manager its leaves, which
        # it keeps in persistent buffers and returns on replay.
        if self._model_has_structured_output:
            original_forward = self.model.forward
            aux_outputs = self._full_graph_aux_outputs

            def _capture_forward(*args: Any, **kwargs: Any) -> Any:
                output = original_forward(*args, **kwargs)
                if aux_outputs:
                    # PIECEWISE replays this payload directly; only native
                    # FULL buffers (including NONE warmup) consume leaves.
                    if in_piecewise_cudagraph():
                        return output
                    return self._flatten_capture_aux_output(output)
                return self._prepare_cudagraph_capture_output(output)

            self.model.forward = _capture_forward  # type: ignore[assignment]
            use_aux = self.use_aux_hidden_state_outputs
            self.use_aux_hidden_state_outputs = use_aux or aux_outputs
            try:
                result = super().capture_model(profile_only=profile_only)
            finally:
                self.model.forward = original_forward  # type: ignore[assignment]
                self.use_aux_hidden_state_outputs = use_aux
        else:
            result = super().capture_model(profile_only=profile_only)

        # The MTP runner is a CUDAGraphWrapper, so during profiling upstream
        # has swapped it to the throwaway pool and clears it afterwards. Report
        # its pool with the rest in both passes.
        result += self._capture_mtp_graphs(profile_only)
        if profile_only:
            # Upstream discards captures in its temporary profiling pool.
            # Model-owned graphs must be recorded during the real capture.
            return result

        capture_duplex = getattr(self.model, "capture_duplex_graphs", None)
        if callable(capture_duplex):
            free_before = torch.accelerator.get_memory_info(self.device)[0] if self.device.type == "cuda" else 0
            capture_duplex()
            if self.device.type == "cuda":
                result += max(0, free_before - torch.accelerator.get_memory_info(self.device)[0])
        capture_first_frame = getattr(self.model, "capture_first_frame_graphs", None)
        if callable(capture_first_frame):
            capture_first_frame()
        capture_stream = getattr(self.model, "capture_stream_decode_graphs", None)
        if callable(capture_stream):
            sizes = [int(s) for s in self.model_state._get_mtp_capture_sizes()]
            capture_stream(sorted(set(sizes + [1])))
        if self._kstep_frames > 1 and self.device.type == "cuda" and torch.version.hip is None:
            from vllm_omni.worker.talker_cuda_graph import precapture_talker_kstep_graphs

            free_before = torch.accelerator.get_memory_info(self.device)[0]
            if precapture_talker_kstep_graphs(self):
                result += max(0, free_before - torch.accelerator.get_memory_info(self.device)[0])
        return result

    def _capture_mtp_graphs(self, profile_only: bool) -> int:
        """Capture the MTP graphs and return the device memory they took."""
        model_state = getattr(self, "model_state", None)
        is_graph_runner = getattr(model_state, "_is_mtp_graph_runner", None)
        if model_state is None or not callable(is_graph_runner) or not is_graph_runner():
            return 0
        torch.accelerator.synchronize()
        free_before = torch.accelerator.get_memory_info()[0]
        model_state.capture_mtp_graphs(self._dispatch_mtp_batch_descriptor, restore_capturing=profile_only)
        torch.accelerator.synchronize()
        return max(free_before - torch.accelerator.get_memory_info()[0], 0)

    def _dispatch_mtp_batch_descriptor(self, num_mtp_reqs: int) -> BatchExecutionDescriptor:
        capture_sizes = self.model_state._get_mtp_capture_sizes()
        captured_bucket = next(
            (size for size in sorted(capture_sizes) if num_mtp_reqs <= size <= self.scheduler_config.max_num_seqs),
            None,
        )
        if captured_bucket is None:
            return BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.NONE,
                num_tokens=num_mtp_reqs,
                num_reqs=num_mtp_reqs,
            )
        # MTP owns a FULL graph wrapper and capture buckets independently of
        # the backbone. Its replay must use the same mode as capture even when
        # the backbone excludes FULL graphs for structured outputs.
        return BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.FULL,
            num_tokens=captured_bucket,
            num_reqs=captured_bucket,
            uniform_token_count=1,
        )

    def _make_dummy_input_batch(
        self,
        num_reqs: int,
        num_tokens: int,
        *,
        max_query_len: int | None,
        is_padding: bool,
    ) -> InputBatch:
        return InputBatch.make_dummy(
            num_reqs,
            num_tokens,
            self.input_buffers,
            max_query_len=max_query_len,
            is_padding=is_padding,
        )

    def _forward_context(self, attn_metadata: Any, vllm_config: Any, **kwargs: Any):
        """Forward-context scope. NPU replaces this with the Ascend context."""
        kwargs.pop("in_profile_run", None)
        kwargs.pop("num_actual_tokens", None)
        return set_forward_context(attn_metadata, vllm_config, **kwargs)

    def _dispatch_batch_descriptor(
        self,
        *,
        num_reqs: int,
        num_toks: int,
        uniform_tok_count: int | None,
        num_active_loras: int,
        use_eager: bool,
        max_query_len: int | None,
        allow_skip_drafts: bool = False,
    ):
        return dispatch_cg_and_sync_dp(
            self.cudagraph_manager,
            num_reqs,
            num_toks,
            uniform_tok_count,
            self.dp_size,
            self.dp_rank,
            max_query_len=max_query_len,
            need_eager=use_eager,
            num_active_loras=num_active_loras,
            parallel_config=self.parallel_config,
            # This override never calls ubatch_runner.run. Selecting a
            # multi-ubatch descriptor would dispatch a shape the forward
            # does not execute.
            allow_ubatching=False,
            uniform_decode=uniform_tok_count == self.decode_query_len,
            allow_skip_drafts=allow_skip_drafts,
        )

    def _adjust_dispatch_token_count(
        self,
        batch_req_state: Any,
        num_toks: int,
        max_query_len: int | None,
    ) -> tuple[int, int | None]:
        if batch_req_state is None:
            return num_toks, max_query_len
        num_toks = batch_req_state.num_tokens
        if batch_req_state.has_prefill and not getattr(batch_req_state, "decode_graph_eligible", False):
            # Varlen decode graphs replay decodes only. Their query bound
            # alone would admit a short prefill.
            max_query_len = None
        if self.pcp_manager is not None:
            num_toks = self.pcp_manager.get_num_tokens_for_dispatch(
                batch_req_state.num_scheduled_tokens,
                batch_req_state.is_prefilling_np,
            )
        return num_toks, max_query_len

    def _apply_encoder_input_updates(self, scheduler_output: SchedulerOutput) -> None:
        # add_requests initializes RoPE positions from CPU metadata first.
        encoder_cache = self.encoder_cache
        if encoder_cache is None:
            return
        for req_id, updates in scheduler_output.encoder_input_updates.items():
            encoder_cache.update_encoder_inputs(req_id, updates)

    def _num_spec_tokens_to_schedule(self, scheduler_output: SchedulerOutput, dp_sync: Any) -> int:
        skip_drafts = dp_sync.skip_drafts if dp_sync is not None else scheduler_output.skip_drafts
        if skip_drafts:
            return 0
        return scheduler_output.num_spec_tokens_to_schedule

    def _resolve_talker_kstep_frames(self) -> int:
        if not current_omni_platform.is_cuda() or not getattr(self.model, "supports_multi_frame_decode", False):
            return 0
        from vllm_omni.model_executor.models.minicpmo_4_5.talker_kstep_contract import talker_kstep_frames

        frames = talker_kstep_frames(
            self.model_config.model_stage, self.vllm_config.speculative_config, model_config=self.model_config
        )
        supports_multi_frame_decode(self.model, mrv2=frames > 1)
        return frames

    def _prompt_logits_fn(self) -> Any:
        """Resolve stateless logits for prompt chunks and sampler warmup."""
        prompt_logits_fn = getattr(self.model, "compute_prompt_logits", None)
        return prompt_logits_fn if callable(prompt_logits_fn) else self.model.compute_logits

    @torch.inference_mode()
    def _dummy_sampler_run(self, hidden_states: Any) -> Any:
        """Warm the sampler without consuming request-local model state."""
        if self._kstep_frames > 1:
            warmup = getattr(self.model, "warmup_kstep_sampling_kernels", None)
            if self.device.type == "cuda" and torch.version.hip is None and callable(warmup):
                warmup(
                    self.device,
                    dtype=self.dtype,
                    frames=self._kstep_frames,
                    max_rows=min(self.max_num_reqs, 16),
                    vocab_size=self.vocab_size,
                )
            return None
        prompt_logits_fn = getattr(self.model, "compute_prompt_logits", None)
        if not callable(prompt_logits_fn):
            return super()._dummy_sampler_run(hidden_states)

        assert self.sampler is not None
        if self.model_state.dummy_sampler_run(self.sampler, hidden_states):
            return None

        num_reqs = hidden_states.shape[0]
        logits = prompt_logits_fn(hidden_states)
        dummy_input_batch = InputBatch.make_dummy(num_reqs, num_reqs, self.input_buffers)

        # Mirror vLLM 0.34's default sampler profiling passes. Only the logits
        # projection differs: dummy rows have no request-local sampling state.
        self.sampler(logits, dummy_input_batch)
        if current_omni_platform.is_cpu():
            return None

        warmup_params = SamplingParams.for_sampler_warmup()
        for req_idx in range(num_reqs):
            self.sampler.add_request(req_idx, warmup_params)
        self.sampler.apply_staged_writes()
        self.sampler(logits, dummy_input_batch)
        return None

    def _build_kstep_model_kwargs_extra(self, model_inputs: dict[str, Any], input_batch: InputBatch) -> dict[str, Any]:
        """Build per-request spans and codec state for the multi-frame loop."""
        num_reqs = input_batch.num_reqs
        spans = OmniModelState._request_token_spans(input_batch)
        extra: dict[str, Any] = {
            "model_intermediate_buffer": model_inputs.get("model_intermediate_buffer"),
            "runtime_additional_information": model_inputs.get("runtime_additional_information"),
            "request_token_spans": spans,
        }
        # Distinguish prefill spans from drafted decode spans.
        prefilling = getattr(input_batch, "is_prefilling_np", None)
        buffers = extra.get("model_intermediate_buffer")
        if prefilling is not None and isinstance(buffers, (list, tuple)):
            # Keep live decode buffers writable by the frame loop.
            marked = []
            for index, info in enumerate(buffers):
                if isinstance(info, dict) and index < len(prefilling) and bool(prefilling[index]):
                    prefill_info = dict(info)
                    prefill_info["_omni_is_prefill"] = True
                    marked.append(prefill_info)
                else:
                    marked.append(info)
            extra["model_intermediate_buffer"] = marked
            extra["runtime_additional_information"] = marked
        cast(SupportsMRv2MultiFrameDecode, self.model).prepare_kstep_inputs(
            extra,
            num_reqs=num_reqs,
            prefilling=prefilling,
            seed_ids=model_inputs.get("input_ids"),
            ib_ids=getattr(input_batch, "input_ids", None),
            logits_idx=getattr(input_batch, "logits_indices", None),
        )
        return extra

    def _run_kstep_model_forward(
        self,
        model_inputs: dict[str, Any],
        frames: int,
        extra: dict[str, Any],
    ) -> Any:
        """Execute each codec frame against its own one-query attention view."""
        from vllm.forward_context import get_forward_context

        from vllm_omni.worker import talker_multiframe

        spans = extra.get("request_token_spans") or []
        # Replace the first placeholder with the confirmed previous codec.
        cast(SupportsMRv2MultiFrameDecode, self.model).rewrite_kstep_initial_embeds(
            model_inputs.get("inputs_embeds"), extra, spans, model_inputs.get("input_ids")
        )
        from vllm_omni.worker.talker_cuda_graph import begin_cuda_narrow_step

        # The eager fallback needs the same per-frame positions and KV slots
        # as graph replay. Reusing the wide context would overwrite KV entries.
        narrow = begin_cuda_narrow_step(
            forward_context=get_forward_context(),
            frames=frames,
            positions=model_inputs["positions"],
            inputs_embeds=model_inputs.get("inputs_embeds"),
            spans=spans,
            graph_owner=self,
        )
        if narrow is None:
            raise RuntimeError("MiniCPM-o MRv2 K-step requires a one-query CUDA attention view")

        forward_inputs = model_inputs | extra
        forward_inputs.update(input_ids=None, positions=narrow.positions, inputs_embeds=narrow.inputs_embeds)

        def run_model() -> Any:
            return self.model(**forward_inputs)

        try:
            return talker_multiframe.run(
                model=self.model,
                run_model=run_model,
                after_forward=lambda: None,
                inputs_embeds=model_inputs.get("inputs_embeds"),
                input_ids=model_inputs.get("input_ids"),
                frames=frames,
                # Frame kwargs supply the Omni fields.
                model_kwargs={k: v for k, v in model_inputs.items() if k not in extra},
                model_kwargs_extra=extra,
                narrow=narrow,
                keep_cuda_narrow_on_decline=True,
            )
        finally:
            narrow.restore()

    def _try_run_talker_prefill_graph(
        self,
        model_inputs: dict[str, Any],
        input_batch: InputBatch,
    ) -> torch.Tensor | None:
        from vllm.forward_context import get_forward_context

        from vllm_omni.worker.talker_cuda_graph import run_cuda_talker_prefill_graph

        return run_cuda_talker_prefill_graph(
            forward_context=get_forward_context(),
            model=self.model,
            positions=model_inputs.get("positions"),
            inputs_embeds=model_inputs.get("inputs_embeds"),
            intermediate_tensors=model_inputs.get("intermediate_tensors"),
            num_reqs=int(input_batch.num_reqs),
            num_tokens=int(input_batch.num_tokens),
            graph_owner=self,
        )

    def _set_lora_inputs(self, input_batch: InputBatch) -> None:
        """Activate the step's adapters: one adapter id per scheduled token and one per logits row."""
        lora_inputs = self.lora_state.make_lora_inputs(
            input_batch.req_ids,
            input_batch.idx_mapping_np,
            input_batch.num_scheduled_tokens,
            np.diff(input_batch.cu_num_logits_np),
        )
        self._set_active_loras(*lora_inputs)

    @torch.inference_mode()
    @staged_writes.runner_context
    def execute_model(
        self,
        scheduler_output: SchedulerOutput,
        intermediate_tensors: IntermediateTensors | None = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        is_profile: bool = False,
        context_len: int = 0,
        valid_dummy_state_slots: bool = False,
        randomize_inputs: bool = False,
    ) -> Any:
        if not dummy_run:
            # Before finish_requests: finished writes escalate while their slots are live.
            self._prefix_cache_step_begin(scheduler_output)
            self._prepare_native_data_plane(scheduler_output)
            self.finish_requests(scheduler_output)
            self.free_states(scheduler_output)
            self.add_requests(scheduler_output)
            self.update_requests(scheduler_output)
            self._apply_encoder_input_updates(scheduler_output)
            self._sync_native_data_plane_payloads(scheduler_output)
            self.block_tables.apply_staged_writes()
            reanchor = getattr(self.model, "apply_duplex_kv_reanchor", None)
            if callable(reanchor):
                reanchor(self, scheduler_output=scheduler_output)
            if self.aux_output_connector is not None:
                self.aux_output_connector.begin_step(scheduler_output.aux_output_connector_metadata)
            if scheduler_output.total_num_scheduled_tokens == 0:
                empty_output = self.kv_connector.no_forward(scheduler_output)
                return self._attach_native_data_plane_signals(
                    self._merge_ec_connector_no_forward(scheduler_output, empty_output)
                )

        num_reqs = len(scheduler_output.num_scheduled_tokens)
        num_toks = scheduler_output.total_num_scheduled_tokens
        max_query_len = max(scheduler_output.num_scheduled_tokens.values())
        batch_req_state, uniform_tok_count = self.gather_batch_req_state(scheduler_output, dummy_run)
        num_toks, max_query_len = self._adjust_dispatch_token_count(batch_req_state, num_toks, max_query_len)
        num_active_loras = 0
        if self.lora_config:
            req_ids = list(scheduler_output.num_scheduled_tokens.keys())
            num_active_loras = get_num_active_loras_for_dispatch(
                self.lora_config,
                self.lora_state,
                req_ids,
                dummy_run,
            )
        # Encoder-decoder models: disable compilation when encoder inputs
        # are scheduled (dynamic cross-attention cache updates).
        skip_compiled = self.is_encoder_decoder and bool(scheduler_output.scheduled_encoder_inputs)
        decode_guard = getattr(self.model_state, "can_replay_decode", None)
        if decode_guard is not None and not dummy_run and not getattr(self, "_exclude_full_graph", True):
            skip_compiled = (
                skip_compiled or uniform_tok_count != 1 or not decode_guard(batch_req_state, self.req_states)
            )
        batch_desc, dp_sync = self._dispatch_batch_descriptor(
            num_reqs=num_reqs,
            num_toks=num_toks,
            uniform_tok_count=uniform_tok_count,
            num_active_loras=num_active_loras,
            use_eager=is_profile or skip_compiled,
            max_query_len=max_query_len,
            allow_skip_drafts=scheduler_output.skip_drafts,
        )

        if batch_desc.num_tokens == 0:
            empty_output = self.kv_connector.no_forward(scheduler_output)
            return self._attach_native_data_plane_signals(
                self._merge_ec_connector_no_forward(scheduler_output, empty_output)
            )

        runner_assisted_request = None
        if (
            not dummy_run
            and batch_desc.cg_mode == CUDAGraphMode.NONE
            and intermediate_tensors is None
            and batch_req_state is not None
            and num_reqs > 0
        ):
            request_hook = getattr(self.model, "get_runner_assisted_full_attention_metadata_request", None)
            context_hook = getattr(self.model, "set_runner_assisted_full_attention_metadata_context", None)
            if callable(request_hook) and callable(context_hook):
                runner_assisted_request = request_hook(
                    req_ids=batch_req_state.req_ids,
                    num_reqs=num_reqs,
                    num_scheduled_tokens=batch_req_state.num_scheduled_tokens,
                    num_computed_tokens=self.req_states.num_computed_tokens_np[batch_req_state.idx_mapping_np],
                    max_num_scheduled_tokens=max_query_len,
                    num_prompt_tokens=self.req_states.prompt_len.np[batch_req_state.idx_mapping_np],
                )
                if runner_assisted_request is not None:
                    if not isinstance(runner_assisted_request, RunnerAssistedFullAttentionMetadataRequest):
                        raise TypeError("runner-assisted full attention metadata hook returned an invalid request")
                    padded_desc = _runner_assisted_batch_descriptor(
                        batch_desc, runner_assisted_request, num_reqs, self.scheduler_config.max_num_seqs
                    )
                    if padded_desc is not None:
                        # Prepare the padded query locations, slot mappings,
                        # and block-table rows through the normal InputBatch
                        # path before requesting FULL attention metadata.
                        batch_desc = padded_desc
                    else:
                        runner_assisted_request = None

        if not dummy_run:
            assert batch_req_state is not None
            resumable_cache = getattr(self, "_resumable_append_cache", None)
            if resumable_cache:
                highwater = getattr(self, "_resumable_computed_highwater", None)
                if highwater is None:
                    highwater = self._resumable_computed_highwater = {}
                for req_id, req_idx, n_sched in zip(
                    batch_req_state.req_ids,
                    batch_req_state.idx_mapping_np,
                    batch_req_state.num_scheduled_tokens,
                    strict=True,
                ):
                    if req_id in resumable_cache:
                        next_end = int(self.req_states.num_computed_tokens_np[req_idx]) + int(n_sched)
                        if next_end > highwater.get(req_id, 0):
                            highwater[req_id] = next_end
            input_batch = self.prepare_inputs(scheduler_output, batch_req_state, batch_desc, num_active_loras)
            if runner_assisted_request is not None:
                # Preserve the uniform decode bound. Mixed graphs instead
                # need a stable varlen launch layout across packed layouts.
                query_bound = (
                    max_query_len
                    if runner_assisted_request.num_tokens_padded is None
                    else max(2, runner_assisted_request.num_tokens_padded)
                )
                input_batch = replace(input_batch, max_query_len=query_bound)
            block_tables, slot_mappings = self.prepare_attn(input_batch)
            self.model_state.preprocess_state(
                input_batch,
                block_tables,
                self.kv_cache_config,
                self.req_states.num_computed_tokens.gpu,
            )

            if self.lora_config:
                self._set_lora_inputs(input_batch)
            # Encode vision and audio before language-model attention metadata:
            # a long video's ViT FlashAttention workspace and the prefill's FA3
            # scheduler workspace do not fit together.
            input_ids, inputs_embeds, ec_connector_output = self._prepare_mm_inputs(
                scheduler_output,
                input_batch,
                dummy_run=False,
            )
        else:
            input_batch = self._make_dummy_input_batch(
                batch_desc.num_reqs or num_reqs,
                batch_desc.num_tokens,
                max_query_len=batch_desc.max_query_len,
                is_padding=not is_profile,
            )
            if randomize_inputs:
                input_batch.input_ids.random_(0, self.vocab_size)
            if self.pcp_manager is not None:
                input_batch = self.pcp_manager.prepare_inputs_for_capture_or_profile(input_batch)
            if not skip_attn_for_dummy_run:
                block_tables, slot_mappings = self.prepare_dummy_attn(input_batch, valid_dummy_state_slots)
                if context_len:
                    set_dummy_context(
                        input_batch,
                        self.block_tables,
                        context_len,
                        self.kv_cache_config.num_blocks,
                        self.max_model_len,
                        input_block_tables=block_tables,
                    )
            else:
                assert batch_desc.cg_mode != CUDAGraphMode.FULL, (
                    "Attention metadata is required for FULL CUDA graph dummy runs"
                )
                block_tables = None
                slot_mappings = None

        attn_metadata = None
        slot_mappings_by_layer = None
        # Models with their own unified decode graph need FULL attention
        # metadata even when the v2 runner itself is executing eagerly. Only
        # pad request/token metadata to the model-owned unified graph bucket.
        runner_assisted_full_attn = runner_assisted_request is not None
        runner_assisted_capture = runner_assisted_request is not None and runner_assisted_request.for_cudagraph_capture
        if not (dummy_run and skip_attn_for_dummy_run):
            assert slot_mappings is not None
            slot_mappings_by_layer = build_slot_mappings_by_layer(slot_mappings, self.kv_cache_config)
            assert block_tables is not None
            attn_metadata = self.model_state.prepare_attn(
                input_batch,
                CUDAGraphMode.FULL if runner_assisted_full_attn else batch_desc.cg_mode,
                block_tables,
                slot_mappings,
                self.attn_groups,
                self.kv_cache_config,
                for_capture=(dummy_run and batch_desc.cg_mode == CUDAGraphMode.FULL) or runner_assisted_capture,
            )
        if dummy_run:
            # Real steps encode above, before this metadata exists. Dummy steps
            # only fill the static embed buffer and do not run the ViT.
            input_ids, inputs_embeds, ec_connector_output = self._prepare_mm_inputs(
                scheduler_output,
                input_batch,
                dummy_run=True,
            )

        model_inputs: dict[str, Any] = {
            "input_ids": input_ids,
            "positions": input_batch.positions,
            "inputs_embeds": inputs_embeds,
            "intermediate_tensors": intermediate_tensors,
            **self.model_state.prepare_inputs(input_batch, self.req_states),
        }
        self._add_legacy_forward_inputs(model_inputs, input_batch)
        # ★ PRE-FORWARD: per-request preprocess + batched MTP.
        # Runs for ALL graph modes (FULL, PIECEWISE, NONE).
        # For FULL graph: OmniModelState provides a static inputs_embeds
        # buffer that was captured by the graph.  Preprocess writes
        # in-place to this buffer, and FULL graph replay reads the
        # updated values from the same tensor address.
        if not dummy_run:
            self.model_state.run_preprocess(
                input_batch,
                model_inputs,
                self.req_states,
                self._dispatch_mtp_batch_descriptor,
            )

        self.eplb.prepare_forward(self.model_config, input_batch.num_tokens)

        # Dummy/profile batches have no real codec history. Real K-step
        # batches use the frame loop's graph instead of the MRv2 graph manager.
        kstep_frames = 0
        kstep_extra: dict[str, Any] = {}
        if not dummy_run and not is_profile:
            from vllm_omni.worker import talker_multiframe

            expected_frames = self._kstep_frames
            if expected_frames and not any(is_warmup_request(req_id) for req_id in input_batch.req_ids):
                flush_for_reqs = getattr(self.model, "flush_cuda_kstep_feedback_for_requests", None)
                if callable(flush_for_reqs):
                    buffers = model_inputs.get("model_intermediate_buffer")
                    if isinstance(buffers, list) and len(buffers) == len(input_batch.req_ids):
                        flush_ids = [
                            str(info.get("req_id") or info.get("request_id") or rid) if isinstance(info, dict) else rid
                            for info, rid in zip(buffers, input_batch.req_ids, strict=True)
                        ]
                    else:
                        flush_ids = input_batch.req_ids
                    flush_for_reqs(flush_ids)
                else:
                    cast(SupportsMRv2MultiFrameDecode, self.model).flush_cuda_kstep_feedback()
                kstep_extra = self._build_kstep_model_kwargs_extra(model_inputs, input_batch)
            if kstep_extra and scheduler_output.scheduled_spec_decode_tokens:
                kstep_frames = talker_multiframe.applies(self.model, kstep_extra)
                scheduled_widths = {len(v) + 1 for v in scheduler_output.scheduled_spec_decode_tokens.values()}
                expected_step_frames = next(iter(scheduled_widths)) if len(scheduled_widths) == 1 else expected_frames
                if kstep_frames != expected_step_frames or kstep_frames > expected_frames:
                    raise RuntimeError(
                        f"MiniCPM-o scheduled {expected_step_frames}-frame Talker drafts "
                        "without an executable multi-frame decode batch"
                    )

        # Target layers a drafter reads (EAGLE-3, DFlash, DSpark). They ride in
        # the forward's tuple output, separate from the Omni auxiliary output.
        draft_aux_hidden_states = None
        # --- Model forward ---
        if batch_desc.cg_mode == CUDAGraphMode.FULL and kstep_frames <= 1:
            if not dummy_run and (stage_feedback := getattr(self.model_state, "stage_decode_feedback", None)):
                stage_feedback(input_batch)
            # FULL graph replay.  Preprocess already wrote to the static
            # inputs_embeds buffer above.
            assert self.cudagraph_manager is not None
            self.kv_connector.pre_forward(scheduler_output)
            self._last_multimodal_outputs = None
            stepped = self._full_graph_step_output(
                batch_desc,
                model_inputs=model_inputs,
                input_batch=input_batch,
            )
            if stepped is not None:
                # The platform loop already sampled this step.
                hidden_states = stepped.text_hidden_states
                self._last_aux_output = None
                if stepped.multimodal_outputs:
                    self._last_multimodal_outputs = cast(dict[str, Any], stepped.multimodal_outputs)
            else:
                replayed = self.cudagraph_manager.run_fullgraph(batch_desc)
                shared_aux = self._shares_drafter_aux_output()
                if self.use_aux_hidden_state_outputs and not shared_aux:
                    replayed, draft_aux_hidden_states = replayed
                hidden_states, self._last_aux_output = self._split_fullgraph_output(replayed)
                if shared_aux:
                    draft_aux_hidden_states = self._shared_drafter_aux(hidden_states, self._last_aux_output)
                if hasattr(self.model, "_last_captured_layers"):
                    self.model._last_captured_layers = self._last_aux_output
        else:
            batch_descriptor = BatchDescriptor(
                num_tokens=input_batch.num_tokens_after_padding,
                # vLLM 0.34 dropped BatchDescriptor.has_lora; num_active_loras
                # carries the lora state.
                num_active_loras=batch_desc.num_active_loras,
            )
            try:
                if runner_assisted_full_attn:
                    self.model.set_runner_assisted_full_attention_metadata_context(
                        enabled=True, num_reqs=input_batch.num_reqs
                    )
                with self._forward_context(
                    attn_metadata,
                    self.vllm_config,
                    num_tokens=input_batch.num_tokens_after_padding,
                    num_actual_tokens=input_batch.num_tokens,
                    in_profile_run=is_profile,
                    cudagraph_runtime_mode=CUDAGraphMode.FULL if runner_assisted_full_attn else batch_desc.cg_mode,
                    num_tokens_across_dp=dp_sync.num_tokens_across_dp if dp_sync is not None else None,
                    batch_descriptor=batch_descriptor,
                    slot_mapping=slot_mappings_by_layer,
                    skip_compiled=skip_compiled,
                    is_padding=input_batch.is_padding,
                ):
                    self.kv_connector.pre_forward(scheduler_output)
                    if kstep_frames > 1:
                        model_output = self._run_kstep_model_forward(model_inputs, kstep_frames, kstep_extra)
                    elif (
                        self._kstep_frames > 1
                        and kstep_frames == 0
                        and not dummy_run
                        and not is_profile
                        and not self.use_aux_hidden_state_outputs
                        and not self.lora_config
                        and getattr(self, "_talker_prefill_graph_cache", None)
                        and (
                            prefill_output := self._try_run_talker_prefill_graph(
                                model_inputs,
                                input_batch,
                            )
                        )
                        is not None
                    ):
                        model_output = prefill_output
                    elif batch_desc.cg_mode == CUDAGraphMode.PIECEWISE:
                        assert self.cudagraph_manager is not None
                        model_output = self.cudagraph_manager.run_pw_graph(
                            self.model,
                            model_inputs,
                        )
                    else:
                        model_output = self._call_model(
                            model_inputs,
                            input_batch=input_batch,
                            batch_desc=batch_desc,
                        )
            finally:
                if runner_assisted_full_attn:
                    self.model.set_runner_assisted_full_attention_metadata_context(enabled=False)

            # Extract hidden_states from model output.
            self._last_aux_output = None
            self._last_multimodal_outputs = None
            shared_aux = self._shares_drafter_aux_output()
            if self.use_aux_hidden_state_outputs and not shared_aux:
                model_output, draft_aux_hidden_states = model_output
            if isinstance(model_output, OmniOutput):
                hidden_states = model_output.text_hidden_states
                if model_output.multimodal_outputs:
                    self._last_multimodal_outputs = cast(dict[str, Any], model_output.multimodal_outputs)
            elif isinstance(model_output, tuple) and len(model_output) == 2:
                hidden_states, self._last_aux_output = model_output
                if hasattr(self.model, "_last_captured_layers"):
                    self.model._last_captured_layers = self._last_aux_output
            else:
                hidden_states = model_output
            if shared_aux:
                payload = self._last_multimodal_outputs or self._last_aux_output
                draft_aux_hidden_states = self._shared_drafter_aux(hidden_states, payload)
        if kstep_extra and kstep_frames == 0 and isinstance(hidden_states, torch.Tensor):
            kstep_extra["request_sample_eligible"] = [
                int(input_batch.num_computed_prefill_tokens_np[i]) + int(input_batch.num_scheduled_tokens[i])
                >= int(input_batch.prefill_len_np[i])
                for i in range(input_batch.num_reqs)
            ]
            output = self.model.make_omni_output(hidden_states, **kstep_extra)
            hidden_states = output.text_hidden_states
            self._last_multimodal_outputs = output.multimodal_outputs
        if (
            not dummy_run
            and isinstance(hidden_states, torch.Tensor)
            # These outputs are materialized by make_omni_output() in the AR
            # sampling phase, so their state update must wait for that phase.
            and not getattr(self.model, "postprocess_requires_multimodal_outputs", False)
        ):
            self.model_state.run_postprocess(hidden_states, input_batch)

        self.execute_model_state = ExecuteModelState(
            input_batch=input_batch,
            attn_metadata=attn_metadata,
            slot_mappings_by_layer=slot_mappings_by_layer,
            hidden_states=hidden_states,
            aux_hidden_states=draft_aux_hidden_states,
            dp_sync_state=dp_sync,
            finished_req_ids=scheduler_output.finished_req_ids,
            ec_connector_output=ec_connector_output,
            cudagraph_stats=None,
            num_spec_tokens_to_schedule=self._num_spec_tokens_to_schedule(scheduler_output, dp_sync),
        )

        assert isinstance(hidden_states, torch.Tensor)
        return None

    def _full_graph_step_output(self, batch_desc, *, model_inputs, input_batch):
        """Platform hook for FULL-graph replay; None keeps the stock replay."""
        return None

    def _call_model(self, model_inputs: dict[str, Any], *, input_batch: Any, batch_desc: Any) -> Any:
        """Invoke the model once; platform runners may override for frame loops."""
        self._resolve_forward_signature()
        if not self._forward_accepts_var_kwargs and self._forward_param_names is not None:
            # Filter the whole dict, not just the legacy keys: the model state adds
            # model_intermediate_buffer / runtime_additional_information /
            # seq_token_counts, which a fixed core-style forward() cannot bind either.
            model_inputs = {name: value for name, value in model_inputs.items() if name in self._forward_param_names}
        return self.model(**model_inputs)

    # ------------------------------------------------------------------
    # Request lifecycle: update intermediate buffer from cached requests
    # ------------------------------------------------------------------

    def update_requests(self, scheduler_output: SchedulerOutput) -> None:
        """Merge updated additional_information into intermediate_buffer.

        Apply cached request updates from the scheduler to the runner's
        intermediate buffer. Connector payloads arrive via the data plane.
        """
        super().update_requests(scheduler_output)

        apply_update = getattr(self.model, "apply_text_input_update", None)
        cached = scheduler_output.scheduled_cached_reqs
        addl_info = getattr(cached, "additional_information", None)
        if not addl_info:
            return
        for req_id, info in addl_info.items():
            if info is None:
                continue
            req_idx = self.req_states.req_id_to_index.get(req_id)
            if req_idx is None:
                continue
            resolved = _resolve_additional_information(info)
            if resolved:
                if callable(apply_update):
                    apply_update(self.model_state.intermediate_buffer.buffers[req_idx], resolved, replace=False)
                gpu_keys: set[tuple[str, str]] = getattr(self.model, "gpu_resident_buffer_keys", set())
                self.model_state.intermediate_buffer.update(req_idx, resolved, gpu_keys)

    # ------------------------------------------------------------------
    # Request lifecycle: clean up intermediate buffer on finish
    # ------------------------------------------------------------------

    def finish_requests(self, scheduler_output: SchedulerOutput) -> None:
        self._same_step_resumed_req_ids = set()
        self._same_step_resumed_matches = {}
        lifecycle_hook = getattr(type(self.model_state), "get_request_lifecycle", None)
        lifecycle = lifecycle_hook(self.model_state, scheduler_output) if lifecycle_hook is not None else None
        if lifecycle is not None and lifecycle.reset_req_ids:
            # Keep scheduler-owned completion metadata unchanged. Only the
            # worker resets the old phase before add_requests admits its reuse.
            scheduler_output = replace(
                scheduler_output,
                finished_req_ids=scheduler_output.finished_req_ids | lifecycle.reset_req_ids,
            )
        # IMPORTANT: Must query req_id_to_index BEFORE super().finish_requests()
        # because super() calls req_states.remove_request(req_id) which pops the
        # mapping and returns the slot index to free_indices.
        finished = scheduler_output.finished_req_ids
        # Scheduler decisions the model follows this step, before it frees finished requests' state.
        on_scheduled = getattr(self.model, "on_scheduler_output", None)
        if callable(on_scheduled):
            on_scheduled(scheduler_output)
        if self._mm_rng_state is not None:
            for req_id in finished:
                self._mm_rng_state.discard(req_id)
        on_finished = getattr(self.model, "on_requests_finished", None)
        if finished and callable(on_finished):
            # Request-owned state outlives generation slots and chunk boundaries.
            # Notify even if the last chunk already released its runner slot.
            on_finished(finished)
        finish_state = getattr(self.model_state, "on_requests_finished", None)
        if finished and callable(finish_state):
            finish_state(finished)
        preempted = scheduler_output.preempted_req_ids
        release_req_ids = lifecycle.release_req_ids if lifecycle is not None else frozenset()
        same_step_resumed = (
            self._same_step_resumable_preempted_ids(scheduler_output, preempted, finished, release_req_ids)
            if preempted
            else set()
        )
        effective_preempted = preempted - same_step_resumed if same_step_resumed else preempted
        suspend_state = getattr(self.model_state, "on_request_preempted", None)
        if effective_preempted and callable(suspend_state):
            for req_id in effective_preempted - finished:
                idx = self.req_states.req_id_to_index.get(req_id)
                if idx is not None:
                    suspend_state(req_id, idx)
        all_done = finished | effective_preempted if effective_preempted else finished
        cache = getattr(self, "_resumable_append_cache", None)
        highwater = getattr(self, "_resumable_computed_highwater", None)
        if cache is not None:
            for req_id in all_done:
                cache.pop(req_id, None)
                if highwater is not None:
                    highwater.pop(req_id, None)
        for req_id in all_done:
            idx = self.req_states.req_id_to_index.get(req_id)
            if idx is not None:
                self.model_state.remove_request(idx)
        super_output = (
            replace(scheduler_output, preempted_req_ids=effective_preempted) if same_step_resumed else scheduler_output
        )
        super().finish_requests(super_output)
        if lifecycle is not None:
            for req_id in sorted(lifecycle.release_req_ids - all_done):
                self._remove_request(req_id)
        self._same_step_resumed_req_ids = same_step_resumed
