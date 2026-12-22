# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""OmniARModelRunner — autoregressive stage runner on MR V2.

Extends ``OmniGPUModelRunner`` with:

* ``OmniOutput`` post-processing in ``sample_tokens``
* Per-request ``pooler_output`` construction (hidden + multimodal slices)
* Async D2H copy via ``OmniAsyncOutput`` for non-blocking output transfer
* Cross-stage KV extraction before state cleanup
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
from typing import Any, cast

import numpy as np
import torch
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.all2all_utils import (
    get_ep_all2all_manager,
)
from vllm.utils.torch_utils import PIN_MEMORY
from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
from vllm.v1.outputs import AsyncModelRunnerOutput, KVConnectorOutput, ModelRunnerOutput
from vllm.v1.watermarking.gpu_sampler import GPUWatermarkSampler
from vllm.v1.worker.gpu.eplb_utils import step_eplb_after
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator
from vllm.v1.worker.gpu.spec_decode.utils import get_drafter_hidden_states
from vllm.v1.worker.workspace import use_workspace_lane

from vllm_omni.core.sched.omni_scheduling_coordinator import uses_native_resumable_speech
from vllm_omni.data_entry_keys import OmniPayload, flatten_payload
from vllm_omni.distributed.omni_connectors.kv_transfer_manager import (
    OmniKVTransferManager,
)
from vllm_omni.distributed.omni_connectors.utils.config import stage_sends_async_output
from vllm_omni.model_executor.models.interfaces import SupportsMRv2MultiFrameDecode
from vllm_omni.model_executor.models.output_templates import OmniOutput
from vllm_omni.outputs import OmniModelRunnerOutput
from vllm_omni.utils.mm_outputs import partition_flat_payload, snapshot_mm_payload
from vllm_omni.worker.action_capture import encode_action_capture_step
from vllm_omni.worker.sparse_audio import resolve_sparse_mm_routing
from vllm_omni.worker_v2.mooncake_capture import snapshot_mooncake_output
from vllm_omni.worker_v2.omni_model_runner import OmniGPUModelRunner
from vllm_omni.worker_v2.omni_sampler import sample_with_output
from vllm_omni.worker_v2.output_snapshot import PackedOutputSnapshot, RequestOutputSnapshot, pack_output_snapshot
from vllm_omni.worker_v2.streaming_audio import StreamingAudioSnapshot
from vllm_omni.worker_v2.warmup import is_warmup_request

logger = init_logger(__name__)
_ASYNC_MM_SNAPSHOT_MAX_BUCKETS_PER_SLOT = 64
_SPARSE_AUDIO_META_FIELDS = frozenset({"req_id", "sparse_audio"})
_SPARSE_AUDIO_PROTOCOL_KEYS = frozenset({"meta.req_id", "meta.sparse_audio"})
_PREPROCESS_FAILURE_FALLBACK = "Model preprocess failed for this request"
# Per-request last-layer hidden states for opted-in requests ride the
# ``multimodal_output`` channel (``CompletionOutput.multimodal_output``) under
# this key. It is the name RL teacher consumers already read, and unlike
# ``"hidden_states"`` it is not one of the reserved ``OmniPayload`` nests in
# ``data_entry_keys`` (thinker -> talker ``hidden_states.*`` pooler entries).
TEACHER_HIDDEN_STATES_KEY = "teacher_hidden_states"


def _without_sparse_audio_protocol(payload: dict[str, Any]) -> dict[str, Any]:
    """Remove routing-only sparse-audio metadata from a client payload."""
    nested_meta = payload.get("meta")
    has_nested_protocol = isinstance(nested_meta, dict) and bool(_SPARSE_AUDIO_META_FIELDS.intersection(nested_meta))
    if not _SPARSE_AUDIO_PROTOCOL_KEYS.intersection(payload) and not has_nested_protocol:
        return payload
    stripped = {key: value for key, value in payload.items() if key not in _SPARSE_AUDIO_PROTOCOL_KEYS}
    meta = stripped.get("meta")
    if isinstance(meta, dict):
        meta = {key: value for key, value in meta.items() if key not in _SPARSE_AUDIO_META_FIELDS}
        if meta:
            stripped["meta"] = meta
        else:
            stripped.pop("meta")
    return stripped


def _resolve_sparse_pooler_routing(
    multimodal_outputs: dict[str, Any],
    req_ids: list[str] | None,
    engine_output_type: str = "audio",
) -> tuple[dict[str, int], bool]:
    if req_ids is None:
        return {}, False
    _downstream, sparse_mm_index, audio_sparse_output = resolve_sparse_mm_routing(
        engine_output_type=engine_output_type,
        req_ids_output_copy=req_ids,
        downstream_req_ids=req_ids,
        multimodal_outputs=multimodal_outputs,
    )
    return sparse_mm_index, audio_sparse_output


def _copy_mm_to_snapshot_slot(value: Any, slot: dict[tuple[Any, ...], torch.Tensor], path: tuple[Any, ...] = ()) -> Any:
    if not path and isinstance(value, dict):
        packed = pack_output_snapshot(value, slot, max_buckets=_ASYNC_MM_SNAPSHOT_MAX_BUCKETS_PER_SLOT)
        if packed is not None:
            return packed
    if isinstance(value, torch.Tensor):
        bucket_key = path + (tuple(value.shape), value.dtype, value.device)
        cached = slot.get(bucket_key)
        if cached is None:
            if len(slot) >= _ASYNC_MM_SNAPSHOT_MAX_BUCKETS_PER_SLOT:
                return value.detach().clone()
            cached = torch.empty_like(value)
            slot[bucket_key] = cached
        cached.copy_(value)
        return cached
    if isinstance(value, dict):
        return {key: _copy_mm_to_snapshot_slot(item, slot, path + (key,)) for key, item in value.items()}
    if isinstance(value, list):
        return [_copy_mm_to_snapshot_slot(item, slot, path + (index,)) for index, item in enumerate(value)]
    if isinstance(value, tuple):
        return tuple(_copy_mm_to_snapshot_slot(item, slot, path + (index,)) for index, item in enumerate(value))
    return value


def _has_cuda_tensor(value: Any) -> bool:
    if isinstance(value, torch.Tensor):
        return value.device.type == "cuda"
    if isinstance(value, dict):
        return any(_has_cuda_tensor(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_has_cuda_tensor(item) for item in value)
    return False


@dataclass
class DraftInputs:
    """Forward state the speculator reads after sampling."""

    attn_metadata: Any
    slot_mappings_by_layer: Any
    hidden_states: torch.Tensor
    aux_hidden_states: list[torch.Tensor] | None
    dp_sync_state: Any
    num_spec_tokens: int


def _guard_graph_replay_for_pooler_copy(
    main_stream: Any,
    copy_event: Any,
    *,
    need_pooler: bool,
    async_chunk: bool,
) -> None:
    """Keep static graph outputs alive until non-snapshotted D2H completes."""
    if need_pooler and not async_chunk:
        main_stream.wait_event(copy_event)


def _client_multimodal_output_keys(model: object) -> tuple[str, ...]:
    """Flattened payload keys the model requires on the client channel.

    The async-chunk split sends only fixed allowlisted roots to the client.
    A model whose client-side consumer reads other per-step outputs (for
    example Nemotron VoiceChat's function-call tokens) declares them in
    ``omni_client_multimodal_output_keys``.
    """
    raw = getattr(model, "omni_client_multimodal_output_keys", ())
    if not isinstance(raw, tuple) or any(not isinstance(key, str) or not key for key in raw):
        raise TypeError("omni_client_multimodal_output_keys must be a tuple of non-empty strings")
    if len(raw) != len(set(raw)):
        raise ValueError("omni_client_multimodal_output_keys must not contain duplicates")
    return raw


class OmniARModelRunner(OmniGPUModelRunner):
    """AR stage runner. Produces per-request hidden states + multimodal outputs."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.kv_transfer_manager: OmniKVTransferManager | None = None
        self._kv_extracted_req_ids: list[str] | None = None
        self._kv_req_block_ids: dict[str, tuple[list[int], ...]] = {}
        self._async_mm_snapshot_slots: list[dict[tuple[Any, ...], torch.Tensor]] = [{} for _ in range(4)]
        self._async_mm_snapshot_events: list[torch.cuda.Event | None] = [None] * 4
        self._async_mm_snapshot_pending = [False] * 4
        self._async_mm_snapshot_cursor = 0
        self._last_multimodal_snapshot_slot: int | None = None
        # Per-step capture payloads keyed by request id, and the ids that sampled a
        # unit this step; consumed when the model-runner output is built.
        self._action_capture_step: dict[str, bytes] = {}
        self._action_capture_expected_ids: set[str] = set()

    def _dummy_run(self, num_tokens: int, *args: Any, **kwargs: Any) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        # Upstream autotuning uses the batch token budget even when one dummy
        # request would exceed the context-sized attention block table.
        # This also bounds activation profiling to a schedulable batch. Remove
        # the override once upstream caps dummy requests at max_model_len.
        num_tokens = min(num_tokens, self.max_num_reqs * self.max_model_len)
        return super()._dummy_run(num_tokens, *args, **kwargs)

    @property
    def _model_state_drafts(self) -> bool:
        """Whether the speculator drafts through the model state (Higgs audio)."""
        return hasattr(self.speculator, "bind_model_state")

    def load_model(self, *args: Any, **kwargs: Any) -> None:
        super().load_model(*args, **kwargs)
        if self._model_state_drafts:
            # The model state embeds and verifies these drafts in its sampler.
            self.speculator.bind_model_state(self.model_state)
            return
        if (
            self.num_speculative_steps > 0
            and self.is_last_pp_rank
            and self.rejection_sampler is None
            and self._kstep_frames == 0
        ):
            raise ValueError(
                "MRv2 AR speculative decoding requires a rejection sampler; check the model's custom sampler"
            )

    def _ensure_kv_transfer_manager(self) -> OmniKVTransferManager:
        if self.kv_transfer_manager is None:
            self.kv_transfer_manager = OmniKVTransferManager.from_vllm_config(self.vllm_config, self.model_config)
        return self.kv_transfer_manager

    # ------------------------------------------------------------------
    # execute_model: KV transfer pre-hook + delegate to super
    # ------------------------------------------------------------------

    def _cache_mamba_block_ids(self, scheduler_output: SchedulerOutput) -> None:
        """Record per-group Mamba/GDN physical block indices directly from scheduled_new_reqs."""
        mamba_group_ids = getattr(self.model_state, "_mamba_kv_group_ids", ())
        if not mamba_group_ids:
            return
        cache: dict[str, dict[int, int]] | None = getattr(self, "_req_mamba_block_ids", None)
        if cache is None:
            cache = {}
            self._req_mamba_block_ids: dict[str, dict[int, int]] = cache
        for req_id in getattr(scheduler_output, "finished_req_ids", ()):
            cache.pop(req_id, None)
        for new_req in getattr(scheduler_output, "scheduled_new_reqs", ()):
            block_ids = getattr(new_req, "block_ids", None)
            if not block_ids:
                continue
            gid_map: dict[int, int] = {}
            for gid in mamba_group_ids:
                if gid < len(block_ids) and block_ids[gid]:
                    gid_map[gid] = int(block_ids[gid][0])
            if gid_map:
                cache[new_req.req_id] = gid_map

    def _apply_hybrid_checkpoint_ops(
        self,
        scheduler_output: SchedulerOutput,
        *,
        phase: str,
        truncate_block_tables: bool = True,
    ) -> None:
        """Execute scheduler-emitted hybrid (KV + GDN/Mamba) checkpoint ops on the CUDA stream."""
        ops = getattr(scheduler_output, "omni_checkpoint_ops", None)
        if not ops:
            return
        apply_fn = getattr(self.model_state, "apply_checkpoint_ops", None)
        if not callable(apply_fn):
            return
        mamba_group_ids = set(getattr(self.model_state, "_mamba_kv_group_ids", ()))
        tensor_group_ids = list(getattr(self.model_state, "_mamba_tensor_group_ids", ()))
        block_tables = getattr(self, "block_tables", None)
        raw_tables = getattr(block_tables, "block_tables", ()) if block_tables is not None else ()
        full_attn_tables = [bt for idx, bt in enumerate(raw_tables) if idx not in mamba_group_ids]
        cached_mamba_blocks = getattr(self, "_req_mamba_block_ids", None) or {}
        new_req_ids = {r.req_id for r in getattr(scheduler_output, "scheduled_new_reqs", ())}

        def _mamba_block_idx(req_id: str) -> list[int] | None:
            if not mamba_group_ids or not tensor_group_ids:
                return None
            gid_map = cached_mamba_blocks.get(req_id)
            if gid_map and all(gid in gid_map for gid in tensor_group_ids):
                return [gid_map[gid] for gid in tensor_group_ids]
            if not raw_tables:
                return None
            req_idx = self.req_states.req_id_to_index.get(req_id)
            if req_idx is None:
                return None
            indices: list[int] = []
            for gid in tensor_group_ids:
                if gid >= len(raw_tables):
                    return None
                bt = raw_tables[gid]
                if hasattr(bt, "block_table_np"):
                    indices.append(int(bt.block_table_np[req_idx, 0]))
                elif hasattr(bt, "np"):
                    indices.append(int(bt.np[req_idx, 0]))
                elif hasattr(bt, "gpu"):
                    indices.append(int(bt.gpu[req_idx, 0].item()))
                else:
                    return None
            return indices

        # Requests re-added in scheduled_new_reqs already had add_requests() apply
        # exact tokens/sampling_params/block_tables(overwrite=True); only cached
        # updates need pre_update_requests truncation or req_states re-sync.
        filtered_ops = [op for op in ops if not (phase == "pre_update_requests" and op.request_id in new_req_ids)]
        if not filtered_ops:
            return
        sync_req_states = not all(op.request_id in new_req_ids for op in filtered_ops if op.op == "restore")

        apply_bt = getattr(self, "_apply_block_table_staged_writes_if_available", None)
        apply_fn(
            filtered_ops,
            phase=phase,
            mamba_block_idx_for_req=_mamba_block_idx,
            req_states=self.req_states if sync_req_states else None,
            full_attn_block_tables=full_attn_tables if sync_req_states else (),
            apply_block_table_writes=apply_bt if (callable(apply_bt) and sync_req_states) else None,
            mtp_state=getattr(self, "mtp_model_state", None),
            data_plane=getattr(self, "_omni_data_plane", None),
            truncate_block_tables=truncate_block_tables and sync_req_states,
        )

    def add_requests(self, scheduler_output: SchedulerOutput) -> None:
        super().add_requests(scheduler_output)
        self._cache_mamba_block_ids(scheduler_output)

    def update_requests(self, scheduler_output: SchedulerOutput) -> None:
        """Apply hybrid checkpoint block truncation before and state restore after MRv2 updates."""
        self._cache_mamba_block_ids(scheduler_output)
        self._apply_hybrid_checkpoint_ops(scheduler_output, phase="pre_update_requests")
        super().update_requests(scheduler_output)
        self._apply_hybrid_checkpoint_ops(scheduler_output, phase="pre_forward", truncate_block_tables=False)

    def execute_model(
        self,
        scheduler_output: SchedulerOutput,
        intermediate_tensors: Any | None = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        is_profile: bool = False,
        context_len: int = 0,
        valid_dummy_state_slots: bool = False,
        randomize_inputs: bool = False,
    ) -> Any:
        self._receive_only_output = None
        self._pd_mixed_ready = None
        flush_pending_metadata = getattr(self.model, "flush_pending_metadata", None)
        if callable(flush_pending_metadata):
            # Capture and unsuccessful forwards can leave unassigned metadata.
            # Discard it without clearing metadata already bound to live requests.
            flush_pending_metadata(())
        if not dummy_run:
            self._handle_kv_transfer_pre(scheduler_output)
            self._handle_kv_receive_pre(scheduler_output)
            receive_only = set(getattr(scheduler_output, "pd_receive_only_req_ids", ()) or ())
            scheduled_ids = set(getattr(scheduler_output, "num_scheduled_tokens", {}) or {})
            if (
                receive_only
                and receive_only == scheduled_ids
                and not getattr(self.scheduler_config, "async_scheduling", False)
            ):
                received = receive_only.intersection(getattr(self, "_kv_recv_req_ids", ()) or ())
                # A receive-only step can coincide with other requests
                # finishing. Free those runner slots before admitting the
                # receive-only rows, otherwise the runner's fixed-size
                # free-index pool leaks and later high-concurrency steps hit
                # "No free indices".
                self.finish_requests(scheduler_output)
                self.free_states(scheduler_output)
                # Register the request in runner state without running a
                # forward. The next (real decode) step arrives as a cached
                # request and requires req_states/block tables to exist.
                self.add_requests(scheduler_output)
                self.update_requests(scheduler_output)
                output = OmniModelRunnerOutput(
                    req_ids=list(receive_only),
                    sampled_token_ids=[[] for _ in receive_only],
                    prompt_logprobs_dict={},
                    kv_connector_output=None,
                )
                output.pd_kv_ready_req_ids = received
                logger.debug("PD receive-only step reqs=%s ready=%s", sorted(receive_only), sorted(received))
                # Async scheduling calls sample_tokens() after execute_model();
                # stash the receive-only result for that call instead of running
                # a sampler with no forward state.
                self._receive_only_output = output
                return output
        previous_state = self.execute_model_state if not dummy_run else None
        output = super().execute_model(
            scheduler_output,
            intermediate_tensors,
            dummy_run=dummy_run,
            skip_attn_for_dummy_run=skip_attn_for_dummy_run,
            is_profile=is_profile,
            context_len=context_len,
            valid_dummy_state_slots=valid_dummy_state_slots,
            randomize_inputs=randomize_inputs,
        )
        if not dummy_run:
            self._apply_hybrid_checkpoint_ops(scheduler_output, phase="post_forward")
        state = self.execute_model_state
        if not dummy_run and state is not None and state is not previous_state:
            # Preserve model-owned RoPE metadata in the actual forward order
            # before the next step exports the finished requests' KV caches.
            if callable(flush_pending_metadata):
                flush_pending_metadata(state.input_batch.req_ids)
        if not dummy_run and isinstance(output, (ModelRunnerOutput, AsyncModelRunnerOutput)):
            output = self._finalize_runner_output(output, idle=not scheduler_output.total_num_scheduled_tokens)
        if (
            not dummy_run
            and receive_only
            and receive_only != scheduled_ids
            and not getattr(self.scheduler_config, "async_scheduling", False)
        ):
            forwarded = receive_only.intersection(getattr(self, "_kv_recv_req_ids", ()) or ())
            if forwarded:
                if output is None:
                    # Sync execution returns None here and the engine follows
                    # with sample_tokens(); attach the ack there.
                    self._pd_mixed_ready = forwarded
                else:
                    output.pd_kv_ready_req_ids = forwarded
                    output.pd_kv_forwarded_req_ids = forwarded
        return output

    @torch.inference_mode()
    def _finalize_runner_output(
        self, output: ModelRunnerOutput | AsyncModelRunnerOutput, *, idle: bool
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput:
        state = self.model_state
        finalize = getattr(type(state), "finalize_runner_output", None)
        return output if finalize is None else finalize(state, output, idle=idle)

    # ------------------------------------------------------------------
    # sample_tokens: OmniOutput handling + pooler_output + async D2H
    # ------------------------------------------------------------------

    def sample(self, hidden_states, input_batch, grammar_output):
        # An explicitly declared model-state hook may return already determined
        # tokens. Unsupported sampling features retain the upstream path.
        sample_determined = getattr(type(self.model_state), "sample_determined_tokens", None)
        if (
            sample_determined is not None
            and grammar_output is None
            and self.batch_sharder is None
            and self.pp_handler is None
            and input_batch.num_draft_tokens == 0
            and input_batch.num_reqs > 0
        ):
            output = sample_determined(self.model_state, input_batch, self.sampler)
            if output is not None:
                return output, output.num_sampled, output.num_rejected
        return super().sample(hidden_states, input_batch, grammar_output)

    @torch.inference_mode()
    @step_eplb_after()
    def sample_tokens(self, grammar_output: GrammarOutput | None) -> ModelRunnerOutput | AsyncModelRunnerOutput | None:
        receive_only = getattr(self, "_receive_only_output", None)
        if receive_only is not None:
            self._receive_only_output = None
            return receive_only
        kv_extracted = self._kv_extracted_req_ids
        self._kv_extracted_req_ids = None

        if self.execute_model_state is None:
            return None

        input_batch = self.execute_model_state.input_batch
        hidden_states = self.execute_model_state.hidden_states
        finished_req_ids = self.execute_model_state.finished_req_ids
        ec_connector_output = self.execute_model_state.ec_connector_output
        draft_inputs = None
        if self.num_speculative_steps > 0:
            draft_inputs = DraftInputs(
                attn_metadata=self.execute_model_state.attn_metadata,
                slot_mappings_by_layer=self.execute_model_state.slot_mappings_by_layer,
                hidden_states=hidden_states,
                aux_hidden_states=self.execute_model_state.aux_hidden_states,
                dp_sync_state=self.execute_model_state.dp_sync_state,
                num_spec_tokens=self.execute_model_state.num_spec_tokens_to_schedule,
            )
        pending_aux_output = None
        if self.aux_output_connector is not None:
            pending_aux_output = self.aux_output_connector.prepare_output(input_batch)
        self.execute_model_state = None

        # --- Omni: reconstruct raw model output and post-process ---
        aux = self._last_aux_output
        self._last_aux_output = None
        multimodal_outputs = self._last_multimodal_outputs
        self._last_multimodal_outputs = None
        snapshot_slot = None
        self._last_multimodal_snapshot_slot = None
        raw_output = self._reconstruct_raw_model_output(
            hidden_states=hidden_states,
            multimodal_outputs=multimodal_outputs,
            aux=aux,
        )
        text_hidden, multimodal_outputs = self.model_state.postprocess_model_output(
            raw_output, input_batch, self.req_states
        )
        # Per-request hidden-state opt-in (RL teacher rollouts): slice the
        # logits-consumed tensor now, while input_batch still reflects this
        # step's schedule; OmniAsyncOutput owns the D2H copy.
        hidden_state_slices = self._collect_hidden_state_slices(text_hidden, input_batch)
        if getattr(self.model, "postprocess_requires_multimodal_outputs", False):
            # The raw forward cannot publish this state: make_omni_output()
            # above creates the current feedback frame.
            self.model_state.run_postprocess(text_hidden, input_batch, multimodal_outputs)
        prefix_cache_rewrite = self._prefix_cache_save_mrv2(input_batch, text_hidden, multimodal_outputs)
        mooncake_rewrite = snapshot_mooncake_output(self, input_batch)

        uses_scheduler_speculative_payload = self._uses_scheduler_speculative_payload()
        if (
            not uses_scheduler_speculative_payload
            and bool(getattr(self.model_config, "async_chunk", False))
            and multimodal_outputs
        ):
            multimodal_outputs = self._retain_multimodal_outputs(multimodal_outputs)
            snapshot_slot = self._last_multimodal_snapshot_slot
            self._last_multimodal_snapshot_slot = None

        # --- Standard v2 sampling ---
        sampling_context = nullcontext()
        model_sampling_context = getattr(self.model, "mrv2_sampling_context", None)
        needs_runtime_info = getattr(self.model, "mrv2_sampling_needs_runtime_info", False) is True
        if callable(model_sampling_context) and (
            needs_runtime_info or getattr(self.model, "logitsprocs_need_output_token_ids", False)
        ):
            # seq_lens includes this forward's input, but not its sampled token:
            # final prefill has zero prior outputs; the first decode has one.
            num_reqs = input_batch.num_reqs
            request_slots = input_batch.idx_mapping[:num_reqs]
            sequence_lengths = input_batch.seq_lens[:num_reqs]
            runtime_kwargs = {}
            if needs_runtime_info:
                runtime_kwargs["runtime_additional_information"] = self.model_state.intermediate_buffer.gather(
                    input_batch
                )
                if input_batch.num_draft_tokens:
                    # Verification produces one logit row per candidate position.
                    # Use the positions and request slots selected by the sampler.
                    sequence_lengths = input_batch.positions[input_batch.logits_indices] + 1
                    request_slots = input_batch.expanded_idx_mapping
                    # Adaptive verification can reassign rows on the device
                    # even when admitted draft counts are not copied to the host.
                    runtime_kwargs["num_logits_per_req"] = input_batch.cu_num_logits.diff().tolist()
            num_output_tokens = sequence_lengths - self.req_states.prompt_len.gpu[request_slots]
            sampling_context = model_sampling_context(
                req_ids=input_batch.req_ids,
                num_output_tokens=num_output_tokens,
                **runtime_kwargs,
            )
        with sampling_context:
            sampling_output = sample_with_output(
                self.sampler, self.sample, text_hidden, input_batch, self.req_states, grammar_output
            )
        sampler_output = sampling_output.sampler_output
        num_sampled, num_rejected = sampling_output.num_sampled, sampling_output.num_rejected
        if sampling_output.multimodal_outputs is not None:
            multimodal_outputs = sampling_output.multimodal_outputs
        finalize_pooler_payload = None
        finalize_multimodal = sampling_output.finalize_multimodal
        if uses_scheduler_speculative_payload and multimodal_outputs:
            # MRv2 rejection sampling reports valid widths separately from the
            # padded token buffer. Mask unused columns before the model lookup.
            sampled = sampler_output.sampled_token_ids
            valid = torch.arange(sampled.shape[1], device=sampled.device) < num_sampled[:, None]
            multimodal_outputs = self.model.prepare_speculative_multimodal_outputs(
                multimodal_outputs=multimodal_outputs,
                req_ids=input_batch.req_ids,
                speculative_request_ids=set(),
                invalid_req_indices=(),
                sampled_token_ids=sampled.masked_fill(~valid, -1),
                input_token_ids=input_batch.input_ids,
                input_positions=input_batch.positions,
                query_start_loc=input_batch.query_start_loc_np,
                prompt_lens=self.req_states.prompt_len.np[input_batch.idx_mapping_np],
                vocab_size=int(self.model_config.get_vocab_size()),
                consumed_input_span=False,
            )
            finalize_snapshot = self.model.finalize_multimodal_outputs_from_cpu_snapshot

            def finalize_multimodal(snapshot, _):
                return finalize_snapshot(snapshot)

            finalize_pooler_payload = self.model.finalize_pooler_payload
            assert multimodal_outputs is not None
            multimodal_outputs = self._retain_multimodal_outputs(multimodal_outputs)
            snapshot_slot = self._last_multimodal_snapshot_slot
            self._last_multimodal_snapshot_slot = None

        if sampling_output.action_capture is not None:
            self._action_capture_step, self._action_capture_expected_ids = encode_action_capture_step(
                sampling_output.action_capture, input_batch.req_ids
            )
        else:
            self._action_capture_step = {}
            self._action_capture_expected_ids = set()

        post_sample = getattr(self.model_state, "post_sample", None)
        if post_sample is not None:
            post_sample(
                input_batch,
                text_hidden,
                sampler_output.sampled_token_ids,
                multimodal_outputs,
                self._dispatch_mtp_batch_descriptor,
            )
        publish_sampled = getattr(self.model_state, "publish_sampled_embeddings", None)
        extra_outputs = (
            publish_sampled(input_batch, sampler_output.sampled_token_ids)
            if (
                multimodal_outputs
                and callable(publish_sampled)
                and bool(getattr(self.model_config, "async_chunk", False))
                and getattr(self.model_config, "engine_output_type", "text") != "text"
            )
            else None
        )
        if self.pp_handler is not None:
            self.pp_handler.broadcast(
                sampler_output.sampled_token_ids,
                num_sampled,
                num_rejected,
                input_batch,
            )

        # --- Omni: prompt logprobs ---
        assert self.prompt_logprobs_worker is not None
        prompt_logits_fn = self._prompt_logits_fn()
        # Mirror the current parent GPUModelRunner call exactly.
        prompt_logprobs_dict = self.prompt_logprobs_worker.compute_prompt_logprobs(
            prompt_logits_fn,
            text_hidden,
            input_batch,
            self.req_states.all_token_ids.gpu,
            self.req_states.num_computed_tokens.gpu,
            self.req_states.prompt_len.np,
        )
        prompt_token_id_logprobs_dict = self.prompt_logprobs_worker.compute_prompt_token_id_logprobs(
            prompt_logits_fn,
            text_hidden,
            input_batch,
            self.req_states.prompt_len.np,
        )

        # --- Omni: pooler_output ---
        engine_output_type = getattr(self.vllm_config.model_config, "engine_output_type", "text")
        need_pooler = engine_output_type != "text"
        client_output_keys = _client_multimodal_output_keys(self.model)
        # A text stage still publishes model-declared client keys (as V1 did),
        # without hidden states or an inter-stage payload.
        publish_multimodal = need_pooler or bool(client_output_keys)
        # The model's output contract applies independently of the sampler.
        # Keep text_hidden for logits above even when downstream only needs codes.
        include_hidden = sampling_output.include_hidden_states and bool(
            getattr(self.model, "omni_pooler_payload_include_hidden", True)
        )

        # --- Build base output ---
        model_runner_output = OmniModelRunnerOutput(
            req_ids=input_batch.req_ids,
            sampled_token_ids=None,  # type: ignore[arg-type]
            prompt_logprobs_dict=prompt_logprobs_dict,
            prompt_token_id_logprobs_dict=prompt_token_id_logprobs_dict,
            kv_connector_output=None,
        )
        model_runner_output.kv_extracted_req_ids = kv_extracted
        model_runner_output._async_chunk = bool(getattr(self.model_config, "async_chunk", False))
        # Expected ids are the requests that sampled a capture unit, fixed before encoding.
        step = self._action_capture_step
        expected_ids = self._action_capture_expected_ids
        self._action_capture_step = {}
        self._action_capture_expected_ids = set()
        if step:
            model_runner_output.action_capture_payloads = [step.get(req_id) for req_id in input_batch.req_ids]
            model_runner_output.action_capture_expected = [req_id in expected_ids for req_id in input_batch.req_ids]

        prepare_streaming = getattr(self.model_state, "prepare_streaming_audio_output", None)
        streaming_audio = (
            prepare_streaming(input_batch, self.req_states, multimodal_outputs)
            if need_pooler and multimodal_outputs and callable(prepare_streaming)
            else None
        )

        # --- Async D2H via OmniAsyncOutput ---
        materialize_native = self._uses_native_output_materializer()
        get_request_errors = getattr(self.model_state, "get_request_errors", None)
        async_chunk = bool(getattr(self.model_config, "async_chunk", False))
        finalize_output = self._prefix_cache_output_finalizer(
            prefix_cache_rewrite,
            None if materialize_native else self._finalize_native_data_plane_output,
            mergeable=finalize_multimodal is None and streaming_audio is None,
        )
        if mooncake_rewrite is not None:
            if finalize_multimodal is not None or streaming_audio is not None:
                raise ValueError("Mooncake Thinker captures cannot use model-owned output materialization")
            finalize_output = mooncake_rewrite.finalize(finalize_output)
        defer_full_payload_d2h = (
            need_pooler
            and not async_chunk
            and prefix_cache_rewrite is None
            and mooncake_rewrite is None
            and getattr(self, "omni_prefix_cache", None) is None
            and bool(getattr(self.model, "omni_payload_at_request_end", False))
            and getattr(self, "_omni_data_plane", None) is not None
            and bool(getattr(self._omni_data_plane, "_can_send", False))
        )
        frame_hook = getattr(self.model, "make_frame_finalizer", None)
        if (
            callable(frame_hook)
            and materialize_native
            and async_chunk
            and publish_multimodal
            and not client_output_keys
            and finalize_multimodal is None
            and finalize_pooler_payload is None
            and streaming_audio is None
            and draft_inputs is None
            and prefix_cache_rewrite is None
            and mooncake_rewrite is None
            and getattr(self.model, "eager_frames_active", False)
        ):
            finalize_multimodal = frame_hook(input_batch)
        async_output = OmniAsyncOutput(
            model_runner_output=model_runner_output,
            sampler_output=sampler_output,
            num_sampled_tokens=num_sampled,
            main_stream=self.main_stream,
            copy_stream=self.output_copy_stream,
            text_hidden=text_hidden if need_pooler and include_hidden else None,
            multimodal_outputs=multimodal_outputs if publish_multimodal else None,
            input_batch=input_batch if publish_multimodal else None,
            async_chunk=async_chunk,
            engine_output_type=engine_output_type,
            # Connector senders drop the orchestrator pooler. Stage 0 still
            # partitions latent off the client channel and publishes it once
            # through pooling_output for llm2tts.
            partition_async_payload=async_chunk and stage_sends_async_output(self.model_config),
            defer_full_payload_d2h=defer_full_payload_d2h,
            client_output_keys=client_output_keys,
            finalize_output=finalize_output,
            finalize_multimodal=finalize_multimodal,
            finalize_pooler_payload=finalize_pooler_payload,
            check_ep_fault=self.check_ep_fault,
            pending_aux_output=pending_aux_output,
            streaming_audio=streaming_audio,
            request_errors=get_request_errors() if get_request_errors is not None else None,
            num_rejected_tokens=num_rejected if draft_inputs is not None else None,
            extra_multimodal_outputs=extra_outputs,
            hidden_state_slices=hidden_state_slices,
        )
        self._release_multimodal_snapshot(snapshot_slot, async_output.copy_event)
        _guard_graph_replay_for_pooler_copy(
            self.main_stream,
            async_output.copy_event,
            need_pooler=(
                (need_pooler and include_hidden) or (publish_multimodal and not sampling_output.owns_multimodal_outputs)
            )
            and not defer_full_payload_d2h,
            async_chunk=async_chunk,
        )
        if hidden_state_slices is not None:
            # The slices view this step's hidden-states buffer, which the next
            # CUDA graph replay overwrites, and unlike pooler payloads they are
            # not snapshotted. Keep the main stream behind their copy in every
            # mode.
            self.main_stream.wait_event(async_output.copy_event)

        mm_inputs = None
        if self.speculator is not None and self.speculator.supports_mm_inputs and self.model_state.supports_mm_inputs:
            # Before postprocess, which advances num_computed_prefill_tokens.
            mm_inputs = self.model_state.gather_mm_embeddings(input_batch, draft_lookahead=1)

        # Postprocess AFTER creating async output (so copy_event is
        # recorded before postprocess, matching upstream pattern).
        self.postprocess_sampled(
            input_batch.idx_mapping,
            sampler_output.sampled_token_ids,
            num_sampled,
            num_rejected,
            input_batch.query_start_loc,
        )
        if draft_inputs is not None:
            self._propose_draft_tokens(input_batch, draft_inputs, num_sampled, num_rejected, mm_inputs)
        model_runner_output.kv_connector_output = self.kv_connector.post_forward(finished_req_ids)
        model_runner_output.ec_connector_output = ec_connector_output

        self._reserve_native_data_plane_outputs(model_runner_output)
        output = self._materialize_native_output(async_output) if materialize_native else async_output
        output = self._finalize_runner_output(output, idle=False)
        mixed_ready = getattr(self, "_pd_mixed_ready", None)
        if mixed_ready:
            self._pd_mixed_ready = None
            output.pd_kv_ready_req_ids = mixed_ready
            output.pd_kv_forwarded_req_ids = mixed_ready
        return output

    def _uses_scheduler_speculative_payload(self) -> bool:
        if not getattr(self.model_config, "async_chunk", False):
            return False
        spec = self.speculative_config
        return (
            (self._shares_drafter_aux_output() and spec is not None and spec.method == "dflash")
            or self._uses_draft_free_speculative_payload()
        ) and (self._omni_data_plane is None or uses_native_resumable_speech(self.model_config))

    def _uses_draft_free_speculative_payload(self) -> bool:
        # The span is built from rejection-sampler output, so ngram_gpu needs
        # no shared drafter capture.
        spec = self.speculative_config
        return (
            spec is not None
            and spec.method == "ngram_gpu"
            and getattr(self.model, "supports_speculative_payload", False) is True
        )

    def _propose_draft_tokens(
        self,
        input_batch: Any,
        draft: DraftInputs,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        mm_inputs: Any,
    ) -> None:
        """Draft the next step's tokens, as the parent runner's ``sample_tokens`` does."""
        num_spec_tokens = draft.num_spec_tokens
        if self._model_state_drafts:
            proposal = self.speculator.reserve_audio_drafts(self.model_state, input_batch, num_sampled, num_spec_tokens)
            if proposal is not None:
                rows, control = proposal
                self.req_states.draft_tokens[input_batch.idx_mapping[rows]] = control
            return
        if self._kstep_frames > 1:
            # The placeholders reserve query positions for the next Talker
            # step. Only rows with confirmed codec state may enter that loop.
            model = cast(SupportsMRv2MultiFrameDecode, self.model)
            ready = not any(is_warmup_request(req_id) for req_id in input_batch.req_ids) and (
                model.kstep_rows_ready(input_batch.req_ids)
            )
            buffer = self.req_states.draft_tokens
            if ready and num_spec_tokens > 0:
                drafts = buffer.new_full((input_batch.num_reqs, buffer.shape[1]), -1)
                drafts[:, :num_spec_tokens] = model.kstep_continue_token_id
                buffer[input_batch.idx_mapping] = drafts
                drafts = drafts[:, :num_spec_tokens]
            else:
                drafts = buffer.new_empty((input_batch.num_reqs, 0))
            self.draft_tokens_handler.set_draft_tokens(input_batch, drafts)
            return
        if self.speculator is not None:
            assert self.sampler is not None
            if isinstance(self.speculator, DraftModelSpeculator):
                self.speculator.observe_verification(input_batch.idx_mapping, num_sampled, num_rejected)
            spec_hidden_states = get_drafter_hidden_states(self.model, draft.hidden_states)
            if isinstance(self.sampler, GPUWatermarkSampler):
                self.speculator.prepare_watermarking(self.sampler, input_batch.idx_mapping)
            with use_workspace_lane(self._draft_workspace_lane):
                draft_tokens = self.speculator.propose(
                    input_batch,
                    draft.attn_metadata,
                    draft.slot_mappings_by_layer,
                    spec_hidden_states,
                    draft.aux_hidden_states,
                    num_sampled,
                    num_rejected,
                    self.req_states.last_sampled_tokens,
                    self.req_states.next_prefill_tokens,
                    self.sampler.sampling_states.temperature.gpu,
                    self.sampler.sampling_states.seeds.gpu,
                    num_speculative_tokens=num_spec_tokens,
                    dp_sync_state=draft.dp_sync_state,
                    mm_inputs=mm_inputs,
                )
            if num_spec_tokens < self.num_speculative_steps:
                draft_tokens[:, num_spec_tokens:] = -1
            self.req_states.draft_tokens[input_batch.idx_mapping] = draft_tokens
            if self.adaptive_verification is not None:
                self.adaptive_verification.record_confidences(self.speculator.draft_token_confidence_probs, input_batch)

        self.draft_tokens_handler.set_draft_tokens(
            input_batch,
            self.req_states.draft_tokens[input_batch.idx_mapping, :num_spec_tokens],
        )
        if self.pp_handler is not None:
            self.pp_handler.broadcast_drafts(self.req_states.draft_tokens, input_batch)

    def _collect_hidden_state_slices(
        self, text_hidden: torch.Tensor | None, input_batch: Any
    ) -> dict[str, torch.Tensor] | None:
        """GPU slices of the last-layer hidden states for opted-in requests.

        Returns ``None`` when no scheduled request opted in, so ordinary
        batches pay nothing. A request's prefill rows are collected exactly
        once, on the step whose schedule completes its prefill. ``prefill_len``
        counts the tokens the runner actually sees (multimodal placeholders
        expanded), so the slice matches ``text_hidden`` for multimodal prompts.

        Nothing is emitted on a guess. A later prefill chunk or a prefix-cache
        resume needs rows that are not in this step's tensor, and without the
        prefill counters a decode row cannot be told from a prefill row; a
        partial or repeated slice would hand the consumer a wrong-shaped
        payload, so those cases raise instead.
        """
        opted_in = self._hidden_state_req_ids
        if not opted_in or text_hidden is None:
            return None
        num_reqs = input_batch.num_reqs
        opted_in = opted_in.intersection(input_batch.req_ids[:num_reqs])
        if not opted_in:
            return None
        prefill_len = getattr(input_batch, "prefill_len_np", None)
        num_computed_prefill = getattr(input_batch, "num_computed_prefill_tokens_np", None)
        if prefill_len is None or num_computed_prefill is None:
            raise RuntimeError(
                "return_hidden_states needs InputBatch.prefill_len_np and "
                "num_computed_prefill_tokens_np to tell prefill rows from decode rows; "
                f"got a {type(input_batch).__name__} without them."
            )
        query_start_loc = input_batch.query_start_loc_np
        num_scheduled = input_batch.num_scheduled_tokens
        slices: dict[str, torch.Tensor] = {}
        for index in range(num_reqs):
            req_id = input_batch.req_ids[index]
            if req_id not in opted_in:
                continue
            done = int(num_computed_prefill[index])
            total = int(prefill_len[index])
            if done >= total:
                # Decode row: the prefill step already delivered the payload.
                continue
            if done > 0:
                raise RuntimeError(
                    f"return_hidden_states cannot return the full prompt hidden states for req {req_id}: "
                    f"{done} of its {total} prefill tokens were computed before this step (chunked prefill "
                    "or a prefix-cache hit), so this step's tensor holds neither the complete prompt nor "
                    "a rebuilt prefix. Run engines that return hidden states with "
                    "enable_chunked_prefill=False and enable_prefix_caching=False."
                )
            rows = min(total, int(num_scheduled[index]))
            if rows < total:
                raise RuntimeError(
                    f"return_hidden_states does not support chunked prefill (req={req_id}: {rows} of {total} "
                    "prefill tokens scheduled). Launch the engine with enable_chunked_prefill=False."
                )
            start = int(query_start_loc[index])
            slices[req_id] = text_hidden[start : start + rows]
        return slices or None

    def _retain_multimodal_outputs(self, outputs: dict[str, Any]) -> dict[str, Any]:
        if not bool(getattr(self.model_config, "async_chunk", False)) or not outputs:
            return outputs
        if getattr(self.model, "mm_outputs_fresh_per_step", False):
            # Freshly allocated each step and filled after sampling; nothing
            # overwrites them before the host copy.
            return outputs
        # A producer-side PackedOutputSnapshot already owns its device slabs
        # for this forward and carries the event that makes them visible to
        # the output copy stream. Repacking it would add a second GPU copy.
        if isinstance(outputs, PackedOutputSnapshot):
            return outputs
        slot_index = self._async_mm_snapshot_cursor
        if self._async_mm_snapshot_pending[slot_index]:
            raise RuntimeError("Async multimodal snapshot ring exhausted before sample_tokens().")
        event = self._async_mm_snapshot_events[slot_index]
        if event is not None:
            self.main_stream.wait_event(event)
        if _has_cuda_tensor(outputs):
            with torch.cuda.stream(self.main_stream):
                snapshot = _copy_mm_to_snapshot_slot(outputs, self._async_mm_snapshot_slots[slot_index])
        else:
            snapshot = _copy_mm_to_snapshot_slot(outputs, self._async_mm_snapshot_slots[slot_index])
        self._async_mm_snapshot_pending[slot_index] = True
        self._last_multimodal_snapshot_slot = slot_index
        self._async_mm_snapshot_cursor = (slot_index + 1) % len(self._async_mm_snapshot_slots)
        return snapshot

    def _release_multimodal_snapshot(self, slot_index: int | None, copy_event: torch.cuda.Event) -> None:
        if slot_index is None:
            return
        self._async_mm_snapshot_events[slot_index] = copy_event
        self._async_mm_snapshot_pending[slot_index] = False

    # ------------------------------------------------------------------
    # pooler_output construction
    # ------------------------------------------------------------------

    @staticmethod
    def _reconstruct_raw_model_output(
        *,
        hidden_states: torch.Tensor,
        multimodal_outputs: dict[str, Any] | None,
        aux: Any | None,
    ) -> Any:
        if multimodal_outputs:
            return OmniOutput(
                text_hidden_states=hidden_states,
                multimodal_outputs=cast(OmniPayload, multimodal_outputs),
            )
        if aux is not None:
            return (hidden_states, aux)
        return hidden_states

    @staticmethod
    def _build_pooler_output_from_cpu(
        hidden_cpu: torch.Tensor | None,
        mm_cpu: dict[str, Any],
        query_start_loc_np: np.ndarray,
        num_scheduled_tokens: np.ndarray,
        num_reqs: int,
        padded_total_tokens: int | None = None,
        num_output_rows: np.ndarray | None = None,
        req_ids: list[str] | None = None,
        engine_output_type: str = "audio",
        owned_snapshot: bool = False,
    ) -> list[dict[str, Any]]:
        """Build per-request payloads, excluding any CUDA Graph padding.

        ``num_output_rows`` keeps only each request's leading rows (the rows of
        accepted tokens when drafts were verified); default: all scheduled rows.
        """
        # Graph-padded hidden states and unpadded multimodal outputs can
        # coexist. Use the scheduled token count to identify the real axis.
        total = int(num_scheduled_tokens[:num_reqs].sum())
        if num_output_rows is None:
            num_output_rows = num_scheduled_tokens
        batch_req_ids = list(req_ids[:num_reqs]) if req_ids is not None else None
        sparse_mm_index, audio_sparse_output = _resolve_sparse_pooler_routing(
            mm_cpu,
            batch_req_ids,
            engine_output_type,
        )
        payload_mm = _without_sparse_audio_protocol(mm_cpu)
        pooler: list[dict[str, Any]] = []
        for i in range(num_reqs):
            req_id = batch_req_ids[i] if batch_req_ids is not None and i < len(batch_req_ids) else None
            if audio_sparse_output and (req_id is None or req_id not in sparse_mm_index):
                # Match the V1 sparse-audio contract: a request that emitted no
                # audio has no payload for this step. A hidden-only payload can
                # otherwise be mistaken for waveform data by final audio stages.
                pooler.append({})
                continue
            start = int(query_start_loc_np[i])
            end = start + int(num_output_rows[i])
            payload: dict[str, Any] = {}
            if hidden_cpu is not None:
                payload["hidden"] = hidden_cpu[start:end].clone()
            list_idx = sparse_mm_index[req_id] if audio_sparse_output and req_id is not None else i
            for k, v in payload_mm.items():
                payload[k] = _slice_pooler_value(
                    v,
                    req_index=list_idx,
                    start=start,
                    end=end,
                    total_tokens=total,
                    padded_total_tokens=padded_total_tokens,
                    owned_snapshot=owned_snapshot,
                )
            pooler.append(flatten_payload(payload))
        return pooler

    @staticmethod
    def _build_async_chunk_outputs_from_mm(
        mm_outputs: dict[str, Any],
        query_start_loc_np: np.ndarray,
        num_scheduled_tokens: np.ndarray,
        num_reqs: int,
        total_tokens: int,
        padded_total_tokens: int | None = None,
        req_ids: list[str] | None = None,
        engine_output_type: str = "audio",
        finalize_pooler_payload: Any | None = None,
        client_output_keys: tuple[str, ...] = (),
    ) -> tuple[list[dict[str, Any] | None] | None, list[dict[str, Any] | None] | None]:
        """Build async-chunk payloads without materializing hidden on CPU.

        ``client_output_keys`` are model-declared flattened keys copied onto
        the client channel in addition to the fixed allowlist (see
        :func:`partition_flat_payload`).
        """
        if not mm_outputs:
            return None, None

        batch_req_ids = list(req_ids[:num_reqs]) if req_ids is not None else None
        sparse_mm_index, audio_sparse_output = _resolve_sparse_pooler_routing(
            mm_outputs,
            batch_req_ids,
            engine_output_type,
        )
        payload_mm = _without_sparse_audio_protocol(mm_outputs)
        inter_stage_list: list[dict[str, Any] | None] = []
        client_mm_list: list[dict[str, Any] | None] = []
        for i in range(num_reqs):
            req_id = batch_req_ids[i] if batch_req_ids is not None and i < len(batch_req_ids) else None
            if audio_sparse_output and (req_id is None or req_id not in sparse_mm_index):
                inter_stage_list.append(None)
                client_mm_list.append(None)
                continue
            list_idx = sparse_mm_index[req_id] if audio_sparse_output and req_id is not None else i
            start = int(query_start_loc_np[i])
            end = start + int(num_scheduled_tokens[i])
            payload = {
                key: _slice_pooler_value(
                    value,
                    req_index=list_idx,
                    start=start,
                    end=end,
                    total_tokens=total_tokens,
                    padded_total_tokens=padded_total_tokens,
                )
                for key, value in payload_mm.items()
            }
            flat = flatten_payload(payload)
            if finalize_pooler_payload is not None:
                flat = flatten_payload(finalize_pooler_payload(flat, multimodal_outputs=mm_outputs, idx=i))
            inter_stage, client_mm = partition_flat_payload(flat, client_output_keys)
            inter_stage_list.append(inter_stage or None)
            client_mm_list.append(client_mm or None)

        return (
            None if all(item is None for item in inter_stage_list) else inter_stage_list,
            None if all(item is None for item in client_mm_list) else client_mm_list,
        )

    # ------------------------------------------------------------------
    # KV transfer
    # ------------------------------------------------------------------

    def _cache_kv_block_ids(self, scheduler_output) -> None:
        """Track the physical block table of requests that have a PD continuation."""
        cache = getattr(self, "_kv_req_block_ids", None)
        if cache is None:
            cache = {}
            self._kv_req_block_ids = cache
        for rid in getattr(scheduler_output, "finished_req_ids", ()) or ():
            cache.pop(rid, None)
        for nr in getattr(scheduler_output, "scheduled_new_reqs", ()) or ():
            bids = getattr(nr, "block_ids", None)
            if bids:
                cache[nr.req_id] = tuple([int(x) for x in g] for g in bids)
        cached = getattr(scheduler_output, "scheduled_cached_reqs", None)
        if cached is not None:
            rids = list(getattr(cached, "req_ids", []) or [])
            new_bids = getattr(cached, "new_block_ids", None) or []
            for idx, rid in enumerate(rids):
                if idx >= len(new_bids) or not new_bids[idx]:
                    continue
                old = cache.get(rid)
                if old is None:
                    continue
                merged = []
                for gi, g in enumerate(old):
                    add = new_bids[idx][gi] if gi < len(new_bids[idx]) and new_bids[idx][gi] else []
                    merged.append(list(g) + [int(x) for x in add])
                cache[rid] = tuple(merged)

    def _write_received_kv_to_cache(self, rid: str, data: dict, prompt_block_ids=None) -> bool:
        """Write flat per-layer KV ([seq, H, D]) from the store into this
        worker's paged cache.

        The sender stores each layer's flat key/value tensors; split them by
        ``block_size`` and write them according to the target pool layout
        (dim0, dim1, or tuple).
        """
        from vllm_omni.distributed.omni_connectors.utils.kv_utils import normalize_layer_kv

        try:
            layer_blocks = data["layer_blocks"]
            meta = data.get("metadata") or {}
            block_size = int(meta.get("block_size") or getattr(self.cache_config, "block_size", None) or 64)
            seq_len = int(meta.get("seq_len") or 0)
            if seq_len <= 0:
                return False
            n_blocks = (seq_len + block_size - 1) // block_size
            kv_caches = getattr(self, "_omni_kv_caches_for_transfer", getattr(self, "kv_caches", None))
            if kv_caches is None:
                logger.warning("%s: no kv_caches to write into", rid)
                return False
            key_cache = layer_blocks.get("key_cache") or []
            value_cache = layer_blocks.get("value_cache") or []
            written = 0
            for layer_idx in range(min(len(kv_caches), len(key_cache), len(value_cache))):
                flat_k, flat_v = key_cache[layer_idx], value_cache[layer_idx]
                if flat_k is None or flat_v is None:
                    continue
                layer_kv = kv_caches[layer_idx]
                pair = normalize_layer_kv(layer_kv, req_id=rid, layer_idx=layer_idx, block_size=block_size)
                if pair is None:
                    continue
                k_blocks_ref, v_blocks_ref = pair  # [nb, bs, H, D] or [nb, H, bs, D]
                # Detect HND/LBHNC layout, where the head dimension precedes the block dimension.
                k_hnd = (
                    k_blocks_ref.ndim == 4
                    and k_blocks_ref.shape[1] != block_size
                    and k_blocks_ref.shape[2] == block_size
                )
                bs_ref = k_blocks_ref.shape[2] if k_hnd else k_blocks_ref.shape[1]
                h_ref = k_blocks_ref.shape[1] if k_hnd else k_blocks_ref.shape[2]
                # Derive the block count from seq_len; the final block may be partial.
                n_blocks_k = (seq_len + block_size - 1) // block_size
                n_blocks_v = (seq_len + block_size - 1) // block_size
                # The flat block geometry must match the reference block (HND may have D = 2*head_dim).
                if h_ref != flat_k.shape[1] or k_blocks_ref.shape[3] != flat_k.shape[2]:
                    logger.warning(
                        "layer %s geom mismatch: flat_k=%s ref_k=%s hnd=%s",
                        layer_idx,
                        tuple(flat_k.shape),
                        tuple(k_blocks_ref.shape),
                        k_hnd,
                    )
                    continue
                # Flat tensors are [seq, H, D] in token order. For the default
                # [nb, bs, H, D] layout a reshape suffices; for HND [nb, H, bs, D],
                # reshape to [nb, bs, H, D] and permute(0, 2, 1, 3).
                # The sender truncates flat tensors to seq_len, so pad to a full
                # block multiple before reshaping.
                _pad_k = n_blocks_k * bs_ref * h_ref * k_blocks_ref.shape[3] - flat_k.numel()
                _pad_v = n_blocks_v * bs_ref * h_ref * v_blocks_ref.shape[3] - flat_v.numel()
                if _pad_k > 0:
                    flat_k = torch.nn.functional.pad(flat_k.reshape(-1), (0, _pad_k)).reshape(
                        n_blocks_k, bs_ref, h_ref, k_blocks_ref.shape[3]
                    )
                else:
                    flat_k = flat_k.reshape(-1, h_ref, k_blocks_ref.shape[3]).reshape(
                        n_blocks_k, bs_ref, h_ref, k_blocks_ref.shape[3]
                    )
                if _pad_v > 0:
                    flat_v = torch.nn.functional.pad(flat_v.reshape(-1), (0, _pad_v)).reshape(
                        n_blocks_v, bs_ref, h_ref, v_blocks_ref.shape[3]
                    )
                else:
                    flat_v = flat_v.reshape(-1, h_ref, v_blocks_ref.shape[3]).reshape(
                        n_blocks_v, bs_ref, h_ref, v_blocks_ref.shape[3]
                    )
                kb = flat_k
                vb = flat_v
                if k_hnd:
                    kb = kb.permute(0, 2, 1, 3).contiguous()
                    vb = vb.permute(0, 2, 1, 3).contiguous()
                nb = min(n_blocks_k, n_blocks_v, k_blocks_ref.shape[0], v_blocks_ref.shape[0])
                # Use the D request's actual physical block table.  Hard-coding
                # block 1 only worked for the very first request on a fresh pool;
                # later requests are allocated different physical blocks.
                target_block_ids = list(prompt_block_ids or [])
                if target_block_ids:
                    if len(target_block_ids) < nb:
                        logger.warning(
                            "prompt block table for %s is shorter than prompt blocks: ids=%s nb=%s",
                            rid,
                            target_block_ids,
                            nb,
                        )
                    nb = min(nb, len(target_block_ids))
                    write_ids = target_block_ids[:nb]
                else:
                    # Fallback for engines that do not expose block_ids: block 0
                    # is vLLM's null block, data blocks start at 1.
                    write_ids = list(range(1, nb + 1))
                # Select the write surface according to the decode-side layout.
                if isinstance(layer_kv, (tuple, list)):
                    for _i, _bid in enumerate(write_ids):
                        layer_kv[0][_bid] = kb[_i]
                        layer_kv[1][_bid] = vb[_i]
                elif layer_kv.dim() == 5 and layer_kv.shape[0] == 2:
                    # stacked dim0 [2, nb, bs, H, D]
                    for _i, _bid in enumerate(write_ids):
                        layer_kv[0, _bid] = kb[_i]
                        layer_kv[1, _bid] = vb[_i]
                elif layer_kv.dim() == 5 and layer_kv.shape[1] == 2:
                    # stacked dim1 [nb, 2, bs, H, D]
                    for _i, _bid in enumerate(write_ids):
                        layer_kv[_bid, 0] = kb[_i]
                        layer_kv[_bid, 1] = vb[_i]
                else:
                    logger.warning(
                        "layer %s layout unsupported: dim=%s shape=%s",
                        layer_idx,
                        layer_kv.dim(),
                        tuple(layer_kv.shape),
                    )
                    continue
                written += 1
            logger.debug(
                "wrote %s/%s received KV layers for %s (seq=%s blocks=%s target_blocks=%s)",
                written,
                len(key_cache),
                rid,
                seq_len,
                n_blocks,
                (write_ids[:3], write_ids[-3:]) if write_ids else [],
            )
            return written > 0
        except Exception:
            logger.exception("write received KV pool failed for %s", rid)
            return False

    def _handle_kv_receive_pre(self, scheduler_output) -> None:
        """Pull prompt KV from the store for each decode request before its
        first AR forward.

        Requires a transfer manager with ``need_recv_cache=True`` (decode
        stage). Only requests that have a PD continuation and have not been
        received yet are processed. Successful IDs are cached so later steps
        skip them instead of consuming the segment again; failures retry on
        the next step.
        """
        try:
            mgr = self._ensure_kv_transfer_manager()
        except Exception:
            return
        if mgr is None or not getattr(getattr(mgr, "config", None), "need_recv_cache", False):
            return
        self._cache_kv_block_ids(scheduler_output)
        recv = set(getattr(self, "_kv_recv_req_ids", set()))
        pending = list(getattr(scheduler_output, "requests_needing_kv_recv", None) or [])
        for rid in pending:
            if rid in recv:
                continue
            try:
                data, size = mgr.receive_kv_cache_for_request(rid)
            except Exception:
                logger.exception("receive failed for %s", rid)
                continue
            logger.debug(
                "received KV cache rid=%s size=%s has_blocks=%s", rid, size, bool(data and "layer_blocks" in data)
            )
            if data and "layer_blocks" in data:
                bids = (getattr(self, "_kv_req_block_ids", {}) or {}).get(rid)
                if bids is None:
                    logger.warning("no block table cached for KV receive rid=%s", rid)
                else:
                    logger.debug(
                        "KV receive block table rid=%s groups=%s lens=%s prompt_ids=%s",
                        rid,
                        len(bids),
                        [len(g) for g in bids],
                        (bids[0][:3], bids[0][-3:]) if bids and bids[0] else [],
                    )
                prompt_bids = list(bids[0]) if bids and bids[0] else None
                if self._write_received_kv_to_cache(rid, data, prompt_bids):
                    recv.add(rid)
        self._kv_recv_req_ids = recv

    def _handle_kv_transfer_pre(self, scheduler_output: SchedulerOutput) -> None:
        finished: dict = getattr(scheduler_output, "finished_requests_needing_kv_transfer", {})
        if not finished:
            return

        kv_caches = getattr(self, "_omni_kv_caches_for_transfer", getattr(self, "kv_caches", None))
        if kv_caches is None:
            return

        if hasattr(self.model, "get_kv_transfer_metadata"):
            for req_id, data in finished.items():
                try:
                    meta = self.model.get_kv_transfer_metadata(req_id)
                    if meta:
                        existing = data.get("custom_metadata") or {}
                        existing.update(meta)
                        data["custom_metadata"] = existing
                except Exception:
                    logger.warning(
                        "Failed to get KV transfer metadata for %s",
                        req_id,
                        exc_info=True,
                    )

        mgr = self._ensure_kv_transfer_manager()
        self._kv_extracted_req_ids = mgr.handle_finished_requests_kv_transfer(
            finished_reqs=finished,
            kv_caches=kv_caches,
            block_size=self.cache_config.block_size,
            cache_dtype=str(self.cache_config.cache_dtype),
            request_id_resolver=self._resolve_global_request_id,
        )

    def _resolve_global_request_id(self, req_id: str) -> str:
        req_idx = self.req_states.req_id_to_index.get(req_id)
        if req_idx is None:
            return req_id
        info = self.model_state.intermediate_buffer.buffers[req_idx]
        global_id = info.get("global_request_id")
        if isinstance(global_id, list):
            global_id = global_id[0] if global_id else None
        if isinstance(global_id, bytes):
            return global_id.decode("utf-8")
        return str(global_id) if global_id else req_id


# ======================================================================
# OmniAsyncOutput — async D2H for Omni AR outputs
# ======================================================================


def _async_copy_to_np(
    x: torch.Tensor,
    *,
    copy_stream: torch.cuda.Stream | None = None,
    pin_memory: bool | None = None,
) -> np.ndarray:
    return _async_copy_tensor(
        x,
        copy_stream=copy_stream,
        pin_memory=pin_memory,
    ).numpy()


def _async_copy_tensor(
    x: torch.Tensor,
    *,
    copy_stream: torch.cuda.Stream | None = None,
    pin_memory: bool | None = None,
) -> torch.Tensor:
    x = x.detach()
    if x.device.type == "cpu":
        return x.clone()
    if pin_memory is None:
        pin_memory = PIN_MEMORY
    cpu = torch.empty_like(x, device="cpu", pin_memory=pin_memory)
    cpu.copy_(x, non_blocking=pin_memory)
    if pin_memory:
        if copy_stream is None:
            copy_stream = torch.cuda.current_stream()
        x.record_stream(copy_stream)
    return cpu


def _async_copy_mm_value(
    value: Any,
    *,
    copy_stream: torch.cuda.Stream | None = None,
    pin_memory: bool | None = None,
) -> Any:
    if isinstance(value, torch.Tensor):
        return _async_copy_tensor(
            value,
            copy_stream=copy_stream,
            pin_memory=pin_memory,
        )
    if isinstance(value, dict):
        return {
            key: _async_copy_mm_value(
                val,
                copy_stream=copy_stream,
                pin_memory=pin_memory,
            )
            for key, val in value.items()
        }
    if isinstance(value, list):
        if len(value) > 1 and isinstance(value[0], torch.Tensor) and value[0].device.type == "cpu":
            first = value[0]
            if all(val is first for val in value):
                # One shared per-step host tensor (e.g. every request's sample
                # rate): one copy serves all entries.
                return [_async_copy_tensor(first)] * len(value)
        return [
            _async_copy_mm_value(
                val,
                copy_stream=copy_stream,
                pin_memory=pin_memory,
            )
            for val in value
        ]
    if isinstance(value, tuple):
        return tuple(
            _async_copy_mm_value(
                val,
                copy_stream=copy_stream,
                pin_memory=pin_memory,
            )
            for val in value
        )
    return value


def _async_copy_mm(
    mm_outputs: dict | None,
    total_tokens: int,
    *,
    copy_stream: torch.cuda.Stream | None = None,
    pin_memory: bool | None = None,
) -> dict[str, Any]:
    """Non-blocking D2H copy of multimodal output tensors."""
    if not mm_outputs:
        return {}
    if isinstance(mm_outputs, PackedOutputSnapshot):
        if mm_outputs.producer_event is not None:
            mm_outputs.producer_event.wait(copy_stream)
        return mm_outputs.copy_to_cpu(
            lambda tensor: _async_copy_tensor(tensor, copy_stream=copy_stream, pin_memory=pin_memory)
        )
    return {
        key: _async_copy_mm_value(
            value,
            copy_stream=copy_stream,
            pin_memory=pin_memory,
        )
        for key, value in mm_outputs.items()
    }


def _merge_payload_trees(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    """``base`` with ``extra`` merged in; nested mappings merge key by key."""
    merged = dict(base)
    for key, value in extra.items():
        current = merged.get(key)
        if isinstance(current, dict) and isinstance(value, dict):
            merged[key] = _merge_payload_trees(current, value)
        else:
            merged[key] = value
    return merged


def _slice_pooler_value(
    value: Any,
    *,
    req_index: int,
    start: int,
    end: int,
    total_tokens: int,
    padded_total_tokens: int | None = None,
    request_scoped: bool = False,
    owned_snapshot: bool = False,
) -> Any:
    if isinstance(value, torch.Tensor):
        token_axis_sizes = {total_tokens}
        if padded_total_tokens is not None:
            token_axis_sizes.add(padded_total_tokens)
        if not request_scoped and value.dim() > 0 and value.shape[0] in token_axis_sizes:
            return value[start:end].contiguous()
        return value if (owned_snapshot and request_scoped) else value.clone()
    if isinstance(value, dict):
        return {
            key: _slice_pooler_value(
                val,
                req_index=req_index,
                start=start,
                end=end,
                total_tokens=total_tokens,
                padded_total_tokens=padded_total_tokens,
                request_scoped=request_scoped,
                owned_snapshot=owned_snapshot,
            )
            for key, val in value.items()
        }
    if isinstance(value, list):
        if not value:
            return []
        # Lists at the batch level contain request-owned payloads. Their
        # tensors use local axes even when a size coincides with batch tokens.
        values = value if request_scoped else [value[req_index] if req_index < len(value) else value[0]]
        owned = [
            _slice_pooler_value(
                item,
                req_index=req_index,
                start=start,
                end=end,
                total_tokens=total_tokens,
                request_scoped=True,
                owned_snapshot=owned_snapshot,
            )
            for item in values
        ]
        return owned if request_scoped else owned[0]
    return value


def _merge_hidden_state_payloads(model_runner_output: Any, payloads: dict[str, torch.Tensor]) -> None:
    """Merge per-request hidden-state opt-in payloads into the wire channel.

    Writes ``multimodal_output[TEACHER_HIDDEN_STATES_KEY]`` per opted-in
    request as a separate top-level key, so pooler entries already in that
    slot (including the reserved ``hidden_states.*`` nest) are untouched.
    """
    req_ids = list(model_runner_output.req_ids)
    req_id_to_index = {req_id: index for index, req_id in enumerate(req_ids)}
    num_reqs = len(req_ids)
    mm = list(model_runner_output.multimodal_outputs or ()) or [None] * num_reqs
    while len(mm) < num_reqs:
        mm.append(None)
    for req_id, tensor in payloads.items():
        index = req_id_to_index.get(req_id)
        if index is None or index >= num_reqs:
            continue
        entry = mm[index]
        if entry is None:
            mm[index] = {TEACHER_HIDDEN_STATES_KEY: tensor}
        elif isinstance(entry, dict):
            merged_entry = dict(entry)
            merged_entry[TEACHER_HIDDEN_STATES_KEY] = tensor
            mm[index] = merged_entry
        else:
            raise RuntimeError(
                f"cannot attach {TEACHER_HIDDEN_STATES_KEY} to req {req_id}: multimodal_outputs"
                f"[{index}] already holds a {type(entry).__name__}."
            )
    model_runner_output.multimodal_outputs = mm


def _ensure_tensor_values(payload: dict[str, Any]) -> dict[str, torch.Tensor]:
    """Convert a flattened payload to strictly ``dict[str, torch.Tensor]``.

    Non-tensor scalars (int/float/bool) are wrapped with ``torch.tensor()``;
    values that cannot be safely converted are dropped. Enforces the tensor-only
    invariant required by ``OmniEngineCoreOutput.multimodal_output`` (the channel
    the async_chunk stage-input processor reads). Mirrors the V1 runner helper.
    """
    result: dict[str, torch.Tensor] = {}
    for key, val in payload.items():
        if isinstance(val, torch.Tensor):
            result[key] = val
        elif isinstance(val, (int, float, bool)):
            result[key] = torch.tensor(val)
        elif isinstance(val, (list, tuple)):
            try:
                result[key] = torch.tensor(val)
            except (ValueError, TypeError, RuntimeError):
                logger.warning(
                    "Dropping non-tensorizable multimodal output key '%s' (type=%s).",
                    key,
                    type(val).__name__,
                )
        else:
            logger.warning(
                "Dropping non-tensor multimodal output key '%s' (type=%s).",
                key,
                type(val).__name__,
            )
    return result


class OmniAsyncOutput(AsyncModelRunnerOutput):
    """Async D2H copy for Omni AR model outputs.

    Mirrors upstream ``AsyncOutput`` but additionally handles
    ``pooler_output`` (hidden states + multimodal outputs) via
    non-blocking copies on the copy stream.
    """

    def __init__(
        self,
        model_runner_output: OmniModelRunnerOutput,
        sampler_output: Any,
        num_sampled_tokens: torch.Tensor,
        main_stream: torch.Stream,
        copy_stream: torch.Stream,
        copy_event: torch.Event | None = None,
        text_hidden: torch.Tensor | None = None,
        multimodal_outputs: dict | None = None,
        input_batch: Any | None = None,
        async_chunk: bool = False,
        engine_output_type: str = "audio",
        partition_async_payload: bool | None = None,
        defer_full_payload_d2h: bool = False,
        client_output_keys: tuple[str, ...] = (),
        finalize_output: Any | None = None,
        finalize_multimodal: Any | None = None,
        finalize_pooler_payload: Any | None = None,
        check_ep_fault: bool = False,
        pending_aux_output: Any | None = None,
        streaming_audio: StreamingAudioSnapshot | None = None,
        extra_multimodal_outputs: tuple[dict[str, Any], torch.cuda.Event] | None = None,
        request_errors: tuple[torch.Tensor, str | dict[str, str]] | None = None,
        num_rejected_tokens: torch.Tensor | None = None,
        hidden_state_slices: dict[str, torch.Tensor] | None = None,
    ):
        self.model_runner_output = model_runner_output
        self.sampler_output = sampler_output
        self.num_sampled_tokens = num_sampled_tokens
        self.pending_aux_output = pending_aux_output
        self.copy_event = copy_event if copy_event is not None else torch.Event(blocking=True)
        self._async_chunk = bool(async_chunk)
        self._engine_output_type = engine_output_type
        # None preserves the historical split whenever async_chunk is on.
        # Callers that keep an orchestrator bridge pass False.
        self._partition_async_payload = (
            self._async_chunk if partition_async_payload is None else bool(partition_async_payload)
        )
        self._defer_full_payload_d2h = bool(defer_full_payload_d2h)
        self._client_output_keys = client_output_keys
        self._finalize_output = finalize_output
        self._finalize_multimodal = finalize_multimodal
        self._finalize_pooler_payload = finalize_pooler_payload
        self._has_fault: torch.Tensor | None = None

        # Snapshot input_batch metadata needed for pooler_output slicing
        self._need_pooler = streaming_audio is not None or text_hidden is not None or bool(multimodal_outputs)
        self._query_start_loc_np: np.ndarray | None = None
        self._num_scheduled_tokens: np.ndarray | None = None
        self._num_reqs: int = 0
        self._total_tokens: int = 0
        self._padded_total_tokens: int = 0
        self._req_ids = list(model_runner_output.req_ids)
        self._num_computed_tokens_np: np.ndarray | None = None
        if self._need_pooler and input_batch is not None:
            self._query_start_loc_np = input_batch.query_start_loc_np.copy()
            self._num_scheduled_tokens = np.array(input_batch.num_scheduled_tokens, dtype=np.int32)
            self._num_reqs = input_batch.num_reqs
            if self._query_start_loc_np.shape[0] > self._num_reqs:
                self._total_tokens = int(self._query_start_loc_np[self._num_reqs])
            else:
                self._total_tokens = int(self._num_scheduled_tokens[: self._num_reqs].sum())
            self._padded_total_tokens = int(getattr(input_batch, "num_tokens_after_padding", self._total_tokens))
            computed = getattr(input_batch, "num_computed_tokens_np", None)
            if computed is not None and not self._async_chunk:
                # Captured before postprocess advances the batch, so the range
                # is the input tokens this step executed.
                self._num_computed_tokens_np = np.array(computed[: self._num_reqs], dtype=np.int64, copy=True)

        # Perform all D2H copies on the copy stream (non-blocking).
        import contextlib

        @contextlib.contextmanager
        def _stream(to_stream, from_stream):
            try:
                torch.accelerator.set_stream(to_stream)
                yield
            finally:
                torch.accelerator.set_stream(from_stream)

        with _stream(copy_stream, main_stream):
            copy_stream.wait_stream(main_stream)
            pin_memory = PIN_MEMORY

            # Sampled token ids
            self.sampled_token_ids_np = _async_copy_to_np(
                sampler_output.sampled_token_ids,
                copy_stream=copy_stream,
                pin_memory=pin_memory,
            )
            self.num_sampled_tokens_np = _async_copy_to_np(
                num_sampled_tokens,
                copy_stream=copy_stream,
                pin_memory=pin_memory,
            )
            self.sampling_mask_tensors = None
            if sampler_output.sampling_mask_tensors is not None:
                self.sampling_mask_tensors = sampler_output.sampling_mask_tensors.to_cpu_nonblocking()
            if pending_aux_output is not None:
                pending_aux_output.enqueue_cpu_copy(
                    num_sampled=self.num_sampled_tokens_np,
                    num_rejected=_async_copy_to_np(
                        sampler_output.num_rejected,
                        copy_stream=copy_stream,
                        pin_memory=pin_memory,
                    ),
                )

            # Logprobs
            self.logprobs_tensors = None
            if sampler_output.logprobs_tensors is not None:
                self.logprobs_tensors = sampler_output.logprobs_tensors.to_cpu_nonblocking()
            self.num_nans: np.ndarray | None = None
            if sampler_output.num_nans is not None:
                self.num_nans = _async_copy_to_np(
                    sampler_output.num_nans,
                    copy_stream=copy_stream,
                    pin_memory=pin_memory,
                )

            # Prompt logprobs
            self.prompt_logprobs_dict = {
                k: v.to_cpu_nonblocking() if v is not None else None
                for k, v in self.model_runner_output.prompt_logprobs_dict.items()
            }
            self.prompt_token_id_logprobs_dict = {
                k: _async_copy_tensor(v, copy_stream=copy_stream, pin_memory=pin_memory)
                for k, v in self.model_runner_output.prompt_token_id_logprobs_dict.items()
            }
            if check_ep_fault:
                has_fault = get_ep_all2all_manager().query_fault()
                self._has_fault = has_fault.to("cpu", non_blocking=True)

            self._request_errors = (
                (
                    _async_copy_tensor(request_errors[0], copy_stream=copy_stream, pin_memory=pin_memory),
                    request_errors[1],
                )
                if request_errors is not None
                else None
            )
            # Rows of rejected draft tokens are not handed to the next stage.
            self._num_rejected_np = (
                _async_copy_to_np(num_rejected_tokens, copy_stream=copy_stream, pin_memory=pin_memory)
                if self._need_pooler and num_rejected_tokens is not None
                else None
            )

            # Pooler output (hidden + multimodal) — async D2H
            self._hidden_cpu: torch.Tensor | None = None
            self._mm_cpu: dict[str, Any] = {}
            self._mm_snapshot: dict[str, Any] = {}
            self._streaming_audio = (
                streaming_audio.to_cpu(
                    copy_stream, partial(_async_copy_tensor, copy_stream=copy_stream, pin_memory=pin_memory)
                )
                if streaming_audio is not None
                else None
            )
            if self._need_pooler and (
                self._async_chunk or self._finalize_multimodal is not None or self._streaming_audio is not None
            ):
                # CUDA graph replay reuses the model's output buffers. Take
                # ownership directly in pinned host memory on the output copy
                # stream so deferred finalization never performs a blocking
                # D2H copy on the runner thread.
                if (
                    streaming_audio is None
                    or self._finalize_multimodal is not None
                    or extra_multimodal_outputs is not None
                ):
                    # PCM owns its request partition. Generic codes/meta are
                    # discarded unless a finalizer or extra payload needs them.
                    self._mm_snapshot = _async_copy_mm(
                        multimodal_outputs,
                        self._total_tokens,
                        copy_stream=copy_stream,
                        pin_memory=pin_memory,
                    )
                if extra_multimodal_outputs:
                    # Produced after sampling on the producer stream; copy only
                    # once its completion event has been observed.
                    extra_outputs, extra_ready = extra_multimodal_outputs
                    copy_stream.wait_event(extra_ready)
                    self._mm_snapshot = _merge_payload_trees(
                        self._mm_snapshot,
                        _async_copy_mm(
                            extra_outputs,
                            self._total_tokens,
                            copy_stream=copy_stream,
                            pin_memory=pin_memory,
                        ),
                    )
            elif self._need_pooler and self._defer_full_payload_d2h:
                with _stream(main_stream, copy_stream):
                    if text_hidden is not None:
                        self._hidden_cpu = text_hidden.detach().clone()
                    self._mm_cpu = snapshot_mm_payload(multimodal_outputs) if multimodal_outputs else {}
                copy_stream.wait_stream(main_stream)
            elif self._need_pooler:
                if text_hidden is not None:
                    self._hidden_cpu = _async_copy_tensor(
                        text_hidden,
                        copy_stream=copy_stream,
                        pin_memory=pin_memory,
                    )
                total_tokens = self._total_tokens
                self._mm_cpu = _async_copy_mm(
                    multimodal_outputs,
                    total_tokens,
                    copy_stream=copy_stream,
                    pin_memory=pin_memory,
                )

            # Per-request hidden-state opt-in: non-blocking D2H of the sliced
            # rows, on the same copy stream and event as the rest of the output.
            self._hidden_state_payloads = (
                {
                    req_id: _async_copy_tensor(
                        tensor,
                        copy_stream=copy_stream,
                        pin_memory=pin_memory,
                    )
                    for req_id, tensor in hidden_state_slices.items()
                }
                if hidden_state_slices
                else None
            )

            self.copy_event.record(copy_stream)

    def get_output(self) -> OmniModelRunnerOutput:
        self.copy_event.synchronize()

        # Sampled token ids
        sampled_token_ids: list[list[int]] = self.sampled_token_ids_np.tolist()
        num_sampled_tokens: list[int] = self.num_sampled_tokens_np.tolist()
        for token_ids, num_tokens in zip(sampled_token_ids, num_sampled_tokens):
            del token_ids[num_tokens:]
        self.model_runner_output.sampled_token_ids = sampled_token_ids
        if self.sampling_mask_tensors is not None:
            self.model_runner_output.sampling_masks = self.sampling_mask_tensors.tolists()
        if self.pending_aux_output is not None:
            self.model_runner_output.aux_output_connector_output = self.pending_aux_output.process_output()
        self.model_runner_output.sampled_token_ids_materialized = True

        # Logprobs
        if self.num_nans is not None:
            self.model_runner_output.num_nans_in_logits = dict(
                zip(self.model_runner_output.req_ids, self.num_nans.tolist())
            )
        if self.logprobs_tensors is not None:
            self.model_runner_output.logprobs = self.logprobs_tensors.tolists()
        self.model_runner_output.prompt_logprobs_dict = self.prompt_logprobs_dict
        self.model_runner_output.prompt_token_id_logprobs_dict = self.prompt_token_id_logprobs_dict

        if self._has_fault is not None and self._has_fault.item():
            mask = get_ep_all2all_manager().query_active_mask()
            raise RuntimeError(
                "Fault detected in EP all2all communication: one or more ranks "
                f"timed out during dispatch/combine. Mask: {mask.cpu().tolist()}"
            )

        # Pooler output. Populate two channels from the same per-request payloads,
        # mirroring the V1 runner:
        #   * pooler_output  -> sync/full-payload path (inline pooling_output bridge)
        #   * multimodal_outputs -> wire multimodal_output, which the async_chunk
        #     stage-input processor (talker2code2wav_async_chunk) reads for codes.
        num_output_rows = self._num_scheduled_tokens
        if num_output_rows is not None and self._num_rejected_np is not None:
            num_output_rows = num_output_rows.copy()
            num_output_rows[: self._num_reqs] -= self._num_rejected_np[: self._num_reqs]
        if self._need_pooler and (
            self._async_chunk or self._finalize_multimodal is not None or self._streaming_audio is not None
        ):
            if self._query_start_loc_np is None or self._num_scheduled_tokens is None or num_output_rows is None:
                raise RuntimeError("Pooler output requires query-start locations and scheduled tokens")
            if self._finalize_multimodal is not None:
                self._mm_snapshot = self._finalize_multimodal(self._mm_snapshot, num_sampled_tokens)
            pooler_inter: list[dict[str, Any] | None] | None
            pooler_client: list[dict[str, Any] | None] | None
            if isinstance(self._mm_snapshot, RequestOutputSnapshot):
                pooler_inter, pooler_client = self._mm_snapshot.inter_stage, self._mm_snapshot.client
                if len(pooler_inter) != self._num_reqs or (
                    pooler_client is not None and len(pooler_client) != self._num_reqs
                ):
                    raise ValueError("Model-owned output snapshot does not match the request batch")
            elif self._streaming_audio is None:
                # In-stage PCM already owns its request partition. Building
                # generic code payloads here would immediately discard them.
                pooler_inter, pooler_client = OmniARModelRunner._build_async_chunk_outputs_from_mm(
                    self._mm_snapshot,
                    self._query_start_loc_np,
                    num_output_rows,
                    self._num_reqs,
                    self._total_tokens,
                    self._padded_total_tokens,
                    self._req_ids,
                    self._engine_output_type,
                    self._finalize_pooler_payload,
                    self._client_output_keys,
                )
            if self._streaming_audio is not None:
                pooler_inter, pooler_client = None, self._streaming_audio.get_output()
                # PCM chunks are host tensors this output owns (fresh, or views of its
                # own D2H copy) and the sample rate is a shared read-only scalar:
                # publish them without a per-request host copy.
                copy_payload = _ensure_tensor_values
            else:

                def copy_payload(payload: dict[str, Any]) -> dict[str, Any]:
                    return _ensure_tensor_values(_async_copy_mm_value(payload))

            # Connector senders publish through inter_stage_outputs only.
            # An orchestrator bridge such as llm2tts reads pooling_output.
            # Copying that payload onto multimodal_output as well makes the
            # output processor accumulate every latent row twice.
            self.model_runner_output.pooler_output = None if self._partition_async_payload else pooler_inter
            self.model_runner_output.inter_stage_outputs = pooler_inter
            self.model_runner_output.multimodal_outputs = cast(
                Any,
                [copy_payload(p) if p else {} for p in pooler_client] if pooler_client else None,
            )
        elif self._need_pooler:
            if self._query_start_loc_np is None or self._num_scheduled_tokens is None or num_output_rows is None:
                raise RuntimeError("Pooler output requires query-start locations and scheduled tokens")
            pooler_output = OmniARModelRunner._build_pooler_output_from_cpu(
                self._hidden_cpu,
                self._mm_cpu,
                self._query_start_loc_np,
                self._num_scheduled_tokens,
                self._num_reqs,
                self._padded_total_tokens,
                num_output_rows,
                self._req_ids,
                self._engine_output_type,
                owned_snapshot=self._defer_full_payload_d2h,
            )
            pooler_payload = cast(list[dict[str, Any] | None], pooler_output) if pooler_output else None
            self.model_runner_output.pooler_output = pooler_payload
            self.model_runner_output.inter_stage_outputs = pooler_payload
            self.model_runner_output.multimodal_outputs = (
                None
                if self._defer_full_payload_d2h
                else (
                    cast(Any, [_ensure_tensor_values(p) if p else {} for p in pooler_payload])
                    if pooler_payload
                    else None
                )
            )
            token_ranges = self._full_payload_token_ranges(num_output_rows)
            if token_ranges is not None:
                self.model_runner_output.full_payload_token_ranges = token_ranges
        if self._need_pooler and self._engine_output_type == "text":
            self._restrict_text_stage_output()

        if self._hidden_state_payloads:
            _merge_hidden_state_payloads(self.model_runner_output, self._hidden_state_payloads)

        if self._request_errors is not None:
            flags, reason = self._request_errors
            output = self.model_runner_output
            output.request_errors = {}
            for index, (req_id, failed) in enumerate(zip(output.req_ids, flags.tolist(), strict=True)):
                if not failed:
                    continue
                output.request_errors[req_id] = (
                    reason if isinstance(reason, str) else reason.get(req_id, _PREPROCESS_FAILURE_FALLBACK)
                )
                # Never publish failed audio or an ordinary EOS to the native
                # data plane; the scheduler supplies the ERROR termination.
                output.sampled_token_ids[index] = []
                for payloads in (output.pooler_output, output.inter_stage_outputs):
                    if payloads is not None:
                        payloads[index] = None
                if output.multimodal_outputs is not None:
                    output.multimodal_outputs[index] = {}

        if self._finalize_output is not None:
            return self._finalize_output(self.model_runner_output)
        return self.model_runner_output

    def _restrict_text_stage_output(self) -> None:
        """Publish only model-declared client keys from a text stage.

        Text stages have no inter-stage payload; their multimodal outputs reach
        the runner only because the model declared client keys.
        """
        output = self.model_runner_output
        output.pooler_output = None
        output.inter_stage_outputs = None
        output.full_payload_token_ranges = None
        keys = self._client_output_keys
        client = [
            {key: value for key, value in payload.items() if key in keys} for payload in output.multimodal_outputs or ()
        ]
        output.multimodal_outputs = client if any(client) else None

    def _full_payload_token_ranges(self, num_output_rows: np.ndarray | None) -> dict[str, tuple[int, int]] | None:
        """Input-token span of each request's full-payload rows."""
        computed = self._num_computed_tokens_np
        if computed is None or num_output_rows is None:
            return None
        ranges: dict[str, tuple[int, int]] = {}
        count = min(self._num_reqs, len(computed), len(num_output_rows), len(self._req_ids))
        for index in range(count):
            start = int(computed[index])
            rows = max(0, int(num_output_rows[index]))
            ranges[self._req_ids[index]] = (start, start + rows)
        return ranges

    def get_kv_connector_output(self) -> KVConnectorOutput | None:
        return self.model_runner_output.kv_connector_output
