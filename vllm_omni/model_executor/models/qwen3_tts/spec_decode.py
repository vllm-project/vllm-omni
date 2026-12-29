# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Draft-and-verify 16-codebook speculative decoding for Qwen3-TTS Talker on MRv2."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
import torch
from vllm import envs
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import set_forward_context
from vllm.platforms import current_platform
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.core.sched.output import GrammarOutput
from vllm.v1.worker.gpu.input_batch import InputBatch, get_num_sampled_and_rejected
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.spec_decode.speculator import BaseSpeculator
from vllm.v1.worker.gpu.states import RequestState

from vllm_omni.worker.omni_sampler import OmniSamplingOutput, StandardSample, first_logit_batch
from vllm_omni.worker.warmup import is_warmup_request

from .int8_drafter import Qwen3TTSInt8Drafter
from .prompt_embeds_builder import text_input_is_complete
from .qwen3_tts_talker import _TRAILING_TEXT_COMPACT_MIN_FRAMES, Qwen3TTSTalkerForConditionalGeneration

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.worker.gpu.block_table import BlockTables

    from vllm_omni.model_executor.models.qwen3_tts.talker_sampler import Qwen3TTSTalkerSampler
    from vllm_omni.worker.model_states.mtp_model_state import MTPState
    from vllm_omni.worker.model_states.omni_model_state import OmniModelState


@dataclass
class Qwen3TTSDraftBatch:
    """Per-step drafted 16-codebook frame state and previewed MTP RNG draws."""

    req_ids: list[str]
    req_indices: list[int]
    batch_rows_np: np.ndarray
    batch_rows: torch.Tensor
    start_rows: torch.Tensor
    draft_rows: torch.Tensor
    start_positions: torch.Tensor
    draft_codes: torch.Tensor
    valid: torch.Tensor
    uniforms_0: torch.Tensor | None
    uniforms_1: torch.Tensor | None
    rng_offsets_after_1: list[int | torch.Tensor | None]
    base_text_offsets: list[int]


@dataclass
class _VerifiedStep:
    input_batch: InputBatch
    spec_batch_rows_np: np.ndarray
    req_indices: list[int]
    req_ids: list[str]
    start_rows: torch.Tensor
    draft_rows: torch.Tensor
    accepted: torch.Tensor
    codes_0: torch.Tensor
    valid_0: torch.Tensor
    codes_1: torch.Tensor | None
    valid_1: torch.Tensor | None
    accepted_batch_indices: torch.Tensor | None
    final_frame_embeds: torch.Tensor


def _subset_single_logit_batch(
    input_batch: InputBatch,
    batch_rows_np: np.ndarray,
    batch_rows: torch.Tensor,
    logit_token_indices: torch.Tensor,
    token_positions_end: torch.Tensor,
) -> InputBatch:
    """Construct a 1-logit-per-row ``InputBatch`` for subset sampling."""
    count = int(len(batch_rows_np))
    idx_map = input_batch.idx_mapping.index_select(0, batch_rows)
    idx_map_np = np.asarray(input_batch.idx_mapping_np)[batch_rows_np]
    cu = torch.arange(count + 1, dtype=input_batch.cu_num_logits.dtype, device=logit_token_indices.device)
    cu_np = np.arange(count + 1, dtype=input_batch.cu_num_logits_np.dtype)
    is_prefilling = np.zeros(count, dtype=bool)
    num_sched = np.ones(count, dtype=np.int32)
    return replace(
        input_batch,
        req_ids=[input_batch.req_ids[int(r)] for r in batch_rows_np],
        num_reqs=count,
        num_reqs_after_padding=count,
        idx_mapping=idx_map,
        idx_mapping_np=idx_map_np,
        expanded_idx_mapping=idx_map,
        expanded_local_pos=torch.zeros(count, dtype=input_batch.expanded_local_pos.dtype, device=idx_map.device),
        logits_indices=logit_token_indices,
        cu_num_logits=cu,
        cu_num_logits_np=cu_np,
        seq_lens=token_positions_end.to(input_batch.seq_lens.dtype),
        is_prefilling_np=is_prefilling,
        num_scheduled_tokens=num_sched,
        num_draft_tokens=0,
        num_draft_tokens_per_req=None,
    )


def _peek_text_step(
    model: Qwen3TTSTalkerForConditionalGeneration,
    info_dict: dict[str, object],
    step_delta: int,
    device: torch.device,
) -> torch.Tensor:
    """Return the projected text embedding at ``talker_text_offset + step_delta`` without mutating state."""
    dtype = model._embedding_dtype
    hs = info_dict.get("hidden_states")
    meta = info_dict.get("meta")
    tail = hs.get("trailing_text") if isinstance(hs, dict) else None
    base_offset = max(0, int((meta.get("talker_text_offset", 0) if isinstance(meta, dict) else 0) or 0))
    offset = base_offset + step_delta
    if isinstance(tail, torch.Tensor) and tail.ndim == 2 and offset < int(tail.shape[0]):
        return tail[offset : offset + 1].to(device=device, dtype=dtype).reshape(1, -1)
    return model._tts_pad_embed.to(device=device, dtype=dtype).reshape(1, -1)


def _commit_text_steps(
    info_dict: dict[str, object],
    base_offset: int,
    consumed_steps: int,
) -> None:
    """Advance ``talker_text_offset`` by ``consumed_steps`` (1 or 2), matching single-step compaction."""
    hs = info_dict.get("hidden_states")
    meta = info_dict.setdefault("meta", {})
    if not isinstance(meta, dict):
        return
    tail = hs.get("trailing_text") if isinstance(hs, dict) else None
    offset = base_offset
    for _ in range(consumed_steps):
        if isinstance(tail, torch.Tensor) and tail.ndim == 2:
            tail_len = int(tail.shape[0])
            if offset < tail_len:
                next_offset = offset + 1
                should_compact = next_offset >= tail_len or (
                    next_offset >= _TRAILING_TEXT_COMPACT_MIN_FRAMES and next_offset * 2 >= tail_len
                )
                if should_compact:
                    if next_offset >= tail_len:
                        tail = torch.empty((0, tail.shape[1]), device=tail.device, dtype=tail.dtype)
                    else:
                        tail = tail[next_offset:].contiguous()
                    if isinstance(hs, dict):
                        hs["trailing_text"] = tail
                    next_offset = 0
                offset = next_offset
            else:
                offset = 0
                if tail.numel() > 0:
                    tail = torch.empty((0, tail.shape[1]), device=tail.device, dtype=tail.dtype)
                    if isinstance(hs, dict):
                        hs["trailing_text"] = tail
    meta["talker_text_offset"] = int(offset)


class Qwen3TTSSpeculator(BaseSpeculator):
    """Draft and verify full 16-codebook Qwen3-TTS Talker frames with same-seed parity."""

    drafter: Qwen3TTSInt8Drafter | None
    _bound_state: OmniModelState | None
    _mtp_dispatcher: Callable[[int], object] | None

    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        *,
        skip_platform_check: bool = False,
    ) -> None:
        self.vllm_config = vllm_config
        self.device = device
        if not skip_platform_check:
            parallel = vllm_config.parallel_config
            backend = vllm_config.attention_config.backend
            capability = current_platform.get_device_capability(device.index)
            if (
                not current_platform.is_cuda()
                or capability is None
                or capability.major < 8
                or backend is None
                or backend.name != "FLASH_ATTN"
                or vllm_config.model_config.dtype != torch.bfloat16
                or vllm_config.model_config.quantization is not None
                or not envs.VLLM_BATCH_INVARIANT
                or parallel.tensor_parallel_size != 1
                or parallel.data_parallel_size != 1
                or parallel.pipeline_parallel_size != 1
                or vllm_config.cache_config.enable_prefix_caching
                or not vllm_config.scheduler_config.async_scheduling
            ):
                raise ValueError(
                    "Qwen3-TTS INT8 drafting requires BF16 weights, FlashAttention on CUDA SM80+, "
                    "async scheduling, VLLM_BATCH_INVARIANT=1, a single device, and disabled prefix caching"
                )
        if vllm_config.num_speculative_tokens != 1:
            raise ValueError("Qwen3-TTS INT8 drafting requires num_speculative_tokens=1")
        self.max_model_len = int(vllm_config.model_config.max_model_len)
        self.pending: dict[str, tuple[int, torch.Tensor]] = {}
        self.batch: Qwen3TTSDraftBatch | None = None
        self._verified_step: _VerifiedStep | None = None
        self.drafter = None
        self._bound_state = None
        self._mtp_dispatcher = None

    def bind_model_state(self, state: OmniModelState) -> None:
        """Attach the speculator and Marlin INT8 drafter to ``OmniModelState``."""
        model = state.model
        if not isinstance(model, Qwen3TTSTalkerForConditionalGeneration):
            raise ValueError("qwen3_tts_int8 speculation requires Qwen3TTSTalkerForConditionalGeneration")
        if not state._has_mtp or state._static_inputs_embeds is None:
            raise ValueError("qwen3_tts_int8 speculation requires eager Talker-MTP and static input embeddings")
        if model.stream_decoder is not None:
            raise ValueError("qwen3_tts_int8 speculation supports two-stage Talker -> Code2Wav deployments only")
        self._bound_state = state
        state.audio_speculator = self
        model._audio_speculator = self
        if self.drafter is None:
            self.drafter = Qwen3TTSInt8Drafter(model, self.vllm_config)

    def bind_kv_cache(self, config: KVCacheConfig, tables: BlockTables) -> None:
        """Bind the single unsharded Talker KV cache group to the INT8 drafter."""
        if len(config.kv_cache_groups) != 1 or tables.cp_size != 1:
            raise ValueError("Qwen3-TTS INT8 drafting requires one unsharded KV cache group")
        assert self.drafter is not None
        self.drafter.block_tables = tables
        self.drafter.layer_names = list(config.kv_cache_groups[0].layer_names)
        self.drafter.graphs.clear()

    def init_cudagraph_manager(self, cudagraph_mode: object) -> None:
        pass

    def capture(self) -> None:
        pass

    def propose(self, *args: object, dummy_run: bool = False, **kwargs: object) -> torch.Tensor | None:
        if dummy_run:
            return None
        raise RuntimeError("Qwen3-TTS audio drafts are generated during model input preparation")

    def release_request(self, req_id: str) -> None:
        """Clear pending draft reservation state when a request finishes or suspends."""
        self.pending.pop(req_id, None)

    def _is_seeded_request(self, state: OmniModelState, req_id: str, req_idx: int) -> bool:
        buf = state.intermediate_buffer.buffers[req_idx]
        if not buf or buf.get("req_id") != req_id:
            return False
        sp = buf.get("sampling_params")
        if getattr(sp, "logprobs", None) is not None or getattr(sp, "prompt_logprobs", None) is not None:
            return False
        gen = state._mtp_state._get_mtp_generator(req_id, sp, state.device)
        return gen is not None

    def _apply_logit_gates(
        self,
        model: Qwen3TTSTalkerForConditionalGeneration,
        logits: torch.Tensor,
        req_ids: list[str],
        num_output_tokens: torch.Tensor,
    ) -> torch.Tensor:
        out = logits.masked_fill(model._codec_disallowed_mask, float("-inf"))
        if model.__dict__.get("_text_end_gate_state") is not None:
            out = model._text_end_gate.forbid_early_eos(out, req_ids, num_output_tokens, model._codec_eos_token_id)
        if model._silence_ban_frames > 0:
            in_scope = torch.tensor(
                [model._req_x_vector_only.get(rid) is True for rid in req_ids],
                device=logits.device,
                dtype=torch.bool,
            )
            ban = (in_scope & (num_output_tokens < model._silence_ban_frames)).unsqueeze(1)
            out = out.masked_fill(ban & model._silence_mask, float("-inf"))
        return out

    @staticmethod
    def _snapshot_generator(gen: torch.Generator) -> int | torch.Tensor:
        if gen.device.type == "cuda":
            return int(gen.get_offset())
        return gen.get_state()

    @staticmethod
    def _restore_generator(gen: torch.Generator, saved: int | torch.Tensor) -> None:
        if isinstance(saved, int):
            gen.set_offset(saved)
        else:
            gen.set_state(saved)

    def _preview_mtp_uniforms(
        self,
        mtp_state: MTPState,
        req_ids: list[str],
        req_indices: list[int],
        device: torch.device,
    ) -> tuple[
        torch.Tensor | None,
        torch.Tensor | None,
        list[int | torch.Tensor | None],
    ]:
        buf = mtp_state._mtp_sample_uniforms
        if buf is None:
            return None, None, [None] * len(req_ids)
        bsz = len(req_ids)
        steps, vocab = int(buf.shape[1]), int(buf.shape[2])
        u0 = torch.empty((bsz, steps, vocab), dtype=buf.dtype, device=device)
        u1 = torch.empty((bsz, steps, vocab), dtype=buf.dtype, device=device)
        after_1: list[int | torch.Tensor | None] = []
        all_buffers = mtp_state.owner.intermediate_buffer.buffers
        for row, (req_id, req_idx) in enumerate(zip(req_ids, req_indices, strict=True)):
            gen = mtp_state._get_mtp_generator(req_id, all_buffers[req_idx].get("sampling_params"), device)
            if gen is None:
                u0[row : row + 1].uniform_(1e-20, 1.0 - 1e-20)
                u1[row : row + 1].uniform_(1e-20, 1.0 - 1e-20)
                after_1.append(None)
            else:
                u0[row : row + 1].uniform_(1e-20, 1.0 - 1e-20, generator=gen)
                after_1.append(self._snapshot_generator(gen))
                u1[row : row + 1].uniform_(1e-20, 1.0 - 1e-20, generator=gen)
        return u0, u1, after_1

    def _run_mtp_with_uniforms(
        self,
        mtp_state: MTPState,
        req_indices: list[int],
        req_ids: list[str],
        layer0_ids: torch.Tensor,
        talker_hidden: torch.Tensor,
        uniforms: torch.Tensor | None,
        mtp_batch_descriptor_dispatcher: Callable[[int], object] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = len(req_indices)
        model = mtp_state.owner.model
        all_buffers = mtp_state.owner.intermediate_buffer.buffers
        buffers = [all_buffers[idx] for idx in req_indices]
        resolve_sampling = getattr(model, "get_mtp_sampling_overrides", None)
        overrides = (
            [resolve_sampling(buf.get("sampling_params")) for buf in buffers] if callable(resolve_sampling) else []
        )
        has_overrides = any(bool(ov) for ov in overrides)

        assert mtp_state._mtp_input_ids is not None
        assert mtp_state._mtp_input_embeds is not None
        assert mtp_state._mtp_hidden is not None
        assert mtp_state._mtp_text_step is not None

        use_graph = (
            not has_overrides
            and uniforms is not None
            and mtp_state._mtp_sample_uniforms is not None
            and mtp_batch_descriptor_dispatcher is not None
            and mtp_state._is_mtp_graph_runner()
        )
        batch_descriptor = None
        cg_mode = CUDAGraphMode.NONE
        num_tokens = bsz
        if use_graph:
            assert mtp_batch_descriptor_dispatcher is not None
            batch_descriptor = mtp_batch_descriptor_dispatcher(bsz)
            cg_mode = getattr(batch_descriptor, "cg_mode", CUDAGraphMode.FULL)
            num_tokens = int(getattr(batch_descriptor, "num_tokens", bsz))

        if num_tokens <= int(mtp_state._mtp_input_ids.shape[0]) and not has_overrides:
            batch_ids = mtp_state._mtp_input_ids[:num_tokens]
            batch_emb = mtp_state._mtp_input_embeds[:num_tokens]
            batch_hidden = mtp_state._mtp_hidden[:num_tokens]
            batch_step = mtp_state._mtp_text_step[:num_tokens]
            batch_ids[:bsz].copy_(layer0_ids.to(batch_ids.dtype))
            if num_tokens > bsz:
                batch_ids[bsz:num_tokens].zero_()
            emb = model.embed_input_ids(batch_ids[:bsz].reshape(-1, 1)).reshape(bsz, -1)
            batch_emb[:bsz].copy_(emb.to(batch_emb.dtype))
            if num_tokens > bsz:
                batch_emb[bsz:num_tokens].zero_()
            batch_hidden[:bsz].copy_(talker_hidden.to(batch_hidden.dtype))
            if num_tokens > bsz:
                batch_hidden[bsz:num_tokens].zero_()
            batch_step.zero_()
            sample_arg: torch.Tensor | None = None
            if uniforms is not None and mtp_state._mtp_sample_uniforms is not None:
                mtp_uniforms = mtp_state._mtp_sample_uniforms[:num_tokens]
                mtp_uniforms[:bsz].copy_(uniforms)
                if num_tokens > bsz:
                    mtp_uniforms[bsz:num_tokens].fill_(0.5)
                sample_arg = mtp_uniforms
            kwargs = mtp_state._get_mtp_base_sampling_kwargs()
            if sample_arg is not None:
                kwargs["sample_uniforms"] = sample_arg
            with set_forward_context(
                None,
                mtp_state.owner.vllm_config,
                num_tokens=num_tokens,
                cudagraph_runtime_mode=cg_mode,
                batch_descriptor=batch_descriptor,
            ):
                frame_embeds, codes = mtp_state._call_mtp_runner(
                    batch_ids,
                    batch_emb,
                    batch_hidden,
                    batch_step,
                    **kwargs,
                )
            assert codes is not None
            return frame_embeds[:bsz].clone(), codes[:bsz].clone()

        raw_mtp = mtp_state._raw_mtp or model.mtp
        base_kwargs = mtp_state._get_mtp_base_sampling_kwargs()
        emb_rows: list[torch.Tensor] = []
        code_rows: list[torch.Tensor] = []
        for r in range(bsz):
            row_id = layer0_ids[r : r + 1].to(torch.long)
            row_emb = model.embed_input_ids(row_id.reshape(1, 1)).reshape(1, -1)
            row_hidden = talker_hidden[r : r + 1]
            row_step = torch.zeros_like(row_emb)
            row_kwargs = dict(base_kwargs)
            if r < len(overrides) and overrides[r]:
                row_kwargs.update(overrides[r])  # type: ignore[arg-type]
            sampling = row_kwargs.get("do_sample") is not False and row_kwargs.get("temperature") != 0
            if sampling and uniforms is not None:
                row_kwargs["sample_uniforms"] = uniforms[r : r + 1]
            with set_forward_context(
                None,
                mtp_state.owner.vllm_config,
                num_tokens=1,
                cudagraph_runtime_mode=CUDAGraphMode.NONE,
            ):
                f_emb, f_codes = raw_mtp(row_id, row_emb, row_hidden, row_step, **row_kwargs)
            assert f_codes is not None
            emb_rows.append(f_emb.reshape(1, -1).clone())
            code_rows.append(f_codes.reshape(1, -1).clone())
        return torch.cat(emb_rows, dim=0), torch.cat(code_rows, dim=0)

    def prepare_inputs(
        self,
        state: OmniModelState,
        input_batch: InputBatch,
        input_ids: torch.Tensor,
        embeds: torch.Tensor,
        req_states: RequestState | None,
        mtp_batch_descriptor_dispatcher: Callable[[int], object] | None = None,
    ) -> set[int]:
        """Prepare target row 0 and Marlin-INT8-drafted row 1 for speculative decode rows."""
        self._verified_step = None
        self._mtp_dispatcher = mtp_batch_descriptor_dispatcher
        if input_batch.num_draft_tokens == 0 or input_batch.num_draft_tokens_per_req is None:
            self.batch = None
            return set()
        if any(is_warmup_request(r) for r in input_batch.req_ids[: input_batch.num_reqs]):
            self.batch = None
            return set()

        model = state.model
        assert isinstance(model, Qwen3TTSTalkerForConditionalGeneration)
        mtp_state = state._mtp_state
        assert mtp_state.embeds is not None
        drafts_per_req = np.asarray(input_batch.num_draft_tokens_per_req[: input_batch.num_reqs])
        sched_per_req = np.asarray(input_batch.num_scheduled_tokens[: input_batch.num_reqs])
        is_prefill_np = np.asarray(input_batch.is_prefilling_np[: input_batch.num_reqs], dtype=bool)
        candidate_rows = np.flatnonzero((drafts_per_req == 1) & (sched_per_req == 2) & (~is_prefill_np))
        if candidate_rows.size == 0:
            self.batch = None
            return set()

        rows: list[int] = []
        req_ids: list[str] = []
        req_indices: list[int] = []
        anchors: list[torch.Tensor] = []
        base_offsets: list[int] = []
        text_steps_0: list[torch.Tensor] = []
        text_steps_1: list[torch.Tensor] = []
        for row in candidate_rows.tolist():
            req_id = input_batch.req_ids[row]
            req_idx = int(input_batch.idx_mapping_np[row])
            pending = self.pending.pop(req_id, None)
            buf = state.intermediate_buffer.buffers[req_idx]
            if (
                pending is None
                or pending[0] != req_idx
                or mtp_state.ready.get(req_idx) != req_id
                or not self._is_seeded_request(state, req_id, req_idx)
            ):
                continue
            rows.append(row)
            req_ids.append(req_id)
            req_indices.append(req_idx)
            anchors.append(pending[1])
            meta = buf.get("meta")
            base_off = max(0, int((meta.get("talker_text_offset", 0) if isinstance(meta, dict) else 0) or 0))
            base_offsets.append(base_off)
            text_steps_0.append(_peek_text_step(model, buf, 0, embeds.device))
            text_steps_1.append(_peek_text_step(model, buf, 1, embeds.device))

        if not rows:
            self.batch = None
            return set()

        rows_np = np.asarray(rows, dtype=np.int64)
        starts_np = np.asarray(input_batch.query_start_loc_np)[rows_np]
        packed = async_tensor_h2d(
            np.stack((rows_np, starts_np, starts_np + 1, np.asarray(req_indices, dtype=np.int64))),
            dtype=torch.long,
            device=embeds.device,
        )
        batch_rows, start_rows, draft_rows, slot_rows = packed
        step_0_tensor = torch.cat(text_steps_0, dim=0)
        step_1_tensor = torch.cat(text_steps_1, dim=0)
        prev_frame_embeds = mtp_state.embeds.index_select(0, slot_rows)
        target_row_embeds = (prev_frame_embeds + step_0_tensor.to(prev_frame_embeds.dtype)).to(embeds.dtype)
        embeds.index_copy_(0, start_rows, target_row_embeds)

        start_positions = input_batch.positions.index_select(0, start_rows)
        anchor_tensor = torch.stack(anchors).to(start_positions.device)
        valid = (anchor_tensor >= 0) & (start_positions == anchor_tensor)
        context = self.max_model_len
        if len(rows) == 1:
            length = int(input_batch.num_computed_tokens_np[rows[0]]) + 2
            context = next(size for size in (128, 256, 512, 1024, context) if size >= length)

        assert self.drafter is not None
        draft_hidden, draft_logits = self.drafter.forward(
            batch_rows,
            start_rows,
            start_positions,
            target_row_embeds,
            context,
        )

        sampler: Qwen3TTSTalkerSampler | None = getattr(model, "_talker_sampler", None)
        if sampler is None:
            raise RuntimeError("Qwen3-TTS INT8 drafting requires Qwen3TTSTalkerSampler registration")
        effective_req_states = req_states or getattr(sampler.base_sampler, "req_states", None)
        prompt_lens = (
            effective_req_states.prompt_len.gpu.index_select(0, slot_rows)
            if effective_req_states is not None
            else torch.zeros_like(start_positions)
        )
        num_output_0 = (start_positions + 1) - prompt_lens
        gated_draft_logits = self._apply_logit_gates(model, draft_logits, req_ids, num_output_0)
        draft_sub_batch = _subset_single_logit_batch(
            input_batch,
            rows_np,
            batch_rows,
            start_rows,
            start_positions + 1,
        )
        draft_cb0 = sampler.sample_subset_cb0(gated_draft_logits, draft_sub_batch).reshape(-1)

        u0, u1, after_1 = self._preview_mtp_uniforms(mtp_state, req_ids, req_indices, embeds.device)
        draft_frame_embeds, draft_codes = self._run_mtp_with_uniforms(
            mtp_state,
            req_indices,
            req_ids,
            draft_cb0,
            draft_hidden,
            u0,
            mtp_batch_descriptor_dispatcher,
        )
        draft_input_embeds = (
            draft_frame_embeds.reshape(len(rows), -1) + step_1_tensor.to(draft_frame_embeds.dtype)
        ).to(embeds.dtype)
        embeds.index_copy_(0, draft_rows, draft_input_embeds)
        input_ids.index_copy_(0, draft_rows, draft_cb0.to(input_ids.dtype))

        self.batch = Qwen3TTSDraftBatch(
            req_ids=req_ids,
            req_indices=req_indices,
            batch_rows_np=rows_np,
            batch_rows=batch_rows,
            start_rows=start_rows,
            draft_rows=draft_rows,
            start_positions=start_positions,
            draft_codes=draft_codes,
            valid=valid,
            uniforms_0=u0,
            uniforms_1=u1,
            rng_offsets_after_1=after_1,
            base_text_offsets=base_offsets,
        )
        return set(rows)

    def sample_step(
        self,
        sampler: Qwen3TTSTalkerSampler,
        state: OmniModelState,
        hidden_states: torch.Tensor,
        input_batch: InputBatch,
        req_states: RequestState,
        grammar_output: GrammarOutput | None,
        standard_sample: StandardSample,
    ) -> OmniSamplingOutput:
        """Verify all 16 drafted codebooks against the BF16 target Talker and sample bonus frames."""
        del standard_sample
        if grammar_output is not None:
            raise ValueError("Qwen3-TTS INT8 speculation does not support grammar sampling")
        batch = self.batch
        self.batch = None
        dispatcher = self._mtp_dispatcher
        model = state.model
        assert isinstance(model, Qwen3TTSTalkerForConditionalGeneration)
        mtp_state = state._mtp_state

        first_batch = first_logit_batch(input_batch)
        first_hidden = hidden_states.index_select(0, first_batch.logits_indices)
        first_raw_logits = model.logits_processor(model.lm_head, first_hidden)
        assert first_raw_logits is not None
        first_slots = first_batch.idx_mapping[: first_batch.num_reqs]
        first_positions = first_batch.positions.index_select(0, first_batch.logits_indices)
        first_num_out = (first_positions + 1) - req_states.prompt_len.gpu.index_select(0, first_slots)
        first_logits = self._apply_logit_gates(model, first_raw_logits, list(first_batch.req_ids), first_num_out)
        first_out = sampler.sample_subset_cb0_output(first_logits, first_batch)
        first_tokens = first_out.sampled_token_ids.reshape(input_batch.num_reqs, 1)

        counts = torch.ones(input_batch.num_reqs, dtype=torch.int32, device=hidden_states.device)
        if batch is None:
            count, rejected = get_num_sampled_and_rejected(
                counts,
                input_batch.seq_lens,
                input_batch.cu_num_logits,
                input_batch.idx_mapping,
                req_states.prefill_len.gpu,
            )
            out = SamplerOutput(
                sampled_token_ids=first_tokens,
                logprobs_tensors=first_out.logprobs_tensors,
                num_nans=first_out.num_nans,
                num_sampled=count,
                num_rejected=rejected,
                sampling_mask_tensors=first_out.sampling_mask_tensors,
            )
            return OmniSamplingOutput(out, count, rejected)

        spec_cb0 = first_tokens.index_select(0, batch.batch_rows).reshape(-1)
        spec_hidden_0 = hidden_states.index_select(0, batch.start_rows)
        frame_embeds_0, codes_0 = self._run_mtp_with_uniforms(
            mtp_state,
            batch.req_indices,
            batch.req_ids,
            spec_cb0,
            spec_hidden_0,
            batch.uniforms_0,
            dispatcher,
        )
        input_valid = model.mtp_frame_valid(input_batch.input_ids.index_select(0, batch.start_rows))
        valid_0 = model.mtp_frame_valid(spec_cb0) & input_valid
        accepted = batch.valid & valid_0 & (codes_0 == batch.draft_codes).all(dim=1)
        accepted_list = accepted.tolist()

        tokens_2col = first_tokens.new_full((input_batch.num_reqs, 2), -1)
        tokens_2col[:, :1] = first_tokens

        final_frame_embeds = frame_embeds_0.reshape(len(batch.req_ids), -1).clone()
        codes_1: torch.Tensor | None = None
        valid_1: torch.Tensor | None = None
        accepted_indices: torch.Tensor | None = None

        if any(accepted_list):
            acc_local = [idx for idx, ok in enumerate(accepted_list) if ok]
            acc_local_t = torch.tensor(acc_local, dtype=torch.long, device=hidden_states.device)
            accepted_indices = acc_local_t
            acc_batch_rows_np = batch.batch_rows_np[acc_local]
            acc_batch_rows = batch.batch_rows.index_select(0, acc_local_t)
            acc_draft_rows = batch.draft_rows.index_select(0, acc_local_t)
            acc_req_ids = [batch.req_ids[idx] for idx in acc_local]
            acc_positions = batch.start_positions.index_select(0, acc_local_t) + 1
            acc_slots = input_batch.idx_mapping.index_select(0, acc_batch_rows)
            acc_num_out = (acc_positions + 1) - req_states.prompt_len.gpu.index_select(0, acc_slots)

            bonus_hidden = hidden_states.index_select(0, acc_draft_rows)
            bonus_raw_logits = model.logits_processor(model.lm_head, bonus_hidden)
            assert bonus_raw_logits is not None
            bonus_logits = self._apply_logit_gates(model, bonus_raw_logits, acc_req_ids, acc_num_out)
            bonus_sub_batch = _subset_single_logit_batch(
                input_batch,
                acc_batch_rows_np,
                acc_batch_rows,
                acc_draft_rows,
                acc_positions + 1,
            )
            acc_first_cb0 = spec_cb0.index_select(0, acc_local_t)
            bonus_cb0 = sampler.sample_subset_cb0(
                bonus_logits,
                bonus_sub_batch,
                extra_penalty_tokens=acc_first_cb0,
            ).reshape(-1)
            tokens_2col[acc_batch_rows, 1] = bonus_cb0.to(tokens_2col.dtype)

            bonus_cb0_full = spec_cb0.clone()
            bonus_cb0_full.index_copy_(0, acc_local_t, bonus_cb0.to(bonus_cb0_full.dtype))
            bonus_hidden_full = spec_hidden_0.clone()
            bonus_hidden_full.index_copy_(0, acc_local_t, bonus_hidden.to(bonus_hidden_full.dtype))
            frame_embeds_1_full, codes_1_full = self._run_mtp_with_uniforms(
                mtp_state,
                batch.req_indices,
                batch.req_ids,
                bonus_cb0_full,
                bonus_hidden_full,
                batch.uniforms_1,
                dispatcher,
            )
            frame_embeds_1 = frame_embeds_1_full.index_select(0, acc_local_t)
            codes_1 = codes_1_full.index_select(0, acc_local_t)
            valid_1 = model.mtp_frame_valid(bonus_cb0)
            final_frame_embeds.index_copy_(
                0,
                acc_local_t,
                frame_embeds_1.reshape(len(acc_local), -1).to(final_frame_embeds.dtype),
            )

        all_buffers = state.intermediate_buffer.buffers
        histories = mtp_state._talker_inputs
        for local_idx, ok in enumerate(accepted_list):
            req_id = batch.req_ids[local_idx]
            req_idx = batch.req_indices[local_idx]
            buf = all_buffers[req_idx]
            if not ok:
                off_1 = batch.rng_offsets_after_1[local_idx]
                gen = mtp_state._mtp_generators.get(req_id)
                if off_1 is not None and gen is not None:
                    self._restore_generator(gen, off_1)
                history = histories.get(req_id)
                if history is not None and history.length > 0:
                    history.length -= 1
            _commit_text_steps(buf, batch.base_text_offsets[local_idx], 2 if ok else 1)

        counts.index_copy_(0, batch.batch_rows, accepted.to(counts.dtype) + 1)
        count, rejected = get_num_sampled_and_rejected(
            counts,
            input_batch.seq_lens,
            input_batch.cu_num_logits,
            input_batch.idx_mapping,
            req_states.prefill_len.gpu,
        )
        self._verified_step = _VerifiedStep(
            input_batch=input_batch,
            spec_batch_rows_np=batch.batch_rows_np,
            req_indices=batch.req_indices,
            req_ids=batch.req_ids,
            start_rows=batch.start_rows,
            draft_rows=batch.draft_rows,
            accepted=accepted,
            codes_0=codes_0,
            valid_0=valid_0,
            codes_1=codes_1,
            valid_1=valid_1,
            accepted_batch_indices=accepted_indices,
            final_frame_embeds=final_frame_embeds,
        )
        out = SamplerOutput(
            sampled_token_ids=tokens_2col,
            logprobs_tensors=first_out.logprobs_tensors,
            num_nans=first_out.num_nans,
            num_sampled=count,
            num_rejected=rejected,
            sampling_mask_tensors=first_out.sampling_mask_tensors,
        )
        return OmniSamplingOutput(out, count, rejected)

    def consume_post_sample(
        self,
        mtp_state: MTPState,
        input_batch: InputBatch,
        multimodal_outputs: dict[str, object],
    ) -> set[int]:
        """Write verified speculative frames into ``multimodal_outputs`` and ``mtp_state.embeds``."""
        step = self._verified_step
        self._verified_step = None
        if step is None or step.input_batch is not input_batch:
            return set()

        codes_dict = multimodal_outputs.get("codes")
        meta_dict = multimodal_outputs.get("meta")
        codes_out = codes_dict.get("audio") if isinstance(codes_dict, dict) else None
        valid_out = meta_dict.get("codec_frame_valid") if isinstance(meta_dict, dict) else None
        if not isinstance(codes_out, torch.Tensor) or not isinstance(valid_out, torch.Tensor):
            raise RuntimeError("Qwen3-TTS INT8 speculation requires retained codes.audio and codec_frame_valid")
        assert mtp_state.embeds is not None

        slot_rows = torch.tensor(step.req_indices, dtype=torch.long, device=codes_out.device)
        codes_out.index_copy_(0, step.start_rows, step.codes_0.to(codes_out.dtype))
        valid_out.index_copy_(0, step.start_rows, step.valid_0.to(valid_out.dtype))
        acc_draft_rows: torch.Tensor | None = None
        if step.accepted_batch_indices is not None and step.codes_1 is not None and step.valid_1 is not None:
            acc_draft_rows = step.draft_rows.index_select(0, step.accepted_batch_indices)
            codes_out.index_copy_(0, acc_draft_rows, step.codes_1.to(codes_out.dtype))
            valid_out.index_copy_(0, acc_draft_rows, step.valid_1.to(valid_out.dtype))

        first_audio = meta_dict.get("first_audio") if isinstance(meta_dict, dict) else None
        if isinstance(first_audio, torch.Tensor):
            scheduled = torch.tensor(
                [int(req_id in mtp_state.first_audio_requests) for req_id in step.req_ids],
                dtype=torch.long,
                device=codes_out.device,
            )
            if mtp_state._first_audio_valid is None:
                scheduled.zero_()
            else:
                scheduled = scheduled * mtp_state._first_audio_valid.index_select(0, slot_rows).to(scheduled.dtype)
            first_audio.index_copy_(0, step.start_rows, scheduled.to(first_audio.dtype))
            if acc_draft_rows is not None and step.accepted_batch_indices is not None:
                acc_sched = scheduled.index_select(0, step.accepted_batch_indices)
                first_audio.index_copy_(0, acc_draft_rows, acc_sched.to(first_audio.dtype))

        mtp_state.embeds.index_copy_(0, slot_rows, step.final_frame_embeds.to(mtp_state.embeds.dtype))
        settled_check = getattr(mtp_state.owner.model, "eager_decode_settled", None)
        all_buffers = mtp_state.owner.intermediate_buffer.buffers
        for req_idx, req_id in zip(step.req_indices, step.req_ids, strict=True):
            mtp_state.ready[req_idx] = req_id
            if callable(settled_check) and settled_check(all_buffers[req_idx]):
                mtp_state.mark_settled(req_idx, req_id)
        return {int(r) for r in step.spec_batch_rows_np.tolist()}

    def reserve_audio_drafts(
        self,
        state: OmniModelState,
        input_batch: InputBatch,
        num_sampled: torch.Tensor,
        width: int,
    ) -> tuple[torch.Tensor, int] | None:
        """Reserve next-step draft placeholders for active seeded Qwen3-TTS requests."""
        model = state.model
        assert isinstance(model, Qwen3TTSTalkerForConditionalGeneration)
        for req_id in input_batch.req_ids[: input_batch.num_reqs]:
            self.pending.pop(req_id, None)
        if width <= 0 or any(is_warmup_request(r) for r in input_batch.req_ids[: input_batch.num_reqs]):
            return None

        sampler: Qwen3TTSTalkerSampler | None = getattr(model, "_talker_sampler", None)
        req_states: RequestState | None = getattr(getattr(sampler, "base_sampler", None), "req_states", None)
        mtp_state = state._mtp_state
        rows: list[int] = []
        req_ids: list[str] = []
        limits: list[int] = []
        for i in range(input_batch.num_reqs):
            req_id = input_batch.req_ids[i]
            req_idx = int(input_batch.idx_mapping_np[i])
            buf = state.intermediate_buffer.buffers[req_idx]
            if (
                not buf
                or buf.get("req_id") != req_id
                or mtp_state.ready.get(req_idx) != req_id
                or not self._is_seeded_request(state, req_id, req_idx)
                or not text_input_is_complete(buf)
            ):
                continue
            sp = buf.get("sampling_params")
            max_tok = getattr(sp, "max_tokens", None)
            prompt_len = int(req_states.prompt_len.np[req_idx]) if req_states is not None else 0
            if prompt_len <= 0:
                prompt_len = int(input_batch.prefill_len_np[i])
            limit = self.max_model_len if max_tok is None else min(self.max_model_len, prompt_len + int(max_tok))
            rows.append(i)
            req_ids.append(req_id)
            limits.append(limit)

        if not rows:
            return None

        idx = async_tensor_h2d(rows, dtype=torch.long, device=num_sampled.device)
        first_logits = input_batch.logits_indices[input_batch.cu_num_logits[:-1].long()]
        anchor = input_batch.positions[first_logits[idx]] + num_sampled[idx]
        ceiling = async_tensor_h2d(limits, dtype=anchor.dtype, device=anchor.device)
        slot_idx = input_batch.idx_mapping.index_select(0, idx)
        last_tokens = getattr(req_states, "last_sampled_tokens", None)
        not_eos = (
            model.mtp_frame_valid(last_tokens.index_select(0, slot_idx).reshape(-1))
            if isinstance(last_tokens, torch.Tensor)
            else torch.ones_like(anchor, dtype=torch.bool)
        )
        stable = (num_sampled[idx] > 0) & not_eos & (anchor + 2 < ceiling)
        for i, req_id, pos in zip(rows, req_ids, torch.where(stable, anchor, -1).unbind(), strict=True):
            self.pending[req_id] = (int(input_batch.idx_mapping_np[i]), pos)
        return idx, int(model.talker_config.codec_pad_id)
