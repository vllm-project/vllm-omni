# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Forced-rejection, mixed-batch, and contract tests for Qwen3-Omni Talker speculation."""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import torch
import torch.nn as nn
from vllm.config import CacheConfig, SchedulerConfig, VllmConfig
from vllm.sampling_params import SamplingParams
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup
from vllm.v1.outputs import DraftTokenIds, ModelRunnerOutput
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager
from vllm.v1.worker.gpu.sample.sampler import Sampler
from vllm.v1.worker.gpu.spec_decode.speculator_config import register_speculative_method
from vllm.v1.worker.gpu.spec_decode.utils import DraftTokensHandler

from vllm_omni.config.stage_config import (
    _apply_platform_overrides,
    load_deploy_config,
    merge_pipeline_deploy,
    resolve_stage_speculative_request_validators,
)
from vllm_omni.core.sched.omni_ar_scheduler import OmniARScheduler
from vllm_omni.model_executor.models.qwen3_omni.pipeline import (
    QWEN3_OMNI_PIPELINE,
    validate_qwen3_omni_speculative_stages,
)
from vllm_omni.model_executor.models.qwen3_omni.talker_spec_adapter import (
    NgramFrameProposer,
    Qwen3OmniTalkerSpecAdapter,
    TalkerFrameProposer,
    embed_complete_frames,
    validate_talker_spec_request,
    validate_talker_spec_stage_config,
)
from vllm_omni.model_executor.models.qwen3_omni.talker_spec_config import (
    QWEN3_OMNI_TALKER_SPEC_METHOD,
    Qwen3OmniTalkerSpeculatorConfig,
)
from vllm_omni.model_executor.models.qwen3_omni.talker_spec_decode import Qwen3OmniTalkerSpeculator
from vllm_omni.model_executor.models.qwen3_omni.talker_spec_model_state import (
    Qwen3OmniTalkerSpecModelState,
    Qwen3OmniTalkerSpecSampler,
)
from vllm_omni.model_executor.stage_input_processors.qwen3_omni import talker2code2wav_full_payload
from vllm_omni.worker.model_states.intermediate_buffer import OmniIntermediateBuffer
from vllm_omni.worker.model_states.mtp_model_state import MTPState
from vllm_omni.worker.omni_ar_model_runner import DraftInputs, OmniARModelRunner

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_H = 16
_Q = 4
_CODEC_VOCAB = 16
_CODEC_EOS_ID = 2150
_TOTAL_VOCAB = 2160


@dataclass
class _FakeTalkerConfig:
    codec_eos_token_id: int = _CODEC_EOS_ID


@dataclass
class _FakeSpecConfig:
    method: str | None = QWEN3_OMNI_TALKER_SPEC_METHOD
    custom_method: str | None = None
    num_speculative_tokens: int = 3
    prompt_lookup_min: int | None = 1
    prompt_lookup_max: int | None = 3
    target_model_config: object = None
    target_parallel_config: object = None
    draft_model_config: object = None
    draft_parallel_config: object = None
    speculator_config: object = None
    adaptive_verification_config: object = None
    max_speculative_tokens: int | None = None
    prefill_context_kv_only: bool = False
    prefill_skip_draft_verification: bool = False
    num_speculative_tokens_per_batch_size: list[tuple[int, int, int]] | None = None
    max_num_new_slots_for_drafting: int = 0
    enforce_eager: bool = False
    disable_padded_drafter_batch: bool = False

    def uses_dynamic_speculative_decoding(self) -> bool:
        return False


def _default_subtalker_sampling_params() -> dict[str, object]:
    return {"do_sample": False}


@dataclass
class _FakeModelConfig:
    async_chunk: bool = False
    session_mode: str = "turn"
    recompute_preemption: str = "fail"
    max_model_len: int = 64
    subtalker_sampling_params: dict[str, object] | None = field(default_factory=_default_subtalker_sampling_params)
    stage_connector_config: dict[str, object] | None = None


@dataclass
class _FakeSchedulerConfig:
    async_scheduling: bool = False
    max_num_seqs: int = 8


@dataclass
class _FakeCacheConfig:
    enable_prefix_caching: bool = False


@dataclass
class _FakeParallelConfig:
    tensor_parallel_size: int = 1
    pipeline_parallel_size: int = 1
    data_parallel_size: int = 1


@dataclass
class _FakeVllmConfig:
    model_config: _FakeModelConfig = field(default_factory=_FakeModelConfig)
    scheduler_config: _FakeSchedulerConfig = field(default_factory=_FakeSchedulerConfig)
    cache_config: _FakeCacheConfig = field(default_factory=_FakeCacheConfig)
    parallel_config: _FakeParallelConfig = field(default_factory=_FakeParallelConfig)
    speculative_config: _FakeSpecConfig | None = field(default_factory=_FakeSpecConfig)
    compilation_config: object = None


@dataclass
class _FakeNewRequestData:
    req_id: str
    prompt_token_ids: list[int]
    sampling_params: SamplingParams
    resumable: bool = False
    additional_information: dict[str, object] | None = None


@dataclass
class _FakeTensorField:
    gpu: torch.Tensor
    np: np.ndarray


@dataclass
class _FakeRequestState:
    prompt_len: _FakeTensorField
    prefill_len: _FakeTensorField
    num_computed_tokens_np: np.ndarray
    draft_tokens: torch.Tensor


@dataclass
class _FakeInputBatch:
    req_ids: list[str]
    num_reqs: int
    num_tokens: int
    idx_mapping: torch.Tensor
    idx_mapping_np: np.ndarray
    query_start_loc: torch.Tensor
    query_start_loc_np: np.ndarray
    num_scheduled_tokens: np.ndarray
    num_computed_tokens_np: np.ndarray
    prefill_len_np: np.ndarray
    positions: torch.Tensor
    input_ids: torch.Tensor
    seq_lens: torch.Tensor
    logits_indices: torch.Tensor
    cu_num_logits: torch.Tensor
    cu_num_logits_np: np.ndarray
    num_draft_tokens: int
    num_draft_tokens_per_req: np.ndarray | None
    has_structured_output_reqs: bool = False


@dataclass
class _FakeStageDescriptor:
    stage_id: int
    model_stage: str
    yaml_engine_args: dict[str, object]


@dataclass
class _FakeCoreRequest:
    request_id: str
    output_token_ids: list[int]


class _SyntheticCodePredictor(nn.Module):
    """Deterministic greedy residual codebook predictor sensitive to both CB0 and hidden state."""

    def __init__(self, *, seed: int = 17) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.codec_embedding = nn.ModuleList([nn.Embedding(_CODEC_VOCAB, _H) for _ in range(_Q - 1)])
        for emb in self.codec_embedding:
            emb.weight.data.normal_(0.0, 0.5, generator=gen)
        self._codec_embeds_list = list(self.codec_embedding)
        self.small_to_mtp_projection = nn.Identity()
        self._model_dtype = torch.float32
        self._do_sample = False
        self.register_buffer("w_hidden", torch.randn(_Q - 1, _H, _CODEC_VOCAB, generator=gen) * 0.7)
        self.register_buffer("w_acc", torch.randn(_Q - 1, _H, _CODEC_VOCAB, generator=gen) * 0.7)

    def forward(
        self,
        layer0_code: torch.Tensor,
        layer0_embed: torch.Tensor,
        last_talker_hidden: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = int(layer0_code.shape[0])
        proj_buf = torch.zeros((bsz, _Q + 1, _H), dtype=torch.float32, device=layer0_code.device)
        all_codes = torch.zeros((bsz, _Q, 1), dtype=torch.int64, device=layer0_code.device)
        all_codes[:, 0, 0] = layer0_code.reshape(bsz)
        h = last_talker_hidden.reshape(bsz, _H).to(torch.float32)
        e0 = self.small_to_mtp_projection(layer0_embed.reshape(bsz, _H).to(torch.float32))
        proj_buf[:, 0, :] = h
        proj_buf[:, 1, :] = e0
        acc = e0
        for q in range(1, _Q):
            logits = h @ self.w_hidden[q - 1] + acc @ self.w_acc[q - 1]
            code = logits.argmax(dim=-1)
            all_codes[:, q, 0] = code
            eq = self.small_to_mtp_projection(self._codec_embeds_list[q - 1](code).to(torch.float32))
            proj_buf[:, q + 1, :] = eq
            acc = acc + eq
        return all_codes, proj_buf


class _SyntheticTalkerInner(nn.Module):
    """Stateful causal-KV Talker backbone with sensitive hidden-state & codebook dynamics."""

    num_code_groups = _Q

    def __init__(self, *, seed: int = 11) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.codec_embedding = nn.Embedding(_TOTAL_VOCAB, _H)
        self.codec_embedding.weight.data.normal_(0.0, 0.5, generator=gen)
        self.code_predictor = _SyntheticCodePredictor(seed=seed + 100)
        self.register_buffer("w_q", torch.randn(_H, _H, generator=gen) * 0.35)
        self.register_buffer("w_k", torch.randn(_H, _H, generator=gen) * 0.35)
        self.register_buffer("w_v", torch.randn(_H, _H, generator=gen) * 0.35)
        self.register_buffer("w_o", torch.randn(_H, _H, generator=gen) * 0.35)
        self.register_buffer("codec_head_w", torch.randn(_H, _TOTAL_VOCAB, generator=gen) * 0.6)
        self.kv_k: dict[int, dict[int, torch.Tensor]] = {}
        self.kv_v: dict[int, dict[int, torch.Tensor]] = {}
        self.forced_eos_at: set[tuple[int, int]] = set()
        self.forced_cb0_by_pos: dict[tuple[int, int], int] = {}
        self._last_step_slot_pos: list[tuple[int, int]] = []

    def clone_weights_only(self) -> _SyntheticTalkerInner:
        copy = _SyntheticTalkerInner()
        copy.load_state_dict(self.state_dict())
        copy.forced_eos_at = set(self.forced_eos_at)
        copy.forced_cb0_by_pos = dict(self.forced_cb0_by_pos)
        return copy

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.codec_embedding(input_ids.clamp(0, _TOTAL_VOCAB - 1))

    def code_predictor_forward(
        self,
        input_ids: torch.Tensor,
        inputs_embeds: torch.Tensor,
        *,
        last_talker_hidden: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert last_talker_hidden is not None
        codes, proj_buf = self.code_predictor(input_ids[:, 0], inputs_embeds, last_talker_hidden)
        summed = proj_buf[:, 1:, :].sum(dim=1, keepdim=True)
        return codes, summed

    def forward_with_kv(self, embeds: torch.Tensor, input_batch: _FakeInputBatch) -> torch.Tensor:
        out_rows: list[torch.Tensor] = []
        slot_pos: list[tuple[int, int]] = []
        scale = float(_H) ** -0.5
        for i in range(input_batch.num_reqs):
            slot = int(input_batch.idx_mapping_np[i])
            start = int(input_batch.query_start_loc_np[i])
            n_tok = int(input_batch.num_scheduled_tokens[i])
            k_cache = self.kv_k.setdefault(slot, {})
            v_cache = self.kv_v.setdefault(slot, {})
            for offset in range(n_tok):
                x = embeds[start + offset]
                pos = int(input_batch.positions[start + offset].item())
                k_cache[pos] = x @ self.w_k
                v_cache[pos] = x @ self.w_v
                q = x @ self.w_q
                keys = torch.stack([k_cache[p] for p in range(pos + 1)], dim=0)
                vals = torch.stack([v_cache[p] for p in range(pos + 1)], dim=0)
                attn = torch.softmax((keys @ q) * scale, dim=0)
                ctx = attn @ vals
                h = torch.tanh(ctx @ self.w_o + x)
                out_rows.append(h)
                slot_pos.append((slot, pos))
        self._last_step_slot_pos = slot_pos
        return torch.stack(out_rows, dim=0)

    def rewind_kv(self, slot: int, keep_len: int) -> None:
        k_cache = self.kv_k.get(slot)
        v_cache = self.kv_v.get(slot)
        if k_cache is not None:
            for p in [pos for pos in k_cache if pos >= keep_len]:
                del k_cache[p]
        if v_cache is not None:
            for p in [pos for pos in v_cache if pos >= keep_len]:
                del v_cache[p]

    def clear_slot_kv(self, slot: int) -> None:
        self.kv_k.pop(slot, None)
        self.kv_v.pop(slot, None)


class _SyntheticQwen3Model(nn.Module):
    """Outer model matching Qwen3OmniMoeForConditionalGeneration Talker contracts."""

    def __init__(self, inner: _SyntheticTalkerInner | None = None) -> None:
        super().__init__()
        self.model_stage = "talker"
        self.talker = inner if inner is not None else _SyntheticTalkerInner()
        self.talker_config = _FakeTalkerConfig()
        self._codec_codebook_size = _CODEC_VOCAB
        self.tts_pad_embed = torch.linspace(-0.3, 0.3, _H, dtype=torch.float32).unsqueeze(0)
        suppressed = torch.zeros(_TOTAL_VOCAB, dtype=torch.bool)
        suppressed[_CODEC_VOCAB:] = True
        self.suppressed_tokens = suppressed
        self.has_preprocess = True
        self.has_postprocess = True
        self.have_multimodal_outputs = True
        self.has_talker_mtp = True
        self.mtp_output_key = ("codes", "audio")
        self.eager_frames_active = False
        self.gpu_resident_buffer_keys: set[tuple[str, str]] = set()
        self._active_logits_slot_pos: list[tuple[int, int]] = []

    def clone_fresh(self) -> _SyntheticQwen3Model:
        return _SyntheticQwen3Model(self.talker.clone_weights_only())

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.talker.embed_input_ids(input_ids)

    def mtp_frame_valid(self, layer0: torch.Tensor) -> torch.Tensor:
        return (layer0 >= 0) & (layer0 < self._codec_codebook_size)

    def talker_mtp(self, *args: object, **kwargs: object) -> None:
        _ = (args, kwargs)
        raise AssertionError("talker_mtp must not be invoked on the Talker speculative path")

    def talker_preprocess_prefill(
        self,
        input_ids: torch.Tensor,
        input_embeds: torch.Tensor,
        payload: dict[str, object],
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, object]]:
        _ = input_embeds
        meta = payload.get("meta")
        start = int(meta.get("num_processed_tokens", 0)) if isinstance(meta, dict) else 0
        end = start + int(input_ids.shape[0])
        prefill_embeds = payload["prefill_embeds"]
        trailing = payload["trailing_text_full"]
        assert isinstance(prefill_embeds, torch.Tensor)
        assert isinstance(trailing, torch.Tensor)
        updates: dict[str, object] = {
            "hidden_states": {"trailing_text": trailing.clone()},
            "embed": {"tts_pad_projected": self.tts_pad_embed.clone()},
            "meta": {"prefill_consumed_text_tokens": 1},
        }
        return input_ids, prefill_embeds[start:end].clone(), updates

    def forward_batch(self, embeds: torch.Tensor, input_batch: _FakeInputBatch) -> torch.Tensor:
        hidden = self.talker.forward_with_kv(embeds, input_batch)
        logits_idx = input_batch.logits_indices.tolist()
        self._active_logits_slot_pos = [self.talker._last_step_slot_pos[int(i)] for i in logits_idx]
        return hidden

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        logits = hidden_states @ self.talker.codec_head_w
        logits = logits.masked_fill(self.suppressed_tokens.unsqueeze(0), -1e9)
        if len(self._active_logits_slot_pos) == int(logits.shape[0]):
            for row, key in enumerate(self._active_logits_slot_pos):
                if key in self.talker.forced_eos_at:
                    logits[row].fill_(-1e9)
                    logits[row, _CODEC_EOS_ID] = 100.0
                elif key in self.talker.forced_cb0_by_pos:
                    forced_id = self.talker.forced_cb0_by_pos[key]
                    logits[row].fill_(-1e9)
                    logits[row, forced_id] = 100.0
        return logits


class _ScriptedFrameProposer:
    """Deterministic test proposer returning scripted [k, Q] frames per request step."""

    def __init__(self, scripts: dict[str, list[torch.Tensor | None]]) -> None:
        self._scripts = {k: list(v) for k, v in scripts.items()}
        self.observed: dict[str, list[list[int]]] = {}

    def observe_committed(self, req_id: str, valid_frames: torch.Tensor) -> None:
        if valid_frames.ndim != 2 or valid_frames.shape[0] == 0:
            return
        bucket = self.observed.setdefault(req_id, [])
        for row in valid_frames.detach().to("cpu").tolist():
            bucket.append([int(x) for x in row])

    def propose(
        self,
        req_id: str,
        max_drafts: int,
        *,
        last_hidden: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        _ = last_hidden
        queue = self._scripts.get(req_id)
        if not queue:
            return None
        frames = queue.pop(0)
        if frames is None:
            return None
        return frames[:max_drafts].clone()

    def remove_request(self, req_id: str) -> None:
        self._scripts.pop(req_id, None)
        self.observed.pop(req_id, None)

    def reset(self) -> None:
        self._scripts.clear()
        self.observed.clear()


@dataclass
class _RequestFixture:
    req_id: str
    slot: int
    prefill_embeds: torch.Tensor
    trailing_text: torch.Tensor
    max_tokens: int = 32


@dataclass
class _RunTranscript:
    output_token_ids: dict[str, list[int]]
    committed_codes: dict[str, torch.Tensor]
    payload_to_code2wav: dict[str, list[int]]
    text_cursor: dict[str, int]
    num_processed_tokens: dict[str, int]
    last_talker_hidden: dict[str, torch.Tensor]
    last_codec_embed: dict[str, torch.Tensor | None]
    kv_lengths: dict[str, int]
    step_num_sampled: list[list[int]]
    step_num_rejected: list[list[int]]
    step_accepted_total: int


def _make_request_fixture(
    req_id: str,
    slot: int,
    *,
    prompt_len: int,
    trailing_len: int,
    seed: int,
    max_tokens: int = 32,
) -> _RequestFixture:
    gen = torch.Generator().manual_seed(seed)
    return _RequestFixture(
        req_id=req_id,
        slot=slot,
        prefill_embeds=torch.randn(prompt_len, _H, generator=gen) * 0.6,
        trailing_text=torch.randn(trailing_len, _H, generator=gen) * 0.6,
        max_tokens=max_tokens,
    )


def _build_spec_state(
    model: _SyntheticQwen3Model,
    *,
    proposer: TalkerFrameProposer,
    max_num_seqs: int = 8,
    max_model_len: int = 64,
) -> tuple[Qwen3OmniTalkerSpecModelState, Qwen3OmniTalkerSpecSampler, Qwen3OmniTalkerSpeculator]:
    cfg = _FakeVllmConfig(
        model_config=_FakeModelConfig(max_model_len=max_model_len),
        scheduler_config=_FakeSchedulerConfig(max_num_seqs=max_num_seqs),
    )
    state = object.__new__(Qwen3OmniTalkerSpecModelState)
    state.vllm_config = cfg
    state.scheduler_config = cfg.scheduler_config
    state.model = model
    state.device = torch.device("cpu")
    state.dtype = torch.float32
    state.max_num_tokens = 256
    state._static_inputs_embeds = torch.zeros((256, _H), dtype=torch.float32)
    state.intermediate_buffer = OmniIntermediateBuffer(max_num_seqs)
    state._has_mtp = False
    state._embed_dim = _H
    state._mtp_state = MTPState(state)
    state.has_preprocess = True
    state.has_postprocess = True
    state.have_multimodal_outputs = True
    state.preprocess_keeps_mm_inputs = False
    state._preprocess_error = None
    state.adapter = Qwen3OmniTalkerSpecAdapter(
        model,
        device=torch.device("cpu"),
        max_model_len=max_model_len,
        proposer=proposer,
    )
    speculator = Qwen3OmniTalkerSpeculator(cfg, torch.device("cpu"))
    speculator.bind_model_state(state)
    base_sampler = Mock(spec=Sampler)
    sampler, rejection = state.custom_sampler(base_sampler)
    assert rejection is None
    assert isinstance(sampler, Qwen3OmniTalkerSpecSampler)
    return state, sampler, speculator


def _run_ordinary_greedy_baseline(
    model: _SyntheticQwen3Model,
    fixtures: list[_RequestFixture],
    num_decode_frames: dict[str, int],
) -> _RunTranscript:
    """Reference single-token-per-step greedy MRv2 Talker baseline (no speculation)."""
    fresh = model.clone_fresh()
    output_ids: dict[str, list[int]] = {}
    committed: dict[str, torch.Tensor] = {}
    code2wav_flat: dict[str, list[int]] = {}
    cursors: dict[str, int] = {}
    processed: dict[str, int] = {}
    last_hiddens: dict[str, torch.Tensor] = {}
    last_embeds: dict[str, torch.Tensor | None] = {}
    kv_lens: dict[str, int] = {}

    for fx in fixtures:
        slot = fx.slot
        p_len = int(fx.prefill_embeds.shape[0])
        batch = _FakeInputBatch(
            req_ids=[fx.req_id],
            num_reqs=1,
            num_tokens=p_len,
            idx_mapping=torch.tensor([slot], dtype=torch.int32),
            idx_mapping_np=np.array([slot], dtype=np.int64),
            query_start_loc=torch.tensor([0, p_len], dtype=torch.int32),
            query_start_loc_np=np.array([0, p_len], dtype=np.int64),
            num_scheduled_tokens=np.array([p_len], dtype=np.int32),
            num_computed_tokens_np=np.array([0], dtype=np.int64),
            prefill_len_np=np.array([p_len], dtype=np.int64),
            positions=torch.arange(p_len, dtype=torch.int64),
            input_ids=torch.zeros(p_len, dtype=torch.int64),
            seq_lens=torch.tensor([p_len], dtype=torch.int32),
            logits_indices=torch.tensor([p_len - 1], dtype=torch.int64),
            cu_num_logits=torch.tensor([0, 1], dtype=torch.int32),
            cu_num_logits_np=np.array([0, 1], dtype=np.int32),
            num_draft_tokens=0,
            num_draft_tokens_per_req=None,
        )
        hidden = fresh.forward_batch(fx.prefill_embeds.clone(), batch)
        h0 = hidden[-1:].clone()
        cb0 = int(fresh.compute_logits(h0).argmax(dim=-1).item())
        out_tokens = [cb0]
        frame_rows: list[torch.Tensor] = []
        if 0 <= cb0 < _CODEC_VOCAB and cb0 != _CODEC_EOS_ID:
            c0_t = torch.tensor([[cb0]], dtype=torch.long)
            codes, summed = fresh.talker.code_predictor_forward(
                c0_t,
                fresh.talker.embed_input_ids(c0_t[:, 0]),
                last_talker_hidden=h0.unsqueeze(1),
            )
            frame_rows.append(codes[0, :, 0].clone())
            cur_embed: torch.Tensor | None = summed[0, 0].clone()
        else:
            row = torch.zeros(_Q, dtype=torch.long)
            row[0] = cb0
            frame_rows.append(row)
            cur_embed = None

        cur_hidden = h0[0].clone()
        text_cursor = 0
        proc_tokens = 1
        pos = p_len
        target_total = num_decode_frames[fx.req_id]

        while len(out_tokens) < target_total and cur_embed is not None:
            if text_cursor < fx.trailing_text.shape[0]:
                text_step = fx.trailing_text[text_cursor]
            else:
                text_step = fresh.tts_pad_embed.reshape(-1)
            step_embed = (cur_embed + text_step).unsqueeze(0)
            dec_batch = _FakeInputBatch(
                req_ids=[fx.req_id],
                num_reqs=1,
                num_tokens=1,
                idx_mapping=torch.tensor([slot], dtype=torch.int32),
                idx_mapping_np=np.array([slot], dtype=np.int64),
                query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
                query_start_loc_np=np.array([0, 1], dtype=np.int64),
                num_scheduled_tokens=np.array([1], dtype=np.int32),
                num_computed_tokens_np=np.array([pos], dtype=np.int64),
                prefill_len_np=np.array([p_len], dtype=np.int64),
                positions=torch.tensor([pos], dtype=torch.int64),
                input_ids=torch.tensor([out_tokens[-1]], dtype=torch.int64),
                seq_lens=torch.tensor([pos + 1], dtype=torch.int32),
                logits_indices=torch.tensor([0], dtype=torch.int64),
                cu_num_logits=torch.tensor([0, 1], dtype=torch.int32),
                cu_num_logits_np=np.array([0, 1], dtype=np.int32),
                num_draft_tokens=0,
                num_draft_tokens_per_req=None,
            )
            h_dec = fresh.forward_batch(step_embed, dec_batch)
            cb0 = int(fresh.compute_logits(h_dec).argmax(dim=-1).item())
            out_tokens.append(cb0)
            if 0 <= cb0 < _CODEC_VOCAB and cb0 != _CODEC_EOS_ID:
                c_t = torch.tensor([[cb0]], dtype=torch.long)
                codes, summed = fresh.talker.code_predictor_forward(
                    c_t,
                    fresh.talker.embed_input_ids(c_t[:, 0]),
                    last_talker_hidden=h_dec.unsqueeze(1),
                )
                frame_rows.append(codes[0, :, 0].clone())
                cur_embed = summed[0, 0].clone()
            else:
                row = torch.zeros(_Q, dtype=torch.long)
                row[0] = cb0
                frame_rows.append(row)
                cur_embed = None
            cur_hidden = h_dec[0].clone()
            text_cursor += 1
            proc_tokens += 1
            pos += 1

        stacked = torch.stack(frame_rows, dim=0)
        output_ids[fx.req_id] = out_tokens
        committed[fx.req_id] = stacked
        packed = talker2code2wav_full_payload(
            None,
            {"codes.audio": stacked},
            _FakeCoreRequest(fx.req_id, out_tokens),
        )
        code2wav_flat[fx.req_id] = list(packed["codes"]["audio"]) if packed is not None else []
        cursors[fx.req_id] = text_cursor
        processed[fx.req_id] = proc_tokens if text_cursor > 0 else p_len
        last_hiddens[fx.req_id] = cur_hidden
        last_embeds[fx.req_id] = cur_embed
        kv_lens[fx.req_id] = len(fresh.talker.kv_k.get(slot, {}))

    return _RunTranscript(
        output_token_ids=output_ids,
        committed_codes=committed,
        payload_to_code2wav=code2wav_flat,
        text_cursor=cursors,
        num_processed_tokens=processed,
        last_talker_hidden=last_hiddens,
        last_codec_embed=last_embeds,
        kv_lengths=kv_lens,
        step_num_sampled=[],
        step_num_rejected=[],
        step_accepted_total=0,
    )


class _SpecRunnerDriver:
    """Minimal MRv2 step loop exercising real ModelState, Sampler, Speculator, and full-payload bridge."""

    def __init__(
        self,
        model: _SyntheticQwen3Model,
        proposer: TalkerFrameProposer,
        *,
        max_num_seqs: int = 8,
        max_spec_tokens: int = 3,
        max_model_len: int = 64,
    ) -> None:
        self.model = model.clone_fresh()
        self.max_spec_tokens = max_spec_tokens
        self.state, self.sampler, self.speculator = _build_spec_state(
            self.model,
            proposer=proposer,
            max_num_seqs=max_num_seqs,
            max_model_len=max_model_len,
        )
        prompt_len_np: np.ndarray = np.zeros(max_num_seqs, dtype=np.int64)
        prompt_len_field = _FakeTensorField(gpu=torch.zeros(max_num_seqs, dtype=torch.int32), np=prompt_len_np)
        self.req_states = _FakeRequestState(
            prompt_len=prompt_len_field,
            prefill_len=prompt_len_field,
            num_computed_tokens_np=np.zeros(max_num_seqs, dtype=np.int64),
            draft_tokens=torch.full((max_num_seqs, max_spec_tokens), -1, dtype=torch.int32),
        )
        self.slots: dict[str, int] = {}
        self.output_token_ids: dict[str, list[int]] = {}
        self.accumulated_codes: dict[str, list[torch.Tensor]] = {}
        self.pending_cb0_drafts: dict[str, list[int]] = {}
        self.step_num_sampled: list[list[int]] = []
        self.step_num_rejected: list[list[int]] = []
        self.total_accepted = 0
        self.finished: set[str] = set()

    def add_request(self, fx: _RequestFixture) -> None:
        req_data = _FakeNewRequestData(
            req_id=fx.req_id,
            prompt_token_ids=[0] * int(fx.prefill_embeds.shape[0]),
            sampling_params=SamplingParams(temperature=0.0, max_tokens=fx.max_tokens),
        )
        self.state.adapter.register_request(fx.slot, req_data)
        self.state.intermediate_buffer.buffers[fx.slot] = {
            "req_id": fx.req_id,
            "prefill_embeds": fx.prefill_embeds.clone(),
            "trailing_text_full": fx.trailing_text.clone(),
            "meta": {},
        }
        self.state.intermediate_buffer.req_id_to_index[fx.req_id] = fx.slot
        p_len = int(fx.prefill_embeds.shape[0])
        self.req_states.prompt_len.np[fx.slot] = p_len
        self.req_states.prompt_len.gpu[fx.slot] = p_len
        self.req_states.num_computed_tokens_np[fx.slot] = 0
        self.slots[fx.req_id] = fx.slot
        self.output_token_ids[fx.req_id] = []
        self.accumulated_codes[fx.req_id] = []
        self.pending_cb0_drafts[fx.req_id] = []

    def remove_request(self, req_id: str) -> None:
        slot = self.slots.pop(req_id)
        self.state.remove_request(slot)
        self.model.talker.clear_slot_kv(slot)
        self.pending_cb0_drafts.pop(req_id, None)

    def step(self, active_req_ids: list[str], *, propose_width: int | None = None) -> tuple[list[int], list[int]]:
        num_reqs = len(active_req_ids)
        slots = [self.slots[r] for r in active_req_ids]
        starts: list[int] = [0]
        scheduled: list[int] = []
        computed: list[int] = []
        prefill_lens: list[int] = []
        drafts_per_req: list[int] = []
        positions: list[int] = []
        input_ids: list[int] = []
        seq_lens: list[int] = []
        logits_indices: list[int] = []
        cu_logits: list[int] = [0]

        for req_id, slot in zip(active_req_ids, slots, strict=True):
            comp = int(self.req_states.num_computed_tokens_np[slot])
            p_len = int(self.req_states.prompt_len.np[slot])
            computed.append(comp)
            prefill_lens.append(p_len)
            start = starts[-1]
            if comp < p_len:
                n_tok = p_len - comp
                n_draft = 0
                positions.extend(range(comp, comp + n_tok))
                input_ids.extend([0] * n_tok)
                logits_indices.append(start + n_tok - 1)
                cu_logits.append(cu_logits[-1] + 1)
            else:
                drafts = self.pending_cb0_drafts.get(req_id, [])
                n_draft = len(drafts)
                n_tok = 1 + n_draft
                positions.extend(range(comp, comp + n_tok))
                input_ids.append(self.output_token_ids[req_id][-1])
                input_ids.extend(drafts)
                logits_indices.extend(range(start, start + n_tok))
                cu_logits.append(cu_logits[-1] + n_tok)
            scheduled.append(n_tok)
            drafts_per_req.append(n_draft)
            seq_lens.append(comp + n_tok)
            starts.append(start + n_tok)

        total_tokens = starts[-1]
        num_draft_total = sum(drafts_per_req)
        batch = _FakeInputBatch(
            req_ids=list(active_req_ids),
            num_reqs=num_reqs,
            num_tokens=total_tokens,
            idx_mapping=torch.tensor(slots, dtype=torch.int32),
            idx_mapping_np=np.array(slots, dtype=np.int64),
            query_start_loc=torch.tensor(starts, dtype=torch.int32),
            query_start_loc_np=np.array(starts, dtype=np.int64),
            num_scheduled_tokens=np.array(scheduled, dtype=np.int32),
            num_computed_tokens_np=np.array(computed, dtype=np.int64),
            prefill_len_np=np.array(prefill_lens, dtype=np.int64),
            positions=torch.tensor(positions, dtype=torch.int64),
            input_ids=torch.tensor(input_ids, dtype=torch.int64),
            seq_lens=torch.tensor(seq_lens, dtype=torch.int32),
            logits_indices=torch.tensor(logits_indices, dtype=torch.int64),
            cu_num_logits=torch.tensor(cu_logits, dtype=torch.int32),
            cu_num_logits_np=np.array(cu_logits, dtype=np.int32),
            num_draft_tokens=num_draft_total,
            num_draft_tokens_per_req=np.array(drafts_per_req, dtype=np.int32) if num_draft_total > 0 else None,
        )

        model_inputs: dict[str, object] = {
            "input_ids": batch.input_ids,
            "inputs_embeds": self.state._static_inputs_embeds[:total_tokens],
        }
        self.state.run_preprocess(batch, model_inputs, req_states=self.req_states)
        hidden = self.model.forward_batch(self.state._static_inputs_embeds[:total_tokens], batch)
        self.state.run_postprocess(hidden, batch)
        text_hidden, _ = self.state.postprocess_model_output(hidden, batch, self.req_states)
        sampling_output = self.sampler.sample_step(text_hidden, batch, self.req_states, None, Mock())
        self.state.post_sample(
            batch,
            text_hidden,
            sampling_output.sampler_output.sampled_token_ids,
            sampling_output.multimodal_outputs,
        )

        sampled_counts = sampling_output.num_sampled.tolist()
        rejected_counts = sampling_output.num_rejected.tolist()
        self.step_num_sampled.append([int(x) for x in sampled_counts])
        self.step_num_rejected.append([int(x) for x in rejected_counts])

        assert sampling_output.finalize_multimodal is not None
        assert sampling_output.multimodal_outputs is not None
        snapshot = sampling_output.finalize_multimodal(sampling_output.multimodal_outputs, sampled_counts)

        sampled_matrix = sampling_output.sampler_output.sampled_token_ids.tolist()
        for i, (req_id, slot) in enumerate(zip(active_req_ids, slots, strict=True)):
            n_keep = int(sampled_counts[i])
            n_rej = int(rejected_counts[i])
            new_computed = computed[i] + scheduled[i] - n_rej
            self.req_states.num_computed_tokens_np[slot] = new_computed
            self.model.talker.rewind_kv(slot, new_computed)
            if drafts_per_req[i] > 0:
                self.total_accepted += max(0, n_keep - 1)
            tokens = [int(t) for t in sampled_matrix[i][:n_keep]]
            self.output_token_ids[req_id].extend(tokens)
            entry = snapshot.inter_stage[i]
            if entry is not None:
                self.accumulated_codes[req_id].append(entry["codes.audio"])
            if _CODEC_EOS_ID in tokens:
                self.finished.add(req_id)

        width = self.max_spec_tokens if propose_width is None else propose_width
        proposal = self.speculator.reserve_audio_drafts(self.state, batch, sampling_output.num_sampled, width)
        self.req_states.draft_tokens[batch.idx_mapping] = -1
        for req_id in active_req_ids:
            self.pending_cb0_drafts[req_id] = []
        if proposal is not None and width > 0:
            rows_t, cb0_t = proposal
            active_w = min(int(cb0_t.shape[1]), width)
            if active_w > 0:
                self.req_states.draft_tokens[batch.idx_mapping[rows_t], :active_w] = cb0_t[:, :active_w]
            for row_idx, cb0_row in zip(rows_t.tolist(), cb0_t.tolist(), strict=True):
                req_id = active_req_ids[int(row_idx)]
                self.pending_cb0_drafts[req_id] = [int(tid) for tid in cb0_row if int(tid) >= 0]

        return [int(x) for x in sampled_counts], [int(x) for x in rejected_counts]

    def transcript(self, req_ids: list[str]) -> _RunTranscript:
        committed: dict[str, torch.Tensor] = {}
        code2wav_flat: dict[str, list[int]] = {}
        cursors: dict[str, int] = {}
        processed: dict[str, int] = {}
        last_hiddens: dict[str, torch.Tensor] = {}
        last_embeds: dict[str, torch.Tensor | None] = {}
        kv_lens: dict[str, int] = {}
        for req_id in req_ids:
            chunks = self.accumulated_codes[req_id]
            stacked = torch.cat(chunks, dim=0) if chunks else torch.empty((0, _Q), dtype=torch.long)
            committed[req_id] = stacked
            packed = talker2code2wav_full_payload(
                None,
                {"codes.audio": stacked},
                _FakeCoreRequest(req_id, self.output_token_ids[req_id]),
            )
            code2wav_flat[req_id] = list(packed["codes"]["audio"]) if packed is not None else []
            req_state = self.state.adapter.requests[req_id]
            cursors[req_id] = req_state.text_cursor
            processed[req_id] = req_state.num_processed_tokens
            assert req_state.last_talker_hidden is not None
            last_hiddens[req_id] = req_state.last_talker_hidden.clone()
            last_embeds[req_id] = None if req_state.last_codec_embed is None else req_state.last_codec_embed.clone()
            kv_lens[req_id] = len(self.model.talker.kv_k.get(req_state.slot, {}))
        return _RunTranscript(
            output_token_ids={r: list(self.output_token_ids[r]) for r in req_ids},
            committed_codes=committed,
            payload_to_code2wav=code2wav_flat,
            text_cursor=cursors,
            num_processed_tokens=processed,
            last_talker_hidden=last_hiddens,
            last_codec_embed=last_embeds,
            kv_lengths=kv_lens,
            step_num_sampled=self.step_num_sampled,
            step_num_rejected=self.step_num_rejected,
            step_accepted_total=self.total_accepted,
        )


def _corrupt_frame(frame: torch.Tensor, *, mismatch_kind: str) -> torch.Tensor:
    corrupted = frame.clone()
    if mismatch_kind == "cb0":
        corrupted[0] = (int(corrupted[0].item()) + 1) % _CODEC_VOCAB
    elif mismatch_kind == "residual_cb":
        corrupted[2] = (int(corrupted[2].item()) + 1) % _CODEC_VOCAB
    else:
        raise ValueError(f"Unknown mismatch_kind={mismatch_kind!r}")
    return corrupted


def _assert_transcripts_match(actual: _RunTranscript, expected: _RunTranscript, req_ids: list[str]) -> None:
    for req_id in req_ids:
        assert actual.output_token_ids[req_id] == expected.output_token_ids[req_id]
        assert torch.equal(actual.committed_codes[req_id], expected.committed_codes[req_id])
        assert actual.payload_to_code2wav[req_id] == expected.payload_to_code2wav[req_id]
        assert actual.text_cursor[req_id] == expected.text_cursor[req_id]
        assert actual.num_processed_tokens[req_id] == expected.num_processed_tokens[req_id]
        assert actual.kv_lengths[req_id] == expected.kv_lengths[req_id]
        torch.testing.assert_close(
            actual.last_talker_hidden[req_id],
            expected.last_talker_hidden[req_id],
            rtol=0.0,
            atol=1e-6,
        )
        if expected.last_codec_embed[req_id] is None:
            assert actual.last_codec_embed[req_id] is None
        else:
            assert actual.last_codec_embed[req_id] is not None
            torch.testing.assert_close(
                actual.last_codec_embed[req_id],
                expected.last_codec_embed[req_id],
                rtol=0.0,
                atol=1e-6,
            )


def test_embed_complete_frames_matches_code_predictor_summed_embeddings():
    model = _SyntheticQwen3Model()
    cb0 = torch.tensor([[3], [7], [11]], dtype=torch.long)
    emb = model.talker.embed_input_ids(cb0[:, 0])
    hidden = torch.randn(3, 1, _H)
    codes, summed = model.talker.code_predictor_forward(cb0, emb, last_talker_hidden=hidden)
    recomputed = embed_complete_frames(model.talker, codes.squeeze(-1))
    assert torch.equal(recomputed, summed.squeeze(1))


def test_t1_forced_full_accept_matches_greedy_baseline():
    model = _SyntheticQwen3Model()
    fx = _make_request_fixture("req_a", slot=1, prompt_len=5, trailing_len=4, seed=101)
    baseline = _run_ordinary_greedy_baseline(model, [fx], {"req_a": 6})
    oracle = baseline.committed_codes["req_a"]

    proposer = _ScriptedFrameProposer({"req_a": [oracle[1:4], None]})
    driver = _SpecRunnerDriver(model, proposer, max_spec_tokens=3)
    driver.add_request(fx)

    assert driver.step(["req_a"]) == ([1], [0])
    assert driver.step(["req_a"]) == ([4], [0])
    assert driver.step(["req_a"]) == ([1], [0])

    actual = driver.transcript(["req_a"])
    _assert_transcripts_match(actual, baseline, ["req_a"])
    assert driver.state.adapter.requests["req_a"].pending_draft is None
    assert proposer.observed["req_a"] == oracle[:6].tolist()


@pytest.mark.parametrize("mismatch_kind", ["cb0", "residual_cb"])
def test_t2_forced_full_reject_matches_greedy_baseline(mismatch_kind: str):
    model = _SyntheticQwen3Model()
    fx = _make_request_fixture("req_a", slot=0, prompt_len=4, trailing_len=3, seed=202)
    oracle = _run_ordinary_greedy_baseline(model, [fx], {"req_a": 5}).committed_codes["req_a"]
    baseline = _run_ordinary_greedy_baseline(model, [fx], {"req_a": 3})

    bad_draft = oracle[1:4].clone()
    bad_draft[0] = _corrupt_frame(bad_draft[0], mismatch_kind=mismatch_kind)
    proposer = _ScriptedFrameProposer({"req_a": [bad_draft, None]})

    driver = _SpecRunnerDriver(model, proposer, max_spec_tokens=3)
    driver.add_request(fx)

    assert driver.step(["req_a"]) == ([1], [0])
    assert driver.step(["req_a"]) == ([1], [3])
    assert driver.state.adapter.requests["req_a"].text_cursor == 1
    assert driver.state.adapter.requests["req_a"].pending_draft is None
    assert driver.step(["req_a"]) == ([1], [0])

    actual = driver.transcript(["req_a"])
    _assert_transcripts_match(actual, baseline, ["req_a"])
    assert proposer.observed["req_a"] == oracle[:3].tolist()


@pytest.mark.parametrize("mismatch_kind", ["cb0", "residual_cb"])
def test_t3_forced_mid_block_reject_matches_greedy_baseline(mismatch_kind: str):
    model = _SyntheticQwen3Model()
    fx = _make_request_fixture("req_b", slot=2, prompt_len=6, trailing_len=3, seed=303)
    baseline = _run_ordinary_greedy_baseline(model, [fx], {"req_b": 4})
    oracle = baseline.committed_codes["req_b"]

    mid_reject_draft = oracle[1:4].clone()
    mid_reject_draft[1] = _corrupt_frame(mid_reject_draft[1], mismatch_kind=mismatch_kind)
    proposer = _ScriptedFrameProposer({"req_b": [mid_reject_draft, None]})

    driver = _SpecRunnerDriver(model, proposer, max_spec_tokens=3)
    driver.add_request(fx)

    assert driver.step(["req_b"]) == ([1], [0])
    assert driver.step(["req_b"]) == ([2], [2])
    assert driver.state.adapter.requests["req_b"].text_cursor == 2
    assert driver.step(["req_b"]) == ([1], [0])

    actual = driver.transcript(["req_b"])
    _assert_transcripts_match(actual, baseline, ["req_b"])
    assert proposer.observed["req_b"] == oracle[:4].tolist()


@pytest.mark.parametrize("mismatch_kind", ["cb0", "residual_cb"])
@pytest.mark.parametrize("followup_drafts", [0, 2])
def test_t4_mixed_batch_full_accept_and_mid_block_reject_plus_one_step(
    mismatch_kind: str,
    followup_drafts: int,
):
    model = _SyntheticQwen3Model()
    fx_a = _make_request_fixture("req_a", slot=2, prompt_len=5, trailing_len=6, seed=401)
    fx_b = _make_request_fixture("req_b", slot=0, prompt_len=4, trailing_len=2, seed=402)
    oracle_full = _run_ordinary_greedy_baseline(model, [fx_a, fx_b], {"req_a": 10, "req_b": 10})
    oracle_a = oracle_full.committed_codes["req_a"]
    oracle_b = oracle_full.committed_codes["req_b"]

    draft_a_step1 = oracle_a[1:4].clone()
    draft_b_step1 = oracle_b[1:4].clone()
    draft_b_step1[1] = _corrupt_frame(draft_b_step1[1], mismatch_kind=mismatch_kind)

    if followup_drafts > 0:
        draft_a_step2 = oracle_a[5 : 5 + followup_drafts].clone()
        draft_b_step2 = oracle_b[3 : 3 + followup_drafts].clone()
        draft_b_step2[0] = _corrupt_frame(draft_b_step2[0], mismatch_kind="cb0")
        expected_len_a = 1 + 4 + (followup_drafts + 1)
        expected_len_b = 1 + 2 + 1
    else:
        draft_a_step2 = None
        draft_b_step2 = None
        expected_len_a = 1 + 4 + 1
        expected_len_b = 1 + 2 + 1

    baseline = _run_ordinary_greedy_baseline(
        model,
        [fx_a, fx_b],
        {"req_a": expected_len_a, "req_b": expected_len_b},
    )

    proposer = _ScriptedFrameProposer(
        {
            "req_a": [draft_a_step1, draft_a_step2, None],
            "req_b": [draft_b_step1, draft_b_step2, None],
        }
    )
    driver = _SpecRunnerDriver(model, proposer, max_spec_tokens=3)
    driver.add_request(fx_a)
    driver.add_request(fx_b)

    assert driver.step(["req_a", "req_b"]) == ([1, 1], [0, 0])
    assert driver.step(["req_a", "req_b"]) == ([4, 2], [0, 2])
    assert driver.state.adapter.requests["req_a"].text_cursor == 4
    assert driver.state.adapter.requests["req_b"].text_cursor == 2

    followup_sampled, followup_rejected = driver.step(["req_a", "req_b"], propose_width=0)
    if followup_drafts > 0:
        assert followup_sampled == [followup_drafts + 1, 1]
        assert followup_rejected == [0, followup_drafts]
    else:
        assert followup_sampled == [1, 1]
        assert followup_rejected == [0, 0]

    actual = driver.transcript(["req_a", "req_b"])
    _assert_transcripts_match(actual, baseline, ["req_a", "req_b"])
    assert proposer.observed["req_a"] == baseline.committed_codes["req_a"].tolist()
    assert proposer.observed["req_b"] == baseline.committed_codes["req_b"].tolist()


def test_t5_mixed_prefill_joining_speculative_decode_batch():
    model = _SyntheticQwen3Model()
    fx_a = _make_request_fixture("req_a", slot=0, prompt_len=4, trailing_len=5, seed=501)
    fx_c = _make_request_fixture("req_c", slot=3, prompt_len=6, trailing_len=3, seed=502)
    baseline = _run_ordinary_greedy_baseline(model, [fx_a, fx_c], {"req_a": 6, "req_c": 2})
    oracle_a = baseline.committed_codes["req_a"]

    proposer = _ScriptedFrameProposer({"req_a": [oracle_a[1:4], None], "req_c": [None, None]})
    driver = _SpecRunnerDriver(model, proposer, max_spec_tokens=3)
    driver.add_request(fx_a)

    assert driver.step(["req_a"]) == ([1], [0])
    driver.add_request(fx_c)
    assert driver.step(["req_a", "req_c"]) == ([4, 1], [0, 0])
    assert driver.state.adapter.requests["req_a"].text_cursor == 4
    assert driver.state.adapter.requests["req_c"].text_cursor == 0

    assert driver.step(["req_a", "req_c"], propose_width=0) == ([1, 1], [0, 0])
    actual = driver.transcript(["req_a", "req_c"])
    _assert_transcripts_match(actual, baseline, ["req_a", "req_c"])


@pytest.mark.parametrize("eos_offset", [0, 1])
def test_t6_eos_inside_candidate_span_stops_cleanly(eos_offset: int):
    model = _SyntheticQwen3Model()
    fx = _make_request_fixture("req_eos", slot=1, prompt_len=4, trailing_len=5, seed=601)
    model.talker.forced_eos_at.add((1, 4 + eos_offset))

    baseline = _run_ordinary_greedy_baseline(model, [fx], {"req_eos": 8})
    oracle = baseline.committed_codes["req_eos"]
    valid_probe = torch.tensor([[5, 1, 2, 3], [6, 2, 3, 4], [7, 3, 4, 5]], dtype=torch.long)
    draft = valid_probe.clone()
    if eos_offset == 1:
        draft[0] = oracle[1]

    proposer = _ScriptedFrameProposer({"req_eos": [draft, None]})
    driver = _SpecRunnerDriver(model, proposer, max_spec_tokens=3)
    driver.add_request(fx)

    assert driver.step(["req_eos"]) == ([1], [0])
    sampled, rejected = driver.step(["req_eos"])
    assert sampled == [eos_offset + 1]
    assert rejected == [3 - eos_offset]
    assert "req_eos" in driver.finished
    assert driver.state.adapter.requests["req_eos"].last_codec_embed is None
    assert driver.state.adapter.requests["req_eos"].pending_draft is None

    actual = driver.transcript(["req_eos"])
    _assert_transcripts_match(actual, baseline, ["req_eos"])
    expected_valid_frames = 1 + eos_offset
    assert len(actual.payload_to_code2wav["req_eos"]) == expected_valid_frames * _Q


def test_t7_ngram_frame_proposer_end_to_end_and_runner_handoff():
    model = _SyntheticQwen3Model()
    model.talker.code_predictor.w_hidden.zero_()
    fx = _make_request_fixture("req_ng", slot=1, prompt_len=4, trailing_len=2, seed=701, max_tokens=16)
    pattern = [2, 5, 2, 5, 2, 5, 2, 5, 2, 5, 2, 5]
    for offset, cb0 in enumerate(pattern):
        model.talker.forced_cb0_by_pos[(1, 3 + offset)] = cb0

    baseline = _run_ordinary_greedy_baseline(model, [fx], {"req_ng": 12})
    proposer = NgramFrameProposer(min_n=1, max_n=2)
    driver = _SpecRunnerDriver(model, proposer, max_spec_tokens=3)
    driver.add_request(fx)

    while len(driver.output_token_ids["req_ng"]) < 12:
        remaining = 12 - len(driver.output_token_ids["req_ng"])
        driver.step(["req_ng"], propose_width=min(3, max(0, remaining - 1)))

    actual = driver.transcript(["req_ng"])
    assert actual.step_accepted_total > 0
    _assert_transcripts_match(actual, baseline, ["req_ng"])
    assert proposer.committed_history("req_ng") == baseline.committed_codes["req_ng"].tolist()

    runner = object.__new__(OmniARModelRunner)
    runner.speculator = driver.speculator
    runner.model_state = driver.state
    runner.req_states = driver.req_states
    runner.draft_tokens_handler = Mock()
    runner.pp_handler = None
    runner._kstep_frames = 0

    probe_batch = _FakeInputBatch(
        req_ids=["req_ng"],
        num_reqs=1,
        num_tokens=1,
        idx_mapping=torch.tensor([1], dtype=torch.int32),
        idx_mapping_np=np.array([1], dtype=np.int64),
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
        query_start_loc_np=np.array([0, 1], dtype=np.int64),
        num_scheduled_tokens=np.array([1], dtype=np.int32),
        num_computed_tokens_np=np.array([15], dtype=np.int64),
        prefill_len_np=np.array([4], dtype=np.int64),
        positions=torch.tensor([15], dtype=torch.int64),
        input_ids=torch.tensor([5], dtype=torch.int64),
        seq_lens=torch.tensor([16], dtype=torch.int32),
        logits_indices=torch.tensor([0], dtype=torch.int64),
        cu_num_logits=torch.tensor([0, 1], dtype=torch.int32),
        cu_num_logits_np=np.array([0, 1], dtype=np.int32),
        num_draft_tokens=0,
        num_draft_tokens_per_req=None,
    )
    driver.state.adapter.requests["req_ng"].max_tokens = 32
    runner._propose_draft_tokens(
        probe_batch,
        DraftInputs(None, None, torch.zeros((1, _H)), None, None, 2),
        torch.tensor([1], dtype=torch.int32),
        torch.tensor([0], dtype=torch.int32),
        None,
    )
    runner.draft_tokens_handler.set_draft_tokens.assert_called_once()
    staged = runner.draft_tokens_handler.set_draft_tokens.call_args.args[1]
    assert staged.shape == (1, 2)
    assert staged[0, 0].item() >= 0
    assert driver.req_states.draft_tokens[1, 2].item() == -1


@pytest.mark.parametrize(
    ("mutator", "match"),
    [
        (lambda c: setattr(c.speculative_config, "method", "mtp"), "method='mtp'"),
        (lambda c: setattr(c.speculative_config, "method", "dflash"), "Unsupported Qwen3-Omni Talker"),
        (lambda c: setattr(c.speculative_config, "num_speculative_tokens", 0), "positive num_speculative_tokens"),
        (lambda c: setattr(c.model_config, "async_chunk", True), "async_chunk=False"),
        (lambda c: setattr(c.model_config, "recompute_preemption", "allow"), "recompute_preemption"),
        (lambda c: setattr(c.model_config, "session_mode", "duplex"), "turn mode only"),
        (lambda c: setattr(c.scheduler_config, "async_scheduling", True), "async_scheduling=False"),
        (lambda c: setattr(c.cache_config, "enable_prefix_caching", True), "enable_prefix_caching=False"),
        (lambda c: setattr(c.parallel_config, "tensor_parallel_size", 2), "single-device"),
        (lambda c: setattr(c.model_config, "subtalker_sampling_params", None), "do_sample"),
        (lambda c: setattr(c.model_config, "subtalker_sampling_params", {"do_sample": True}), "do_sample"),
        (
            lambda c: setattr(c.model_config, "stage_connector_config", {"extra": {"talker_first_audio": True}}),
            "talker_first_audio",
        ),
    ],
)
def test_t8_stage_support_matrix_fail_fast(mutator, match: str):
    cfg = _FakeVllmConfig()
    validate_talker_spec_stage_config(cfg)
    mutator(cfg)
    with pytest.raises(ValueError, match=match):
        validate_talker_spec_stage_config(cfg)


def test_t8_non_speculative_stage_skips_recompute_preemption_guard():
    cfg = _FakeVllmConfig(
        model_config=_FakeModelConfig(recompute_preemption="allow"),
        speculative_config=None,
    )
    validate_talker_spec_stage_config(cfg)


@pytest.mark.parametrize(
    ("params", "resumable", "match"),
    [
        (SamplingParams(temperature=0.4), False, "temperature=0.0"),
        (SamplingParams(temperature=0.0, repetition_penalty=1.1), False, "unsupported sampling modifier"),
        (SamplingParams(temperature=0.0, min_tokens=4), False, "unsupported sampling modifier"),
        (SamplingParams(temperature=0.0, logprobs=1), False, "unsupported sampling modifier"),
        (SamplingParams(temperature=0.0), True, "resumable"),
    ],
)
def test_t8_request_admission_and_warmup_passthrough(params: SamplingParams, resumable: bool, match: str):
    with pytest.raises(ValueError, match=match):
        validate_talker_spec_request("req_bad", params, resumable=resumable)
    validate_talker_spec_request("_warmup_0_", params, resumable=resumable)


def test_t8_concurrent_thinker_and_talker_speculation_rejected():
    thinker = _FakeStageDescriptor(0, "thinker", {"speculative_config": {"method": "dflash"}})
    talker = _FakeStageDescriptor(1, "talker", {"speculative_config": {"method": QWEN3_OMNI_TALKER_SPEC_METHOD}})
    validate_qwen3_omni_speculative_stages([_FakeStageDescriptor(0, "thinker", {}), talker])
    validate_qwen3_omni_speculative_stages([thinker, _FakeStageDescriptor(1, "talker", {})])
    with pytest.raises(ValueError, match="Concurrent Thinker \\+ Talker"):
        validate_qwen3_omni_speculative_stages([thinker, talker])
    with pytest.raises(ValueError, match="Concurrent Thinker \\+ Talker"):
        validate_qwen3_omni_speculative_stages(
            [_FakeStageDescriptor(0, "thinker", {}), _FakeStageDescriptor(1, "talker", {})],
            {"stage_0_speculative_config": {"method": "dflash"}, "stage_1_speculative_config": {"method": "x"}},
        )


def test_t8_speculator_config_configure_preserves_ngram_bounds():
    spec = _FakeSpecConfig(
        prompt_lookup_min=None, prompt_lookup_max=None, target_model_config="m", target_parallel_config="p"
    )
    Qwen3OmniTalkerSpeculatorConfig.configure(spec)
    assert spec.prompt_lookup_min == 1
    assert spec.prompt_lookup_max == 3
    assert spec.draft_model_config == "m"
    assert spec.draft_parallel_config == "p"


def test_t8_sampler_rejects_grammar_and_passes_warmup():
    model = _SyntheticQwen3Model()
    state, sampler, _ = _build_spec_state(model, proposer=NgramFrameProposer())
    warmup_batch = _FakeInputBatch(
        req_ids=["_warmup_0_"],
        num_reqs=1,
        num_tokens=1,
        idx_mapping=torch.tensor([0], dtype=torch.int32),
        idx_mapping_np=np.array([0], dtype=np.int64),
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
        query_start_loc_np=np.array([0, 1], dtype=np.int64),
        num_scheduled_tokens=np.array([1], dtype=np.int32),
        num_computed_tokens_np=np.array([0], dtype=np.int64),
        prefill_len_np=np.array([1], dtype=np.int64),
        positions=torch.tensor([0], dtype=torch.int64),
        input_ids=torch.tensor([0], dtype=torch.int64),
        seq_lens=torch.tensor([1], dtype=torch.int32),
        logits_indices=torch.tensor([0], dtype=torch.int64),
        cu_num_logits=torch.tensor([0, 1], dtype=torch.int32),
        cu_num_logits_np=np.array([0, 1], dtype=np.int32),
        num_draft_tokens=0,
        num_draft_tokens_per_req=None,
    )
    sentinel = (object(), torch.ones(1, dtype=torch.int32), torch.zeros(1, dtype=torch.int32))
    standard = Mock(return_value=sentinel)
    out = sampler.sample_step(torch.zeros((1, _H)), warmup_batch, Mock(), None, standard)
    assert out.sampler_output is sentinel[0]
    standard.assert_called_once()

    real_batch = _FakeInputBatch(
        req_ids=["real_req"],
        num_reqs=1,
        num_tokens=1,
        idx_mapping=torch.tensor([0], dtype=torch.int32),
        idx_mapping_np=np.array([0], dtype=np.int64),
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
        query_start_loc_np=np.array([0, 1], dtype=np.int64),
        num_scheduled_tokens=np.array([1], dtype=np.int32),
        num_computed_tokens_np=np.array([0], dtype=np.int64),
        prefill_len_np=np.array([1], dtype=np.int64),
        positions=torch.tensor([0], dtype=torch.int64),
        input_ids=torch.tensor([0], dtype=torch.int64),
        seq_lens=torch.tensor([1], dtype=torch.int32),
        logits_indices=torch.tensor([0], dtype=torch.int64),
        cu_num_logits=torch.tensor([0, 1], dtype=torch.int32),
        cu_num_logits_np=np.array([0, 1], dtype=np.int32),
        num_draft_tokens=0,
        num_draft_tokens_per_req=None,
    )
    with pytest.raises(ValueError, match="grammar sampling"):
        sampler.sample_step(torch.zeros((1, _H)), real_batch, Mock(), object(), standard)


def test_t9_request_finish_and_slot_reuse_isolation():
    model = _SyntheticQwen3Model()
    fx_old = _make_request_fixture("req_old", slot=1, prompt_len=4, trailing_len=4, seed=901)
    fx_new = _make_request_fixture("req_new", slot=1, prompt_len=5, trailing_len=3, seed=902)
    baseline_new = _run_ordinary_greedy_baseline(model, [fx_new], {"req_new": 4})
    oracle_new = baseline_new.committed_codes["req_new"]

    proposer = _ScriptedFrameProposer({"req_old": [None], "req_new": [oracle_new[1:3], None]})
    driver = _SpecRunnerDriver(model, proposer, max_spec_tokens=3)
    driver.add_request(fx_old)
    assert driver.step(["req_old"]) == ([1], [0])
    assert driver.step(["req_old"]) == ([1], [0])
    driver.remove_request("req_old")
    assert "req_old" not in driver.state.adapter.requests
    assert 1 not in driver.state.adapter.slot_to_req_id

    driver.add_request(fx_new)
    assert driver.step(["req_new"]) == ([1], [0])
    assert driver.step(["req_new"]) == ([3], [0])
    actual = driver.transcript(["req_new"])
    _assert_transcripts_match(actual, baseline_new, ["req_new"])


def _make_cpu_draft_tokens_handler() -> DraftTokensHandler:
    handler = object.__new__(DraftTokensHandler)
    handler.device = torch.device("cpu")
    handler.copy_stream = None
    handler._draft_tokens_by_req = {}
    handler._spec_decode_req_ids = None
    return handler


@dataclass
class _SchedulerModelConfigStub:
    scheduler_window_policy: str | None = None
    multimodal_config: object = None
    uses_mrope: bool = False
    is_encoder_decoder: bool = False
    max_model_len: int = 64
    runner_type: str = "generate"
    is_diffusion: bool = False
    supports_multimodal_inputs: bool = False
    return_sampling_mask: bool = False
    recompute_preemption: str = "fail"
    model_stage: str = "talker"
    architecture: str = "Qwen3OmniMoeForConditionalGeneration"
    omni_kv_config: object = None
    async_chunk: bool = False
    duplex_verifier_method: str | None = None


def _apply_admission_validators(
    validators: tuple[object, ...],
    request_id: str,
    sampling_params_list: list[SamplingParams],
    *,
    entry_stage_id: int,
    final_stage_id: int,
    resumable: bool = False,
) -> None:
    end_stage = max(entry_stage_id, final_stage_id)
    for stage_id in range(entry_stage_id, min(end_stage + 1, len(validators), len(sampling_params_list))):
        validator = validators[stage_id]
        if callable(validator):
            validator(request_id, sampling_params_list[stage_id], resumable=resumable)


def test_t10a_non_speculative_admission_does_not_import_talker_adapter(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(
        sys.modules,
        "vllm_omni.model_executor.models.qwen3_omni.talker_spec_adapter",
        None,
    )
    validators = resolve_stage_speculative_request_validators(
        stage_vllm_configs=[_FakeVllmConfig(speculative_config=None)],
        stage_configs=[_FakeStageDescriptor(stage_id=0, model_stage="llm", yaml_engine_args={})],
    )
    assert validators == (None,)
    _apply_admission_validators(
        validators,
        "req_plain",
        [SamplingParams(temperature=0.8, repetition_penalty=1.2)],
        entry_stage_id=0,
        final_stage_id=0,
        resumable=False,
    )
    try:
        from vllm_omni.engine.async_omni_engine import AsyncOmniEngine
    except ImportError:
        return
    engine = object.__new__(AsyncOmniEngine)
    engine.stage_vllm_configs = [_FakeVllmConfig(speculative_config=None)]
    engine.stage_configs = [_FakeStageDescriptor(stage_id=0, model_stage="llm", yaml_engine_args={})]
    engine._validate_stage_speculative_sampling_params(
        "req_plain_engine",
        [SamplingParams(temperature=0.8, repetition_penalty=1.2)],
        entry_stage_id=0,
        final_stage_id=0,
        resumable=False,
    )
    assert engine._stage_speculative_request_validators == (None,)


def test_t10a_enabled_talker_admission_validator_resolved_once_rejects_non_greedy():
    register_speculative_method(QWEN3_OMNI_TALKER_SPEC_METHOD, Qwen3OmniTalkerSpeculatorConfig)
    talker_spec = _FakeSpecConfig()
    talker_spec.speculator_config = Qwen3OmniTalkerSpeculatorConfig(talker_spec)
    validators = resolve_stage_speculative_request_validators(
        stage_vllm_configs=[
            _FakeVllmConfig(speculative_config=None),
            _FakeVllmConfig(speculative_config=talker_spec),
            _FakeVllmConfig(speculative_config=None),
        ],
    )
    assert validators[0] is None
    assert validators[1] is validate_talker_spec_request
    assert validators[2] is None

    _apply_admission_validators(
        validators,
        "req_ok",
        [SamplingParams(temperature=0.7), SamplingParams(temperature=0.0), SamplingParams(temperature=0.0)],
        entry_stage_id=0,
        final_stage_id=2,
        resumable=False,
    )
    _apply_admission_validators(
        validators,
        "req_text_only",
        [SamplingParams(temperature=0.7), SamplingParams(temperature=0.9), SamplingParams(temperature=0.0)],
        entry_stage_id=0,
        final_stage_id=0,
        resumable=False,
    )
    with pytest.raises(ValueError, match="temperature=0.0"):
        _apply_admission_validators(
            validators,
            "req_bad_temp",
            [SamplingParams(temperature=0.0), SamplingParams(temperature=0.8), SamplingParams(temperature=0.0)],
            entry_stage_id=0,
            final_stage_id=2,
            resumable=False,
        )
    with pytest.raises(ValueError, match="unsupported sampling modifier"):
        _apply_admission_validators(
            validators,
            "req_bad_rep",
            [
                SamplingParams(temperature=0.0),
                SamplingParams(temperature=0.0, repetition_penalty=1.1),
                SamplingParams(temperature=0.0),
            ],
            entry_stage_id=0,
            final_stage_id=2,
            resumable=False,
        )
    with pytest.raises(ValueError, match="resumable"):
        _apply_admission_validators(
            validators,
            "req_bad_resumable",
            [SamplingParams(temperature=0.0), SamplingParams(temperature=0.0), SamplingParams(temperature=0.0)],
            entry_stage_id=0,
            final_stage_id=2,
            resumable=True,
        )

    yaml_validators = resolve_stage_speculative_request_validators(
        stage_configs=[
            _FakeStageDescriptor(stage_id=0, model_stage="thinker", yaml_engine_args={}),
            _FakeStageDescriptor(
                stage_id=1,
                model_stage="talker",
                yaml_engine_args={"speculative_config": {"method": QWEN3_OMNI_TALKER_SPEC_METHOD}},
            ),
        ],
    )
    assert yaml_validators == (None, validate_talker_spec_request)
    with pytest.raises(ValueError, match="temperature=0.0"):
        _apply_admission_validators(
            yaml_validators,
            "req_bad_yaml_stage",
            [SamplingParams(temperature=0.0), SamplingParams(temperature=0.5)],
            entry_stage_id=0,
            final_stage_id=1,
            resumable=False,
        )


@pytest.mark.parametrize("platform", [None, "cuda"])
def test_t10b_talker_spec_deploy_yaml_merges_and_validates(platform: str | None):
    deploy_path = Path(__file__).resolve().parents[4] / "vllm_omni" / "deploy" / "qwen3_omni_moe_talker_spec.yaml"
    deploy = load_deploy_config(deploy_path)
    if platform is not None:
        deploy = _apply_platform_overrides(deploy, platform=platform)
    stages = merge_pipeline_deploy(QWEN3_OMNI_PIPELINE, deploy)
    talker = next(stage for stage in stages if stage.model_stage == "talker")
    thinker = next(stage for stage in stages if stage.model_stage == "thinker")

    assert thinker.yaml_engine_args.get("speculative_config") is None
    assert talker.yaml_engine_args["async_chunk"] is False
    assert talker.yaml_engine_args["recompute_preemption"] == "fail"
    assert talker.yaml_engine_args["async_scheduling"] is False
    assert talker.yaml_engine_args["enable_prefix_caching"] is False
    assert talker.yaml_engine_args["subtalker_sampling_params"] == {"do_sample": False}
    spec_dict = talker.yaml_engine_args["speculative_config"]
    assert spec_dict["method"] == QWEN3_OMNI_TALKER_SPEC_METHOD
    assert spec_dict["num_speculative_tokens"] == 3
    defaults = talker.yaml_extras["default_sampling_params"]
    assert defaults["temperature"] == 0.0
    assert defaults["repetition_penalty"] == 1.0

    connector_cfg = talker.yaml_engine_args.get("stage_connector_config")
    vllm_cfg = _FakeVllmConfig(
        model_config=_FakeModelConfig(
            async_chunk=bool(talker.yaml_engine_args["async_chunk"]),
            recompute_preemption=str(talker.yaml_engine_args["recompute_preemption"]),
            session_mode=talker.session_mode,
            subtalker_sampling_params=talker.yaml_engine_args["subtalker_sampling_params"],
            stage_connector_config=connector_cfg,
        ),
        scheduler_config=_FakeSchedulerConfig(async_scheduling=bool(talker.yaml_engine_args["async_scheduling"])),
        cache_config=_FakeCacheConfig(enable_prefix_caching=bool(talker.yaml_engine_args["enable_prefix_caching"])),
        speculative_config=_FakeSpecConfig(
            method=str(spec_dict["method"]),
            num_speculative_tokens=int(spec_dict["num_speculative_tokens"]),
            prompt_lookup_min=int(spec_dict["prompt_lookup_min"]),
            prompt_lookup_max=int(spec_dict["prompt_lookup_max"]),
        ),
    )
    validate_talker_spec_stage_config(vllm_cfg)

    bad_deploy = load_deploy_config(deploy_path)
    if platform is not None:
        bad_deploy = _apply_platform_overrides(bad_deploy, platform=platform)
    bad_stage1 = next(stage for stage in bad_deploy.stages if stage.stage_id == 1)
    assert bad_stage1.default_sampling_params is not None
    bad_stage1.default_sampling_params["temperature"] = 0.9
    with pytest.raises(ValueError, match="temperature=0.0"):
        merge_pipeline_deploy(QWEN3_OMNI_PIPELINE, bad_deploy)


def test_t10b_real_speculative_config_from_yaml_constructs_talker_speculator():
    from vllm.config import SpeculativeConfig

    register_speculative_method(QWEN3_OMNI_TALKER_SPEC_METHOD, Qwen3OmniTalkerSpeculatorConfig)

    deploy_path = Path(__file__).resolve().parents[4] / "vllm_omni" / "deploy" / "qwen3_omni_moe_talker_spec.yaml"
    stages = merge_pipeline_deploy(QWEN3_OMNI_PIPELINE, load_deploy_config(deploy_path))
    talker = next(stage for stage in stages if stage.model_stage == "talker")
    spec_dict = dict(talker.yaml_engine_args["speculative_config"])

    real_spec_cfg = SpeculativeConfig(**spec_dict)
    assert getattr(real_spec_cfg, "custom_method", None) == QWEN3_OMNI_TALKER_SPEC_METHOD
    assert real_spec_cfg.method is None
    vllm_cfg = _FakeVllmConfig(
        model_config=_FakeModelConfig(
            async_chunk=bool(talker.yaml_engine_args["async_chunk"]),
            recompute_preemption=str(talker.yaml_engine_args["recompute_preemption"]),
            session_mode=talker.session_mode,
            subtalker_sampling_params=talker.yaml_engine_args["subtalker_sampling_params"],
            stage_connector_config=talker.yaml_engine_args.get("stage_connector_config"),
        ),
        scheduler_config=_FakeSchedulerConfig(async_scheduling=bool(talker.yaml_engine_args["async_scheduling"])),
        cache_config=_FakeCacheConfig(enable_prefix_caching=bool(talker.yaml_engine_args["enable_prefix_caching"])),
        speculative_config=real_spec_cfg,
    )
    speculator = Qwen3OmniTalkerSpeculator(vllm_cfg, torch.device("cpu"))
    assert isinstance(speculator, Qwen3OmniTalkerSpeculator)
    assert speculator.vllm_config is vllm_cfg
    assert resolve_stage_speculative_request_validators(stage_vllm_configs=[vllm_cfg]) == (
        validate_talker_spec_request,
    )

    # Also verify custom_method-only shape directly on _FakeSpecConfig.
    custom_only_cfg = _FakeVllmConfig(
        speculative_config=_FakeSpecConfig(method=None, custom_method=QWEN3_OMNI_TALKER_SPEC_METHOD)
    )
    speculator_custom = Qwen3OmniTalkerSpeculator(custom_only_cfg, torch.device("cpu"))
    assert isinstance(speculator_custom, Qwen3OmniTalkerSpeculator)
    assert resolve_stage_speculative_request_validators(stage_vllm_configs=[custom_only_cfg]) == (
        validate_talker_spec_request,
    )

    for bad_method, bad_custom, expected_msg in [
        ("mtp", None, "method='mtp'"),
        ("ngram", None, "Unsupported Qwen3-Omni Talker"),
        (None, "unknown_custom_method", "Unsupported Qwen3-Omni Talker"),
    ]:
        bad_cfg = _FakeVllmConfig(speculative_config=_FakeSpecConfig(method=bad_method, custom_method=bad_custom))
        with pytest.raises(ValueError, match=expected_msg):
            Qwen3OmniTalkerSpeculator(bad_cfg, torch.device("cpu"))


def test_t10c_real_draft_tokens_handler_mixed_placeholder_negative_one_batch():
    model = _SyntheticQwen3Model()
    fx_a = _make_request_fixture("req_a", slot=0, prompt_len=4, trailing_len=6, seed=1001)
    fx_b = _make_request_fixture("req_b", slot=1, prompt_len=4, trailing_len=6, seed=1002)
    baseline = _run_ordinary_greedy_baseline(model, [fx_a, fx_b], {"req_a": 5, "req_b": 2})
    oracle_a = baseline.committed_codes["req_a"]

    proposer = _ScriptedFrameProposer({"req_a": [oracle_a[1:4], None], "req_b": [None, None]})
    driver = _SpecRunnerDriver(model, proposer, max_spec_tokens=3)
    driver.add_request(fx_a)
    driver.add_request(fx_b)

    runner = object.__new__(OmniARModelRunner)
    runner.speculator = driver.speculator
    runner.model_state = driver.state
    runner.req_states = driver.req_states
    runner.draft_tokens_handler = _make_cpu_draft_tokens_handler()
    runner.pp_handler = None
    runner._kstep_frames = 0

    prefill_batch = _FakeInputBatch(
        req_ids=["req_a", "req_b"],
        num_reqs=2,
        num_tokens=8,
        idx_mapping=torch.tensor([0, 1], dtype=torch.int32),
        idx_mapping_np=np.array([0, 1], dtype=np.int64),
        query_start_loc=torch.tensor([0, 4, 8], dtype=torch.int32),
        query_start_loc_np=np.array([0, 4, 8], dtype=np.int64),
        num_scheduled_tokens=np.array([4, 4], dtype=np.int32),
        num_computed_tokens_np=np.array([0, 0], dtype=np.int64),
        prefill_len_np=np.array([4, 4], dtype=np.int64),
        positions=torch.tensor([0, 1, 2, 3, 0, 1, 2, 3], dtype=torch.int64),
        input_ids=torch.zeros(8, dtype=torch.int64),
        seq_lens=torch.tensor([4, 4], dtype=torch.int32),
        logits_indices=torch.tensor([3, 7], dtype=torch.int64),
        cu_num_logits=torch.tensor([0, 1, 2], dtype=torch.int32),
        cu_num_logits_np=np.array([0, 1, 2], dtype=np.int32),
        num_draft_tokens=0,
        num_draft_tokens_per_req=None,
    )
    model_inputs: dict[str, object] = {
        "input_ids": prefill_batch.input_ids,
        "inputs_embeds": driver.state._static_inputs_embeds[:8],
    }
    driver.state.run_preprocess(prefill_batch, model_inputs, req_states=driver.req_states)
    hidden = driver.model.forward_batch(driver.state._static_inputs_embeds[:8], prefill_batch)
    out0 = driver.sampler.sample_step(hidden, prefill_batch, driver.req_states, None, Mock())
    assert out0.finalize_multimodal is not None
    assert out0.multimodal_outputs is not None
    snap0 = out0.finalize_multimodal(out0.multimodal_outputs, out0.num_sampled.tolist())
    for i, req_id in enumerate(("req_a", "req_b")):
        driver.req_states.num_computed_tokens_np[i] = 4
        driver.output_token_ids[req_id].append(int(out0.sampler_output.sampled_token_ids[i, 0].item()))
        entry = snap0.inter_stage[i]
        assert entry is not None
        driver.accumulated_codes[req_id].append(entry["codes.audio"])

    runner._propose_draft_tokens(
        prefill_batch,
        DraftInputs(None, None, hidden, None, None, 3),
        out0.num_sampled,
        out0.num_rejected,
        None,
    )
    draft_ids = runner.draft_tokens_handler.get_draft_tokens()
    assert draft_ids is not None
    assert draft_ids.req_ids == ["req_a", "req_b"]
    assert draft_ids.draft_token_ids == [[-1, -1, -1], [-1, -1, -1]]
    assert driver.req_states.draft_tokens[0].tolist() == oracle_a[1:4, 0].tolist()
    assert driver.req_states.draft_tokens[1].tolist() == [-1, -1, -1]

    decode_input_ids = torch.tensor(
        [
            driver.output_token_ids["req_a"][-1],
            *driver.req_states.draft_tokens[0].tolist(),
            driver.output_token_ids["req_b"][-1],
            *driver.req_states.draft_tokens[1].tolist(),
        ],
        dtype=torch.int64,
    )
    decode_batch = _FakeInputBatch(
        req_ids=["req_a", "req_b"],
        num_reqs=2,
        num_tokens=8,
        idx_mapping=torch.tensor([0, 1], dtype=torch.int32),
        idx_mapping_np=np.array([0, 1], dtype=np.int64),
        query_start_loc=torch.tensor([0, 4, 8], dtype=torch.int32),
        query_start_loc_np=np.array([0, 4, 8], dtype=np.int64),
        num_scheduled_tokens=np.array([4, 4], dtype=np.int32),
        num_computed_tokens_np=np.array([4, 4], dtype=np.int64),
        prefill_len_np=np.array([4, 4], dtype=np.int64),
        positions=torch.tensor([4, 5, 6, 7, 4, 5, 6, 7], dtype=torch.int64),
        input_ids=decode_input_ids,
        seq_lens=torch.tensor([8, 8], dtype=torch.int32),
        logits_indices=torch.tensor([0, 1, 2, 3, 4, 5, 6, 7], dtype=torch.int64),
        cu_num_logits=torch.tensor([0, 4, 8], dtype=torch.int32),
        cu_num_logits_np=np.array([0, 4, 8], dtype=np.int32),
        num_draft_tokens=6,
        num_draft_tokens_per_req=np.array([3, 3], dtype=np.int32),
    )
    decode_inputs: dict[str, object] = {
        "input_ids": decode_batch.input_ids,
        "inputs_embeds": driver.state._static_inputs_embeds[:8],
    }
    driver.state.run_preprocess(decode_batch, decode_inputs, req_states=driver.req_states)
    hidden1 = driver.model.forward_batch(driver.state._static_inputs_embeds[:8], decode_batch)
    out1 = driver.sampler.sample_step(hidden1, decode_batch, driver.req_states, None, Mock())
    assert out1.num_sampled.tolist() == [4, 1]
    assert out1.num_rejected.tolist() == [0, 3]
    assert out1.finalize_multimodal is not None
    assert out1.multimodal_outputs is not None
    snap1 = out1.finalize_multimodal(out1.multimodal_outputs, out1.num_sampled.tolist())
    for i, req_id in enumerate(("req_a", "req_b")):
        n_keep = int(out1.num_sampled[i].item())
        n_rej = int(out1.num_rejected[i].item())
        new_comp = 4 + 4 - n_rej
        driver.req_states.num_computed_tokens_np[i] = new_comp
        driver.model.talker.rewind_kv(i, new_comp)
        driver.output_token_ids[req_id].extend(
            [int(t) for t in out1.sampler_output.sampled_token_ids[i, :n_keep].tolist()]
        )
        entry = snap1.inter_stage[i]
        assert entry is not None
        driver.accumulated_codes[req_id].append(entry["codes.audio"])

    runner._propose_draft_tokens(
        decode_batch,
        DraftInputs(None, None, hidden1, None, None, 3),
        out1.num_sampled,
        out1.num_rejected,
        None,
    )
    empty_drafts = runner.draft_tokens_handler.get_draft_tokens()
    assert empty_drafts is not None
    assert empty_drafts.draft_token_ids == [[], []]

    actual = driver.transcript(["req_a", "req_b"])
    _assert_transcripts_match(actual, baseline, ["req_a", "req_b"])


def test_t10d_real_omni_ar_scheduler_kv_and_spec_decode_roundtrip():
    vllm_cfg = VllmConfig()
    vllm_cfg.model_config = _SchedulerModelConfigStub()
    vllm_cfg.scheduler_config = SchedulerConfig(
        max_model_len=64,
        max_num_seqs=4,
        max_num_batched_tokens=64,
        is_encoder_decoder=False,
        async_scheduling=False,
    )
    vllm_cfg.cache_config = CacheConfig(block_size=16, enable_prefix_caching=False)
    vllm_cfg.cache_config.num_gpu_blocks = 16
    spec_cfg = _FakeSpecConfig(num_speculative_tokens=3)
    spec_cfg.speculator_config = Qwen3OmniTalkerSpeculatorConfig(spec_cfg)
    vllm_cfg.speculative_config = spec_cfg
    attn_spec = AttentionSpec(block_size=16, num_kv_heads=1, head_size=8, dtype=torch.float16)
    layer_cfg = FullAttentionManager.layer_config(attn_spec)
    kv_cfg = KVCacheConfig(
        num_blocks=16,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroup.from_layers({"layer": layer_cfg})],
    )
    structured_mgr = Mock(spec=StructuredOutputManager)
    structured_mgr.trim_spec_tokens.side_effect = lambda _req, toks: list(toks)
    scheduler = OmniARScheduler(vllm_cfg, kv_cfg, structured_mgr, 16)

    model = _SyntheticQwen3Model()
    fx_a = _make_request_fixture("req_a", slot=0, prompt_len=4, trailing_len=6, seed=1011, max_tokens=16)
    fx_b = _make_request_fixture("req_b", slot=1, prompt_len=4, trailing_len=6, seed=1012, max_tokens=16)
    baseline = _run_ordinary_greedy_baseline(model, [fx_a, fx_b], {"req_a": 6, "req_b": 4})
    oracle_a = baseline.committed_codes["req_a"]
    oracle_b = baseline.committed_codes["req_b"]
    corrupt_b = oracle_b[1:4].clone()
    corrupt_b[1, 2] = (int(corrupt_b[1, 2].item()) + 1) % _CODEC_VOCAB

    proposer = _ScriptedFrameProposer(
        {
            "req_a": [oracle_a[1:4], None, None],
            "req_b": [corrupt_b, None, None],
        }
    )
    driver = _SpecRunnerDriver(model, proposer, max_spec_tokens=3)
    driver.add_request(fx_a)
    driver.add_request(fx_b)

    runner = object.__new__(OmniARModelRunner)
    runner.speculator = driver.speculator
    runner.model_state = driver.state
    runner.req_states = driver.req_states
    runner.draft_tokens_handler = _make_cpu_draft_tokens_handler()
    runner.pp_handler = None
    runner._kstep_frames = 0

    for fx in (fx_a, fx_b):
        scheduler.add_request(
            Request(
                request_id=fx.req_id,
                prompt_token_ids=[0] * int(fx.prefill_embeds.shape[0]),
                sampling_params=SamplingParams(temperature=0.0, max_tokens=fx.max_tokens),
                pooling_params=None,
                arrival_time=0.0,
                block_hasher=None,
            )
        )

    for step_idx in range(3):
        sched_out = scheduler.schedule()
        active_ids = list(sched_out.num_scheduled_tokens.keys())
        assert active_ids == ["req_a", "req_b"]
        starts = [0]
        scheduled: list[int] = []
        computed: list[int] = []
        prefill_lens: list[int] = []
        drafts_per_req: list[int] = []
        positions: list[int] = []
        input_ids: list[int] = []
        seq_lens: list[int] = []
        logits_indices: list[int] = []
        cu_logits = [0]
        slots = [driver.slots[rid] for rid in active_ids]

        for rid, slot in zip(active_ids, slots, strict=True):
            n_tok = int(sched_out.num_scheduled_tokens[rid])
            n_draft = len(sched_out.scheduled_spec_decode_tokens.get(rid, ()))
            comp = int(driver.req_states.num_computed_tokens_np[slot])
            p_len = int(driver.req_states.prompt_len.np[slot])
            start = starts[-1]
            if comp < p_len:
                positions.extend(range(comp, comp + n_tok))
                input_ids.extend([0] * n_tok)
                logits_indices.append(start + n_tok - 1)
                cu_logits.append(cu_logits[-1] + 1)
            else:
                positions.extend(range(comp, comp + n_tok))
                input_ids.append(driver.output_token_ids[rid][-1])
                if n_draft > 0:
                    input_ids.extend(driver.req_states.draft_tokens[slot, :n_draft].tolist())
                logits_indices.extend(range(start, start + n_tok))
                cu_logits.append(cu_logits[-1] + n_tok)
            scheduled.append(n_tok)
            computed.append(comp)
            prefill_lens.append(p_len)
            drafts_per_req.append(n_draft)
            seq_lens.append(comp + n_tok)
            starts.append(start + n_tok)

        total_tokens = starts[-1]
        num_draft_total = sum(drafts_per_req)
        batch = _FakeInputBatch(
            req_ids=active_ids,
            num_reqs=len(active_ids),
            num_tokens=total_tokens,
            idx_mapping=torch.tensor(slots, dtype=torch.int32),
            idx_mapping_np=np.array(slots, dtype=np.int64),
            query_start_loc=torch.tensor(starts, dtype=torch.int32),
            query_start_loc_np=np.array(starts, dtype=np.int64),
            num_scheduled_tokens=np.array(scheduled, dtype=np.int32),
            num_computed_tokens_np=np.array(computed, dtype=np.int64),
            prefill_len_np=np.array(prefill_lens, dtype=np.int64),
            positions=torch.tensor(positions, dtype=torch.int64),
            input_ids=torch.tensor(input_ids, dtype=torch.int64),
            seq_lens=torch.tensor(seq_lens, dtype=torch.int32),
            logits_indices=torch.tensor(logits_indices, dtype=torch.int64),
            cu_num_logits=torch.tensor(cu_logits, dtype=torch.int32),
            cu_num_logits_np=np.array(cu_logits, dtype=np.int32),
            num_draft_tokens=num_draft_total,
            num_draft_tokens_per_req=np.array(drafts_per_req, dtype=np.int32) if num_draft_total > 0 else None,
        )
        step_inputs: dict[str, object] = {
            "input_ids": batch.input_ids,
            "inputs_embeds": driver.state._static_inputs_embeds[:total_tokens],
        }
        driver.state.run_preprocess(batch, step_inputs, req_states=driver.req_states)
        hidden = driver.model.forward_batch(driver.state._static_inputs_embeds[:total_tokens], batch)
        sampling_out = driver.sampler.sample_step(hidden, batch, driver.req_states, None, Mock())
        assert sampling_out.finalize_multimodal is not None
        assert sampling_out.multimodal_outputs is not None
        counts = [int(x) for x in sampling_out.num_sampled.tolist()]
        rejected = [int(x) for x in sampling_out.num_rejected.tolist()]
        snap = sampling_out.finalize_multimodal(sampling_out.multimodal_outputs, counts)

        sampled_rows: list[list[int]] = []
        for i, (rid, slot) in enumerate(zip(active_ids, slots, strict=True)):
            n_keep = counts[i]
            n_rej = rejected[i]
            new_comp = computed[i] + scheduled[i] - n_rej
            driver.req_states.num_computed_tokens_np[slot] = new_comp
            driver.model.talker.rewind_kv(slot, new_comp)
            toks = [int(t) for t in sampling_out.sampler_output.sampled_token_ids[i, :n_keep].tolist()]
            sampled_rows.append(toks)
            driver.output_token_ids[rid].extend(toks)
            entry = snap.inter_stage[i]
            if entry is not None:
                driver.accumulated_codes[rid].append(entry["codes.audio"])

        runner._propose_draft_tokens(
            batch,
            DraftInputs(None, None, hidden, None, None, 3),
            sampling_out.num_sampled,
            sampling_out.num_rejected,
            None,
        )
        runner_out = ModelRunnerOutput(
            req_ids=active_ids,
            sampled_token_ids=sampled_rows,
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[None for _ in active_ids],
        )
        scheduler.update_from_output(sched_out, runner_out)
        draft_ids: DraftTokenIds | None = runner.draft_tokens_handler.get_draft_tokens()
        if draft_ids is not None:
            scheduler.update_draft_token_ids(draft_ids)

        if step_idx == 1:
            assert counts == [4, 2]
            assert rejected == [0, 2]
            assert scheduler.requests["req_a"].num_computed_tokens == 8
            assert scheduler.requests["req_b"].num_computed_tokens == 6

    actual = driver.transcript(["req_a", "req_b"])
    _assert_transcripts_match(actual, baseline, ["req_a", "req_b"])
