# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Qwen3-Omni Talker speculative verification and state rollback adapter.

Owns all Talker-local speculative state (Thinker conditioning cursor, cached
summed RVQ embeddings, last committed hidden state, pending candidate frames,
and committed codec output finalization) so the shared MRv2 runner only
consumes accepted token counts and draft token ids.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np
import torch
from vllm.config import VllmConfig
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.states import RequestState

from vllm_omni.model_executor.models.qwen3_omni.talker_spec_config import (
    QWEN3_OMNI_TALKER_SPEC_METHOD,
)
from vllm_omni.model_executor.output_snapshot import RequestOutputSnapshot
from vllm_omni.worker.warmup import is_warmup_request

_SNAPSHOT_CODES_KEY = "_qwen3_talker_spec_codes"


@runtime_checkable
class TalkerFrameProposer(Protocol):
    """Pluggable complete-frame proposer for Qwen3-Omni Talker speculation."""

    def observe_committed(self, req_id: str, valid_frames: torch.Tensor) -> None: ...

    def propose(
        self,
        req_id: str,
        max_drafts: int,
        *,
        last_hidden: torch.Tensor | None = None,
    ) -> torch.Tensor | None: ...

    def remove_request(self, req_id: str) -> None: ...

    def reset(self) -> None: ...


class NgramFrameProposer:
    """Deterministic training-free complete-frame n-gram proposer.

    Matches the longest recent CB0 suffix against earlier committed frames of
    the same request and proposes the following complete RVQ frames.
    """

    def __init__(
        self,
        *,
        min_n: int = 1,
        max_n: int = 3,
        max_history: int = 2048,
    ) -> None:
        if min_n <= 0 or max_n < min_n:
            raise ValueError(f"Invalid n-gram bounds: min_n={min_n}, max_n={max_n}")
        if max_history <= 0:
            raise ValueError(f"max_history must be positive, got {max_history}")
        self.min_n = int(min_n)
        self.max_n = int(max_n)
        self.max_history = int(max_history)
        self._frames: dict[str, list[torch.Tensor]] = {}
        self._cb0: dict[str, list[int]] = {}

    def observe_committed(self, req_id: str, valid_frames: torch.Tensor) -> None:
        if valid_frames.ndim != 2 or valid_frames.shape[0] == 0:
            return
        cpu_frames = valid_frames.detach().to(device="cpu", dtype=torch.long)
        frame_hist = self._frames.setdefault(req_id, [])
        cb0_hist = self._cb0.setdefault(req_id, [])
        for row in cpu_frames.unbind(0):
            frame_hist.append(row.clone())
            cb0_hist.append(int(row[0].item()))
        overflow = len(cb0_hist) - self.max_history
        if overflow > 0:
            del frame_hist[:overflow]
            del cb0_hist[:overflow]

    def propose(
        self,
        req_id: str,
        max_drafts: int,
        *,
        last_hidden: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        _ = last_hidden
        if max_drafts <= 0:
            return None
        cb0 = self._cb0.get(req_id)
        frames = self._frames.get(req_id)
        if not cb0 or not frames or len(cb0) <= self.min_n:
            return None
        total = len(cb0)
        upper_n = min(self.max_n, total - 1)
        for n in range(upper_n, self.min_n - 1, -1):
            suffix = cb0[total - n :]
            for pos in range(total - n - 1, -1, -1):
                if cb0[pos : pos + n] == suffix:
                    start = pos + n
                    end = min(start + max_drafts, total)
                    if end > start:
                        return torch.stack(frames[start:end], dim=0)
        return None

    def remove_request(self, req_id: str) -> None:
        self._frames.pop(req_id, None)
        self._cb0.pop(req_id, None)

    def reset(self) -> None:
        self._frames.clear()
        self._cb0.clear()

    def committed_history(self, req_id: str) -> list[list[int]]:
        frames = self._frames.get(req_id, [])
        return [frame.tolist() for frame in frames]


class _CodePredictorProtocol(Protocol):
    small_to_mtp_projection: torch.nn.Module


class _TalkerModuleProtocol(Protocol):
    num_code_groups: int
    code_predictor: _CodePredictorProtocol

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor: ...

    def code_predictor_forward(
        self,
        input_ids: torch.Tensor,
        inputs_embeds: torch.Tensor,
        *,
        last_talker_hidden: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]: ...


class _OuterTalkerModelProtocol(Protocol):
    talker: _TalkerModuleProtocol
    tts_pad_embed: torch.Tensor
    _codec_codebook_size: int
    talker_config: object

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor: ...

    def mtp_frame_valid(self, layer0: torch.Tensor) -> torch.Tensor: ...

    def talker_preprocess_prefill(
        self,
        input_ids: torch.Tensor,
        input_embeds: torch.Tensor,
        payload: dict[str, object],
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, object]]: ...


def _resolve_residual_embeddings(predictor: object) -> Sequence[torch.nn.Module]:
    embeds = getattr(predictor, "_codec_embeds_list", None)
    if embeds is not None:
        return embeds
    embeds = getattr(predictor, "codec_embedding", None)
    if embeds is not None:
        return embeds
    inner = getattr(predictor, "model", None)
    embeds = getattr(inner, "codec_embedding", None) if inner is not None else None
    if embeds is not None:
        return embeds
    raise RuntimeError("Qwen3-Omni Talker code_predictor does not expose residual codec embeddings")


def embed_complete_frames(talker: _TalkerModuleProtocol, frames: torch.Tensor) -> torch.Tensor:
    """Compute summed RVQ frame embeddings matching ``code_predictor_forward``.

    Uses the same projection, dtype, and stack-then-sum order as
    ``proj_buf[:, 1:, :].sum(dim=1)`` so accepted draft inputs are bit-exact
    with ordinary single-step decoding.
    """
    if frames.ndim != 2:
        raise ValueError(f"Expected 2D [N, Q] frames tensor, got shape {tuple(frames.shape)}")
    num_frames, num_groups = frames.shape
    predictor = talker.code_predictor
    projection = getattr(predictor, "small_to_mtp_projection", None)
    layer0_raw = talker.embed_input_ids(frames[:, 0])
    dtype = getattr(predictor, "_model_dtype", None) or layer0_raw.dtype
    if num_frames == 0:
        return torch.empty((0, layer0_raw.shape[-1]), device=frames.device, dtype=dtype)
    layer0_emb = layer0_raw.to(dtype)
    if projection is not None:
        layer0_emb = projection(layer0_emb)
    parts = [layer0_emb]
    if num_groups > 1:
        residual_embeds = _resolve_residual_embeddings(predictor)
        if len(residual_embeds) < num_groups - 1:
            raise ValueError(
                f"Expected at least {num_groups - 1} residual codec embedding tables, got {len(residual_embeds)}"
            )
        for q in range(1, num_groups):
            emb_q = residual_embeds[q - 1](frames[:, q]).to(dtype)
            if projection is not None:
                emb_q = projection(emb_q)
            parts.append(emb_q)
    return torch.stack(parts, dim=1).sum(dim=1)


def _codec_connector_extra(vllm_config: VllmConfig) -> Mapping[str, object]:
    model_cfg = getattr(vllm_config, "model_config", None)
    connector_cfg = getattr(model_cfg, "stage_connector_config", None)
    if isinstance(connector_cfg, Mapping):
        extra = connector_cfg.get("extra", {})
    else:
        extra = getattr(connector_cfg, "extra", None) or {}
    return extra if isinstance(extra, Mapping) else {}


def validate_talker_spec_stage_config(vllm_config: VllmConfig) -> None:
    """Fail fast on unsupported Qwen3-Omni Talker speculative configurations."""
    spec_config = getattr(vllm_config, "speculative_config", None)
    if spec_config is None:
        return
    method = getattr(spec_config, "method", None)
    if method == "mtp":
        raise ValueError(
            "Qwen3-Omni Talker speculative decoding must not use method='mtp'; "
            "internal talker_mtp (code_predictor) is distinct from speculative decoding. "
            f"Use method={QWEN3_OMNI_TALKER_SPEC_METHOD!r}."
        )
    if method != QWEN3_OMNI_TALKER_SPEC_METHOD:
        raise ValueError(
            f"Unsupported Qwen3-Omni Talker speculative method {method!r}; "
            f"only {QWEN3_OMNI_TALKER_SPEC_METHOD!r} is supported."
        )
    num_spec = getattr(spec_config, "num_speculative_tokens", None)
    if not isinstance(num_spec, int) or num_spec <= 0:
        raise ValueError(
            f"Qwen3-Omni Talker speculative decoding requires positive num_speculative_tokens, got {num_spec!r}."
        )

    model_cfg = vllm_config.model_config
    if getattr(model_cfg, "async_chunk", False):
        raise ValueError(
            "Qwen3-Omni Talker speculative decoding currently supports full-payload mode only (async_chunk=False)."
        )
    session_mode = getattr(model_cfg, "session_mode", "turn")
    if session_mode != "turn":
        raise ValueError(
            f"Qwen3-Omni Talker speculative decoding supports turn mode only, got session_mode={session_mode!r}."
        )
    if getattr(vllm_config.scheduler_config, "async_scheduling", False):
        raise ValueError(
            "Qwen3-Omni Talker speculative decoding currently requires synchronous scheduling (async_scheduling=False)."
        )
    if getattr(vllm_config.cache_config, "enable_prefix_caching", False):
        raise ValueError("Qwen3-Omni Talker speculative decoding currently requires enable_prefix_caching=False.")
    parallel = vllm_config.parallel_config
    if (
        getattr(parallel, "tensor_parallel_size", 1) != 1
        or getattr(parallel, "pipeline_parallel_size", 1) != 1
        or getattr(parallel, "data_parallel_size", 1) != 1
    ):
        raise ValueError(
            "Qwen3-Omni Talker speculative decoding currently requires single-device execution "
            "(tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=1)."
        )
    subtalker_params = getattr(model_cfg, "subtalker_sampling_params", None)
    if not isinstance(subtalker_params, Mapping) or subtalker_params.get("do_sample") is not False:
        raise ValueError(
            "Qwen3-Omni Talker speculative decoding greedy milestone requires "
            "subtalker_sampling_params={'do_sample': False}."
        )
    extra = _codec_connector_extra(vllm_config)
    if extra.get("talker_first_audio") or extra.get("talker_compact_frames"):
        raise ValueError(
            "Qwen3-Omni Talker speculative decoding does not support talker_first_audio or talker_compact_frames."
        )


def validate_talker_spec_default_sampling_params(defaults: Mapping[str, object]) -> None:
    """Reject non-greedy or unsupported stage default_sampling_params at config merge."""
    raw_temp = defaults.get("temperature")
    if raw_temp is None:
        temperature = 0.0
    elif isinstance(raw_temp, (int, float)) and not isinstance(raw_temp, bool):
        temperature = float(raw_temp)
    else:
        raise ValueError(
            "Qwen3-Omni Talker speculative decoding requires numeric temperature=0.0 "
            f"in default_sampling_params; got {raw_temp!r}."
        )
    if temperature != 0.0:
        raise ValueError(
            "Qwen3-Omni Talker speculative decoding requires greedy default_sampling_params "
            f"(temperature=0.0); got temperature={temperature}."
        )
    neutral_checks = (
        ("repetition_penalty", 1.0),
        ("frequency_penalty", 0.0),
        ("presence_penalty", 0.0),
        ("min_tokens", 0),
        ("min_p", 0.0),
    )
    for key, neutral in neutral_checks:
        val = defaults.get(key)
        if val is not None and val != neutral:
            raise ValueError(
                "Qwen3-Omni Talker speculative decoding supports plain greedy default_sampling_params only; "
                f"got {key}={val!r}."
            )
    for key in ("logprobs", "prompt_logprobs", "structured_outputs"):
        if defaults.get(key) is not None:
            raise ValueError(
                "Qwen3-Omni Talker speculative decoding supports plain greedy default_sampling_params only; "
                f"got unsupported {key}."
            )
    for key in ("allowed_token_ids", "bad_words", "logit_bias"):
        if defaults.get(key):
            raise ValueError(
                "Qwen3-Omni Talker speculative decoding supports plain greedy default_sampling_params only; "
                f"got unsupported {key}."
            )


def validate_stage_speculative_sampling_params(
    request_id: str,
    sampling_params_list: Sequence[object],
    *,
    stage_vllm_configs: Sequence[object] = (),
    stage_configs: Sequence[object] = (),
    entry_stage_id: int = 0,
    final_stage_id: int = 0,
    resumable: bool = False,
) -> None:
    """Reject speculative-stage incompatible sampling params before worker admission."""
    max_stage = max(len(stage_vllm_configs), len(stage_configs))
    if max_stage == 0:
        return
    end_stage = max(entry_stage_id, final_stage_id)
    for stage_id in range(entry_stage_id, min(end_stage + 1, max_stage, len(sampling_params_list))):
        method: object = None
        if stage_id < len(stage_vllm_configs) and stage_vllm_configs[stage_id] is not None:
            spec_cfg = getattr(stage_vllm_configs[stage_id], "speculative_config", None)
            method = getattr(spec_cfg, "method", None)
        if method is None and stage_id < len(stage_configs) and stage_configs[stage_id] is not None:
            yaml_args = getattr(stage_configs[stage_id], "yaml_engine_args", None)
            spec_raw = yaml_args.get("speculative_config") if isinstance(yaml_args, Mapping) else None
            if isinstance(spec_raw, Mapping):
                method = spec_raw.get("method")
            elif spec_raw is not None:
                method = getattr(spec_raw, "method", None)
        if method == QWEN3_OMNI_TALKER_SPEC_METHOD:
            stage_params = sampling_params_list[stage_id]
            if isinstance(stage_params, SamplingParams):
                validate_talker_spec_request(request_id, stage_params, resumable=resumable)


def validate_talker_spec_request(req_id: str, sampling_params: SamplingParams, *, resumable: bool = False) -> None:
    """Reject stochastic or unsupported request sampling parameters at admission."""
    if is_warmup_request(req_id):
        return
    if resumable:
        raise ValueError(
            f"Qwen3-Omni Talker speculative decoding does not support resumable requests (req_id={req_id!r})."
        )
    temperature = float(sampling_params.temperature or 0.0)
    if temperature != 0.0:
        raise ValueError(
            "Qwen3-Omni Talker speculative decoding currently supports greedy decoding only "
            f"(temperature=0.0); request {req_id!r} set temperature={temperature}."
        )
    if (
        sampling_params.repetition_penalty != 1.0
        or sampling_params.frequency_penalty != 0.0
        or sampling_params.presence_penalty != 0.0
        or sampling_params.min_tokens != 0
        or sampling_params.logprobs is not None
        or sampling_params.prompt_logprobs is not None
        or sampling_params.allowed_token_ids
        or sampling_params.bad_words
        or sampling_params.logit_bias
        or sampling_params.min_p != 0.0
        or getattr(sampling_params, "structured_outputs", None) is not None
    ):
        raise ValueError(
            "Qwen3-Omni Talker speculative decoding supports plain greedy sampling only; "
            f"request {req_id!r} set an unsupported sampling modifier."
        )


@dataclass
class PendingTalkerDraft:
    anchor_position: int
    frames: torch.Tensor
    frame_embeds: torch.Tensor
    cb0_cpu: tuple[int, ...] = ()


@dataclass
class TalkerRequestState:
    req_id: str
    slot: int
    trailing_text_base: torch.Tensor | None = None
    tts_pad_embed: torch.Tensor | None = None
    text_cursor: int = 0
    prefill_consumed_text_tokens: int = 1
    num_processed_tokens: int = 0
    decode_started: bool = False
    last_codec_embed: torch.Tensor | None = None
    last_talker_hidden: torch.Tensor | None = None
    pending_draft: PendingTalkerDraft | None = None
    committed_token_count: int = 0
    max_tokens: int | None = None
    stop_token_ids: frozenset[int] = field(default_factory=frozenset)


@dataclass
class _PreparedStepEntry:
    batch_row: int
    req_idx: int
    req_id: str
    start: int
    n_tok: int
    num_computed: int
    is_prefill: bool
    prefill_finished: bool
    num_drafts: int
    valid_drafts: int
    draft: PendingTalkerDraft | None


@dataclass
class StepVerifyResult:
    sampled_token_ids: torch.Tensor
    accepted_lengths: list[int]
    num_sampled: torch.Tensor
    num_rejected: torch.Tensor
    committed_codes: torch.Tensor
    committed_valid: torch.Tensor
    committed_valid_cpu: list[list[bool]]
    last_committed_embeds: list[torch.Tensor | None]
    last_committed_hiddens: list[torch.Tensor | None]


def _resolve_stop_token_ids(model: _OuterTalkerModelProtocol, sampling_params: SamplingParams) -> frozenset[int]:
    stop_ids: set[int] = set()
    all_stop = getattr(sampling_params, "all_stop_token_ids", None)
    if all_stop:
        stop_ids.update(int(tid) for tid in all_stop)
    explicit_stop = getattr(sampling_params, "stop_token_ids", None)
    if explicit_stop:
        stop_ids.update(int(tid) for tid in explicit_stop)
    talker_cfg = getattr(model, "talker_config", None)
    codec_eos = getattr(talker_cfg, "codec_eos_token_id", None)
    if isinstance(codec_eos, int):
        stop_ids.add(codec_eos)
    return frozenset(stop_ids)


class Qwen3OmniTalkerSpecAdapter:
    """Talker-local state manager for draft embedding, verification, and rollback."""

    def __init__(
        self,
        model: _OuterTalkerModelProtocol,
        *,
        device: torch.device,
        max_model_len: int,
        proposer: TalkerFrameProposer | None = None,
        min_ngram: int = 1,
        max_ngram: int = 3,
    ) -> None:
        self.model = model
        self.device = device
        self.max_model_len = int(max_model_len)
        self.proposer: TalkerFrameProposer = (
            proposer if proposer is not None else NgramFrameProposer(min_n=min_ngram, max_n=max_ngram)
        )
        self.requests: dict[str, TalkerRequestState] = {}
        self.slot_to_req_id: dict[int, str] = {}
        self._prepared_batch: InputBatch | None = None
        self._prepared_entries: list[_PreparedStepEntry] = []

    @property
    def num_code_groups(self) -> int:
        return int(self.model.talker.num_code_groups)

    def _is_valid_codec(self, token_id: int) -> bool:
        return 0 <= token_id < int(self.model._codec_codebook_size)

    def register_request(self, req_idx: int, new_req_data: NewRequestData) -> None:
        req_id = new_req_data.req_id
        if is_warmup_request(req_id):
            return
        params = new_req_data.sampling_params
        if params is None:
            raise ValueError(f"Qwen3-Omni Talker request {req_id!r} is missing sampling_params")
        validate_talker_spec_request(req_id, params, resumable=bool(getattr(new_req_data, "resumable", False)))
        prior = self.slot_to_req_id.pop(req_idx, None)
        if prior is not None and prior != req_id:
            self.requests.pop(prior, None)
            self.proposer.remove_request(prior)
        stop_ids = _resolve_stop_token_ids(self.model, params)
        self.requests[req_id] = TalkerRequestState(
            req_id=req_id,
            slot=req_idx,
            max_tokens=params.max_tokens,
            stop_token_ids=stop_ids,
        )
        self.slot_to_req_id[req_idx] = req_id

    def remove_request(self, req_idx: int, req_id: str | None = None) -> None:
        resolved_id = req_id if req_id is not None else self.slot_to_req_id.get(req_idx)
        if self.slot_to_req_id.get(req_idx) == resolved_id:
            self.slot_to_req_id.pop(req_idx, None)
        if resolved_id is not None:
            self.requests.pop(resolved_id, None)
            self.proposer.remove_request(resolved_id)

    def reset_state(self) -> None:
        self.requests.clear()
        self.slot_to_req_id.clear()
        self._prepared_batch = None
        self._prepared_entries = []
        self.proposer.reset()

    def _text_step_at(
        self,
        req_state: TalkerRequestState,
        cursor: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        base = req_state.trailing_text_base
        if base is not None and 0 <= cursor < base.shape[0]:
            return base[cursor].to(device=device, dtype=dtype)
        pad = req_state.tts_pad_embed
        if pad is None:
            pad = self.model.tts_pad_embed
        return pad.reshape(-1).to(device=device, dtype=dtype)

    @staticmethod
    def _resolve_prompt_and_computed(
        input_batch: InputBatch,
        req_states: RequestState | None,
        batch_row: int,
        req_idx: int,
    ) -> tuple[int, int]:
        prompt_len: int | None = None
        num_computed: int | None = None
        if req_states is not None:
            pl_field = getattr(req_states, "prompt_len", None)
            pl_arr = getattr(pl_field, "np", pl_field)
            if pl_arr is not None:
                prompt_len = int(pl_arr[req_idx])
            nc_field = getattr(req_states, "num_computed_tokens_np", None)
            if nc_field is None:
                nc_field = getattr(req_states, "num_computed_tokens", None)
            nc_arr = getattr(nc_field, "np", nc_field)
            if nc_arr is not None:
                num_computed = int(nc_arr[req_idx])
        if prompt_len is None:
            prompt_len = int(input_batch.prefill_len_np[batch_row])
        if num_computed is None:
            num_computed = int(input_batch.num_computed_tokens_np[batch_row])
        return prompt_len, num_computed

    def prepare_step_inputs(
        self,
        input_batch: InputBatch,
        input_ids: torch.Tensor,
        embeds: torch.Tensor,
        buffers: list[dict[str, object]],
        req_states: RequestState | None = None,
    ) -> None:
        """Populate backbone inputs for prefill, ordinary decode, and speculative verification.

        Decode conditioning and pending candidate embeddings are read
        non-destructively; committed Talker state never mutates until
        ``commit_and_rollback`` runs after target verification.
        """
        entries: list[_PreparedStepEntry] = []
        drafts_per_req = input_batch.num_draft_tokens_per_req
        has_any_drafts = bool(
            input_batch.num_reqs > 0
            and (
                (drafts_per_req is not None and bool(np.any(drafts_per_req[: input_batch.num_reqs] > 0)))
                or (drafts_per_req is None and int(input_batch.num_draft_tokens) > 0)
            )
        )
        start_positions_cpu: list[int] | None = None
        if has_any_drafts:
            start_indices = input_batch.query_start_loc[: input_batch.num_reqs].long()
            start_positions_cpu = (
                input_batch.positions.index_select(0, start_indices).detach().to(device="cpu").tolist()
            )
        draft_check_scheduled: list[torch.Tensor] = []
        draft_check_expected: list[torch.Tensor] = []
        draft_check_reqs: list[str] = []

        for i in range(input_batch.num_reqs):
            req_id = input_batch.req_ids[i]
            if is_warmup_request(req_id):
                continue
            req_idx = int(input_batch.idx_mapping_np[i])
            req_state = self.requests.get(req_id)
            if req_state is None or req_state.slot != req_idx:
                raise RuntimeError(f"Missing Qwen3-Omni Talker speculative state for req={req_id!r} slot={req_idx}")
            start = int(input_batch.query_start_loc_np[i])
            n_tok = int(input_batch.num_scheduled_tokens[i])
            prompt_len, num_computed = self._resolve_prompt_and_computed(input_batch, req_states, i, req_idx)
            is_prefill = num_computed < prompt_len

            if is_prefill:
                buf = buffers[req_idx]
                payload: dict[str, object] = {k: v for k, v in buf.items() if isinstance(k, str)}
                raw_meta = payload.get("meta")
                meta: dict[str, object] = dict(raw_meta) if isinstance(raw_meta, Mapping) else {}
                meta["num_processed_tokens"] = num_computed
                payload["meta"] = meta
                payload["_omni_prompt_len"] = prompt_len
                payload["_omni_num_computed_tokens"] = num_computed
                payload["_omni_is_prefill"] = True

                ids_slice = input_ids[start : start + n_tok]
                emb_slice = embeds[start : start + n_tok]
                new_ids, new_emb, updates = self.model.talker_preprocess_prefill(ids_slice, emb_slice, payload)
                seg = min(n_tok, new_ids.shape[0])
                if new_ids is not ids_slice:
                    input_ids[start : start + seg].copy_(new_ids[:seg])
                if new_emb is not emb_slice:
                    embeds[start : start + seg].copy_(new_emb[:seg])

                hs_upd = updates.get("hidden_states")
                if isinstance(hs_upd, Mapping):
                    trailing = hs_upd.get("trailing_text")
                    if isinstance(trailing, torch.Tensor) and trailing.numel() > 0:
                        req_state.trailing_text_base = (
                            trailing.detach().reshape(-1, embeds.shape[-1]).to(device=embeds.device, dtype=embeds.dtype)
                        )
                emb_upd = updates.get("embed")
                if isinstance(emb_upd, Mapping):
                    pad_proj = emb_upd.get("tts_pad_projected")
                    if isinstance(pad_proj, torch.Tensor) and pad_proj.numel() > 0:
                        req_state.tts_pad_embed = (
                            pad_proj.detach().reshape(1, -1).to(device=embeds.device, dtype=embeds.dtype)
                        )
                meta_upd = updates.get("meta")
                if isinstance(meta_upd, Mapping) and meta_upd.get("prefill_consumed_text_tokens") is not None:
                    req_state.prefill_consumed_text_tokens = int(meta_upd["prefill_consumed_text_tokens"])

                entries.append(
                    _PreparedStepEntry(
                        batch_row=i,
                        req_idx=req_idx,
                        req_id=req_id,
                        start=start,
                        n_tok=n_tok,
                        num_computed=num_computed,
                        is_prefill=True,
                        prefill_finished=(num_computed + n_tok >= prompt_len),
                        num_drafts=0,
                        valid_drafts=0,
                        draft=None,
                    )
                )
                continue

            num_drafts = int(drafts_per_req[i]) if drafts_per_req is not None else max(0, n_tok - 1)
            if n_tok != num_drafts + 1:
                raise RuntimeError(
                    f"Decode span mismatch for req={req_id!r}: scheduled={n_tok}, num_drafts={num_drafts}"
                )
            if req_state.last_codec_embed is None:
                raise RuntimeError(f"Missing committed codec embedding before decode for req={req_id!r}")

            base_text = self._text_step_at(req_state, req_state.text_cursor, embeds.device, embeds.dtype)
            embeds[start].copy_((req_state.last_codec_embed.to(embeds.dtype) + base_text).to(embeds.dtype))

            active_draft: PendingTalkerDraft | None = None
            valid_drafts = 0
            if num_drafts > 0:
                assert start_positions_cpu is not None
                start_pos = int(start_positions_cpu[i])
                pending = req_state.pending_draft
                scheduled_ids = input_ids[start + 1 : start + 1 + num_drafts].to(torch.int64)
                if pending is None:
                    draft_check_scheduled.append(scheduled_ids)
                    draft_check_expected.append(torch.full_like(scheduled_ids, -1))
                    draft_check_reqs.append(req_id)
                    embeds[start + 1 : start + 1 + num_drafts].zero_()
                else:
                    if pending.anchor_position != start_pos:
                        raise RuntimeError(
                            f"Pending Talker draft anchor mismatch for req={req_id!r}: "
                            f"expected={pending.anchor_position} actual={start_pos}"
                        )
                    valid_drafts = min(int(pending.frames.shape[0]), num_drafts)
                    draft_frames = pending.frames[:valid_drafts]
                    draft_embeds = pending.frame_embeds[:valid_drafts]
                    expected_ids = torch.full((num_drafts,), -1, dtype=torch.int64, device=scheduled_ids.device)
                    expected_ids[:valid_drafts] = draft_frames[:, 0].to(device=scheduled_ids.device, dtype=torch.int64)
                    draft_check_scheduled.append(scheduled_ids)
                    draft_check_expected.append(expected_ids)
                    draft_check_reqs.append(req_id)
                    for offset in range(valid_drafts):
                        step_text = self._text_step_at(
                            req_state,
                            req_state.text_cursor + offset + 1,
                            embeds.device,
                            embeds.dtype,
                        )
                        embeds[start + 1 + offset].copy_(
                            (draft_embeds[offset].to(embeds.dtype) + step_text).to(embeds.dtype)
                        )
                    if valid_drafts < num_drafts:
                        embeds[start + 1 + valid_drafts : start + 1 + num_drafts].zero_()
                    cb0_cpu = (
                        pending.cb0_cpu[:valid_drafts]
                        if pending.cb0_cpu
                        else tuple(int(t) for t in draft_frames[:, 0].detach().to(device="cpu").tolist())
                    )
                    active_draft = PendingTalkerDraft(
                        anchor_position=start_pos,
                        frames=draft_frames,
                        frame_embeds=draft_embeds,
                        cb0_cpu=cb0_cpu,
                    )

            entries.append(
                _PreparedStepEntry(
                    batch_row=i,
                    req_idx=req_idx,
                    req_id=req_id,
                    start=start,
                    n_tok=n_tok,
                    num_computed=num_computed,
                    is_prefill=False,
                    prefill_finished=True,
                    num_drafts=num_drafts,
                    valid_drafts=valid_drafts,
                    draft=active_draft,
                )
            )

        if draft_check_scheduled:
            all_sched = torch.cat(draft_check_scheduled, dim=0)
            all_exp = torch.cat(draft_check_expected, dim=0)
            if not bool(torch.equal(all_sched, all_exp)):
                for req_id, sched_slice, exp_slice in zip(
                    draft_check_reqs, draft_check_scheduled, draft_check_expected, strict=True
                ):
                    if not bool(torch.equal(sched_slice, exp_slice)):
                        raise RuntimeError(
                            f"Scheduled draft CB0 tokens disagree with pending Talker draft for {req_id!r}"
                        )

        self._prepared_batch = input_batch
        self._prepared_entries = entries

    def verify_step(
        self,
        hidden_states: torch.Tensor,
        input_batch: InputBatch,
    ) -> StepVerifyResult:
        """Verify candidate RVQ frames greedily and return per-request acceptance counts."""
        if self._prepared_batch is not input_batch:
            raise RuntimeError("verify_step called without matching prepare_step_inputs batch")
        entries = self._prepared_entries
        device = hidden_states.device
        num_reqs = input_batch.num_reqs
        cu_logits = input_batch.cu_num_logits_np
        per_req_logits = np.diff(cu_logits[: num_reqs + 1])
        width = max(1, int(per_req_logits.max())) if num_reqs > 0 else 1
        num_groups = self.num_code_groups

        logits_hidden = hidden_states[input_batch.logits_indices]
        logits = self.model.compute_logits(logits_hidden)
        target_cb0_flat = logits.argmax(dim=-1)
        target_cb0_cpu = target_cb0_flat.detach().to(device="cpu").tolist()

        sampled_token_ids = torch.full((num_reqs, width), -1, dtype=torch.int64, device=device)
        num_sampled = torch.zeros((num_reqs,), dtype=torch.int32, device=device)
        num_rejected = torch.zeros((num_reqs,), dtype=torch.int32, device=device)
        committed_codes = torch.zeros((num_reqs, width, num_groups), dtype=torch.int64, device=device)
        committed_valid = torch.zeros((num_reqs, width), dtype=torch.bool, device=device)
        committed_valid_cpu: list[list[bool]] = [[False] * width for _ in range(num_reqs)]
        accepted_lengths = [0] * num_reqs
        last_embeds: list[torch.Tensor | None] = [None] * num_reqs
        last_hiddens: list[torch.Tensor | None] = [None] * num_reqs

        cb0_match_lens: dict[int, int] = {}
        req_cb0_slices: dict[int, torch.Tensor] = {}
        req_hidden_slices: dict[int, torch.Tensor] = {}

        pred_keys: list[tuple[int, int]] = []
        pred_cb0_ids: list[int] = []
        pred_hiddens: list[torch.Tensor] = []

        for entry_idx, entry in enumerate(entries):
            if entry.is_prefill and not entry.prefill_finished:
                continue
            lo = int(cu_logits[entry.batch_row])
            hi = int(cu_logits[entry.batch_row + 1])
            req_cb0 = target_cb0_flat[lo:hi]
            req_cb0_list = target_cb0_cpu[lo:hi]
            req_hid = logits_hidden[lo:hi]
            req_cb0_slices[entry_idx] = req_cb0
            req_hidden_slices[entry_idx] = req_hid
            req_state = self.requests[entry.req_id]

            cb0_match = 0
            if entry.valid_drafts > 0:
                assert entry.draft is not None
                draft_cb0 = entry.draft.cb0_cpu
                for offset in range(entry.valid_drafts):
                    t_id = int(req_cb0_list[offset])
                    if (
                        t_id == int(draft_cb0[offset])
                        and self._is_valid_codec(t_id)
                        and t_id not in req_state.stop_token_ids
                    ):
                        cb0_match += 1
                    else:
                        break
            cb0_match_lens[entry_idx] = cb0_match
            eval_len = cb0_match + 1
            for offset in range(eval_len):
                t_id = int(req_cb0_list[offset])
                if self._is_valid_codec(t_id) and t_id not in req_state.stop_token_ids:
                    pred_keys.append((entry_idx, offset))
                    pred_cb0_ids.append(t_id)
                    pred_hiddens.append(req_hid[offset])

        predicted_frames: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
        if pred_keys:
            cb0_tensor = torch.tensor(pred_cb0_ids, dtype=torch.long, device=device)
            emb_tensor = self.model.talker.embed_input_ids(cb0_tensor)
            hid_tensor = torch.stack(pred_hiddens, dim=0).unsqueeze(1)
            codes_out, summed_out = self.model.talker.code_predictor_forward(
                cb0_tensor.unsqueeze(1),
                emb_tensor,
                last_talker_hidden=hid_tensor,
            )
            codes_2d = codes_out.squeeze(-1).to(dtype=torch.int64)
            summed_2d = summed_out.squeeze(1)
            for idx, key in enumerate(pred_keys):
                predicted_frames[key] = (codes_2d[idx], summed_2d[idx])

        compare_keys: list[tuple[int, int]] = []
        compare_pred_rows: list[torch.Tensor] = []
        compare_draft_rows: list[torch.Tensor] = []
        for entry_idx, entry in enumerate(entries):
            if entry.is_prefill and not entry.prefill_finished:
                continue
            cb0_match = cb0_match_lens[entry_idx]
            if entry.valid_drafts > 0 and cb0_match > 0:
                assert entry.draft is not None
                draft_frames = entry.draft.frames.to(device=device, dtype=torch.int64)
                for offset in range(cb0_match):
                    pred = predicted_frames.get((entry_idx, offset))
                    if pred is not None:
                        compare_keys.append((entry_idx, offset))
                        compare_pred_rows.append(pred[0])
                        compare_draft_rows.append(draft_frames[offset])

        frame_matches: dict[tuple[int, int], bool] = {}
        if compare_keys:
            matched_flags = (
                (torch.stack(compare_pred_rows, dim=0) == torch.stack(compare_draft_rows, dim=0))
                .all(dim=-1)
                .detach()
                .to(device="cpu")
                .tolist()
            )
            for key, matched in zip(compare_keys, matched_flags, strict=True):
                frame_matches[key] = bool(matched)

        for entry_idx, entry in enumerate(entries):
            row = entry.batch_row
            if entry.is_prefill and not entry.prefill_finished:
                continue
            req_cb0 = req_cb0_slices[entry_idx]
            req_hid = req_hidden_slices[entry_idx]
            cb0_match = cb0_match_lens[entry_idx]

            accepted = 0
            if entry.valid_drafts > 0:
                for offset in range(cb0_match):
                    if frame_matches.get((entry_idx, offset), False):
                        accepted += 1
                    else:
                        break

            n_commit = accepted + 1
            n_reject = entry.num_drafts - accepted
            accepted_lengths[row] = accepted
            num_sampled[row] = n_commit
            num_rejected[row] = n_reject
            sampled_token_ids[row, :n_commit] = req_cb0[:n_commit]

            for offset in range(n_commit):
                pred = predicted_frames.get((entry_idx, offset))
                if pred is not None:
                    committed_codes[row, offset] = pred[0]
                    committed_valid[row, offset] = True
                    committed_valid_cpu[row][offset] = True
                else:
                    committed_codes[row, offset].zero_()
                    committed_codes[row, offset, 0] = req_cb0[offset]
                    committed_valid[row, offset] = False
                    committed_valid_cpu[row][offset] = False

            last_pred = predicted_frames.get((entry_idx, n_commit - 1))
            last_embeds[row] = last_pred[1].detach().clone() if last_pred is not None else None
            last_hiddens[row] = req_hid[n_commit - 1].detach().clone()

        return StepVerifyResult(
            sampled_token_ids=sampled_token_ids,
            accepted_lengths=accepted_lengths,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
            committed_codes=committed_codes,
            committed_valid=committed_valid,
            committed_valid_cpu=committed_valid_cpu,
            last_committed_embeds=last_embeds,
            last_committed_hiddens=last_hiddens,
        )

    def commit_and_rollback(
        self,
        result: StepVerifyResult,
        input_batch: InputBatch,
        buffers: list[dict[str, object]],
    ) -> dict[str, torch.Tensor]:
        """Commit accepted Talker state and discard all rejected provisional state."""
        if self._prepared_batch is not input_batch:
            raise RuntimeError("commit_and_rollback called without matching prepared batch")
        entries = self._prepared_entries
        self._prepared_batch = None
        self._prepared_entries = []

        counts = result.num_sampled.detach().to(device="cpu").tolist()
        any_valid = any(
            any(result.committed_valid_cpu[entry.batch_row][: int(counts[entry.batch_row])])
            for entry in entries
            if int(counts[entry.batch_row]) > 0
        )
        codes_cpu = result.committed_codes.detach().to(device="cpu") if any_valid else None

        for entry in entries:
            row = entry.batch_row
            req_state = self.requests[entry.req_id]
            req_state.pending_draft = None
            n_commit = int(counts[row])

            if entry.is_prefill:
                req_state.num_processed_tokens = entry.num_computed + entry.n_tok
                if entry.prefill_finished and n_commit > 0:
                    req_state.committed_token_count += n_commit
                    req_state.last_talker_hidden = result.last_committed_hiddens[row]
                    req_state.last_codec_embed = result.last_committed_embeds[row]
                    if codes_cpu is not None and result.committed_valid_cpu[row][0]:
                        self.proposer.observe_committed(entry.req_id, codes_cpu[row, 0:1])
            else:
                if not req_state.decode_started:
                    req_state.decode_started = True
                    req_state.num_processed_tokens = req_state.prefill_consumed_text_tokens
                req_state.text_cursor += n_commit
                req_state.num_processed_tokens += n_commit
                req_state.committed_token_count += n_commit
                req_state.last_talker_hidden = result.last_committed_hiddens[row]
                req_state.last_codec_embed = result.last_committed_embeds[row]
                if codes_cpu is not None and n_commit > 0:
                    valid_offsets = [off for off in range(n_commit) if result.committed_valid_cpu[row][off]]
                    if valid_offsets:
                        self.proposer.observe_committed(
                            entry.req_id,
                            codes_cpu[row, valid_offsets],
                        )

            buf = buffers[entry.req_idx]
            meta = buf.setdefault("meta", {})
            if isinstance(meta, dict):
                meta["num_processed_tokens"] = req_state.num_processed_tokens
                meta["decode_flag"] = req_state.decode_started
                meta["text_cursor"] = req_state.text_cursor
            if req_state.last_talker_hidden is not None:
                hs = buf.setdefault("hidden_states", {})
                if isinstance(hs, dict):
                    hs["last"] = req_state.last_talker_hidden.unsqueeze(0)

        return {_SNAPSHOT_CODES_KEY: result.committed_codes}

    def propose_next_drafts(
        self,
        input_batch: InputBatch,
        num_sampled: torch.Tensor,
        max_drafts: int,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Propose complete candidate RVQ frames for the next step.

        Stores candidate full-frame tensors and summed embeddings inside each
        request's adapter state and returns ``(batch_rows, cb0_draft_matrix)``
        padded with ``-1`` for the shared MRv2 runner's ``draft_tokens`` table.
        """
        if max_drafts <= 0 or input_batch.num_reqs <= 0:
            return None
        first_logits = input_batch.logits_indices[input_batch.cu_num_logits[: input_batch.num_reqs].long()]
        first_positions_t = input_batch.positions[first_logits].to(dtype=torch.int64)
        stacked = torch.stack([num_sampled[: input_batch.num_reqs].to(dtype=torch.int64), first_positions_t], dim=0)
        stacked_cpu = stacked.detach().to(device="cpu").tolist()
        counts = stacked_cpu[0]
        first_positions = stacked_cpu[1]

        rows: list[int] = []
        cb0_raw_rows: list[list[int]] = []
        active_width = 0
        for i in range(input_batch.num_reqs):
            req_id = input_batch.req_ids[i]
            if is_warmup_request(req_id):
                continue
            req_state = self.requests.get(req_id)
            if req_state is None:
                continue
            req_state.pending_draft = None
            n_commit = int(counts[i])
            if n_commit <= 0 or req_state.last_codec_embed is None:
                continue
            anchor_pos = int(first_positions[i]) + n_commit
            max_len_budget = self.max_model_len - anchor_pos - 1
            if req_state.max_tokens is not None:
                max_tok_budget = req_state.max_tokens - req_state.committed_token_count - 1
            else:
                max_tok_budget = max_drafts
            cap = min(max_drafts, max_len_budget, max_tok_budget)
            if cap <= 0:
                continue
            proposed = self.proposer.propose(req_id, cap, last_hidden=req_state.last_talker_hidden)
            if proposed is None or proposed.ndim != 2 or proposed.shape[0] == 0:
                continue
            trimmed = proposed[:cap]
            if trimmed.shape[1] != self.num_code_groups:
                raise ValueError(f"Proposer returned {trimmed.shape[1]} codebooks, expected {self.num_code_groups}")
            cb0_list = [int(token_id) for token_id in trimmed[:, 0].detach().to(device="cpu").tolist()]
            frames = trimmed.to(device=self.device, dtype=torch.long)
            frame_embeds = embed_complete_frames(self.model.talker, frames)
            req_state.pending_draft = PendingTalkerDraft(
                anchor_position=anchor_pos,
                frames=frames,
                frame_embeds=frame_embeds,
                cb0_cpu=tuple(cb0_list),
            )
            active_width = max(active_width, len(cb0_list))
            rows.append(i)
            cb0_raw_rows.append(cb0_list)

        if not rows or active_width <= 0:
            return None
        cb0_rows = [cb0_list + [-1] * (active_width - len(cb0_list)) for cb0_list in cb0_raw_rows]
        row_tensor = torch.tensor(rows, dtype=torch.long, device=num_sampled.device)
        cb0_tensor = torch.tensor(cb0_rows, dtype=torch.int32, device=num_sampled.device)
        return row_tensor, cb0_tensor

    @staticmethod
    def finalize_codec_snapshot(
        payload: dict[str, object],
        num_sampled: list[int],
    ) -> RequestOutputSnapshot:
        """Build CPU-owned per-request ``codes.audio`` payloads for committed rows only."""
        codes = payload.get(_SNAPSHOT_CODES_KEY)
        if not isinstance(codes, torch.Tensor):
            return RequestOutputSnapshot([None] * len(num_sampled))
        if codes.device.type != "cpu":
            raise RuntimeError("Qwen3-Omni Talker speculative snapshot finalized before D2H")
        inter_stage: list[dict[str, torch.Tensor] | None] = []
        for idx, count in enumerate(num_sampled):
            if count > 0:
                inter_stage.append({"codes.audio": codes[idx, :count].clone()})
            else:
                inter_stage.append(None)
        return RequestOutputSnapshot(inter_stage)
