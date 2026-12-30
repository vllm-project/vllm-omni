# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Adapted from:
# https://huggingface.co/openbmb/MiniCPM-o-4_5/blob/main/modeling_minicpmo.py
#
# Copyright 2025 The OpenBMB Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import threading
from collections.abc import Callable, Iterable, Mapping
from contextlib import suppress
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.model_executor.models.interfaces import SupportsEagle3, SupportsMRoPE, SupportsMultiModal, SupportsPP
from vllm.model_executor.models.utils import init_vllm_registered_model, maybe_prefix
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.sequence import IntermediateTensors
from vllm.v1.outputs import SamplerOutput

from vllm_omni.data_entry_keys import register_immutable_cpu_tensor
from vllm_omni.model_executor.common.streaming_slice import (
    VirtualPaddedPrompt,
    optional_int,
    resolve_preprocess_phase,
    slice_streaming_step_inputs,
)
from vllm_omni.model_executor.duplex_action_capture import (
    CaptureStep,
    DuplexActionCaptureProducer,
    capture_log,
    capture_log1m,
    masked_log_softmax,
)
from vllm_omni.model_executor.duplex_sampling import DuplexSamplingRow
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.policy import (
    APPEND_TEXT_TOKEN_IDS_KEY,
    INTERRUPTION_KEY,
    MiniCPMO45DuplexPolicy,
    record_turn_sample,
)
from vllm_omni.model_executor.models.minicpmo_4_5.handoff import caches_turn_outputs
from vllm_omni.model_executor.models.minicpmo_4_5.live.encoder import (
    LIVE_AUDIO_KEY,
    LIVE_ENCODER_KEY,
    LiveEncoderState,
    apply_live_audio,
    live_preempted_rows,
)
from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni_llm import (
    MiniCPMO45OmniLLMDummyInputsBuilder,
    MiniCPMO45OmniLLMForConditionalGeneration,
    MiniCPMO45OmniLLMMultiModalProcessor,
    MiniCPMO45OmniLLMProcessingInfo,
    MiniCPMOConfig,
)
from vllm_omni.model_executor.models.output_templates import OmniOutput
from vllm_omni.model_executor.models.utils import add_prefix_to_loaded_weights
from vllm_omni.platforms import current_omni_platform
from vllm_omni.protocol.duplex.action_records import ACTION_FORCED, ACTION_REEMIT, ACTION_SAMPLED, build_unit_payload
from vllm_omni.utils.device_copy import index_to_device, to_device_nonblocking

from .duplex.duplex_prompt_snapshot import pack_duplex_prompt_ids, unpack_duplex_prompt_ids

logger = init_logger(__name__)

# The Thinker stage, where the duplex action-capture payloads are sampled.
_CAPTURE_STAGE_ID = 0
_CAPTURE_STREAMS = (
    {"name": "boundary", "stage": _CAPTURE_STAGE_ID, "modality": "audio"},
    {"name": "content", "stage": _CAPTURE_STAGE_ID, "modality": "audio"},
)
# Stage-0 repetition penalty, applied to the history window after the forbidden mask.
_REPETITION_PENALTY = 1.05


def _elide_duplex_prompt_rows(ledger: dict[str, Any], batch: Any, req_states: Any, infos: list[Any]) -> None:
    """Keep the native Talker's own-token ledger, omitting only pure prompt spans."""
    prompt_lens = getattr(getattr(req_states, "prompt_len", None), "np", None)
    if prompt_lens is None or len(infos) != getattr(batch, "num_reqs", 0):
        return
    if not all(
        hasattr(batch, key)
        for key in (
            "idx_mapping_np",
            "query_start_loc_np",
            "is_prefilling_np",
            "prefill_len_np",
            "num_computed_prefill_tokens_np",
            "num_scheduled_tokens",
        )
    ):
        return

    # InputBatch is in scheduled order. Only the prompt lengths use request slots.
    # Preemption can extend the prefill with already generated tokens, whose
    # rows are still needed by _native_duplex_forwarded_hidden_rows.
    omit = []
    for i, info in enumerate(infos):
        duplex = info.get("duplex") if isinstance(info, dict) else None
        prompt_len = int(prompt_lens[batch.idx_mapping_np[i]])
        omit.append(
            bool(batch.is_prefilling_np[i])
            and isinstance(duplex, dict)
            and duplex.get("data_plane") is True
            and "minicpmo_live" not in info
            and LIVE_AUDIO_KEY not in info
            and LIVE_ENCODER_KEY not in info
            and int(batch.prefill_len_np[i]) == prompt_len
            and int(batch.num_computed_prefill_tokens_np[i]) + int(batch.num_scheduled_tokens[i]) <= prompt_len
        )
    if not any(omit):
        return

    # Lists have one local tensor per request. The async runner must never
    # slice a retained decode or replay tensor by its global token offset again.
    spans = []
    for i, skip in enumerate(omit):
        start = int(batch.query_start_loc_np[i])
        spans.append(None if skip else slice(start, start + int(batch.num_scheduled_tokens[i])))
    for key, rows in ledger.items():
        empty = _cached_empty_ledger_tensor(tuple(rows.shape[1:]), rows.dtype)
        ledger[key] = [empty if span is None else rows[span] for span in spans]


_EMPTY_U8_TENSOR = register_immutable_cpu_tensor(torch.empty(0, dtype=torch.uint8, device="cpu"))
_CONSTANT_LOCK = threading.Lock()
_EMPTY_LEDGER_TENSOR_CACHE: dict[tuple[tuple[int, ...], torch.dtype], torch.Tensor] = {}
_SPECIAL_TOKEN_ID_TENSOR_CACHE: dict[int, torch.Tensor] = {}


def _cached_empty_ledger_tensor(tail_shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    cache_key = (tail_shape, dtype)
    cached = _EMPTY_LEDGER_TENSOR_CACHE.get(cache_key)
    if cached is None:
        cached = torch.empty((0, *tail_shape), dtype=dtype, device="cpu")
        with _CONSTANT_LOCK:
            if cache_key in _EMPTY_LEDGER_TENSOR_CACHE:
                return _EMPTY_LEDGER_TENSOR_CACHE[cache_key]
            if len(_EMPTY_LEDGER_TENSOR_CACHE) < 128:
                _EMPTY_LEDGER_TENSOR_CACHE[cache_key] = register_immutable_cpu_tensor(cached)
    return cached


def _cached_special_token_tensor(value: int) -> torch.Tensor:
    cached = _SPECIAL_TOKEN_ID_TENSOR_CACHE.get(value)
    if cached is None:
        cached = torch.tensor([value], dtype=torch.long, device="cpu")
        with _CONSTANT_LOCK:
            if value in _SPECIAL_TOKEN_ID_TENSOR_CACHE:
                return _SPECIAL_TOKEN_ID_TENSOR_CACHE[value]
            if len(_SPECIAL_TOKEN_ID_TENSOR_CACHE) < 1024:
                _SPECIAL_TOKEN_ID_TENSOR_CACHE[value] = register_immutable_cpu_tensor(cached)
    return cached


def _pack_virtual_padded_prompt_ids(prompt: VirtualPaddedPrompt) -> bytes | None:
    """Pack a ``VirtualPaddedPrompt`` directly to little-endian int32 bytes in O(suffix_len)."""
    if prompt.prompt_len <= 0:
        return b""
    pad_len = prompt.pad_len
    suffix_ids = prompt.suffix_token_ids[: prompt.prompt_len - pad_len]
    packed_suffix = pack_duplex_prompt_ids(suffix_ids)
    if not isinstance(packed_suffix, bytes):
        return None
    if pad_len <= 0:
        return packed_suffix
    packed_pad = pack_duplex_prompt_ids([prompt.pad_token_id])
    if not isinstance(packed_pad, bytes):
        return None
    return packed_pad * pad_len + packed_suffix


def _duplex_row_outputs(
    request_infos: list[Any],
    *,
    completes_prefill: Iterable[bool],
    pack_prompt_ids: bool = False,
    include_prompt_token_ids: bool = True,
) -> dict[str, Any]:
    """Build the per-row duplex handoff metadata for Thinker outputs."""
    duplex_rows = []
    for req_info in request_infos:
        duplex_info = req_info.get("duplex") if isinstance(req_info, dict) else None
        duplex_rows.append(duplex_info if isinstance(duplex_info, dict) else {})

    outputs: dict[str, Any] = {}
    # Row-local snapshots replace the previous append's value, including when
    # audio follows text on the same resumable scheduler request.
    outputs["duplex_text_input"] = [info.get("text_input") is True for info in duplex_rows]
    outputs["duplex_explicit_reply"] = [info.get("duplex_explicit_reply") is True for info in duplex_rows]
    outputs[INTERRUPTION_KEY] = [info.get(INTERRUPTION_KEY) is True for info in duplex_rows]
    # Wire multimodal metadata accepts tensors only. Publish the host identity
    # with prefill; the orchestrator retains it until this unit finishes.
    if any(info.get("data_plane") is True for info in duplex_rows):
        item_id_tensors = []
        for duplex_info, row_finished_prefill in zip(duplex_rows, completes_prefill, strict=True):
            if (
                row_finished_prefill
                and isinstance(payload := duplex_info.get("payload"), dict)
                and (item_id := payload.get("realtime_item_id"))
            ):
                encoded = str(item_id).encode("utf-8")
                item_id_tensors.append(torch.frombuffer(bytearray(encoded), dtype=torch.uint8))
            else:
                item_id_tensors.append(_EMPTY_U8_TENSOR)
        outputs["meta"] = {"duplex_input_item_id_utf8": item_id_tensors}
    if include_prompt_token_ids:
        prompt_rows = []
        for duplex_info in duplex_rows:
            prompt_token_ids = duplex_info.get("duplex_prompt_token_ids")
            # This is a complete per-handoff snapshot, not a generated
            # tensor delta. Keep it as row-local metadata so output
            # accumulation replaces the previous value instead of
            # attempting to concatenate variable-length prompts.
            if isinstance(prompt_token_ids, bytes):
                snapshot = prompt_token_ids if pack_prompt_ids else unpack_duplex_prompt_ids(prompt_token_ids)
            elif isinstance(prompt_token_ids, list):
                if pack_prompt_ids:
                    cached = duplex_info.get("_duplex_prompt_token_ids_packed")
                    if (
                        isinstance(cached, tuple)
                        and len(cached) == 3
                        and cached[0] is prompt_token_ids
                        and cached[1] == tuple(prompt_token_ids)
                        and isinstance(cached[2], bytes)
                    ):
                        snapshot = cached[2]
                    else:
                        snapshot = pack_duplex_prompt_ids(prompt_token_ids)
                else:
                    snapshot = list(prompt_token_ids)
            else:
                snapshot = None
            prompt_rows.append(snapshot)
        if any(row is not None for row in prompt_rows):
            outputs["duplex_prompt_token_ids"] = prompt_rows

    special_rows = [
        info if isinstance(info := duplex_info.get("special_token_ids"), dict) else {} for duplex_info in duplex_rows
    ]
    special_values: dict[str, int] = {}
    for special in special_rows:
        for key, value in special.items():
            if isinstance(key, str) and isinstance(value, int) and value >= 0:
                special_values.setdefault(key, value)
    if special_values:
        # These are tokenizer constants. A row whose append built no unit has
        # none on MRv2, and a None entry would stay in that request's
        # accumulated metadata over the values later appends publish.
        # Host tensors: every consumer reads them on the host, and a pageable
        # host->device copy per row and key would wait for the whole forward.
        outputs.setdefault("meta", {}).update(
            {
                key: [
                    _cached_special_token_tensor(value if isinstance(value, int) and value >= 0 else constant)
                    for value in (special.get(key) for special in special_rows)
                ]
                for key, constant in sorted(special_values.items())
            }
        )
    return outputs


@dataclass(slots=True)
class _MiniCPMO45PendingSamples:
    """A deferred Stage-0 duplex step awaiting its host commit."""

    host: torch.Tensor
    event: Any
    row_idxs: list[int]
    stage2: list[bool]
    rewinds: dict[int, Callable[[], None]]
    token_ids: dict[str, int]
    row_sessions: dict[int, str] | None
    row_payloads: dict[int, dict[str, Any]] | None


def _generator_rewind(generator: torch.Generator) -> Callable[[], None]:
    """A call that puts ``generator`` back where it stands now: its Philox offset, else its full state."""
    try:
        offset = generator.get_offset()
        return lambda: generator.set_offset(offset)
    except RuntimeError:  # not a Philox generator (CPU)
        state = generator.get_state()
        return lambda: generator.set_state(state)


def _side_channel_column(chunks: dict[int, torch.Tensor], count: int) -> list[Any]:
    """The per-position slices a draw filled its side channel with, as one host read."""
    return torch.stack([chunks[position] for position in range(count)]).reshape(-1).tolist()


def _passthrough_preprocess(
    model: Any,
    input_ids: torch.Tensor,
    input_embeds: torch.Tensor | None,
    updates: dict[str, object] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, object]]:
    embeds = input_embeds if input_embeds is not None else model.get_input_embeddings(input_ids)
    return input_ids, embeds, updates if updates is not None else {}


def _preprocess_duplex_append(
    model: Any,
    *,
    input_ids: torch.Tensor,
    input_embeds: torch.Tensor | None,
    duplex: dict[str, Any],
    req_id: Any,
    prompt_len_meta: int | None,
    token_offset: int,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, object]]:
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0 import (
        _UnrecoverableWindowError,
        align_first_stage0_header,
        record_stage0_replay_snapshot,
        recover_preempted_stage0_prompt,
    )

    helper = model._duplex_data_plane_helper()
    session_id = str(duplex.get("session_id") or "")
    payload = duplex.get("payload")
    if not session_id or not isinstance(payload, dict):
        return _passthrough_preprocess(
            model, input_ids, input_embeds, {"duplex": {"prefill_success": False, "reason": "bad_duplex_payload"}}
        )

    # A deferred sample of this session updates the latches its append reads.
    model._commit_minicpmo45_duplex_pending_samples(session_ids={session_id})
    state = model._minicpmo45_duplex_session_state(helper, session_id, duplex)
    if req_id is not None:
        # Own the session from its first append: MRv2 samples no partial
        # prefill row, so a request cancelled mid-prefill never reaches
        # prepare_duplex_sampling and on_requests_finished must still free it.
        model._minicpmo45_duplex_request_session_map()[str(req_id)] = session_id

    prefill_kwargs = model._minicpmo45_duplex_prefill_kwargs(duplex, payload)
    seq = prefill_kwargs["seq"]
    result = helper.take_staged_prefill(state, prefill_kwargs["epoch"], seq)
    if result is None:  # not built by this step's preprocess_batch
        audio_waveform = helper._decode_audio_payload(payload)
        try:
            prefill_kwargs.update(helper.frame_kwargs(duplex, payload))
        except ValueError as exc:
            return _passthrough_preprocess(
                model, input_ids, input_embeds, {"duplex": {"prefill_success": False, "reason": str(exc)}}
            )
        result = helper._stage_prefill_embeddings_only(state, audio_waveform, **prefill_kwargs)

    update_result = dict(result)
    update_result["duplex_explicit_reply"] = (
        duplex.get("final") is True and payload.get("_native_explicit_reply") is True
    )
    if result.get("stage0_window_replaced") is True:
        window = duplex.get("stage0_window", {})
        logger.info(
            "MiniCPM-o Stage-0 window replaced: mode=%s drop_units=%s tokens=%s seq=%s",
            window.get("mode"),
            window.get("drop_units"),
            result.get("num_input_tokens"),
            seq,
        )
    update_result.pop("inputs_embeds", None)
    if result.get("success") is not True:
        failure_updates: dict[str, object] = {"duplex": update_result}
        if error := result.get("request_error"):
            failure_updates["request_error"] = error
        return _passthrough_preprocess(model, input_ids, input_embeds, failure_updates)

    if input_embeds is not None:
        target_dtype = input_embeds.dtype
    else:
        cached_dtype = helper._token_embedding_dtype() if hasattr(helper, "_token_embedding_dtype") else None
        target_dtype = cached_dtype if cached_dtype is not None else model.get_input_embeddings(input_ids[:1]).dtype
    suffix_embeds = result["inputs_embeds"].to(device=input_ids.device, dtype=target_dtype)
    suffix_token_ids = list(result.get("input_token_ids") or [])
    prompt_len = prompt_len_meta if prompt_len_meta is not None else int(suffix_embeds.shape[0])

    if (
        token_offset == 0
        and seq is not None
        and seq > 1
        and (state.replay_inputs or duplex.get("stage0_window", {}).get("tail_rollback", {}).get("in_place"))
        and suffix_embeds.shape[0] < prompt_len
        and not result.get("stage0_window_replaced")
    ):
        try:
            recovered = recover_preempted_stage0_prompt(
                helper,
                state,
                duplex,
                prompt_len=prompt_len,
                device=input_ids.device,
                dtype=target_dtype,
            )
        except _UnrecoverableWindowError as exc:
            return _passthrough_preprocess(model, input_ids, input_embeds, {"request_error": str(exc)})
        if recovered is not None:
            suffix_embeds, suffix_token_ids = recovered

    pad_token_id = helper.stage_padding_token_id()
    cached_pad: torch.Tensor | None = None

    def pad_embed_fn() -> torch.Tensor:
        nonlocal cached_pad
        if cached_pad is None:
            if hasattr(helper, "_embed_token"):
                cached_pad = helper._embed_token(pad_token_id).to(device=input_ids.device, dtype=suffix_embeds.dtype)
            else:
                pad_id = torch.tensor([pad_token_id], dtype=input_ids.dtype, device=input_ids.device)
                cached_pad = model.get_input_embeddings(pad_id).to(dtype=suffix_embeds.dtype)
        return cached_pad

    raw_start = duplex.get("open_input_start")
    start = raw_start if isinstance(raw_start, int) and not isinstance(raw_start, bool) else None
    first_header = (
        seq == 1
        and state.window_enabled
        and start is not None
        and not duplex.get("stage0_window", {}).get("replay_cut")
    )
    header_padding = 0
    if first_header:
        suffix_embeds, suffix_token_ids, header_padding = align_first_stage0_header(
            state,
            embeds=suffix_embeds,
            token_ids=suffix_token_ids,
            prompt_len=prompt_len,
            start=start,
            pad_token_id=pad_token_id,
            pad_embed_fn=pad_embed_fn,
        )
    if prompt_len < int(suffix_embeds.shape[0]):
        logger.warning(
            "MiniCPM-o duplex append produced %d embeddings but the scheduler "
            "reserved only %d prompt slots; the tail will be truncated. "
            "Increase the duplex scheduler token budget.",
            int(suffix_embeds.shape[0]),
            prompt_len,
        )

    prompt = VirtualPaddedPrompt(
        suffix_embeds=suffix_embeds,
        suffix_token_ids=suffix_token_ids,
        prompt_len=prompt_len,
        pad_token_id=pad_token_id,
    )
    record_stage0_replay_snapshot(
        state,
        duplex,
        prompt,
        seq=seq,
        start=start,
        first_header=first_header,
        header_padding=header_padding,
        pad_embed_fn=pad_embed_fn,
    )

    sliced = slice_streaming_step_inputs(
        prompt,
        input_ids=input_ids,
        token_offset=token_offset,
        pad_embed_fn=pad_embed_fn,
        embed_tokens=model.get_input_embeddings,
    )
    if sliced is None:
        return _passthrough_preprocess(model, input_ids, input_embeds, {"duplex": update_result})
    req_input_ids, req_embeds = sliced
    if getattr(model, "_emits_downstream_latent", True):
        if (
            getattr(model, "_colocated_npu_duplex", False) is True
            or getattr(model, "_pack_duplex_prompt_ids", False) is True
        ):
            packed_prompt = _pack_virtual_padded_prompt_ids(prompt)
            if packed_prompt is not None:
                update_result["duplex_prompt_token_ids"] = packed_prompt
            else:
                prompt_ids = prompt.materialize_token_ids()
                update_result["duplex_prompt_token_ids"] = prompt_ids
                packed_prompt = pack_duplex_prompt_ids(prompt_ids)
                if isinstance(packed_prompt, bytes):
                    update_result["_duplex_prompt_token_ids_packed"] = (prompt_ids, tuple(prompt_ids), packed_prompt)
        else:
            update_result["duplex_prompt_token_ids"] = prompt.materialize_token_ids()
    return req_input_ids, req_embeds, {"duplex": update_result}


@MULTIMODAL_REGISTRY.register_processor(
    MiniCPMO45OmniLLMMultiModalProcessor,
    info=MiniCPMO45OmniLLMProcessingInfo,
    dummy_inputs=MiniCPMO45OmniLLMDummyInputsBuilder,
)
class MiniCPMO45OmniForConditionalGeneration(nn.Module, SupportsMultiModal, SupportsPP, SupportsMRoPE, SupportsEagle3):
    """MiniCPM-o 4.5 Omni model for conditional generation.

    Three-stage pipeline:
    - thinker (model_stage="llm"): image / video / audio encoders + 3D
      resampler + the omni LLM that emits text + hidden states.
    - talker  (model_stage="tts"): native continuous MiniCPMTTS AR that emits
      codec-token deltas for the separate Code2Wav stage.
    """

    requires_raw_input_tokens = True
    # Set when a drafter (EAGLE-3, DFlash, DSpark) reads Thinker layers.
    _returns_aux_hidden_states = False
    _num_aux_hidden_states = 0

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        return MiniCPMO45OmniLLMForConditionalGeneration.get_placeholder_str(modality, i)

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        self.have_multimodal_outputs = True
        config: MiniCPMOConfig = vllm_config.model_config.hf_config
        multimodal_config = vllm_config.model_config.multimodal_config
        # keep vllm_config for later submodule init
        self.vllm_config = vllm_config

        # Store configs
        self.config = config
        self.multimodal_config = multimodal_config
        from vllm_omni.model_executor.models.minicpmo_4_5.config import (
            has_colocated_npu_duplex_placement,
            patch_minicpmo_remote_config,
            supports_colocated_npu_duplex_preparation,
        )

        patch_minicpmo_remote_config(config)
        additional_config = getattr(vllm_config, "additional_config", None) or {}
        self.model_stage = vllm_config.model_config.model_stage
        is_duplex = getattr(vllm_config.model_config, "session_mode", "turn") == "duplex"
        early_cpu_preprocessing = additional_config.get("minicpmo_duplex_early_cpu_preprocessing", False)
        if not isinstance(early_cpu_preprocessing, bool):
            raise ValueError("minicpmo_duplex_early_cpu_preprocessing must be a boolean")
        self._duplex_early_cpu_preprocessing = False
        if early_cpu_preprocessing:
            if self.model_stage == "llm" and is_duplex:
                from vllm.v1.executor import Executor
                from vllm.v1.executor.uniproc_executor import UniProcExecutor

                self._duplex_early_cpu_preprocessing = issubclass(Executor.get_class(vllm_config), UniProcExecutor)
                if not self._duplex_early_cpu_preprocessing:
                    logger.warning_once(
                        "minicpmo_duplex_early_cpu_preprocessing requires UniProcExecutor. "
                        "Using scheduled CPU frame preparation instead."
                    )
            else:
                logger.warning_once(
                    "minicpmo_duplex_early_cpu_preprocessing applies only to the MiniCPM-o 4.5 "
                    "native-duplex Thinker (model_stage='llm', session_mode='duplex'); ignoring option."
                )
        dedicated = additional_config.get("duplex_dedicated_preparation", False)
        if not isinstance(dedicated, bool):
            raise ValueError("duplex_dedicated_preparation must be a boolean")
        self._colocated_npu_duplex = False
        if self.model_stage == "llm" and is_duplex and current_omni_platform.is_npu():
            if has_colocated_npu_duplex_placement(additional_config) or (
                dedicated and getattr(vllm_config.model_config, "use_v2_model_runner", False)
            ):
                self._colocated_npu_duplex = supports_colocated_npu_duplex_preparation()
            else:
                logger.info("MiniCPM-o Thinker duplex preparation disabled by the resolved deployment")
        # Turn-mode Thinker outputs (latent, token ids and positions) are all
        # token-aligned, so MRv2 can restore them together on prefix hits.
        # Duplex uses a mutable KV window; Talker owns sampled codec outputs.
        # Opt in only when the construction path explicitly identifies turn mode.
        # The output cache refuses speculative decoding, so with a draft the
        # Thinker reuses native KV only. The Talker reads reply rows, which a
        # new request's hit never covers, and llm2tts takes them from the row
        # ledger.
        self.supports_mrv2_prefix_cache_outputs = caches_turn_outputs(vllm_config)
        # The Thinker's row ledger needs real token identities even when
        # embeddings are supplied, including during CUDA graph capture/replay.
        self.requires_raw_input_tokens = self.model_stage == "llm"

        if self.model_stage == "llm":
            if (
                current_omni_platform.is_npu()
                and (vllm_config.additional_config or {}).get("minicpmo_visual_a16_prefill") is True
            ):
                from vllm_omni.platforms.npu.models.minicpmo_visual_precision import enable_visual_prefill_a16

                enable_visual_prefill_a16(vllm_config.quant_config)
            # Initialize thinker model (image preprocessing + vision encoder + 3D resampler)
            self.thinker = init_vllm_registered_model(
                vllm_config=vllm_config,
                prefix=maybe_prefix(prefix, "thinker"),
                hf_config=config,
                # Use registry architecture key
                architectures=["MiniCPMO45OmniLLMForConditionalGeneration"],
            )
            self.model = self.thinker
            self.talker = None

            if getattr(getattr(vllm_config, "model_config", None), "session_mode", None) == "duplex":
                from vllm_omni.model_executor.models.minicpmo_4_5.duplex.window_kv import (
                    DUPLEX_WINDOW_BLOCK_SIZE,
                    duplex_window_geometry,
                    install_duplex_window_layers,
                    validate_duplex_window_install,
                )

                cache_config = getattr(vllm_config, "cache_config", None)
                model_config = getattr(vllm_config, "model_config", None)
                block_size = int(
                    getattr(cache_config, "block_size", DUPLEX_WINDOW_BLOCK_SIZE) or DUPLEX_WINDOW_BLOCK_SIZE
                )
                max_model_len = getattr(model_config, "max_model_len", None) if model_config is not None else None
                if max_model_len is None:
                    max_model_len = 8192

                geometry = duplex_window_geometry(
                    prefix_tokens=96,
                    window_tokens=6000,
                    block_size=block_size,
                    max_model_len=max_model_len,
                    high_watermark_tokens=8000,
                )
                install_duplex_window_layers(self.thinker, geometry=geometry)
                validate_duplex_window_install(
                    cache_config,
                    model_config,
                    geometry,
                )

        elif self.model_stage == "tts":
            self.thinker = None
            # The Talker is always the runner-owned continuous codec producer.
            self.talker = init_vllm_registered_model(
                vllm_config=vllm_config,
                prefix=maybe_prefix(prefix, "talker"),
                hf_config=config,
                # Use registry architecture key
                architectures=["MiniCPMO45OmniTTSForConditionalGeneration"],
            )
            # Initialize multimodal components if needed
            if hasattr(self.talker, "init_multi_modal"):
                self.talker.init_multi_modal(config)
            self.model = self.talker
            # Model Runner V2 hooks: device-side codec output, EOS control and
            # codec penalty (see MiniCPMO45OmniTTSForConditionalGeneration).
            for hook_name in (
                "preprocess_prefill_rows_mrv2",
                "preprocess_decode_batch_mrv2",
                "make_omni_output_mrv2",
                "mrv2_custom_sampler",
                "finalize_multimodal_outputs_from_cpu_snapshot",
            ):
                hook = getattr(self.talker, hook_name, None)
                if callable(hook):
                    setattr(self, hook_name, hook)
            self.mrv2_decode_preprocess_is_identity = bool(
                getattr(self.talker, "mrv2_decode_preprocess_is_identity", False)
            )
            self.logits_vocab_size = int(self.talker.logits_vocab_size)
            # The runner sees this wrapper. The Talker owns codec state and CUDA K-step hooks.
            for hook_name in (
                "kstep_rows_ready",
                "prepare_kstep_inputs",
                "rewrite_kstep_initial_embeds",
                "flush_cuda_kstep_feedback",
                "flush_cuda_kstep_feedback_for_requests",
                "prepare_cuda_kstep",
                "cuda_kstep_frame",
                "commit_cuda_kstep",
                "warmup_kstep_sampling_kernels",
            ):
                hook = getattr(self.talker, hook_name, None)
                if callable(hook):
                    setattr(self, hook_name, hook)
        else:
            raise ValueError(f"Invalid model stage: {self.model_stage}. Must be one of: 'llm', 'tts'")

        # Set up intermediate tensors
        self.make_empty_intermediate_tensors = (
            (self.thinker.make_empty_intermediate_tensors)
            if self.model_stage == "llm" and self.thinker is not None
            else self.talker.make_empty_intermediate_tensors
            if self.talker is not None
            else lambda: None
        )

        self._language_model_names = ["model"]
        # Both AR stages require model-specific embeddings.  The Thinker uses
        # preprocess for duplex audio, while the Talker converts the
        # tts_token_ids/tts_hidden_states handoff into its conditioning
        # embeddings and initializes request-local codec generation state.
        # Live sessions keep turn-mode request lifecycles but stream unit audio
        # through the same ``model_intermediate_buffer`` hook, so the Thinker
        # must run ``preprocess`` on every resumable update.
        is_live = bool(getattr(vllm_config.model_config, "supports_live_sessions", False))
        self.has_preprocess = self.model_stage == "tts" or (self.model_stage == "llm" and (is_duplex or is_live))
        if self.model_stage == "llm" and (is_duplex or is_live):
            # Thinker preprocess only builds/replaces prompt-unit embeddings;
            # decode rows already hold standard token embeddings from MRv2.
            self.mrv2_decode_preprocess_is_identity = True
        # The duplex Thinker also serves media chat requests, whose image,
        # audio and video features come from the native MRv2 encoder.
        self.preprocess_keeps_mm_inputs = self.model_stage == "llm" and (is_duplex or is_live)
        # Neither AR stage has a postprocess, so step outputs can use the
        # runner's async snapshot instead of a blocking per-step D2H.
        self.use_async_omni_output = self.model_stage in {"llm", "tts"}
        # Code2Wav consumes codec codes and metadata, not Talker hidden states,
        # and a standalone Thinker-only deployment has no downstream llm2tts stage.
        # Keep the Thinker hidden-state handoff only when a downstream stage
        # consumes it; otherwise avoid snapshotting and copying unused latent
        # tensors on every step while preserving control metadata (``meta.*``).
        self._emits_downstream_latent = self.model_stage == "llm" and bool(
            getattr(vllm_config.model_config, "has_downstream_stages", True)
        )
        self.omni_pooler_payload_include_hidden = self._emits_downstream_latent

        if self.model_stage == "llm" and is_duplex:
            # Only the duplex Thinker exposes the MRv2 batch-preprocess hook.
            self.preprocess_batch_mrv2 = self._preprocess_batch_mrv2

        if self.model_stage == "llm" and getattr(vllm_config.model_config, "session_mode", "turn") == "duplex":
            # Build the Stage-0 duplex runtime (remote-code processor and
            # tokenizer) with the model. Built lazily, it costs several seconds
            # inside the first session's first audio unit, and the session then
            # runs that far behind the real-time input stream. The loader
            # constructs the model under the target-device context; the
            # processor is CPU preprocessing, so keep its tensors on the CPU.
            with torch.device("cpu"):
                helper = self._duplex_data_plane_helper()
            external_encoder = getattr(self.thinker, "uses_encoder_engine", False) is True
            if external_encoder:
                self.create_omni_model_state = self._create_encoder_model_state
            prefetch_enabled = getattr(
                helper,
                "vision_cpu_prefetch_enabled",
                bool(getattr(helper, "_vision_prefetch_workers", 0)),
            )
            if (
                self._colocated_npu_duplex
                or self._duplex_early_cpu_preprocessing
                or external_encoder
                or (not current_omni_platform.is_npu())
            ) and prefetch_enabled:
                self.early_input_prefetch = helper.prefetch_vision_cpu
            if external_encoder and getattr(helper, "pipelines_audio", False) is True:
                self.input_ready = helper.input_ready
                self.flush_encoder_inputs = helper.flush_encoder_inputs

    @property
    def tts_model(self) -> nn.Module | None:
        """The Talker's transformer, without registering a duplicate submodule."""
        talker = getattr(self, "talker", None)
        return getattr(talker, "tts_model", None) if talker is not None else None

    def apply_duplex_kv_reanchor(self, runner: Any, scheduler_output: Any = None) -> None:
        """Apply in-place Stage-0 KV reanchor and rotation on worker before model forward."""
        from vllm_omni.model_executor.models.minicpmo_4_5.duplex.window_kv import (
            MiniCPMO45DuplexWorkerHelper,
        )

        MiniCPMO45DuplexWorkerHelper.maybe_apply_reanchor(runner, scheduler_output=scheduler_output)

    def _begin_duplex_sampling_rows(self, rows: tuple[DuplexSamplingRow, ...], device: torch.device) -> None:
        """Publish policy and capture state for a validated batch, including forced decisions."""
        self._minicpmo45_active_duplex_rows = [row.row_idx for row in rows]
        self._minicpmo45_duplex_row_sampling_host = {
            row.row_idx: (row.temperature, row.top_k, row.top_p)
            for row in rows
            if row.temperature is not None and row.top_k is not None and row.top_p is not None
        }
        self._minicpmo45_duplex_row_sessions = {
            row.row_idx: row.session_id for row in rows if row.session_id is not None
        }
        self._minicpmo45_duplex_request_session_map().update(
            {row.request_id: row.session_id for row in rows if row.session_id is not None}
        )
        self._minicpmo45_duplex_row_payloads = {row.row_idx: row.payload for row in rows if row.payload is not None}
        helper = getattr(self, "_minicpmo45_duplex_data_plane_helper", None)
        helper_sessions = getattr(helper, "sessions", None) if helper is not None else None
        for row in rows:
            state = helper_sessions.get(row.session_id) if isinstance(helper_sessions, dict) else None
            if state is not None:
                state.keep_listen_this_step = self._keeps_listen_this_step(state, row.payload)
        self._minicpmo45_duplex_row_max_tokens = {
            row.row_idx: row.max_tokens for row in rows if row.max_tokens is not None
        }
        self._minicpmo45_capture_step = self._action_capture().begin_step(rows, device)
        # Rows whose logits a policy mask pinned to one token this step: engine-forced, not a decision.
        self._minicpmo45_duplex_pinned_rows = {}

    def prepare_duplex_sampling(
        self,
        logits: torch.Tensor,
        sampling_metadata: SimpleNamespace,
        rows: tuple[DuplexSamplingRow, ...],
    ) -> None:
        """Apply MiniCPM duplex policy before the standard model sampler."""
        # The previous step's deferred decisions update the session state read below.
        self._commit_minicpmo45_duplex_pending_samples()
        self._begin_duplex_sampling_rows(rows, logits.device)
        pinned_rows = self._minicpmo45_duplex_pinned_rows
        helper = getattr(self, "_minicpmo45_duplex_data_plane_helper", None)
        helper_sessions = getattr(helper, "sessions", None)
        if self.model_stage != "llm" or not rows or logits.ndim != 2:
            return

        token_ids = self._minicpmo45_native_duplex_token_ids()
        listen_id = int(token_ids.get("listen_token_id", -1))
        turn_eos_id = int(token_ids.get("turn_eos_token_id", -1))
        if listen_id < 0 or listen_id >= logits.shape[-1]:
            return

        force_listen_segments = getattr(
            self,
            "_minicpmo45_force_listen_applied_segments",
            None,
        )
        if not isinstance(force_listen_segments, set):
            force_listen_segments = set()
            self._minicpmo45_force_listen_applied_segments = force_listen_segments
        output_token_ids = (
            getattr(sampling_metadata, "output_token_ids", None)
            if getattr(self, "_skip_mid_unit_force_listen_pin", False)
            else None
        )
        for row in rows:
            row_idx = row.row_idx
            if row_idx < 0 or row_idx >= logits.shape[0]:
                continue
            if output_token_ids is not None and row_idx < len(output_token_ids) and output_token_ids[row_idx]:
                continue
            payload = row.payload
            if not isinstance(payload, dict):
                continue
            force_listen = payload.get("force_listen") is True
            is_speech = payload.get("is_speech")
            segment_key = (row.request_id, row.seq if row.seq is not None else -1)
            session_key = row.session_id
            if turn_eos_id >= 0 and session_key is not None:
                state = helper_sessions.get(session_key) if isinstance(helper_sessions, dict) else None
                pending_speech_context = (
                    bool(getattr(state, "pending_speech_context", False)) if state is not None else False
                )
                if payload.get("type") == "text" and not force_listen and getattr(state, "interrupted_turn", False):
                    # An unforced text append explicitly requests a new answer.
                    # After interruption, sampling a continuation marker or EOS
                    # here can resume the old answer or finish without content.
                    # Frame this reply with BOS; recording that sample consumes
                    # the latch. Audio keeps its native listen/speak decision.
                    bos_id = token_ids.get("tts_bos_token_id", -1)
                    if 0 <= bos_id < logits.shape[-1]:
                        logits[row_idx].fill_(float("-inf"))
                        logits[row_idx].narrow(0, bos_id, 1).fill_(0.0)
                        pinned_rows[row_idx] = "interrupt_reply_frame"
                        continue
                if is_speech is True:
                    if state is not None:
                        with suppress(Exception):
                            state.last_terminator_token = None
                else:
                    turn_ended = bool(getattr(state, "current_turn_ended", True)) if state is not None else False
                    if (
                        payload.get("open_assistant_turn") is True
                        and state is not None
                        and getattr(state, "opened_assistant_turn_segment", None) != segment_key
                    ):
                        # Decode steps reuse this payload; consume the marker even
                        # when the turn is already open, so a later EOS stays final.
                        state.opened_assistant_turn_segment = segment_key
                        if turn_ended:
                            state.current_turn_ended = False
                            state.pending_speech_response_open = True
                            state.explicit_response_awaiting_content = True
                            turn_ended = False
                    if turn_ended and not pending_speech_context:
                        force_listen = True

            if not force_listen:
                continue
            if force_listen and segment_key in force_listen_segments:
                continue
            if force_listen:
                # fill_ keeps the scalars on the host; an element assignment copies a scalar tensor and syncs.
                logits[row_idx].fill_(float("-inf"))
                logits[row_idx].narrow(0, listen_id, 1).fill_(0.0)
                force_listen_segments.add(segment_key)
                pinned_rows[row_idx] = "force_listen"

    # -------------------- Device utilities --------------------
    @staticmethod
    def _module_device(module: nn.Module) -> torch.device:
        try:
            return next(module.parameters()).device
        except StopIteration:
            # No parameters; fall back to buffers or cpu
            for _, buf in module.named_buffers(recurse=True):
                return buf.device
            return torch.device("cpu")

    def move_submodules_to_devices(
        self,
        *,
        thinker_device: str | torch.device | None = None,
        talker_device: str | torch.device | None = None,
    ) -> None:
        """Optionally move the thinker and talker to different devices.

        Example:
            model.move_submodules_to_devices(
                thinker_device='cuda:0',
                talker_device='cuda:1',
            )
        """
        if thinker_device is not None and self.thinker is not None:
            self.thinker.to(thinker_device)
        if talker_device is not None and self.talker is not None:
            self.talker.to(talker_device)

    def get_input_embeddings(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings=None,
    ) -> torch.Tensor:
        embed_fn = getattr(self.model, "get_input_embeddings", None)
        if callable(embed_fn):
            try:
                return embed_fn(input_ids, multimodal_embeddings)
            except TypeError:
                embeddings = embed_fn()
                if callable(embeddings):
                    return embeddings(input_ids)
            except AttributeError:
                pass

        embed_tokens = getattr(getattr(getattr(self.model, "llm", None), "model", None), "embed_tokens", None)
        if callable(embed_tokens):
            return embed_tokens(input_ids)

        raise AttributeError(f"{type(self.model).__name__} does not expose token embeddings")

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings=None,
        *,
        is_multimodal=None,
    ) -> torch.Tensor:
        if self.model_stage == "tts":
            return self.get_input_embeddings(input_ids)
        return super().embed_input_ids(input_ids, multimodal_embeddings, is_multimodal=is_multimodal)

    def _live_encoder_state(self, req_id: Any) -> LiveEncoderState | None:
        """The request's streaming audio encoder cache, kept across resumable appends.

        MRv2 rebuilds a streaming session's intermediate buffer from each
        update, so the cache cannot live there: the next unit's audio must
        attend to every unit before it, as the official ``streaming_prefill``
        does. The state is dropped with the request (``on_requests_finished``).
        """
        if req_id is None:
            return None
        states = getattr(self, "_live_encoder_states", None)
        if not isinstance(states, dict):
            states = {}
            self._live_encoder_states = states
        key = str(req_id)
        state = states.get(key)
        if state is None:
            state = states[key] = LiveEncoderState()
        return state

    def preprocess(
        self,
        input_ids: torch.Tensor,
        input_embeds: torch.Tensor | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, object]]:
        """Model-runner data-plane hook for MiniCPM-o 4.5 duplex and live audio.

        The scheduler owns the request, block table, attention metadata, KV,
        and sampler. This hook only turns the current audio/vision/text append
        into the scheduled prompt slice consumed by the normal runner forward.
        """
        if self.model_stage == "tts":
            return self.talker.preprocess(input_ids=input_ids, input_embeds=input_embeds, **kwargs)
        if self.model_stage != "llm":
            return _passthrough_preprocess(self, input_ids, input_embeds)

        req_id = kwargs.get("req_id")
        if req_id is not None:
            sampling_infos = getattr(self, "_mrv2_sampling_infos", None)
            if sampling_infos is None:
                sampling_infos = {}
                self._mrv2_sampling_infos = sampling_infos
            sampling_infos[str(req_id)] = kwargs

        if isinstance(kwargs.get(LIVE_AUDIO_KEY), dict):
            # /v1/live/sessions: streaming-encoded unit audio (live/encoder.py).
            embeds = input_embeds if input_embeds is not None else self.get_input_embeddings(input_ids)
            live_state = self._live_encoder_state(req_id)
            if live_state is not None:
                kwargs[LIVE_ENCODER_KEY] = live_state
            applied = apply_live_audio(self.thinker, input_ids, embeds, kwargs)
            return (input_ids, applied[0], applied[1]) if applied is not None else (input_ids, embeds, {})

        duplex = kwargs.get("duplex")
        if not isinstance(duplex, dict) or duplex.get("data_plane") is not True:
            return _passthrough_preprocess(self, input_ids, input_embeds)

        prompt_len_meta, token_offset, is_decode = resolve_preprocess_phase(kwargs)
        if is_decode:
            # Decode step of the resumable duplex request: input_ids are the
            # runner-sampled tokens and the normal embedding lookup is the
            # correct input.
            return _passthrough_preprocess(self, input_ids, input_embeds)

        return _preprocess_duplex_append(
            self,
            input_ids=input_ids,
            input_embeds=input_embeds,
            duplex=duplex,
            req_id=req_id,
            prompt_len_meta=prompt_len_meta,
            token_offset=token_offset,
        )

    def preprocess_batch(
        self,
        *,
        req_ids: list[str],
        model_intermediate_buffer: dict[str, dict[str, Any]],
        device: torch.device,
    ) -> list[str] | None:
        """Runner hook before ``preprocess``: batch this step's duplex appends across sessions.

        With two or more appends, camera frames share vision-tower calls (``prefetch_vision``) and
        unbuilt appends share streaming-encoder passes (``stage_prefill_batch``); ``preprocess``
        takes the staged results and builds or reports anything skipped here.
        """
        del device
        if self.model_stage != "llm":
            return
        request_appends = {}
        for req_id in req_ids:
            info = model_intermediate_buffer.get(req_id)
            duplex = info.get("duplex") if isinstance(info, dict) else None
            if isinstance(duplex, dict) and duplex.get("data_plane") is True:
                request_appends[req_id] = duplex
        appends = request_appends.values()
        helper = getattr(self, "_minicpmo45_duplex_data_plane_helper", None)
        frame_appends = [d for d in appends if isinstance(d.get("payload"), dict) and d["payload"].get("video_frames")]
        streams = None
        if len(frame_appends) >= 2:
            try:
                helper = self._duplex_data_plane_helper()
                # Prepare any newly arriving sessions' context prefix on the
                # owner stream before begin_audio_overlap() fences it, so even
                # ramp-up steps overlap SigLIP and Whisper across streams.
                for req_id, d in request_appends.items():
                    sid = str(d.get("session_id") or "")
                    if sid and sid not in helper.sessions and isinstance(d.get("payload"), dict):
                        self._minicpmo45_duplex_session_state(helper, sid, d)
                        # Cancellation or a later row's failure may skip per-row preprocess.
                        self._minicpmo45_duplex_request_session_map()[req_id] = sid
                if all(str(d.get("session_id") or "") in helper.sessions for d in appends):
                    prereserve = getattr(helper, "prereserve_audio_kv_caches", None)
                    if callable(prereserve):
                        prereserve(str(d.get("session_id") or "") for d in appends if d.get("session_id"))
                    streams = helper.begin_audio_overlap()
                helper.prefetch_vision(frame_appends)
            except Exception:  # noqa: BLE001 - preprocess encodes each append itself instead
                logger.warning("MiniCPM-o duplex frame prefetch failed; encoding per request", exc_info=True)
        elif helper is not None:
            helper.prefetch_vision([])  # drop entries the previous step did not consume
        if helper is None or len(req_ids) < 2 or not helper.batches_audio_encoder():
            return
        candidates: list[tuple[str, dict[str, Any], dict[str, Any], dict[str, Any]]] = []
        seen: set[str] = set()
        for duplex in appends:
            session_id = str(duplex.get("session_id") or "")
            payload = duplex.get("payload")
            repeated = session_id in seen
            seen.add(session_id)
            if not session_id or not isinstance(payload, dict) or repeated:
                continue  # a second append of one session keeps its order: preprocess
            kwargs = self._minicpmo45_duplex_prefill_kwargs(duplex, payload)
            if helper.needs_prefill(helper.sessions.get(session_id), kwargs["epoch"], kwargs["seq"]):
                candidates.append((session_id, duplex, payload, kwargs))
        if len(candidates) < 2:
            return
        self._commit_minicpmo45_duplex_pending_samples(session_ids={candidate[0] for candidate in candidates})
        staged = []
        for session_id, duplex, payload, kwargs in candidates:
            try:
                audio_waveform = helper.take_shadow_audio_waveform(duplex, payload)
                if audio_waveform is None:
                    audio_waveform = helper._decode_audio_payload(payload)
                kwargs.update(helper.frame_kwargs(duplex, payload))
            except ValueError:
                continue
            staged.append((self._minicpmo45_duplex_session_state(helper, session_id, duplex), audio_waveform, kwargs))
        if len(staged) >= 2:
            helper.stage_prefill_batch(staged, streams=streams)

    def _preprocess_batch_mrv2(self, *, req_infos: list[dict[str, Any]], device: torch.device) -> None:
        """MRv2 ``preprocess_batch_mrv2`` hook (prefill rows only): ``preprocess_batch``'s cross-session batching.

        Without it MRv2 builds every duplex append in ``preprocess`` one session
        at a time: one batch-1 streaming-encoder pass per unit and no shared
        vision-tower call for camera frames.
        """
        buffers = {
            str(info["req_id"]): info
            for info in req_infos
            if isinstance(info, dict) and info.get("req_id") is not None and isinstance(info.get("duplex"), dict)
        }
        if buffers:
            self.preprocess_batch(req_ids=list(buffers), model_intermediate_buffer=buffers, device=device)

    def _minicpmo45_duplex_request_session_map(self) -> dict[str, str]:
        """Request id -> Stage-0 session id, read by ``on_requests_finished`` to free the session."""
        request_sessions = getattr(self, "_minicpmo45_duplex_request_sessions", None)
        if not isinstance(request_sessions, dict):
            request_sessions = {}
            self._minicpmo45_duplex_request_sessions = request_sessions
        return request_sessions

    def _minicpmo45_duplex_session_state(self, helper, session_id: str, duplex: dict[str, Any]):
        """The Stage-0 state of ``session_id``, created with its session context on first use."""
        state = helper.sessions.get(session_id)
        raw_runtime_config = duplex.get("runtime_config")
        if state is None:
            from vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0 import (
                _MiniCPMO45Stage0SessionState,
            )

            runtime_config = dict(raw_runtime_config) if isinstance(raw_runtime_config, dict) else {}
            state = _MiniCPMO45Stage0SessionState(session_id=session_id)
            session_config = duplex.get("session_config")
            session_config = dict(session_config) if isinstance(session_config, dict) else {}
            if duplex.get("session_window_owned") is False or duplex.get("session_window_replay") is False:
                runtime_config.pop("duplex_boundary_token_ids", None)
            if hasattr(helper.thinker, "audio_past_key_values"):
                helper.thinker.audio_past_key_values = None
            helper._configure_streaming_processor(state)
            helper._prepare_session_context(state, session_config, runtime_config=runtime_config)
            restore_window_units = getattr(helper, "restore_window_units", None)
            if restore_window_units is not None:
                restore_window_units(state)
            helper.sessions[session_id] = state
        elif isinstance(raw_runtime_config, dict):
            runtime_config = raw_runtime_config if type(raw_runtime_config) is dict else dict(raw_runtime_config)
            if runtime_config and hasattr(helper, "_sync_session_runtime_config"):
                helper._sync_session_runtime_config(state, runtime_config)
        return state

    @staticmethod
    def _minicpmo45_duplex_prefill_kwargs(duplex: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
        """Keyword arguments of ``_stage_prefill_embeddings_only`` for one append, frames aside."""
        window = duplex.get("stage0_window")
        runtime_config = duplex.get("runtime_config")
        text_token_ids = runtime_config.get(APPEND_TEXT_TOKEN_IDS_KEY) if isinstance(runtime_config, dict) else None
        raw_prepend = payload.get("prepend_text_token_ids")
        prepend_ids = (
            [int(token_id) for token_id in raw_prepend if isinstance(token_id, int)]
            if isinstance(raw_prepend, list) and raw_prepend
            else None
        )
        return {
            "epoch": optional_int(duplex.get("epoch")),
            "seq": optional_int(duplex.get("seq")),
            "is_speech": bool(payload.get("is_speech", False)),
            "input_text_token_ids": payload.get("text_token_ids"),
            "text_before_unit": payload.get("text_before_unit") is True,
            "force_listen": payload.get("force_listen") is True,
            "interruption": payload.get(INTERRUPTION_KEY) is True,
            "interruption_turn_closed": duplex.get("interruption_turn_closed") is True,
            "track_playback_history": "playback_rollback_floor_seq" in duplex,
            "stage0_window": window if isinstance(window, dict) else None,
            "text_token_ids": text_token_ids if isinstance(text_token_ids, list) else None,
            "tool_frame_lengths": tuple(runtime_config.get("duplex_tool_frame_lengths", ()))
            if isinstance(runtime_config, dict)
            else (),
            "prepend_text_token_ids": prepend_ids,
        }

    def _create_encoder_model_state(self, vllm_config, encoder_cache, device):
        from .duplex.encoder_model_state import MiniCPMOEncoderModelState

        return MiniCPMOEncoderModelState(vllm_config, self, encoder_cache, device)

    def close(self) -> None:
        """Release the encoder before the runner tears down its device."""
        helper = getattr(self, "_minicpmo45_duplex_data_plane_helper", None)
        close = getattr(helper, "close", None)
        if callable(close):
            close()

    def _duplex_data_plane_helper(self):
        helper = getattr(self, "_minicpmo45_duplex_data_plane_helper", None)
        if helper is not None:
            return helper
        from vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0 import MiniCPMO45Stage0DuplexRuntime

        model_path = getattr(getattr(self.vllm_config, "model_config", None), "model", None)
        device = str(self._module_device(self.thinker if self.thinker is not None else self))
        runtime = MiniCPMO45Stage0DuplexRuntime
        if getattr(self.thinker, "uses_encoder_engine", False) is True:
            from .duplex.encoder_client import ExternalEncoderRuntime

            runtime = ExternalEncoderRuntime
        helper = runtime(
            self,
            model_path=model_path,
            device=device,
            colocated_npu_duplex=getattr(self, "_colocated_npu_duplex", False),
            early_cpu_preprocessing=getattr(self, "_duplex_early_cpu_preprocessing", False),
        )
        self._minicpmo45_duplex_data_plane_helper = helper
        return helper

    def get_language_model(self) -> Any:
        """The stage's decoder: drafters share the Thinker's embedding and lm_head, or the Talker's codec table."""
        if self.thinker is not None:
            return self.thinker.get_language_model()
        if self.talker is not None and hasattr(self.talker, "get_language_model"):
            return self.talker.get_language_model()
        return self.model

    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        if self.model_stage == "tts":
            # The Talker decoder returns them with its hidden states.
            self.talker.set_aux_hidden_state_layers(layers)
            return
        # Only the MRv2 Thinker forward hands target layers to the drafter.
        if self.model_stage != "llm":
            raise NotImplementedError(
                "MiniCPM-o 4.5 drafters that read target hidden layers (EAGLE-3, DFlash, DSpark) "
                "need the native Thinker runner"
            )
        super().set_aux_hidden_state_layers(layers)
        language_model = self.get_language_model()
        decoder = getattr(language_model, "model", language_model)
        stored = getattr(decoder, "aux_hidden_state_layers", None)
        if stored is None:
            raise RuntimeError(
                f"MiniCPM-o Thinker decoder {type(decoder).__name__} keeps no aux_hidden_state_layers "
                "for the drafter's target layers"
            )
        self._returns_aux_hidden_states = True
        # The decoder returns one tensor per layer it stored (vLLM dedupes them).
        self._num_aux_hidden_states = len(stored)

    def get_multimodal_embeddings(self, **kwargs):
        if getattr(self.thinker, "uses_encoder_engine", False) is True:
            return self._duplex_data_plane_helper().multimodal_embeddings(kwargs)
        # Delegate to the active stage submodule when it implements MM encoding.
        mm_fn = getattr(self.model, "get_multimodal_embeddings", None)
        if mm_fn is not None:
            return mm_fn(**kwargs)
        return []

    def embed_multimodal(self, **kwargs: object):
        """vLLM encoder profiling calls this; the inherited Protocol stub returns None."""
        return self.get_multimodal_embeddings(**kwargs)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors | OmniOutput:
        """
        Forward pass for MiniCPM-o Omni model.

        Workflow:
        1) Thinker (model_stage="llm"): Image / video / audio encoders +
           3D resampler + omni LLM → text + hidden states.
        2) Talker (model_stage="tts"): native MiniCPMTTS AR → codec deltas.
        """
        if self.model_stage == "llm":
            # Normalize to batched inputs if caller provides 1D/2D unbatched tensors
            # TODO: Remove this hack when NPU supports batched inputs properly
            added_batch_dim = False
            if input_ids is not None and input_ids.ndim == 1:
                input_ids = input_ids.unsqueeze(0)
                added_batch_dim = True
            if positions is not None and positions.ndim == 1:
                positions = positions.unsqueeze(0)
                added_batch_dim = True
            if inputs_embeds is not None and inputs_embeds.ndim == 2:
                inputs_embeds = inputs_embeds.unsqueeze(0)
                added_batch_dim = True
            thinker_dev = self._module_device(self.thinker)

            # if input_ids is None, set it to a zero tensor
            if input_ids is None:
                input_ids = torch.zeros(inputs_embeds.shape[1], dtype=torch.long, device=thinker_dev).unsqueeze(0)
                added_batch_dim = True

            # Ensure inputs on thinker's device
            if input_ids is not None and input_ids.device != thinker_dev:
                input_ids = input_ids.to(thinker_dev)
            if positions is not None and positions.device != thinker_dev:
                positions = positions.to(thinker_dev)
            if inputs_embeds is not None and inputs_embeds.device != thinker_dev:
                inputs_embeds = inputs_embeds.to(thinker_dev)

            if current_omni_platform.is_npu():
                # TODO: remove this hack when NPU supports batched inputs properly
                thinker_input_ids = input_ids[0] if input_ids is not None and added_batch_dim else input_ids
                thinker_positions = positions[0] if positions.ndim > 1 else positions
                thinker_inputs_embeds = (
                    inputs_embeds[0] if inputs_embeds is not None and added_batch_dim else inputs_embeds
                )
            else:
                thinker_input_ids = input_ids[0] if input_ids is not None and added_batch_dim else input_ids
                thinker_positions = positions[0] if positions is not None and added_batch_dim else positions
                thinker_inputs_embeds = (
                    inputs_embeds[0] if inputs_embeds is not None and added_batch_dim else inputs_embeds
                )

            # Run thinker
            thinker_output = self.thinker(
                input_ids=thinker_input_ids,
                positions=thinker_positions,
                intermediate_tensors=intermediate_tensors,
                inputs_embeds=thinker_inputs_embeds,
                **kwargs,
            )

            aux_hidden_states = None
            if self._returns_aux_hidden_states:
                text_hidden_states, aux_hidden_states = thinker_output
                if not isinstance(aux_hidden_states, (list, tuple)) or len(aux_hidden_states) != (
                    self._num_aux_hidden_states
                ):
                    raise RuntimeError(
                        f"MiniCPM-o Thinker returned {type(aux_hidden_states).__name__} for the drafter's "
                        f"{self._num_aux_hidden_states} target layers"
                    )
            elif isinstance(thinker_output, tuple):
                _, text_hidden_states = thinker_output
            else:
                text_hidden_states = thinker_output

            # Prepare hidden states for downstream stages
            # Ensure correct shape: (seq_len, hidden_dim)
            if text_hidden_states.ndim == 3 and text_hidden_states.shape[0] == 1:
                text_hidden_states = text_hidden_states.squeeze(0)

            # Build the row ledger from the live batch after graph replay.
            if aux_hidden_states is not None:
                return text_hidden_states, aux_hidden_states
            return text_hidden_states

        # Talker stage: runner-owned native AR only. Waveform generation belongs
        # to the separate Code2Wav stage.
        if self.model_stage == "tts":
            return self.talker(
                input_ids=input_ids,
                positions=positions,
                intermediate_tensors=intermediate_tensors,
                inputs_embeds=inputs_embeds,
                **kwargs,
            )

        raise ValueError(f"Unsupported model stage: {self.model_stage}")

    @property
    def mrv2_forward_returns_tensor(self) -> bool:
        # The runner attaches multimodal outputs from the live batch after replay.
        return self.model_stage == "tts" or (self.model_stage == "llm" and not self._returns_aux_hidden_states)

    @property
    def mrv2_forward_returns_native_aux(self) -> bool:
        # Target layers belong to the native drafter, not Omni's auxiliary slot.
        return self.model_stage == "llm" and self._returns_aux_hidden_states

    def make_omni_output_mrv2(self, model_outputs, *, input_batch, req_states, model_intermediate_buffer):
        """Attach the Thinker row identities used by the llm2tts bridge."""
        if self.model_stage != "llm":
            return self.talker.make_omni_output_mrv2(
                model_outputs,
                input_batch=input_batch,
                req_states=req_states,
                model_intermediate_buffer=model_intermediate_buffer,
            )
        emit_latent = getattr(self, "_emits_downstream_latent", True)
        multimodal_outputs: dict[str, Any] = {}
        if emit_latent:
            num_tokens = model_outputs.shape[0]
            multimodal_outputs["latent"] = model_outputs
            multimodal_outputs["latent_input_ids"] = input_batch.input_ids[:num_tokens].reshape(-1, 1)
            multimodal_outputs["latent_positions"] = input_batch.positions[:num_tokens].reshape(-1, 1)
            cfg = getattr(self, "vllm_config", None)
            if (
                getattr(getattr(cfg, "model_config", None), "session_mode", None) == "duplex"
                and getattr(cfg, "speculative_config", None) is None
                and model_intermediate_buffer
            ):
                _elide_duplex_prompt_rows(multimodal_outputs, input_batch, req_states, model_intermediate_buffer)
        multimodal_outputs.update(live_preempted_rows(model_intermediate_buffer))
        if model_intermediate_buffer and any(
            isinstance(info, dict) and info.get("duplex") for info in model_intermediate_buffer
        ):
            # The prompt snapshot and special ids change only with an append,
            # and the output accumulator keeps the last value of a missing key.
            # Publish them on steps that complete an append's prefill instead
            # of copying every row's whole prompt on every decode step.
            num_reqs = int(input_batch.num_reqs)
            completes_prefill = input_batch.is_prefilling_np[:num_reqs] & (
                input_batch.num_computed_prefill_tokens_np[:num_reqs] + input_batch.num_scheduled_tokens[:num_reqs]
                >= input_batch.prefill_len_np[:num_reqs]
            )
            if completes_prefill.any():
                packed = bool(
                    getattr(self, "_colocated_npu_duplex", False) or getattr(self, "_pack_duplex_prompt_ids", False)
                )
                handoff = _duplex_row_outputs(
                    model_intermediate_buffer,
                    completes_prefill=completes_prefill,
                    pack_prompt_ids=packed,
                    include_prompt_token_ids=emit_latent,
                )
                if packed and not getattr(self, "_duplex_packed_prompt_logged", False):
                    prompts = handoff.get("duplex_prompt_token_ids", ())
                    if any(isinstance(prompt, bytes) for prompt in prompts):
                        self._duplex_packed_prompt_logged = True
                        logger.info("[duplex-packed-prompt] emitted native prompt metadata as bytes")
                multimodal_outputs.update(handoff)

        return OmniOutput(
            text_hidden_states=model_outputs,
            multimodal_outputs=multimodal_outputs,
        )

    @property
    def mm_outputs_fresh_per_step(self) -> bool:
        """MRv2 Talker outputs are allocated per step by ``make_omni_output_mrv2``."""
        return self.model_stage == "tts"

    @property
    def mrv2_preprocess_overwrites_embeds(self) -> bool:
        """Forward Talker's embed-overwrite opt-in so run_preprocess skips dummy lookups."""
        return self.model_stage == "tts" and bool(getattr(self.talker, "mrv2_preprocess_overwrites_embeds", False))

    def mm_cpu_outputs_immutable(self, outputs: dict[str, Any]) -> bool:
        """Only metadata and elided placeholders are safe to borrow on the host.

        A nonempty CPU ledger row can alias a reusable model or batch buffer.
        Prompt elision splits each ledger tensor into request-local rows.
        """
        if self.model_stage != "llm":
            return False
        for key in ("latent", "latent_input_ids", "latent_positions"):
            rows = outputs.get(key, ())
            if isinstance(rows, torch.Tensor):
                rows = (rows,)
            if not isinstance(rows, (list, tuple)):
                return False
            for row in rows:
                if not isinstance(row, torch.Tensor) or (row.device.type == "cpu" and row.numel()):
                    return False
        return True

    def mrv2_custom_sampler(self, sampler: Any) -> tuple[Any, Any] | None:
        if self.model_stage == "tts":
            return self.talker.mrv2_custom_sampler(sampler)
        if self.model_stage == "llm" and getattr(self.vllm_config.model_config, "session_mode", "turn") == "duplex":
            from vllm_omni.model_executor.models.minicpmo_4_5.duplex.sampling import (
                MiniCPMO45DuplexSampler,
            )

            # Keep the duplex wrapper's output contract. The rejection sampler
            # verifies ordinary requests using the underlying token sampler.
            duplex_sampler = MiniCPMO45DuplexSampler(sampler, self)
            spec = self.vllm_config.speculative_config
            if spec is None:
                return duplex_sampler, None

            from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler

            verifier_cls = RejectionSampler
            if spec.method == "dspark" and self.vllm_config.scheduler_config.async_scheduling:
                raise ValueError("MiniCPM-o MRv2 duplex DSpark requires synchronous Thinker scheduling")
            if current_omni_platform.is_npu() and spec.method == "dspark":
                from vllm_omni.platforms.npu.models.minicpmo_dspark_sampler import MiniCPMONPUDSparkRejectionSampler

                verifier_cls = MiniCPMONPUDSparkRejectionSampler
                logger.info("MiniCPM-o MRv2 DSpark uses the native NPU draft gather")

            verifier = verifier_cls(sampler, spec, sampler.req_states.draft_tokens.device)
            if spec.method == "dspark":
                from .duplex.sampling import DuplexDSparkVerifier

                verifier = DuplexDSparkVerifier(duplex_sampler, verifier, spec.num_speculative_tokens)
            return duplex_sampler, verifier
        # Keep the runner's defaults, including the rejection sampler that
        # verifies draft tokens.
        return None

    def make_omni_output(self, model_outputs, **kwargs):
        if self.model_stage != "tts":
            return model_outputs
        return self.talker.make_omni_output(model_outputs, **kwargs)

    @property
    def requires_request_sample_eligibility(self) -> bool:
        """Forward the Talker's sampling-eligibility contract to the runner.

        The runner only supplies ``request_sample_eligible`` when the model it
        sees declares the flag, and it always sees this wrapper -- never the
        inner Talker (the same resolution rule as talker_multiframe.applies
        below). Without the forward, the Talker's K-step branch falls back to
        treating every request as eligible, so an incomplete prefill chunk
        advances codec history and RNG state and the generated audio starts
        depending on prefill chunking.
        """
        talker = getattr(self, "talker", None)
        return talker is not None and bool(getattr(talker, "requires_request_sample_eligibility", False))

    # Runner-side forwards for multi-frame decode. The runner only ever sees
    # this outer wrapper (talker_multiframe.applies and the runner's stop-row
    # hooks all resolve through getattr(model, ...)), so without them:
    #   * missing supports_multi_frame_decode -> the check silently reads False,
    #     the multi-frame loop never runs and no reason is logged;
    #   * missing take/set_batch_stop_logits -> per-frame stop rows unavailable;
    #   * missing batch_stop_logits -> the runner's gate probe reads None and
    #     always falls back to text_hidden_states;
    #   * missing merge_frame_outputs -> multi-frame results cannot be merged.
    @property
    def supports_multi_frame_decode(self) -> bool:
        # "This wrapper implements the multi-frame path", not "the loop is
        # running": the Talker (tts) stage has it, the Thinker does not. Whether
        # a step actually runs it is decided per deployment by stage 1's
        # speculative_config (the runner checks its num_spec_tokens for that).
        return self.model_stage == "tts"

    @property
    def kstep_continue_token_id(self) -> int:
        return self.talker.kstep_continue_token_id

    @property
    def batch_stop_logits(self):
        # The runner probes this attribute on the registered architecture
        # (getattr in the runner); without the forward it reads None and
        # the gate always falls back to text_hidden_states.
        if self.model_stage != "tts":
            return None
        return self.talker.batch_stop_logits

    def take_batch_stop_logits(self):
        if self.model_stage != "tts":
            return None
        return self.talker.take_batch_stop_logits()

    def set_batch_stop_logits(self, logits) -> None:
        if self.model_stage != "tts":
            return
        self.talker.set_batch_stop_logits(logits)

    def merge_frame_outputs(self, frame_outputs, frame_stop_logits):
        if self.model_stage != "tts":
            return frame_outputs
        return self.talker.merge_frame_outputs(frame_outputs, frame_stop_logits)

    def compute_logits(self, hidden_states: torch.Tensor | OmniOutput) -> torch.Tensor | None:
        # Handle OmniOutput type
        if isinstance(hidden_states, OmniOutput):
            hidden_states = hidden_states.text_hidden_states

        # Use model for logits computation
        return self.model.compute_logits(hidden_states)

    def release_session_window(self, session_id: str) -> None:
        helper = getattr(self, "_minicpmo45_duplex_data_plane_helper", None)
        if helper is not None:
            helper.release_session_window(session_id)

    def on_scheduler_output(self, scheduler_output: Any) -> None:
        """Follow the scheduler's barge-in carry decisions, before this step frees the finished requests' state."""
        ops = getattr(scheduler_output, "duplex_carry_ops", None)
        helper = getattr(self, "_minicpmo45_duplex_data_plane_helper", None)
        apply_carry_ops = getattr(helper, "apply_carry_ops", None) if helper is not None else None
        if not ops or apply_carry_ops is None:
            return
        request_sessions = getattr(self, "_minicpmo45_duplex_request_sessions", None)
        request_sessions = request_sessions if isinstance(request_sessions, dict) else {}
        sessions = getattr(helper, "sessions", None)
        sessions = sessions if isinstance(sessions, dict) else {}
        finishing = {request_sessions.get(rid) for rid in getattr(scheduler_output, "finished_req_ids", ()) or ()}

        def state_of_request(request_id: str):
            session_key = request_sessions.get(request_id)
            return sessions.get(session_key) if session_key is not None else None

        def live_state_of_session(session_id: str):
            # A state freed later in this step belongs to the finished request, not the new one.
            return None if session_id in finishing else sessions.get(session_id)

        if any(getattr(op, "cut", None) for op in ops):
            self._commit_minicpmo45_duplex_pending_samples()
        apply_carry_ops(list(ops), state_of_request, live_state_of_session)

    def on_requests_finished(self, finished_req_ids: set[str] | list[str]) -> None:
        request_sessions = getattr(self, "_minicpmo45_duplex_request_sessions", None)
        helper = getattr(self, "_minicpmo45_duplex_data_plane_helper", None)
        sessions = getattr(helper, "sessions", None) if helper is not None else None
        forget_handed = getattr(helper, "forget_handed_window_units", None) if helper is not None else None
        finished_sessions: set[str] = set()
        if isinstance(request_sessions, dict):
            from vllm_omni.model_executor.models.minicpmo_4_5.duplex.window_kv import duplex_stage0_session_id

            for request_id in finished_req_ids:
                session_key = request_sessions.pop(request_id, None)
                if session_key is not None:
                    finished_sessions.add(session_key)
                    if isinstance(sessions, dict):
                        sessions.pop(session_key, None)
                if forget_handed is not None and (stage0_session := duplex_stage0_session_id(request_id)) is not None:
                    forget_handed(stage0_session, request_id)
        producer = getattr(self, "_action_capture_producer", None)
        if producer is not None and finished_sessions:
            producer.forget_sessions(finished_sessions)
        forget_early_vision = getattr(helper, "forget_early_vision_sessions", None)
        if callable(forget_early_vision) and finished_sessions:
            forget_early_vision(finished_sessions)
        forced_segments = getattr(self, "_minicpmo45_force_listen_applied_segments", None)
        if isinstance(forced_segments, set):
            finished = set(finished_req_ids)
            completed_segments = {segment for segment in forced_segments if segment[0] in finished}
            forced_segments.difference_update(completed_segments)
        mrv2_sampler = getattr(self, "_mrv2_duplex_sampler", None)
        if mrv2_sampler is not None and hasattr(mrv2_sampler, "forget_requests"):
            mrv2_sampler.forget_requests(finished_req_ids)
        live_states = getattr(self, "_live_encoder_states", None)
        if isinstance(live_states, dict):
            for request_id in finished_req_ids:
                live_states.pop(str(request_id), None)
        if hasattr(self.model, "on_requests_finished"):
            self.model.on_requests_finished(finished_req_ids)
        release_encoder = getattr(helper, "release_encoder_state", None)
        if release_encoder is not None and finished_sessions:
            for session_key in finished_sessions:
                try:
                    release_encoder(session_key)
                except Exception:
                    logger.warning(
                        "Failed to release MiniCPM-o encoder state for session %s",
                        session_key,
                        exc_info=True,
                    )

    def sample(
        self,
        logits: torch.Tensor,
        sampling_metadata: SimpleNamespace,
    ) -> SamplerOutput | None:
        native_duplex = self._sample_minicpmo45_native_duplex_stage0(
            logits,
            sampling_metadata,
            duplex_rows=getattr(self, "_minicpmo45_active_duplex_rows", None),
        )
        if native_duplex is not None:
            return native_duplex
        return None

    def _sample_minicpmo45_native_duplex_stage0(
        self,
        logits: torch.Tensor,
        sampling_metadata: SimpleNamespace,
        *,
        duplex_rows: list[int] | None = None,
    ) -> SamplerOutput | None:
        if self.model_stage != "llm" or logits.ndim != 2 or logits.shape[0] == 0:
            return None
        self._commit_minicpmo45_duplex_pending_samples()
        token_ids = self._minicpmo45_native_duplex_token_ids()
        unit_id = token_ids.get("unit_token_id", -1)
        if unit_id < 0:
            return None
        native_rows = self._minicpmo45_native_duplex_prompt_rows(
            sampling_metadata,
            unit_id,
            logits.shape[0],
            duplex_rows=duplex_rows,
        )
        if not native_rows or len(native_rows) != logits.shape[0]:
            return None

        chunk_terminators = self._minicpmo45_chunk_terminator_token_ids(token_ids)
        output_token_ids = getattr(sampling_metadata, "output_token_ids", None) or []
        num_rows = logits.shape[0]
        row_params = self._minicpmo45_duplex_row_params(sampling_metadata, num_rows)

        # Lookahead after a chunk terminator: re-emit it and skip sampling.
        sampled_ids: list[int] = [-1] * num_rows
        pending_rows: list[int] = []
        capture_rows = set(self._minicpmo45_duplex_capture_targets(range(num_rows)))
        for row_idx in range(num_rows):
            accepted = output_token_ids[row_idx] if row_idx < len(output_token_ids) else []
            last_accepted = next((int(t) for t in reversed(accepted) if isinstance(t, int) and t >= 0), None)
            if last_accepted in chunk_terminators:
                sampled_ids[row_idx] = last_accepted
                if row_idx in capture_rows:
                    self._minicpmo45_duplex_capture_reemit(row_idx, last_accepted, token_ids)
            else:
                pending_rows.append(row_idx)

        if pending_rows:
            kwargs = {"row_idxs": pending_rows, "token_ids": token_ids, "row_params": row_params}
            deferred = self._sample_minicpmo45_native_duplex_rows_deferred(logits, sampling_metadata, **kwargs)
            if deferred is not None:
                if len(pending_rows) == num_rows:
                    sampled = deferred.to(torch.int32)
                else:
                    sampled = index_to_device(sampled_ids, logits.device, torch.int32)
                    sampled[index_to_device(pending_rows, logits.device)] = deferred.to(torch.int32)
                return SamplerOutput(sampled_token_ids=sampled.unsqueeze(-1), logprobs_tensors=None)
            synchronous = self._sample_minicpmo45_native_duplex_rows(logits, sampling_metadata, **kwargs)
            for row_idx, sampled in zip(pending_rows, synchronous, strict=True):
                sampled_ids[row_idx] = sampled
                self._record_minicpmo45_duplex_terminator(row_idx, sampled, token_ids)

        return SamplerOutput(
            sampled_token_ids=index_to_device(sampled_ids, logits.device, torch.int32).unsqueeze(-1),
            logprobs_tensors=None,
        )

    def _minicpmo45_duplex_row_params(
        self,
        sampling_metadata: SimpleNamespace,
        num_rows: int,
    ) -> list[tuple[float, float, float]]:
        """Every row's (temperature, top_k, top_p): host copies when present, else one device read per parameter."""
        host = getattr(self, "_minicpmo45_duplex_row_sampling_host", None) or {}
        columns = []
        for column, (name, default) in enumerate((("temperature", 0.7), ("top_k", 100), ("top_p", 0.8))):
            value = getattr(sampling_metadata, name, None)
            if not isinstance(value, torch.Tensor):
                columns.append([self._sampling_metadata_value(sampling_metadata, name, 0, default)] * num_rows)
            elif value.numel() == num_rows and host.keys() >= set(range(num_rows)):
                columns.append([float(host[row][column]) for row in range(num_rows)])
            elif value.numel() == 0:
                columns.append([default] * num_rows)
            else:
                flat = [float(v) for v in value.reshape(-1).tolist()]
                columns.append([flat[min(row, len(flat) - 1)] for row in range(num_rows)])
        return list(zip(*columns, strict=True))

    def _minicpmo45_policy_limit(self, name: str, default: int) -> int:
        """A per-chunk duplex limit set on the model (``0``/``None`` mean ``default``)."""
        return int(getattr(self, name, default) or default)

    def _minicpmo45_duplex_forbidden_index(self, token_ids: dict[str, int], vocab: int, device) -> torch.Tensor | None:
        """``_minicpmo45_native_forbidden_token_ids`` inside the vocab, as a cached device index."""
        key = (vocab, str(device))
        cache = getattr(self, "_minicpmo45_duplex_forbidden_index_cache", None)
        if cache is None or cache[0] != key:
            forbidden = self._minicpmo45_native_forbidden_token_ids(token_ids)
            valid = sorted({token_id for token_id in forbidden if 0 <= token_id < vocab})
            cache = (key, torch.tensor(valid, dtype=torch.long, device=device) if valid else None)
            self._minicpmo45_duplex_forbidden_index_cache = cache
        return cache[1]

    @staticmethod
    def _minicpmo45_duplex_recent_tokens(
        sampling_metadata: SimpleNamespace, row_idxs: list[int]
    ) -> dict[int, list[int]]:
        """Each row's accepted output tokens (the current chunk's history), placeholders dropped."""
        output_token_ids = getattr(sampling_metadata, "output_token_ids", None) or []
        rows = {row_idx: output_token_ids[row_idx] if row_idx < len(output_token_ids) else () for row_idx in row_idxs}
        return {row: [int(t) for t in tokens if isinstance(t, int) and t >= 0] for row, tokens in rows.items()}

    def _minicpmo45_duplex_capped_rows(
        self, row_idxs: list[int], recent: dict[int, list[int]], token_ids: dict[str, int]
    ) -> dict[int, str]:
        """End an exhausted chunk before sampling, without discarding a sampled token.

        Returns the capped rows with the forcing reason each: the request cap,
        the chunk token cap and the soft character target are distinct forced
        classes, all resolved without a draw.

        The character budget is a soft chunk target: a whole token may cross
        it. Only a complete accepted prefix ends the next step; a trailing
        replacement character may still need another token's UTF-8 bytes.
        Token/request caps remain hard; explicit force-listen bypasses only
        the soft character target. Exhausted budgets precede any special draw.
        """
        limit = self._minicpmo45_policy_limit(
            "max_new_speak_tokens_per_chunk", MiniCPMO45DuplexPolicy.DEFAULT_MAX_NEW_SPEAK_TOKENS_PER_CHUNK
        )
        delegate_id = token_ids.get("delegate_token_id", -1)
        request_max = {row_idx: self._minicpmo45_duplex_row_request_max_tokens(row_idx) for row_idx in row_idxs}
        in_delegate: dict[int, bool] = {}
        row_limit: dict[int, int] = {}
        for row, request in request_max.items():
            state = self._minicpmo45_duplex_state_for_row(row)
            is_delegate = delegate_id >= 0 and (
                delegate_id in recent[row] or bool(getattr(state, "in_delegate_unit", False))
            )
            in_delegate[row] = is_delegate
            if is_delegate:
                delegate_cap = getattr(state, "max_delegate_query_tokens", None)
                effective = delegate_cap if isinstance(delegate_cap, int) and delegate_cap > 0 else (request or 256)
                row_limit[row] = effective if request is None else min(effective, request)
            else:
                speak_cap = getattr(state, "max_speak_tokens_per_chunk", None)
                effective = speak_cap if isinstance(speak_cap, int) and speak_cap > 0 else limit
                row_limit[row] = effective if request is None else min(effective, request)
        capped: dict[int, str] = {}
        for row, row_cap in row_limit.items():
            if len(recent[row]) >= max(1, row_cap - 1):
                request = request_max[row]
                capped[row] = "request_token_cap" if request is not None and request <= row_cap else "chunk_token_cap"
        max_chars = self._minicpmo45_policy_limit(
            "max_speak_chars_per_chunk", MiniCPMO45DuplexPolicy.DEFAULT_MAX_SPEAK_CHARS_PER_CHUNK
        )
        decode = getattr(self._minicpmo45_tokenizer(), "decode", None)
        if max_chars <= 0 or not callable(decode):
            return capped
        for row in row_idxs:
            payload = self._minicpmo45_duplex_payload_for_row(row)
            if (
                row in capped
                or in_delegate.get(row)
                or (isinstance(payload, dict) and payload.get("force_listen") is True)
            ):
                continue
            chunk = self._minicpmo45_current_chunk_tokens(recent[row], token_ids)
            try:
                try:
                    text = decode(chunk, skip_special_tokens=True)
                except TypeError:
                    text = decode(chunk)
            except Exception:
                logger.debug(
                    "MiniCPM-o soft character-cap decode failed for row %s; retaining hard token/request caps.",
                    row,
                    exc_info=True,
                )
                continue
            # Invalid UTF-8 may also leave U+FFFD; hard token/request caps bound this fallback.
            if isinstance(text, str) and not text.endswith("\ufffd") and len(text) >= max_chars:
                capped[row] = "chunk_char_cap"
        return capped

    def _minicpmo45_duplex_boundary_hits(
        self,
        logits: torch.Tensor,
        rows: list[int],
        chunk_eos_id: int,
        sampling_metadata: SimpleNamespace,
        *,
        probs_out: dict[int, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Whether each row's boundary draw (the released StreamDecoder's first pass) picks chunk_eos.

        The drawn token only matters when it is chunk_eos, so a Bernoulli at
        ``P(sample == chunk_eos)`` drawn with the row's generator is the same
        decision, using a batched softmax without a multinomial per row.

        ``probs_out`` (capture only) receives, per row position, that Bernoulli
        parameter recomputed in fp32; the draw keeps the logits' dtype, so a
        BF16 row whose probability rounds to 1.0 still records ``log p0 < 0``.
        ``None`` computes no probability a greedy decision does not need.
        """
        rows_logits = logits[index_to_device(rows, logits.device)]
        all_greedy = bool(getattr(sampling_metadata, "all_greedy", False))
        if probs_out is not None:
            capture_probs = self._duplex_boundary_chunk_eos_probs(rows_logits.float(), chunk_eos_id)
            for local_idx in range(len(rows)):
                probs_out[local_idx] = capture_probs[local_idx : local_idx + 1]
        if all_greedy:
            return torch.argmax(rows_logits, dim=-1) == chunk_eos_id
        probs = self._duplex_boundary_chunk_eos_probs(rows_logits, chunk_eos_id)
        generators = self._minicpmo45_duplex_effective_generators(sampling_metadata)
        draws = [torch.rand((), generator=generators.get(row_idx), device=logits.device) for row_idx in rows]
        return torch.stack(draws) < probs

    def _minicpmo45_duplex_stage2_draws(
        self,
        logits: torch.Tensor,
        rows: list[int],
        recent: dict[int, list[int]],
        token_ids: dict[str, int],
        row_params: list[tuple[float, float, float]],
        sampling_metadata: SimpleNamespace,
        rewinds: dict[int, Callable[[], None]] | None = None,
        *,
        logprobs_out: dict[int, torch.Tensor] | None = None,
        raw_out: dict[int, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Each row's stage-2 token: forbidden ids masked, repetition penalty, then greedy or a candidate draw.

        ``rewinds`` receives, per row position, a call undoing that row's draw.

        A row whose payload carries ``listen_prob_scale`` / ``listen_top_k``
        gets the released ``StreamDecoder.decode`` listen treatment: the listen
        logit is scaled after the repetition penalty, and ``<|listen|>``
        ranking within ``listen_top_k`` returns it outright. The early return
        replaces the drawn token; the draw itself still runs on device (the
        deferred path cannot skip it without a host read), and ``rewinds``
        carries a call per drawn row so each caller can undo the draw for an
        early row — matching the reference, which returns before sampling.
        The second return is that early-return mask, ``None`` when no row
        asked for ``listen_top_k``.

        ``logprobs_out`` (capture only) receives, per row position, the
        pre-truncation measure of the row's draw: the forbidden-masked logits
        before the repetition penalty and the listen logit scale, at the row's
        temperature (greedy rows: 1). ``raw_out`` receives that draw itself,
        before the early return overrides it. Both stay ``None`` with capture
        off, and then no probability is computed.
        """
        device, vocab = logits.device, logits.shape[-1]
        all_greedy = bool(getattr(sampling_metadata, "all_greedy", False))
        generators = self._minicpmo45_duplex_effective_generators(sampling_metadata)
        rows_logits = logits[index_to_device(rows, device)]
        stage2_logits = rows_logits.clone()
        forbidden_index = self._minicpmo45_duplex_forbidden_index(token_ids, vocab, device)
        if forbidden_index is not None:
            stage2_logits.index_fill_(1, forbidden_index, float("-inf"))
        history_size = MiniCPMO45DuplexPolicy.REPETITION_HISTORY_SIZE
        penalty_rows: list[int] = []
        penalty_cols: list[int] = []
        for local_idx, row_idx in enumerate(rows):
            state = self._minicpmo45_duplex_state_for_row(row_idx)
            repetition_tokens = getattr(state, "generated_tokens", None) or recent[row_idx]
            penalized = [token_id for token_id in set(repetition_tokens[-history_size:]) if 0 <= token_id < vocab]
            penalty_rows.extend([local_idx] * len(penalized))
            penalty_cols.extend(penalized)
        if penalty_rows:
            # Distinct (row, col) pairs, so one indexed division equals dividing each once.
            rows_t, cols_t = index_to_device(penalty_rows, device), index_to_device(penalty_cols, device)
            stage2_logits[rows_t, cols_t] = stage2_logits[rows_t, cols_t] / _REPETITION_PENALTY

        listen_id = int(token_ids.get("listen_token_id", -1))
        early_mask: torch.Tensor | None = None
        if 0 <= listen_id < vocab:
            # The released StreamDecoder takes listen_prob_scale / listen_top_k
            # per streaming_generate call; serving keeps them constant per
            # session and carries them on the append payload (like force_listen).
            # The neutral defaults (1.0 / None) leave this draw exactly as it is.
            scale_locals: list[int] = []
            scale_values: list[float] = []
            top_k_by_local: dict[int, int] = {}
            for local_idx, row_idx in enumerate(rows):
                payload = self._minicpmo45_duplex_payload_for_row(row_idx)
                if not isinstance(payload, dict):
                    continue
                scale = payload.get("listen_prob_scale")
                if isinstance(scale, (int, float)) and not isinstance(scale, bool) and float(scale) != 1.0:
                    scale_locals.append(local_idx)
                    scale_values.append(float(scale))
                top_k = payload.get("listen_top_k")
                if isinstance(top_k, int) and not isinstance(top_k, bool) and top_k > 0:
                    top_k_by_local[local_idx] = int(top_k)
            if scale_locals:
                # The released decoder multiplies the listen logit after the
                # repetition penalty and before the final draw.
                locals_t = index_to_device(scale_locals, device)
                column = to_device_nonblocking(torch.tensor([listen_id] * len(scale_locals), dtype=torch.long), device)
                values = to_device_nonblocking(torch.tensor(scale_values, dtype=stage2_logits.dtype), device)
                stage2_logits[locals_t, column] = stage2_logits[locals_t, column] * values
            if top_k_by_local:
                # The released decoder counts strictly greater logits, so a
                # tied top-of-distribution listen still ranks within the bound.
                thresholds = torch.zeros(len(rows), dtype=torch.long, device=device)
                for local_idx, top_k in top_k_by_local.items():
                    # Ranks count strictly greater logits, so they never exceed
                    # the vocabulary: every bound above vocab + 1 is behavior-
                    # identical to vocab + 1. Clamping keeps the torch.long
                    # assignment in range for any positive integer a session
                    # passes, instead of raising during decoding.
                    thresholds[local_idx] = min(top_k, vocab + 1)
                ranks = (stage2_logits > stage2_logits[:, listen_id].unsqueeze(1)).sum(dim=-1)
                early_mask = ranks < thresholds

        samples: list[torch.Tensor | None] = [None] * len(rows)
        greedy = [local for local, row_idx in enumerate(rows) if all_greedy or float(row_params[row_idx][0]) <= 0]
        if greedy:
            greedy_sample = torch.argmax(stage2_logits[index_to_device(greedy, device)], dim=-1)
            for pos, local_idx in enumerate(greedy):
                samples[local_idx] = greedy_sample[pos : pos + 1]
        drawn = [local_idx for local_idx in range(len(rows)) if samples[local_idx] is None]
        # One uniform per row from its generator, in row order, then a batched draw per (top_k, top_p) group.
        uniforms: dict[int, torch.Tensor] = {}
        groups: dict[tuple[int, float], list[int]] = {}
        for local_idx in drawn:
            generator = generators.get(rows[local_idx])
            if rewinds is not None:
                # The synchronous path may draw without a per-row generator
                # (the process-wide RNG), which cannot be rewound.
                rewinds[local_idx] = _generator_rewind(generator) if generator is not None else (lambda: None)
            uniforms[local_idx] = torch.rand((), generator=generator, device=device)
            _temperature, top_k, top_p = row_params[rows[local_idx]]
            groups.setdefault((int(top_k), float(top_p)), []).append(local_idx)
        if drawn:
            temps = None
            pinned = getattr(self, "_minicpmo45_duplex_pinned_rows", None) or {}
            for (top_k, top_p), members in groups.items():
                # The force-listen mask leaves exactly one finite logit. Skip
                # full-vocabulary sorting and tie scans, keeping the draws and
                # rewinds above so subsequent stochastic answers are unchanged.
                if (
                    pinned
                    and logprobs_out is None
                    and raw_out is None
                    and all(pinned.get(rows[i]) == "force_listen" for i in members)
                    and 0 <= listen_id < vocab
                    and listen_id not in self._minicpmo45_native_forbidden_token_ids(token_ids)
                ):
                    listen = torch.full((1,), listen_id, device=device, dtype=torch.long)
                    for i in members:
                        samples[i] = listen
                    continue
                # Device-side row gathers: a python-list index would stage a
                # pageable host copy and block the host on queued GPU work.
                if temps is None:
                    host_temps = torch.tensor([float(row_params[r][0]) for r in rows], dtype=stage2_logits.dtype)
                    temps = to_device_nonblocking(host_temps, device).view(-1, 1)
                members_t = index_to_device(members, device)
                group_logits = stage2_logits[members_t] / temps[members_t]
                candidates = self._duplex_top_k_top_p_candidates(group_logits, top_k=top_k, top_p=top_p)
                group_uniforms = torch.stack([uniforms[local_idx] for local_idx in members])
                draws = self._duplex_draw_candidates(group_logits, candidates, group_uniforms)
                for i, local_idx in enumerate(members):
                    samples[local_idx] = draws[i : i + 1]
        tokens = torch.cat(samples)  # type: ignore[arg-type]
        if raw_out is not None:
            for local_idx in range(len(rows)):
                raw_out[local_idx] = tokens[local_idx : local_idx + 1]
        if logprobs_out is not None:
            greedy_rows = set(greedy)
            temperatures = [
                1.0 if local_idx in greedy_rows else float(row_params[row_idx][0])
                for local_idx, row_idx in enumerate(rows)
            ]
            logprobs = (
                masked_log_softmax(
                    rows_logits, forbidden_index, to_device_nonblocking(torch.tensor(temperatures), device)
                )
                .gather(1, tokens.view(-1, 1))
                .squeeze(-1)
            )
            for local_idx in range(len(rows)):
                logprobs_out[local_idx] = logprobs[local_idx : local_idx + 1]
        if early_mask is not None:
            # The early return is an override: the draw above consumed its
            # uniform, so both sampling paths rewind the row's generator
            # to match the reference's zero net RNG consumption.
            tokens = torch.where(early_mask, torch.full_like(tokens, listen_id), tokens)
        return tokens, early_mask

    def _sample_minicpmo45_native_duplex_rows(
        self,
        logits: torch.Tensor,
        sampling_metadata: SimpleNamespace,
        *,
        row_idxs: list[int],
        token_ids: dict[str, int],
        row_params: list[tuple[float, float, float]],
    ) -> list[int]:
        """Sample duplex rows with at most two host reads: the boundary decisions, then the stage-2 tokens.

        Per row: chunk_eos at the speak-length cap, else the boundary draw, else
        the stage-2 draw and the listen->tts_bos rewrite. Each
        row's own generator draws as it would one row at a time; rows sharing
        the process-wide generator draw every boundary before any stage-2 token.

        Capture rows stash one payload each: the kind, reason and logprob of
        how the row was resolved.
        """
        chunk_eos_id = token_ids.get("chunk_eos_token_id", -1)
        recent = self._minicpmo45_duplex_recent_tokens(sampling_metadata, row_idxs)
        capture_targets = self._minicpmo45_duplex_capture_targets(row_idxs)
        capture_rows = set(capture_targets)
        resolved: dict[int, int] = {}
        capped_reasons: dict[int, str] = {}
        boundary_probs: dict[int, float] = {}
        if 0 <= chunk_eos_id < logits.shape[-1]:
            capped_reasons = self._minicpmo45_duplex_capped_rows(row_idxs, recent, token_ids)
            resolved = dict.fromkeys(capped_reasons, chunk_eos_id)
            boundary = [row_idx for row_idx in row_idxs if row_idx not in resolved]
            if boundary:
                probs_out: dict[int, torch.Tensor] | None = {} if capture_rows else None
                hits = self._minicpmo45_duplex_boundary_hits(
                    logits, boundary, chunk_eos_id, sampling_metadata, probs_out=probs_out
                )
                if probs_out is not None:
                    boundary_probs = dict(zip(boundary, _side_channel_column(probs_out, len(boundary)), strict=True))
                resolved.update(
                    (row_idx, chunk_eos_id) for row_idx, hit in zip(boundary, hits.tolist(), strict=True) if hit
                )
        stage2_rows = [row_idx for row_idx in row_idxs if row_idx not in resolved]
        raw_sampled: dict[int, int] = {}
        stage2_logprobs: dict[int, float] = {}
        early_rows: set[int] = set()
        rewritten_rows: set[int] = set()
        if stage2_rows:
            rewinds: dict[int, Callable[[], None]] = {}
            logprobs_out: dict[int, torch.Tensor] | None = {} if capture_rows else None
            raw_out: dict[int, torch.Tensor] | None = {} if capture_rows else None
            draws, early_mask = self._minicpmo45_duplex_stage2_draws(
                logits,
                stage2_rows,
                recent,
                token_ids,
                row_params,
                sampling_metadata,
                rewinds,
                logprobs_out=logprobs_out,
                raw_out=raw_out,
            )
            early_flags = early_mask.tolist() if early_mask is not None else [False] * len(stage2_rows)
            if logprobs_out is not None and raw_out is not None:
                raw_sampled = dict(zip(stage2_rows, _side_channel_column(raw_out, len(stage2_rows)), strict=True))
                stage2_logprobs = dict(
                    zip(stage2_rows, _side_channel_column(logprobs_out, len(stage2_rows)), strict=True)
                )
            for position, (row_idx, sampled, early) in enumerate(
                zip(stage2_rows, draws.tolist(), early_flags, strict=True)
            ):
                if early:
                    # The released decoder returns before the stage-2 draw, so
                    # an early listen consumes no random number: put the row's
                    # generator back where the reference leaves it.
                    rewinds.get(position, lambda: None)()
                    early_rows.add(row_idx)
                else:
                    self._record_minicpmo45_duplex_generation_token(row_idx, sampled)
                resolved[row_idx] = self._finalize_minicpmo45_native_duplex_sample(row_idx, sampled, token_ids)
                if resolved[row_idx] != sampled:
                    rewritten_rows.add(row_idx)
        pinned = getattr(self, "_minicpmo45_duplex_pinned_rows", None) or {}
        for row_idx in capture_targets:
            self._minicpmo45_duplex_capture_row(
                row_idx,
                resolved[row_idx],
                token_ids,
                row_params,
                reason=capped_reasons.get(row_idx) or pinned.get(row_idx),
                boundary_prob=boundary_probs.get(row_idx),
                stage2_logprob=stage2_logprobs.get(row_idx),
                raw_sampled=raw_sampled.get(row_idx),
                early=row_idx in early_rows,
                rewritten=row_idx in rewritten_rows,
            )
        return [int(resolved[row_idx]) for row_idx in row_idxs]

    def _sample_minicpmo45_native_duplex_rows_deferred(
        self,
        logits: torch.Tensor,
        sampling_metadata: SimpleNamespace,
        *,
        row_idxs: list[int],
        token_ids: dict[str, int],
        row_params: list[tuple[float, float, float]],
    ) -> torch.Tensor | None:
        """``_sample_minicpmo45_native_duplex_rows`` decided on the device without a host sync, or ``None``.

        Host state is committed a step later (``_commit_minicpmo45_duplex_pending_samples``). Stage 2
        is drawn for every uncapped row; a row the boundary resolves has its generator rewound at
        commit, so generators advance as on the synchronous path. Process-wide generator rows can not
        be rewound alone and keep the step synchronous.

        Capture rows never take this path: their payloads must arrive at step
        time, and a commit one sampling step later would ride the next unit's
        delivery. Capture sessions pay the synchronous host read instead.
        """
        if self._minicpmo45_duplex_capture_targets(row_idxs):
            return None
        device, vocab = logits.device, logits.shape[-1]
        chunk_eos_id = token_ids.get("chunk_eos_token_id", -1)
        has_chunk_eos = 0 <= chunk_eos_id < vocab
        all_greedy = bool(getattr(sampling_metadata, "all_greedy", False))
        generators = getattr(sampling_metadata, "generators", {}) or {}
        recent = self._minicpmo45_duplex_recent_tokens(sampling_metadata, row_idxs)
        capped = self._minicpmo45_duplex_capped_rows(row_idxs, recent, token_ids) if has_chunk_eos else {}
        stage2_rows = [row_idx for row_idx in row_idxs if row_idx not in capped]
        drawn_rows = [row_idx for row_idx in stage2_rows if not (all_greedy or float(row_params[row_idx][0]) <= 0)]
        if any(generators.get(row_idx) is None for row_idx in drawn_rows):
            return None
        final = torch.full((len(row_idxs),), max(chunk_eos_id, 0), dtype=torch.long, device=device)
        position = {row_idx: pos for pos, row_idx in enumerate(row_idxs)}
        rewinds: dict[int, Callable[[], None]] = {}
        if stage2_rows:
            positions_t = index_to_device([position[row_idx] for row_idx in stage2_rows], device)
            hit = (
                self._minicpmo45_duplex_boundary_hits(logits, stage2_rows, chunk_eos_id, sampling_metadata)
                if has_chunk_eos
                else torch.zeros(len(stage2_rows), dtype=torch.bool, device=device)
            )
            # Always capture the per-row rewinds: an early listen must undo its
            # stage-2 draw even when no chunk_eos boundary needs one.
            rewinds_into = rewinds
            raw, early_mask = self._minicpmo45_duplex_stage2_draws(
                logits, stage2_rows, recent, token_ids, row_params, sampling_metadata, rewinds_into
            )
            token = raw
            listen_id = token_ids.get("listen_token_id", -1)
            if 0 <= listen_id:
                # The host rewrite of a sampled listen (to tts_bos inside an open turn), decided per row.
                rewritten = [
                    self._finalize_minicpmo45_native_duplex_sample(r, listen_id, token_ids) for r in stage2_rows
                ]
                if any(value != listen_id for value in rewritten):
                    token = torch.where(token == listen_id, index_to_device(rewritten, device), token)
            if has_chunk_eos:
                token = torch.where(hit, torch.full_like(token, chunk_eos_id), token)
            final[positions_t] = token

        # One pinned copy of (final, raw stage-2 sample, boundary hit, listen
        # early-return) per row for the commit; the host reads it once the
        # runner has waited for it.
        packed = torch.stack(
            [final, torch.full_like(final, -1), torch.zeros_like(final), torch.zeros_like(final)], dim=1
        )
        if stage2_rows:
            packed[positions_t, 1] = raw
            packed[positions_t, 2] = hit.long()
            if early_mask is not None:
                packed[positions_t, 3] = early_mask.long()
        host = torch.empty(packed.shape, dtype=packed.dtype, pin_memory=device.type == "cuda")
        host.copy_(packed, non_blocking=True)
        event = torch.cuda.Event() if device.type == "cuda" else None
        if event is not None:
            event.record()
        self._minicpmo45_duplex_pending_samples = _MiniCPMO45PendingSamples(
            host=host,
            event=event,
            row_idxs=list(row_idxs),
            stage2=[row_idx not in capped for row_idx in row_idxs],
            rewinds={position[stage2_rows[local_idx]]: rewind for local_idx, rewind in rewinds.items()},
            token_ids=token_ids,
            row_sessions=getattr(self, "_minicpmo45_duplex_row_sessions", None),
            row_payloads=getattr(self, "_minicpmo45_duplex_row_payloads", None),
        )
        return final

    def _commit_minicpmo45_duplex_pending_samples(self, *, session_ids: set[str] | None = None) -> None:
        """Apply the host state updates of the last deferred step, in the synchronous path's order.

        With ``session_ids``, only when that step sampled one of them: a
        caller building those sessions' next appends needs their latches, and
        must not wait for an unrelated step otherwise.
        """
        pending = getattr(self, "_minicpmo45_duplex_pending_samples", None)
        if pending is None:
            return
        if session_ids is not None:
            sessions = pending.row_sessions or {}
            if not any(sessions.get(row_idx) in session_ids for row_idx in pending.row_idxs):
                return
        self._minicpmo45_duplex_pending_samples = None
        if pending.event is not None:
            pending.event.synchronize()
        values = pending.host.tolist()
        saved = (
            getattr(self, "_minicpmo45_duplex_row_sessions", None),
            getattr(self, "_minicpmo45_duplex_row_payloads", None),
        )
        self._minicpmo45_duplex_row_sessions = pending.row_sessions
        self._minicpmo45_duplex_row_payloads = pending.row_payloads
        try:
            for pos, row_idx in enumerate(pending.row_idxs):
                _final, raw, hit, early = values[pos]
                if pending.stage2[pos] and (hit or early):
                    # A boundary hit and a listen_top_k early return both mean
                    # the released decoder never reaches the stage-2 draw: undo
                    # it, so the row's generator stands where the reference
                    # leaves it.
                    pending.rewinds.get(pos, lambda: None)()
                elif pending.stage2[pos]:
                    self._record_minicpmo45_duplex_generation_token(row_idx, int(raw))
            for pos, row_idx in enumerate(pending.row_idxs):
                self._record_minicpmo45_duplex_terminator(row_idx, int(values[pos][0]), pending.token_ids)
        finally:
            self._minicpmo45_duplex_row_sessions, self._minicpmo45_duplex_row_payloads = saved

    @staticmethod
    def _minicpmo45_current_chunk_tokens(
        tokens: list[int],
        token_ids: dict[str, int],
    ) -> list[int]:
        boundaries = {
            token_ids.get("listen_token_id", -1),
            token_ids.get("chunk_eos_token_id", -1),
            token_ids.get("chunk_tts_eos_token_id", -1),
            token_ids.get("turn_eos_token_id", -1),
        }
        start = 0
        for idx, token_id in enumerate(tokens):
            if token_id in boundaries:
                start = idx + 1
        return list(tokens[start:])

    def _minicpmo45_duplex_state_for_row(self, row_idx: int):
        row_sessions = getattr(self, "_minicpmo45_duplex_row_sessions", None)
        session_key = row_sessions.get(row_idx) if isinstance(row_sessions, dict) else None
        if not session_key:
            return None
        helper = getattr(self, "_minicpmo45_duplex_data_plane_helper", None)
        sessions = getattr(helper, "sessions", None) if helper is not None else None
        return sessions.get(session_key) if isinstance(sessions, dict) else None

    def _minicpmo45_duplex_payload_for_row(self, row_idx: int) -> dict[str, Any] | None:
        row_payloads = getattr(self, "_minicpmo45_duplex_row_payloads", None)
        payload = row_payloads.get(row_idx) if isinstance(row_payloads, dict) else None
        return payload if isinstance(payload, dict) else None

    def _minicpmo45_duplex_row_request_max_tokens(self, row_idx: int) -> int | None:
        row_max_tokens = getattr(self, "_minicpmo45_duplex_row_max_tokens", None)
        value = row_max_tokens.get(row_idx) if isinstance(row_max_tokens, dict) else None
        try:
            max_tokens = int(value)
        except (TypeError, ValueError):
            return None
        return max_tokens if max_tokens > 0 else None

    def _action_capture(self) -> DuplexActionCaptureProducer:
        """The model's capture producer, created on first use: ``__init__`` may not have run."""
        producer = getattr(self, "_action_capture_producer", None)
        if producer is None:
            producer = self._action_capture_producer = DuplexActionCaptureProducer()
        return producer

    def _minicpmo45_duplex_capture_targets(self, row_idxs: Iterable[int]) -> list[int]:
        """The rows among ``row_idxs`` whose sessions have capture on this step; empty when off."""
        step: CaptureStep | None = getattr(self, "_minicpmo45_capture_step", None)
        return step.targets(row_idxs) if step is not None else []

    def _minicpmo45_duplex_effective_generators(self, sampling_metadata: SimpleNamespace) -> dict[int, Any]:
        """The generator map this step's draws consume: the metadata's, the capture rows' derived ones overriding."""
        producer = getattr(self, "_action_capture_producer", None)
        if producer is None:
            return getattr(sampling_metadata, "generators", {}) or {}
        return producer.effective_generators(sampling_metadata)

    def _minicpmo45_duplex_capture_unit_index(self, row_idx: int) -> int:
        """The row's capture ``unit_index``: its session's unit counter, constant across a unit's decode steps."""
        return getattr(self._minicpmo45_duplex_state_for_row(row_idx), "audio_chunk_idx", 0)

    @staticmethod
    def _minicpmo45_terminator_kind(token: int, token_ids: dict[str, int]) -> str:
        """The name of the chunk terminator ``token``, ``"unknown"`` when it is none of them."""
        for name, key in (
            ("listen", "listen_token_id"),
            ("chunk_eos", "chunk_eos_token_id"),
            ("chunk_tts_eos", "chunk_tts_eos_token_id"),
            ("turn_eos", "turn_eos_token_id"),
        ):
            if token_ids.get(key) == token:
                return name
        return "unknown"

    def _minicpmo45_duplex_capture_row(
        self,
        row_idx: int,
        token: int,
        token_ids: dict[str, int],
        row_params: list[tuple[float, float, float]],
        *,
        reason: str | None,
        boundary_prob: float | None,
        stage2_logprob: float | None,
        raw_sampled: int | None,
        early: bool,
        rewritten: bool,
    ) -> None:
        """Stash a capture row's unit payload: kind, reason and logprob by how the row was resolved.

        Args:
            row_idx: A capture row of this step.
            token: The emitted token.
            token_ids: The duplex special-token ids.
            row_params: Per-row ``(temperature, top_k, top_p)``.
            reason: The forcing class when a budget cap or a policy mask resolved
                the row before any draw (a cap outranks a mask), else ``None``.
            boundary_prob: ``P(chunk_eos)`` of the raw-softmax boundary draw;
                ``None`` when the row was capped or has no boundary stage.
            stage2_logprob: The pre-truncation measure of the policy's stage-2
                draw; ``None`` when the boundary hit or the row was capped.
            raw_sampled: That draw, before the listen early return replaced it;
                ``None`` when the boundary hit or the row was capped.
            early: The listen early return replaced the draw (its uniform was rewound).
            rewritten: The listen -> tts_bos rewrite replaced the token.
        """
        producer = self._action_capture()
        capture_row = producer.step.rows.get(row_idx)
        if capture_row is None:
            raise KeyError(f"row {row_idx} is not a capture row of this step")
        kind, action_reason, logprob = ACTION_SAMPLED, None, None
        extension: dict[str, Any] = {"repetition_penalty": _REPETITION_PENALTY}
        model_actions: list[Mapping[str, Any] | None] | None = None
        payload = self._minicpmo45_duplex_payload_for_row(row_idx)
        for name in ("listen_prob_scale", "listen_top_k"):
            if isinstance(payload, dict) and name in payload:
                extension[name] = payload[name]
        if reason is not None:
            kind, action_reason = ACTION_FORCED, reason
        elif raw_sampled is None:
            # Boundary hit: the raw-softmax Bernoulli parameter the draw was compared against.
            logprob = capture_log(boundary_prob) if boundary_prob is not None else None
        else:
            # The policy's own draw, kept or replaced: the two-stage joint.
            logprob = stage2_logprob if boundary_prob is None else capture_log1m(boundary_prob) + stage2_logprob
            if rewritten or early:
                kind, action_reason = ACTION_FORCED, "mid_turn_listen_rewrite" if rewritten else "listen_top_k_early"
                action_model: dict[str, Any] = {"sampled_token": int(raw_sampled)}
                if early:
                    action_model["listen_top_k_early"] = True
                model_actions = [{"minicpmo_duplex": action_model}]
        terminators: list[dict[str, Any]] = []
        if token in self._minicpmo45_chunk_terminator_token_ids(token_ids):
            terminators.append({"token_id": int(token), "kind": self._minicpmo45_terminator_kind(token, token_ids)})
        temperature, top_k, top_p = row_params[row_idx]
        producer.stash(
            row_idx,
            build_unit_payload(
                session_id=capture_row.session_id,
                stage_id=_CAPTURE_STAGE_ID,
                unit_index=self._minicpmo45_duplex_capture_unit_index(row_idx),
                seq=producer.next_seq(capture_row.session_id, capture_row.epoch, capture_row.envelope_seq),
                epoch=capture_row.epoch,
                token_ids=[int(token)],
                logprobs=[logprob],
                action_kinds=[kind],
                reason_codes=[action_reason],
                stream_names=["boundary" if terminators else "content"],
                streams=_CAPTURE_STREAMS,
                terminators=terminators,
                sampling_params={"temperature": float(temperature), "top_k": int(top_k), "top_p": float(top_p)},
                effective_seed=producer.effective_seed(row_idx),
                response_index=producer.response_index(row_idx),
                model={"minicpmo_duplex": extension},
                model_actions=model_actions,
            ),
        )

    def _minicpmo45_duplex_capture_reemit(self, row_idx: int, token: int, token_ids: dict[str, int]) -> None:
        """Stash the terminator lookahead's re-emission under the terminator's unit: the same action, no draw."""
        producer = self._action_capture()
        capture_row = producer.step.rows.get(row_idx)
        if capture_row is None:
            raise KeyError(f"row {row_idx} is not a capture row of this step")
        producer.stash(
            row_idx,
            build_unit_payload(
                session_id=capture_row.session_id,
                stage_id=_CAPTURE_STAGE_ID,
                unit_index=self._minicpmo45_duplex_capture_unit_index(row_idx),
                seq=producer.next_seq(capture_row.session_id, capture_row.epoch, capture_row.envelope_seq),
                epoch=capture_row.epoch,
                token_ids=[int(token)],
                logprobs=[None],
                action_kinds=[ACTION_REEMIT],
                reason_codes=["terminator_reemit"],
                stream_names=["boundary"],
                streams=_CAPTURE_STREAMS,
                terminators=[{"token_id": int(token), "kind": self._minicpmo45_terminator_kind(token, token_ids)}],
                response_index=producer.response_index(row_idx),
            ),
        )

    def _finalize_minicpmo45_native_duplex_sample(
        self,
        row_idx: int,
        sampled: int,
        token_ids: dict[str, int],
    ) -> int:
        listen_id = token_ids.get("listen_token_id", -1)
        tts_bos_id = token_ids.get("tts_bos_token_id", -1)
        state = self._minicpmo45_duplex_state_for_row(row_idx)
        payload = self._minicpmo45_duplex_payload_for_row(row_idx)
        force_listen = isinstance(payload, dict) and payload.get("force_listen") is True
        keep_listen = self._keeps_speech_listen(state, payload)
        if (
            sampled == listen_id
            and 0 <= tts_bos_id
            and state is not None
            and not force_listen
            and not keep_listen
            and not getattr(state, "explicit_response_awaiting_content", False)
            and (
                (
                    not getattr(state, "current_turn_ended", True)
                    and not getattr(state, "allow_speech_interruption", False)
                )
                or (
                    getattr(state, "pending_speech_context", False)
                    and (
                        getattr(state, "idle_reply_due", False)
                        or (isinstance(payload, dict) and payload.get("_native_explicit_reply") is True)
                    )
                )
            )
        ):
            return int(tts_bos_id)
        return int(sampled)

    @staticmethod
    def _keeps_speech_listen(state: Any, payload: dict[str, Any] | None) -> bool:
        """An opted-in session keeps a sampled listen when its unit carries the user's speech."""
        return (
            getattr(state, "keep_listen_on_speech", False)
            and isinstance(payload, dict)
            and payload.get("is_speech") is True
        )

    @classmethod
    def _keeps_listen_this_step(cls, state: Any, payload: dict[str, Any] | None) -> bool:
        """A listen this step returns is a kept speech yield: open turn, opted in, user speech, nothing forced."""
        return (
            not getattr(state, "current_turn_ended", True)
            and cls._keeps_speech_listen(state, payload)
            and isinstance(payload, dict)
            and payload.get("force_listen") is not True
        )

    def _record_minicpmo45_duplex_generation_token(self, row_idx: int, sampled: int) -> None:
        """Track tokens returned by the model-policy decoder.

        The released StreamDecoder is constructed without special_token_ids, so
        every normally decoded token participates in repetition penalty. Forced
        listen bypasses that decoder, while chunk_eos boundary decisions return
        before this method is called.
        """
        state = self._minicpmo45_duplex_state_for_row(row_idx)
        if state is None:
            return
        payload = self._minicpmo45_duplex_payload_for_row(row_idx)
        if isinstance(payload, dict) and payload.get("force_listen") is True:
            return
        generated_tokens = getattr(state, "generated_tokens", None)
        if not isinstance(generated_tokens, list):
            generated_tokens = []
            state.generated_tokens = generated_tokens
        state.last_raw_draw = int(sampled)
        generated_tokens.append(int(sampled))
        history_size = MiniCPMO45DuplexPolicy.REPETITION_HISTORY_SIZE
        del generated_tokens[:-history_size]

    def _record_minicpmo45_duplex_terminator(self, row_idx: int, sampled: int, token_ids: dict[str, int]) -> None:
        """Remember sampled unit state for the next append.

        The scheduler session update discards the final sampled token of a
        segment before the next streaming update, but the official duplex
        format feeds it (terminator + </unit>) into the KV at every unit
        boundary, and the model's listen/speak policy depends on seeing its own
        past decisions. Text clears the turn-ended latch; <|turn_eos|> sets it
        without becoming pending, because it was forwarded in this unit."""
        state = self._minicpmo45_duplex_state_for_row(row_idx)
        if state is None:
            return
        payload = self._minicpmo45_duplex_payload_for_row(row_idx)
        payload = payload if isinstance(payload, dict) else {}
        if payload.get("force_listen") is not True and getattr(state, "idle_reply_due", False):
            logger.info("MiniCPM-o duplex post-idle reply decision session=%s token=%d", state.session_id, sampled)
            state.idle_reply_due = False
        identity = getattr(state, "prepared_append_identity", None)
        journal = getattr(state, "replay_samples", {}).get(identity[1]) if identity else None
        if journal is not None:
            journal[1].append((int(sampled), getattr(state, "last_raw_draw", None)))
            state.last_raw_draw = None
        terminator = sampled in self._minicpmo45_chunk_terminator_token_ids(token_ids)
        if not terminator:
            state.speech_after_idle = False
        if terminator:
            state.in_delegate_unit = False
        elif sampled == token_ids.get("delegate_token_id", -1):
            state.in_delegate_unit = True
            state.current_turn_ended = True
            state.pending_speech_context = False
            state.pending_speech_response_open = False
            state.explicit_response_awaiting_content = False
        in_delegate_unit = getattr(state, "in_delegate_unit", False)
        if not in_delegate_unit:
            record_turn_sample(state, sampled, token_ids, payload, terminator=terminator)
        state.pending_terminator_token = int(sampled) if terminator else None
        state.last_terminator_token = (
            int(sampled)
            if terminator or (sampled == token_ids.get("turn_eos_token_id") and not in_delegate_unit)
            else None
        )

    @staticmethod
    def _minicpmo45_chunk_terminator_token_ids(token_ids: dict[str, int]) -> set[int]:
        """Official ``chunk_terminator_token_ids``: the tokens that close a unit.

        <|turn_eos|> is deliberately absent. It ends the turn but not the
        unit: the model forwards it and keeps sampling until one of these.
        """
        return {
            int(token_id)
            for token_id in (
                token_ids.get("listen_token_id", -1),
                token_ids.get("chunk_eos_token_id", -1),
                token_ids.get("chunk_tts_eos_token_id", -1),
            )
            if token_id is not None and int(token_id) >= 0
        }

    def _minicpmo45_tokenizer(self):
        if hasattr(self, "_minicpmo45_tokenizer_cache"):
            return self._minicpmo45_tokenizer_cache
        tokenizer = None
        get_tokenizer = getattr(getattr(self, "thinker", None), "get_tokenizer", None)
        if callable(get_tokenizer):
            tokenizer = get_tokenizer()
        if tokenizer is None:
            try:
                from vllm.tokenizers import cached_tokenizer_from_config

                tokenizer = cached_tokenizer_from_config(self.vllm_config.model_config)
            except Exception:
                pass
        self._minicpmo45_tokenizer_cache = tokenizer
        return tokenizer

    def _minicpmo45_native_duplex_token_ids(self) -> dict[str, int]:
        cached = getattr(self, "_minicpmo45_native_duplex_token_ids_cache", None)
        if isinstance(cached, dict):
            return cached
        tokenizer = self._minicpmo45_tokenizer()
        cached = MiniCPMO45DuplexPolicy.token_ids_from_tokenizer(tokenizer)
        self._minicpmo45_native_duplex_token_ids_cache = cached
        return cached

    def _minicpmo45_native_duplex_prompt_rows(
        self,
        sampling_metadata: SimpleNamespace,
        unit_id: int,
        batch_size: int,
        *,
        duplex_rows: list[int] | None = None,
    ) -> list[int]:
        if duplex_rows is not None:
            rows: list[int] = []
            for row in duplex_rows:
                try:
                    row_idx = int(row)
                except (TypeError, ValueError):
                    continue
                if 0 <= row_idx < batch_size:
                    rows.append(row_idx)
            return rows

        prompt_token_ids = getattr(sampling_metadata, "prompt_token_ids", None)
        if prompt_token_ids is None:
            return []
        if prompt_token_ids.ndim == 1:
            prompt_token_ids = prompt_token_ids.unsqueeze(0)
        rows: list[int] = []
        for row_idx in range(min(batch_size, int(prompt_token_ids.shape[0]))):
            row = prompt_token_ids[row_idx]
            if torch.count_nonzero(row == unit_id).item() >= 2:
                rows.append(row_idx)
        return rows

    def _minicpmo45_native_forbidden_token_ids(self, token_ids: dict[str, int]) -> list[int]:
        tokenizer = self._minicpmo45_tokenizer()
        bad_token_ids = getattr(tokenizer, "bad_token_ids", []) if tokenizer is not None else []
        return MiniCPMO45DuplexPolicy.native_forbidden_token_ids(token_ids, bad_token_ids=bad_token_ids)

    @staticmethod
    def _sampling_metadata_value(
        sampling_metadata: SimpleNamespace,
        name: str,
        row_idx: int,
        default: float,
    ) -> float:
        value = getattr(sampling_metadata, name, None)
        if value is None:
            return default
        if isinstance(value, torch.Tensor):
            if value.numel() == 0:
                return default
            if value.ndim == 0:
                return float(value.item())
            idx = min(row_idx, int(value.numel()) - 1)
            return float(value.reshape(-1)[idx].item())
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _top_k_top_p_filter(logits: torch.Tensor, *, top_k: int, top_p: float) -> torch.Tensor:
        if top_k > 0 and top_k < logits.shape[-1]:
            kth = torch.topk(logits, top_k, dim=-1).values[..., -1, None]
            logits = logits.masked_fill(logits < kth, float("-inf"))
        if 0.0 < top_p < 1.0:
            # Stable: tied logits enter the nucleus lowest index first.
            sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1, stable=True)
            cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
            sorted_remove = cumulative_probs > top_p
            sorted_remove[..., 1:] = sorted_remove[..., :-1].clone()
            sorted_remove[..., 0] = False
            remove = torch.zeros_like(logits, dtype=torch.bool)
            remove.scatter_(dim=-1, index=sorted_indices, src=sorted_remove)
            logits = logits.masked_fill(remove, float("-inf"))
        return logits

    @staticmethod
    def _duplex_top_k_top_p_candidates(
        logits: torch.Tensor, *, top_k: int, top_p: float
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """``softmax(_top_k_top_p_filter(logits))`` on its support as ``(probs, indices, kth, ties)``, no host read.

        Nucleus order (value descending, index ascending), O(V + k log k). All logits tied at the k-th value
        stay; their count is data-dependent, so they share the last slot (index -1): the ``ties`` lowest-index
        ones the nucleus keeps, at one probability each.
        """
        vocab = logits.shape[-1]
        k = int(top_k) if top_k else 0
        if 0 < k < vocab:
            values, indices = torch.topk(logits, k, dim=-1)
            kth = values[..., -1:]
            values = values.masked_fill(values <= kth, float("-inf"))
            perm = torch.argsort(indices, dim=-1)
            values, order = torch.sort(values.gather(-1, perm), descending=True, dim=-1, stable=True)
            indices = indices.gather(-1, perm).gather(-1, order)
            tied = (logits == kth).sum(dim=-1, keepdim=True)
        else:
            values, indices = torch.sort(logits, descending=True, dim=-1, stable=True)
            kth = torch.full_like(values[..., :1], float("-inf"))
            tied = torch.zeros_like(indices[..., :1])
        # In float32, as softmax does: exponentials past the largest logit, then one division by their sum.
        values, kth_value = values.float(), kth.float()
        top = torch.maximum(values[..., :1], kth_value)
        weights, tie_weight = (values - top).exp(), torch.where(tied > 0, (kth_value - top).exp(), 0.0)
        total = weights.sum(dim=-1, keepdim=True) + tied * tie_weight
        probs, tie_prob = weights / total, tie_weight / total
        ties = tied
        if 0.0 < float(top_p) < 1.0:
            cumulative = probs.cumsum(dim=-1)
            remove = cumulative > float(top_p)
            remove[..., 1:] = remove[..., :-1].clone()
            remove[..., 0] = False
            probs = probs.masked_fill(remove, 0.0)
            # Tied token j stays while the mass before it, ``before + j * tie_prob``, is at most top_p (the
            # first candidate always does); the floor's estimate of the last j is corrected on that mass.
            before = cumulative[..., -1:]
            last = ((float(top_p) - before) / tie_prob.clamp(min=torch.finfo(torch.float32).tiny)).floor()
            last = torch.where(before + (last + 1) * tie_prob <= float(top_p), last + 1, last)
            last = torch.where(before + last * tie_prob > float(top_p), last - 1, last)
            kept = torch.where(tie_prob > 0, last + 1, torch.zeros_like(last))
            ties = torch.minimum(kept.clamp(min=0), tied.float()).long()
        probs = torch.cat([probs, ties * tie_prob], dim=-1)
        probs = probs / probs.sum(dim=-1, keepdim=True)
        return probs, torch.cat([indices, torch.full_like(indices[..., :1], -1)], dim=-1), kth, ties

    @staticmethod
    def _duplex_draw_candidates(
        logits: torch.Tensor,
        candidates: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        uniforms: torch.Tensor,
    ) -> torch.Tensor:
        """Per row, the inverse-CDF draw of ``_duplex_top_k_top_p_candidates(logits)`` at a uniform in [0, 1)."""
        probs, indices, kth, ties = candidates
        cdf = probs.cumsum(dim=-1)
        target = uniforms.view(-1, 1).to(cdf.dtype) * cdf[..., -1:]
        slot = torch.searchsorted(cdf, target, right=True).clamp(max=probs.shape[-1] - 1)
        token = indices.gather(-1, slot)
        # In the tie slot, the j-th lowest-index tied token, j uniform over the kept ties.
        block = probs[..., -1:]
        share = (target - (cdf[..., -1:] - block)) / block.clamp(min=torch.finfo(cdf.dtype).tiny) * ties
        j = torch.minimum(share.floor().clamp(min=0), (ties - 1).clamp(min=0).to(share.dtype)).long()
        tied = logits == kth
        tie_token = (tied & (tied.cumsum(dim=-1) == j + 1)).int().argmax(dim=-1, keepdim=True)
        return torch.where(slot == probs.shape[-1] - 1, tie_token, token).squeeze(-1)

    @staticmethod
    def _duplex_boundary_chunk_eos_probs(logits: torch.Tensor, chunk_eos_id: int) -> torch.Tensor:
        """Match StreamDecoder's softmax probability for the chunk boundary."""
        # Do not materialize logsumexp in the model dtype before subtracting:
        # BF16 rounding of that intermediate changes the boundary probability
        # even when every logit is shifted by the same constant.
        return torch.softmax(logits, dim=-1)[:, chunk_eos_id]

    def process_weights_after_loading(self) -> None:
        """Invalidate the reference even on in-place updates that bypass load_weights."""
        helper = getattr(self, "_minicpmo45_duplex_data_plane_helper", None)
        clear_ref = getattr(helper, "clear_reference_cache", None)
        if callable(clear_ref):
            clear_ref()

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load weights for all components of the omni model."""
        loaded_weights = set()
        thinker_weights = []
        talker_weights = []

        # MiniCPM-o checkpoint prefixes → stage mapping:
        #   thinker: vpm, resampler, llm, apm, audio_projection_layer
        #   talker:  tts (native MiniCPMTTS AR codec producer)
        skip_thinker_encoders = getattr(self.thinker, "uses_encoder_engine", False) is True
        for k, v in weights:
            if k.startswith("llm."):
                thinker_weights.append((k, v))
            elif k.startswith(("vpm.", "resampler.", "apm.", "audio_projection_layer.")):
                if not skip_thinker_encoders:
                    thinker_weights.append((k, v))
            elif k.startswith("tts."):
                talker_weights.append((k, v))
            else:
                logger.warning("Unknown weight prefix: %s, skipping", k)

        # Load thinker weights
        if self.thinker is not None and thinker_weights:
            thinker_loaded = self.thinker.load_weights(thinker_weights)
            thinker_loaded = add_prefix_to_loaded_weights(thinker_loaded, "thinker")
            loaded_weights.update(thinker_loaded)

        # Load talker weights
        if self.talker is not None and talker_weights:
            talker_loaded = self.talker.load_weights(talker_weights)
            talker_loaded = add_prefix_to_loaded_weights(talker_loaded, "talker")
            loaded_weights.update(talker_loaded)

        self._capture_duplex_audio_graphs()
        return loaded_weights

    @torch.inference_mode()
    def capture_auxiliary_graphs(self) -> None:
        if not self._colocated_npu_duplex:
            return
        from time import perf_counter

        from .encoder_graph import EncoderNPUGraph

        thinker = self.thinker
        vision = thinker.vpm
        if vision is None or vision.training or thinker.vision_packed_encode:
            return
        graph = vision._encoder_graph
        if not isinstance(graph, EncoderNPUGraph) or graph.max_graphs == 0:
            return
        weight = vision.embeddings.patch_embedding.weight
        if weight.device.type != "npu" or weight.dtype != torch.bfloat16 or vision.config.hidden_size != 1152:
            return
        started = perf_counter()
        allocated = torch.npu.memory_allocated(weight.device)
        reserved = torch.npu.memory_reserved(weight.device)
        batches = (1,) if thinker.config.vision_batch_size <= 1 or thinker.resampler_max_frames == 1 else (1, 2)
        shapes = tuple((batch, 1032) for batch in batches)
        captures = graph.precapture_unmasked(weight, vision.config.hidden_size, shapes)
        logger.info(
            "MiniCPM-o Ascend vision prepared %d encoder graphs in %.2fs (%.1f MiB allocated, %.1f MiB reserved)",
            captures,
            perf_counter() - started,
            (torch.npu.memory_allocated(weight.device) - allocated) / (1 << 20),
            (torch.npu.memory_reserved(weight.device) - reserved) / (1 << 20),
        )

    def _capture_duplex_audio_graphs(self) -> None:
        """Capture the duplex streaming audio encoder graphs while the model loads.

        Inside load_model their memory counts as model memory, so the KV budget leaves room for it.
        A lazy capture on the first duplex request allocates past gpu_memory_utilization instead,
        which OOMs the stages sharing the GPU.
        """
        model_config = getattr(self.vllm_config, "model_config", None)
        if self.thinker is None or getattr(model_config, "session_mode", "turn") != "duplex":
            return
        if self._module_device(self.thinker).type != "cuda":
            return
        self._duplex_data_plane_helper().build_audio_cuda_graph()

    def post_compile_warmup(self) -> None:
        """Warm GPU fbank pinned ring + cuFFT plans after KV cache allocation and CUDA graph capture."""
        model_config = getattr(self.vllm_config, "model_config", None)
        if self.thinker is None or getattr(model_config, "session_mode", "turn") != "duplex":
            return
        if self._module_device(self.thinker).type != "cuda":
            return
        helper = getattr(self, "_minicpmo45_duplex_data_plane_helper", None)
        warmup = getattr(helper, "warmup_gpu_fbank", None)
        if callable(warmup):
            warmup()
