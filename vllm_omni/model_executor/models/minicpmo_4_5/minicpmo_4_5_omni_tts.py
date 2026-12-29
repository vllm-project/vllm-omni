# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Adapted from:
# https://huggingface.co/openbmb/MiniCPM-o-4_5/blob/main/modeling_minicpmo.py
"""MiniCPM-o 4.5 native autoregressive Talker.

Pipeline:
  1. Receive thinker hidden_states + full token IDs via additional_information
  2. Extract tts_bos..tts_eos region
  3. Build condition: emb_text(tokens) + projector_semantic(hidden) (hidden_text_merge)
  4. Project last hidden through head_code; vLLM Sampler picks the codec id
  5. Next decode embeds that id with emb_code and emits it to Code2Wav
"""

from __future__ import annotations

import random
from collections import OrderedDict, deque
from collections.abc import Iterable, Mapping, Sequence
from copy import copy
from dataclasses import dataclass
from threading import Lock
from types import SimpleNamespace
from typing import Any, NamedTuple

import msgspec
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import LlamaConfig
from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.model_executor.models.interfaces import SupportsPP
from vllm.model_executor.models.llama import LlamaModel
from vllm.model_executor.models.utils import maybe_prefix
from vllm.v1.worker.gpu.input_batch import InputBatch, get_num_sampled_and_rejected
from vllm.v1.worker.gpu.metrics.logits import get_num_nans
from vllm.v1.worker.gpu.sample.logits_processor import LogitsContext, LogitsProcessor
from vllm.v1.worker.gpu.sample.output import SamplerOutput as Mrv2SamplerOutput
from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler

from vllm_omni.engine.duplex.intermediate import get_tts_handoff
from vllm_omni.model_executor.models.minicpmo_4_5 import (
    MINICPMO45_DUPLEX_CODEC_TOKENS_PER_CHUNK,
    MINICPMO45_DUPLEX_TURN_END_CODEC_TOKENS,
)
from vllm_omni.model_executor.models.minicpmo_4_5.config import (
    parse_bool_flag as _bool_flag,
)
from vllm_omni.model_executor.models.minicpmo_4_5.config import stage_connector_extra
from vllm_omni.model_executor.models.minicpmo_4_5.handoff import (
    SPEECH_FLUSH_KEY,
    TEXT_WITHOUT_AUDIO_KEY,
    unpack_handoff_tensor,
)
from vllm_omni.model_executor.models.minicpmo_4_5.talker_codec_sample import (
    _HAS_TRITON,
    HISTORY_WINDOW,
    TalkerCodecDeviceState,
    TalkerCodecSampleResult,
    TalkerCudaKStepState,
    _truncate_codec_logits,
    codec_sample_result,
    draw_seeded_codec_ids,
    greedy_codec_sample,
    is_homogeneous_fused_philox_draw,
    make_device_state,
    prepare_codec_logits,
    sample_kstep_controls_cuda,
    warmup_fused_prelude,
    warmup_fused_tail,
    warmup_kstep_controls,
)
from vllm_omni.model_executor.models.minicpmo_4_5.talker_codec_sample import (
    VOCAB_SIZE as _CODEC_VOCAB_SIZE,
)
from vllm_omni.model_executor.models.minicpmo_4_5.talker_kstep_contract import (
    CONTINUE_TOKEN_ID,
    talker_kstep_frames,
)
from vllm_omni.model_executor.models.output_templates import OmniOutput
from vllm_omni.platforms import current_omni_platform
from vllm_omni.utils.device_copy import DeviceStager, PinnedHostBuffer, index_to_device, to_device_nonblocking
from vllm_omni.utils.seeded_exponential import (
    fill_exponential_rows,
    fill_exponential_steps,
    stage_exponential_seeds_offsets,
)
from vllm_omni.worker.omni_sampler import OmniSampler
from vllm_omni.worker.warmup import is_warmup_request

logger = init_logger(__name__)
_DEFAULT_GET_NUM_SAMPLED_AND_REJECTED = get_num_sampled_and_rejected
_EMPTY_CPU_LONG = torch.empty(0, dtype=torch.long, device="cpu")


def _request_id(info: Any) -> str | None:
    """Prefer the runner ID over connector metadata, without assuming a row index is stable."""
    identifier = None
    if isinstance(info, dict):
        identifier = info.get("req_id")
        if identifier is None:
            identifier = info.get("request_id")
    return str(identifier) if identifier is not None else None


def _request_key(info: Any, index: int) -> str:
    """Stable request key across runner and connector buffer layouts."""
    identifier = _request_id(info)
    return identifier if identifier is not None else str(index)


# Codec-sampling fallbacks the multi-frame path reads directly. The deploy YAML
# and the checkpoint's tts_config override them per request; these match what
# the single-frame path falls back to.
_MIN_AUDIO_TOKENS = 64
_CODEC_SEED = 42
_CODEC_TEMPERATURE = 0.8
_CODEC_TOP_K = 25
_CODEC_TOP_P = 0.85
_CODEC_REPETITION_PENALTY = 1.05
_CODEC_MIN_TOKENS = 50
_CODEC_MAX_TOKENS = 2048
# The Talker's two-wide stop head emits continue/stop control rows under
# multi-frame decode: 0=continue, 1=stop. Those ids belong to the
# scheduler's control channel, not the 6562-wide codec stream, where both
# values are ordinary audio codes. The engine needs the stop id inside the
# request's stop_token_ids to finish the request on a control row; the
# codec censor set must not inherit it.
_SCHEDULER_CONTROL_STOP_IDS = (0, 1)
# YAML key -> (tts_config attribute, hardcoded fallback, type)
_CODEC_SAMPLING_SOURCES: tuple[tuple[str, str, Any, Any], ...] = (
    ("seed", "seed", _CODEC_SEED, int),
    ("temperature", "temperature", _CODEC_TEMPERATURE, float),
    ("top_k", "top_k", _CODEC_TOP_K, int),
    ("top_p", "top_p", _CODEC_TOP_P, float),
    ("repetition_penalty", "repetition_penalty", _CODEC_REPETITION_PENALTY, float),
    ("min_tokens", "min_new_tokens", _CODEC_MIN_TOKENS, int),
    ("max_tokens", "max_new_tokens", _CODEC_MAX_TOKENS, int),
)


# ``past_window`` of MiniCPMTTS's codec repetition penalty: both generate() and
# generate_chunk() build it through gen_logits(), which hardcodes
# CustomRepetitionPenaltyLogitsProcessorRepeat(penalty, num_code, 16).
_CODEC_PENALTY_WINDOW = 16
# MiniCPMTTS.generate's max_new_token. The Talker context bounds this further;
# without it a request that never samples codec EOS keeps emitting frames for
# twice as long as upstream would, which is audible as a long silent tail.
_OFFLINE_CODEC_MAX_NEW_TOKENS = 2048
# Native duplex Talker must finish after one MiniCPMTTS.generate_chunk:
# 25 codec frames (``codec_chunk_frames``) plus the terminating sample.
# Without this, the single-vocab Sampler keeps the stage-1 request alive
# until codec EOS / 4096 and Thinker never starts the next model turn.
_DUPLEX_CODEC_TOKENS_PER_CHUNK = MINICPMO45_DUPLEX_CODEC_TOKENS_PER_CHUNK
_DUPLEX_TURN_END_CODEC_TOKENS = MINICPMO45_DUPLEX_TURN_END_CODEC_TOKENS
#: Frames the Talker forwards per generate_chunk before its cadence EOS.
_DUPLEX_CODEC_FRAMES_PER_CHUNK = MINICPMO45_DUPLEX_CODEC_TOKENS_PER_CHUNK - 1
#: On a turn-end chunk drained with the boundary mask (``_DRAIN_BOUNDARY_MASK``)
#: the Talker's EOS is masked for this many steps after each 25-frame boundary:
#: the model emits a cadence EOS there whether or not its text is spoken.
_DUPLEX_TURN_END_BOUNDARY_MASK_STEPS = 5


def _native_duplex_chunk_budget(meta: Mapping[str, Any] | None) -> tuple[int, int]:
    """Return ``(max_tokens, min_tokens)`` for one native-duplex Talker request."""
    turn_start = isinstance(meta, Mapping) and bool(meta.get("turn_start"))
    turn_end = isinstance(meta, Mapping) and bool(meta.get("turn_end"))
    if isinstance(meta, Mapping) and (meta.get(SPEECH_FLUSH_KEY) or (turn_end and meta.get("unit_aligned"))):
        return _DUPLEX_CODEC_TOKENS_PER_CHUNK, 0
    if turn_end:
        # The turn-end chunk drains the text the Talker still owes: no floor
        # and a multi-unit ceiling; ``_turn_end_drain_kind`` decides when the
        # Talker's EOS may end it.
        return _DUPLEX_TURN_END_CODEC_TOKENS, 0
    ceiling = _DUPLEX_CODEC_TOKENS_PER_CHUNK
    return ceiling, 0 if turn_start else ceiling


def _turn_end_boundary_eos_masked(step: int) -> bool:
    """Whether a ``_DRAIN_BOUNDARY_MASK`` turn-end chunk masks codec EOS at ``step`` forwarded frames.

    The Talker emits a cadence EOS after every 25 frames regardless of the text
    left, so such a chunk ignores EOS in a short window after each boundary and
    lets the model continue; EOS elsewhere ends the chunk as usual.
    """
    if step < _DUPLEX_CODEC_FRAMES_PER_CHUNK:
        return False
    return step % _DUPLEX_CODEC_FRAMES_PER_CHUNK < _DUPLEX_TURN_END_BOUNDARY_MASK_STEPS


# How a native-duplex Talker condition may stop (``audio_state["turn_end_drain"]``).
# The Talker keeps its 25-frame cadence on the turn-end condition too, so the
# boundary mask alone lets it stop with text still unspoken (#8807). When the
# turn's text ends a sentence, the turn-end condition carries <text_eos> and is
# drained until the Talker falls silent. A turn whose text stops mid-sentence
# keeps the boundary mask: draining it until silent makes the Talker invent a
# continuation. Both the MRv2 sampler and K-step loop handle all three kinds.
_DRAIN_NONE = 0
_DRAIN_BOUNDARY_MASK = 1
_DRAIN_UNTIL_SILENT = 2
#: Codec ids that are almost always silence: in MiniCPM-o 4.5 Talker output on
#: Seed-TTS en, >= 95% of the frames carrying each id are 35 dB or more below
#: the turn's 90th-percentile frame level.
_SILENT_CODEC_IDS = (4137, 4218, 4299, 6324, 6405, 6486)
#: Codec ids that are mostly silence or breath (>= 60% of their frames, same
#: measurement); includes the silent ids.
_QUIET_CODEC_IDS = (
    735, 1458, 1461, 1464, 1488, 1539, 1701, 1704, 1707, 1716, 1731, 1944,
    1947, 1950, 2031, 2112, 3648, 3651, 3891, 3894, 3895, 3903, 3972, 3975,
    4134, 4137, 4138, 4146, 4218, 4299, 5900, 6082, 6324, 6405, 6486,
)  # fmt: skip
#: A condition drained until silent may sample EOS only after this many silent
#: codes in a row.
_TURN_END_SILENT_FRAMES = 2
#: ...and is forced to EOS after this many quiet codes in a row: past the end of
#: the sentence the Talker otherwise waits for its next cadence point and can
#: start new words.
_TURN_END_QUIET_STOP_FRAMES = 8
# Count runs inside the codec penalty window.
assert _TURN_END_QUIET_STOP_FRAMES <= _CODEC_PENALTY_WINDOW


class _KStepPendingRow(NamedTuple):
    """A sampled row awaiting the single host readback in flush_kstep_pending.

    ``delta_slot`` is the row's placeholder position in ``deltas``; ``stop_slot``
    is its position in ``stop_rows``/``terminal_flags``. The flush rewrites the
    provisional stop row in place (with ``row_stop``/``flag_true``) when the
    host readback turns the frame into a repetition or quiet-drain stop, so
    the stop id reaches vLLM's sampler in the detecting step.
    """

    packed: torch.Tensor  # device row [sampled_id, finished, emit]
    request_id: str
    state: dict[str, Any]
    info: dict[str, Any] | None
    deltas: list[torch.Tensor] | None
    delta_slot: int
    stop_rows: list[torch.Tensor] | None  # None only in test fixtures
    terminal_flags: list[torch.Tensor] | None  # None only in test fixtures
    stop_slot: int
    row_stop: torch.Tensor | None  # None only in test fixtures
    flag_true: torch.Tensor | None  # None only in test fixtures


#: Bits of the per-codec-id class table (``_codec_classes``).
_CODEC_CLASS_SILENT = 1
_CODEC_CLASS_QUIET = 2


def _turn_end_drain_kind(native_duplex: bool, meta: Mapping[str, Any] | None) -> int:
    """How the condition described by ``meta`` may stop (see ``_DRAIN_*``)."""
    if not native_duplex or not isinstance(meta, Mapping) or not meta.get("turn_end"):
        return _DRAIN_NONE
    if meta.get(SPEECH_FLUSH_KEY) or meta.get("unit_aligned"):
        return _DRAIN_NONE
    return _DRAIN_UNTIL_SILENT if meta.get("turn_text_ends_sentence") else _DRAIN_BOUNDARY_MASK


def _trailing_code_runs(
    step: int,
    recent_codes: Sequence[int] | None,
    silent_ids: Sequence[int] = _SILENT_CODEC_IDS,
    quiet_ids: Sequence[int] = _QUIET_CODEC_IDS,
) -> tuple[int, int]:
    """Silent and quiet codes in a row at the end of this condition's ``step`` codes.

    ``recent_codes`` is the codec penalty window, which may still hold codes
    retained from the previous condition; only the last ``step`` count.
    """
    codes = list(recent_codes or ())[-step:] if step > 0 else []
    runs = []
    for ids in (silent_ids, quiet_ids):
        run = 0
        for code in reversed(codes):
            if int(code) not in ids:
                break
            run += 1
        runs.append(run)
    return runs[0], runs[1]


def _native_duplex_row_meta(info_dict: Mapping[str, Any]) -> tuple[bool, int, int, str, bool]:
    """One Talker row's native-duplex fence identity, segment text and turn end."""
    native_duplex = info_dict.get("native_duplex") is True
    duplex_info = info_dict.get("duplex")
    if not isinstance(duplex_info, dict):
        duplex_info = {}
    epoch = duplex_info.get("epoch", -1)
    turn_id = duplex_info.get("turn_id", -1)
    if native_duplex and not all(
        isinstance(value, int) and not isinstance(value, bool) and value >= 0 for value in (epoch, turn_id)
    ):
        raise RuntimeError(
            "MiniCPM-o native duplex Talker requires non-negative integer "
            f"epoch and turn_id, got epoch={epoch!r}, turn_id={turn_id!r}"
        )
    meta_info = info_dict.get("meta")
    if not isinstance(meta_info, dict):
        meta_info = {}
    segment_text = meta_info.get("native_duplex_segment_text", "") if native_duplex else ""
    if not isinstance(segment_text, str):
        segment_text = ""
    turn_eos_id = meta_info.get("turn_eos_token_id")
    ids_info = info_dict.get("ids")
    tts_ids = ids_info.get("tts") if native_duplex and isinstance(ids_info, dict) else None
    # streaming_generate keeps decoding after turn_eos until a unit boundary.
    # Any later text/speak token reopens the turn; an earlier EOS must not
    # close the public response or reset Code2Wav's stream.
    if isinstance(tts_ids, torch.Tensor):
        ends_turn = (
            isinstance(turn_eos_id, int) and tts_ids.numel() > 0 and tts_ids.reshape(-1)[-1].item() == turn_eos_id
        )
    elif isinstance(tts_ids, (list, tuple)):
        ends_turn = isinstance(turn_eos_id, int) and bool(tts_ids) and tts_ids[-1] == turn_eos_id
    else:
        ends_turn = False
    # The speech filter may remove a delegated EOS row. Dialogue termination
    # belongs to the original Thinker unit, not the filtered Talker condition.
    if isinstance(meta_info.get("turn_end"), bool):
        ends_turn = meta_info["turn_end"]
    return (
        native_duplex,
        epoch if isinstance(epoch, int) else -1,
        turn_id if isinstance(turn_id, int) else -1,
        segment_text,
        native_duplex and ends_turn,
    )


_DUPLEX_META_BOOL = (torch.tensor(False, dtype=torch.bool), torch.tensor(True, dtype=torch.bool))
_DUPLEX_META_EMPTY_U8 = torch.empty(0, dtype=torch.uint8)
_DUPLEX_META_LONG_CACHE = {i: torch.tensor(i, dtype=torch.long) for i in range(-1, 65)}
_DUPLEX_META_UTF8_CACHE: OrderedDict[str, torch.Tensor] = OrderedDict()
_DUPLEX_META_UTF8_LOCK = Lock()
_DUPLEX_META_UTF8_CACHE_MAX = 256


def _cached_meta_utf8(text: str) -> torch.Tensor:
    with _DUPLEX_META_UTF8_LOCK:
        cached = _DUPLEX_META_UTF8_CACHE.get(text)
        if cached is not None:
            _DUPLEX_META_UTF8_CACHE.move_to_end(text)
            return cached
    raw_utf8 = text.encode("utf-8")
    with torch.inference_mode(False):
        tensor = torch.frombuffer(bytearray(raw_utf8), dtype=torch.uint8)
    if len(raw_utf8) <= 4096:
        with _DUPLEX_META_UTF8_LOCK:
            _DUPLEX_META_UTF8_CACHE[text] = tensor
            _DUPLEX_META_UTF8_CACHE.move_to_end(text)
            while len(_DUPLEX_META_UTF8_CACHE) > _DUPLEX_META_UTF8_CACHE_MAX:
                _DUPLEX_META_UTF8_CACHE.popitem(last=False)
    return tensor


def _cached_meta_long(value: int) -> torch.Tensor:
    cached = _DUPLEX_META_LONG_CACHE.get(value)
    return cached if cached is not None else torch.tensor(value, dtype=torch.long)


def _native_duplex_output_metadata(infos: Sequence[object]) -> dict[str, list[torch.Tensor]]:
    """One copy of the native fence and text fields for each request in the output."""
    native_duplex_flags: list[torch.Tensor] = []
    duplex_epochs: list[torch.Tensor] = []
    duplex_turn_ids: list[torch.Tensor] = []
    condition_seqs: list[torch.Tensor] = []
    segment_texts_utf8: list[torch.Tensor] = []
    turn_end_flags: list[torch.Tensor] = []
    speech_flush_flags: list[torch.Tensor] = []
    text_without_audio_flags: list[torch.Tensor] = []
    bool_cache = _DUPLEX_META_BOOL
    empty_u8 = _DUPLEX_META_EMPTY_U8
    for info in infos:
        info_dict = info if isinstance(info, dict) else {}
        native_duplex, epoch, turn_id, segment_text, turn_end = _native_duplex_row_meta(info_dict)
        native_duplex_flags.append(bool_cache[1 if native_duplex else 0])
        duplex_epochs.append(_cached_meta_long(epoch))
        duplex_turn_ids.append(_cached_meta_long(turn_id))
        meta_info = info_dict.get("meta") if isinstance(info_dict.get("meta"), Mapping) else {}
        condition_seq = meta_info.get("streaming_condition_seq")
        condition_seqs.append(_cached_meta_long(condition_seq if isinstance(condition_seq, int) else -1))
        if segment_text:
            segment_texts_utf8.append(_cached_meta_utf8(segment_text))
        else:
            segment_texts_utf8.append(empty_u8)
        turn_end_flags.append(bool_cache[1 if turn_end else 0])
        speech_flush_flags.append(bool_cache[1 if meta_info.get(SPEECH_FLUSH_KEY) else 0])
        text_without_audio_flags.append(bool_cache[1 if meta_info.get(TEXT_WITHOUT_AUDIO_KEY) else 0])

    return {
        "native_duplex": native_duplex_flags,
        "duplex_epoch": duplex_epochs,
        "duplex_turn_id": duplex_turn_ids,
        "streaming_condition_seq": condition_seqs,
        "llm_output_text_utf8": segment_texts_utf8,
        "turn_end": turn_end_flags,
        SPEECH_FLUSH_KEY: speech_flush_flags,
        TEXT_WITHOUT_AUDIO_KEY: text_without_audio_flags,
    }


def _restore_weight_norm_weight(weight_g: torch.Tensor, weight_v: torch.Tensor) -> torch.Tensor:
    """Materialize ``weight_norm(..., dim=0)`` checkpoint parameters."""
    return torch._weight_norm(weight_v, weight_g, dim=0)


def resolve_codec_sampling_params(
    yaml_params: Mapping[str, Any] | None,
    tts_config: Any | None = None,
    *,
    deploy_defaults: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve Talker codec knobs: deploy YAML, then stage defaults, then
    checkpoint, then defaults.

    A deploy YAML is not required to carry a ``codec_sampling_params`` block --
    the stock MiniCPM-o configs do not -- so requiring one would turn a
    missing block into a startup failure: the Talker stage would not come up
    at all. Falling back to the checkpoint's ``tts_config`` is what the
    upstream Talker does, and it is what lets an existing deploy config work
    unchanged.

    A YAML block still wins key by key, so a deployment can override any knob.
    ``deploy_defaults`` is the stage's ``default_sampling_params`` -- the same
    source the single-frame path's SamplingParams are built from -- so a
    deployment tuning stage 1 through it keeps controlling the K-step codec
    sampler instead of silently drifting to checkpoint/module values.
    """
    provided = yaml_params if isinstance(yaml_params, Mapping) else {}
    resolved: dict[str, Any] = {}
    sources: dict[str, str] = {}
    for key, attribute, fallback, cast in _CODEC_SAMPLING_SOURCES:
        value = provided.get(key)
        source = "yaml"
        if value is None and isinstance(deploy_defaults, Mapping):
            value = deploy_defaults.get(key)
            source = "default_sampling_params"
        if value is None:
            value = getattr(tts_config, attribute, None) if tts_config is not None else None
            source = "tts_config"
        if value is None:
            value, source = fallback, "default"
        resolved[key] = cast(value)
        sources[key] = source
    if resolved["min_tokens"] < 0:
        raise ValueError("codec_sampling_params.min_tokens must be >= 0")
    if resolved["max_tokens"] <= 0:
        raise ValueError("codec_sampling_params.max_tokens must be > 0")
    # Same constraint the engine enforces on SamplingParams
    # (vllm/sampling_params.py:610-613): a floor above the ceiling can never be
    # satisfied, so reject it here instead of silently accepting it.
    if resolved["min_tokens"] > resolved["max_tokens"]:
        raise ValueError(
            "codec_sampling_params.min_tokens must be <= max_tokens, got "
            f"{resolved['min_tokens']} > {resolved['max_tokens']}"
        )
    logger.info("MiniCPM-o Talker codec sampling %s (from %s)", resolved, sources)
    return resolved


def _codec_float_param(state: Any, key: str, fallback: float) -> float:
    """Float counterpart of _codec_int_param; same None-means-unset rule."""
    value = state.get(key) if isinstance(state, Mapping) else None
    return float(fallback if value is None else value)


def _codec_bool_param(state: Any, key: str, fallback: bool) -> bool:
    """Bool counterpart of _codec_int_param; same None-means-unset rule."""
    value = state.get(key) if isinstance(state, Mapping) else None
    return bool(fallback if value is None else value)


def _codec_stop_ids(state: Any) -> tuple[int, ...]:
    """The request's extra stop ids, deduplicated in a stable order.

    Populated by ``_merge_request_codec_params`` from
    ``SamplingParams.stop_token_ids``. The engine validates these against
    ``model_config.get_vocab_size()`` before the request is accepted
    (``vllm/sampling_params.py:874-895``), so surviving ids are in-vocabulary
    for the model -- but the codec head is only ``_CODEC_VOCAB_SIZE`` wide, so
    anything at or beyond it is dropped here, which keeps the index tensor in
    range. The engine censors and stops on
    ``all_stop_token_ids`` = eos + these ids + extra eos ids
    (``builtin.py:196-207``, ``v1/core/sched/utils.py:105``); K-step has no
    engine layer left, so it censors and stops on them itself. Empty means the
    request set none, i.e. the codec-EOS-only behaviour.
    """
    value = state.get("codec_stop_token_ids") if isinstance(state, Mapping) else None
    if not value:
        return ()
    return tuple(sorted({int(token_id) for token_id in value if 0 <= int(token_id) < _CODEC_VOCAB_SIZE}))


def _codec_full_bins_input(state: Any, device: torch.device) -> torch.Tensor | None:
    """A zeroed whole-stream counter when the request uses the stream penalties.

    Returns None when the request sets neither ``frequency_penalty`` nor
    ``presence_penalty``, so the sampler skips both the tensor and the per-frame
    scatter. The tensor lives in the request's device state, which survives
    across chunks, so the counts stay whole-stream; it is advanced in place.
    """
    if not (
        _codec_float_param(state, "codec_frequency_penalty", 0.0)
        or _codec_float_param(state, "codec_presence_penalty", 0.0)
    ):
        return None
    return torch.zeros(_CODEC_VOCAB_SIZE, dtype=torch.float32, device=device)


def _codec_has_repeating_pattern(
    token_ids: Sequence[int],
    pattern_len: int,
    repetition_min_count: int,
) -> bool:
    """Tail-repetition test, copied from ``v1/core/sched/utils.py:10-25``."""
    for n in range(1, pattern_len + 1):
        target_token = token_ids[-n]
        for m in range(1, repetition_min_count):
            if token_ids[-(pattern_len * m + n)] != target_token:
                return False
    return True


def _codec_repetition_detected(state: Any) -> bool:
    """Whether the codec stream hit the request's repetition pattern.

    Mirrors ``check_sequence_repetition`` (``v1/core/sched/utils.py:28-59``):
    every pattern length in ``[min_pattern_size, max_pattern_size]`` is tried and
    the tail must repeat at least ``min_count`` times. The engine runs this in
    ``check_stop`` over the request's whole output; the K-step path keeps the same
    list host-side, because the model samples the codec ids itself. An unset
    ``repetition_detection`` returns immediately, so the default pays nothing.
    """
    params = state.get("codec_repetition_detection") if isinstance(state, Mapping) else None
    if params is None:
        return False
    token_ids = state.get("codec_full_ids")
    if not token_ids:
        return False
    max_pattern_size = int(getattr(params, "max_pattern_size", 0) or 0)
    min_pattern_size = int(getattr(params, "min_pattern_size", 0) or 0)
    min_count = int(getattr(params, "min_count", 0) or 0)
    if min_pattern_size <= 0:
        min_pattern_size = 1
    if max_pattern_size <= 0 or min_count < 2 or min_pattern_size > max_pattern_size:
        return False
    for pattern_len in range(min_pattern_size, max_pattern_size + 1):
        if pattern_len * min_count > len(token_ids):
            return False
        if _codec_has_repeating_pattern(token_ids, pattern_len, min_count):
            return True
    return False


def _codec_int_param(state: Any, key: str, fallback: int) -> int:
    """Read an integer codec knob from a request state, None meaning unset.

    ``dict.get(key, fallback)`` does not help when the key is present but holds
    None -- which the offline duplex path uses to mean "the deploy YAML owns
    this knob" -- so None is mapped to the fallback explicitly here. Kept in
    one place so every reader agrees on the rule.
    """
    value = state.get(key) if isinstance(state, Mapping) else None
    return int(fallback if value is None else value)


_CUDA_KSTEP_STATE_FIELDS = ("history", "steps", "finished", "last_tokens")


@dataclass
class _CudaKStepBankEntry:
    state: dict
    slot: int
    signature: tuple | None = None


class _CudaKStepRequestBank:
    """Request-owned state gathered into each graph's fixed-address workspace."""

    def __init__(self, workspace: TalkerCudaKStepState, capacity: int) -> None:
        self.device = workspace.steps.device
        self.tensors = {}
        for name in _CUDA_KSTEP_STATE_FIELDS:
            tensor = getattr(workspace, name)
            self.tensors[name] = tensor.new_empty((capacity, *tensor.shape[1:]))
        self.entries: dict[str, _CudaKStepBankEntry] = {}
        self.free_slots = list(range(capacity - 1, -1, -1))
        self.indices: dict[tuple[int, ...], torch.Tensor] = {}

    def bind(self, request_id: str, state: dict) -> _CudaKStepBankEntry:
        entry = self.entries.get(request_id)
        if entry is not None:
            if entry.state is not state:
                entry = self.entries[request_id] = _CudaKStepBankEntry(state, entry.slot)
            return entry
        if not self.free_slots:
            capacity = self.tensors["steps"].shape[0]
            for name, tensor in self.tensors.items():
                grown = tensor.new_empty((2 * capacity, *tensor.shape[1:]))
                grown[:capacity].copy_(tensor)
                self.tensors[name] = grown
            self.free_slots.extend(range(2 * capacity - 1, capacity - 1, -1))
        entry = self.entries[request_id] = _CudaKStepBankEntry(state, self.free_slots.pop())
        return entry

    def release(self, request_id: str) -> None:
        entry = self.entries.pop(request_id, None)
        if entry is not None:
            self.free_slots.append(entry.slot)

    def gather(
        self,
        workspace: TalkerCudaKStepState,
        slots: tuple[int, ...],
        refresh: list[tuple[int, tuple, list[int]]],
        cuda_history_refresh: list[tuple[int, torch.Tensor]] = (),
        *,
        stage_i64: Any = None,
    ) -> torch.Tensor:
        use_stager = (
            stage_i64 is not None
            and self.device.type == "cuda"
            and torch.version.hip is None
            and not torch.cuda.is_current_stream_capturing()
        )

        def _to_dev_i64(values: list[int]) -> torch.Tensor:
            if use_stager:
                return stage_i64(values, self.device)
            return index_to_device(values, self.device)

        if refresh:
            if len(refresh) == 1:
                slot, signature, history = refresh[0]
                self.tensors["steps"][slot].fill_(signature[0])
                self.tensors["finished"][slot].fill_(bool(signature[1]))
                if not cuda_history_refresh or cuda_history_refresh[0][0] != slot:
                    hist_row = [-1] * (HISTORY_WINDOW - len(history)) + history
                    hist_t = self.tensors["history"]
                    self.tensors["history"][slot].copy_(
                        _to_dev_i64(hist_row).to(dtype=hist_t.dtype)
                        if use_stager
                        else index_to_device(hist_row, self.device, dtype=hist_t.dtype)
                    )
                    self.tensors["last_tokens"][slot].fill_(history[-1] if history else 0)
            else:
                n_ref = len(refresh)
                cuda_slot_set = {slot for slot, _ in cuda_history_refresh}
                if use_stager:
                    packed_meta = _to_dev_i64(
                        [slot for slot, _, _ in refresh]
                        + [int(signature[0]) for _, signature, _ in refresh]
                        + [1 if signature[1] else 0 for _, signature, _ in refresh]
                    )
                    updated_slots = packed_meta[:n_ref]
                    steps_t = self.tensors["steps"]
                    fin_t = self.tensors["finished"]
                    steps_t.index_copy_(0, updated_slots, packed_meta[n_ref : 2 * n_ref].to(dtype=steps_t.dtype))
                    fin_t.index_copy_(0, updated_slots, packed_meta[2 * n_ref :].to(dtype=fin_t.dtype))
                else:
                    updated_slots = index_to_device([slot for slot, _, _ in refresh], self.device)
                    scalar_values = {
                        "steps": [signature[0] for _, signature, _ in refresh],
                        "finished": [signature[1] for _, signature, _ in refresh],
                    }
                    for name, data in scalar_values.items():
                        tensor = self.tensors[name]
                        tensor.index_copy_(0, updated_slots, index_to_device(data, self.device, dtype=tensor.dtype))
                cpu_hist_refresh = [(slot, history) for slot, _, history in refresh if slot not in cuda_slot_set]
                if cpu_hist_refresh:
                    cpu_slots = (
                        updated_slots
                        if len(cpu_hist_refresh) == n_ref
                        else _to_dev_i64([slot for slot, _ in cpu_hist_refresh])
                    )
                    hist_t = self.tensors["history"]
                    last_t = self.tensors["last_tokens"]
                    if use_stager:
                        n_ch = len(cpu_hist_refresh)
                        flat_hist: list[int] = []
                        for _, history in cpu_hist_refresh:
                            flat_hist.extend([-1] * (HISTORY_WINDOW - len(history)))
                            flat_hist.extend(history)
                        last_vals = [history[-1] if history else 0 for _, history in cpu_hist_refresh]
                        hist_len = len(flat_hist)
                        packed_hist = _to_dev_i64(flat_hist + last_vals)
                        hist_t.index_copy_(
                            0,
                            cpu_slots,
                            packed_hist[:hist_len].view(n_ch, HISTORY_WINDOW).to(dtype=hist_t.dtype),
                        )
                        last_t.index_copy_(0, cpu_slots, packed_hist[hist_len:].to(dtype=last_t.dtype))
                    else:
                        hist_values = {
                            "history": [
                                [-1] * (HISTORY_WINDOW - len(history)) + history for _, history in cpu_hist_refresh
                            ],
                            "last_tokens": [history[-1] if history else 0 for _, history in cpu_hist_refresh],
                        }
                        for name, data in hist_values.items():
                            tensor = self.tensors[name]
                            tensor.index_copy_(0, cpu_slots, index_to_device(data, self.device, dtype=tensor.dtype))
        if cuda_history_refresh:
            hist_tensor = self.tensors["history"]
            last_tensor = self.tensors["last_tokens"]
            hist_dtype = hist_tensor.dtype
            last_dtype = last_tensor.dtype
            if len(cuda_history_refresh) >= 2:
                trimmed = [(slot, tail.reshape(-1)[-HISTORY_WINDOW:]) for slot, tail in cuda_history_refresh]
                lens = {int(t.numel()) for _, t in trimmed}
                if len(lens) == 1:
                    n_el = next(iter(lens))
                    slot_idx = _to_dev_i64([slot for slot, _ in trimmed])
                    if n_el == 0:
                        rows_buf = torch.full((len(trimmed), HISTORY_WINDOW), -1, dtype=hist_dtype, device=self.device)
                        hist_tensor.index_copy_(0, slot_idx, rows_buf)
                        last_tensor.index_copy_(
                            0, slot_idx, torch.zeros((len(trimmed),), dtype=last_dtype, device=self.device)
                        )
                    else:
                        stacked = torch.stack([t for _, t in trimmed], dim=0)
                        if n_el < HISTORY_WINDOW:
                            rows_buf = torch.full(
                                (len(trimmed), HISTORY_WINDOW), -1, dtype=hist_dtype, device=self.device
                            )
                            rows_buf[:, HISTORY_WINDOW - n_el :].copy_(stacked.to(dtype=hist_dtype))
                            hist_tensor.index_copy_(0, slot_idx, rows_buf)
                        else:
                            hist_tensor.index_copy_(0, slot_idx, stacked.to(dtype=hist_dtype))
                        last_tensor.index_copy_(0, slot_idx, stacked[:, -1].to(dtype=last_dtype))
                    trimmed = []
            else:
                trimmed = None
            if trimmed is None or trimmed:
                for slot, tail in cuda_history_refresh:
                    tail_1d = tail.reshape(-1)[-HISTORY_WINDOW:]
                    n_el = int(tail_1d.numel())
                    row = hist_tensor[slot]
                    if n_el == 0:
                        row.fill_(-1)
                        last_tensor[slot].fill_(0)
                    else:
                        if n_el < HISTORY_WINDOW:
                            row[: HISTORY_WINDOW - n_el].fill_(-1)
                        row[HISTORY_WINDOW - n_el :].copy_(tail_1d.to(dtype=hist_dtype))
                        last_tensor[slot].copy_(tail_1d[-1].to(dtype=last_dtype))

        indices = self.indices.get(slots)
        if indices is None:
            if len(self.indices) >= 16:
                self.indices.clear()
            indices = self.indices[slots] = index_to_device(slots, self.device)
        if len(slots) == 1:
            slot0 = slots[0]
            self._last_single_gather = (indices, slot0)
            for name, tensor in self.tensors.items():
                getattr(workspace, name).copy_(tensor[slot0 : slot0 + 1])
        else:
            self._last_single_gather = None
            for name, tensor in self.tensors.items():
                torch.index_select(tensor, 0, indices, out=getattr(workspace, name))
        return indices

    def scatter(self, workspace: TalkerCudaKStepState, indices: torch.Tensor) -> None:
        single = getattr(self, "_last_single_gather", None)
        if single is not None and single[0] is indices:
            slot0 = single[1]
            for name, tensor in self.tensors.items():
                tensor[slot0 : slot0 + 1].copy_(getattr(workspace, name))
            return
        for name, tensor in self.tensors.items():
            tensor.index_copy_(0, indices, getattr(workspace, name))


def _cuda_kstep_host_signature(model: Any, request_id: str, state: dict) -> tuple:
    return (
        _codec_int_param(state, "step", 0),
        bool(state.get("finished", False)),
        tuple(getattr(model, "_request_codec_history", {}).get(request_id, ())[-HISTORY_WINDOW:]),
    )


def _set_cuda_kstep_parameters(workspace: TalkerCudaKStepState, rows: list[tuple]) -> None:
    previous = getattr(workspace, "_bound_parameters", ())
    if rows == previous:
        return
    names = ("min_tokens", "max_tokens", "temperatures", "penalties", "top_k", "top_p", "stop_mask")
    for column, (name, values) in enumerate(zip(names, zip(*rows, strict=True), strict=True)):
        if previous and all(value == row[column] for value, row in zip(values, previous, strict=True)):
            continue
        target = getattr(workspace, name)
        uniform = all(value == values[0] for value in values)
        if name == "stop_mask":
            if uniform:
                target.zero_()
                if values[0]:
                    if len(values[0]) == 1:
                        target[:, values[0][0]].fill_(True)
                    else:
                        target[:, list(values[0])] = True
            elif target.is_cuda:
                bufs = getattr(workspace, "_param_host_bufs", None)
                if bufs is None:
                    bufs = workspace._param_host_bufs = {}
                slot_entry = bufs.get(target.dtype)
                if slot_entry is None:
                    slot_entry = bufs[target.dtype] = [[PinnedHostBuffer() for _ in range(16)], 0]
                ring, cursor = slot_entry
                n_ring = len(ring)
                needed_elems = int(target.numel())
                min_elems = max(
                    needed_elems, max(int(target.shape[0]), 32) * (needed_elems // max(int(target.shape[0]), 1))
                )
                chosen = -1
                for off in range(n_ring):
                    cand = (cursor + off) % n_ring
                    cbuf = ring[cand]
                    hbuf = cbuf._host
                    done = cbuf._done
                    if (
                        hbuf is not None
                        and hbuf.dtype == target.dtype
                        and hbuf.numel() >= needed_elems
                        and (done is None or done.query())
                    ):
                        chosen = cand
                        break
                if chosen < 0:
                    chosen = cursor
                    for off in range(n_ring):
                        cand = (cursor + off) % n_ring
                        done = ring[cand]._done
                        if done is None or done.query():
                            chosen = cand
                            break
                buf = ring[chosen]
                slot_entry[1] = (chosen + 1) % n_ring
                with buf.stage(target.shape, target.dtype, target.device, min_elements=min_elems) as staged:
                    staged.zero_()
                    for row, stop_ids in enumerate(values):
                        if stop_ids:
                            staged[row, list(stop_ids)] = True
                    target.copy_(staged, non_blocking=True)
            else:
                mask = torch.zeros(target.shape, dtype=target.dtype, device="cpu")
                for row, stop_ids in enumerate(values):
                    if stop_ids:
                        mask[row, list(stop_ids)] = True
                target.copy_(mask, non_blocking=True)
        elif uniform:
            target.fill_(values[0])
        elif target.is_cuda:
            bufs = getattr(workspace, "_param_host_bufs", None)
            if bufs is None:
                bufs = workspace._param_host_bufs = {}
            slot_entry = bufs.get(target.dtype)
            if slot_entry is None:
                slot_entry = bufs[target.dtype] = [[PinnedHostBuffer() for _ in range(16)], 0]
            ring, cursor = slot_entry
            n_ring = len(ring)
            needed_elems = int(target.numel())
            min_elems = max(
                needed_elems, max(int(target.shape[0]), 32) * (needed_elems // max(int(target.shape[0]), 1))
            )
            chosen = -1
            for off in range(n_ring):
                cand = (cursor + off) % n_ring
                cbuf = ring[cand]
                hbuf = cbuf._host
                done = cbuf._done
                if (
                    hbuf is not None
                    and hbuf.dtype == target.dtype
                    and hbuf.numel() >= needed_elems
                    and (done is None or done.query())
                ):
                    chosen = cand
                    break
            if chosen < 0:
                chosen = cursor
                for off in range(n_ring):
                    cand = (cursor + off) % n_ring
                    done = ring[cand]._done
                    if done is None or done.query():
                        chosen = cand
                        break
            buf = ring[chosen]
            slot_entry[1] = (chosen + 1) % n_ring
            with buf.stage(target.shape, target.dtype, target.device, min_elements=min_elems) as staged:
                staged.numpy()[...] = values
                target.copy_(staged, non_blocking=True)
        else:
            target.copy_(torch.tensor(values, dtype=target.dtype, device="cpu"), non_blocking=True)
    workspace._bound_parameters = rows


def _cuda_kstep_pinned_buffer(model: Any, frames: int, rows: int, dtype: torch.dtype = torch.int32) -> torch.Tensor:
    """Reusable contiguous pinned landing view per (frames, dtype) to avoid per-rows cudaHostAlloc."""
    cache = getattr(model, "_cuda_kstep_pinned", None)
    if cache is None:
        cache = model._cuda_kstep_pinned = {}
    needed = int(frames) * int(rows) * 3
    key = (int(frames), dtype)
    buf = cache.get(key)
    if buf is None or buf.numel() < needed:
        alloc = max(needed, int(frames) * 32 * 3)
        with torch.inference_mode(False):
            buf = torch.empty(alloc, dtype=dtype, pin_memory=True)
        cache[key] = buf
    return buf[:needed].view(int(frames), int(rows), 3)


def _apply_cuda_kstep_host_frames(
    model: Any,
    host: list,
    frames: int,
    states: list,
    request_ids: list,
    generators,
    request_generators,
    rng_offsets,
    rng_increment: int = 0,
) -> None:
    """Replay one packed step's host bookkeeping onto the request mirrors.

    Module-level (not a method) so tests can drive it through the same
    SimpleNamespace doubles the model methods already tolerate.
    """
    states_map = getattr(model, "_request_audio_states", {})
    for row, (state, request_id) in enumerate(zip(states, request_ids)):
        if request_id in getattr(model, "_deferred_cleanup_ids", ()) or states_map.get(request_id) is not state:
            # The request finished and was cleaned (or its id was recycled)
            # between the commit and this replay: its mirrors are gone, and a
            # fresh segment must not inherit this step's counters or RNG
            # rewind.
            continue
        emitted: list[int] = []
        was_finished = bool(state.get("finished", False))
        step = _codec_int_param(state, "step", 0)
        draws = 0
        for frame in range(frames):
            sampled, emit, finished = host[frame][row]
            if was_finished:
                break
            draws += 1
            if emit:
                emitted.append(int(sampled))
            step += 1
            was_finished = bool(finished)
        if draws:
            state["step"] = step
            state["finished"] = was_finished
        generator = generators[row]
        if rng_increment:
            request_generators[row].set_offset(rng_offsets[row] + draws * rng_increment)
        elif generator is not None:
            # The graph always draws all K frames; only the frames the request
            # actually consumed may advance its own generator, otherwise the
            # random stream after an early EOS diverges from the native path.
            base = rng_offsets[row]
            total = generator.get_offset() - base
            if total > 0 and not total % frames:
                request_generators[row].set_offset(base + draws * (total // frames))
            elif total > 0:
                # Unreachable while every frame costs the same number of draws;
                # if a future kernel breaks that, keep serving with the graph's
                # full advance instead of failing the engine step.
                request_generators[row].set_state(generator.get_state())
                if not getattr(model, "_cuda_kstep_offset_warned", False):
                    model._cuda_kstep_offset_warned = True
                    logger.warning(
                        "[kstep-cuda-graph] generator offset increment %d is not divisible by frames=%d; "
                        "request RNG falls back to the full graph advance",
                        total,
                        frames,
                    )
        history = model._request_codec_history.setdefault(request_id, [])
        history.extend(emitted)
        del history[:-_DUPLEX_TURN_END_CODEC_TOKENS]
        if emitted:
            state["last_code"] = emitted[-1]
        bank = getattr(model, "_cuda_kstep_request_bank", None)
        entry = bank.entries.get(request_id) if bank is not None else None
        if entry is not None and entry.state is state:
            entry.signature = _cuda_kstep_host_signature(model, request_id, state)


_PREFILL_ASYNC_RING_SLOTS = 8


def _apply_prefill_kstep_async_entry(model: Any, entry: tuple[Any, ...]) -> None:
    event, host_view, rows, validate_nonneg = entry[:4]
    if not event.query():
        event.synchronize()
    packed_host = host_view.tolist()
    if validate_nonneg and any(row[0] < 0 for row in packed_host):
        raise RuntimeError("Invalid codec probability distribution or exponential draw")
    deferred_cleanup = getattr(model, "_deferred_cleanup_ids", ())
    audio_states = getattr(model, "_request_audio_states", {})
    for (request_id, state, info, sampled_1d), (sampled_id, finished, emit) in zip(rows, packed_host, strict=True):
        if request_id in deferred_cleanup or audio_states.get(request_id) is not state:
            continue
        model._commit_kstep_sample(request_id, state, info, int(sampled_id), sampled_1d, finished, emit)


def _flush_prefill_kstep_async(model: Any, request_ids: tuple[str | None, ...] | None = None) -> None:
    """Complete deferred single-frame CUDA prefill D2H copies and commit host mirrors."""
    legacy = getattr(model, "_kstep_pending_async", None)
    queue: deque | None = getattr(model, "_kstep_pending_async_queue", None)
    if legacy is not None and (queue is None or legacy not in queue):
        if queue is None:
            queue = deque()
            model._kstep_pending_async_queue = queue
        queue.appendleft(legacy)
    if not queue:
        model._kstep_pending_async = None
        return
    if request_ids is None:
        pending_list = list(queue)
        queue.clear()
        model._kstep_pending_async = None
        for entry in pending_list:
            _apply_prefill_kstep_async_entry(model, entry)
        return
    # Drain any already-completed front entries opportunistically; if any queued
    # entry overlaps request_ids (or an unknown None id), flush up through the
    # last overlapping entry in FIFO order to preserve commit ordering.
    req_set = {rid for rid in request_ids if rid is not None}
    flush_all = any(rid is None for rid in request_ids)
    last_overlap = -1
    if flush_all:
        last_overlap = len(queue) - 1
    else:
        for idx, entry in enumerate(queue):
            prefill_ids = entry[4] if len(entry) >= 5 else {row[0] for row in entry[2]}
            if not prefill_ids or (req_set and not req_set.isdisjoint(prefill_ids)):
                last_overlap = idx
    flushed = 0
    while queue and (flushed <= last_overlap or queue[0][0].query()):
        entry = queue.popleft()
        flushed += 1
        model._kstep_pending_async = queue[-1] if queue else None
        _apply_prefill_kstep_async_entry(model, entry)
    model._kstep_pending_async = queue[-1] if queue else None


def _flush_cuda_kstep_only(model: Any) -> None:
    """Wait for the packed K-step D2H copy and apply its deferred host bookkeeping."""
    pending = getattr(model, "_cuda_kstep_pending", None)
    if pending is None:
        return
    model._cuda_kstep_pending = None
    event, pinned, frames, states, request_ids, generators, request_generators, rng_offsets, rng_increment = pending
    event.synchronize()
    _apply_cuda_kstep_host_frames(
        model, pinned.tolist(), frames, states, request_ids, generators, request_generators, rng_offsets, rng_increment
    )


def _flush_cuda_kstep_host_pending(model: Any) -> None:
    """Wait for all deferred prefill and K-step D2H copies and apply host bookkeeping."""
    _flush_prefill_kstep_async(model)
    _flush_cuda_kstep_only(model)


def _flush_cuda_kstep_host_pending_for_requests(model: Any, request_ids: Iterable[str | None] | None) -> None:
    """Defer host feedback only when every reader is known to be disjoint."""
    req_ids = None if request_ids is None else tuple(request_ids)
    if getattr(model, "_kstep_pending_async", None) is not None or getattr(model, "_kstep_pending_async_queue", None):
        _flush_prefill_kstep_async(model, req_ids)
    pending = getattr(model, "_cuda_kstep_pending", None)
    if pending is None:
        return
    pending_ids = set(pending[4] or ())
    if not pending_ids or req_ids is None or any(rid is None or rid in pending_ids for rid in req_ids):
        _flush_cuda_kstep_only(model)


def _apply_codec_window_penalty_gpu(
    logits: torch.Tensor,
    slots: torch.Tensor,
    all_token_ids: torch.Tensor,
    total_len: torch.Tensor,
    prompt_len: torch.Tensor,
    penalty: torch.Tensor,
    *,
    window_size: int,
    history_prefix: torch.Tensor | None = None,
    draft_ids: torch.Tensor | None = None,
    local_pos: torch.Tensor | None = None,
) -> None:
    """Apply the codec repetition penalty to the runner's device token history.

    Model Runner V2 keeps every request's sampled ids (``all_token_ids``) and
    lengths on the device, so the 16-frame window is gathered there instead of
    being rebuilt on the host each step. Row ``r`` is scored over its last
    ``window_size`` output ids, ``[max(total_len - window, prompt_len),
    total_len)``: the codes sampled so far. Each occurrence scales a negative
    logit by the penalty and divides a positive logit by the penalty.

    When draft codes are verified, the row at ``local_pos`` ``j`` of a request
    also follows the step's first ``j`` drafts, which only exist in
    ``draft_ids`` (the input id of every logits row, as the upstream penalty
    reads them): its window ends ``j`` codes after ``total_len``.
    """
    num_rows, vocab_size = logits.shape
    if num_rows == 0:
        return
    slots = slots.long()
    confirmed = total_len.index_select(0, slots).long()
    end = confirmed if local_pos is None else confirmed + local_pos.long()
    start = torch.maximum(end - window_size, prompt_len.index_select(0, slots).long())
    offsets = torch.arange(window_size, device=logits.device, dtype=torch.long)
    positions = end.unsqueeze(1) - window_size + offsets.unsqueeze(0)
    valid = positions >= start.unsqueeze(1)
    rows = all_token_ids.index_select(0, slots)
    # ``total_len`` never exceeds the row width (max_model_len), so the clamp
    # only bounds draft positions, which are taken from ``draft_ids`` below.
    history = rows.gather(1, positions.clamp(0, rows.shape[1] - 1)).long()
    if draft_ids is not None and local_pos is not None:
        # Draft k of the step (k >= 1) is the input id of logits row k of the request.
        drafted = positions - confirmed.unsqueeze(1)
        row_ids = torch.arange(num_rows, device=logits.device).unsqueeze(1)
        draft_rows = (row_ids - local_pos.long().unsqueeze(1) + drafted + 1).clamp(0, num_rows - 1)
        history = torch.where(
            drafted >= 0, draft_ids.long().index_select(0, draft_rows.reshape(-1)).view_as(history), history
        )
    if history_prefix is not None:
        prompt = prompt_len.index_select(0, slots).long().unsqueeze(1)
        prefix_positions = (positions - prompt + window_size).clamp(0, window_size - 1)
        prefix = history_prefix.index_select(0, slots).gather(1, prefix_positions)
        history = torch.where(positions < prompt, prefix, history)
        valid = valid | (positions < prompt)
    # Invalid positions count into a spare column that is dropped below.
    history = torch.where(valid & (history >= 0) & (history < vocab_size), history, vocab_size)
    frequencies = torch.zeros((num_rows, vocab_size + 1), dtype=torch.long, device=logits.device)
    frequencies.scatter_add_(1, history, torch.ones_like(history))
    alpha = torch.pow(
        penalty.index_select(0, slots).to(dtype=logits.dtype).unsqueeze(1),
        frequencies[:, :vocab_size].to(dtype=logits.dtype),
    )
    logits.copy_(torch.where(logits < 0, logits * alpha, logits / alpha))


class _CodecWindowPenaltiesState(LogitsProcessor):
    """MRv2 sampler penalties for the MiniCPM-o Talker.

    Replaces the sampler's presence-based repetition penalty (whole prompt and
    output) with MiniCPMTTS's frequency penalty over the last 16 codes, scored
    on the device. Frequency and presence penalties, if a request sets them,
    still go through the upstream state, which keeps the output bin counts.

    The MRv2 sampler runs the processors in ``sampler.logits_processors``, so
    ``_install_mrv2_talker_sampler`` puts this state in the stock penalty
    state's slot of that pipeline.
    """

    def __init__(self, base: Any, *, window_size: int) -> None:
        from vllm.v1.worker.gpu.buffer_utils import UvaBackedTensor

        self.base = base
        self.req_states = base.req_states
        self.window_size = int(window_size)
        max_num_reqs = int(self.req_states.max_num_reqs)
        self.repetition_penalty = UvaBackedTensor(max_num_reqs, dtype=torch.float32)
        self.repetition_penalty.np.fill(1.0)
        self.repetition_penalty.copy_to_uva()
        self.use_window = np.zeros(max_num_reqs, dtype=bool)
        self.use_penalty = np.zeros(max_num_reqs, dtype=bool)
        self.history_prefix = torch.full(
            (max_num_reqs, self.window_size), -1, dtype=torch.long, device=self.req_states.device
        )

    @property
    def output_bin_counts(self) -> torch.Tensor:
        return self.base.output_bin_counts

    def add_request(self, req_idx: int, sampling_params: Any) -> bool:
        self.history_prefix[req_idx].fill_(-1)
        repetition = float(getattr(sampling_params, "repetition_penalty", 1.0))
        self.repetition_penalty.np[req_idx] = repetition
        self.use_window[req_idx] = repetition != 1.0
        base_applies = self.base.add_request(
            req_idx,
            SimpleNamespace(
                repetition_penalty=1.0,
                frequency_penalty=float(getattr(sampling_params, "frequency_penalty", 0.0)),
                presence_penalty=float(getattr(sampling_params, "presence_penalty", 0.0)),
            ),
        )
        self.use_penalty[req_idx] = bool(self.use_window[req_idx] or base_applies)
        return bool(self.use_penalty[req_idx])

    def apply_staged_writes(self) -> None:
        self.repetition_penalty.copy_to_uva()
        self.base.apply_staged_writes()

    def set_history_prefix(self, slots: list[int], histories: list[list[int]]) -> None:
        rows = [[-1] * (self.window_size - len(h[-self.window_size :])) + h[-self.window_size :] for h in histories]
        self.history_prefix.index_copy_(
            0, index_to_device(slots, self.req_states.device), index_to_device(rows, self.req_states.device)
        )

    def apply(self, logits: torch.Tensor, ctx: LogitsContext) -> torch.Tensor:
        # K-step passes two-wide continue/stop control rows to the sampler.
        # Codec sampling (penalties, EOS, history) already happened inside the
        # model's per-frame output loop, so the codec-vocab penalties must not
        # index into these rows.
        if logits.shape[-1] <= 2:
            return logits
        if np.any(self.use_window[ctx.idx_mapping_np]):
            # One logits row per request means no draft rows: every window ends at total_len.
            drafts = logits.shape[0] != len(ctx.idx_mapping_np)
            _apply_codec_window_penalty_gpu(
                logits,
                ctx.expanded_idx_mapping,
                self.req_states.all_token_ids.gpu,
                self.req_states.total_len.gpu,
                self.req_states.prompt_len.gpu,
                self.repetition_penalty.gpu,
                window_size=self.window_size,
                history_prefix=self.history_prefix,
                draft_ids=ctx.input_ids if drafts else None,
                local_pos=ctx.expanded_local_pos if drafts else None,
            )
        return self.base.apply(logits, ctx)


def _install_mrv2_talker_sampler(sampler: Any, talker: MiniCPMO45OmniTTSForConditionalGeneration) -> Any:
    """Wrap the runner's MRv2 sampler with codec penalties and EOS control.

    The upstream sampler applies ``min_tokens`` (codec EOS is a stage stop
    token), temperature and top-k/top-p. The wrapper keeps that logit pipeline
    and uses per-request Torch exponential draws to preserve the model's seeded
    codec sequence. Rows the model terminates (``_mrv2_forced_eos``) are
    overwritten with codec EOS after sampling.
    """

    stock = sampler.penalties_state
    processors = sampler.logits_processors
    slot = next((i for i, processor in enumerate(processors) if processor is stock), None)
    if slot is None:
        raise RuntimeError("MiniCPM-o Talker: MRv2 sampler has no penalty stage in logits_processors")
    window = _CodecWindowPenaltiesState(stock, window_size=_CODEC_PENALTY_WINDOW)
    # The sampler applies (and registers requests with) the list entries;
    # ``penalties_state`` is still read by the runner for output bin counts.
    processors[slot] = window
    sampler.penalties_state = window
    talker._mrv2_penalty_state = window
    talker._mrv2_empty_speech = torch.zeros(
        int(sampler.req_states.max_num_reqs), dtype=torch.bool, device=sampler.req_states.device
    )
    # Per request slot: silent and quiet codes in a row of the current condition.
    talker._mrv2_code_runs = torch.zeros(
        (int(sampler.req_states.max_num_reqs), 2), dtype=torch.long, device=sampler.req_states.device
    )
    talker._codec_classes(sampler.req_states.device)
    logger.info(
        "MiniCPM-o Talker: MRv2 sampler with device-side %d-frame codec penalty, "
        "EOS control, and the per-request seeded exponential draw",
        _CODEC_PENALTY_WINDOW,
    )
    talker._mrv2_sampler = MiniCPMO45TalkerSampler(sampler, talker)
    return talker._mrv2_sampler


class MiniCPMO45TalkerSampler(OmniSampler):
    omni_static_staged_writes = True

    def __init__(self, base_sampler, talker):
        super().__init__(base_sampler)
        self.talker = talker
        # Per request id, a Torch generator built from sampling_params.seed
        # (None when unseeded). Re-admission after preemption or streaming-input
        # updates preserves the stream; only a finished request drops it.
        self._seeded_generators: dict[str, torch.Generator | None] = {}

    def add_request(self, req_idx: int, sampling_params: Any) -> None:
        req_id = self.req_states.index_to_req_id.get(req_idx)
        seed = getattr(sampling_params, "seed", None)
        if req_id is None:
            # Upstream profiling registers unseeded warmup slots directly,
            # before RequestState has real requests. They need the stock
            # sampling state, but must not create persistent per-request generators.
            if seed is None:
                self.base_sampler.add_request(req_idx, sampling_params)
                return
            raise RuntimeError(
                f"MiniCPM-o Talker sampler: slot {req_idx} has no request id; "
                "RequestState.add_request must assign the slot before Sampler.add_request"
            )
        if req_id not in self._seeded_generators:
            generator = None
            if seed is not None:
                generator = torch.Generator(device=self.req_states.device)
                generator.manual_seed(int(seed))
            self._seeded_generators[req_id] = generator
        self.base_sampler.add_request(req_idx, sampling_params)

    def forget_requests(self, finished_req_ids: set[str] | list[str]) -> None:
        for req_id in finished_req_ids:
            self._seeded_generators.pop(req_id, None)

    def _control_rows_output(
        self, sampled: torch.Tensor, input_batch: Any
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fold a K-frame control step into one row per request.

        ``sampler_output.sampled_token_ids`` is read as one row per request
        (``num_sampled_tokens = ...shape[0]``, gpu_model_runner.py:3475) and,
        once the row is wider than one id, the engine keeps every entry that is
        not ``PLACEHOLDER_TOKEN_ID`` and is below ``vocab_size``
        (rejection_sampler.py:313). A K-frame step therefore reports K columns
        padded with ``-1``; frame 0 alone would let a stop bit raised on a later
        frame never reach ``check_stop`` and the request would run to
        ``max_tokens``.
        """
        n = int(input_batch.num_reqs)
        num_rows = int(sampled.shape[0])
        if n <= 0 or num_rows < n:
            raise RuntimeError(
                f"MiniCPM-o K-step sampler: {num_rows} control rows cannot cover {n} requests; the K-step layout moved"
            )
        mapping = getattr(input_batch, "expanded_idx_mapping", None)
        counts = self._control_rows_per_request(mapping, n, num_rows)
        if num_rows % n == 0 and (counts is None or min(counts) == max(counts)):
            frames = num_rows // n
            # ``merge_frame_outputs`` stacks one request's frames into consecutive
            # rows (minicpmo_4_5_omni_tts.py:2740), the same request-major layout
            # ``logits_indices`` reads, so a plain reshape recovers the frames
            # without a device read.
            rows = sampled.reshape(n, frames)
            active = None
        else:
            # Uneven step: a request still in chunked prefill contributes rows
            # that were never sampled, so the frames cannot be reshaped. Scatter
            # by ``expanded_idx_mapping`` and drop the prefill request's frames
            # the way the runner does (its token is discarded).
            rows, active = self._control_rows_uneven(sampled, input_batch, n, counts)
        stop = rows == 1
        # Keep every frame up to and including the first stop bit. The engine
        # finishes a request on its last adopted id only (``check_stop`` reads
        # ``output_token_ids[-1]``, vllm/v1/core/sched/utils.py:105), so trailing
        # continue rows would hide a stop raised mid-step.
        before_stop = stop.long().cumsum(dim=1) - stop.long()
        keep = before_stop == 0
        if active is not None:
            keep = keep & active.unsqueeze(1)
        padded = torch.where(keep, rows, torch.full_like(rows, -1))
        num_sampled = keep.sum(dim=1, dtype=torch.int32)
        # The step adopts every frame it ran, so no row is a rejection.
        num_rejected = torch.zeros_like(num_sampled)
        return padded, num_sampled, num_rejected

    @staticmethod
    def _control_rows_per_request(mapping: Any, n: int, num_rows: int) -> list[int] | None:
        """Rows per request from ``expanded_idx_mapping`` (host read, rare path).

        Returns ``None`` when the batch carries no mapping, which means the
        layout is the uniform request-major one merge_frame_outputs produced.
        """
        if mapping is None:
            return None
        values = mapping.detach().to(device="cpu").reshape(-1).tolist()
        if len(values) != num_rows:
            return None
        counts = [0] * n
        for value in values:
            index = int(value)
            if index < 0 or index >= n:
                return None
            counts[index] += 1
        return counts

    def _control_rows_uneven(
        self,
        sampled: torch.Tensor,
        input_batch: Any,
        n: int,
        counts: list[int] | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Scatter an uneven control step into one padded row per request."""
        mapping = input_batch.expanded_idx_mapping.detach().to(device="cpu").reshape(-1).tolist()
        if counts is None:
            counts = [0] * n
            for value in mapping:
                counts[int(value)] += 1
        frames = max(1, max(counts))
        values = sampled.detach().to(device="cpu").reshape(-1).tolist()
        slots = getattr(input_batch, "idx_mapping", None)
        slot_of_request = slots.detach().to(device="cpu").reshape(-1).tolist() if slots is not None else list(range(n))
        num_computed = getattr(input_batch, "num_computed_prefill_tokens_np", None)
        num_scheduled = getattr(input_batch, "num_scheduled_tokens", None)
        prefill_host = getattr(input_batch, "prefill_len_np", None)
        if num_computed is not None and num_scheduled is not None and prefill_host is not None:
            computed = [int(num_computed[r]) + int(num_scheduled[r]) for r in range(n)]
        else:
            computed = input_batch.seq_lens.detach().to(device="cpu").reshape(-1).tolist()[:n]
        if prefill_host is None:
            prefill_host = self.req_states.prefill_len.gpu.detach().to(device="cpu").reshape(-1).tolist()
        active = []
        for row in range(n):
            slot = int(slot_of_request[row]) if row < len(slot_of_request) else row
            prompt_len = int(prefill_host[slot]) if slot < len(prefill_host) else 0
            # seq_len below the prompt length means the request is still in
            # chunked prefill: the runner discards whatever it sampled.
            active.append(int(computed[row]) >= prompt_len)
        filled = [[-1] * frames for _ in range(n)]
        cursor = [0] * n
        for row, request in enumerate(mapping):
            slot = int(request)
            filled[slot][cursor[slot]] = int(values[row])
            cursor[slot] += 1
        rows = torch.tensor(filled, dtype=sampled.dtype, device=sampled.device)
        active_mask = torch.tensor(active, dtype=torch.bool, device=sampled.device)
        return rows, active_mask

    def _sample_kstep_controls(self, logits: torch.Tensor, input_batch: InputBatch) -> Mrv2SamplerOutput:
        width = int(self.talker._k_step_frames)
        if logits.is_cuda and get_num_sampled_and_rejected is _DEFAULT_GET_NUM_SAMPLED_AND_REJECTED:
            fused = sample_kstep_controls_cuda(
                logits,
                input_batch.cu_num_logits,
                input_batch.seq_lens,
                input_batch.idx_mapping,
                self.req_states.prefill_len.gpu,
                width,
            )
            if fused is not None:
                packed, num_sampled, num_rejected = fused
                return Mrv2SamplerOutput(
                    sampled_token_ids=packed,
                    logprobs_tensors=None,
                    num_nans=None,
                    num_sampled=num_sampled,
                    num_rejected=num_rejected,
                )
        starts = input_batch.cu_num_logits[:-1].long()
        lengths = input_batch.cu_num_logits[1:] - input_batch.cu_num_logits[:-1]
        positions = torch.arange(width, device=logits.device)
        indices = starts[:, None] + positions[None, :]
        valid = positions[None, :] < lengths[:, None]
        controls = logits.argmax(dim=-1)
        packed = controls[indices.clamp(max=controls.shape[0] - 1)]
        stops = valid & (packed == 1)
        first_stop = torch.where(stops, positions[None, :], width).amin(dim=1)
        counts = torch.minimum(lengths, first_stop + 1).to(input_batch.seq_lens.dtype)
        num_sampled, num_rejected = get_num_sampled_and_rejected(
            counts,
            input_batch.seq_lens,
            input_batch.cu_num_logits,
            input_batch.idx_mapping,
            self.req_states.prefill_len.gpu,
        )
        packed = packed.masked_fill(positions[None, :] >= num_sampled[:, None], -1)
        return Mrv2SamplerOutput(
            sampled_token_ids=packed.to(torch.int32),
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
        )

    def __call__(self, logits: torch.Tensor, input_batch: Any) -> Any:
        if logits.is_cuda and self.talker._k_step_frames > 0 and logits.shape[-1] == 2:
            return self._sample_kstep_controls(logits, input_batch)
        if logits.shape[-1] <= 2:
            # K-step already sampled the codecs. Only pack the control rows.
            sampled, num_sampled, num_rejected = self._control_rows_output(logits.argmax(dim=-1), input_batch)
            return Mrv2SamplerOutput(
                sampled_token_ids=sampled,
                logprobs_tensors=None,
                num_nans=None,
                num_sampled=num_sampled,
                num_rejected=num_rejected,
            )
        forced = self.talker.take_mrv2_forced_eos(input_batch, self.req_states, logits.shape[0])
        masked = getattr(self.talker, "_mrv2_masked_eos", None)
        self.talker._mrv2_masked_eos = None
        if masked is not None and masked.shape[0] == logits.shape[0]:
            logits[:, int(self.talker._codec_eos_id)].masked_fill_(masked, float("-inf"))
        output = self._sample_seeded(logits, input_batch)
        if forced is not None:
            sampled = output.sampled_token_ids
            sampled.masked_fill_(forced.view(-1, *([1] * (sampled.ndim - 1))), int(self.talker._codec_eos_id))
        return output

    def _sample_seeded(self, logits: torch.Tensor, input_batch: Any) -> Any:
        """MRv2 logit pipeline followed by the per-request seeded exponential draw."""
        num_rows = logits.shape[0]
        expanded = input_batch.expanded_idx_mapping
        idx_np = input_batch.idx_mapping_np
        if expanded.shape[0] != num_rows or idx_np.shape[0] != num_rows:
            # Draft rows are verified by MiniCPMO45TalkerRejectionSampler.
            # Keep the stock sampler if a batch ever arrives with another layout.
            return self.base_sampler(logits, input_batch)
        sampler = self.base_sampler
        # The stock sampler owns trace replay, sampling masks and logprobs.
        # With any of them in the batch, every row takes the stock Gumbel draw,
        # so the per-request exponential stream is used only in batches without them.
        if (
            sampler.trace_replay_state is not None
            or sampler.return_sampling_mask
            or sampler.get_logprobs_dims(idx_np) is not None
        ):
            return sampler(logits, input_batch)

        num_nans = get_num_nans(logits) if sampler.compute_nans else None
        if np.any(sampler.needs_logits_processing[idx_np]):
            processed = sampler.apply_sampling_params(
                logits,
                expanded,
                input_batch.idx_mapping,
                idx_np,
                input_batch.positions[input_batch.logits_indices],
                input_batch.input_ids[input_batch.logits_indices],
                input_batch.expanded_local_pos,
                input_batch.seq_lens_cpu_upper_bound.numpy(),
                skip_top_k_top_p=True,
            )
        else:
            processed = logits if logits.dtype == torch.float32 else logits.float()
            sampler.sampling_states.apply_temperature(processed, expanded, idx_np)
            sampler.sampling_states.apply_min_p(processed, expanded, idx_np)
        top_k, top_p, has_topp_only_rows = sampler.sampling_states.get_top_k_top_p(
            expanded, idx_np, processed.shape[-1]
        )
        temperature = sampler.sampling_states.temperature.gpu.index_select(0, expanded.long())
        # One logit row per request here, so expanded_idx_mapping equals the
        # host-side idx_mapping_np and the slot ids need no device read.
        index_to_req_id = self.req_states.index_to_req_id
        generators = {}
        for row, slot in enumerate(idx_np.tolist()):
            generator = self._seeded_generators.get(index_to_req_id.get(slot))
            if generator is not None:
                generators[row] = generator
        # Chunked prefill still draws a token, but the runner discards it.
        # Preserve the stream for those rows using the host prefill lengths;
        # reading num_sampled from the device would synchronize every step.
        held = []
        if generators and input_batch.has_prefill:
            num_reqs = input_batch.num_reqs
            seq_lens = (
                input_batch.num_computed_prefill_tokens_np[:num_reqs] + input_batch.num_scheduled_tokens[:num_reqs]
            )
            unfinished = seq_lens < input_batch.prefill_len_np[:num_reqs]
            held = [(generator, generator.get_state()) for row, generator in generators.items() if unfinished[row]]
        sampled = draw_seeded_codec_ids(
            processed,
            top_k=top_k,
            top_p=top_p,
            has_topp_only_rows=has_topp_only_rows,
            temperature=temperature,
            # The host copy is the source of temperature.gpu. Only add_request
            # writes it, before this step's apply_staged_writes, and the next
            # step's writes go to another UVA pool buffer; the stock sampler
            # reads the same host copy for its temperature fast path.
            host_temperature=sampler.sampling_states.temperature.np[idx_np],
            generators=generators,
            use_fp64_gumbel=sampler.use_fp64_gumbel,
        )
        for generator, state in held:
            generator.set_state(state)
        num_sampled, num_rejected = get_num_sampled_and_rejected(
            input_batch.seq_lens.new_ones(input_batch.num_reqs),
            input_batch.seq_lens,
            input_batch.cu_num_logits,
            input_batch.idx_mapping,
            self.req_states.prefill_len.gpu,
        )
        output_kwargs: dict[str, Any] = {
            "sampled_token_ids": sampled.view(-1, 1),
            "logprobs_tensors": None,
            "num_nans": num_nans,
            "num_sampled": num_sampled,
            "num_rejected": num_rejected,
        }
        if "sampling_mask_tensors" in getattr(Mrv2SamplerOutput, "__dataclass_fields__", {}):
            output_kwargs["sampling_mask_tensors"] = None
        return Mrv2SamplerOutput(**output_kwargs)


class _ForcedEosSampling:
    """The stock sampler as draft verification sees it, with forced codec EOS applied last.

    Forcing after the logits processors keeps a forced row's target codec EOS
    alone even where ``min_tokens`` masks EOS, so acceptance counts follow it.
    """

    def __init__(self, sampler: Any, eos_id: int, forced: torch.Tensor) -> None:
        self._sampler = sampler
        self._eos_id = eos_id
        # This step's forced rows by request slot and draft position.
        self.forced = forced

    def __getattr__(self, name: str) -> Any:
        # Reads only: RejectionSampler never writes to its sampler.
        if name == "_sampler":
            raise AttributeError(name)
        return getattr(self._sampler, name)

    def apply_sampling_params(
        self,
        logits: torch.Tensor,
        expanded_idx_mapping: torch.Tensor,
        idx_mapping: torch.Tensor,
        idx_mapping_np: np.ndarray,
        pos: torch.Tensor,
        input_ids: torch.Tensor,
        expanded_local_pos: torch.Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> torch.Tensor:
        processed = self._sampler.apply_sampling_params(
            logits,
            expanded_idx_mapping,
            idx_mapping,
            idx_mapping_np,
            pos,
            input_ids,
            expanded_local_pos,
            *args,
            **kwargs,
        )
        num_logits = processed.shape[0]
        forced = self.forced[expanded_idx_mapping[:num_logits].long(), expanded_local_pos[:num_logits].long()]
        eos_only = torch.full_like(processed[:1], float("-inf"))
        eos_only[:, self._eos_id] = 0.0
        return torch.where(forced.unsqueeze(1), eos_only, processed)


class MiniCPMO45TalkerRejectionSampler(RejectionSampler):
    """Verifies draft codes with the Talker's codec EOS control.

    ``make_omni_output_mrv2`` decides EOS per logits row. A forced row's target
    distribution is codec EOS alone, so a draft is accepted there only if it is
    EOS and otherwise the row samples EOS, as ``MiniCPMO45TalkerSampler`` does
    for a step without drafts.
    """

    def __init__(self, sampler: Any, spec_config: Any, talker: MiniCPMO45OmniTTSForConditionalGeneration) -> None:
        req_states = sampler.req_states
        super().__init__(sampler, spec_config, req_states.device)
        self.talker = talker
        forced = torch.zeros(
            (int(req_states.max_num_reqs), int(spec_config.num_speculative_tokens) + 1),
            dtype=torch.bool,
            device=req_states.device,
        )
        self.sampler = _ForcedEosSampling(sampler, int(talker._codec_eos_id), forced)

    def __call__(
        self,
        logits: torch.Tensor,
        input_batch: Any,
        draft_logits: DraftLogitsCache | None = None,
    ) -> Any:
        # The runner calls this only for steps that carry draft codes. The Talker
        # DSpark e2e asserts on this exact message.
        logger.debug_once("MiniCPM-o 4.5 Talker is verifying draft codes")
        num_logits = logits.shape[0]
        forced = self.talker.take_mrv2_forced_eos(input_batch, self.sampler.req_states, num_logits)
        table = self.sampler.forced
        table.zero_()
        if forced is not None:
            table[
                input_batch.expanded_idx_mapping[:num_logits].long(),
                input_batch.expanded_local_pos[:num_logits].long(),
            ] = forced
        return super().__call__(logits, input_batch, draft_logits)


@dataclass
class _TalkerPrefillRow:
    """Local handoff tensors, optionally staged and embedded by MRv2."""

    token_ids: torch.Tensor
    hidden_states: torch.Tensor
    text_embeds: torch.Tensor | None = None
    condition_embeds: torch.Tensor | None = None
    full_condition_embeds: torch.Tensor | None = None
    recompute_code_embeds: torch.Tensor | None = None
    recompute_code_ids: torch.Tensor | None = None
    recompute_host_codes: tuple[int, ...] | None = None
    recompute_full_embeds: torch.Tensor | None = None

    @classmethod
    def from_info(cls, info: dict[str, Any]) -> _TalkerPrefillRow:
        """Normalize local tensors, list payloads and packed turn handoffs."""
        token_ids, hidden_states = get_tts_handoff(info)
        hidden_states = unpack_handoff_tensor(hidden_states)
        if isinstance(token_ids, (list, tuple)):
            token_ids = torch.as_tensor(token_ids, dtype=torch.long, device="cpu")
        if isinstance(hidden_states, (list, tuple)):
            hidden_states = torch.as_tensor(hidden_states, dtype=torch.float32, device="cpu")
        if not isinstance(token_ids, torch.Tensor) or not isinstance(hidden_states, torch.Tensor):
            available = sorted(key for key in info if not key.startswith("_"))
            raise ValueError(
                "MiniCPM-o Talker requires tensor tts_token_ids and "
                "tts_hidden_states conditioning; "
                f"received token_ids={type(token_ids).__name__}, "
                f"hidden_states={type(hidden_states).__name__}, "
                f"available_keys={available}"
            )
        return cls(token_ids, hidden_states)


class _MiniCPMTTSProjector(nn.Module):
    """Checkpoint-compatible hidden-state projector used by MiniCPMTTS."""

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.linear1 = nn.Linear(input_size, hidden_size, bias=True)
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(hidden_size, hidden_size, bias=True)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.linear2(self.relu(self.linear1(hidden_states)))


class MiniCPMO45OmniTTSForConditionalGeneration(nn.Module, SupportsPP):
    """Runner-owned MiniCPM-o 4.5 Talker that emits codec tokens only."""

    requires_request_sample_eligibility = True
    # Codec ids of the turn-end stop rule (class attributes so tests can use a small vocabulary).
    silent_codec_ids: tuple[int, ...] = _SILENT_CODEC_IDS
    quiet_codec_ids: tuple[int, ...] = _QUIET_CODEC_IDS

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni_llm import MiniCPMOConfig

        config: MiniCPMOConfig = vllm_config.model_config.hf_config
        self.config = config
        self.vllm_config = vllm_config
        self._enforce_eager = vllm_config.model_config.enforce_eager
        self._native_backbone_graphs = None
        duplex = self._mrv2_duplex_session()
        if duplex and config is not None and getattr(config, "duplex_talker_nonterminal_graph", None) is None:
            # Startup precapture reads owner.config before the first prepare_cuda_kstep call.
            self.config = copy(config)
            self.config.duplex_talker_nonterminal_graph = True
        backbone_flag = getattr(config, "duplex_talker_backbone_graph", None)
        use_backbone_graph = duplex if backbone_flag is None else backbone_flag is True
        if not self._enforce_eager and use_backbone_graph and current_omni_platform.is_cuda():
            from .duplex.talker_backbone import NativeTalkerGraphs

            self._native_backbone_graphs = NativeTalkerGraphs(vllm_config.scheduler_config.max_num_seqs)
            logger.info(
                "MiniCPM-o Talker backbone CUDA graph cache allows up to %d bound views (max_num_seqs=%d)",
                self._native_backbone_graphs.max_buckets,
                vllm_config.scheduler_config.max_num_seqs,
            )
        self._request_audio_states: dict[str, dict[str, Any]] = {}
        # Mirrors upstream TTSStreamingGenerator._chunk_info: one committed
        # condition plus, during a rollover, one immutable recompute recipe.
        self._request_condition_states: dict[str, dict[str, Any]] = {}
        self._deferred_cleanup_ids: set[str] = set()

        tts_config = getattr(config, "tts_config", None)
        if tts_config is None and getattr(config, "model_type", None) == "minicpmtts":
            tts_config = config
        if tts_config is not None:
            self._tts_config = tts_config
            self._tts_bos_id = getattr(tts_config, "audio_bos_token_id", 151687)
            self._text_eos_id = getattr(tts_config, "text_eos_token_id", 151692)
            self._num_audio_tokens = getattr(tts_config, "num_audio_tokens", 6562)
            self._codec_eos_id = int(getattr(tts_config, "eos_token_id", self._num_audio_tokens - 1))
            self._hidden_size = getattr(tts_config, "hidden_size", 768)
            self._normalize = getattr(tts_config, "normalize_projected_hidden", True)
            # Codec sampling knobs: the deploy YAML's codec_sampling_params
            # block wins key by key, then the checkpoint's tts_config, then the
            # module fallbacks. The multi-frame path reads the resolved values
            # straight off the model.
            yaml_codec = getattr(getattr(vllm_config, "model_config", None), "codec_sampling_params", None)
            # The stage's default_sampling_params sits between the YAML block
            # and the checkpoint: it is the source the single-frame path's
            # SamplingParams are built from, so tuning stage 1 through it must
            # control the K-step codec sampler too.
            deploy_defaults = getattr(getattr(vllm_config, "model_config", None), "default_sampling_params", None)
            resolved = resolve_codec_sampling_params(yaml_codec, tts_config, deploy_defaults=deploy_defaults)
            self._codec_seed = resolved["seed"]
            self._codec_temperature = resolved["temperature"]
            self._codec_top_k = resolved["top_k"]
            self._codec_top_p = resolved["top_p"]
            self._codec_repetition_penalty = resolved["repetition_penalty"]
            self._codec_min_tokens = resolved["min_tokens"]
            self._codec_max_tokens = resolved["max_tokens"]
            logger.info(
                "[codec-resolve-diag] resolved=%s deploy_defaults=%s",
                {
                    k: resolved[k]
                    for k in (
                        "temperature",
                        "top_k",
                        "top_p",
                        "repetition_penalty",
                        "min_tokens",
                        "max_tokens",
                        "seed",
                    )
                },
                deploy_defaults,
            )
        else:
            self._tts_config = None
            self._codec_eos_id = 0
        # The fused prelude is a stage-connector knob rather than a sampler
        # value: the connector's ``extra`` block is the YAML surface that
        # actually reaches ``OmniModelConfig`` for this stage. Default true; a
        # deployment sets ``talker_codec_fused_prelude: false`` to force the
        # eager chain, and the runtime latch still covers kernel failures.
        self._codec_fused_prelude = _bool_flag(
            stage_connector_extra(self.vllm_config).get("talker_codec_fused_prelude", True),
            "talker_codec_fused_prelude",
        )
        # Same contract for the fused top-k/top-p tail of the stochastic
        # codec-sampling chain; default true, runtime latch covers failures.
        self._codec_fused_tail = _bool_flag(
            stage_connector_extra(self.vllm_config).get("talker_codec_fused_tail", True),
            "talker_codec_fused_tail",
        )

        # Multi-frame decode: K codec frames per Talker decode step. A value
        # >= 2 engages the loop -- the scheduler hands each request K query
        # positions through the vLLM speculative path (constant `continue`
        # drafts), talker_multiframe.run() replays the decode graph K times,
        # and this model samples one codec frame per replay in-model (the
        # vLLM-level head degenerates to a one-hot stop/continue row so the
        # rejection sampler verifies without touching the codec stream). K is
        # read back from the injected stage-1 speculative_config.
        self._k_step_frames = self._parse_k_step_frames(vllm_config)
        self.supports_multi_frame_decode = self._k_step_frames > 0

        self.has_preprocess = True
        self.has_postprocess = False
        # Same-step codes travel through make_omni_output from the previous
        # sampled id (decode preprocess embeds that id via emb_code).
        self.gpu_resident_buffer_keys: set[tuple[str, str]] = {("codes", "audio")}
        # K-step (multi-frame Talker) request state. The loop keeps one codec
        # sampling graph, one Generator and one device-side conversation state
        # per in-flight request; _flush_deferred_cleanup drops them when the
        # engine reports the request finished.
        self.batch_stop_logits: torch.Tensor | None = None
        self._request_generators: dict[str, torch.Generator] = {}
        self._request_codec_device_states: dict[str, TalkerCodecDeviceState] = {}
        self._request_codec_device_inputs: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._request_codec_device_budgets: dict[str, tuple[TalkerCodecDeviceState, int]] = {}
        # Confirmed codec frames this model sampled, one entry per forwarded
        # frame. Under K-step the scheduler's token stream carries the 0/1
        # control rows the two-wide head emits instead, so streaming prompt
        # recompute swaps its confirmed-token slice for these real ids.
        self._request_codec_history: dict[str, list[int]] = {}

        # They are NPU output deltas that stay on device until the runner's
        # output copy; intermediate-buffer updates carry only empty CPU
        # placeholders.
        self._init_native_talker(prefix)
        # Model Runner V2 keeps the sampled id, codec history and EOS state on
        # the GPU (see make_omni_output_mrv2 and mrv2_custom_sampler).
        # Per request slot: the Thinker handed over an empty condition.
        self._mrv2_empty_speech: torch.Tensor | None = None
        # Rows the sampler must force to codec EOS, computed with this step's output.
        self._mrv2_forced_eos: torch.Tensor | None = None
        self._mrv2_masked_eos: torch.Tensor | None = None
        # Per request slot: silent and quiet codes in a row (see _install_mrv2_talker_sampler).
        self._mrv2_code_runs: torch.Tensor | None = None
        self._mrv2_sampler: MiniCPMO45TalkerSampler | None = None
        # Per codec id ``_CODEC_CLASS_*`` bits on the device (see _codec_classes).
        self._codec_class_table: torch.Tensor | None = None
        self._mrv2_decode_rows_logged = False

    @classmethod
    def _parse_k_step_frames(cls, vllm_config: Any = None) -> int:
        """K codec frames per Talker step, or 0 when the loop must not engage.

        Read back from the engine-side speculative_config that stage_config.py
        injects for stage 1 (method ``ngram`` with ``num_speculative_tokens ==
        K - 1``). The interpretation itself lives in the shared
        ``talker_kstep_contract`` module, which the generic AR scheduler also
        consumes -- deriving K through one contract instead of two independent
        parsers is what keeps the runner and the scheduler from disagreeing: a
        mismatch either arms the loop with no drafts to consume, or leaves it
        off while the scheduler reserves K positions per request.
        """
        model_cfg = getattr(vllm_config, "model_config", None)
        frames = talker_kstep_frames(
            getattr(model_cfg, "model_stage", None),
            getattr(vllm_config, "speculative_config", None),
            model_config=model_cfg,
        )
        if frames > 0:
            logger.info("[minicpmo] Talker multi-frame decode armed: %d codec frames per step", frames)
        return frames

    def _init_native_talker(self, prefix: str) -> None:
        if self._tts_config is None:
            raise ValueError("MiniCPM-o continuous Talker requires tts_config")
        cfg = self._tts_config
        if int(getattr(cfg, "num_vq", 1)) != 1:
            raise ValueError(
                "MiniCPM-o continuous Talker currently requires num_vq=1; "
                f"checkpoint reports {getattr(cfg, 'num_vq', None)}"
            )
        llama_config = LlamaConfig(
            vocab_size=32000,
            hidden_size=int(cfg.hidden_size),
            intermediate_size=int(cfg.intermediate_size),
            num_hidden_layers=int(cfg.num_hidden_layers),
            num_attention_heads=int(cfg.num_attention_heads),
            num_key_value_heads=int(cfg.num_key_value_heads),
            hidden_act=getattr(cfg, "hidden_act", "silu"),
            max_position_embeddings=int(cfg.max_position_embeddings),
            rms_norm_eps=float(getattr(cfg, "rms_norm_eps", 1e-6)),
            tie_word_embeddings=False,
        )
        talker_config = self.vllm_config.with_hf_config(llama_config, architectures=["LlamaForCausalLM"])
        talker_config.model_config.hf_text_config = llama_config
        self.tts_model = LlamaModel(
            vllm_config=talker_config,
            prefix=maybe_prefix(prefix, "tts_obj.model"),
        )
        self.emb_text = nn.Embedding(int(cfg.num_text_tokens), int(cfg.hidden_size))
        self.projector_semantic = _MiniCPMTTSProjector(int(cfg.llm_dim), int(cfg.hidden_size))
        self.emb_code = nn.ModuleList(
            [nn.Embedding(int(cfg.num_audio_tokens), int(cfg.hidden_size)) for _ in range(int(cfg.num_vq))]
        )
        self.head_code = nn.ModuleList(
            [nn.Linear(int(cfg.hidden_size), int(cfg.num_audio_tokens), bias=False) for _ in range(int(cfg.num_vq))]
        )
        self.make_empty_intermediate_tensors = self.tts_model.make_empty_intermediate_tensors

    def _can_slice_emb_text_weight(self) -> bool:
        """Only bypass ordinary lookups with no forward side effects."""
        emb = self.emb_text
        return (
            type(emb) is nn.Embedding
            and emb.max_norm is None
            and emb.padding_idx is None
            and "forward" not in vars(emb)
            and not emb._forward_hooks
            and not emb._forward_pre_hooks
            and not nn.modules.module._global_forward_hooks
            and not nn.modules.module._global_forward_pre_hooks
        )

    def _audio_bos_embedding(self) -> torch.Tensor:
        """Embed ``<audio_bos>`` without host-to-device index transfers when backed by ``nn.Embedding``."""
        if self._can_slice_emb_text_weight() and 0 <= self._tts_bos_id < self.emb_text.weight.shape[0]:
            return self.emb_text.weight.narrow(0, self._tts_bos_id, 1).clone()
        return self.emb_text(index_to_device([self._tts_bos_id], self.emb_text.weight.device))

    def _boundary_embeddings(self) -> torch.Tensor:
        """Embed the ``<text_eos><audio_bos>`` tail every condition ends with."""
        if self._can_slice_emb_text_weight() and min(self._text_eos_id, self._tts_bos_id) >= 0:
            w = self.emb_text.weight
            return torch.stack((w[self._text_eos_id], w[self._tts_bos_id]), dim=0)
        ids = index_to_device([self._text_eos_id, self._tts_bos_id], self.emb_text.weight.device)
        return self.emb_text(ids)

    def _zero_prefix_embeddings(self, prefix_len: int) -> torch.Tensor:
        """Materialize ``prefix_len`` zero-token embeddings without allocating index buffers."""
        if self._can_slice_emb_text_weight():
            return self.emb_text.weight[0:1].expand(prefix_len, -1).clone()
        placeholder_ids = torch.zeros(prefix_len, dtype=torch.long, device=self.emb_text.weight.device)
        return self.emb_text(placeholder_ids)

    def _build_condition_embeddings(
        self,
        tts_token_ids: torch.Tensor,
        tts_hidden_states: torch.Tensor,
        *,
        native_duplex: bool = False,
        close_text: bool = False,
        text_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if tts_token_ids.numel() == 0 or tts_hidden_states.numel() == 0:
            # The thinker can legally emit an empty speech segment (<|tts_bos|>
            # immediately followed by a boundary token) when it decides not to
            # speak. Condition on the boundary tokens alone, which matches the
            # 2-token scheduler prompt the stage bridge builds for an empty
            # handoff.
            return self._boundary_embeddings()
        device = self.emb_text.weight.device
        dtype = self.emb_text.weight.dtype
        # Pinned, non-blocking H2D: a pageable copy would stall every row in the step.
        hidden = to_device_nonblocking(tts_hidden_states, device).to(dtype=dtype)
        if hidden.shape[0] != tts_token_ids.numel() and tts_token_ids.numel() != 1:
            raise ValueError(
                "MiniCPM-o Talker condition length mismatch: "
                f"token_ids={tts_token_ids.numel()} hidden_states={hidden.shape[0]}"
            )
        if text_embeds is None:
            token_ids = to_device_nonblocking(tts_token_ids, device).to(dtype=torch.long).reshape(-1)
            text_embeds = self.emb_text(token_ids)
        hidden_embeds = self.projector_semantic(hidden)
        if self._normalize:
            hidden_embeds = F.normalize(hidden_embeds, p=2, dim=-1)
        return self._append_condition_boundaries(text_embeds + hidden_embeds, native_duplex, close_text)

    _default_build_condition_embeddings = _build_condition_embeddings

    def _append_condition_boundaries(
        self, condition: torch.Tensor, native_duplex: bool, close_text: bool
    ) -> torch.Tensor:
        if self._can_slice_emb_text_weight():
            w = self.emb_text.weight
            if native_duplex and not close_text:
                if 0 <= self._tts_bos_id < w.shape[0]:
                    # Match MiniCPMTTS.generate_chunk's streaming condition without extra clone.
                    return torch.cat([condition, w.narrow(0, self._tts_bos_id, 1)], dim=0)
            elif 0 <= self._text_eos_id < w.shape[0] and 0 <= self._tts_bos_id < w.shape[0]:
                # Offline and turn-end condition: append <text_eos><audio_bos> directly via cat.
                return torch.cat(
                    [condition, w.narrow(0, self._text_eos_id, 1), w.narrow(0, self._tts_bos_id, 1)],
                    dim=0,
                )
        # Preserve the original lookup sequence for hooks, max_norm and
        # custom embeddings, including the standalone BOS lookup at turn end.
        audio_bos = self._audio_bos_embedding()
        if native_duplex and not close_text:
            return torch.cat([condition, audio_bos], dim=0)
        # Offline, and the turn-end condition of a native-duplex turn whose text
        # ends a sentence: <text_eos> tells the Talker no more text follows, as
        # the last chunk of TTSStreamingGenerator.generate_with_buffer does.
        return torch.cat([condition, self._boundary_embeddings()], dim=0)

    def _live_condition_embeddings(self, live: Mapping[str, Any]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """One Live unit's Talker condition, as MiniCPMODuplex builds it
        (``_convert_results_to_tts_input``): per spoken token its text
        embedding plus its normalized projected thinker hidden state, then
        ``audio_bos``. A unit with no conditioning tokens is ``audio_bos``
        alone, and the Talker still continues the turn's audio."""
        device = self.emb_text.weight.device
        dtype = self.emb_text.weight.dtype
        raw_ids, raw_hidden = live.get("token_ids"), live.get("hidden_states")
        token_ids = torch.as_tensor([] if raw_ids is None else raw_ids, dtype=torch.long).reshape(-1)
        hidden_states = torch.as_tensor([] if raw_hidden is None else raw_hidden, dtype=torch.float32)
        audio_bos = self.emb_text(torch.tensor([self._tts_bos_id], device=device, dtype=torch.long))
        if token_ids.numel() == 0:
            return token_ids, hidden_states, audio_bos
        if hidden_states.ndim != 2 or hidden_states.shape[0] != token_ids.shape[0]:
            raise ValueError(
                "MiniCPM-o Live Talker condition length mismatch: "
                f"token_ids={tuple(token_ids.shape)} hidden_states={tuple(hidden_states.shape)}"
            )
        text_embeds = self.emb_text(to_device_nonblocking(token_ids, device))
        hidden_embeds = self.projector_semantic(to_device_nonblocking(hidden_states, device).to(dtype=dtype))
        if self._normalize:
            hidden_embeds = F.normalize(hidden_embeds, p=2, dim=-1)
        return token_ids, hidden_states, torch.cat([text_embeds + hidden_embeds, audio_bos], dim=0)

    def _build_streaming_recompute_embeddings(
        self,
        current_condition: torch.Tensor,
        *,
        request_id: str,
        info_dict: Mapping[str, Any],
        meta: Mapping[str, Any],
        recompute_code_embeds: torch.Tensor | None = None,
        recompute_code_ids: torch.Tensor | None = None,
        recompute_host_codes: tuple[int, ...] | None = None,
        recompute_full_embeds: torch.Tensor | None = None,
        _owns_current_condition: bool = False,
        _owns_condition_slice: bool = False,
    ) -> torch.Tensor:
        """Return the official one-previous-chunk sliding-recompute window."""
        condition_seq = meta.get("streaming_condition_seq")
        if not isinstance(condition_seq, int) or isinstance(condition_seq, bool):
            if meta.get("streaming_prompt_recompute") is True:
                raise ValueError("streaming prompt recompute is missing streaming_condition_seq")
            # Direct model tests and non-connector callers do not participate in
            # the persistent async-chunk lifecycle, so they need no window state.
            return current_condition

        def _snapshot_condition(cond: torch.Tensor) -> torch.Tensor:
            if _owns_current_condition and (
                cond._base is None or (_owns_condition_slice and cond.untyped_storage().nbytes() <= 2 * 1024 * 1024)
            ):
                return cond.detach()
            return cond.detach().clone()

        turn_start = bool(meta.get("turn_start"))
        recompute = meta.get("streaming_prompt_recompute") is True
        states = self._request_condition_states
        state = states.get(request_id)
        if turn_start:
            if recompute:
                raise ValueError("streaming prompt recompute cannot cross a native duplex turn boundary")
            states[request_id] = {
                "condition_seq": condition_seq,
                "condition": _snapshot_condition(current_condition),
                "base_recent_codes": (),
            }
            return current_condition

        if state is None:
            if recompute:
                raise ValueError("streaming prompt recompute is missing the previous Talker condition")
            states[request_id] = {
                "condition_seq": condition_seq,
                "condition": _snapshot_condition(current_condition),
                "base_recent_codes": (),
            }
            return current_condition

        previous_seq = state.get("condition_seq")
        if not isinstance(previous_seq, int) or condition_seq < previous_seq:
            raise ValueError(
                f"stale native duplex Talker condition sequence: current={condition_seq}, previous={previous_seq}"
            )
        if condition_seq > previous_seq + 1:
            raise ValueError(
                f"native duplex Talker skipped a condition sequence: current={condition_seq}, previous={previous_seq}"
            )

        if not recompute:
            if condition_seq > previous_seq:
                attention_type = getattr(self._tts_config, "attention_type", "full_attention")
                if attention_type == "sliding_recompute":
                    raise ValueError(
                        "a native duplex Talker condition advanced without its streaming recompute marker: "
                        f"current={condition_seq}, previous={previous_seq}"
                    )
                audio_state = self._request_audio_states.get(request_id)
                recent_codes = audio_state.get("recent_codes") if isinstance(audio_state, dict) else None
                ids = info_dict.get("ids")
                confirmed_codes = ids.get("streaming_prompt_previous_codes") if isinstance(ids, Mapping) else None
                if isinstance(confirmed_codes, list):
                    base_recent_codes = (*state["base_recent_codes"], *confirmed_codes)[-_CODEC_PENALTY_WINDOW:]
                elif isinstance(recent_codes, torch.Tensor):
                    base_recent_codes = recent_codes.detach().clone()
                elif isinstance(recent_codes, list):
                    base_recent_codes = tuple(int(code_id) for code_id in recent_codes[-_CODEC_PENALTY_WINDOW:])
                else:
                    base_recent_codes = state.get("base_recent_codes")
                    if not isinstance(base_recent_codes, (tuple, torch.Tensor)):
                        raise ValueError("streaming Talker condition lost its frozen codec history")
                states[request_id] = {
                    "condition_seq": condition_seq,
                    "condition": _snapshot_condition(current_condition),
                    "base_recent_codes": base_recent_codes,
                }
                return current_condition
            if "active_embeddings" in state:
                raise ValueError("an active streaming recompute was replayed without its recompute marker")
            return current_condition

        if condition_seq == previous_seq:
            active_embeddings = state.get("active_embeddings")
            if not isinstance(active_embeddings, torch.Tensor):
                raise ValueError("streaming prompt window lost its cached recompute embeddings")
            return active_embeddings

        if condition_seq != previous_seq + 1:
            raise ValueError(
                "streaming prompt recompute skipped a Talker condition: "
                f"previous={previous_seq}, current={condition_seq}"
            )

        previous_condition = state.get("condition")
        if not isinstance(previous_condition, torch.Tensor):
            raise ValueError("streaming prompt recompute lost the previous Talker condition")

        parts = [previous_condition]
        if recompute_code_embeds is not None and recompute_host_codes is not None:
            host_codes = recompute_host_codes
            code_ids = recompute_code_ids
            if recompute_code_embeds.shape[0]:
                parts.append(recompute_code_embeds)
        else:
            ids = info_dict.get("ids")
            previous_codes = ids.get("streaming_prompt_previous_codes") if isinstance(ids, Mapping) else None
            if not isinstance(previous_codes, (torch.Tensor, list, tuple)):
                raise ValueError("streaming prompt recompute is missing confirmed codec ids")
            count = previous_codes.numel() if isinstance(previous_codes, torch.Tensor) else len(previous_codes)
            if count >= _DUPLEX_TURN_END_CODEC_TOKENS:
                raise ValueError(f"streaming prompt recompute has too many codec ids: {count}")
            if self._k_step_frames > 0 and count:
                # K-step: the scheduler's confirmed slice carries the 0/1 control
                # rows the two-wide head emits, not codec ids -- feeding them to
                # emb_code would silently rebuild the prompt from continue/stop
                # markers (both have valid embeddings and pass the range check
                # below). The model recorded the real frame it confirmed at each
                # of those positions, one row per forwarded frame, so swap the
                # values in. The slice only ever covers the frames confirmed
                # since the current prompt, i.e. the tail of that history.
                codec_history = getattr(self, "_request_codec_history", {}).get(request_id)
                if codec_history is None or len(codec_history) < count:
                    raise ValueError(
                        "K-step streaming prompt recompute is missing confirmed codec frames: "
                        f"history={len(codec_history) if codec_history is not None else 0}, "
                        f"confirmed={count}"
                    )
                previous_codes = codec_history[-count:]
            device = self.emb_code[0].weight.device
            host_codes = None
            if isinstance(previous_codes, torch.Tensor) and previous_codes.device.type != "cpu":
                code_ids = previous_codes.to(device=device, dtype=torch.long).reshape(-1)
                if code_ids.numel() and bool(((code_ids < 0) | (code_ids >= self._codec_eos_id)).any()):
                    raise ValueError("streaming prompt recompute codec ids include an invalid or terminal token")
            else:
                if isinstance(previous_codes, torch.Tensor):
                    host_codes = tuple(previous_codes.to(dtype=torch.long).reshape(-1).tolist())
                else:
                    host_codes = tuple(int(c) for c in previous_codes)
                if any(c < 0 or c >= self._codec_eos_id for c in host_codes):
                    raise ValueError("streaming prompt recompute codec ids include an invalid or terminal token")
                if not host_codes:
                    code_ids = torch.empty(0, dtype=torch.long, device=device)
                elif (
                    device.type == "cuda" and torch.version.hip is None and not torch.cuda.is_current_stream_capturing()
                ):
                    code_ids = self._stage_i64(host_codes, device)
                else:
                    # Own the pinned transfer even if the caller reuses a pinned view immediately.
                    code_ids = index_to_device(host_codes, device)
            if code_ids.numel():
                parts.append(self.emb_code[0](code_ids))
        parts.append(current_condition)
        if recompute_full_embeds is not None and recompute_code_embeds is not None and recompute_host_codes is not None:
            full_embeddings = recompute_full_embeds
        else:
            full_embeddings = torch.cat(parts, dim=0)
        previous_base_codes = state.get("base_recent_codes")
        if not isinstance(previous_base_codes, (tuple, torch.Tensor)):
            raise ValueError("streaming Talker condition lost its frozen codec history")
        if isinstance(previous_base_codes, torch.Tensor):
            assert code_ids is not None
            recent = torch.cat([previous_base_codes, code_ids])[-_CODEC_PENALTY_WINDOW:]
        else:
            if host_codes is None:
                assert code_ids is not None
                host_codes = tuple(code_ids.tolist())
            recent = (*previous_base_codes, *host_codes)[-_CODEC_PENALTY_WINDOW:]
        states[request_id] = {
            "condition_seq": condition_seq,
            "condition": _snapshot_condition(current_condition),
            # full_embeddings is freshly allocated by torch.cat above and never mutated in place.
            "active_embeddings": full_embeddings.detach(),
            # Preserve the previous chunk's penalty window across sliding recomputes.
            "base_recent_codes": recent,
        }
        return full_embeddings

    def preprocess(
        self,
        input_ids: torch.Tensor,
        input_embeds: torch.Tensor | None,
        **info_dict: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Build request-local prefill/decode embeddings for the vLLM runner."""
        # Prefill/chunk-boundary recompute reads the codec history mirror; a
        # fused commit may have deferred its host bookkeeping one step back.
        _flush_cuda_kstep_host_pending_for_requests(self, (_request_id(info_dict),))
        del input_embeds
        return self._preprocess_row(input_ids, info_dict)

    def _preprocess_row(
        self,
        input_ids: torch.Tensor,
        info_dict: dict[str, Any],
        prepared: _TalkerPrefillRow | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Apply the same prompt slicing, recompute and request state transitions on both paths."""
        span_len = int(input_ids.shape[0])
        is_prefill = bool(info_dict.get("_omni_is_prefill", False))
        state = info_dict.get("audio_state")
        first_call = not isinstance(state, dict)
        # Single key helper for every per-request mapping in this file
        # (audio states, condition states, codec device-state rows): runner
        # buffers carry ``req_id`` while connector metadata uses ``request_id``;
        # both identify the same engine request.
        request_id = _request_key(info_dict, 0)

        if is_prefill or first_call:
            if request_id in getattr(self, "_deferred_cleanup_ids", ()):
                self._flush_deferred_cleanup()
            live = info_dict.get("minicpmo_live")
            live_budget: tuple[int, int] | None = None
            unit_aligned = False
            if isinstance(live, Mapping):
                # /v1/live/sessions: one unit's condition and codec budget per
                # handoff (stage_input_processors llm2tts).
                token_ids, hidden_states, full_embeds = self._live_condition_embeddings(live)
                live_budget = (int(live["codec_max"]), int(live["codec_min"]))
                empty_condition = False
                native_duplex = False
                meta = info_dict.get("meta")
                drain_kind = _DRAIN_NONE
            else:
                row = prepared if prepared is not None else _TalkerPrefillRow.from_info(info_dict)
                token_ids, hidden_states = row.token_ids, row.hidden_states
                # An empty condition means the thinker chose not to speak: finish the
                # request up front so it emits zero audio codes instead of killing
                # the stage engine.
                native_duplex = bool(info_dict.get("native_duplex", False))
                meta = info_dict.get("meta")
                speech_flush = native_duplex and isinstance(meta, Mapping) and bool(meta.get(SPEECH_FLUSH_KEY))
                unit_aligned = native_duplex and isinstance(meta, Mapping) and bool(meta.get("unit_aligned"))
                empty = token_ids.numel() == 0 or hidden_states.numel() == 0
                empty_condition = empty and not (speech_flush or unit_aligned)
                if empty_condition:
                    logger.warning_once(
                        "MiniCPM-o Talker received an empty condition (request %s); this request produces no audio.",
                        info_dict.get("request_id"),
                    )
                drain_kind = _turn_end_drain_kind(native_duplex, meta if isinstance(meta, Mapping) else None)
                if speech_flush or (unit_aligned and empty):
                    full_embeds = self._audio_bos_embedding()
                    owns_current_condition = False
                else:
                    close_text = (unit_aligned and bool(meta.get("turn_end"))) or drain_kind == _DRAIN_UNTIL_SILENT
                    if row.full_condition_embeds is not None:
                        full_embeds = row.full_condition_embeds
                    elif row.condition_embeds is not None:
                        full_embeds = self._append_condition_boundaries(row.condition_embeds, native_duplex, close_text)
                    else:
                        full_embeds = self._build_condition_embeddings(
                            token_ids,
                            hidden_states,
                            native_duplex=native_duplex,
                            close_text=close_text,
                            text_embeds=row.text_embeds,
                        )
                    owns_current_condition = True
            if native_duplex:
                full_embeds = self._build_streaming_recompute_embeddings(
                    full_embeds,
                    request_id=request_id,
                    info_dict=info_dict,
                    meta=meta if isinstance(meta, Mapping) else {},
                    recompute_code_embeds=row.recompute_code_embeds if not isinstance(live, Mapping) else None,
                    recompute_code_ids=row.recompute_code_ids if not isinstance(live, Mapping) else None,
                    recompute_host_codes=row.recompute_host_codes if not isinstance(live, Mapping) else None,
                    recompute_full_embeds=row.recompute_full_embeds if not isinstance(live, Mapping) else None,
                    _owns_current_condition=owns_current_condition if not isinstance(live, Mapping) else False,
                    _owns_condition_slice=(not isinstance(live, Mapping) and row.full_condition_embeds is not None),
                )
            retained_codes: list[int] | torch.Tensor = []
            condition_seq = meta.get("streaming_condition_seq") if isinstance(meta, Mapping) else None
            if (
                native_duplex
                and not unit_aligned
                and isinstance(condition_seq, int)
                and not isinstance(condition_seq, bool)
            ):
                condition_state = self._request_condition_states.get(request_id)
                base_recent_codes = (
                    condition_state.get("base_recent_codes") if isinstance(condition_state, dict) else None
                )
                if not isinstance(base_recent_codes, (tuple, torch.Tensor)):
                    raise ValueError("streaming Talker condition lost its frozen codec history")
                retained_codes = (
                    base_recent_codes if isinstance(base_recent_codes, torch.Tensor) else list(base_recent_codes)
                )
            offset = max(0, int(info_dict.get("_omni_num_computed_tokens", 0) or 0))
            # The handoff rebuilds only the tail-aligned Talker condition.
            # Materialize zero-token embeddings for any scheduler prompt
            # prefix so chunked prefill can slice from a non-zero offset.
            prompt_len = info_dict.get("_omni_prompt_len")
            target_len = int(prompt_len) if prompt_len is not None else offset + span_len
            if native_duplex and isinstance(meta, Mapping) and meta.get("streaming_prompt_recompute") is True:
                if target_len != full_embeds.shape[0]:
                    raise ValueError(
                        "streaming prompt recompute length mismatch: "
                        f"scheduler={target_len}, model={full_embeds.shape[0]}"
                    )
            prefix_len = target_len - full_embeds.shape[0]
            if prefix_len > 0:
                full_embeds = torch.cat([self._zero_prefix_embeddings(prefix_len), full_embeds], dim=0)
            embeds = full_embeds[offset : offset + span_len]
            if embeds.shape[0] != span_len:
                raise ValueError(
                    "MiniCPM-o Talker prefill span exceeds condition: "
                    f"request_id={info_dict.get('request_id')} offset={offset} "
                    f"span={span_len} condition={full_embeds.shape[0]} "
                    f"tts_ids={token_ids.shape[0]} tts_hidden={hidden_states.shape[0]} "
                    f"prompt_len={info_dict.get('_omni_prompt_len')}"
                )
            if live_budget is not None:
                max_tokens, min_tokens = live_budget
            elif native_duplex:
                max_tokens, min_tokens = _native_duplex_chunk_budget(meta if isinstance(meta, Mapping) else None)
            else:
                # MiniCPMTTS.generate()'s max_new_token, clamped to what the
                # Talker context can still hold. Sampler min_tokens (upstream's
                # min_new_token=50) comes from the deploy YAML.
                remaining = int(self._tts_config.max_position_embeddings) - target_len
                max_tokens = max(min(_OFFLINE_CODEC_MAX_NEW_TOKENS, remaining), 1)
                # None leaves the sampler floor owned by the deploy YAML; the
                # multi-frame path resolves it to self._codec_min_tokens when
                # the request state carries no explicit value.
                min_tokens = None
            state: dict[str, Any] = {
                "finished": empty_condition,
                "step": 0,
                "max_tokens": max_tokens,
                "min_tokens": min_tokens,
                "turn_end_drain": drain_kind,
            }
            if native_duplex:
                state["host_condition_seq"] = condition_seq
            if isinstance(retained_codes, torch.Tensor) or retained_codes:
                state["recent_codes"] = retained_codes
            request_states = getattr(self, "_request_audio_states", None)
            if request_states is None:
                request_states = {}
                self._request_audio_states = request_states
            request_states[request_id] = state
            if native_duplex or live_budget is not None:
                # A new duplex condition, or a new Live unit's re-prefill,
                # starts a fresh codec segment: drop the sampler's device-side
                # caches for this request so the next decode rebuilds them from
                # this condition's state (step, EOS floor, limits) instead of
                # resuming the previous segment's.
                # The repetition-penalty window is carried through the state
                # and ``codes`` above, so only the counters and the cached
                # input tensors reset.
                if isinstance(condition_seq, int) and not isinstance(condition_seq, bool):
                    self._reset_host_codec_segment(request_id, condition_seq, new_turn=bool(meta.get("turn_start")))
                codec_states = getattr(self, "_request_codec_device_states", None)
                if isinstance(codec_states, dict):
                    codec_states.pop(request_id, None)
                codec_inputs = getattr(self, "_request_codec_device_inputs", None)
                if isinstance(codec_inputs, dict):
                    codec_inputs.pop(request_id, None)
            return (
                input_ids,
                embeds,
                {
                    "audio_state": state,
                    # Prefill has no previous codec id. vLLM samples the first
                    # code after this forward; the next decode emits it.
                    "codes": {"audio": _EMPTY_CPU_LONG},
                },
            )

        stored = self._request_audio_states.get(request_id)
        if isinstance(stored, dict):
            state = stored
        if isinstance(state, dict) and state.get("finished"):
            # An empty speech segment can still be scheduled until EOS is
            # eligible. The sampler is forced to EOS; any shape-correct
            # embedding is enough for these leftover decode rows.
            weight = self.emb_code[0].weight
            return input_ids, weight.new_zeros((span_len, weight.shape[1])), {"codes": {"audio": _EMPTY_CPU_LONG}}

        # Decode: vLLM's previous sampled codec id is this step's input.
        # Embed it with the codec table (not the 32k Llama embed_tokens) and
        # hand the same id to make_omni_output so Code2Wav sees it this step.
        # K-step: once the multi-frame loop owns sampling, the rows vLLM
        # schedules carry placeholder continue ids, not real codec ids -- the
        # true previous frame's sample lives in the request state.
        device_last = state.get("_kstep_last_code") if isinstance(state, dict) else None
        if isinstance(device_last, torch.Tensor):
            code = device_last.to(device=self.emb_code[0].weight.device, dtype=torch.long).reshape(1)
            return input_ids, self.emb_code[0](code), {}
        if self._k_step_frames and input_ids.device.type == "npu" and isinstance(state, dict):
            # Host codec feedback can use a row of the embedding without a gather.
            last_code = state.get("last_code")
            weight = self.emb_code[0].weight
            if isinstance(last_code, int) and 0 <= last_code < weight.shape[0]:
                return input_ids, weight.narrow(0, last_code, 1), {}
        k_last = state.get("last_code") if isinstance(state, dict) else None
        if isinstance(k_last, int) and k_last >= 0:
            code = torch.tensor(
                [k_last],
                dtype=torch.long,
                device=self.emb_code[0].weight.device,
            )
            # k_last is already the host int this tensor was built from;
            # .item() would only sync it right back.
            code_id = k_last
        else:
            code = input_ids.to(device=self.emb_code[0].weight.device, dtype=torch.long).reshape(-1)[-1:]
            code_id = int(code.item())
        embeds = self.emb_code[0](code)
        if code_id == int(self._codec_eos_id):
            if isinstance(state, dict):
                state["finished"] = True
            elif stored is None:
                self._request_audio_states[request_id] = {"finished": True, "step": 0}
            delta = _EMPTY_CPU_LONG
        else:
            # The runner and connector consume CPU IDs; reuse the scalar
            # already read for EOS instead of copying the same token again.
            delta = torch.tensor([[code_id]], dtype=torch.long, device="cpu")
        return input_ids, embeds, {"codes": {"audio": delta}}

    # ------------------------------------------------------------------
    # Model Runner V2
    # ------------------------------------------------------------------
    #
    # Under MRv2 a decode row's input id is the previous step's sample, which
    # the runner gathers on the device (``last_sampled_tokens``) and embeds
    # into its static input buffer with ``embed_input_ids`` (``emb_code``).
    # That is the whole decode preprocess, so decode rows skip the per-row
    # hook. Codec deltas, EOS detection, frame counts and penalty histories
    # stay on the device and derive directly from runner state.

    @property
    def mrv2_decode_preprocess_is_identity(self) -> bool:
        """K<=1 decode rows need no model-side preprocess.

        With one frame per step the runner's ``embed_input_ids`` already wrote
        the real codec token, and ``preprocess_decode_batch_mrv2`` early-returns
        the inputs unchanged, so the runner can skip decode rows entirely (no
        per-row info build, no batched call). K>1 rows carry K-step placeholder
        codes that must be re-embedded from the previous real codec frame, so
        they are not identity.
        """
        return int(getattr(self, "_k_step_frames", 0) or 0) <= 1

    @property
    def mrv2_preprocess_overwrites_embeds(self) -> bool:
        """K>1 Talker steps overwrite every active embedding row in preprocess/rewrite."""
        return int(getattr(self, "_k_step_frames", 0) or 0) > 1

    @property
    def logits_vocab_size(self) -> int:
        return int(self._num_audio_tokens)

    def prewarm_cuda_host_buffers(
        self,
        device: torch.device,
        *,
        max_rows: int = 32,
        frames: int = 25,
    ) -> None:
        """Pre-allocate Talker pinned staging buffers and UVA stagers at startup."""
        if device.type != "cuda" or torch.version.hip is not None or torch.cuda.is_current_stream_capturing():
            return
        max_r = max(int(max_rows), 32)
        n_frames = max(int(frames), 1)
        i64_stager = getattr(self, "_tts_i64_stager", None)
        if i64_stager is None:
            i64_stager = self._tts_i64_stager = DeviceStager(dtype=torch.int64, slots=128, group=8, capacity=2048)
        for _ in range(i64_stager._slots):
            i64_stager([0], device)
        f32_stager = getattr(self, "_tts_f32_stager", None)
        if f32_stager is None:
            f32_stager = self._tts_f32_stager = DeviceStager(dtype=torch.float32, slots=64, group=8, capacity=256)
        for _ in range(f32_stager._slots):
            f32_stager([0.0], device)
        _cuda_kstep_pinned_buffer(self, n_frames, max_r, dtype=torch.int32)
        ring = getattr(self, "_kstep_prefill_async_ring", None)
        if ring is None:
            ring = self._kstep_prefill_async_ring = [None] * _PREFILL_ASYNC_RING_SLOTS
            self._kstep_prefill_async_cursor = 0
        for i in range(len(ring)):
            buf = ring[i]
            if buf is None or buf.shape[0] < max_r or buf.dtype != torch.int32:
                with torch.inference_mode(False):
                    ring[i] = torch.empty((max_r, 3), dtype=torch.int32, pin_memory=True)
        pending_pinned = getattr(self, "_kstep_pending_pinned", None)
        if pending_pinned is None or pending_pinned.shape[0] < max_r or pending_pinned.dtype != torch.int32:
            with torch.inference_mode(False):
                self._kstep_pending_pinned = torch.empty((max_r, 3), dtype=torch.int32, pin_memory=True)
        projector = getattr(self, "projector_semantic", None)
        first_layer = getattr(projector, "linear1", projector)
        hidden_dim = int(getattr(first_layer, "in_features", 0) or 0)
        if hidden_dim > 0:
            h_ring = getattr(self, "_tts_hidden_pin_ring", None)
            if h_ring is None:
                h_ring = self._tts_hidden_pin_ring = [PinnedHostBuffer() for _ in range(16)]
                self._tts_hidden_pin_cursor = 0
            min_elems = max(128, max_r * 4) * hidden_dim
            # Stage 0 handoff hidden states arrive as float32; prewarm float32
            # across all ring slots so live C=32 prefills avoid cudaHostAlloc.
            for hbuf in h_ring:
                with hbuf.stage((1, hidden_dim), torch.float32, device, min_elements=min_elems):
                    pass
        from .talker_codec_sample import prewarm_scalar_i32_pinned_buffers

        prewarm_scalar_i32_pinned_buffers(device)
        from vllm_omni.model_executor.stage_input_processors.minicpmo_4_5_omni import prewarm_codec_delta_d2h_pin

        prewarm_codec_delta_d2h_pin()

    def _stage_i64(self, values: np.ndarray | Sequence[int], device: torch.device) -> torch.Tensor:
        if device.type == "cuda" and torch.version.hip is None and not torch.cuda.is_current_stream_capturing():
            stager = getattr(self, "_tts_i64_stager", None)
            if stager is None:
                stager = self._tts_i64_stager = DeviceStager(dtype=torch.int64, slots=128, group=8, capacity=2048)
            return stager(values, device)
        return index_to_device(values, device, dtype=torch.long)

    def _stage_f32(self, values: np.ndarray | Sequence[float], device: torch.device) -> torch.Tensor:
        if device.type == "cuda" and torch.version.hip is None and not torch.cuda.is_current_stream_capturing():
            stager = getattr(self, "_tts_f32_stager", None)
            if stager is None:
                stager = self._tts_f32_stager = DeviceStager(dtype=torch.float32, slots=64, group=8, capacity=256)
            return stager(values, device)
        return index_to_device(values, device, dtype=torch.float32)

    def _stage_hidden_rows_h2d(
        self,
        group: list[_TalkerPrefillRow],
        device: torch.device,
        *,
        _reuse_dev_buf: bool = False,
    ) -> torch.Tensor:
        if device.type == "cuda" and torch.version.hip is None and not torch.cuda.is_current_stream_capturing():
            ring = getattr(self, "_tts_hidden_pin_ring", None)
            if ring is None:
                ring = self._tts_hidden_pin_ring = [PinnedHostBuffer() for _ in range(16)]
                self._tts_hidden_pin_cursor = 0
            cursor = getattr(self, "_tts_hidden_pin_cursor", 0)
            total_rows = sum(int(row.hidden_states.shape[0]) for row in group)
            hidden_dim = int(group[0].hidden_states.shape[1])
            dtype = group[0].hidden_states.dtype
            needed = total_rows * hidden_dim
            min_elements = max(needed, 128 * hidden_dim)
            n_ring = len(ring)
            chosen = -1
            for off in range(n_ring):
                cand = (cursor + off) % n_ring
                cbuf = ring[cand]
                hbuf = cbuf._host
                done = cbuf._done
                if (
                    hbuf is not None
                    and hbuf.dtype == dtype
                    and hbuf.numel() >= needed
                    and (done is None or done.query())
                ):
                    chosen = cand
                    break
            if chosen < 0:
                chosen = cursor
                for off in range(n_ring):
                    cand = (cursor + off) % n_ring
                    done = ring[cand]._done
                    if done is None or done.query():
                        chosen = cand
                        break
            host_buf = ring[chosen]
            self._tts_hidden_pin_cursor = (chosen + 1) % n_ring
            with host_buf.stage((total_rows, hidden_dim), dtype, device, min_elements=min_elements) as staged_host:
                offset = 0
                for row in group:
                    n_rows = int(row.hidden_states.shape[0])
                    staged_host[offset : offset + n_rows].copy_(row.hidden_states)
                    offset += n_rows
                if _reuse_dev_buf:
                    dev_cache = getattr(self, "_tts_hidden_dev_bufs", None)
                    if dev_cache is None:
                        dev_cache = self._tts_hidden_dev_bufs = {}
                    buf_key = (device, dtype, hidden_dim)
                    dev_buf = dev_cache.get(buf_key)
                    if dev_buf is None or int(dev_buf.shape[0]) < total_rows:
                        with torch.inference_mode(False):
                            dev_buf = torch.empty((max(total_rows, 128), hidden_dim), dtype=dtype, device=device)
                        dev_cache[buf_key] = dev_buf
                    staged_dev = dev_buf[:total_rows]
                else:
                    staged_dev = torch.empty((total_rows, hidden_dim), dtype=dtype, device=device)
                staged_dev.copy_(staged_host, non_blocking=True)
            return staged_dev
        packed = torch.cat([row.hidden_states for row in group])
        return to_device_nonblocking(packed, device)

    def preprocess_prefill_rows_mrv2(
        self,
        *,
        entries: list[tuple[int, int, dict[str, Any]]],
        input_ids: torch.Tensor,
        input_embeds: torch.Tensor,
    ) -> list[dict[str, Any] | None]:
        """Batch MRv2 handoff copies and text gathers, leaving unsupported rows untouched.

        Keep projection and normalization at their original per-request shapes.
        Changing the reduction kernels can change both FP32 and BF16 conditions.
        A None result leaves the row for the runner's ordinary preprocess call.
        """
        results: list[dict[str, Any] | None] = [None] * len(entries)
        if len(entries) < 2 or not self._can_slice_emb_text_weight():
            return results
        weight = self.emb_text.weight
        device = weight.device
        if (
            input_embeds.device != device
            or input_embeds.dtype != weight.dtype
            or input_embeds.ndim != 2
            or input_embeds.shape[1] != weight.shape[1]
        ):
            return results

        projector = self.projector_semantic
        first_layer = projector.linear1 if isinstance(projector, _MiniCPMTTSProjector) else projector
        hidden_width = getattr(first_layer, "in_features", None)
        rows: dict[int, _TalkerPrefillRow] = {}
        text_groups: dict[torch.device, list[_TalkerPrefillRow]] = {}
        host_groups: dict[torch.dtype, list[_TalkerPrefillRow]] = {}
        for idx, (start, span, info) in enumerate(entries):
            if (
                span <= 0
                or start < 0
                or start + span > min(input_ids.shape[0], input_embeds.shape[0])
                or isinstance(info.get("minicpmo_live"), Mapping)
                or (not info.get("_omni_is_prefill") and isinstance(info.get("audio_state"), dict))
            ):
                continue
            try:
                row = _TalkerPrefillRow.from_info(info)
            except (TypeError, ValueError, RuntimeError, OverflowError, msgspec.DecodeError):
                # Preserve the serial validator and its request-specific diagnostic.
                continue
            tokens, hidden = row.token_ids, row.hidden_states
            meta = info.get("meta")
            flush = info.get("native_duplex") and isinstance(meta, Mapping) and meta.get(SPEECH_FLUSH_KEY)
            if not flush and tokens.numel() and hidden.numel():
                if (
                    hidden.ndim != 2
                    or hidden.shape[1] != hidden_width
                    or tokens.numel() not in (1, hidden.shape[0])
                    or tokens.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)
                    or tokens.layout != torch.strided
                    or hidden.layout != torch.strided
                    or (tokens.device.type != "cpu" and tokens.device != device)
                    or (hidden.device.type != "cpu" and hidden.device != device)
                ):
                    continue
                row.token_ids = tokens.reshape(-1).long()
                if tokens.device.type == "cpu" and any(i < 0 or i >= weight.shape[0] for i in row.token_ids.tolist()):
                    continue
                text_groups.setdefault(tokens.device, []).append(row)
                if device.type != "cpu" and hidden.device.type == "cpu" and hidden.is_contiguous():
                    host_groups.setdefault(hidden.dtype, []).append(row)
            rows[idx] = row

        if len(rows) < 2:
            return results

        _flush_cuda_kstep_host_pending_for_requests(self, (_request_id(entries[idx][2]) for idx in rows))
        for src_dev, group in text_groups.items():
            ids = torch.cat([row.token_ids for row in group])
            if (
                src_dev.type == "cpu"
                and device.type == "cuda"
                and torch.version.hip is None
                and not torch.cuda.is_current_stream_capturing()
            ):
                ids_dev = self._stage_i64(ids.numpy(), device)
            else:
                ids_dev = to_device_nonblocking(ids, device)
            text = self.emb_text(ids_dev)
            sizes = [row.token_ids.numel() for row in group]
            for row, part in zip(group, text.split(sizes), strict=True):
                row.text_embeds = part

        # A custom builder may inspect the original handoff dtype. Projector
        # hooks may reuse output storage, so consume their results row by row.
        batch_condition = (
            getattr(self._build_condition_embeddings, "__func__", None)
            is MiniCPMO45OmniTTSForConditionalGeneration._default_build_condition_embeddings
            and type(projector) is _MiniCPMTTSProjector
            and not any(
                module._forward_hooks or module._forward_pre_hooks or "forward" in vars(module)
                for module in projector.modules()
            )
        )
        for group in host_groups.values():
            staged = self._stage_hidden_rows_h2d(group, device, _reuse_dev_buf=True)
            if batch_condition:
                staged = staged.to(dtype=weight.dtype)
            sizes = [row.hidden_states.shape[0] for row in group]
            for row, part in zip(group, staged.split(sizes), strict=True):
                row.hidden_states = part

        if batch_condition:
            # Only nonempty, non-flush rows have a text gather. Keep the GEMM
            # and reduction shapes unchanged, including under autocast.
            cond_entries = [
                (idx, row)
                for idx, row in rows.items()
                if row.text_embeds is not None and row.hidden_states.device == device
            ]
            if len(cond_entries) >= 2:
                text_parts = []
                proj_parts = []
                for _, row in cond_entries:
                    assert row.text_embeds is not None
                    h_in = row.hidden_states
                    if h_in.dtype != weight.dtype:
                        h_in = h_in.to(dtype=weight.dtype)
                    part = projector(h_in)
                    if self._normalize:
                        part = F.normalize(part, p=2, dim=-1)
                    proj_parts.append(part)
                    text_parts.append(row.text_embeds.expand(part.shape[0], -1))
                cond_all = torch.cat(text_parts) + torch.cat(proj_parts)
                sizes = [part.shape[0] for part in proj_parts]
                for (_, row), part in zip(cond_entries, cond_all.split(sizes), strict=True):
                    row.condition_embeds = part
                # Coalesce per-row boundary appends (<audio_bos> / <text_eos><audio_bos>)
                # into a single GPU cat across the batch (strict 0-ULP identity).
                if 0 <= self._tts_bos_id < weight.shape[0] and 0 <= self._text_eos_id < weight.shape[0]:
                    bos_row = weight.narrow(0, self._tts_bos_id, 1)
                    eos_row = weight.narrow(0, self._text_eos_id, 1)
                    bound_parts: list[torch.Tensor] = []
                    bound_sizes: list[int] = []
                    for idx, row in cond_entries:
                        c = row.condition_embeds
                        assert c is not None
                        info = entries[idx][2]
                        native_duplex = bool(info.get("native_duplex", False))
                        meta = info.get("meta")
                        unit_aligned = native_duplex and isinstance(meta, Mapping) and bool(meta.get("unit_aligned"))
                        drain_kind = _turn_end_drain_kind(native_duplex, meta if isinstance(meta, Mapping) else None)
                        close_text = (unit_aligned and bool(meta.get("turn_end"))) or drain_kind == _DRAIN_UNTIL_SILENT
                        if native_duplex and not close_text:
                            bound_parts.append(c)
                            bound_parts.append(bos_row)
                            bound_sizes.append(int(c.shape[0]) + 1)
                        else:
                            bound_parts.append(c)
                            bound_parts.append(eos_row)
                            bound_parts.append(bos_row)
                            bound_sizes.append(int(c.shape[0]) + 2)
                    bound_all = torch.cat(bound_parts, dim=0)
                    for (_, row), full_c in zip(cond_entries, bound_all.split(bound_sizes), strict=True):
                        row.full_condition_embeds = full_c

        # Coalesce H2D staging + emb_code[0] lookup + recompute concat across
        # streaming-recompute continuation rows (0-ULP independent per token).
        deferred_ids = getattr(self, "_deferred_cleanup_ids", ())
        if deferred_ids and any(_request_key(entries[idx][2], 0) in deferred_ids for idx in rows):
            self._flush_deferred_cleanup()
        cond_states = self._request_condition_states
        codec_histories = getattr(self, "_request_codec_history", {})
        code_device = self.emb_code[0].weight.device
        req_key_counts: dict[str, int] = {}
        for idx in rows:
            rk = _request_key(entries[idx][2], 0)
            req_key_counts[rk] = req_key_counts.get(rk, 0) + 1
        recompute_batch: list[tuple[_TalkerPrefillRow, tuple[int, ...], torch.Tensor, bool]] = []
        for idx, row in rows.items():
            info = entries[idx][2]
            if not info.get("native_duplex"):
                continue
            meta = info.get("meta")
            if not isinstance(meta, Mapping) or meta.get("streaming_prompt_recompute") is not True:
                continue
            if meta.get("turn_start"):
                continue
            condition_seq = meta.get("streaming_condition_seq")
            if not isinstance(condition_seq, int) or isinstance(condition_seq, bool):
                continue
            req_key = _request_key(info, 0)
            state = cond_states.get(req_key)
            if not isinstance(state, dict) or state.get("condition_seq") != condition_seq - 1:
                continue
            prev_cond = state.get("condition")
            if not isinstance(prev_cond, torch.Tensor):
                continue
            ids = info.get("ids")
            prev_codes = ids.get("streaming_prompt_previous_codes") if isinstance(ids, Mapping) else None
            if not isinstance(prev_codes, (torch.Tensor, list, tuple)):
                continue
            count = prev_codes.numel() if isinstance(prev_codes, torch.Tensor) else len(prev_codes)
            if count <= 0 or count >= _DUPLEX_TURN_END_CODEC_TOKENS:
                continue
            if self._k_step_frames > 0:
                hist = codec_histories.get(req_key)
                if hist is None or len(hist) < count:
                    continue
                prev_codes = hist[-count:]
            if isinstance(prev_codes, torch.Tensor):
                if prev_codes.device.type != "cpu":
                    continue
                host_codes = tuple(prev_codes.to(dtype=torch.long).reshape(-1).tolist())
            else:
                host_codes = tuple(int(c) for c in prev_codes)
            if any(c < 0 or c >= self._codec_eos_id for c in host_codes):
                continue
            recompute_batch.append((row, host_codes, prev_cond, req_key_counts.get(req_key, 0) == 1))
        if len(recompute_batch) >= 2:
            flat_codes: list[int] = []
            sizes: list[int] = []
            for _, host_codes, _, _ in recompute_batch:
                flat_codes.extend(host_codes)
                sizes.append(len(host_codes))
            if (
                code_device.type == "cuda"
                and torch.version.hip is None
                and not torch.cuda.is_current_stream_capturing()
            ):
                all_ids = self._stage_i64(flat_codes, code_device)
            else:
                all_ids = index_to_device(flat_codes, code_device)
            all_embeds = self.emb_code[0](all_ids)
            coalesced_recomp: list[tuple[_TalkerPrefillRow, list[torch.Tensor], int]] = []
            for (row, host_codes, prev_cond, unique_req), id_part, emb_part in zip(
                recompute_batch, all_ids.split(sizes), all_embeds.split(sizes), strict=True
            ):
                row.recompute_host_codes = host_codes
                row.recompute_code_ids = id_part
                row.recompute_code_embeds = emb_part
                full_c = row.full_condition_embeds
                if (
                    unique_req
                    and full_c is not None
                    and prev_cond.device == full_c.device
                    and prev_cond.dtype == full_c.dtype
                    and (
                        emb_part.shape[0] == 0 or (emb_part.device == full_c.device and emb_part.dtype == full_c.dtype)
                    )
                ):
                    row_parts = [prev_cond, emb_part, full_c] if emb_part.shape[0] else [prev_cond, full_c]
                    row_len = sum(int(p.shape[0]) for p in row_parts)
                    coalesced_recomp.append((row, row_parts, row_len))
            if len(coalesced_recomp) >= 2:
                recomp_flat: list[torch.Tensor] = []
                recomp_sizes: list[int] = []
                for _, row_parts, row_len in coalesced_recomp:
                    recomp_flat.extend(row_parts)
                    recomp_sizes.append(row_len)
                # A split view keeps the whole coalesced buffer alive through
                # active_embeddings. Fall back to the ordinary per-row cat when
                # that shared storage would exceed the 4 MiB retention cap.
                total_bytes = sum(recomp_sizes) * int(recomp_flat[0].shape[1]) * recomp_flat[0].element_size()
                if total_bytes <= 4 * 1024 * 1024:
                    recomp_all = torch.cat(recomp_flat, dim=0)
                    for (row, _, _), full_part in zip(coalesced_recomp, recomp_all.split(recomp_sizes), strict=True):
                        row.recompute_full_embeds = full_part

        can_cat = not torch.is_grad_enabled() and not input_embeds.requires_grad and input_embeds.is_contiguous()
        parts: list[torch.Tensor] = []
        run_start = run_end = 0

        def write_run() -> None:
            if len(parts) == 1:
                input_embeds[run_start:run_end].copy_(parts[0])
            elif parts:
                torch.cat(parts, dim=0, out=input_embeds[run_start:run_end])
            parts.clear()

        for idx, row in rows.items():
            start, span, info = entries[idx]
            _, embeds, updates = self._preprocess_row(input_ids[start : start + span], info, row)
            results[idx] = updates
            exact = can_cat and not embeds.requires_grad and embeds.dtype == weight.dtype and embeds.device == device
            if parts and (start != run_end or not exact):
                write_run()
            if not exact:
                input_embeds[start : start + span].copy_(embeds)
                continue
            if not parts:
                run_start = start
            parts.append(embeds)
            run_end = start + span
        write_run()
        return results

    def preprocess_decode_batch_mrv2(
        self,
        *,
        input_ids: torch.Tensor,
        input_embeds: torch.Tensor,
        req_infos: list[dict[str, Any]],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[dict[str, Any]]]:
        """Re-embed K-step placeholder rows with the previous real codec frame."""
        num_rows = len(req_infos)
        empty = input_embeds.new_empty((num_rows, 0))
        updates: list[dict[str, Any]] = [{} for _ in range(num_rows)]
        if int(getattr(self, "_k_step_frames", 0) or 0) <= 1:
            # Single-frame MRv2: the runner already embedded last_sampled_tokens.
            return input_ids, input_embeds, empty, empty, updates

        weight = self.emb_code[0].weight
        empty_codes = _EMPTY_CPU_LONG
        request_states = self._request_audio_states
        scalar_rows: list[tuple[int, int]] = []
        device_rows: list[tuple[int, torch.Tensor]] = []
        for row, info in enumerate(req_infos):
            state = info.get("audio_state")
            stored = request_states.get(_request_key(info, row))
            if isinstance(stored, dict):
                state = stored
            if not isinstance(state, dict) or state.get("finished"):
                updates[row] = {"codes": {"audio": empty_codes}}
                continue
            device_last = state.get("_kstep_last_code")
            if isinstance(device_last, torch.Tensor):
                device_rows.append((row, device_last.reshape(1)))
            else:
                last = state.get("last_code")
                if isinstance(last, int) and last >= 0:
                    scalar_rows.append((row, last))
            updates[row] = {"codes": {"audio": empty_codes}}
        all_device_rows = (
            not scalar_rows
            and len(device_rows) == num_rows
            and num_rows > 0
            and int(input_ids.numel()) == num_rows
            and all(r == i for i, (r, _) in enumerate(device_rows))
        )
        if all_device_rows:
            if num_rows == 1:
                codes = device_rows[0][1].to(device=weight.device, dtype=torch.long)
            else:
                codes = torch.cat(
                    [t.to(device=weight.device, dtype=torch.long) for _, t in device_rows],
                    dim=0,
                )
        else:
            codes = input_ids.reshape(-1).to(device=weight.device, dtype=torch.long).clone()
            if device_rows:
                if len(device_rows) == 1:
                    row0, t0 = device_rows[0]
                    codes[row0 : row0 + 1].copy_(t0)
                else:
                    stacked_dev = torch.cat(
                        [t.to(device=codes.device, dtype=codes.dtype) for _, t in device_rows], dim=0
                    )
                    codes.index_copy_(0, self._stage_i64([r for r, _ in device_rows], codes.device), stacked_dev)
            if scalar_rows:
                n_sc = len(scalar_rows)
                packed_sc = self._stage_i64(
                    [row for row, _ in scalar_rows] + [code for _, code in scalar_rows],
                    weight.device,
                )
                codes.index_copy_(0, packed_sc[:n_sc], packed_sc[n_sc:])
        embeds = self.emb_code[0](codes)
        return input_ids, embeds, empty, empty, updates

    def write_kstep_frame_embeddings(
        self,
        inputs_embeds: torch.Tensor,
        spans: list[tuple[int, int]],
        infos: list[dict[str, Any]],
        frame: int,
    ) -> bool:
        if inputs_embeds.device.type != "npu" or len(spans) < 2 or len(spans) != len(infos):
            return False
        width = int(spans[0][1]) - int(spans[0][0])
        first = int(spans[0][0]) + frame
        if width <= frame or first < 0 or first + (len(spans) - 1) * width >= inputs_embeds.shape[0]:
            return False
        sampled_ids = []
        for row, ((start, end), info) in enumerate(zip(spans, infos)):
            if int(start) + frame != first + row * width or int(end) - int(start) != width:
                return False
            if not isinstance(info, dict) or info.get("_omni_is_prefill", False):
                return False
            state = self._request_audio_states.get(_request_key(info, row))
            if not isinstance(state, dict) or state.get("finished") or "_gpu_slot" in state:
                return False
            code = state.get("_kstep_last_code")
            if not isinstance(code, torch.Tensor) or code.device != inputs_embeds.device or code.numel() != 1:
                return False
            sampled_ids.append(code.reshape(1))
        last = first + (len(spans) - 1) * width
        inputs_embeds[first : last + 1 : width].copy_(self.emb_code[0](torch.cat(sampled_ids)))
        return True

    def mrv2_custom_sampler(self, sampler: Any) -> tuple[Any, Any]:
        talker_sampler = _install_mrv2_talker_sampler(sampler, self)
        spec_config = getattr(self.vllm_config, "speculative_config", None)
        if spec_config is None:
            return talker_sampler, None
        if self._mrv2_turn_drafts():
            return talker_sampler, MiniCPMO45TalkerRejectionSampler(sampler, spec_config, self)
        if self._k_step_frames > 0:
            if self._mrv2_duplex_session() or current_omni_platform.is_cuda() or current_omni_platform.is_npu():
                return talker_sampler, None
            raise NotImplementedError(
                "MiniCPM-o 4.5 Talker K-step frames in turn sessions require CUDA or Ascend; "
                "remove the stage-1 speculative_config on this platform"
            )
        # Any other stage-1 draft method would verify draft rows without the
        # Talker's codec-window penalty and forced EOS: fail closed.
        raise NotImplementedError(
            "MiniCPM-o 4.5 Talker verifies draft codes in "
            "turn sessions only; remove the stage-1 speculative_config for "
            "duplex sessions without the K-step frame loop"
        )

    def _mrv2_duplex_session(self) -> bool:
        return getattr(self.vllm_config.model_config, "session_mode", "turn") == "duplex"

    def _mrv2_turn_drafts(self) -> bool:
        """Whether this Talker can verify draft codes: turn sessions without the K-step loop.

        ``session_mode`` is the stage model config's (set from the deploy for
        every stage), the same field the MiniCPM-o model picks its duplex path
        from.
        """
        return not self._mrv2_duplex_session() and self._k_step_frames == 0

    def get_language_model(self) -> Any:
        """The Talker's codec table, where drafter loading looks for a target's embedding.

        No head is exposed, so a drafter never shares ``head_code`` (a plain
        Linear, not a ParallelLMHead). The stage config reports a text
        vocabulary, so vLLM does not share the table with a codec drafter
        either; such a draft checkpoint ships its own embedding and head.
        """
        return SimpleNamespace(model=SimpleNamespace(embed_tokens=self.emb_code[0]))

    def get_eagle3_default_aux_hidden_state_layers(self) -> tuple[int, ...]:
        """A Talker drafter is trained on specific layers, so its config has to name them."""
        raise ValueError(
            "MiniCPM-o 4.5 Talker has no default drafter layers; the draft config must name its target "
            "layers (e.g. target_layer_ids or dspark_target_layer_ids)"
        )

    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        # Draft codes are verified per row for turn sessions only; the native
        # duplex chunk budget and turn-end drain advance one code per step.
        if not self._mrv2_turn_drafts():
            raise NotImplementedError(
                "MiniCPM-o 4.5 Talker drafters that read its hidden layers (DSpark) need "
                "turn sessions with the native Talker runner"
            )
        self.tts_model._set_aux_hidden_state_layers(layers)

    def make_omni_output_mrv2(
        self,
        model_outputs: torch.Tensor | OmniOutput,
        *,
        input_batch: Any,
        req_states: Any,
        model_intermediate_buffer: list[dict[str, Any]],
    ) -> OmniOutput:
        """Device-side ``make_omni_output`` for Model Runner V2.

        Emits every token row's input id as ``codes.audio`` plus
        ``meta.codec_frame_valid``: true only for a decode row whose input is a
        codec id of a request that has not ended. That id is the code handed
        to Code2Wav on this step; the stage payload builder drops the other
        rows on the host, after the asynchronous output copy. Rows the model
        terminates this step (empty condition, codec EOS already sampled, the
        offline length cap, or a turn-end condition that has gone quiet) are
        recorded for the sampler.
        """
        if isinstance(model_outputs, OmniOutput):
            return model_outputs
        hidden = model_outputs
        num_reqs = int(input_batch.num_reqs)
        if len(model_intermediate_buffer) < num_reqs:
            missing = num_reqs - len(model_intermediate_buffer)
            model_intermediate_buffer = [*model_intermediate_buffer, *({} for _ in range(missing))]
        prefill_rows = (
            np.flatnonzero(input_batch.is_prefilling_np[:num_reqs]).tolist() if input_batch.has_prefill else []
        )
        if num_reqs and len(prefill_rows) == num_reqs:
            _flush_cuda_kstep_host_pending_for_requests(
                self, (_request_id(model_intermediate_buffer[row]) for row in prefill_rows)
            )
        else:
            _flush_cuda_kstep_host_pending(self)
        empty_speech = self._mrv2_empty_speech
        if empty_speech is None:
            raise RuntimeError("MiniCPM-o Talker MRv2 output requires its MRv2 sampler (mrv2_custom_sampler)")
        device = hidden.device
        if input_batch.has_prefill:
            # Prefill rows only: record whether the Thinker handed over an
            # empty condition (preprocess marks such a request finished).
            slots: list[int] = []
            flags: list[bool] = []
            histories: list[list[int]] = []
            for row in prefill_rows:
                info = model_intermediate_buffer[row]
                state = info.get("audio_state") if isinstance(info, dict) else None
                flags.append(bool(state.get("finished")) if isinstance(state, dict) else False)
                histories.append(list(state.get("recent_codes", [])) if isinstance(state, dict) else [])
                slots.append(int(input_batch.idx_mapping_np[row]))
            if slots:
                penalties = getattr(self, "_mrv2_penalty_state", None)
                if penalties is not None:
                    penalties.set_history_prefix(slots, histories)
                empty_speech.index_copy_(
                    0,
                    index_to_device(slots, device),
                    index_to_device(flags, device, dtype=torch.bool),
                )
        num_tokens = int(hidden.shape[0])
        token_ids = input_batch.input_ids[:num_tokens]
        # One entry per logits row. A request verifying k draft codes has k + 1
        # rows; the runner hands the next stage only the rows it accepts.
        last_rows = input_batch.logits_indices.long()
        num_rows = int(last_rows.shape[0])
        slot_ids = input_batch.expanded_idx_mapping[:num_rows].long()
        prompt_len = req_states.prompt_len.gpu.index_select(0, slot_ids).long()
        # Codes emitted up to and including this row's input.
        step = input_batch.positions.index_select(0, last_rows).long() + 1 - prompt_len
        last_ids = token_ids.index_select(0, last_rows)
        empty = empty_speech.index_select(0, slot_ids)
        decode = step > 0
        eos_input = decode & (last_ids == int(self._codec_eos_id))
        if num_rows != num_reqs:
            # A request's codes end at its first EOS input, drafts included.
            eos_seen = eos_input.long().cumsum(0)
            local_pos = input_batch.expanded_local_pos[:num_rows].long()
            first_row = torch.arange(num_rows, device=device) - local_pos
            eos_before = torch.where(first_row > 0, eos_seen.index_select(0, (first_row - 1).clamp_min(0)), 0)
            eos_input = eos_seen > eos_before
        valid = decode & ~eos_input & ~empty
        # MiniCPMTTS.generate's max_new_token, clamped to the Talker context
        # (see ``preprocess``); the sample after the last allowed code is EOS.
        # For native duplex chunks, limit is _DUPLEX_CODEC_FRAMES_PER_CHUNK (25),
        # unless turn-end drain is active.
        native_duplex_batch = any(
            isinstance(info, dict) and info.get("native_duplex") is True for info in model_intermediate_buffer
        )
        live_batch = any(
            isinstance(info, dict) and isinstance(info.get("minicpmo_live"), Mapping)
            for info in model_intermediate_buffer
        )
        remaining = int(self._tts_config.max_position_embeddings) - prompt_len
        if not native_duplex_batch and not live_batch:
            limit = torch.clamp(remaining, min=1, max=_OFFLINE_CODEC_MAX_NEW_TOKENS) - 1
            self._mrv2_forced_eos = empty | eos_input | (step >= limit)
            self._mrv2_masked_eos = None
        else:
            if num_rows != num_reqs:
                raise NotImplementedError("MiniCPM-o duplex/Live Talker does not verify draft codes")
            limits, minimums, drains = [], [], []
            for i in range(num_reqs):
                info = model_intermediate_buffer[i]
                info_dict = info if isinstance(info, dict) else {}
                live = info_dict.get("minicpmo_live")
                if isinstance(live, Mapping):
                    limits.append(int(live["codec_max"]) - 1)
                    minimums.append(int(live["codec_min"]))
                    drains.append(_DRAIN_NONE)
                elif info_dict.get("native_duplex") is True:
                    meta = info_dict.get("meta") if isinstance(info_dict.get("meta"), dict) else {}
                    max_tok, min_tok = _native_duplex_chunk_budget(meta)
                    limits.append(max_tok - 1)
                    minimums.append(min_tok)
                    drains.append(_turn_end_drain_kind(True, meta))
                else:
                    limits.append(_OFFLINE_CODEC_MAX_NEW_TOKENS - 1)
                    minimums.append(0)
                    drains.append(_DRAIN_NONE)
            stage_i64 = getattr(self, "_stage_i64", None)
            if (
                stage_i64 is not None
                and device.type == "cuda"
                and torch.version.hip is None
                and not torch.cuda.is_current_stream_capturing()
            ):
                packed_b = stage_i64(limits + drains + minimums, device)
                device_limits = packed_b[:num_reqs]
                drain = packed_b[num_reqs : 2 * num_reqs]
                device_minimums = packed_b[2 * num_reqs :]
            else:
                device_limits = index_to_device(limits, device, dtype=torch.long)
                drain = index_to_device(drains, device, dtype=torch.long)
                device_minimums = index_to_device(minimums, device, dtype=torch.long)
            limit = torch.minimum(torch.clamp(remaining - 1, min=0), device_limits)
            forced = empty | eos_input | (step >= limit)
            masked = (step < device_minimums) | (
                (drain == _DRAIN_BOUNDARY_MASK)
                & (step >= _DUPLEX_CODEC_FRAMES_PER_CHUNK)
                & (step % _DUPLEX_CODEC_FRAMES_PER_CHUNK < _DUPLEX_TURN_END_BOUNDARY_MASK_STEPS)
            )
            # Every step of a condition drained until silent, its prefill
            # included, has that row in the batch, so the runs only need
            # updating when one is present.
            if _DRAIN_UNTIL_SILENT in drains:
                prefilling = (
                    index_to_device(input_batch.is_prefilling_np[:num_reqs].tolist(), device, dtype=torch.bool)
                    if input_batch.has_prefill
                    else None
                )
                silent_run, quiet_run = self._mrv2_trailing_code_runs(
                    slot_ids,
                    last_ids,
                    valid,
                    prefilling,
                    token_ids=req_states.all_token_ids.gpu,
                    seq_lens=input_batch.seq_lens[:num_reqs].long(),
                    prompt_len=prompt_len,
                )
                until_silent = drain == _DRAIN_UNTIL_SILENT
                forced = forced | (until_silent & (quiet_run >= _TURN_END_QUIET_STOP_FRAMES))
                masked = masked | (until_silent & (silent_run < _TURN_END_SILENT_FRAMES))
            self._mrv2_forced_eos = forced
            self._mrv2_masked_eos = ~forced & masked
        frame_valid = torch.zeros(num_tokens, dtype=torch.bool, device=device)
        frame_valid.index_copy_(0, last_rows, valid)
        if not self._mrv2_decode_rows_logged and not input_batch.has_prefill:
            self._mrv2_decode_rows_logged = True
            logger.info("MiniCPM-o Talker: MRv2 device-side codec output active (no host read of sampled ids)")

        meta_outputs: dict[str, Any] = {
            "codec_frame_valid": frame_valid,
            **self._live_output_meta(model_intermediate_buffer),
        }
        if native_duplex_batch:
            meta_outputs.update(_native_duplex_output_metadata(model_intermediate_buffer))
            meta_outputs["native_duplex_segment_text"] = meta_outputs["llm_output_text_utf8"]

        return OmniOutput(
            text_hidden_states=hidden,
            multimodal_outputs={
                "codes": {"audio": token_ids.to(dtype=torch.long, copy=True).reshape(num_tokens, 1)},
                "meta": meta_outputs,
            },
        )

    def _codec_classes(self, device: torch.device | str) -> torch.Tensor:
        """Per codec id, plus the codec-history padding id: ``_CODEC_CLASS_*`` bits.

        Built once with a pinned non-blocking upload, so it never waits on the device.
        """
        table: torch.Tensor | None = getattr(self, "_codec_class_table", None)
        if table is None:
            # The codec-history padding id is ``num_audio_tokens`` (CodecState's vocab_size).
            size = max(int(getattr(self, "_num_audio_tokens", 0)), *self.silent_codec_ids, *self.quiet_codec_ids) + 1
            classes = [0] * size
            for code in self.silent_codec_ids:
                classes[code] |= _CODEC_CLASS_SILENT
            for code in self.quiet_codec_ids:
                classes[code] |= _CODEC_CLASS_QUIET
            table = self._codec_class_table = index_to_device(classes, device, dtype=torch.int8)
        return table

    def _mrv2_trailing_code_runs(
        self,
        slot_ids: torch.Tensor,
        last_ids: torch.Tensor,
        valid: torch.Tensor,
        prefilling: torch.Tensor | None,
        *,
        token_ids: torch.Tensor | None = None,
        seq_lens: torch.Tensor | None = None,
        prompt_len: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Silent and quiet codes in a row, per row, ending with this step's input code.

        A decode row extends its slot's runs with its input code; a row without a
        forwarded code this step (EOS, empty condition) resets them. A prefill row
        either starts a condition (no codes yet) or recomputes one after
        preemption, so its runs are rebuilt from the request's token history
        (``token_ids``: ``req_states.all_token_ids``): the condition's codes before
        position ``seq_lens``. Runs are rebuilt up to the quiet-stop length, which
        is all the stop rule reads.
        """
        assert self._mrv2_code_runs is not None
        table = self._codec_classes(last_ids.device)
        hits = self._codec_class_hits(table, last_ids) & valid[:, None]
        runs = self._mrv2_code_runs.index_select(0, slot_ids)
        runs = torch.where(hits, runs + 1, torch.zeros_like(runs))
        if prefilling is not None:
            assert token_ids is not None and seq_lens is not None and prompt_len is not None
            span = _TURN_END_QUIET_STOP_FRAMES
            positions = seq_lens[:, None] - span + torch.arange(span, device=slot_ids.device)
            history = token_ids[slot_ids[:, None], positions.clamp(min=0)]
            history_hits = self._codec_class_hits(table, history) & (positions >= prompt_len[:, None])[..., None]
            rebuilt = history_hits.flip(1).long().cumprod(1).sum(1)
            runs = torch.where(prefilling[:, None], rebuilt, runs)
        self._mrv2_code_runs.index_copy_(0, slot_ids, runs)
        return runs[:, 0], runs[:, 1]

    @staticmethod
    def _codec_class_hits(table: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        """``[..., 2]`` flags (silent, quiet) per codec id; out-of-table ids map to the last entry."""
        classes = table.index_select(0, ids.long().clamp(0, table.shape[0] - 1).flatten()).view(ids.shape).long()
        return torch.stack([(classes & _CODEC_CLASS_SILENT) != 0, (classes & _CODEC_CLASS_QUIET) != 0], dim=-1)

    def take_mrv2_forced_eos(self, input_batch: Any, req_states: Any, num_rows: int) -> torch.Tensor | None:
        """This step's forced-EOS rows, once; ``None`` outside a model step (warmup)."""
        forced, self._mrv2_forced_eos = self._mrv2_forced_eos, None
        if forced is None or int(forced.shape[0]) != int(num_rows):
            return None
        return forced

    def warmup_kstep_sampling_kernels(
        self,
        device: torch.device,
        *,
        dtype: torch.dtype,
        frames: int,
        max_rows: int = 16,
        vocab_size: int | None = None,
    ) -> None:
        """Compile the K-step codec sampling kernels before the first request.

        ``prepare_cuda_kstep`` allocates its workspace and compiles the codec
        prelude on first use, i.e. inside the first frame of the first request,
        and the seeded exponential fill it relies on compiles on its own first
        use. Both cost 0.3-1.0 s of first-audio latency, so bind one workspace
        per decode width here and warm the fill once.

        The fill specializes on the row width (its ``numel`` argument decides
        torch's grid policy and the Triton divisibility signature), and the
        sampler calls it with the full model vocabulary, not the codec one.
        """
        target = torch.device(device)
        cache = getattr(self, "_cuda_kstep_workspaces", None)
        if cache is None:
            cache = self._cuda_kstep_workspaces = {}
        for rows in range(1, max(1, int(max_rows)) + 1):
            key = (rows, int(frames), target, dtype)
            workspace = cache.get(key)
            if workspace is None:
                workspace = TalkerCudaKStepState.allocate(rows, int(frames), target)
                cache[key] = workspace
            workspace.warmup_native_prelude(self._codec_eos_id, enabled=self._codec_fused_prelude)
        if target.type == "cuda" and torch.version.hip is None:
            from .ops.talker_frame_io import warmup_frame_io

            warmup_frame_io(
                target, dtype, frames, self._hidden_size, self._codec_eos_id, self._codec_fused_prelude, max_rows
            )
            warmup_kstep_controls(target, int(frames))
        # The exponential fill draws on throwaway generators: warming it must not
        # advance the RNG stream a real request depends on. Its state table is
        # packed (3, rows), so an odd row count leaves the offset pointer off the
        # 16-byte boundary Triton specializes on -- warm both parities, and both
        # the two-wide control rows and the full vocabulary.
        widths = {2, int(_CODEC_VOCAB_SIZE)}
        if vocab_size:
            widths.add(int(vocab_size))
        for rows in (1, 2):
            generators = [torch.Generator(device=target) for _ in range(rows)]
            for width in sorted(w for w in widths if w > 0):
                draws = torch.empty((rows, width), dtype=torch.float32, device=target)
                fill_exponential_rows(draws, generators, list(range(rows)))
            steps = torch.empty((frames, rows, _CODEC_VOCAB_SIZE), dtype=torch.float32, device=target)
            fill_exponential_steps(steps, tuple(generators))
            if rows == 1:
                from .ops.codec_nucleus import draw_frame_noise, fused_nucleus_philox_draw

                scores = _truncate_codec_logits(torch.zeros_like(steps[0]), top_k=32, top_p=0.5)
                cursor = torch.zeros((), dtype=torch.long, device=target)
                draw_frame_noise(scores.softmax(-1), steps, cursor)
                if target.type == "cuda" and torch.version.hip is None:
                    rng_state = torch.zeros((2, rows), dtype=torch.int64, device=target)
                    stage_exponential_seeds_offsets(rng_state, tuple(generators), _CODEC_VOCAB_SIZE)
                    fused_nucleus_philox_draw(torch.zeros_like(steps[0]), 25, 0.85, rng_state, cursor=cursor)
                    fused_nucleus_philox_draw(torch.zeros_like(steps[0]), 25, 0.85, rng_state, cursor=None, frame=0)
        # Warm single-row prefill/sampling kernels (prelude, tail, multinomial,
        # text embedding, projector_semantic, F.normalize, head_code) so the
        # first live Talker prefill avoids cold Triton/cuBLAS compilation stalls.
        warmup_fused_prelude(target, enabled=self._codec_fused_prelude)
        warmup_fused_tail(target, enabled=self._codec_fused_tail)
        try:
            if target.type == "cuda":
                with torch.inference_mode():
                    dummy_probs = torch.full((1, int(_CODEC_VOCAB_SIZE)), 1.0 / _CODEC_VOCAB_SIZE, device=target)
                    torch.multinomial(dummy_probs, num_samples=1, generator=torch.Generator(device=target))
                    emb_text = getattr(self, "emb_text", None)
                    projector = getattr(self, "projector_semantic", None)
                    head_code = getattr(self, "head_code", None)
                    if (
                        isinstance(emb_text, nn.Embedding)
                        and emb_text.weight.device == target
                        and emb_text.num_embeddings > 0
                    ):
                        dummy_text = emb_text(torch.zeros((3,), dtype=torch.long, device=target))
                        _ = F.normalize(dummy_text, p=2, dim=-1)
                    if projector is not None:
                        first_lin = projector.linear1 if isinstance(projector, _MiniCPMTTSProjector) else projector
                        in_f = getattr(first_lin, "in_features", None)
                        p_w = getattr(first_lin, "weight", None)
                        if (
                            isinstance(in_f, int)
                            and in_f > 0
                            and isinstance(p_w, torch.Tensor)
                            and p_w.device == target
                        ):
                            proj_out = projector(torch.zeros((3, in_f), dtype=p_w.dtype, device=target))
                            _ = F.normalize(proj_out, p=2, dim=-1)
                    if head_code is not None and len(head_code) > 0:
                        hc0 = head_code[0]
                        hw = getattr(hc0, "weight", None)
                        in_h = getattr(hc0, "in_features", None)
                        if isinstance(in_h, int) and in_h > 0 and isinstance(hw, torch.Tensor) and hw.device == target:
                            _ = hc0(torch.zeros((1, in_h), dtype=hw.dtype, device=target)).float()
        except Exception:
            logger.debug("Optional Stage 1 prefill/sampler kernel warmup skipped", exc_info=True)

    kstep_continue_token_id = CONTINUE_TOKEN_ID

    def kstep_rows_ready(self, request_ids: Sequence[str]) -> bool:
        """Return whether every request has sampled its first codec frame."""
        return all(self._request_audio_states.get(req_id, {}).get("step", 0) > 0 for req_id in request_ids)

    def prepare_kstep_inputs(
        self,
        extra: dict[str, Any],
        *,
        num_reqs: int,
        prefilling: Any,
        seed_ids: torch.Tensor | None,
        ib_ids: torch.Tensor | None,
        logits_idx: torch.Tensor | None,
    ) -> None:
        """Bind the Talker's codec state and sampling metadata to the scheduled rows."""
        spans = extra["request_token_spans"]
        buffers = extra.get("model_intermediate_buffer")
        states = self._request_audio_states
        for info in extra.get("model_intermediate_buffer") or []:
            if isinstance(info, dict) and info.get("req_id") in states:
                info["request_id"] = info["req_id"]
                info["audio_state"] = states[info["req_id"]]
        # Only a confirmed codec can seed the first decode frame.
        extra["request_sample_eligible"] = [True] * num_reqs
        for index, info in enumerate(buffers or []):
            if not isinstance(info, dict) or index >= len(extra["request_sample_eligible"]):
                continue
            if is_warmup_request(str(info.get("req_id") or info.get("request_id", index))):
                extra["request_sample_eligible"][index] = False
                continue
            if prefilling is not None and index < len(prefilling) and bool(prefilling[index]):
                # The single-frame path samples the final prefill frame.
                continue
            state = info.get("audio_state")
            if not isinstance(state, dict):
                state = {}
                info["audio_state"] = state
            if state.get("finished") or int(state.get("step", 0)) > 0:
                continue
            row = int(spans[index][0]) if index < len(spans) else -1
            seeded = None
            handoff = info.get("audio_codes")
            if not isinstance(handoff, dict):
                handoff = info.get("codes")
            candidates = []
            if isinstance(handoff, dict):
                for key in ("accumulated", "current", "audio"):
                    handoff_value = handoff.get(key)
                    if handoff_value is not None:
                        candidates.append(handoff_value)
            elif handoff is not None:
                candidates.append(handoff)
            for handoff_value in candidates:
                if isinstance(handoff_value, torch.Tensor):
                    if handoff_value.numel():
                        candidate = int(handoff_value.reshape(-1)[-1].item())
                    else:
                        continue
                elif isinstance(handoff_value, (list, tuple)) and handoff_value:
                    candidate = int(handoff_value[-1])
                else:
                    continue
                if candidate > 0:
                    seeded = candidate
                    break
            if seeded is None and seed_ids is not None and row >= 0:
                try:
                    tok = seed_ids[row] if getattr(seed_ids, "ndim", 1) == 1 else seed_ids[row, 0]
                    candidate = int(tok.item())
                    if candidate > 0:
                        seeded = candidate
                except (IndexError, RuntimeError, TypeError, ValueError):
                    pass
            if seeded is None:
                # A fresh runtime buffer can lack the model's confirmed codec.
                for request_id in (info.get("request_id"), info.get("req_id"), str(index)):
                    history = self._request_codec_history.get(str(request_id))
                    last_code = history[-1] if history else states.get(str(request_id), {}).get("last_code")
                    if isinstance(last_code, int) and last_code > 0:
                        seeded = last_code
                        break
            if seeded is None:
                extra["request_sample_eligible"][index] = False
                continue
            state["last_code"] = seeded
            state["_kstep_last_code"] = (
                seed_ids.new_tensor([seeded])
                if isinstance(seed_ids, torch.Tensor)
                else torch.tensor([seeded], dtype=torch.long)
            )
            state["step"] = 1
        # The frame loop needs the request's sampling limits and identity.
        active_buffers = extra.get("model_intermediate_buffer") or []
        for info in active_buffers:
            if isinstance(info, dict) and "request_id" not in info and info.get("req_id") is not None:
                info["request_id"] = str(info["req_id"])
        extra["request_sampling_params"] = [
            info.get("sampling_params") if isinstance(info, dict) else None for info in active_buffers
        ]
        # A codec EOS may be in the first (bonus) row of a drafted span.
        # Skip the synchronous GPU scan when every row is either a prefill
        # (prompt ids are never sampled codec ids) or a native_duplex K-step
        # decode past step 0 (runner input_ids only carry 0/1 control tokens,
        # never codec_eos).
        codec_eos = self._codec_eos_id
        has_prefill_flags = prefilling is not None and len(prefilling) >= num_reqs
        all_skip_eos_scan = (
            num_reqs > 0
            and len(active_buffers) >= num_reqs
            and all(
                (has_prefill_flags and bool(prefilling[i]))
                or (
                    self._k_step_frames > 1
                    and isinstance(active_buffers[i], dict)
                    and active_buffers[i].get("native_duplex") is True
                    and isinstance(active_buffers[i].get("audio_state"), dict)
                    and int(active_buffers[i]["audio_state"].get("step", 0)) > 0
                )
                for i in range(num_reqs)
            )
        )
        if (
            codec_eos is not None
            and int(codec_eos) > 0
            and ib_ids is not None
            and logits_idx is not None
            and not all_skip_eos_scan
        ):
            try:
                last_ids = ib_ids.index_select(0, logits_idx[:num_reqs].long())
                bonus_rows = index_to_device([int(span[0]) for span in spans[:num_reqs]], ib_ids.device)
                bonus_ids = ib_ids.index_select(0, bonus_rows)
                eos_rows = (
                    ((last_ids == int(codec_eos)) | (bonus_ids == int(codec_eos)))
                    .nonzero(as_tuple=False)
                    .flatten()
                    .tolist()
                )
            except (RuntimeError, IndexError, AttributeError, TypeError):
                eos_rows = []
            for index in eos_rows:
                if index >= len(active_buffers):
                    continue
                info = active_buffers[index]
                if not isinstance(info, dict):
                    continue
                state = info.get("audio_state")
                if isinstance(state, dict):
                    state["finished"] = True

    def rewrite_kstep_initial_embeds(
        self,
        inputs_embeds: Any,
        extra: dict[str, Any],
        spans: list[tuple[int, int]],
        input_ids: Any = None,
    ) -> None:
        """Condition the first row on the last committed codec; later frames feed back their own codes."""
        infos = extra.get("model_intermediate_buffer") or []
        req_ids_for_flush = [_request_id(info) for info in infos] if infos else None
        _flush_cuda_kstep_host_pending_for_requests(self, req_ids_for_flush)
        if not infos or not spans or inputs_embeds is None:
            return
        embedding = self.emb_code[0]
        emb_rows = embedding.weight.shape[0]
        rows: list[int] = []
        codes: list[int] = []
        row_infos: list[dict[str, Any]] = []
        for index, span in enumerate(spans):
            try:
                start, end = int(span[0]), int(span[1])
            except (TypeError, ValueError, IndexError):
                continue
            if end <= start or index >= len(infos):
                continue
            info = infos[index]
            state = info.get("audio_state") if isinstance(info, dict) else None
            if not isinstance(state, dict):
                continue
            code = None
            # Use the last emitted codec, which can differ from the last packed frame.
            for request_id in (info.get("request_id"), info.get("req_id")):
                history = self._request_codec_history.get(str(request_id))
                if history:
                    code = int(history[-1])
                    break
            # The full-width codes mirror can contain frames the request never emitted.
            if code is None:
                device_last = state.get("_kstep_last_code")
                if isinstance(device_last, torch.Tensor) and device_last.numel():
                    candidate = int(device_last.reshape(-1)[-1].item())
                    if candidate > 0:
                        code = candidate
            if code is None:
                last_code = state.get("last_code")
                if isinstance(last_code, int) and last_code > 0:
                    code = last_code
            if code is None and int(state.get("step", 0)) <= 1:
                # The first decode may still carry the committed prompt-tail codec.
                _ptids = info.get("prompt_token_ids") if isinstance(info, dict) else None
                candidate = 0
                if _ptids:
                    try:
                        candidate = int(_ptids[-1])
                    except (TypeError, ValueError, IndexError):
                        candidate = 0
                if not candidate and input_ids is not None and int(input_ids.numel()) > start:
                    try:
                        candidate = int(input_ids[start].item())
                    except (RuntimeError, IndexError, ValueError):
                        candidate = 0
                if 0 < candidate < emb_rows:
                    code = candidate
            if code is None or code <= 0:
                continue
            rows.append(start)
            codes.append(code)
            row_infos.append(info)
        if not rows:
            return
        can_slice_code = (
            type(embedding) is nn.Embedding
            and embedding.max_norm is None
            and embedding.padding_idx is None
            and "forward" not in vars(embedding)
            and not embedding._forward_hooks
            and not embedding._forward_pre_hooks
            and not nn.modules.module._global_forward_hooks
            and not nn.modules.module._global_forward_pre_hooks
        )
        if len(rows) == 1 and can_slice_code and 0 <= codes[0] < emb_rows:
            row0 = rows[0]
            code0 = codes[0]
            vec = embedding.weight.narrow(0, code0, 1)
            if vec.dtype != inputs_embeds.dtype:
                vec = vec.to(inputs_embeds.dtype)
            inputs_embeds[row0 : row0 + 1].copy_(vec)
            if input_ids is not None:
                input_ids[row0].fill_(code0)
        else:
            tokens_1d = index_to_device(codes, inputs_embeds.device, dtype=torch.long)
            vectors = embedding(tokens_1d.unsqueeze(1)).to(inputs_embeds.dtype).reshape(len(rows), -1)
            row_idx = index_to_device(rows, inputs_embeds.device, dtype=torch.long)
            inputs_embeds.index_copy_(0, row_idx, vectors)
            if input_ids is not None:
                input_ids.index_copy_(0, row_idx, tokens_1d.to(input_ids.dtype))
        for code, info in zip(codes, row_infos, strict=True):
            state = info["audio_state"]
            state["_kstep_last_code"] = code
            state["last_code"] = code

    def flush_cuda_kstep_feedback(self) -> None:
        """Make the latest confirmed codec available to the next forward."""
        _flush_cuda_kstep_host_pending(self)

    def flush_cuda_kstep_feedback_for_requests(self, request_ids: Iterable[str | None] | None) -> None:
        """Flush deferred K-step/prefill feedback only if it overlaps ``request_ids``."""
        _flush_cuda_kstep_host_pending_for_requests(self, request_ids)

    def prepare_cuda_kstep(self, hidden: torch.Tensor, frames: int, **kwargs: Any) -> TalkerCudaKStepState | None:
        """Bind a decode batch outside capture; unsupported sampling uses the native path."""
        infos = kwargs.get("model_intermediate_buffer") or []
        _flush_cuda_kstep_host_pending_for_requests(self, (_request_id(info) for info in infos) if infos else None)
        if getattr(self, "_enforce_eager", False):
            return None
        spans = kwargs.get("request_token_spans") or []
        eligible = kwargs.get("request_sample_eligible", [True] * len(infos))
        backbone = getattr(self, "_native_backbone_graphs", None)
        if backbone is not None:
            backbone.pending = None
            backbone.current = None
            if hidden.is_cuda and infos and len(infos) == len(spans) and all(eligible):
                if all(isinstance(info, dict) and info.get("native_duplex") is True for info in infos):
                    backbone.pending = hidden
        if not infos or len(spans) != len(infos) or not all(eligible):
            return None
        if not all(isinstance(info, dict) for info in infos):
            return None
        native = any(info.get("native_duplex") for info in infos)
        if native:
            enabled = getattr(getattr(self, "config", None), "duplex_talker_nonterminal_graph", None)
            if enabled is None:
                model_config = getattr(getattr(self, "vllm_config", None), "model_config", None)
                enabled = getattr(model_config, "session_mode", None) == "duplex"
            if enabled is not True or not all(info.get("native_duplex") is True for info in infos):
                return None
        if any(int(end) - int(start) != 1 for start, end in spans):
            return None
        params = kwargs.get("request_sampling_params")
        remaining = kwargs.get("request_max_tokens_remaining")
        states = []
        request_ids = []
        native_valid_counts = [] if native else None
        for index, info in enumerate(infos):
            request_id = _request_key(info, index)
            state = self._request_audio_states.get(request_id)
            if not isinstance(state, dict):
                state = dict(info.get("audio_state", {}) or {})
                self._request_audio_states[request_id] = state
            self._merge_request_codec_params(
                state,
                params[index] if params is not None else None,
                max_tokens_remaining=remaining[index] if remaining is not None else None,
            )
            if (
                state.get("turn_end_drain")
                or state.get("codec_repetition_detection")
                or state.get("codec_min_p", 0)
                or state.get("codec_frequency_penalty", 0)
                or state.get("codec_presence_penalty", 0)
                or _codec_bool_param(state, "codec_ignore_eos", False)
                or (
                    hidden.device.type != "cuda"
                    and _codec_float_param(state, "codec_temperature", self._codec_temperature) != 0.0
                )
            ):
                return None
            if native_valid_counts is not None:
                # During a continuation every sampled stop ID is masked up to
                # the floor. The only possible stop in this block is therefore
                # the known condition ceiling, whose final token does not emit.
                # Unit-aligned rows (MiniCPM-o 5.5, _DRAIN_NONE, both turn_start
                # and turn_end) stop via standard EOS inside the fused K-step
                # kernel, crop emitted codes via ``meta.codec_frame_valid``, and
                # rewind RNG offsets in ``_apply_cuda_kstep_host_frames``.
                step = _codec_int_param(state, "step", 0)
                ceiling = _codec_int_param(state, "max_tokens", self._codec_max_tokens)
                floor = _codec_int_param(state, "min_tokens", self._codec_min_tokens)
                meta = info.get("meta") if isinstance(info.get("meta"), Mapping) else {}
                is_turn_end = _native_duplex_row_meta(info)[-1]
                unit_aligned = bool(meta.get("unit_aligned"))
                crosses_floor = min(step + frames, ceiling) > floor
                if (
                    state.get("finished")
                    or step + 1 >= ceiling
                    or meta.get(SPEECH_FLUSH_KEY)
                    or meta.get(TEXT_WITHOUT_AUDIO_KEY)
                ):
                    return None
                if is_turn_end or crosses_floor:
                    if not unit_aligned or getattr(self.config, "duplex_talker_unit_graph", True) is False:
                        return None
                    native_valid_counts.append(None)
                else:
                    native_valid_counts.append(min(frames, ceiling - step - 1))
            states.append(state)
            request_ids.append(request_id)
        if native_valid_counts:
            if None in native_valid_counts:
                logger.info_once("MiniCPM-o native duplex Talker admitted a variable-length codec block")
            else:
                logger.info_once("MiniCPM-o native duplex Talker admitted a fixed-width codec block")
            if any(c is not None and c < frames for c in native_valid_counts):
                logger.info_once("MiniCPM-o native duplex Talker admitted a block ending at its condition ceiling")
        key = (len(infos), int(frames), hidden.device, hidden.dtype)
        cache = getattr(self, "_cuda_kstep_workspaces", None)
        if cache is None:
            cache = self._cuda_kstep_workspaces = {}
        workspace = cache.get(key)
        if workspace is None:
            workspace = TalkerCudaKStepState.allocate(len(infos), frames, hidden.device)
            cache[key] = workspace
        workspace.warmup_native_prelude(self._codec_eos_id, enabled=self._codec_fused_prelude)
        device = hidden.device
        bank = getattr(self, "_cuda_kstep_request_bank", None)
        if bank is None or bank.device != device:
            scheduler_config = getattr(getattr(self, "vllm_config", None), "scheduler_config", None)
            capacity = max(len(infos), getattr(scheduler_config, "max_num_seqs", 16))
            bank = self._cuda_kstep_request_bank = _CudaKStepRequestBank(workspace, capacity)
        slots: list[int] = []
        refresh: list[tuple[int, tuple, list[int]]] = []
        same_device_history_refresh: list[tuple[int, torch.Tensor]] = []
        cuda_history_slices: dict[torch.device, list[tuple[int, torch.Tensor]]] = {}
        row_params = []
        sampling = []
        for index, (request_id, state) in enumerate(zip(request_ids, states)):
            signature = _cuda_kstep_host_signature(self, request_id, state)
            entry = bank.bind(request_id, state)
            slots.append(entry.slot)
            if entry.signature != signature:
                history = list(signature[2])
                cuda_slice: torch.Tensor | None = None
                if native or not history:
                    codes = state.get("codes")
                    if native and not isinstance(codes, torch.Tensor):
                        codes = (infos[index].get("audio_codes") or {}).get("accumulated")
                    if native:
                        # The sampling penalty includes codes retained from the
                        # previous streaming condition as well as this request.
                        history = []
                    if isinstance(codes, torch.Tensor) and codes.numel():
                        tail = codes.reshape(-1)[-HISTORY_WINDOW:]
                        if tail.device.type == "cpu":
                            history = tail.tolist()
                        elif tail.device == bank.device:
                            same_device_history_refresh.append((entry.slot, tail.detach()))
                        else:
                            cuda_slice = tail.detach().to(dtype=torch.long)
                refresh_idx = len(refresh)
                refresh.append((entry.slot, signature, [int(token) for token in history]))
                if cuda_slice is not None:
                    cuda_history_slices.setdefault(cuda_slice.device, []).append((refresh_idx, cuda_slice))
                entry.signature = signature
            temperature = _codec_float_param(state, "codec_temperature", self._codec_temperature)
            row_top_k = _codec_int_param(state, "codec_top_k", self._codec_top_k)
            row_top_p = _codec_float_param(state, "codec_top_p", self._codec_top_p)
            stop_ids = tuple(_codec_stop_ids(state))
            row_params.append(
                (
                    _codec_int_param(state, "min_tokens", self._codec_min_tokens),
                    _codec_int_param(state, "max_tokens", self._codec_max_tokens),
                    temperature,
                    _codec_float_param(state, "codec_repetition_penalty", self._codec_repetition_penalty),
                    row_top_k,
                    row_top_p,
                    stop_ids,
                )
            )
            sampling.append((temperature, row_top_k, row_top_p, stop_ids))
        for dev_slices in cuda_history_slices.values():
            combined = torch.cat([t for _, t in dev_slices]).cpu().tolist()
            offset = 0
            for refresh_idx, t in dev_slices:
                n_el = int(t.numel())
                slot, sig, _ = refresh[refresh_idx]
                refresh[refresh_idx] = (slot, sig, [int(tok) for tok in combined[offset : offset + n_el]])
                offset += n_el
        _set_cuda_kstep_parameters(workspace, row_params)
        self._cuda_kstep_bank_indices = bank.gather(
            workspace,
            tuple(slots),
            refresh,
            same_device_history_refresh,
            stage_i64=getattr(self, "_stage_i64", None),
        )
        sampling = tuple(sampling)
        generators = tuple(
            self._request_generator(request_id, hidden.device) if config[0] else None
            for request_id, config in zip(request_ids, sampling)
        )
        rng_increment = 0
        use_fused_nucleus = False
        if hidden.is_cuda and current_omni_platform.is_cuda() and all(g is not None for g in generators):
            fused_prelude_ready = workspace._native_prelude_eos == self._codec_eos_id
            if (
                torch.version.hip is None
                and _HAS_TRITON
                and workspace.rng_state is not None
                and is_homogeneous_fused_philox_draw(sampling, fused_prelude=fused_prelude_ready)
            ):
                rng_increment = stage_exponential_seeds_offsets(workspace.rng_state, generators, _CODEC_VOCAB_SIZE)
                use_fused_nucleus = True
            else:
                if workspace.exponential_noise is None:
                    workspace.exponential_noise = torch.empty(
                        (frames, len(infos), _CODEC_VOCAB_SIZE), dtype=torch.float32, device=device
                    )
                rng_increment = fill_exponential_steps(workspace.exponential_noise, generators)
            graph_generators = (None,) * len(states)
        else:
            pending_kstep = getattr(self, "_cuda_kstep_pending", None)
            if pending_kstep is not None and any(g is not None for g in (pending_kstep[5] or ())):
                _flush_cuda_kstep_host_pending(self)
            generator_cache = getattr(self, "_cuda_kstep_generator_cache", None)
            if generator_cache is None:
                generator_cache = self._cuda_kstep_generator_cache = {}
            graph_generators = generator_cache.get(key)
            if graph_generators is None:
                graph_generators = tuple(torch.Generator(device=hidden.device) for _ in states)
                generator_cache[key] = graph_generators
            bindings = getattr(self, "_cuda_kstep_rng_bindings", None)
            if bindings is None:
                bindings = self._cuda_kstep_rng_bindings = {}
            for row, (graph_generator, request_generator) in enumerate(zip(graph_generators, generators)):
                slot = (key, row)
                if request_generator is None:
                    bindings.pop(slot, None)
                    continue
                seed = _codec_int_param(states[row], "codec_seed", self._codec_seed)
                identity = (request_ids[row], id(states[row]), id(request_generator), seed)
                previous = bindings.get(slot)
                if previous != identity:
                    # Seeding belongs to ``_request_generator``; re-seeding here would
                    # discard a generator's advanced state (and its per-request seed).
                    graph_generator.set_state(request_generator.get_state())
                    bindings[slot] = identity
                else:
                    graph_generator.set_offset(request_generator.get_offset())
        self._cuda_kstep_sampling = sampling
        self._cuda_kstep_rng_increment = rng_increment
        self._cuda_kstep_fused_nucleus = use_fused_nucleus
        if not use_fused_nucleus or not getattr(workspace, "_uniforms_half", False):
            workspace.uniforms.fill_(0.5)
            workspace._uniforms_half = True
        self._cuda_kstep_request_generators = generators
        self._cuda_kstep_generators = tuple(
            graph_generator if request_generator is not None else None
            for graph_generator, request_generator in zip(graph_generators, generators)
        )
        self._cuda_kstep_rng_offsets = tuple(g.get_offset() if g is not None else None for g in generators)
        self._cuda_kstep_native_valid_counts = native_valid_counts
        self._cuda_kstep_binding = (workspace, infos, states, request_ids)
        if backbone is not None:
            backbone.pending = None
        return workspace

    def cuda_kstep_frame(self, hidden: torch.Tensor, frame: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Tensor-only frame body; capture includes projection, sampling and feedback."""
        workspace = self._cuda_kstep_binding[0]
        tokens = workspace.sample_native(
            self.head_code[0](hidden).float(),
            frame,
            self._codec_eos_id,
            self._cuda_kstep_sampling,
            self._cuda_kstep_generators,
            batched_noise=bool(self._cuda_kstep_rng_increment),
        )
        feedback = self.emb_code[0](tokens).reshape(hidden.shape[0], -1)
        stop_rows = hidden.new_full((hidden.shape[0], 2), float("-inf"))
        stop_rows.scatter_(1, workspace.stops[frame, :, None].long(), 0.0)
        return feedback, stop_rows

    def commit_cuda_kstep(self, hidden: torch.Tensor) -> OmniOutput:
        """Return fixed-width device deltas and defer packed host bookkeeping.

        ``codec_frame_valid`` identifies emitted frames. For fixed-width
        blocks the next host-state reader commits counters and RNG.
        """
        workspace, infos, states, request_ids = self._cuda_kstep_binding
        self._cuda_kstep_request_bank.scatter(workspace, self._cuda_kstep_bank_indices)
        # Invalidate the width-1 sampler caches for these rows: this commit
        # advances the workspace and the host mirrors but not the sampler, so
        # a following width-1 step must rebuild it from the host state
        # instead of reusing a pre-fused step counter and penalty window
        # (which would mask EOS with the stale step and penalize pre-fused
        # codes). Fused steps never read these caches, so fusion pays
        # nothing for the invalidation.
        device_states = getattr(self, "_request_codec_device_states", None)
        device_inputs = getattr(self, "_request_codec_device_inputs", None)
        device_budgets = getattr(self, "_request_codec_device_budgets", None)
        for request_id in request_ids:
            if device_states is not None:
                device_states.pop(request_id, None)
            if device_inputs is not None:
                device_inputs.pop(request_id, None)
            if device_budgets is not None:
                device_budgets.pop(request_id, None)
        frames = workspace.tokens.shape[0]
        rows_count = workspace.tokens.shape[1]
        packed = None
        if workspace.tokens.is_cuda and torch.version.hip is None:
            from vllm_omni.model_executor.models.minicpmo_4_5.ops.talker_frame_io import pack_kstep_commit_i32

            pack_cache = getattr(self, "_cuda_kstep_commit_pack_bufs", None)
            if pack_cache is None:
                pack_cache = self._cuda_kstep_commit_pack_bufs = {}
            pack_key = (frames, rows_count, workspace.tokens.device)
            pack_buf = pack_cache.get(pack_key)
            if pack_buf is None:
                with torch.inference_mode(False):
                    pack_buf = torch.empty((frames, rows_count, 3), dtype=torch.int32, device=workspace.tokens.device)
                pack_cache[pack_key] = pack_buf
            if pack_kstep_commit_i32(workspace.tokens, workspace.emits, workspace.stops, pack_buf):
                packed = pack_buf
        if packed is None:
            packed = torch.stack(
                (workspace.tokens.to(torch.int32), workspace.emits.to(torch.int32), workspace.stops.to(torch.int32)),
                dim=-1,
            )
        native_valid_counts = getattr(self, "_cuda_kstep_native_valid_counts", None)
        variable = native_valid_counts is not None and None in native_valid_counts
        if packed.is_cuda:
            if getattr(self, "_cuda_kstep_pending", None) is not None:
                # Every host-state reader flushes first, so this only fires
                # when a step somehow skipped them; apply before overwriting.
                _flush_cuda_kstep_host_pending(self)
            pinned = _cuda_kstep_pinned_buffer(self, frames, len(states), dtype=torch.int32)
            pinned.copy_(packed, non_blocking=True)
            event = getattr(self, "_cuda_kstep_event", None)
            if event is None:
                event = self._cuda_kstep_event = torch.cuda.Event()
            event.record()
            self._cuda_kstep_pending = (
                event,
                pinned,
                frames,
                states,
                request_ids,
                self._cuda_kstep_generators,
                self._cuda_kstep_request_generators,
                self._cuda_kstep_rng_offsets,
                getattr(self, "_cuda_kstep_rng_increment", 0),
            )
        else:
            host = packed.tolist()
            if variable:
                native_valid_counts = [sum(emit for _, emit, _ in row) for row in zip(*host, strict=True)]
            _apply_cuda_kstep_host_frames(
                self,
                host,
                frames,
                states,
                request_ids,
                self._cuda_kstep_generators,
                self._cuda_kstep_request_generators,
                self._cuda_kstep_rng_offsets,
                getattr(self, "_cuda_kstep_rng_increment", 0),
            )
        tokens = workspace.tokens.T.clone(memory_format=torch.contiguous_format)
        emits = workspace.emits.T.clone(memory_format=torch.contiguous_format)
        deltas = list(tokens.unsqueeze(-1).unbind())
        valids = list(emits.unbind())
        finished_flags = list(workspace.finished.clone().split(1))
        last_codes = workspace.last_tokens.clone().split(1)
        batched_codes: dict[int, torch.Tensor] = {}
        if frames < HISTORY_WINDOW and len(infos) >= 2:
            same_len_groups: dict[int, list[tuple[int, torch.Tensor]]] = {}
            tok_dev = tokens.device
            tok_dtype = tokens.dtype
            for row, state in enumerate(states):
                vc = None if native_valid_counts is None else native_valid_counts[row]
                if vc is not None and vc != frames:
                    continue
                old_codes = state.get("codes")
                if isinstance(old_codes, torch.Tensor) and old_codes.device == tok_dev and old_codes.dtype == tok_dtype:
                    trimmed_old = old_codes.reshape(-1)[-HISTORY_WINDOW:]
                    same_len_groups.setdefault(int(trimmed_old.numel()), []).append((row, trimmed_old))
            for old_len, grp in same_len_groups.items():
                if len(grp) < 2:
                    continue
                if old_len == 0:
                    for row_idx, _ in grp:
                        batched_codes[row_idx] = tokens[row_idx]
                    continue
                if len(grp) == len(infos):
                    tok_part = tokens
                else:
                    stage_i64 = getattr(self, "_stage_i64", None)
                    row_idx_t = (
                        stage_i64([r for r, _ in grp], tok_dev)
                        if stage_i64 is not None
                        else index_to_device([r for r, _ in grp], tok_dev)
                    )
                    tok_part = tokens.index_select(0, row_idx_t)
                merged = torch.cat((torch.stack([t for _, t in grp], dim=0), tok_part), dim=1)[:, -HISTORY_WINDOW:]
                for (row_idx, _), updated_row in zip(grp, merged.unbind(0), strict=True):
                    batched_codes[row_idx] = updated_row
        for row, (info, state) in enumerate(zip(infos, states)):
            # Keep the full width and let the consumer crop via the
            # ``meta.codec_frame_valid`` contract; masked_select would need a
            # blocking read of the replay just launched.
            delta = deltas[row]
            # For a native continuation the emitted prefix length is known before
            # replay. Padded tokens must not seed a later condition's penalty.
            valid_count = None if native_valid_counts is None else native_valid_counts[row]
            current = delta if valid_count is None else delta[:valid_count]
            current = current.reshape(-1)
            updated_codes = batched_codes.get(row)
            if updated_codes is not None:
                state["codes"] = updated_codes
            elif int(current.numel()) >= HISTORY_WINDOW:
                state["codes"] = current[-HISTORY_WINDOW:]
            else:
                old_codes = state.get("codes")
                if not isinstance(old_codes, torch.Tensor):
                    old_codes = hidden.new_empty((0,), dtype=torch.long)
                # Full-width mirror; only the host-side ``_request_codec_history``
                # (flushed one step later) is exact, and it is the one readers use.
                # Prefill seeds ``codes`` on the host. Trim before transferring
                # the retained window to the device that emits ``delta``.
                old_codes = old_codes.reshape(-1)[-HISTORY_WINDOW:]
                if old_codes.device != delta.device:
                    old_codes = old_codes.to(delta.device, non_blocking=True)
                state["codes"] = torch.cat((old_codes, current))[-HISTORY_WINDOW:]
            # ``last_tokens`` keeps the pre-step id when nothing emits, so the
            # unconditional snapshot matches the host loop's ``if emitted``
            # without a device->host read.
            state["_kstep_last_code"] = last_codes[row]
            info["audio_state"] = state
            info["audio_codes"] = {"current": current, "accumulated": state["codes"]}
        # compute_logits expects request-major [B*K, 2] control rows.
        precomputed_stops = getattr(self, "_cuda_kstep_precomputed_stops", None)
        if precomputed_stops is not None:
            self.batch_stop_logits = precomputed_stops
        else:
            stop = workspace.stops.transpose(0, 1).reshape(-1, 1).long()
            self.batch_stop_logits = hidden.new_full((stop.shape[0], 2), float("-inf")).scatter_(1, stop, 0.0)
        meta_outputs: dict[str, Any] = {"finished": finished_flags, "codec_frame_valid": valids}
        if infos and infos[0].get("native_duplex") is True:
            meta_outputs.update(_native_duplex_output_metadata(infos))
        # The fused graph skips make_omni_output, so it must carry the same
        # Live rows: without them tts2code2wav_async_chunk cannot tell a unit
        # segment end from the request end and would retire the codec stream.
        meta_outputs.update(MiniCPMO45OmniTTSForConditionalGeneration._live_output_meta(infos))
        return OmniOutput(
            text_hidden_states=hidden,
            multimodal_outputs={
                "codes": {"audio": deltas},
                "meta": meta_outputs,
            },
        )

    def make_omni_output(
        self,
        model_outputs: torch.Tensor | OmniOutput,
        **kwargs: Any,
    ) -> OmniOutput:
        if isinstance(model_outputs, OmniOutput):
            return model_outputs
        hidden = model_outputs
        infos = kwargs.get("model_intermediate_buffer") or []
        # Non-fused paths (K-step frame loop, single-frame decode) read the
        # step/finished/history mirrors below; flush only when this batch
        # overlaps an in-flight async K-step or prefill commit so disjoint
        # prefill batches do not stall on an unrelated 25-frame K-step.
        if infos:
            _flush_cuda_kstep_host_pending_for_requests(
                self,
                [_request_key(info, idx) if isinstance(info, dict) else None for idx, info in enumerate(infos)],
            )
        else:
            _flush_cuda_kstep_host_pending(self)
        if getattr(self, "_kstep_pending_packed", None):
            self.flush_kstep_pending()
        spans = kwargs.get("request_token_spans")
        if spans is None or len(spans) != len(infos):
            raise RuntimeError("MiniCPM-o continuous Talker requires one request_token_span per request")
        if self._k_step_frames <= 0:
            raise RuntimeError("MiniCPM-o single-frame output requires make_omni_output_mrv2")
        sample_eligible = kwargs.get("request_sample_eligible")
        if sample_eligible is None:
            sample_eligible = [True] * len(infos)
        if len(sample_eligible) != len(infos):
            raise RuntimeError(
                f"MiniCPM-o continuous Talker received {len(sample_eligible)} sampling flags for {len(infos)} requests"
            )
        request_sampling_params = kwargs.get("request_sampling_params")
        if request_sampling_params is not None and len(request_sampling_params) != len(infos):
            raise RuntimeError(
                f"MiniCPM-o continuous Talker received {len(request_sampling_params)} "
                f"sampling params for {len(infos)} requests"
            )
        # Remaining request output budget per request (runner-side
        # ``max_tokens - num_output_tokens``). The engine truncates the sampled
        # ids at the request limit while the connector concatenates every
        # emitted codec frame, so the codec loop has to stop emitting at the
        # same place (PR #7929 review).
        request_max_tokens_remaining = kwargs.get("request_max_tokens_remaining")
        if request_max_tokens_remaining is not None and len(request_max_tokens_remaining) != len(infos):
            raise RuntimeError(
                f"MiniCPM-o continuous Talker received {len(request_max_tokens_remaining)} "
                f"remaining-token budgets for {len(infos)} requests"
            )
        emit_duplex_metadata = any(isinstance(info, dict) and info.get("native_duplex") is True for info in infos)
        duplex_meta = _native_duplex_output_metadata(infos) if emit_duplex_metadata else {}

        # Hoisted out of the per-request loop: this is the same dict for every
        # row of the frame, and the loop runs rows x frames times per step.
        request_states = getattr(self, "_request_audio_states", None)
        if request_states is None:
            request_states = {}
            self._request_audio_states = request_states
        stop_rows: list[torch.Tensor] = []
        codec_deltas: list[torch.Tensor] = []
        terminal_flags: list[torch.Tensor] = []
        row_continue, row_stop, flag_false, flag_true, empty_delta = self._step_constants(hidden)
        # Keep one batched projection, but omit rows that exit without sampling.
        projection_rows: list[int] = []
        projection_indices: dict[int, int] = {}
        for index, info in enumerate(infos):
            if not isinstance(info, dict):
                continue
            start, end = spans[index]
            end = min(int(end), int(hidden.shape[0]))
            if int(start) >= end:
                continue
            request_id = _request_key(info, index)
            state = request_states.get(request_id)
            if not isinstance(state, dict):
                # MRv2 seeds a thin state on the intermediate buffer rather
                # than registering it here. Cache
                # it under the real request id so ``step``/``codes``/EOS
                # bookkeeping survives across frames and steps: a fresh state
                # every frame keeps step below min_tokens forever, masks codec
                # EOS and runs the utterance to the max-token ceiling.
                seed = info.get("audio_state")
                state = dict(seed) if isinstance(seed, Mapping) else {}
                request_states[request_id] = state
            self._merge_request_codec_params(
                state,
                request_sampling_params[index] if request_sampling_params is not None else None,
                max_tokens_remaining=(
                    request_max_tokens_remaining[index] if request_max_tokens_remaining is not None else None
                ),
            )
            info["audio_state"] = state
            if state.get("finished") or not sample_eligible[index]:
                continue
            confirmed = getattr(self, "_request_codec_history", {}).get(request_id) or []
            if self._kstep_quiet_run_closes(state, confirmed):
                state["finished"] = True
                continue
            projection_indices[index] = len(projection_rows)
            projection_rows.append(end - 1)
        host_sampling = current_omni_platform.is_npu()
        if host_sampling:
            empty_delta = self._host_sample_empty_delta
        head_logits_all = None
        if projection_rows:
            first_row = projection_rows[0]
            last_row = projection_rows[-1]
            row_stride = projection_rows[1] - first_row if len(projection_rows) > 1 else 1
            if len(projection_rows) == 1:
                projected_hidden = hidden[first_row : first_row + 1]
            elif (
                hidden.device.type in ("npu", "cuda")
                and 0 <= first_row <= last_row < hidden.shape[0]
                and row_stride > 0
                and all(row == first_row + index * row_stride for index, row in enumerate(projection_rows))
            ):
                # Uniform K-step spans give a regularly spaced row per request.
                # A view avoids uploading a host-built index tensor every frame.
                projected_hidden = hidden[first_row : last_row + 1 : row_stride]
            else:
                frame_rows = index_to_device(projection_rows, hidden.device, dtype=torch.long)
                projected_hidden = hidden.index_select(0, frame_rows)
            head_logits_all = self.head_code[0](projected_hidden).float()
            if host_sampling:
                # Each NumPy sampler consumes a distinct row of this host buffer.
                # Copy all logits at once so the frame waits for the device once.
                head_logits_all = head_logits_all.detach().cpu()

        can_defer_prefill = (
            hidden.is_cuda
            and not host_sampling
            and emit_duplex_metadata
            and bool(projection_rows)
            and all(
                isinstance(infos[i], dict)
                and infos[i].get("native_duplex") is True
                and not (st := infos[i].get("audio_state") or {}).get("codec_repetition_detection")
                and int(st.get("turn_end_drain") or _DRAIN_NONE) != _DRAIN_UNTIL_SILENT
                for i in projection_indices
            )
        )
        batched = None
        batched_async = None
        if (
            not host_sampling
            and head_logits_all is not None
            and len(projection_rows) >= 2
            and hidden.is_cuda
            and _HAS_TRITON
            and current_omni_platform.is_cuda()
            and self._codec_fused_prelude
            and head_logits_all.shape[-1] == _CODEC_VOCAB_SIZE
        ):
            if can_defer_prefill:
                batched_async = self._try_batched_cuda_make_omni_output_async(
                    head_logits_all, infos, projection_indices
                )
            else:
                batched = self._try_batched_cuda_make_omni_output(head_logits_all, infos, projection_indices)

        codec_valids: list[torch.Tensor] | None = [] if can_defer_prefill else None
        async_rows: list[tuple[str, dict, dict, torch.Tensor]] = []
        async_packed: list[torch.Tensor] = []
        async_ba_indices: list[int] = []
        ba_deltas: torch.Tensor | None = None
        ba_stop_rows: torch.Tensor | None = None
        ba_packed_all: torch.Tensor | None = None
        ba_all_stop_rows_contiguous = batched_async is not None
        if batched_async is not None:
            _ba_samples, _ba_checked, _ba_finished, _ba_emit, _ba_histories = batched_async
            ba_deltas = _ba_samples.reshape(-1, 1, 1)
            ba_stop_rows = torch.where(_ba_finished.unsqueeze(1), row_stop.unsqueeze(0), row_continue.unsqueeze(0))
            ba_packed_all = torch.stack(
                (_ba_checked.to(torch.int32), _ba_finished.to(torch.int32), _ba_emit.to(torch.int32)),
                dim=1,
            )

        for index, info in enumerate(infos):
            if not isinstance(info, dict):
                ba_all_stop_rows_contiguous = False
                stop_rows.append(row_continue)
                codec_deltas.append(empty_delta)
                terminal_flags.append(flag_false)
                if codec_valids is not None:
                    codec_valids.append(empty_delta.reshape(-1).bool())
                continue
            start, end = spans[index]
            end = min(int(end), int(hidden.shape[0]))
            if int(start) >= end:
                ba_all_stop_rows_contiguous = False
                stop_rows.append(row_continue)
                codec_deltas.append(empty_delta)
                terminal_flags.append(flag_false)
                if codec_valids is not None:
                    codec_valids.append(empty_delta.reshape(-1).bool())
                continue
            request_id = _request_key(info, index)
            state = info["audio_state"]
            if (batched is not None or batched_async is not None) and (
                request_id in getattr(self, "_deferred_cleanup_ids", ()) or request_states.get(request_id) is not state
            ):
                ba_all_stop_rows_contiguous = False
                stop_rows.append(row_continue)
                codec_deltas.append(empty_delta)
                terminal_flags.append(flag_false)
                if codec_valids is not None:
                    codec_valids.append(empty_delta.reshape(-1).bool())
                continue
            if state.get("finished"):
                ba_all_stop_rows_contiguous = False
                # Keep the terminal flag high for every row this finished
                # request still occupies (until vLLM's sampler finishes it and
                # the row disappears): the stop frame first raises it in
                # flush_kstep_pending, and a consumer that only sees a later
                # frame must still learn the audio stream ended.
                stop_rows.append(row_stop)
                codec_deltas.append(empty_delta)
                terminal_flags.append(flag_true)
                if codec_valids is not None:
                    codec_valids.append(empty_delta.reshape(-1).bool())
                continue
            if not sample_eligible[index]:
                ba_all_stop_rows_contiguous = False
                # vLLM computes a logit row for incomplete chunked prefills but
                # discards its sampled token. Advancing codec/RNG state here
                # would make output depend on prefill chunking and compaction.
                stop_rows.append(row_continue)
                codec_deltas.append(empty_delta)
                terminal_flags.append(flag_false)
                if codec_valids is not None:
                    codec_valids.append(empty_delta.reshape(-1).bool())
                continue
            assert head_logits_all is not None
            projection_index = projection_indices[index]
            if batched_async is not None:
                samples, _checked_t, finished_t, emit_t, histories = batched_async
                assert ba_deltas is not None and ba_stop_rows is not None
                sampled_1d = samples[projection_index : projection_index + 1]
                emit_row = emit_t[projection_index : projection_index + 1]
                codes = histories[projection_index]
                for cache in (
                    self._request_codec_device_states,
                    self._request_codec_device_inputs,
                    self._request_codec_device_budgets,
                ):
                    cache.pop(request_id, None)
                state["step"] = _codec_int_param(state, "step", 0) + 1
                state["_kstep_last_code"] = sampled_1d
                info["audio_codes"] = {"current": sampled_1d, "accumulated": codes}
                codec_deltas.append(ba_deltas[projection_index])
                assert codec_valids is not None
                codec_valids.append(emit_row)
                terminal_flags.append(finished_t[projection_index])
                stop_rows.append(ba_stop_rows[projection_index])
                if projection_index != len(stop_rows) - 1:
                    ba_all_stop_rows_contiguous = False
                async_rows.append((request_id, state, info, sampled_1d))
                async_ba_indices.append(projection_index)
                continue
            if batched is not None:
                samples, packed_host, histories = batched
                sampled_id, finished, emit = packed_host[projection_index]
                sampled_1d = samples[projection_index : projection_index + 1]
                codes = histories[projection_index]
                for cache in (
                    self._request_codec_device_states,
                    self._request_codec_device_inputs,
                    self._request_codec_device_budgets,
                ):
                    cache.pop(request_id, None)
                state["step"] = _codec_int_param(state, "step", 0) + 1
                info["audio_codes"] = {"current": sampled_1d, "accumulated": codes}
                stop = self._commit_kstep_sample(request_id, state, info, sampled_id, sampled_1d, finished, emit)
                codec_deltas.append(sampled_1d.reshape(1, 1) if emit else empty_delta)
                terminal_flags.append(flag_true if stop else flag_false)
                stop_rows.append(row_stop if stop else row_continue)
                continue
            codes = self._codec_frame_history(info, state, torch.device("cpu") if host_sampling else hidden.device)
            step = _codec_int_param(state, "step", 0)
            min_tokens = _codec_int_param(state, "min_tokens", self._codec_min_tokens)
            max_tokens = _codec_int_param(state, "max_tokens", self._codec_max_tokens)
            eos_window_masked = self._codec_eos_window_masked(request_id, state, step)
            frame_logits = head_logits_all[projection_index : projection_index + 1]
            if host_sampling:
                # NPU: host-side codec sampling (PR #9990's path). The host
                # sampler owns the eos/stop/limit transition, so no pending
                # row is queued; the delta and state commit immediately.
                host_id, host_finished, host_emit = self._sample_audio_code_host(
                    hidden_state=hidden[end - 1 : end],
                    history=codes,
                    request_id=request_id,
                    request_state=state,
                    step=step,
                    min_tokens=min_tokens,
                    max_tokens=max_tokens,
                    eos_window_masked=eos_window_masked,
                    lg_dev=frame_logits.reshape(-1),
                )
                # The host already knows the token index. Take a view into
                # persistent device IDs instead of uploading a scalar per row.
                ids = getattr(self, "_host_sample_device_ids", None)
                if ids is None or ids.device != hidden.device or ids.numel() != head_logits_all.shape[-1]:
                    ids = torch.arange(head_logits_all.shape[-1], dtype=torch.long, device=hidden.device)
                    self._host_sample_device_ids = ids
                sampled = ids.narrow(0, host_id, 1).reshape(())
                sampled_id = int(host_id)
                full_ids = state.get("codec_full_ids")
                if isinstance(full_ids, list):
                    full_ids.append(sampled_id)
                state["step"] = _codec_int_param(state, "step", 0) + 1
                repetition_stop = _codec_repetition_detected(state)
                finished = bool(host_finished) or repetition_stop
                emit_frame = bool(host_emit)
                state["finished"] = finished
                if emit_frame:
                    # The host sampler and connector both consume CPU
                    # history. Keep the device shadow for batched feedback.
                    delta = torch.tensor([[sampled_id]], dtype=torch.long)
                    codes = torch.cat([codes[-(HISTORY_WINDOW - 1) :], delta.reshape(1)])
                    state["last_code"] = sampled_id
                    state["_kstep_last_code"] = sampled.reshape(1)
                    histories = getattr(self, "_request_codec_history", None)
                    if not isinstance(histories, dict):
                        histories = {}
                        self._request_codec_history = histories
                    codec_history = histories.get(request_id)
                    if codec_history is None:
                        codec_history = []
                        histories[request_id] = codec_history
                    codec_history.append(sampled_id)
                    del codec_history[:-_DUPLEX_TURN_END_CODEC_TOKENS]
                else:
                    delta = empty_delta
                state["codes"] = codes
                info["audio_state"] = state
                info["audio_codes"] = {
                    "current": sampled.reshape(1),
                    "accumulated": codes,
                }
                codec_deltas.append(delta)
                terminal_flags.append(flag_true if finished else flag_false)
                stop_rows.append(row_stop if finished else row_continue)
            else:
                # min_tokens is enforced per frame by the boundary samplers below
                # (same semantics as the single-frame path's ``mask_eos_rows``):
                # while ``step < min_tokens`` the stop ids are censored, and on the
                # first frame past the floor the model decides again on its own.
                # There is deliberately no cross-frame stop latch here.
                # A request pinning temperature to 0 (override or stage default)
                # takes the deterministic boundary sampler, same as single-frame.
                # Both boundary samplers return the full sample result; the device
                # state inside it owns the eos/stop-id/limit transition (single
                # source).
                if _codec_float_param(state, "codec_temperature", self._codec_temperature) == 0.0:
                    greedy_result = self._sample_audio_code_greedy(
                        hidden[end - 1 : end],
                        codes,
                        request_id,
                        step,
                        min_tokens,
                        max_tokens,
                        eos_window_masked,
                        logits=frame_logits,
                    )
                    sample_result = greedy_result
                else:
                    sample_result = self._sample_audio_code(
                        hidden[end - 1 : end],
                        codes,
                        request_id,
                        step,
                        eos_window_masked,
                        logits=frame_logits,
                    )
                # The kernel ABI is int32, while the existing connector/audio-code
                # payload is int64.  Keep the compatibility cast outside the fused op.
                sampled = sample_result.sampled_token.to(torch.long).reshape(())
                finished = sample_result.state.finished.reshape(()).to(torch.bool)
                if can_defer_prefill:
                    sampled_1d = sampled.reshape(1)
                    emit_row = sample_result.emit.reshape(1).to(torch.bool)
                    state["step"] = _codec_int_param(state, "step", 0) + 1
                    state["_kstep_last_code"] = sampled_1d
                    info["audio_state"] = state
                    info["audio_codes"] = {
                        "current": sampled_1d,
                        "accumulated": codes,
                    }
                    codec_deltas.append(sampled_1d.reshape(1, 1))
                    assert codec_valids is not None
                    codec_valids.append(emit_row)
                    terminal_flags.append(torch.where(finished, flag_true, flag_false))
                    stop_rows.append(torch.where(finished, row_stop, row_continue))
                    async_rows.append((request_id, state, info, sampled_1d))
                    async_packed.append(
                        torch.stack(
                            (
                                sample_result.sampled_token.reshape(()).to(torch.int32),
                                finished.to(torch.int32),
                                sample_result.emit.reshape(()).to(torch.int32),
                            )
                        )
                    )
                    continue
                # Review P2-3: the host needs sampled_id plus the device
                # finished/emit decision every frame; pack the three scalars
                # into one D2H transfer so a K-frame step costs one device
                # sync per frame instead of three.
                packed = torch.stack(
                    (
                        sampled,
                        sample_result.state.finished.reshape(()).to(torch.long),
                        sample_result.emit.reshape(()).to(torch.long),
                    )
                )
                # Commit all request rows before the next frame reads their history.
                # The per-request delta, the device-side last-code shadow and the
                # "accumulated" view are all filled from the single host readback
                # in flush_kstep_pending: a masked_select here would add a second,
                # data-dependent-size device sync per row per frame, and an
                # unconditional shadow update would let a suppressed frame become
                # the next frame's history.
                pending = getattr(self, "_kstep_pending_packed", None)
                if pending is None:
                    pending = self._kstep_pending_packed = []
                # The stop row below is provisional: it only knows the device
                # finished flag. flush_kstep_pending rewrites it in this same step
                # when the host readback adds a repetition or quiet-drain stop, so
                # the stop id reaches vLLM's sampler immediately instead of
                # waiting for a next frame that a duplex turn-boundary request may
                # never get scheduled.
                pending.append(
                    _KStepPendingRow(
                        packed=packed,
                        request_id=request_id,
                        state=state,
                        info=info,
                        deltas=codec_deltas,
                        delta_slot=len(codec_deltas),
                        stop_rows=stop_rows,
                        terminal_flags=terminal_flags,
                        stop_slot=len(stop_rows),
                        row_stop=row_stop,
                        flag_true=flag_true,
                    )
                )
                codec_deltas.append(empty_delta)
                state["step"] = _codec_int_param(state, "step", 0) + 1
                info["audio_state"] = state
                info["audio_codes"] = {
                    "current": sampled.reshape(1),
                    "accumulated": codes,
                }
                terminal_flags.append(torch.where(finished, flag_true, flag_false))
                stop_rows.append(torch.where(finished, row_stop, row_continue))

        if async_rows:
            # Multi-slot pinned ring avoids stalling back-to-back disjoint prefills
            # while still draining completed entries and fencing when full.
            queue = getattr(self, "_kstep_pending_async_queue", None)
            if queue is None:
                queue = self._kstep_pending_async_queue = deque()
            legacy_pending = getattr(self, "_kstep_pending_async", None)
            if legacy_pending is not None and legacy_pending not in queue:
                _flush_prefill_kstep_async(self)
            while queue and queue[0][0].query():
                _apply_prefill_kstep_async_entry(self, queue.popleft())
            if len(queue) >= _PREFILL_ASYNC_RING_SLOTS:
                _apply_prefill_kstep_async_entry(self, queue.popleft())
            if ba_packed_all is not None and not async_packed:
                if len(async_ba_indices) == int(ba_packed_all.shape[0]) and all(
                    row_i == idx for idx, row_i in enumerate(async_ba_indices)
                ):
                    stacked_async = ba_packed_all
                else:
                    stacked_async = ba_packed_all.index_select(0, self._stage_i64(async_ba_indices, hidden.device))
            else:
                stacked_async = async_packed[0].unsqueeze(0) if len(async_packed) == 1 else torch.stack(async_packed)
            n_async = int(stacked_async.shape[0])
            ring = getattr(self, "_kstep_prefill_async_ring", None)
            if ring is None:
                ring = self._kstep_prefill_async_ring = [None] * _PREFILL_ASYNC_RING_SLOTS
                self._kstep_prefill_async_cursor = 0
            slot = getattr(self, "_kstep_prefill_async_cursor", 0)
            while any(len(entry) >= 6 and entry[5] == slot for entry in queue):
                _apply_prefill_kstep_async_entry(self, queue.popleft())
            self._kstep_prefill_async_cursor = (slot + 1) % _PREFILL_ASYNC_RING_SLOTS
            pinned_async = ring[slot]
            if pinned_async is None or pinned_async.shape[0] < n_async or pinned_async.dtype != torch.int32:
                pinned_async = torch.empty((max(n_async, 32), 3), dtype=torch.int32, pin_memory=True)
                ring[slot] = pinned_async
            host_view = pinned_async[:n_async]
            host_view.copy_(stacked_async, non_blocking=True)
            event = torch.cuda.Event()
            event.record()
            entry = (
                event,
                host_view,
                async_rows,
                batched_async is not None,
                frozenset(row[0] for row in async_rows),
                slot,
            )
            queue.append(entry)
            self._kstep_pending_async = entry
        # Flush before the stop rows freeze into batch_stop_logits: a
        # repetition/quiet-drain stop revealed by the host readback must
        # rewrite this step's stop row, not the next frame's.
        if getattr(self, "_kstep_pending_packed", None):
            self.flush_kstep_pending()
        if ba_all_stop_rows_contiguous and ba_stop_rows is not None and len(stop_rows) == int(ba_stop_rows.shape[0]):
            self.batch_stop_logits = ba_stop_rows
        else:
            self.batch_stop_logits = torch.stack(stop_rows, dim=0) if stop_rows else hidden.new_empty((0, 2))
        # Lists are deliberate: the runner routes element i to request i,
        # preserving compaction alignment while emitting only this step's code.
        # Eager sampling already drops non-emitted frames. Still publish a
        # row mask so full-payload accumulation stays aligned when this request
        # also runs CUDA graph steps, which retain masked padding rows.
        meta_outputs = {
            "finished": terminal_flags,
            "codec_frame_valid": (
                codec_valids
                if codec_valids is not None
                else [torch.ones(delta.shape[0], dtype=torch.bool, device=delta.device) for delta in codec_deltas]
            ),
            **self._live_output_meta(infos),
        }
        meta_outputs.update(duplex_meta)
        multimodal_outputs: dict[str, Any] = {
            "codes": {"audio": codec_deltas},
            "meta": meta_outputs,
        }
        return OmniOutput(
            text_hidden_states=hidden,
            multimodal_outputs=multimodal_outputs,
        )

    @staticmethod
    def _codec_frame_history(info: dict, state: dict, device: torch.device) -> torch.Tensor:
        """Resolve the same flat, int64 codec history for both frame samplers."""
        codes = state.get("codes")
        if not isinstance(codes, torch.Tensor):
            audio_codes = info.get("audio_codes")
            codes = audio_codes.get("accumulated") if isinstance(audio_codes, Mapping) else None
        if not isinstance(codes, torch.Tensor):
            return torch.empty(0, dtype=torch.long, device=device)
        return codes.to(device=device, dtype=torch.long).reshape(-1)

    def _codec_eos_window_masked(self, request_id: str, state: dict, step: int) -> bool:
        """Mask all stop IDs at cadence boundaries or until two silent codes."""
        drain = int(state.get("turn_end_drain") or _DRAIN_NONE)
        if drain == _DRAIN_UNTIL_SILENT:
            confirmed = getattr(self, "_request_codec_history", {}).get(request_id) or []
            silent_run, _ = _trailing_code_runs(
                step, confirmed[-step:] if step > 0 else [], self.silent_codec_ids, self.quiet_codec_ids
            )
            return silent_run < _TURN_END_SILENT_FRAMES
        return drain == _DRAIN_BOUNDARY_MASK and _turn_end_boundary_eos_masked(step)

    def _try_batched_cuda_make_omni_output_async(
        self,
        logits: torch.Tensor,
        infos: Sequence[Any],
        projection_indices: dict[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor]] | None:
        """Device-only peer of ``_try_batched_cuda_make_omni_output`` with deferred host check."""
        device = logits.device
        n = len(projection_indices)
        request_ids = [_request_key(infos[i], i) for i in projection_indices]
        if len(set(request_ids)) != n or any(rid in getattr(self, "_deferred_cleanup_ids", ()) for rid in request_ids):
            return None
        steps: list[int] = []
        floors: list[int] = []
        limits: list[int] = []
        penalties: list[float] = []
        temperatures: list[float] = []
        histories: list[torch.Tensor] = []
        extra_stops: list[tuple[int, int]] = []
        filters: tuple[int, float] | None = None
        for i, request_id in zip(projection_indices, request_ids, strict=True):
            state = self._request_audio_states[request_id]
            temperature = _codec_float_param(state, "codec_temperature", self._codec_temperature)
            row_filters = (
                _codec_int_param(state, "codec_top_k", self._codec_top_k),
                _codec_float_param(state, "codec_top_p", self._codec_top_p),
            )
            if (
                temperature <= 0.0
                or _codec_float_param(state, "codec_min_p", 0.0) > 0.0
                or _codec_float_param(state, "codec_frequency_penalty", 0.0) != 0.0
                or _codec_float_param(state, "codec_presence_penalty", 0.0) != 0.0
                or _codec_bool_param(state, "codec_ignore_eos", False)
                or (filters is not None and row_filters != filters)
            ):
                return None
            filters = row_filters
            step = _codec_int_param(state, "step", 0)
            floor = _codec_int_param(state, "min_tokens", self._codec_min_tokens)
            steps.append(step)
            floors.append(max(floor, step + 1) if self._codec_eos_window_masked(request_id, state, step) else floor)
            limits.append(_codec_int_param(state, "max_tokens", self._codec_max_tokens))
            penalties.append(_codec_float_param(state, "codec_repetition_penalty", self._codec_repetition_penalty))
            temperatures.append(temperature)
            histories.append(self._codec_frame_history(infos[i], state, device))
            extra_stops.extend(
                (projection_indices[i], sid) for sid in _codec_stop_ids(state) if sid != self._codec_eos_id
            )

        hist_cache = getattr(self, "_batched_prefill_hist_buf", None)
        if hist_cache is None or hist_cache.device != device or hist_cache.shape[0] < n:
            with torch.inference_mode(False):
                hist_cache = torch.zeros((max(n, 32), HISTORY_WINDOW), dtype=torch.long, device=device)
            self._batched_prefill_hist_buf = hist_cache
            self._batched_prefill_hist_dirty = False
        if getattr(self, "_batched_prefill_hist_dirty", True):
            hist_cache.zero_()
            self._batched_prefill_hist_dirty = False
        history = hist_cache[:n]
        lengths = []
        for row, codes in enumerate(histories):
            tail = codes[-HISTORY_WINDOW:]
            t_len = int(tail.numel())
            lengths.append(t_len)
            if t_len:
                history[row, :t_len].copy_(tail)
                self._batched_prefill_hist_dirty = True
        fin_cache = getattr(self, "_batched_prefill_fin_buf", None)
        if fin_cache is None or fin_cache.device != device or fin_cache.shape[0] < n:
            with torch.inference_mode(False):
                fin_cache = torch.zeros(max(n, 32), device=device, dtype=torch.bool)
            self._batched_prefill_fin_buf = fin_cache
        packed_i64 = self._stage_i64(lengths + steps + limits + floors, device)
        packed_f32 = self._stage_f32(temperatures + penalties, device)
        batch = TalkerCodecDeviceState(
            history=history,
            history_len=packed_i64[:n],
            step=packed_i64[n : 2 * n],
            max_tokens=packed_i64[2 * n : 3 * n],
            finished=fin_cache[:n],
        )
        minimum = packed_i64[3 * n :]
        stop_mask = None
        if extra_stops:
            stop_mask = torch.zeros_like(logits, dtype=torch.bool)
            rows, ids = zip(*extra_stops, strict=True)
            stop_mask[index_to_device(rows, device), index_to_device(ids, device)] = True
            logits = logits.masked_fill(stop_mask & (batch.step < minimum)[:, None], -torch.inf)

        assert filters is not None
        filtered = prepare_codec_logits(
            logits,
            batch,
            minimum,
            packed_f32[:n],
            packed_f32[n:],
            eos_token_id=self._codec_eos_id,
            top_k=filters[0],
            top_p=filters[1],
            fused_prelude=self._codec_fused_prelude,
            fused_tail=self._codec_fused_tail,
        )
        generators = [self._request_generator(rid, device) for rid in request_ids]
        if (
            filters[0] <= 0
            and filters[1] == 1.0
            and filtered.is_cuda
            and torch.version.hip is None
            and filtered.dtype == torch.float32
            and _HAS_TRITON
            and all(isinstance(g, torch.Generator) for g in generators)
            and len({id(g) for g in generators}) == n
        ):
            from vllm_omni.model_executor.models.minicpmo_4_5.ops.codec_nucleus import (
                fused_softmax_philox_draw,
            )

            filtered_c = filtered if filtered.is_contiguous() else filtered.contiguous()
            rng_cache = getattr(self, "_batched_prefill_rng_buf", None)
            if rng_cache is None or rng_cache.device != device or rng_cache.ndim != 1 or rng_cache.numel() < 2 * n:
                with torch.inference_mode(False):
                    rng_cache = torch.empty((2 * max(n, 32),), dtype=torch.int64, device=device)
                self._batched_prefill_rng_buf = rng_cache
            rng_state = rng_cache[: 2 * n].view(2, n)
            inc = stage_exponential_seeds_offsets(rng_state, tuple(generators), int(filtered_c.shape[-1]))
            for gen in generators:
                gen.set_offset(gen.get_offset() + inc)
            best_cache = getattr(self, "_batched_prefill_best_buf", None)
            if best_cache is None or best_cache.device != device or best_cache.numel() < n:
                with torch.inference_mode(False):
                    best_cache = torch.empty((max(n, 32),), device=device, dtype=torch.float32)
                self._batched_prefill_best_buf = best_cache
            best = best_cache[:n]
            sampled = fused_softmax_philox_draw(filtered_c, rng_state, out_best=best)
        else:
            probs = filtered.softmax(dim=-1)
            draws = torch.empty_like(probs)
            fill_exponential_rows(draws, generators, list(range(n)))
            best, sampled = (probs / draws).max(dim=-1)
        finished = (sampled == self._codec_eos_id) | (batch.step + 1 >= batch.max_tokens)
        if stop_mask is not None:
            finished |= stop_mask.gather(1, sampled[:, None]).squeeze(1)
        checked = sampled.masked_fill(~torch.isfinite(best) | (best <= 0), -1)
        return sampled, checked, finished, ~finished, histories

    def _try_batched_cuda_make_omni_output(
        self,
        logits: torch.Tensor,
        infos: Sequence[Any],
        projection_indices: dict[int, int],
    ) -> tuple[torch.Tensor, list[list[int]], list[torch.Tensor]] | None:
        """Sample projected rows in order, declining unsupported batches before touching RNG or sampler caches."""
        result = self._try_batched_cuda_make_omni_output_async(logits, infos, projection_indices)
        if result is None:
            return None
        sampled, checked, finished, emit, histories = result
        # Validate on the single host readback. A NaN, 0/0 or infinite ratio
        # must never silently select an arbitrary (possibly masked) code.
        packed_host = torch.stack((checked, finished.long(), emit.long()), dim=1).cpu().tolist()
        if any(row[0] < 0 for row in packed_host):
            raise RuntimeError("Invalid codec probability distribution or exponential draw")
        return sampled, packed_host, histories

    # This model always emits exactly one codec frame per query position, which
    # is what makes a multi-frame step decomposable into per-frame calls.
    supports_multi_frame_decode = True

    def terminal_kstep_tail(
        self, hidden: torch.Tensor, infos: list[dict[str, Any]]
    ) -> tuple[OmniOutput, torch.Tensor] | None:
        """Return the stop rows for an HTTP batch with no live codec request."""
        states = self._request_audio_states
        if not infos or any(
            not isinstance(info, dict)
            or info.get("native_duplex")
            or not states.get(_request_key(info, row), {}).get("finished")
            for row, info in enumerate(infos)
        ):
            return None
        _, stop, _, finished, _ = self._step_constants(hidden)
        empty_delta = self._host_sample_empty_delta
        empty_valid = empty_delta.reshape(-1).bool()
        meta_outputs: dict[str, Any] = {
            "finished": [finished] * len(infos),
            "codec_frame_valid": [empty_valid] * len(infos),
        }
        meta_outputs.update(MiniCPMO45OmniTTSForConditionalGeneration._live_output_meta(infos))
        return (
            OmniOutput(
                text_hidden_states=hidden,
                multimodal_outputs={
                    "codes": {"audio": [empty_delta] * len(infos)},
                    "meta": meta_outputs,
                },
            ),
            stop.expand(len(infos), -1),
        )

    def take_batch_stop_logits(self) -> torch.Tensor | None:
        """Hand over this frame's stop rows and clear them.

        ``compute_logits`` normally consumes them at the end of the step. A
        multi-frame step calls ``make_omni_output`` once per frame, so the
        runner has to collect each frame's rows before the next call replaces
        them, and hand the merged tensor back through
        ``set_batch_stop_logits``.
        """
        logits = self.batch_stop_logits
        self.batch_stop_logits = None
        return logits

    def merge_frame_outputs(
        self,
        frame_outputs: list[OmniOutput],
        frame_stop_logits: list[torch.Tensor],
    ) -> OmniOutput:
        """Fold a multi-frame step's per-frame outputs into one step output.

        Codec deltas concatenate per request -- the connector already takes a
        variable number of frames per step and drops the ``-1`` sentinel, so a
        request that ended mid-step contributes only the frames it actually
        emitted. Stop rows interleave to the layout ``logits_indices`` reads:
        every query position of request 0, then of request 1, and so on.
        """
        if not frame_outputs:
            raise RuntimeError("MiniCPM-o multi-frame step produced no frames")
        if len(frame_outputs) == 1:
            self.set_batch_stop_logits(frame_stop_logits[0])
            return frame_outputs[0]

        per_frame_codes = [output.multimodal_outputs["codes"]["audio"] for output in frame_outputs]
        num_reqs = len(per_frame_codes[0])
        codec_deltas = [torch.cat([frame[index] for frame in per_frame_codes], dim=0) for index in range(num_reqs)]

        meta_outputs: dict[str, Any] = {}
        for key in frame_outputs[0].multimodal_outputs["meta"]:
            per_frame = [output.multimodal_outputs["meta"][key] for output in frame_outputs]
            if key == "finished":
                meta_outputs[key] = [
                    self._merge_frame_finished([frame[index] for frame in per_frame]) for index in range(num_reqs)
                ]
            elif key == "codec_frame_valid":
                meta_outputs[key] = [torch.cat([frame[index] for frame in per_frame]) for index in range(num_reqs)]
            else:
                # Duplex metadata is per request and constant across the step's
                # frames; the last frame is as good as any and matches what a
                # single-frame step would have reported.
                meta_outputs[key] = per_frame[-1]

        self.set_batch_stop_logits(torch.stack(frame_stop_logits, dim=1).reshape(-1, 2))
        return OmniOutput(
            text_hidden_states=frame_outputs[-1].text_hidden_states,
            multimodal_outputs={"codes": {"audio": codec_deltas}, "meta": meta_outputs},
        )

    def _merge_request_codec_params(
        self,
        state: dict[str, Any],
        sampling_params: Any,
        *,
        max_tokens_remaining: int | None = None,
    ) -> None:
        """Pin one request's effective codec sampling knobs into its state.

        The request's SamplingParams -- the engine merges the stage's
        default_sampling_params with per-request overrides into it -- wins
        field by field, so K-step in-model sampling keeps the single-frame
        configuration contract: a request that overrides temperature or seed
        steers the codec stream the same way it would under single-frame
        decoding. Values already pinned (offline duplex states) and missing
        sampling params (CPU tests, dummy runs without the runner hook) fall
        back to the statically resolved deployment values.

        ``max_tokens_remaining`` is the runner-computed request output budget
        (``SamplingParams.max_tokens - num_output_tokens``). It tightens this
        segment's frame ceiling so the emitted codec frames stay aligned with
        the ids the engine accepts; ``None`` leaves the stage-resolved codec
        budget in charge.
        """
        if sampling_params is None or not isinstance(state, dict):
            return
        for key, attr in (
            ("codec_temperature", "temperature"),
            ("codec_top_k", "top_k"),
            ("codec_top_p", "top_p"),
            ("codec_repetition_penalty", "repetition_penalty"),
            ("codec_seed", "seed"),
            ("codec_min_p", "min_p"),
            ("codec_ignore_eos", "ignore_eos"),
            ("codec_frequency_penalty", "frequency_penalty"),
            ("codec_presence_penalty", "presence_penalty"),
        ):
            if state.get(key) is None:
                value = getattr(sampling_params, attr, None)
                if value is not None:
                    state[key] = value
        # stop_token_ids joins the codec censor set: while a request sits below
        # its min_tokens floor the engine masks every id of all_stop_token_ids
        # (builtin.py:196-207) and stops on them afterwards
        # (v1/core/sched/utils.py:105). Only a non-empty list is pinned, so the
        # default keeps the codec-EOS-only behaviour.
        if state.get("codec_stop_token_ids") is None:
            requested_stop_ids = getattr(sampling_params, "stop_token_ids", None)
            if requested_stop_ids:
                stop_ids = [int(token_id) for token_id in requested_stop_ids]
                if self._k_step_frames >= 2:
                    # Under multi-frame decode the merged request list mixes
                    # two channels: the two-wide control head's stop id (the
                    # yaml platforms.npu stop_token_ids block, which the
                    # scheduler needs to finish the request on a control row)
                    # and ids acting on the codec stream itself (the merged
                    # codec EOS 6561). In the 6562-wide codec vocabulary the
                    # control ids are ordinary audio codes, so censoring them
                    # would skew the below-floor distribution and truncate
                    # real speech once sampled; single-frame deployments
                    # never carry them. Drop them from the codec set only --
                    # the engine-side list stays untouched.
                    stop_ids = [token_id for token_id in stop_ids if token_id not in _SCHEDULER_CONTROL_STOP_IDS]
            else:
                # Native MRv2 defaults can omit codec EOS. Use the model EOS.
                _eos_id = getattr(self, "_codec_eos_id", None)
                stop_ids = [int(_eos_id)] if _eos_id is not None else []
            if stop_ids:
                state["codec_stop_token_ids"] = stop_ids
        # repetition_detection is a whole-stream pattern test
        # (v1/core/sched/utils.py:28-59), so its record has to keep every
        # emitted codec id. Started here, appended per frame below.
        if state.get("codec_repetition_detection") is None:
            detection = getattr(sampling_params, "repetition_detection", None)
            if detection is not None:
                state["codec_repetition_detection"] = detection
                state.setdefault("codec_full_ids", [])
        # The K-step codec sampler is the only min-length guard left (the NPU
        # runner neutralizes vLLM's MinTokensLogitsProcessor), so the request
        # floor must reach it. What is read here is the *resolved* request
        # parameter, not the raw caller object: the serving layer merges the
        # deploy defaults into it first (serving_chat._merge_llm_sampling_params)
        # and the offline entrypoint substitutes the stage defaults when the
        # caller passes no params at all (omni_base.resolve_sampling_params_list),
        # so the deployment minimum arrives as a positive ``min_tokens``.
        # vLLM 0.30.0's SamplingParams is an ``omit_defaults`` msgspec.Struct
        # with no ``model_fields_set`` -- the earlier pydantic-only provenance
        # check was dead code on this line -- so a resolved 0 is accepted as
        # what it resolves to: an explicit caller override that disables the
        # floor, mirroring the single-frame semantics where
        # MinTokensLogitsProcessor.add_request skips ``min_tokens=0``.
        # NOTE: an offline caller passing a partially-filled SamplingParams
        # (no min_tokens field set) also resolves to 0 and disables the
        # floor; pass the stage default explicitly when a floor is wanted.
        if state.get("min_tokens") is None and sampling_params is not None:
            requested = getattr(sampling_params, "min_tokens", None)
            if requested is None:
                requested = getattr(sampling_params, "min_new_tokens", None)
            if requested is not None:
                state["min_tokens"] = int(requested)
        # The request's remaining output budget caps this segment's frame
        # ceiling: the scheduler truncates the sampled ids at the request limit
        # while the connector concatenates every emitted codec frame, so the
        # codec loop must stop emitting where the engine stops accepting. The
        # stage-resolved codec budget is the ceiling only when the request
        # carries no limit of its own; a smaller request limit tightens it,
        # never the other way round (PR #7929 review).
        if max_tokens_remaining is not None:
            current = _codec_int_param(state, "max_tokens", self._codec_max_tokens)
            ceiling = int(state.get("step") or 0) + max(int(max_tokens_remaining), 0)
            if ceiling < current:
                state["max_tokens"] = ceiling

    @staticmethod
    def _generator_device_key(device: torch.device) -> tuple[str, int | None]:
        idx = device.index
        if idx is None and device.type == "cuda":
            idx = torch.accelerator.current_device_index()
        return (device.type, idx)

    def _request_generator(self, request_id: str, device: torch.device) -> torch.Generator:
        generator = self._request_generators.get(request_id)
        if generator is None:
            request_state = getattr(self, "_request_audio_states", {}).get(request_id, {})
            pool_by_dev = getattr(self, "_retired_generators", None)
            dev_key = self._generator_device_key(device)
            dev_pool = pool_by_dev.get(dev_key) if isinstance(pool_by_dev, dict) else None
            if dev_pool:
                generator = dev_pool.pop()
            else:
                generator = torch.Generator(device=device)
            generator.manual_seed(_codec_int_param(request_state, "codec_seed", self._codec_seed))
            self._request_generators[request_id] = generator
        return generator

    def _codec_sample_setup(
        self,
        request_id: str,
        hidden_state: torch.Tensor,
        history: torch.Tensor,
        request_state: dict,
        step: int,
        min_tokens: int,
        max_tokens: int,
        temperature: float,
    ):
        """Resolve the persistent per-request device state and sampler inputs.

        Shared by the random and greedy boundary samplers, which used to
        re-maintain the device-state dict, the in-place frame-ceiling refresh,
        and the cached ``(min_tokens, temperature, penalty)`` device tuple
        independently. The device state is created once per request and its
        ceiling is refreshed in place -- the host state can tighten it after
        creation, and swapping the tensor would re-capture the per-request
        sampling graph. The input tuple is built once and cached; the greedy
        sampler ignores temperature but fills the slot with a neutral 1.0 so
        both samplers cache one tuple shape.
        """
        device_states = getattr(self, "_request_codec_device_states", None)
        if device_states is None:
            device_states = {}
            self._request_codec_device_states = device_states
        device_state = device_states.get(request_id)
        if device_state is None:
            device_state = make_device_state(
                history,
                step=step,
                max_tokens=max_tokens,
                finished=False,
                full_bins=_codec_full_bins_input(request_state, hidden_state.device),
            )
            device_states[request_id] = device_state
            device_budgets = getattr(self, "_request_codec_device_budgets", None)
            if device_budgets is None:
                device_budgets = {}
                self._request_codec_device_budgets = device_budgets
            device_budgets[request_id] = (device_state, int(max_tokens))
        else:
            # Keep the captured tensor identity stable. The host ceiling cache
            # avoids a redundant device write on every frame; identity guards
            # against a state rebuild for the same request id.
            device_budgets = getattr(self, "_request_codec_device_budgets", None)
            if device_budgets is None:
                device_budgets = {}
                self._request_codec_device_budgets = device_budgets
            cached_budget = device_budgets.get(request_id)
            if cached_budget is None or cached_budget[0] is not device_state or cached_budget[1] != int(max_tokens):
                device_state.max_tokens.fill_(int(max_tokens))
                device_budgets[request_id] = (device_state, int(max_tokens))
        device_inputs_by_request = getattr(self, "_request_codec_device_inputs", None)
        if device_inputs_by_request is None:
            device_inputs_by_request = {}
            self._request_codec_device_inputs = device_inputs_by_request
        device_inputs = device_inputs_by_request.get(request_id)
        if device_inputs is None:
            penalty = _codec_float_param(request_state, "codec_repetition_penalty", self._codec_repetition_penalty)
            shared_inputs = getattr(self, "_shared_codec_device_inputs", None)
            if shared_inputs is None:
                shared_inputs = {}
                self._shared_codec_device_inputs = shared_inputs
            input_key = (int(min_tokens), float(temperature), float(penalty), hidden_state.device)
            device_inputs = shared_inputs.get(input_key)
            if device_inputs is None:
                if len(shared_inputs) >= 64:
                    shared_inputs.clear()
                if hidden_state.is_cuda:
                    flt = index_to_device(
                        [float(temperature), float(penalty)],
                        hidden_state.device,
                        dtype=torch.float32,
                    )
                    device_inputs = (
                        index_to_device([int(min_tokens)], hidden_state.device, dtype=torch.int32),
                        flt[0:1],
                        flt[1:2],
                    )
                else:
                    device_inputs = (
                        torch.tensor([min_tokens], dtype=torch.int32, device=hidden_state.device),
                        torch.tensor([temperature], dtype=torch.float32, device=hidden_state.device),
                        torch.tensor([penalty], dtype=torch.float32, device=hidden_state.device),
                    )
                shared_inputs[input_key] = device_inputs
            device_inputs_by_request[request_id] = device_inputs
        # Compile the codec prelude kernel before this request decodes, so a
        # compile failure latches the eager chain outside any graph capture.
        # An eager-only configuration never touches the kernel: after a
        # CANN/torch_npu upgrade a broken kernel may fault the device instead
        # of raising, which would defeat the switch.
        warmup_fused_prelude(hidden_state.device, enabled=self._codec_fused_prelude)
        warmup_fused_tail(hidden_state.device, enabled=self._codec_fused_tail)
        return device_state, device_inputs, device_states

    def _sample_audio_code(
        self,
        hidden_state: torch.Tensor,
        history: torch.Tensor,
        request_id: str,
        step: int,
        eos_window_masked: bool = False,
        logits: torch.Tensor | None = None,
    ) -> TalkerCodecSampleResult:
        request_state = getattr(self, "_request_audio_states", {}).get(request_id, {})
        device_state, device_inputs, device_states = self._codec_sample_setup(
            request_id,
            hidden_state,
            history,
            request_state,
            step,
            min_tokens=_codec_int_param(request_state, "min_tokens", self._codec_min_tokens),
            max_tokens=_codec_int_param(request_state, "max_tokens", self._codec_max_tokens),
            temperature=_codec_float_param(request_state, "codec_temperature", self._codec_temperature),
        )
        min_tokens_tensor, temperature_tensor, penalty_tensor = device_inputs
        eos_id = self._codec_eos_id
        # The K-frame path projects all of the step's rows in one call and
        # hands each row its slice; the single-frame path still projects
        # here, so the default keeps that behaviour.
        logits = prepare_codec_logits(
            self.head_code[0](hidden_state).float() if logits is None else logits,
            device_state,
            min_tokens_tensor,
            temperature_tensor,
            penalty_tensor,
            eos_token_id=eos_id,
            # top-k/top-p stay host-side constants: they branch the sampler at
            # capture time, and the per-request sampling graph bakes in this
            # request's pinned values from its own state.
            top_k=_codec_int_param(request_state, "codec_top_k", self._codec_top_k),
            top_p=_codec_float_param(request_state, "codec_top_p", self._codec_top_p),
            min_p=_codec_float_param(request_state, "codec_min_p", 0.0),
            min_tokens_stop_ids=_codec_stop_ids(request_state),
            frequency_penalty=_codec_float_param(request_state, "codec_frequency_penalty", 0.0),
            presence_penalty=_codec_float_param(request_state, "codec_presence_penalty", 0.0),
            eos_window_masked=eos_window_masked,
            fused_prelude=self._codec_fused_prelude,
            fused_tail=self._codec_fused_tail,
        )
        probabilities = torch.softmax(logits, dim=-1)
        sampled = torch.multinomial(
            probabilities,
            num_samples=1,
            generator=self._request_generator(request_id, probabilities.device),
        ).reshape(())
        result = codec_sample_result(
            device_state,
            sampled,
            eos_token_id=eos_id,
            ignore_eos=_codec_bool_param(request_state, "codec_ignore_eos", False),
            stop_token_ids=_codec_stop_ids(request_state),
        )
        device_states[request_id] = result.state
        return result

    def _sample_audio_code_greedy(
        self,
        hidden_state: torch.Tensor,
        history: torch.Tensor,
        request_id: str,
        step: int,
        min_tokens: int,
        max_tokens: int,
        eos_window_masked: bool = False,
        logits: torch.Tensor | None = None,
    ) -> TalkerCodecSampleResult:
        """Run the greedy codec boundary while keeping sampler state on device.

        Returns the full sample result so the host stop routing consumes the
        device-side finished/emit decision instead of recomputing it. The host
        still reads ``sampled.item()`` for the connector payload; removing that
        sync requires a runner/connector state refactor and is not hidden here.
        """
        request_state = getattr(self, "_request_audio_states", {}).get(request_id, {})
        device_state, device_inputs, device_states = self._codec_sample_setup(
            request_id,
            hidden_state,
            history,
            request_state,
            step,
            min_tokens=min_tokens,
            max_tokens=max_tokens,
            temperature=1.0,
        )
        min_tokens_tensor, _, penalty_tensor = device_inputs
        result = greedy_codec_sample(
            self.head_code[0](hidden_state).float() if logits is None else logits,
            device_state,
            min_tokens_tensor,
            penalty_tensor,
            eos_token_id=self._codec_eos_id,
            min_tokens_stop_ids=_codec_stop_ids(request_state),
            frequency_penalty=_codec_float_param(request_state, "codec_frequency_penalty", 0.0),
            presence_penalty=_codec_float_param(request_state, "codec_presence_penalty", 0.0),
            ignore_eos=_codec_bool_param(request_state, "codec_ignore_eos", False),
            eos_window_masked=eos_window_masked,
            stop_token_ids=_codec_stop_ids(request_state),
        )
        device_states[request_id] = result.state
        return result

    def _sample_audio_code_host(
        self,
        hidden_state: torch.Tensor,
        history: torch.Tensor,
        request_id: str,
        request_state: dict[str, Any],
        step: int,
        min_tokens: int,
        max_tokens: int,
        eos_window_masked: bool = False,
        lg_dev: torch.Tensor | None = None,
    ) -> tuple[int, bool, bool]:
        """Host-side codec boundary sampling.

        Device work per frame: one head_code Linear plus a single D2H of the
        raw logits row (~26KB at the codec vocab). Stop censoring, repetition
        / frequency / presence penalties, temperature, min_p, top-k, top-p,
        the multinomial draw and the eos/stop/limit transition all run on
        host scalars, replacing the per-frame eager micro-kernel chain (and
        its packed.cpu() sync) that the device samplers drive.

        ``lg_dev`` optionally carries the row projected by the caller, on
        either the host or the device. Otherwise submit the head here.

        The draw uses a per-request python random.Random seeded from the
        same codec_seed the device path derives its NPU generator from: the
        stream is deterministic per (request, seed) but not bit-identical to
        the NPU multinomial sequence. Greedy (temperature==0) is an argmax
        over the same penalized logits and stays bit-identical by
        construction.
        """
        if not getattr(self, "_host_codec_sample_logged", False):
            self._host_codec_sample_logged = True
            logger.info("[host-sample] host-side codec sampling armed")
        states = getattr(self, "_request_host_codec_states", None)
        if states is None:
            states = {}
            self._request_host_codec_states = states
        hstate = states.get(request_id)
        if hstate is None:
            # A fresh request seeds its own draw stream; hstate carries the
            # generator for the rest of the request's lifetime.
            seed = _codec_int_param(request_state, "codec_seed", self._codec_seed)
            generator = random.Random(int(seed))
            window: list[int] = []
            if isinstance(history, torch.Tensor) and history.numel() > 0:
                window = [int(t) for t in history.detach().to(torch.long).reshape(-1).cpu().tolist()]
                window = window[-HISTORY_WINDOW:]
            bins: dict[int, int] = {}
            initial_bins = _codec_full_bins_input(request_state, hidden_state.device)
            if isinstance(initial_bins, torch.Tensor) and initial_bins.numel() > 0:
                for tid, count in zip(
                    range(int(initial_bins.numel())),
                    initial_bins.detach().to(torch.long).reshape(-1).cpu().tolist(),
                ):
                    if count:
                        bins[int(tid)] = int(count)
            hstate = {
                "history": window,
                "step": int(step),
                "finished": False,
                "bins": bins,
                "generator": generator,
                "condition_seq": request_state.get("host_condition_seq"),
            }
            states[request_id] = hstate
        # Resolve knobs once per request, same sources as the device
        # samplers; the engine fixes sampling params when the request is
        # created, so re-reading request_state every frame is pure overhead.
        params = hstate.get("params")
        if params is None:
            eos_token_id = int(self._codec_eos_id)
            min_tokens_stop_ids = _codec_stop_ids(request_state)
            stop_ids = tuple(dict.fromkeys((eos_token_id, *min_tokens_stop_ids)))
            temperature = _codec_float_param(request_state, "codec_temperature", self._codec_temperature)
            top_k = _codec_int_param(request_state, "codec_top_k", self._codec_top_k)
            top_p = _codec_float_param(request_state, "codec_top_p", self._codec_top_p)
            min_p = _codec_float_param(request_state, "codec_min_p", 0.0)
            repetition_penalty = _codec_float_param(
                request_state, "codec_repetition_penalty", self._codec_repetition_penalty
            )
            frequency_penalty = _codec_float_param(request_state, "codec_frequency_penalty", 0.0)
            presence_penalty = _codec_float_param(request_state, "codec_presence_penalty", 0.0)
            ignore_eos = _codec_bool_param(request_state, "codec_ignore_eos", False)
            params = (
                stop_ids,
                eos_token_id,
                min_tokens_stop_ids,
                temperature,
                top_k,
                top_p,
                min_p,
                repetition_penalty,
                frequency_penalty,
                presence_penalty,
                ignore_eos,
            )
            hstate["params"] = params
        (
            stop_ids,
            eos_token_id,
            min_tokens_stop_ids,
            temperature,
            top_k,
            top_p,
            min_p,
            repetition_penalty,
            frequency_penalty,
            presence_penalty,
            ignore_eos,
        ) = params
        # The frame loop advances state["step"] (and passes it here) in
        # lockstep with the device state's own counter, so trust the caller.
        hstate["step"] = int(step)
        # A CPU row was already transferred with the rest of the batch.
        # Standalone callers still project or transfer one row here.
        lg = (
            (lg_dev if lg_dev is not None else self.head_code[0](hidden_state).float().reshape(-1).detach())
            .cpu()
            .numpy()
        )
        # Engine step 3-4: stop censoring before any penalty.
        if eos_window_masked or hstate["step"] < int(min_tokens):
            lg[list(stop_ids)] = -np.inf
        # Engine step 6a: repetition penalty over the history window.
        hist = hstate["history"]
        if repetition_penalty != 1.0 and hist:
            counts: dict[int, int] = {}
            for tid in hist:
                counts[tid] = counts.get(tid, 0) + 1
            for tid, count in counts.items():
                alpha = repetition_penalty**count
                value = float(lg[tid])
                lg[tid] = value / alpha if value >= 0 else value * alpha
        # Engine steps 6b/6c: whole-stream frequency and presence penalties.
        bins = hstate["bins"]
        if frequency_penalty and bins:
            for tid, count in bins.items():
                lg[tid] = float(lg[tid]) - frequency_penalty * count
        if presence_penalty and bins:
            for tid in bins:
                lg[tid] = float(lg[tid]) - presence_penalty
        # Engine steps 7b-7d and the draw (or the greedy argmax).
        if temperature == 0.0:
            sampled_id = int(np.argmax(lg))
        else:
            lg = lg / temperature
            if min_p > 0.0:
                probs = np.exp(lg - lg.max())
                probs /= probs.sum()
                threshold = probs.max() * min_p
                lg[probs < threshold] = -np.inf
            if top_k == 100 and lg.size >= 4096:
                sample = lg[::16]
                floor = np.partition(sample, -16)[-16]
                possible = np.flatnonzero(lg >= floor)
                if possible.size >= top_k:
                    shortlist = lg[possible]
                    threshold = np.partition(shortlist, -top_k)[-top_k]
                    cand = possible[(shortlist >= threshold) & (shortlist > -np.inf)]
                else:
                    threshold = np.partition(lg, -top_k)[-top_k]
                    cand = np.flatnonzero((lg >= threshold) & (lg > -np.inf))
            else:
                if 0 < top_k < lg.size:
                    threshold = np.partition(lg, -int(top_k))[-int(top_k)]
                    lg[lg < threshold] = -np.inf
                cand = np.flatnonzero(lg > -np.inf)
            sub = lg[cand]
            if 0.0 < float(top_p) < 1.0:
                order = np.argsort(sub)
                p_sorted = np.exp(sub[order] - sub[order][-1])
                p_sorted /= p_sorted.sum()
                cumulative = p_sorted.cumsum()
                remove = cumulative <= (1.0 - float(top_p))
                remove[-1] = False
                keep = ~remove
                cand = cand[order[keep]]
                probs = p_sorted[keep]
            else:
                probs = np.exp(sub - sub.max())
                probs /= probs.sum()
            probs /= probs.sum()
            r = hstate["generator"].random()
            j = int(np.searchsorted(probs.cumsum(), r, side="right"))
            if j >= probs.size:
                j = probs.size - 1
            sampled_id = int(cand[j])
        # eos/stop/limit transition mirroring _classify_stop +
        # _advance_classified (single source of the emit decision).
        is_eos = (not ignore_eos) and sampled_id == eos_token_id
        is_stop = any(sampled_id == int(token_id) for token_id in min_tokens_stop_ids)
        active = not hstate["finished"]
        next_step = hstate["step"] + 1 if active else hstate["step"]
        reached_limit = active and next_step >= int(max_tokens)
        finished = hstate["finished"] or is_eos or is_stop or reached_limit
        emit = active and not is_eos and not is_stop and not reached_limit
        hstate["step"] = next_step
        hstate["finished"] = finished
        if emit:
            hist.append(sampled_id)
            if len(hist) > HISTORY_WINDOW:
                del hist[: len(hist) - HISTORY_WINDOW]
            if frequency_penalty or presence_penalty:
                bins[sampled_id] = bins.get(sampled_id, 0) + 1
        return sampled_id, finished, emit

    def _reset_host_codec_segment(self, request_id: str, condition_seq: int, *, new_turn: bool) -> None:
        host_states = getattr(self, "_request_host_codec_states", None)
        state = host_states.get(request_id) if host_states is not None else None
        if state is None or state["condition_seq"] == condition_seq:
            return
        # K-step keeps host sampling state for the request, across native
        # duplex conditions. Codec EOS stops the current condition only.
        # Keep the seeded draw stream and within-turn repetition history.
        state["finished"] = False
        state["step"] = 0
        state["condition_seq"] = condition_seq
        state.pop("params", None)
        if new_turn:
            state["history"].clear()
            state["bins"].clear()

    def _step_constants(self, hidden: torch.Tensor):
        """Constant per-step tensors, cached per (device, dtype).

        These never change and downstream consumers only read them, so the
        per-step H2D copies from ``new_tensor``/``torch.tensor`` are avoidable.
        """
        cache = getattr(self, "_step_constants_cache", None)
        key = (hidden.device, hidden.dtype)
        if cache is None or cache[0] != key:
            neg_inf = float("-inf")
            cache = (
                key,
                (
                    hidden.new_tensor([0.0, neg_inf]),
                    hidden.new_tensor([neg_inf, 0.0]),
                    torch.tensor(False, dtype=torch.bool),
                    torch.tensor(True, dtype=torch.bool),
                    hidden.new_empty((0, 1), dtype=torch.long),
                ),
            )
            self._step_constants_cache = cache
            self._host_sample_empty_delta = torch.empty((0, 1), dtype=torch.long)
        return cache[1]

    def set_batch_stop_logits(self, logits: torch.Tensor | None) -> None:
        self.batch_stop_logits = logits

    @staticmethod
    def _merge_frame_finished(flags: list[torch.Tensor]) -> torch.Tensor:
        """OR the per-frame terminal flags without forcing a device sync.

        ``make_omni_output`` reports the flag on the frame that ended the codec
        sequence and reports ``False`` for every frame after it, so the step's
        answer is the OR. The flags are device tensors on the device-state
        path and CPU constants on the native-sampler path, and one step can
        produce both --
        the frame that finishes samples on device, the frames after it take the
        early return and get the CPU constant. Reading the CPU ones costs
        nothing; the device ones are OR'd on device and travel out in the
        runner's single coalesced D2H.
        """
        merged: torch.Tensor | None = None
        for flag in flags:
            if flag.device.type == "cpu":
                if bool(flag.reshape(()).item()):
                    return flag
                continue
            flag = flag.reshape(1)
            merged = flag if merged is None else torch.logical_or(merged, flag)
        if merged is None:
            return flags[-1]
        return merged.reshape(())

    def on_requests_finished(self, finished_req_ids: set[str] | list[str]) -> None:
        self._deferred_cleanup_ids.update(str(req_id) for req_id in finished_req_ids)
        # Not deferred: the runner frees the slots right after this hook, and a
        # request id resubmitted in the same step must start a fresh generator.
        sampler = getattr(self, "_mrv2_sampler", None)
        if sampler is not None:
            sampler.forget_requests(finished_req_ids)
        if current_omni_platform.is_npu():
            # FULL replay skips forward(). Release request state before the
            # runner can reuse the request slot in this step.
            self._flush_deferred_cleanup()

    def _flush_deferred_cleanup(self) -> None:
        """Drop every per-request cache a finished request left behind.

        The sampler's own caches belong here as much as the codec history does:
        ``_request_codec_device_states`` carries the step counter and the
        penalty window the EOS mask is derived from, and
        ``_request_codec_device_inputs`` carries the ``min_tokens`` copied at
        first use. ``_request_codec_history`` carries the confirmed K-step
        frames streaming prompt recompute reads. Leaving them behind means a
        recycled request id resumes with another request's counters -- the EOS
        mask then holds or lifts at the wrong frame, and
        ``_request_generators`` leaks a generator per request on top of that.
        All of them key off the same request id, so they are dropped together
        with the rest.
        """
        request_audio_states = getattr(self, "_request_audio_states", {})
        request_condition_states = getattr(self, "_request_condition_states", {})
        codec_device_states = getattr(self, "_request_codec_device_states", None)
        codec_device_inputs = getattr(self, "_request_codec_device_inputs", None)
        codec_histories = getattr(self, "_request_codec_history", None)
        request_generators = getattr(self, "_request_generators", None)
        for request_id in getattr(self, "_deferred_cleanup_ids", ()):
            request_audio_states.pop(request_id, None)
            request_condition_states.pop(request_id, None)
            if isinstance(codec_device_states, dict):
                codec_device_states.pop(request_id, None)
            if isinstance(codec_device_inputs, dict):
                codec_device_inputs.pop(request_id, None)
            codec_device_budgets = getattr(self, "_request_codec_device_budgets", None)
            if isinstance(codec_device_budgets, dict):
                codec_device_budgets.pop(request_id, None)
            if isinstance(codec_histories, dict):
                codec_histories.pop(request_id, None)
            if isinstance(request_generators, dict):
                retired_gen = request_generators.pop(request_id, None)
                if isinstance(retired_gen, torch.Generator):
                    pool_by_dev = getattr(self, "_retired_generators", None)
                    if pool_by_dev is None:
                        pool_by_dev = self._retired_generators = {}
                    dev_pool = pool_by_dev.setdefault(self._generator_device_key(retired_gen.device), [])
                    if len(dev_pool) < 64:
                        dev_pool.append(retired_gen)
            host_codec_states = getattr(self, "_request_host_codec_states", None)
            if isinstance(host_codec_states, dict):
                host_codec_states.pop(request_id, None)
            bank = getattr(self, "_cuda_kstep_request_bank", None)
            if bank is not None:
                bank.release(request_id)
            bindings = getattr(self, "_cuda_kstep_rng_bindings", {})
            for slot, identity in list(bindings.items()):
                if identity[0] == request_id:
                    del bindings[slot]
        pending = getattr(self, "_kstep_pending_packed", None)
        if pending:
            self._kstep_pending_packed = [item for item in pending if item.request_id not in self._deferred_cleanup_ids]
        self._deferred_cleanup_ids.clear()

    def _dummy_hidden_states(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor | None,
        inputs_embeds: torch.Tensor | None,
    ) -> torch.Tensor:
        """Shape-correct zero tensor for vllm KV cache profiling.

        vllm's gpu_model_runner._dummy_run takes forward()'s return value as
        ``hidden_states`` and does ``hidden_states[logit_indices_device]``;
        returning None on the dummy path crashes with
        ``TypeError: 'NoneType' object is not subscriptable``.
        """
        for ref in (input_ids, positions, inputs_embeds):
            if isinstance(ref, torch.Tensor):
                num_tokens = int(ref.shape[0]) if ref.ndim >= 1 else 1
                device = ref.device
                break
        else:
            num_tokens = 1
            device = current_omni_platform.get_torch_device()
        hidden_size = int(getattr(self, "_hidden_size", 768) or 768)
        return torch.zeros((num_tokens, hidden_size), device=device, dtype=torch.bfloat16)

    def forward(
        self,
        input_ids=None,
        positions=None,
        intermediate_tensors=None,
        inputs_embeds=None,
        **kwargs,
    ):
        self._flush_deferred_cleanup()
        if input_ids is None and inputs_embeds is None:
            return self._dummy_hidden_states(input_ids, positions, inputs_embeds)
        backbone = getattr(self, "_native_backbone_graphs", None)
        if backbone is not None and input_ids is None and intermediate_tensors is None and inputs_embeds is not None:
            output = backbone.forward(self.tts_model, positions, inputs_embeds)
            if output is not None:
                return output
        return self.tts_model(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
        )

    @staticmethod
    def _live_output_meta(infos: Sequence[Any]) -> dict[str, list[torch.Tensor]]:
        """/v1/live/sessions rows: tts2code2wav_async_chunk flushes each unit
        and resets Token2Wav at a turn end."""
        live_infos = [info.get("minicpmo_live") if isinstance(info, dict) else None for info in infos]
        if not any(isinstance(live, Mapping) for live in live_infos):
            return {}
        return {
            "minicpmo_live": [torch.tensor(isinstance(live, Mapping), dtype=torch.bool) for live in live_infos],
            "live_turn_end": [
                torch.tensor(isinstance(live, Mapping) and bool(live.get("turn_end")), dtype=torch.bool)
                for live in live_infos
            ],
        }

    def _kstep_quiet_run_closes(self, state: dict, confirmed: list[int] | None) -> bool:
        """Whether the until-silent drain has gathered enough quiet frames.

        The single until-silent judgement: the trailing ``step`` confirmed
        codec codes are split into silent/quiet runs, and the condition closes
        once the quiet run reaches ``_TURN_END_QUIET_STOP_FRAMES``. The
        frame-loop gate and flush_kstep_pending's committed-history re-check
        share it so the two copies cannot drift apart.
        """
        if int(state.get("turn_end_drain") or _DRAIN_NONE) != _DRAIN_UNTIL_SILENT:
            return False
        step = _codec_int_param(state, "step", 0)
        confirmed = confirmed if confirmed is not None else []
        _, quiet_run = _trailing_code_runs(
            step, confirmed[-step:] if step > 0 else [], self.silent_codec_ids, self.quiet_codec_ids
        )
        return quiet_run >= _TURN_END_QUIET_STOP_FRAMES

    def flush_kstep_pending(self) -> None:
        """Commit sampled rows before the next frame reads host-side state."""
        _flush_prefill_kstep_async(self)
        pending = getattr(self, "_kstep_pending_packed", None)
        if not pending:
            return
        self._kstep_pending_packed = []
        stacked = torch.stack([item.packed for item in pending])
        if stacked.is_cuda:
            n_rows = int(stacked.shape[0])
            pinned = getattr(self, "_kstep_pending_pinned", None)
            if pinned is None or pinned.shape[0] < n_rows or pinned.dtype != stacked.dtype:
                pinned = torch.empty((max(n_rows, 32), 3), dtype=stacked.dtype, pin_memory=True)
                self._kstep_pending_pinned = pinned
            host_view = pinned[:n_rows]
            host_view.copy_(stacked, non_blocking=False)
            packed_host = host_view.tolist()
        else:
            packed_host = stacked.cpu().tolist()
        for item, (sampled_id, finished, emit) in zip(pending, packed_host):
            request_id = item.request_id
            state = item.state
            info = item.info
            deltas = item.deltas
            index = item.delta_slot
            stop_rows = item.stop_rows
            terminal_flags = item.terminal_flags
            stop_slot = item.stop_slot
            row_stop = item.row_stop
            flag_true = item.flag_true
            if (
                request_id in getattr(self, "_deferred_cleanup_ids", ())
                or self._request_audio_states.get(request_id) is not state
            ):
                continue
            sampled_1d = item.packed[:1]
            stop = self._commit_kstep_sample(request_id, state, info, int(sampled_id), sampled_1d, finished, emit)
            if emit and deltas is not None:
                deltas[index] = sampled_1d.reshape(1, 1)
            if emit and stop and stop_rows is not None and terminal_flags is not None:
                stop_rows[stop_slot] = row_stop
                terminal_flags[stop_slot] = flag_true

    def _commit_kstep_sample(
        self,
        request_id: str,
        state: dict,
        info: dict | None,
        sampled_id: int,
        sampled_1d: torch.Tensor,
        finished: int,
        emit: int,
    ) -> bool:
        """Commit a validated sample. A host-side stop still emits the detecting frame."""
        full_ids = state.get("codec_full_ids")
        if isinstance(full_ids, list):
            full_ids.append(sampled_id)
        stop = bool(finished) or _codec_repetition_detected(state)
        state["finished"] = stop
        if not emit:
            return stop

        audio_codes = info.get("audio_codes") if info is not None else None
        codes = audio_codes.get("accumulated") if isinstance(audio_codes, dict) else None
        if not isinstance(codes, torch.Tensor):
            codes = self._codec_frame_history(info or {}, state, sampled_1d.device)
        elif codes.device != sampled_1d.device or codes.dtype != torch.long or codes.ndim != 1:
            codes = codes.to(device=sampled_1d.device, dtype=torch.long).reshape(-1)
        state["codes"] = torch.cat((codes[-(HISTORY_WINDOW - 1) :], sampled_1d))
        state["last_code"] = sampled_id
        state["_kstep_last_code"] = sampled_1d
        if isinstance(audio_codes, dict):
            audio_codes["accumulated"] = state["codes"]
        histories = getattr(self, "_request_codec_history", None)
        if not isinstance(histories, dict):
            histories = self._request_codec_history = {}
        confirmed = histories.setdefault(request_id, [])
        confirmed.append(sampled_id)
        del confirmed[:-_DUPLEX_TURN_END_CODEC_TOKENS]
        if not stop and self._kstep_quiet_run_closes(state, confirmed):
            state["finished"] = True
            return True
        return stop

    @staticmethod
    def finalize_multimodal_outputs_from_cpu_snapshot(outputs):
        if not isinstance(outputs, dict):
            return outputs
        codes = outputs.get("codes", {})
        audio = codes.get("audio") if isinstance(codes, dict) else None
        if isinstance(audio, torch.Tensor) and audio.ndim == 3:
            # Restore the existing per-request shape and scalar flag contract
            # at the output boundary, after the batch copy has completed.
            meta = outputs.get("meta")
            missing = [
                key
                for key in ("codec_frame_valid", "finished")
                if not isinstance(meta, dict) or not isinstance(meta.get(key), torch.Tensor)
            ]
            if missing:
                raise RuntimeError(
                    "MiniCPM-o Talker batched codec output needs batched tensors in "
                    f"meta[{', '.join(missing)}] (see make_omni_output batch_codec_output)"
                )
            outputs = dict(outputs)
            outputs["codes"] = {**codes, "audio": list(audio.unbind(0))}
            meta = dict(meta)
            for key in ("codec_frame_valid", "finished"):
                meta[key] = list(meta[key].unbind(0))
            outputs["meta"] = meta
        return outputs

    def compute_logits(self, hidden_states, *args, **kwargs):
        if not isinstance(hidden_states, torch.Tensor):
            return None
        if self._k_step_frames > 0:
            # K-step: the codec stream was already sampled in-model, one frame
            # per replay, so this head carries no codec information at all.
            # All it decides is stop/continue per scheduled position, over a
            # two-id vocabulary -- continue (0) and stop (1) -- which is what
            # the stage's ``stop_token_ids: [1]`` names. merge_frame_outputs
            # publishes this step's rows in logits_indices order; a step with
            # none gets zeros, whose argmax is 0 and therefore "continue".
            if self.batch_stop_logits is None:
                return torch.zeros(
                    hidden_states.shape[0],
                    2,
                    device=hidden_states.device,
                    dtype=torch.float32,
                )
            logits = self.batch_stop_logits
            self.batch_stop_logits = None
            return logits
        if hidden_states.numel() == 0:
            return hidden_states.new_empty((0, int(self._num_audio_tokens)))
        # Non-K-step: the real codec head. vLLM samples the codec stream here,
        # and the stage's stop_token_ids ends the request when it produces it.
        return self.head_code[0](hidden_states).float()

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
        return self._load_native_weights(weights)

    def _load_native_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded: set[str] = set()
        backbone_weights: list[tuple[str, torch.Tensor]] = []
        direct_params = dict(self.named_parameters())
        head_g = head_v = None

        for name, tensor in weights:
            if not name.startswith("tts."):
                continue
            stripped = name[len("tts.") :]
            if stripped.startswith("model."):
                backbone_weights.append((stripped[len("model.") :], tensor))
                continue
            if stripped == "head_code.0.parametrizations.weight.original0":
                head_g = tensor
                continue
            if stripped == "head_code.0.parametrizations.weight.original1":
                head_v = tensor
                continue
            target = stripped
            parameter = direct_params.get(target)
            if parameter is None:
                continue
            parameter.data.copy_(tensor.to(device=parameter.device, dtype=parameter.dtype))
            loaded.add(target)

        for name in self.tts_model.load_weights(backbone_weights):
            loaded.add(f"tts_model.{name}")

        if head_g is None or head_v is None:
            raise ValueError("MiniCPM-o checkpoint is missing weight-norm Talker head parameters")
        restored = _restore_weight_norm_weight(head_g, head_v)
        self.head_code[0].weight.data.copy_(
            restored.to(
                device=self.head_code[0].weight.device,
                dtype=self.head_code[0].weight.dtype,
            )
        )
        loaded.add("head_code.0.weight")
        return loaded

    def get_input_embeddings(self, input_ids, multimodal_embeddings=None, **kwargs):
        del multimodal_embeddings
        # Decode tokens live in the codec table. Prefill overwrites these
        # embeddings in preprocess with emb_text + projected thinker hidden.
        weight = self.emb_code[0].weight
        # Async speculative steps book draft slots as -1 placeholders until
        # the previous step is sampled; the codec table is far smaller than
        # the Thinker vocab, so the lookup would trip an index assert.
        # Redirect only the placeholder rows: any other out-of-range id is a
        # real bug and must stay visible to the embedding's index check
        # instead of being clamped into a wrong-but-valid table row. The
        # device-side where keeps this off the host-sync path.
        if weight.numel() and input_ids.numel():
            input_ids = torch.where(input_ids == -1, torch.zeros_like(input_ids), input_ids)
        return self.emb_code[0](input_ids)

    def embed_input_ids(self, input_ids, **kwargs):
        return self.get_input_embeddings(input_ids, **kwargs)
