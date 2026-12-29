# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""MiniCPM-o 4.5 full-duplex model plugin: engine policy and session policy in one class.

Engine policy (scheduler token budget, resumable Stage0 prompt, listen
decision) and session policy (client config validation, reference-audio
resolution, per-stage sampling knobs) both run engine-side, so one class owns
them. Client-supplied media URIs are resolved here through the media
connector; workers only ever receive normalized PCM payloads.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import threading
from binascii import Error as BinasciiError
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from functools import lru_cache, partial
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from tokenizers import Tokenizer
from transformers.image_processing_base import ImageProcessingMixin
from vllm.config import CUDAGraphMode
from vllm.logger import init_logger
from vllm.multimodal.image import open_image
from vllm.multimodal.media import MediaConnector
from vllm.sampling_params import RequestOutputKind, SamplingParams

from vllm_omni.engine.duplex.config import DuplexCapabilities, DuplexSessionConfig
from vllm_omni.engine.duplex.contracts import (
    DuplexAppendPlan,
    DuplexFence,
    DuplexOutputAction,
    DuplexOutputDecision,
)
from vllm_omni.engine.duplex.intermediate import build_duplex_append_prompt
from vllm_omni.engine.duplex.plugin import (
    DefaultDuplexModelSessionState,
    DuplexModelPlugin,
    DuplexRuntimeConfigError,
    DuplexUnitOutputs,
    EncodeAudio,
    copy_sampling_field,
    reject_changed_runtime_value,
    reject_private_runtime_keys,
)
from vllm_omni.engine.duplex.plugin import clone_sampling_param as _fast_clone_sampling_params
from vllm_omni.model_executor.common.duplex.payload import decode_pcm_f32le_payload, payload_audio
from vllm_omni.model_executor.common.duplex.payload import payload_sample_count as _duplex_pcm_sample_count
from vllm_omni.model_executor.common.request_outputs import coerce_int as _coerce_int
from vllm_omni.model_executor.common.request_outputs import coerce_int_list as _coerce_int_list
from vllm_omni.model_executor.common.request_outputs import first_completion as _first_completion
from vllm_omni.model_executor.common.request_outputs import multimodal_output as _multimodal_output
from vllm_omni.model_executor.models.minicpmo_4_5.config import (
    COLOCATED_NPU_DUPLEX_KEY,
    COLOCATED_NPU_DUPLEX_PLACEMENT_KEY,
    MiniCPMODuplexPlacement,
    supports_colocated_npu_duplex_preparation,
)
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.capabilities import (
    minicpmo45_native_capabilities,
)
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.data_plane import (
    MiniCPMO45DataPlaneSession,
    _lookup_special_token_id,
    is_last_tts_chunk,
)
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.input import MiniCPMO45PcmAppendBuffer
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.policy import (
    APPEND_TEXT_TOKEN_IDS_KEY,
    INTERRUPTION_KEY,
    MiniCPMO45DuplexPolicy,
    MiniCPMO45DuplexWindowConfig,
)
from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_code2wav import (
    load_default_prompt_audio,
)
from vllm_omni.platforms import current_omni_platform
from vllm_omni.utils.base64_utils import b64decode, b64encode

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase
    from vllm.config import ModelConfig

    from vllm_omni.config.omni_config import StageConfigType
    from vllm_omni.config.stage_config import PipelineConfig

logger = init_logger(__name__)


@dataclass(slots=True)
class MiniCPMO45ServingSessionState(DefaultDuplexModelSessionState):
    """Mutable model-owned state of one MiniCPM duplex session (owned by the session runner).

    The runner-facing flag contract lives on ``DefaultDuplexModelSessionState``;
    MiniCPM-o only binds its ~1 s PCM unit buffer.
    """

    audio_buffer: MiniCPMO45PcmAppendBuffer = field(default_factory=MiniCPMO45PcmAppendBuffer)


_DUPLEX_CHUNK_SAMPLES = 16000
_DUPLEX_SAMPLES_PER_AUDIO_TOKEN = 1600
# <image> + 64 resampler embeddings + </image> per frame (max_slice_nums=1),
# matching MiniCPMO45DuplexPolicy.VISION_TOKENS_PER_FRAME.
_DUPLEX_VISION_TOKENS_PER_FRAME = 66
# Official stacked pair uses max_slice_nums=[2, 1]: the current frame is HD
# sliced (1 source + 2 patches on 960x540) and the composite is not.
_DUPLEX_HD_SLICES_PER_BASE_FRAME = 3
# How many blocks that slicing costs depends on the frame, and at
# ``max_slice_nums=2`` the processor's grid search has only two outcomes.
# ``MiniCPMVImageProcessor.get_sliced_grid`` takes
# ``multiple = min(ceil(w * h / scale_resolution**2), max_slice_nums)`` and
# returns no grid at all for ``multiple <= 1``; at 2 the only candidate split
# is 2, so a frame is either unsliced or a 2-cell grid. One normalization tile
# is therefore the whole decision -- but ``scale_resolution`` is the
# checkpoint's, not a constant, so it is read from the model rather than
# assumed.

#: Identifies the cached tokenizer for one deployment. Subclasses that reuse
#: ``_tokenizers`` must look it up under this key, not a path of their own.
TOKENIZER_KEY = "duplex_tokenizer_key"

PRIVATE_RUNTIME_CONFIG_KEYS = frozenset(
    {
        "duplex_stage_sampling_params",
        "duplex_stage_max_tokens",
        "duplex_stage0_max_tokens",
        "duplex_scheduler_token_id",
        "duplex_listen_prob_scale",
        "duplex_listen_top_k",
        "duplex_keep_listen_on_speech",
        TOKENIZER_KEY,
        "duplex_vision_tile_pixels",
        "duplex_first_append_context_tokens",
        "ref_audio_data",
        "duplex_default_reference",
        "ref_audio_format",
        "ref_audio_sample_rate_hz",
        "initial_user_text",
        APPEND_TEXT_TOKEN_IDS_KEY,
        "duplex_window_config",
        "duplex_window_prefix_tokens",
        "duplex_window_suffix_token_ids",
        "duplex_window_previous_marker_token_ids",
        "duplex_window_special_token_ids",
        "duplex_boundary_token_ids",
    }
)


class MiniCPMO45ClientRuntimeConfigError(DuplexRuntimeConfigError):
    pass


# ---- engine policy helpers: scheduler token budget ----


def _duplex_frames(payload: object) -> list[str]:
    if not isinstance(payload, dict):
        return []
    frames = payload.get("video_frames")
    if not isinstance(frames, list):
        return []
    return [frame for frame in frames if isinstance(frame, str) and frame]


def _duplex_base_frame_blocks(frame: str, tile_pixels: int | None) -> int:
    """Blocks the HD-sliced frame of a stacked pair costs, read from the frame.

    Wire format is the one Stage0 decodes: bare base64 JPEG/PNG, and only the
    header is parsed -- the pixels are the worker's job.

    Every uncertainty resolves to the sliced count, because the two directions
    are not symmetric. Over-reserving wastes scheduler slots. Under-reserving
    hands the worker fewer prompt slots than it has embeddings, and
    ``MiniCPMO45OmniModel`` then drops the tail of the unit with a warning
    rather than failing, which is silent audio loss.
    """
    if tile_pixels is None:
        return _DUPLEX_HD_SLICES_PER_BASE_FRAME

    from io import BytesIO

    from PIL import Image

    try:
        raw = b64decode(frame, validate=True)
        with open_image(BytesIO(raw)) as image:
            width, height = image.size
    except (BinasciiError, ValueError, OSError, Image.DecompressionBombError):
        return _DUPLEX_HD_SLICES_PER_BASE_FRAME
    if width * height <= tile_pixels:
        return 1
    return _DUPLEX_HD_SLICES_PER_BASE_FRAME


def _duplex_vision_tile_pixels(runtime_config: object) -> int | None:
    """Area of the tile this model normalizes a frame to, or ``None`` if unknown."""
    if not isinstance(runtime_config, dict):
        return None
    value = runtime_config.get("duplex_vision_tile_pixels")
    return value if isinstance(value, int) and value > 0 else None


def _duplex_vision_tokens(payload: object, *, tile_pixels: int | None = None) -> int:
    """Scheduler slots for this append's camera track.

    Audio is never stacked: a unit still carries one second of soundtrack.
    ``stack_frames`` only adds a second *image*. Official HD on that pair is
    ``[2, 1]``, so only the first frame is sliced and every other frame
    reserves one 66-token block.
    """
    frames = _duplex_frames(payload)
    if not frames:
        return 0
    if len(frames) == 1:
        return _DUPLEX_VISION_TOKENS_PER_FRAME
    blocks = _duplex_base_frame_blocks(frames[0], tile_pixels) + (len(frames) - 1)
    return blocks * _DUPLEX_VISION_TOKENS_PER_FRAME


def duplex_payload_is_exact_chunks(payload: object, *, sample_count: int | None = None) -> bool:
    if sample_count is None:
        sample_count = _duplex_pcm_sample_count(payload)
    return sample_count is not None and sample_count != 0 and sample_count % _DUPLEX_CHUNK_SAMPLES == 0


def _duplex_payload_is_vision_only(payload: object) -> bool:
    return bool(_duplex_frames(payload)) and payload_audio(payload) is None


def duplex_first_append_unit_count(payload: object, *, sample_count: int | None = None) -> int | None:
    if sample_count is None:
        sample_count = _duplex_pcm_sample_count(payload)
    if not sample_count or sample_count % _DUPLEX_CHUNK_SAMPLES != 0:
        return None
    return max(1, sample_count // _DUPLEX_CHUNK_SAMPLES - 1)


def _duplex_audio_token_budget(payload: object, *, default: int = 64, sample_count: int | None = None) -> int:
    if sample_count is None:
        sample_count = _duplex_pcm_sample_count(payload)
    if sample_count is None:
        return max(1, int(default))
    sample_count = max(1, sample_count)
    if sample_count % _DUPLEX_CHUNK_SAMPLES == 0:
        units = sample_count // _DUPLEX_CHUNK_SAMPLES
        return units * (2 + _DUPLEX_CHUNK_SAMPLES // _DUPLEX_SAMPLES_PER_AUDIO_TOKEN)
    return max(16, min(768, sample_count // _DUPLEX_SAMPLES_PER_AUDIO_TOKEN + 8))


def duplex_scheduler_token_budget(payload: object, *, default: int = 64, tile_pixels: int | None = None) -> int:
    return _duplex_audio_token_budget(payload, default=default) + _duplex_vision_tokens(
        payload, tile_pixels=tile_pixels
    )


def duplex_first_append_context_reserve(runtime_config: object) -> int:
    if not isinstance(runtime_config, dict):
        return 48
    exact = runtime_config.get("duplex_first_append_context_tokens")
    if isinstance(exact, int) and exact >= 0:
        return exact
    reserve = 48
    ref = runtime_config.get("ref_audio_data")
    if isinstance(ref, str) and ref:
        try:
            raw = b64decode(ref, validate=True)
        except (BinasciiError, ValueError):
            raw = b""
        if raw:
            reserve += max(0, (len(raw) // 4) // _DUPLEX_SAMPLES_PER_AUDIO_TOKEN + 8)
    return reserve


def _duplex_force_listen_count(extra_body: object) -> int:
    raw = extra_body.get("force_listen_count") if isinstance(extra_body, dict) else None
    try:
        return 0 if raw is None else max(0, int(raw))
    except (TypeError, ValueError):
        return 0


def _duplex_listen_knobs(extra_body: object) -> tuple[float, int | None]:
    """``listen_prob_scale`` / ``listen_top_k`` from the session's ``extra_body``.

    The released ``streaming_generate`` takes both per call; serving keeps
    them constant per session, and the neutral defaults (``1.0`` / ``None``)
    leave the listen decision exactly as it stands. Invalid values fail at
    session creation instead of silently neutralizing the request.
    """
    if not isinstance(extra_body, dict):
        return 1.0, None
    scale_raw = extra_body.get("listen_prob_scale")
    scale = 1.0
    if scale_raw is not None:
        if isinstance(scale_raw, bool) or not isinstance(scale_raw, (int, float)):
            raise MiniCPMO45ClientRuntimeConfigError(
                "listen_prob_scale must be a number", code="invalid_listen_prob_scale"
            )
        scale = float(scale_raw)
        if not math.isfinite(scale) or scale <= 0:
            raise MiniCPMO45ClientRuntimeConfigError(
                "listen_prob_scale must be a finite positive number", code="invalid_listen_prob_scale"
            )
    top_k_raw = extra_body.get("listen_top_k")
    top_k = None
    if top_k_raw is not None:
        if isinstance(top_k_raw, bool) or not isinstance(top_k_raw, int):
            raise MiniCPMO45ClientRuntimeConfigError("listen_top_k must be an integer", code="invalid_listen_top_k")
        if top_k_raw <= 0:
            raise MiniCPMO45ClientRuntimeConfigError(
                "listen_top_k must be greater than zero", code="invalid_listen_top_k"
            )
        top_k = int(top_k_raw)
    return scale, top_k


def _allow_speech_interruption(extra_body: object) -> bool:
    """Whether the session opted in to speech-gated listen yielding.

    Read from the bare ``allow_speech_interruption`` key of ``extra_body``.
    Only ``bool`` (and ``None`` / absent, meaning ``False``) is accepted; any
    other type fails at session creation.
    """
    if not isinstance(extra_body, dict):
        return False
    raw = extra_body.get("allow_speech_interruption")
    if raw is None:
        return False
    if not isinstance(raw, bool):
        raise MiniCPMO45ClientRuntimeConfigError(
            "allow_speech_interruption must be a boolean", code="invalid_allow_speech_interruption"
        )
    return raw


def build_duplex_data_plane_prompt(
    *,
    request_id: str,
    fence: DuplexFence,
    session_config: dict[str, object],
    runtime_config: dict[str, object],
    seq: int,
    turn_seq: int,
    payload: object,
    final: bool,
    vision_tokens: int | None = None,
    extra_tokens: int = 0,
    force_listen: bool | None = None,
    sample_count: int | None = None,
) -> dict[str, object]:
    # Computed once: with a known tile this decodes the stacked pair's first frame.
    # The buffer marks the first payload that actually carries PCM. A VISION
    # unit advances the append sequence without opening the mel window, so
    # ``seq`` alone cannot tell that the following speech is still the first
    # audio window.
    first_audio_window = isinstance(payload, dict) and payload.get("first_audio_window") is True
    if first_audio_window:
        payload = {key: value for key, value in payload.items() if key != "first_audio_window"}
    if vision_tokens is None:
        vision_tokens = _duplex_vision_tokens(payload, tile_pixels=_duplex_vision_tile_pixels(runtime_config))
    if sample_count is None:
        sample_count = _duplex_pcm_sample_count(payload)
    token_budget = _duplex_audio_token_budget(payload, sample_count=sample_count) + vision_tokens
    if isinstance(payload, dict) and payload.get("type") == "text":
        if payload.get(INTERRUPTION_KEY) is True:
            text_tokens = 1  # Reserve a turn EOS until the scheduler knows the previous unit's accepted tail.
        else:
            text_ids = payload.get("text_token_ids")
            if not isinstance(text_ids, list) or not text_ids:
                raise ValueError("Text append requires encoded text tokens")
            text_tokens = len(text_ids)
        lead_tokens = duplex_first_append_context_reserve(runtime_config) if seq <= 1 else 2
        token_budget = lead_tokens + 1 + text_tokens
    elif _duplex_payload_is_vision_only(payload):
        # Surplus slots are filled with </unit> pad embeddings that stay in the KV.
        # A VISION unit is <unit> + frame blocks; later units first close the
        # previous one with its sampled terminator + </unit>.
        lead_tokens = duplex_first_append_context_reserve(runtime_config) if seq <= 1 else 2
        token_budget = lead_tokens + 1 + vision_tokens
    elif seq <= 1 or first_audio_window:
        # After a VISION unit the session context is already in the KV. The
        # first audio window still closes that unit (terminator + </unit>)
        # and then builds fewer units than one per buffered second.
        lead_tokens = 2 if seq > 1 else duplex_first_append_context_reserve(runtime_config)
        first_units = duplex_first_append_unit_count(payload, sample_count=sample_count)
        if first_units is not None:
            token_budget = lead_tokens + first_units * 12 - 1 + vision_tokens
        else:
            token_budget += lead_tokens
    if seq > 1 and not first_audio_window and duplex_payload_is_exact_chunks(payload, sample_count=sample_count):
        token_budget += 1
        # Serving already pads the final residual audio. Stage0 does not
        # append another silent unit, so final must not reserve extra slots.
    # Server-owned text (for example a delegated result) follows this unit's
    # media embeddings. Reserve every token or the worker would truncate it.
    append_text_ids = runtime_config.get(APPEND_TEXT_TOKEN_IDS_KEY)
    if isinstance(append_text_ids, list):
        token_budget += len(append_text_ids)
    extra_body = session_config.get("extra_body")
    raw_token_id = runtime_config.get("duplex_scheduler_token_id")
    try:
        token_id = 0 if raw_token_id is None else max(0, int(raw_token_id))
    except (TypeError, ValueError):
        token_id = 0
    if force_listen is None:
        force_listen_count = _duplex_force_listen_count(extra_body)
        force_listen = force_listen_count > 0 and turn_seq <= force_listen_count
    if force_listen and isinstance(payload, dict) and payload.get("force_listen") is not True:
        payload = {**payload, "force_listen": True}
    raw_listen_scale = runtime_config.get("duplex_listen_prob_scale")
    try:
        listen_scale = 1.0 if raw_listen_scale is None else float(raw_listen_scale)
    except (TypeError, ValueError):
        listen_scale = 1.0
    raw_listen_top_k = runtime_config.get("duplex_listen_top_k")
    try:
        listen_top_k = max(0, int(raw_listen_top_k)) if raw_listen_top_k is not None else 0
    except (TypeError, ValueError):
        listen_top_k = 0
    if isinstance(payload, dict) and (listen_scale != 1.0 or listen_top_k > 0):
        # The released decoder's listen knobs, carried on the payload like
        # force_listen. A session that did not ask for them samples exactly
        # as before: neutral values never touch the payload.
        payload = {**payload, "listen_prob_scale": listen_scale, "listen_top_k": listen_top_k}
    fields: dict[str, object] = {"scheduler_token_id": token_id}
    window = runtime_config.get("duplex_window_config")
    if isinstance(window, dict) and window.get("basic_dual_span"):
        fields["span_observation"] = _span_observation(payload)
    # Strip bulky/non-Stage0 fields from the per-append ZMQ snapshot without
    # mutating caller-owned dicts:
    # - Stage 0 never reads stage_sampling_params or raw session ref_audio once
    #   runtime_config carries resolved ref_audio_data.
    # - On seq > 1 within an epoch, Stage 0 has already initialized session
    #   context from seq == 1 (epoch resets restart at seq == 1), so omit the
    #   ~400 KB ref_audio_data string from subsequent appends.
    has_runtime_ref = isinstance(runtime_config.get("ref_audio_data"), str) and bool(runtime_config["ref_audio_data"])
    stage0_session_config = session_config
    if "stage_sampling_params" in session_config or (
        has_runtime_ref
        and (
            "ref_audio" in session_config
            or "tts_ref_audio" in session_config
            or (isinstance(extra_body, dict) and ("ref_audio" in extra_body or "tts_ref_audio" in extra_body))
        )
    ):
        stage0_session_config = dict(session_config)
        stage0_session_config.pop("stage_sampling_params", None)
        if has_runtime_ref:
            stage0_session_config.pop("ref_audio", None)
            stage0_session_config.pop("tts_ref_audio", None)
            if isinstance(extra_body, dict) and ("ref_audio" in extra_body or "tts_ref_audio" in extra_body):
                lean_extra = dict(extra_body)
                lean_extra.pop("ref_audio", None)
                lean_extra.pop("tts_ref_audio", None)
                stage0_session_config["extra_body"] = lean_extra
    stage0_runtime_config = runtime_config
    if seq > 1 and has_runtime_ref:
        stage0_runtime_config = {k: v for k, v in runtime_config.items() if k != "ref_audio_data"}
    return build_duplex_append_prompt(
        request_id=request_id,
        fence=fence,
        session_config=stage0_session_config,
        runtime_config=stage0_runtime_config,
        seq=seq,
        turn_seq=turn_seq,
        payload=payload,
        final=final,
        prompt_token_ids=[token_id] * (token_budget + extra_tokens),
        model_fields=fields,
    )


def _span_observation(payload: object) -> tuple[bytes, float]:
    from io import BytesIO

    from PIL import Image

    frame = b""
    if frames := _duplex_frames(payload):
        try:
            with open_image(BytesIO(b64decode(frames[0], validate=True))) as image:
                image.draft("RGB", (16, 16))
                frame = image.convert("RGB").resize((16, 16), Image.Resampling.BOX).tobytes()
        except (BinasciiError, ValueError, OSError, Image.DecompressionBombError):
            pass
    if payload_audio(payload) is None:
        return frame, 0.0
    try:
        pcm = decode_pcm_f32le_payload(
            payload, sample_rate_hz=MiniCPMO45DuplexPolicy.SAMPLE_RATE_HZ, allow_raw_bytes=True
        )
    except ValueError:
        return frame, 0.0
    samples = np.frombuffer(pcm, dtype="<f4")
    window_samples = MiniCPMO45DuplexPolicy.SAMPLE_RATE_HZ // 50
    count = len(samples) // window_samples
    if not count:
        return frame, 0.0
    windows = np.clip(samples[: count * window_samples], -1.0, 1.0).reshape(-1, window_samples)
    envelope = np.mean(windows * windows, axis=1)
    energy = float(np.max(envelope))
    if not math.isfinite(energy) or energy <= 0:
        return frame, 0.0
    return frame, energy


# ---- engine policy helpers: listen decision ----


def _special_token_ids(
    metadata: dict[str, object],
    *,
    skip: dict[str, int] | None = None,
) -> dict[str, int]:
    token_ids: dict[str, int] = {}
    for source_key in ("special_token_ids", "meta"):
        source = metadata.get(source_key)
        if not isinstance(source, dict):
            continue
        require_suffix = source_key == "meta"
        for key, value in source.items():
            if not isinstance(key, str) or (require_suffix and not key.endswith("_token_id")):
                continue
            if skip is not None and key in skip:
                continue
            token_id = _coerce_int(value)
            if token_id is not None and token_id >= 0:
                token_ids[key] = token_id
    for key, value in metadata.items():
        if not isinstance(key, str) or not key.startswith("meta.") or not key.endswith("_token_id"):
            continue
        short_key = key[5:]
        if skip is not None and short_key in skip:
            continue
        token_id = _coerce_int(value)
        if token_id is not None and token_id >= 0:
            token_ids[short_key] = token_id
    return token_ids


def _completion_token_ids(completion: object | None) -> list[int]:
    if completion is None:
        return []
    for attribute in ("token_ids", "cumulative_token_ids"):
        token_ids = _coerce_int_list(getattr(completion, attribute, None))
        if token_ids:
            return token_ids
    return []


def _stage_config_value(runtime_config: dict[str, object], key: str, stage_id: int) -> object | None:
    raw = runtime_config.get(key)
    if isinstance(raw, dict):
        value = raw.get(stage_id)
        return raw.get(str(stage_id)) if value is None else value
    if isinstance(raw, (list, tuple)) and stage_id < len(raw):
        return raw[stage_id]
    return None


# ---- session policy helpers: tokenizer / reference audio ----


def _tokenizer_ref(model_config: ModelConfig | None) -> tuple[str, str | None]:
    path = getattr(model_config, "tokenizer", None) or getattr(model_config, "model", None)
    revision = getattr(model_config, "tokenizer_revision", None) or getattr(model_config, "revision", None)
    return (path if isinstance(path, str) else "", revision if isinstance(revision, str) else None)


def _tokenizer_key(model_config: ModelConfig | None) -> str:
    return json.dumps(_tokenizer_ref(model_config))


def _load_tokenizer(model_config: ModelConfig | None) -> PreTrainedTokenizerBase | None:
    tokenizer_path, revision = _tokenizer_ref(model_config)
    if not tokenizer_path:
        return None
    try:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(
            tokenizer_path,
            revision=revision,
            trust_remote_code=True,
            local_files_only=True,
        )
    except Exception:
        return None


def _convert_token_to_id(tokenizer: PreTrainedTokenizerBase, token: str) -> int | None:
    convert = getattr(tokenizer, "convert_tokens_to_ids", None)
    value = None
    if callable(convert):
        value = convert(token)
        if isinstance(value, list):
            value = value[0] if len(value) == 1 else None
    if value is None:
        token_id = -1
    else:
        try:
            token_id = int(value)
        except (TypeError, ValueError):
            token_id = -1
    unk_token_id = getattr(tokenizer, "unk_token_id", None)
    if token_id >= 0 and token_id != unk_token_id:
        return token_id
    encode = getattr(tokenizer, "encode", None)
    if callable(encode):
        try:
            ids = list(encode(token, add_special_tokens=False))
        except TypeError:
            ids = list(encode(token))
        if len(ids) == 1:
            try:
                token_id = int(ids[0])
            except (TypeError, ValueError):
                token_id = -1
            if token_id >= 0 and token_id != unk_token_id:
                return token_id
    return None


def _stage0_stop_token_ids(tokenizer: PreTrainedTokenizerBase | None) -> list[int]:
    if tokenizer is None:
        return []
    out: list[int] = []
    # ``turn_eos`` is deliberately not a stop token: the official Talker
    # conditions on the hidden state produced *after* ``<|turn_eos|>`` is fed,
    # so Stage 0 must forward it once and stop on the unit terminator that the
    # policy forces on the following step.
    stop_token_fields = (
        "chunk_eos_token_id",
        "chunk_tts_eos_token_id",
        "listen_token_id",
    )
    for field_name in stop_token_fields:
        token = MiniCPMO45DuplexPolicy.SPECIAL_TOKEN_FIELDS[field_name]
        token_id = _convert_token_to_id(tokenizer, token)
        if token_id is not None and token_id not in out:
            out.append(token_id)
    return out


def _scheduler_token_id(tokenizer: PreTrainedTokenizerBase | None) -> int | None:
    if tokenizer is None:
        return None
    scheduler_tokens = (
        MiniCPMO45DuplexPolicy.SPECIAL_TOKEN_FIELDS["unit_token_id"],
        MiniCPMO45DuplexPolicy.OPTIONAL_TOKEN_FIELDS["audio_placeholder_token_id"],
    )
    for token in scheduler_tokens:
        token_id = _convert_token_to_id(tokenizer, token)
        if token_id is not None:
            return token_id
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is None:
        return None
    try:
        return int(eos_id)
    except (TypeError, ValueError):
        return None


async def resolve_ref_audio(ref_audio: str, *, model_config: ModelConfig | None) -> tuple[NDArray[np.float32], int]:
    connector = MediaConnector(
        allowed_local_media_path=getattr(model_config, "allowed_local_media_path", None),
        allowed_media_domains=getattr(model_config, "allowed_media_domains", None),
    )
    wav_np, sr = await connector.fetch_audio_async(ref_audio)
    return np.asarray(wav_np, dtype=np.float32), int(sr)


class _DefaultRefAudioMissingError(Exception):
    """Signal an absent bundle asset without caching the miss."""


_DEFAULT_REF_CACHE_LOCK = threading.Lock()
_DEFAULT_REF_CACHE: OrderedDict[tuple[str, str | None, tuple[str, ...]], tuple[NDArray[np.float32], int]] = (
    OrderedDict()
)


def _load_default_ref_audio(
    model_ref: str, revision: str | None = None, prompt_names: tuple[str, ...] = ()
) -> tuple[NDArray[np.float32], int]:
    """Share Code2Wav's asset selection and cache successful loads per revision and prompt list."""
    key = (model_ref, revision, prompt_names)
    with _DEFAULT_REF_CACHE_LOCK:
        cache = _DEFAULT_REF_CACHE
        cached = cache.get(key)
        if cached is not None:
            _DEFAULT_REF_CACHE.move_to_end(key)
            return cached
    loaded = load_default_prompt_audio(model_ref, revision=revision, prompt_names=prompt_names)
    if loaded is None:
        raise _DefaultRefAudioMissingError
    waveform, sample_rate = loaded
    wav_np = np.asarray(waveform, dtype=np.float32)
    if wav_np.ndim > 1:
        # Code2Wav's WAV reader returns (channels, samples); native duplex
        # normalizes request references as samples-first audio.
        wav_np = wav_np.mean(axis=0)
    # Own immutable storage, even when the loader returns a writable view.
    result = (np.frombuffer(wav_np.tobytes(), dtype=np.float32), int(sample_rate))
    with _DEFAULT_REF_CACHE_LOCK:
        # Concurrent misses converge on one waveform. A clear during I/O
        # detaches this cache so an older read cannot repopulate it.
        result = cache.setdefault(key, result)
        cache.move_to_end(key)
        if len(cache) > 8:
            cache.popitem(last=False)
    return result


def _clear_default_ref_audio_cache() -> None:
    global _DEFAULT_REF_CACHE
    with _DEFAULT_REF_CACHE_LOCK:
        _DEFAULT_REF_CACHE = OrderedDict()


_load_default_ref_audio.cache_clear = _clear_default_ref_audio_cache  # type: ignore[attr-defined]
_ORIG_LOAD_DEFAULT_REF_AUDIO = _load_default_ref_audio


async def resolve_default_ref_audio(
    model_config: ModelConfig | None, prompt_names: tuple[str, ...] = ()
) -> tuple[NDArray[np.float32], int] | None:
    """Resolve the model-bundled prompt without blocking the session loop."""
    model_ref = getattr(model_config, "model", None)
    if not isinstance(model_ref, str) or not model_ref:
        return None
    raw_revision = getattr(model_config, "revision", None)
    revision = raw_revision if isinstance(raw_revision, str) else None
    if _load_default_ref_audio is _ORIG_LOAD_DEFAULT_REF_AUDIO:
        key = (model_ref, revision, prompt_names)
        with _DEFAULT_REF_CACHE_LOCK:
            cached = _DEFAULT_REF_CACHE.get(key)
            if cached is not None:
                _DEFAULT_REF_CACHE.move_to_end(key)
                return cached
    try:
        if prompt_names:
            return await asyncio.to_thread(_load_default_ref_audio, model_ref, revision, prompt_names)
        return await asyncio.to_thread(_load_default_ref_audio, model_ref, revision)
    except (_DefaultRefAudioMissingError, OSError):
        return None


def normalize_ref_audio(wav_np: NDArray[np.float32], sample_rate: int, *, target_sr: int) -> NDArray[np.float32]:
    wav_np = np.asarray(wav_np, dtype=np.float32)
    if wav_np.ndim > 1:
        wav_np = wav_np.mean(axis=-1)
    wav_np = wav_np.reshape(-1)
    if sample_rate <= 0 or sample_rate == target_sr or wav_np.size == 0:
        return wav_np.astype(np.float32, copy=False)
    import torch
    import torchaudio

    audio = torch.from_numpy(wav_np).to(dtype=torch.float32).unsqueeze(0)
    resampled = torchaudio.functional.resample(audio, int(sample_rate), int(target_sr))
    return resampled.squeeze(0).cpu().numpy().astype(np.float32, copy=False)


def _encode_reference(waveform: NDArray[np.float32], sample_rate: int) -> tuple[str, int]:
    # Keep the full waveform, including samples beyond the last pooled token.
    samples = normalize_ref_audio(waveform, int(sample_rate), target_sr=16000)
    raw = np.ascontiguousarray(samples, dtype=np.float32).tobytes()
    return b64encode(raw).decode("ascii"), len(samples)


@dataclass
class _ReferenceFlight:
    task: asyncio.Task[tuple[str, int]]
    waiters: int = 0


def _apply_first_append_context_tokens(
    runtime_config: dict[str, object],
    *,
    tokenizer: PreTrainedTokenizerBase | None,
    instructions: object,
    initial_user_text: object,
    ref_sample_count: int | None,
) -> None:
    """Precompute the exact session-context token count for the engine.

    The first data-plane append carries the system template and optional
    reference-audio embeddings ahead of the first unit. The engine reserves
    scheduler slots from this count; an inexact count turns into pad
    embeddings inside the model KV (surplus) or truncated context (deficit),
    so it is computed with the same template and pooling math the worker uses.
    """
    if "duplex_first_append_context_tokens" in runtime_config:
        return

    def _assign_reserve() -> None:
        reserve = duplex_first_append_context_reserve(runtime_config)
        runtime_config["duplex_first_append_context_tokens"] = reserve
        runtime_config["duplex_window_prefix_tokens"] = reserve

    if tokenizer is None:
        _assign_reserve()
        return
    prefix, suffix = MiniCPMO45DuplexPolicy.session_context_texts(
        instructions,
        ref_sample_count is not None,
        initial_user_text,
    )
    try:
        prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
        suffix_ids = tokenizer.encode(suffix, add_special_tokens=False)
    except Exception:
        _assign_reserve()
        return
    ref_tokens = MiniCPMO45DuplexPolicy.audio_token_count(ref_sample_count or 0)
    runtime_config["duplex_first_append_context_tokens"] = len(prefix_ids) + ref_tokens + len(suffix_ids)
    runtime_config["duplex_window_prefix_tokens"] = len(prefix_ids) + ref_tokens
    runtime_config["duplex_window_suffix_token_ids"] = [int(token_id) for token_id in suffix_ids]
    marker_ids = tokenizer.encode("\n\nprevious: ", add_special_tokens=False)
    runtime_config["duplex_window_previous_marker_token_ids"] = [int(token_id) for token_id in marker_ids]
    runtime_config["duplex_boundary_token_ids"] = MiniCPMO45DuplexPolicy.token_ids_from_tokenizer(tokenizer)
    runtime_config["duplex_window_special_token_ids"] = sorted(
        MiniCPMO45DuplexPolicy.native_special_token_ids(
            runtime_config["duplex_boundary_token_ids"],
            tokenizer_special_ids=list(getattr(tokenizer, "all_special_ids", ()) or ()),
        )
    )


_ORIG_GET_IMAGE_PROCESSOR_DICT = ImageProcessingMixin.get_image_processor_dict


def _read_local_processor_config_bytes(model_path: str) -> tuple[bytes | None, bytes | None] | None:
    if not os.path.isdir(model_path):
        return None
    out: list[bytes | None] = []
    for filename in ("processor_config.json", "preprocessor_config.json"):
        file_path = os.path.join(model_path, filename)
        try:
            with open(file_path, "rb") as handle:
                out.append(handle.read())
        except FileNotFoundError:
            out.append(None)
        except OSError:
            return None
    return (out[0], out[1]) if any(value is not None for value in out) else None


@lru_cache(maxsize=32)
def _cached_vision_tile_side(model_path: str, signature: tuple[bytes | None, bytes | None]) -> object:
    """Cache only stable local resolutions. A failed or racing lookup must be retried."""
    processor_dict, _ = _ORIG_GET_IMAGE_PROCESSOR_DICT(model_path, local_files_only=True)
    if _read_local_processor_config_bytes(model_path) != signature:
        raise OSError("Processor configuration changed during resolution")
    return processor_dict.get("scale_resolution")


def _copy_context_tokens_entry(entry: Mapping[str, object]) -> dict[str, object]:
    copied: dict[str, object] = {}
    for key, value in entry.items():
        if isinstance(value, list):
            copied[key] = list(value)
        elif isinstance(value, dict):
            copied[key] = dict(value)
        else:
            copied[key] = value
    return copied


def _model_vision_tile_pixels(model_config: ModelConfig | None) -> int | None:
    """Area of one normalization tile, as the processor that does the slicing sees it.

    Stage0 slices with the checkpoint's own processor
    (``MiniCPMO45Stage0DuplexRuntime._load_processor_from_path``), whose
    ``MiniCPMVImageProcessor`` takes ``scale_resolution`` from the checkpoint's
    image-processor config: a nested ``image_processor`` entry in
    ``processor_config.json`` if there is one, else ``preprocessor_config.json``.
    ``get_image_processor_dict`` is that lookup. ``hf_config`` has its own
    ``slice_config.scale_resolution`` and ``image_size``; they agree on the
    released checkpoint, but reading them here would under-reserve as soon as
    one side changes alone (``--hf-overrides`` reaches only ``hf_config``).
    Local files only, like ``_load_tokenizer``. ``None`` when it cannot be
    read, which keeps the reservation at the sliced count.
    """
    model_path = getattr(model_config, "model", None)
    if not isinstance(model_path, str) or not model_path:
        return None
    try:
        get_dict = ImageProcessingMixin.get_image_processor_dict
        raw_fn = getattr(get_dict, "__func__", None)
        original = raw_fn is not None and raw_fn is getattr(_ORIG_GET_IMAGE_PROCESSOR_DICT, "__func__", None)
        signature = _read_local_processor_config_bytes(model_path) if original else None
        if signature is not None:
            side = _cached_vision_tile_side(model_path, signature)
        else:
            processor_dict, _ = get_dict(model_path, local_files_only=True)
            side = processor_dict.get("scale_resolution")
    except Exception:
        return None
    if not isinstance(side, int) or isinstance(side, bool) or side <= 0:
        return None
    return side * side


def _apply_default_scheduler_policy(
    runtime_config: dict[str, object],
    *,
    config: DuplexSessionConfig,
    tokenizer: PreTrainedTokenizerBase | None,
    model_config: ModelConfig | None = None,
    include_vision_tile_pixels: bool = True,
) -> None:
    stage0_max_tokens = config.max_tokens if isinstance(config.max_tokens, int) and config.max_tokens > 0 else 20
    runtime_config["duplex_stage_max_tokens"] = {"0": stage0_max_tokens, "1": 8192}
    stage0_params: dict[str, object] = {
        "temperature": config.temperature if config.temperature is not None else 0.7,
        "top_p": config.top_p if config.top_p is not None else 0.8,
        "top_k": config.top_k if config.top_k is not None else 20,
        "repetition_penalty": 1.05,
    }
    stop_token_ids = _stage0_stop_token_ids(tokenizer)
    if stop_token_ids:
        stage0_params["stop_token_ids"] = stop_token_ids
    # Stage 1 keeps the deploy YAML's codec knobs, minus upstream's
    # min_new_token=50: that floor is for whole-utterance chat TTS, while a
    # duplex chunk is 26 codec samples, so check_stop would never release
    # the Talker and Thinker would stall on the next model turn.
    runtime_config["duplex_stage_sampling_params"] = {"0": stage0_params, "1": {"min_tokens": 0}}
    scheduler_token_id = _scheduler_token_id(tokenizer)
    if scheduler_token_id is not None:
        runtime_config["duplex_scheduler_token_id"] = scheduler_token_id
    if include_vision_tile_pixels:
        tile_pixels = _model_vision_tile_pixels(model_config)
        if tile_pixels is not None:
            runtime_config["duplex_vision_tile_pixels"] = tile_pixels


def _count(state: dict[str, object], key: str) -> int:
    """A counter kept in the input clock's per-session plugin ``state`` (fresh after every cancel)."""
    value = state.get(key, 0)
    return value if isinstance(value, int) else 0


class MiniCPMO45DuplexPlugin(DuplexModelPlugin):
    """MiniCPM-owned sampling policy, append planning, session state and output projection."""

    plugin_id = "minicpmo45"
    default_prompt_names: tuple[str, ...] = ()
    private_runtime_config_keys = PRIVATE_RUNTIME_CONFIG_KEYS
    supports_input_clock = True
    input_clock_input_modalities = frozenset({"audio", "video"})
    silence_continuation_samples = 16000
    accepts_raw_audio_bytes: bool = True
    _uses_vision_tile_pixels: bool = True

    def interruption_payload(self) -> dict[str, object] | None:
        # Stage0 places EOS before the previous unit's deferred closure, then
        # opens a LISTEN control unit without advancing the audio encoder or
        # replaying history. The worker owns the EOS token ID.
        return {"type": "text", "force_listen": True, INTERRUPTION_KEY: True}

    def __init__(self, encode_audio: EncodeAudio) -> None:
        super().__init__(encode_audio)
        self.data_plane = MiniCPMO45DataPlaneSession(encode_audio)
        # Tokenization and Stage0 text decoding share a tokenizer across sessions; load it
        # once per tokenizer path and revision, off the orchestrator loop.
        self._tokenizers: dict[str, PreTrainedTokenizerBase] = {}
        self._tokenizer_lock = asyncio.Lock()
        # Bounded LRU + single-flight deduplication for immutable inline data: ref_audio URIs.
        self._data_ref_audio_cache: OrderedDict[str, tuple[str, int]] = OrderedDict()
        self._data_ref_audio_inflight: dict[str, _ReferenceFlight] = {}
        # Bounded cache + single-flight deduplication for model-bundled default ref audio encoding.
        self._default_ref_encoded_cache: OrderedDict[tuple[bytes, tuple[int, ...], int], tuple[str, int]] = (
            OrderedDict()
        )
        self._default_ref_encoded_inflight: dict[tuple[bytes, tuple[int, ...], int], _ReferenceFlight] = {}
        # Bounded per-instance cache of tokenizer static context fields.
        self._context_tokens_cache: OrderedDict[tuple[object, ...], tuple[object, dict[str, object]]] = OrderedDict()

    def warm_startup(self, model_config: ModelConfig | None) -> None:
        """Eagerly load the shared tokenizer before client admission."""
        if model_config is None:
            return
        key = _tokenizer_key(model_config)
        if key not in self._tokenizers:
            tokenizer = _load_tokenizer(model_config)
            if tokenizer is not None:
                self._tokenizers[key] = tokenizer

    async def _tokenizer_for(self, model_config: ModelConfig | None) -> PreTrainedTokenizerBase | None:
        key = _tokenizer_key(model_config)
        if key in self._tokenizers:
            return self._tokenizers[key]
        async with self._tokenizer_lock:
            if key not in self._tokenizers:
                tokenizer = await asyncio.to_thread(_load_tokenizer, model_config)
                if tokenizer is None:
                    return None
                self._tokenizers[key] = tokenizer
        return self._tokenizers[key]

    # ---- engine policy (the resumable Stage0 request) ----

    def configure_sampling_params(
        self,
        *,
        runtime_config: dict[str, object],
        defaults: tuple[object, ...],
    ) -> tuple[object, ...]:
        configured: list[object] = []
        last_stage = len(defaults) - 1
        for stage_id, default in enumerate(defaults):
            max_tokens = _coerce_int(_stage_config_value(runtime_config, "duplex_stage_max_tokens", stage_id))
            raw_overrides = _stage_config_value(runtime_config, "duplex_stage_sampling_params", stage_id)
            overrides = dict(raw_overrides) if isinstance(raw_overrides, dict) else {}
            stream_delta = stage_id in (0, last_stage)
            if not isinstance(default, SamplingParams) or (
                not stream_delta and not overrides and (max_tokens is None or max_tokens <= 0)
            ):
                configured.append(default)
                continue
            params = _fast_clone_sampling_params(default)
            if stream_delta:
                params.output_kind = RequestOutputKind.DELTA
            if max_tokens is not None and max_tokens > 0:
                params.max_tokens = max_tokens
            for name, value in overrides.items():
                if not hasattr(params, name):
                    continue
                if name == "stop_token_ids":
                    stops = [int(token_id) for token_id in value]
                    eos = params.all_stop_token_ids.difference(params.stop_token_ids or ())
                    params.stop_token_ids = stops
                    params._stop_token_ids_set = frozenset(stops)
                    params._all_stop_token_ids = eos.union(stops)
                else:
                    setattr(params, name, copy_sampling_field(value))
            configured.append(params)
        return tuple(configured)

    async def prepare_append_plan(
        self,
        *,
        request_id: str,
        fence: DuplexFence,
        session_config: dict[str, object],
        runtime_config: dict[str, object],
        seq: int,
        turn_seq: int,
        payload: object,
        final: bool,
        sampling_params: object,
    ) -> DuplexAppendPlan:
        if isinstance(payload, dict) and payload.get("type") == "text" and payload.get(INTERRUPTION_KEY) is not True:
            key = runtime_config.get(TOKENIZER_KEY, "")
            tokenizer = self._tokenizers.get(key) if isinstance(key, str) else None
            if tokenizer is None:
                raise ValueError("MiniCPM-o text append requires the model tokenizer")
            text = payload.get("text")
            if not isinstance(text, str) or not text:
                raise ValueError("Text append requires non-empty text")
            if payload.get("opens_after_interruption") is True:
                # After multiple speech units BOS alone can continue the cancelled answer.
                # Use the same user/assistant boundary as a seeded text turn in resident KV.
                text = MiniCPMO45DuplexPolicy.user_turn_text(text)
                payload = {**payload, "text_before_unit": True}
            text_ids = await asyncio.to_thread(tokenizer.encode, text, add_special_tokens=False)
            payload = {**payload, "text_token_ids": text_ids}
        plan = partial(
            self.plan_append,
            request_id=request_id,
            fence=fence,
            session_config=session_config,
            runtime_config=runtime_config,
            seq=seq,
            turn_seq=turn_seq,
            payload=payload,
            final=final,
            sampling_params=sampling_params,
        )

        window = runtime_config.get("duplex_window_config")
        if isinstance(window, dict) and window.get("basic_dual_span"):
            return await asyncio.to_thread(plan)
        return plan()

    def plan_append(
        self,
        *,
        request_id: str,
        fence: DuplexFence,
        session_config: dict[str, object],
        runtime_config: dict[str, object],
        seq: int,
        turn_seq: int,
        payload: object,
        final: bool,
        sampling_params: object,
    ) -> DuplexAppendPlan:
        del sampling_params
        return DuplexAppendPlan(
            prompt=build_duplex_data_plane_prompt(
                request_id=request_id,
                fence=fence,
                session_config=session_config,
                runtime_config=runtime_config,
                seq=seq,
                turn_seq=turn_seq,
                payload=payload,
                final=final,
            )
        )

    def unit_output_complete(
        self,
        *,
        unit: DuplexUnitOutputs | None,
        final_stage_id: int,
        new_output: object | None,
        new_context: object | None,
        state: dict[str, object],
        runtime_config: Mapping[str, object],
    ) -> bool:
        """Code2Wav streams across unit boundaries without marking a segment end per unit.

        The Talker->Code2Wav connector forwards whole codec windows as they
        fill and, at every Talker segment end (one per unit), flushes the rest
        as one chunk flagged ``tts_is_last_chunk`` (an empty marker when
        nothing is left). Code2Wav echoes the flag on its output. A speaking
        unit is therefore complete once its Talker segment has ended and a
        flagged Code2Wav output was credited to it. The orchestrator reads
        each stage's stream independently, so the two may arrive in either
        order, and the flushes of several queued units may all arrive before
        the first Talker segment end; the engine hands every final-stage
        output to the oldest speaking unit. The flags are therefore counted in
        ``state`` and consumed in unit order, one per completed unit: the
        n-th flagged output belongs to the n-th speaking unit of the epoch.
        (Output that overtakes the unit's Stage-0 segment end is held by the
        engine and handed over once the unit speaks.) A Code2Wav segment end
        alone does not complete a unit: the flag is per unit, while a segment
        end can also be a trailing control-only snapshot of the previous unit
        (a repeated turn end), which the engine would otherwise credit to the
        next unit.
        """
        del final_stage_id, new_context, runtime_config
        if unit is None:
            return False
        flushes = _count(state, "code2wav_flushes")
        if new_output is not None and is_last_tts_chunk(_multimodal_output(new_output, _first_completion(new_output))):
            flushes += 1
            state["code2wav_flushes"] = flushes
        if not unit.upstream_segment_finished:
            return False
        completed = _count(state, "completed_units")
        if flushes <= completed:
            return False
        state["completed_units"] = completed + 1
        return True

    def decide_output(
        self,
        *,
        stage_id: int,
        final_stage_id: int,
        segment_finished: bool,
        segment_token_ids: tuple[int, ...],
        segment_output_metadata: dict[str, object],
        output: object,
        streaming_context: object | None = None,
    ) -> DuplexOutputDecision | None:
        if not segment_finished:
            return None

        completion = _first_completion(output)
        output_metadata = _multimodal_output(output, completion)
        interruption = stage_id == 0 and _coerce_int(output_metadata.get(INTERRUPTION_KEY)) == 1
        if stage_id >= final_stage_id and not interruption:
            return None
        listen_id = _lookup_special_token_id(output_metadata, "listen_token_id")
        if listen_id is None:
            listen_id = _lookup_special_token_id(segment_output_metadata, "listen_token_id")
        if listen_id is None:
            return None

        stop_reason = getattr(completion, "stop_reason", None) if completion is not None else None
        token_ids = _completion_token_ids(completion) or list(segment_token_ids)
        text_input = not interruption and _coerce_int(output_metadata.get("duplex_text_input")) == 1
        is_listen_stop = _coerce_int(stop_reason) == listen_id or bool(token_ids and token_ids[-1] == listen_id)
        if not text_input and not is_listen_stop:
            return None

        special_token_ids = _special_token_ids(output_metadata)
        special_token_ids.update(_special_token_ids(segment_output_metadata, skip=special_token_ids))
        unit_ids = max(
            (token_ids, _coerce_int_list(getattr(completion, "cumulative_token_ids", None)), list(segment_token_ids)),
            key=len,
        )
        # A length-capped unit can leave TURN_EOS immediately before a later
        # standalone LISTEN. Bound the processed snapshot by the raw unit size.
        count = segment_output_metadata.get("segment_output_token_count")
        if stage_id == 0 and isinstance(count, int) and count > 0:
            unit_ids = unit_ids[-count:]
        # Text can end its first generation unit before producing content.
        # There is nothing for the Talker; notify the session so an opened
        # response can advance through the normal continuation clock.
        # The raw boundary can contain only the final token, while cumulative
        # output also contains earlier units. The preceding unit terminator
        # distinguishes an empty unit from speech ending on the same marker.
        chunk_eos_id = special_token_ids.get("chunk_eos_token_id")
        unit_terminators = {listen_id, chunk_eos_id, special_token_ids.get("chunk_tts_eos_token_id")}
        empty_unit = (
            text_input
            and bool(unit_ids)
            and unit_ids[-1] == chunk_eos_id
            and (len(unit_ids) == 1 or unit_ids[-2] in unit_terminators)
        )
        if not empty_unit and not is_listen_stop:
            return None
        # A marked control is its own append. A length-capped predecessor can
        # leave TURN_EOS immediately before this LISTEN in cumulative output.
        if not interruption and (
            MiniCPMO45DuplexPolicy.speech_unit_closed_by_listen(unit_ids, special_token_ids)
            or (
                _coerce_int(output_metadata.get("duplex_speech_yield")) == 1
                and MiniCPMO45DuplexPolicy.listen_unit_carries_speech(unit_ids, special_token_ids)
            )
        ):
            # The unit's final speech and <|turn_eos|> must reach the Talker,
            # or the response never ends.
            return None

        metadata = dict(output_metadata)
        if interruption:
            # Advance at the control unit's output, never when its append is
            # queued: older units can still be running then. Downstream chunks
            # already carry the old turn and the next Talker handoff resets it.
            bridges = getattr(streaming_context, "bridge_states", None)
            bridge = bridges.get("duplex") if isinstance(bridges, dict) else None
            if isinstance(bridge, dict) and isinstance(bridge.get("model_turn_id"), int):
                bridge["model_turn_id"] += 1
        for key, value in special_token_ids.items():
            metadata.setdefault(f"meta.{key}", value)
        metadata.update(
            {
                "duplex_direct_response": True,
                "duplex_native_decision": "listen",
                "model_listen": not empty_unit,
                "listen_source": "empty_input_unit" if empty_unit else "model_listen",
            }
        )
        return DuplexOutputDecision(
            action=DuplexOutputAction.DIRECT_RESPONSE,
            metadata=metadata,
        )

    def project_intermediate_output(self, *, stage_id: int, output: object, context: object) -> bool:
        """Hop Stage-0 text-input units and speech completions that still have text or token ids."""
        if stage_id != 0:
            return False
        completion = _first_completion(output)
        mm_output = _multimodal_output(output, completion)
        if _coerce_int(mm_output.get("duplex_text_input")) == 1:
            return True
        if self.data_plane.thinker_only or self.data_plane.tokenizer is None:
            return False
        text = getattr(completion, "text", "") if completion is not None else ""
        if isinstance(text, str) and text:
            return True
        return bool(_completion_token_ids(completion))

    # ---- session policy ----

    def create_session_state(self) -> MiniCPMO45ServingSessionState:
        return MiniCPMO45ServingSessionState()

    def capabilities(self, *, max_sessions: int) -> DuplexCapabilities:
        return minicpmo45_native_capabilities(max_sessions=max_sessions)

    def action_capture_stage_ids(self) -> frozenset[int]:
        """Stage 0 (the duplex Thinker) samples the units action capture records."""
        return frozenset({0})

    def configure_pipeline(self, pipeline_config: PipelineConfig) -> None:
        super().configure_pipeline(pipeline_config)
        self.data_plane.thinker_only = not self.deployment_capabilities(max_sessions=1).emits_audio

    def configure_resolved_stages(self, stages: Sequence[StageConfigType], *, local_full_pipeline: bool) -> None:
        thinker = next((stage for stage in stages if stage.model_stage == "llm"), None)
        if thinker is None:
            logger.info("MiniCPM-o duplex preparation disabled: no Thinker stage")
            return
        extra = dict(thinker.runtime_config.additional_config or {})
        extra.pop(COLOCATED_NPU_DUPLEX_PLACEMENT_KEY, None)
        device = (thinker.runtime_config.devices or "").strip()
        if extra.get(COLOCATED_NPU_DUPLEX_KEY) is False:
            reason = "disabled in the Thinker additional_config"
        elif not current_omni_platform.is_npu():
            reason = "requires Ascend"
        elif (
            self._pipeline_config is None
            or self._pipeline_config.model_type != "minicpmo_4_5"
            or not local_full_pipeline
            or len(stages) != 3
            or {stage.model_stage for stage in stages} != {"llm", "tts", "code2wav"}
        ):
            reason = "requires all three local stages"
        elif not device.isdecimal() or any(
            stage.runtime_config.num_replicas != 1
            or (stage.runtime_config.devices or "").strip() != device
            or stage.parallel_config.tensor_parallel_size != 1
            or stage.parallel_config.pipeline_parallel_size != 1
            or stage.parallel_config.data_parallel_size != 1
            or not stage.model_config.use_v2_model_runner
            for stage in stages
        ):
            reason = "requires local single-replica MRv2 stages sharing one device without parallel sharding"
        else:
            extra[COLOCATED_NPU_DUPLEX_PLACEMENT_KEY] = MiniCPMODuplexPlacement.COLOCATED_SINGLE_NPU
            reason = None
        thinker.runtime_config.additional_config = extra or None
        if reason is None:
            logger.info("MiniCPM-o duplex preparation eligible on device %s; the Thinker checks for 910B1", device)
            self._configure_colocated_thinker_graphs(thinker, int(device))
        else:
            logger.info("MiniCPM-o colocated duplex preparation disabled: %s", reason)

    @staticmethod
    def _configure_colocated_thinker_graphs(thinker: StageConfigType, device: int) -> None:
        compilation = thinker.compilation_config
        if (
            thinker.model_config.enforce_eager
            or thinker.compilation_config_overridden
            or compilation is None
            or compilation.cudagraph_mode is not CUDAGraphMode.FULL_DECODE_ONLY
            or compilation.prefill_cudagraph_capture_token_sizes is not None
            or compilation.max_prefill_cudagraph_capture_tokens is not None
            or not supports_colocated_npu_duplex_preparation(device)
        ):
            return
        compilation = deepcopy(compilation)
        compilation.cudagraph_mode = CUDAGraphMode.FULL
        compilation.prefill_cudagraph_capture_token_sizes = [80, 96, 160, 240, 320, 400]
        thinker.compilation_config = compilation
        logger.info(
            "MiniCPM-o single-card Duplex Thinker: FULL graphs with prefill buckets %s",
            compilation.prefill_cudagraph_capture_token_sizes,
        )

    def validate_client_extra_body(self, extra_body: object) -> None:
        reject_private_runtime_keys(
            extra_body,
            self.private_runtime_config_keys,
            message="duplex runtime configuration is server-owned: ",
            error_cls=MiniCPMO45ClientRuntimeConfigError,
        )

    async def _prepare_first_append_context(
        self,
        runtime: dict[str, object],
        *,
        config: DuplexSessionConfig,
        model_config: ModelConfig | None,
        tokenizer: PreTrainedTokenizerBase | None,
        initial_user_text: object,
        ref_sample_count: int | None,
    ) -> None:
        """Budget the model-specific session template using the normalized reference length."""
        ctx_cache = self._context_tokens_cache
        backend = getattr(tokenizer, "backend_tokenizer", None)
        cacheable = (
            tokenizer is not None
            and (config.instructions is None or isinstance(config.instructions, str))
            and (initial_user_text is None or isinstance(initial_user_text, str))
        )
        stage0_params = _stage_config_value(runtime, "duplex_stage_sampling_params", 0)
        ctx_key = (
            id(tokenizer),
            config.instructions,
            initial_user_text,
            ref_sample_count,
            tuple(stage0_params.get("stop_token_ids", ())) if isinstance(stage0_params, dict) else (),
            runtime.get("duplex_scheduler_token_id"),
            _coerce_int(getattr(tokenizer, "eos_token_id", None)),
            tuple(getattr(tokenizer, "all_special_ids", ()) or ()),
            frozenset(backend.get_added_tokens_decoder().items()) if isinstance(backend, Tokenizer) else None,
        )
        cached = ctx_cache.get(ctx_key) if cacheable else None
        if cached is not None and cached[0] is tokenizer:
            ctx_cache.move_to_end(ctx_key)
            runtime.update(_copy_context_tokens_entry(cached[1]))
            return
        context: dict[str, object] = {}
        if "ref_audio_data" in runtime:
            context["ref_audio_data"] = runtime["ref_audio_data"]
        _apply_first_append_context_tokens(
            context,
            tokenizer=tokenizer,
            instructions=config.instructions,
            initial_user_text=initial_user_text,
            ref_sample_count=ref_sample_count,
        )
        context.pop("ref_audio_data", None)
        runtime.update(context)
        if cacheable and "duplex_window_special_token_ids" in context:
            ctx_cache[ctx_key] = (tokenizer, _copy_context_tokens_entry(context))
            if len(ctx_cache) > 64:
                ctx_cache.popitem(last=False)

    async def _reference_audio(self, uri: str, model_config: ModelConfig | None) -> tuple[str, int]:
        async def decode() -> tuple[str, int]:
            wav, sr = await resolve_ref_audio(uri, model_config=model_config)
            return await asyncio.to_thread(_encode_reference, wav, sr)

        # Never reuse mutable resources or bypass a session's media access checks.
        if not isinstance(uri, str) or not uri.startswith("data:"):
            return await decode()
        cache = self._data_ref_audio_cache
        cached = cache.get(uri)
        if cached is not None:
            if len(cache) > 1:
                cache.move_to_end(uri)
            return cached

        flights = self._data_ref_audio_inflight
        flight = flights.get(uri)
        if flight is None:
            task = asyncio.create_task(decode())
            # The last waiter can disconnect just as the decoder fails.
            task.add_done_callback(lambda done: None if done.cancelled() else done.exception())
            flight = flights[uri] = _ReferenceFlight(task)
        flight.waiters += 1
        try:
            # The creator is a waiter too. One disconnect cannot cancel a peer.
            result = await asyncio.shield(flight.task)
            # Bound retained media as well as the entry count. Oversized voices
            # still use the same normalization and can share an in-flight decode.
            if len(uri) + len(result[0]) <= 2 * 1024 * 1024:
                cache[uri] = result
                if len(cache) > 64:
                    cache.popitem(last=False)
            return result
        finally:
            flight.waiters -= 1
            if not flight.waiters:
                flights.pop(uri)
                if not flight.task.done():
                    flight.task.cancel()

    async def _encode_default_reference_cached(
        self,
        waveform: NDArray[np.float32],
        sample_rate: int,
    ) -> tuple[str, int]:
        """Encode and cache a model-bundled default reference waveform with single-flight coalescing."""
        samples = np.asarray(waveform, dtype=np.float32)
        raw = samples.base
        if not isinstance(raw, bytes) or not samples.flags.c_contiguous or samples.nbytes != len(raw):
            raw = samples.tobytes()
        key = (raw, samples.shape, int(sample_rate))
        cache = self._default_ref_encoded_cache
        cached = cache.get(key)
        if cached is not None:
            cache.move_to_end(key)
            return cached

        flights = self._default_ref_encoded_inflight
        flight = flights.get(key)
        if flight is None:
            snapshot = np.frombuffer(raw, dtype=np.float32).reshape(samples.shape)
            task = asyncio.create_task(asyncio.to_thread(_encode_reference, snapshot, int(sample_rate)))
            task.add_done_callback(lambda done: None if done.cancelled() else done.exception())
            flight = flights[key] = _ReferenceFlight(task)
        flight.waiters += 1
        try:
            ref_b64, ref_sample_count = await asyncio.shield(flight.task)
            cache[key] = (ref_b64, ref_sample_count)
            if len(cache) > 8:
                cache.popitem(last=False)
            return ref_b64, ref_sample_count
        finally:
            flight.waiters -= 1
            if not flight.waiters:
                flights.pop(key, None)
                if not flight.task.done():
                    flight.task.cancel()

    async def prepare_runtime_config(
        self, config: DuplexSessionConfig, *, model_config: ModelConfig | None
    ) -> dict[str, object]:
        extra_body = dict(config.extra_body)
        if any(key in extra_body for key in ("ref_audio_path", "tts_ref_audio_path")):
            raise MiniCPMO45ClientRuntimeConfigError(
                "ref_audio_path is not accepted by duplex sessions; use ref_audio URI instead",
                code="unsupported_ref_audio_path",
            )
        runtime_config: dict[str, object] = {"instructions": config.instructions}
        window_config = self._pop_window_config(extra_body) or MiniCPMO45DuplexWindowConfig()
        runtime_config["duplex_window_config"] = window_config.as_dict()
        # ``duplex_initial_user_text`` is the older extra_body spelling and
        # still works; the session field is the framework-level one.
        initial_user_text = extra_body.pop("duplex_initial_user_text", None)
        if not (isinstance(initial_user_text, str) and initial_user_text):
            initial_user_text = config.initial_user_text
        if isinstance(initial_user_text, str) and initial_user_text:
            runtime_config["initial_user_text"] = initial_user_text
        tokenizer = await self._tokenizer_for(model_config)
        runtime_config[TOKENIZER_KEY] = _tokenizer_key(model_config)
        backend = getattr(tokenizer, "backend_tokenizer", None)
        if isinstance(backend, Tokenizer):
            self.data_plane.tokenizer = backend
        elif self.data_plane.thinker_only:
            raise DuplexRuntimeConfigError("MiniCPM-o Thinker-only output requires a fast tokenizer.")
        _apply_default_scheduler_policy(
            runtime_config,
            config=config,
            tokenizer=tokenizer,
            model_config=model_config,
            include_vision_tile_pixels=self._uses_vision_tile_pixels,
        )
        listen_scale, listen_top_k = _duplex_listen_knobs(extra_body)
        runtime_config["duplex_listen_prob_scale"] = listen_scale
        # 0 spells "absent" so the prompt builder's tolerant read maps it back
        # to the disabled knob.
        runtime_config["duplex_listen_top_k"] = listen_top_k if listen_top_k is not None else 0
        runtime_config["duplex_keep_listen_on_speech"] = _allow_speech_interruption(extra_body)

        ref_audio = config.ref_audio
        extra_ref_audio = extra_body.get("ref_audio")
        if ref_audio is None and isinstance(extra_ref_audio, str):
            extra_body.pop("ref_audio")
            ref_audio = extra_ref_audio
        extra_tts_ref_audio = extra_body.get("tts_ref_audio")
        if ref_audio is None and isinstance(extra_tts_ref_audio, str):
            extra_body.pop("tts_ref_audio")
            ref_audio = extra_tts_ref_audio

        capabilities = self.deployment_capabilities(max_sessions=1)
        requests_audio = "audio" in capabilities.resolve_output_modalities(config.modalities)
        default_ref_audio = None
        if ref_audio is None and requests_audio:
            default_ref_audio = await resolve_default_ref_audio(model_config, self.default_prompt_names)
            if default_ref_audio is None:
                names = self.default_prompt_names or ("HT_ref_audio.wav",)
                assets = " or ".join(f"assets/{name}" for name in names)
                raise MiniCPMO45ClientRuntimeConfigError(
                    f"MiniCPM-o duplex audio output requires ref_audio or the model-bundled {assets}",
                    code="ref_audio_required",
                )

        ref_sample_count = None
        if ref_audio is not None or default_ref_audio is not None:
            if default_ref_audio is None:
                assert ref_audio is not None
                ref_b64, ref_sample_count = await self._reference_audio(ref_audio, model_config)
            else:
                ref_b64, ref_sample_count = await self._encode_default_reference_cached(*default_ref_audio)
            runtime_config["ref_audio_data"] = ref_b64
            if default_ref_audio is not None:
                runtime_config["duplex_default_reference"] = True
            runtime_config["ref_audio_format"] = "pcm_f32le"
            runtime_config["ref_audio_sample_rate_hz"] = 16000

        await self._prepare_first_append_context(
            runtime_config,
            config=config,
            model_config=model_config,
            tokenizer=tokenizer,
            initial_user_text=initial_user_text,
            ref_sample_count=ref_sample_count,
        )
        config.extra_body = extra_body
        config.ref_audio = None
        return runtime_config

    def runtime_config_for_update(
        self,
        config: DuplexSessionConfig,
        current: Mapping[str, object],
    ) -> dict[str, object]:
        runtime_config = deepcopy(dict(current))
        extra_body = dict(config.extra_body)
        requested_window = self._pop_window_config(extra_body)
        if requested_window is not None:
            reject_changed_runtime_value(
                requested_window.as_dict(),
                runtime_config.get("duplex_window_config"),
                message="sliding-window configuration cannot be changed after the session is created",
                code="sliding_window_update_unsupported",
                error_cls=MiniCPMO45ClientRuntimeConfigError,
            )
        config.extra_body = extra_body
        reject_changed_runtime_value(
            config.instructions,
            runtime_config.get("instructions"),
            message="instructions cannot be changed after the session is created",
            code="instructions_update_unsupported",
            error_cls=MiniCPMO45ClientRuntimeConfigError,
        )
        listen_scale, listen_top_k = _duplex_listen_knobs(extra_body)
        reject_changed_runtime_value(
            listen_scale,
            runtime_config.get("duplex_listen_prob_scale"),
            message="listen decision knobs cannot be changed after the session is created",
            code="listen_knobs_update_unsupported",
            error_cls=MiniCPMO45ClientRuntimeConfigError,
        )
        reject_changed_runtime_value(
            listen_top_k if listen_top_k is not None else 0,
            runtime_config.get("duplex_listen_top_k"),
            message="listen decision knobs cannot be changed after the session is created",
            code="listen_knobs_update_unsupported",
            error_cls=MiniCPMO45ClientRuntimeConfigError,
        )
        reject_changed_runtime_value(
            _allow_speech_interruption(extra_body),
            runtime_config.get("duplex_keep_listen_on_speech", False),
            message="allow_speech_interruption cannot be changed after the session is created",
            code="allow_speech_interruption_update_unsupported",
            error_cls=MiniCPMO45ClientRuntimeConfigError,
        )
        stage_max_tokens = runtime_config.get("duplex_stage_max_tokens")
        stage_max_tokens = deepcopy(stage_max_tokens) if isinstance(stage_max_tokens, dict) else {}
        stage_max_tokens["0"] = (
            config.max_tokens if isinstance(config.max_tokens, int) and config.max_tokens > 0 else 20
        )
        stage_max_tokens.setdefault("1", 8192)
        runtime_config["duplex_stage_max_tokens"] = stage_max_tokens

        stage_sampling = runtime_config.get("duplex_stage_sampling_params")
        stage_sampling = deepcopy(stage_sampling) if isinstance(stage_sampling, dict) else {}
        stage0 = stage_sampling.get("0")
        stage0 = deepcopy(stage0) if isinstance(stage0, dict) else {}
        stage0["temperature"] = config.temperature if config.temperature is not None else 0.7
        stage0["top_p"] = config.top_p if config.top_p is not None else 0.8
        stage0["top_k"] = config.top_k if config.top_k is not None else 20
        stage_sampling["0"] = stage0
        runtime_config["duplex_stage_sampling_params"] = stage_sampling
        return runtime_config

    @staticmethod
    def _pop_window_config(extra_body: dict[str, object]) -> MiniCPMO45DuplexWindowConfig | None:
        names = (
            "sliding_window_mode",
            "basic_dual_span",
            "basic_window_high_tokens",
            "basic_window_low_tokens",
            "context_previous_max_tokens",
            "context_max_units",
        )
        provided = {name: extra_body.pop(name) for name in names if name in extra_body}
        if not provided:
            return None
        try:
            return MiniCPMO45DuplexWindowConfig.from_mapping(provided)
        except ValueError as exc:
            raise MiniCPMO45ClientRuntimeConfigError(str(exc), code="invalid_sliding_window_config") from exc


__all__ = [
    "PRIVATE_RUNTIME_CONFIG_KEYS",
    "TOKENIZER_KEY",
    "MiniCPMO45ClientRuntimeConfigError",
    "MiniCPMO45DuplexPlugin",
    "build_duplex_data_plane_prompt",
    "duplex_first_append_context_reserve",
    "duplex_first_append_unit_count",
    "duplex_payload_is_exact_chunks",
    "duplex_scheduler_token_budget",
    "normalize_ref_audio",
    "resolve_ref_audio",
]
