# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MiniCPM-o 4.5 Thinker-to-Talker and Talker-to-Code2Wav bridges."""

import hashlib
import threading
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch
from tokenizers import Tokenizer
from tokenizers.decoders import DecodeStream
from vllm.inputs import TextPrompt
from vllm.logger import init_logger

from vllm_omni.data_entry_keys import CodesStruct, MetaStruct, OmniPayloadStruct
from vllm_omni.engine.duplex.intermediate import (
    build_duplex_intermediate_buffer,
    set_ref_audio,
    set_tts_handoff,
)
from vllm_omni.errors import OmniClientError
from vllm_omni.inputs.data import OmniTokensPrompt
from vllm_omni.model_executor.models.minicpmo_4_5 import (
    MINICPMO45_DUPLEX_CODEC_TOKENS_PER_CHUNK,
    MINICPMO45_DUPLEX_TURN_END_CODEC_TOKENS,
)
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.delegation import (
    decode_with_delegate_tags,
    delegate_speech_boundary,
    filter_delegate_condition,
)
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.duplex_prompt_snapshot import unpack_duplex_prompt_ids
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.policy import MiniCPMO45DuplexPolicy
from vllm_omni.model_executor.models.minicpmo_4_5.handoff import (
    SPEECH_FLUSH_KEY,
    TEXT_WITHOUT_AUDIO_KEY,
    pack_handoff_tensor,
    unpack_handoff_tensor,
)
from vllm_omni.model_executor.models.minicpmo_4_5.pipeline import MINICPMO45_REFERENCE_AUDIO_KEY

logger = init_logger(__name__)
_MINICPMO45_ASYNC_STATE = "_minicpmo45_async_codec_state"
_MINICPMO45_STREAM_RECORD = "_minicpmo45_async_stream_record"
_MINICPMO45_SILENCE_CODE = 4218
_MINICPMO45_MIN_STREAM_BODY_FRAMES = 5
_NATIVE_REF_AUDIO_PACK_CACHE_MAX_ENTRIES = 64
_NATIVE_REF_AUDIO_MAX_KEY_CHARS = 512 * 1024
_NATIVE_REF_AUDIO_PACK_CACHE: OrderedDict[tuple[int, str | bytes, int], tuple[bytes, int]] = OrderedDict()
_NATIVE_REF_AUDIO_PACK_CACHE_LOCK = threading.Lock()


class _MiniCPMO45MetaStruct(MetaStruct):
    """Model-owned metadata for the split Talker-to-Code2Wav bridge."""

    ref_audio_sr: int | None = None
    native_duplex_segment_text: str | None = None
    llm_output_text_utf8: torch.Tensor | None = None
    duplex_turn_id: int | None = None
    duplex_epoch: int | None = None
    segment_end: bool | None = None
    turn_end: bool | None = None
    text_without_audio: bool | None = None
    tts_is_last_chunk: bool | None = None


def _extract_first_audio_ref(multi_modal_data):
    if not isinstance(multi_modal_data, dict):
        return None
    audio_data = multi_modal_data.get("audio")
    if audio_data is None:
        return None
    if isinstance(audio_data, list):
        if not audio_data:
            return None
        audio_data = audio_data[0]

    samples = None
    sample_rate = None
    if isinstance(audio_data, tuple) and len(audio_data) >= 2:
        samples, sample_rate = audio_data[0], audio_data[1]
    elif isinstance(audio_data, dict):
        sample_rate = audio_data.get("sample_rate") or audio_data.get("sampling_rate") or audio_data.get("sr")
        for key in ("audio", "wav", "samples", "array", "waveform"):
            if key in audio_data:
                samples = audio_data[key]
                break
    if samples is None or sample_rate is None:
        return None

    waveform = torch.as_tensor(samples, dtype=torch.float32)
    if waveform.ndim > 1:
        if waveform.shape[0] <= 2 and waveform.shape[-1] > waveform.shape[0]:
            waveform = waveform.mean(dim=0)
        else:
            waveform = waveform.mean(dim=-1)
    return waveform.reshape(-1).cpu(), int(sample_rate)


def _extract_prompt_reference_audio(
    prompt_item: OmniTokensPrompt | TextPrompt | None,
) -> tuple[torch.Tensor, int] | None:
    if isinstance(prompt_item, Mapping):
        multi_modal_data = prompt_item.get("multi_modal_data")
        serving_reference_audio = prompt_item.get(MINICPMO45_REFERENCE_AUDIO_KEY)
    else:
        multi_modal_data = getattr(prompt_item, "multi_modal_data", None)
        serving_reference_audio = getattr(prompt_item, MINICPMO45_REFERENCE_AUDIO_KEY, None)

    reference_audio = _extract_first_audio_ref(multi_modal_data)
    if reference_audio is not None:
        return reference_audio

    return _extract_first_audio_ref({"audio": serving_reference_audio})


# The prewarm payload rides inline in the placeholder request; a longer
# reference is left to the chunk-0 path alone.
_CODE2WAV_PREWARM_MAX_REF_SECONDS = 60


def code2wav_prewarm_payload(prompt: Any) -> dict[str, Any] | None:
    """Return the reference Code2Wav can prepare before its first chunk.

    Uses the same extractor as ``llm2tts``, so the waveform and sample rate
    match the reference chunk 0 later carries and hit the same
    content-addressed caches. Returns ``None`` when there is nothing to send.
    """
    try:
        reference_audio = _extract_prompt_reference_audio(prompt)
        if reference_audio is None:
            return None
        waveform, sample_rate = reference_audio
        if sample_rate <= 0 or waveform.numel() == 0:
            return None
        if waveform.numel() > _CODE2WAV_PREWARM_MAX_REF_SECONDS * sample_rate:
            return None
        return {"ref_audio": waveform.contiguous(), "ref_audio_sr": int(sample_rate)}
    except Exception:
        logger.debug("MiniCPM-o 4.5 Code2Wav prewarm payload skipped", exc_info=True)
        return None


def _extract_native_runtime_ref_audio(data_plane_metadata):
    if not isinstance(data_plane_metadata, dict):
        return None
    runtime_config = data_plane_metadata.get("runtime_config")
    if not isinstance(runtime_config, dict):
        return None
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex.input import decode_native_ref_audio_from_config

    waveform = decode_native_ref_audio_from_config({"extra_body": runtime_config})
    if waveform is None:
        return None
    sample_rate = runtime_config.get("ref_audio_sample_rate_hz") or 16000
    return torch.as_tensor(waveform, dtype=torch.float32).reshape(-1).cpu(), int(sample_rate)


def _pack_native_runtime_ref_audio(data_plane_metadata) -> tuple[bytes, int] | None:
    """Decode and pack inline native-duplex ref audio with bounded LRU reuse.

    ``pack_handoff_tensor`` produces immutable ``bytes``, so caching the packed
    snapshot eliminates repeated base64 decode, float32 allocation, and
    serialization across speech units without any tensor-aliasing risk.
    CPython caches the hash of each immutable string. Keep normal references
    as keys for constant-time identity hits, and only a digest for large ones.
    """
    if not isinstance(data_plane_metadata, dict):
        return None
    runtime_config = data_plane_metadata.get("runtime_config")
    if not isinstance(runtime_config, dict):
        return None
    audio_data = runtime_config.get("ref_audio_data")
    fmt = runtime_config.get("ref_audio_format") or "pcm_f32le"
    raw_sr = runtime_config.get("ref_audio_sample_rate_hz") or 16000
    cache_key: tuple[int, str | bytes, int] | None = None
    if (
        type(audio_data) is str
        and fmt == "pcm_f32le"
        and "ref_audio_path" not in runtime_config
        and "tts_ref_audio_path" not in runtime_config
    ):
        try:
            sample_rate = int(raw_sr)
        except (TypeError, ValueError):
            sample_rate = -1
        if sample_rate > 0:
            key: str | bytes = (
                audio_data
                if len(audio_data) <= _NATIVE_REF_AUDIO_MAX_KEY_CHARS
                else hashlib.sha256(audio_data.encode("utf-8")).digest()
            )
            resolved_key: tuple[int, str | bytes, int] = (len(audio_data), key, sample_rate)
            cache_key = resolved_key
            with _NATIVE_REF_AUDIO_PACK_CACHE_LOCK:
                cached = _NATIVE_REF_AUDIO_PACK_CACHE.get(resolved_key)
                if cached is not None:
                    _NATIVE_REF_AUDIO_PACK_CACHE.move_to_end(resolved_key)
                    return cached
    ref_audio = _extract_native_runtime_ref_audio(data_plane_metadata)
    if ref_audio is None:
        return None
    ref_waveform, ref_sr = ref_audio
    packed = (pack_handoff_tensor(ref_waveform), ref_sr)
    if cache_key is not None:
        with _NATIVE_REF_AUDIO_PACK_CACHE_LOCK:
            _NATIVE_REF_AUDIO_PACK_CACHE[cache_key] = packed
            _NATIVE_REF_AUDIO_PACK_CACHE.move_to_end(cache_key)
            while len(_NATIVE_REF_AUDIO_PACK_CACHE) > _NATIVE_REF_AUDIO_PACK_CACHE_MAX_ENTRIES:
                _NATIVE_REF_AUDIO_PACK_CACHE.popitem(last=False)
    return packed


_INT_TORCH_DTYPES = frozenset((torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64))


def _coerce_token_id_list(value):
    if value is None:
        return None
    if hasattr(value, "detach"):
        try:
            t = value.detach().cpu().reshape(-1)
            value = t.tolist()
            if type(t) is torch.Tensor and t.dtype in _INT_TORCH_DTYPES:
                return value
        except (AttributeError, RuntimeError, TypeError, ValueError, IndexError, OverflowError):
            return None
    if isinstance(value, list) and value and isinstance(value[0], list):
        value = value[0]
    if not isinstance(value, (list, tuple)):
        return None
    if type(value) in (list, tuple) and all(type(item) is int for item in value):
        return list(value)
    out = []
    for item in value:
        try:
            out.append(int(item))
        except (TypeError, ValueError, OverflowError, RuntimeError):
            return None
    return out


def _coerce_int(value):
    if value is None:
        return None
    if type(value) is int:
        return value
    # Output accumulation can concatenate repeated scalar metadata snapshots.
    while isinstance(value, (list, tuple)):
        if len(value) == 0:
            return None
        value = value[0]
    if value is None:
        return None
    if type(value) is int:
        return value
    try:
        if type(value) is torch.Tensor:
            numel = value.numel()
            if numel == 0:
                return None
            value = value.item() if numel == 1 else value[(0,) * value.ndim].item()
        elif hasattr(value, "detach"):
            flat = value.detach().cpu().reshape(-1)
            if flat.numel() == 0:
                return None
            value = flat[0].item()
        return int(value)
    except (AttributeError, RuntimeError, TypeError, ValueError, IndexError, OverflowError):
        return None


def _to_transport_list(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    if isinstance(value, torch.Tensor):
        return value.tolist()
    return value


def _codec_config(transfer_manager: Any, *, first_chunk: bool = False) -> tuple[int, int]:
    connector = getattr(transfer_manager, "connector", None)
    raw_config = getattr(connector, "config", {}) or {}
    config = raw_config.get("extra", raw_config) if isinstance(raw_config, dict) else {}
    config = config if isinstance(config, dict) else {}
    chunk_frames = int(config.get("codec_chunk_frames", 25))
    if first_chunk:
        chunk_frames = int(config.get("codec_first_chunk_frames", chunk_frames))
    left_context_frames = int(config.get("codec_left_context_frames", 3))
    if chunk_frames <= 0 or left_context_frames < 0:
        raise ValueError(
            "Invalid MiniCPM-o codec chunk config: "
            f"codec_chunk_frames={chunk_frames}, "
            f"codec_left_context_frames={left_context_frames}"
        )
    return chunk_frames, left_context_frames


def _early_first_packet_tokens(transfer_manager: Any) -> int:
    connector = getattr(transfer_manager, "connector", None)
    raw_config = getattr(connector, "config", {}) or {}
    config = raw_config.get("extra", raw_config) if isinstance(raw_config, dict) else {}
    config = config if isinstance(config, dict) else {}
    early_first_tokens = int(config.get("tts_early_first_packet_tokens", 0) or 0)
    if early_first_tokens < 0:
        raise ValueError(f"Invalid MiniCPM-o early first-packet token count: {early_first_tokens}")
    return early_first_tokens


def _request_intermediate_section(request: object, section: str) -> dict[str, object]:
    merged: dict[str, object] = {}
    for attribute in ("additional_information", "model_intermediate_buffer"):
        information = getattr(request, attribute, None)
        if isinstance(information, Mapping):
            values = information.get(section)
            if isinstance(values, Mapping):
                merged.update(values)
    return merged


def _codec_scalars(value: Any) -> list[int]:
    """Normalize one request-routed codec delta to CPU scalar token IDs."""
    if value is None:
        return []
    if isinstance(value, torch.Tensor):
        if value.numel() == 0:
            return []
        if value.device.type == "cpu" and value.dtype == torch.long:
            return value.detach().reshape(-1).tolist()
        return value.detach().to(device="cpu", dtype=torch.long).reshape(-1).tolist()
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        scalars: list[int] = []
        for item in value:
            scalars.extend(_codec_scalars(item))
        return scalars
    if isinstance(value, (int, bool)):
        return [int(value)]
    raise TypeError(f"Unsupported MiniCPM-o codec delta type: {type(value).__name__}")


def _codec_route_matches(output: Mapping, request_id: str) -> bool:
    meta = output.get("meta")
    routed_id = meta.get("request_id") if isinstance(meta, Mapping) else None
    if routed_id is None:
        routed_id = output.get("meta.request_id", output.get("request_id"))
    return routed_id is None or str(routed_id) == request_id


def _codec_fields(output: Mapping) -> tuple[Any, Any]:
    codes, meta = output.get("codes"), output.get("meta")
    audio = codes.get("audio") if isinstance(codes, Mapping) else output.get("codes.audio")
    valid = meta.get("codec_frame_valid") if isinstance(meta, Mapping) else None
    return audio, valid if valid is not None else output.get("meta.codec_frame_valid")


def _extract_codec_delta(pooling_output: Any, request_id: str) -> list[int]:
    if pooling_output is None:
        return []
    if isinstance(pooling_output, Mapping):
        if not _codec_route_matches(pooling_output, request_id):
            return []
        audio, valid = _codec_fields(pooling_output)
        if isinstance(valid, torch.Tensor) and isinstance(audio, torch.Tensor):
            # Device codec outputs carry a validity mask; prefill rows can
            # carry empty audio and masks. reshape(0, -1) is ambiguous even
            # for a correctly empty codec delta.
            if valid.numel() == 0 and audio.numel() == 0:
                return []
            if not valid.numel() or audio.numel() % valid.numel():
                raise OmniClientError("MiniCPM-o codec audio cannot be reshaped to match codec_frame_valid")
            rows = valid.detach().reshape(-1)
            if rows.device.type != "cpu":
                rows = rows.to(device="cpu")
            if rows.dtype != torch.bool:
                rows = rows.bool()
            audio = audio.detach().cpu().reshape(rows.numel(), -1)[rows]
        return _codec_scalars(audio)
    if isinstance(pooling_output, Sequence) and not isinstance(
        pooling_output,
        (str, bytes, bytearray),
    ):
        delta: list[int] = []
        for item in pooling_output:
            values = _extract_codec_delta(item, request_id) if isinstance(item, Mapping) else _codec_scalars(item)
            delta.extend(values)
        return delta
    return _codec_scalars(pooling_output)


def _drop_codec_state(transfer_manager: Any, request_id: str) -> None:
    request_payload = getattr(transfer_manager, "request_payload", None)
    if isinstance(request_payload, dict):
        container = request_payload.get(request_id)
        if isinstance(container, dict):
            container.pop(_MINICPMO45_ASYNC_STATE, None)
            if not container:
                request_payload.pop(request_id, None)
        else:
            request_payload.pop(request_id, None)
    code_accumulators = getattr(transfer_manager, "code_prompt_token_ids", None)
    if isinstance(code_accumulators, dict):
        code_accumulators.pop(request_id, None)


def _is_aborted(request: Any) -> bool:
    # V1 passes the scheduler request; the MRv2 native transport passes a
    # snapshot that carries no status and marks a cancelled terminal instead.
    if getattr(request, "aborted", False) is True:
        return True
    status_name = getattr(getattr(request, "status", None), "name", "")
    return any(marker in status_name for marker in ("ABORT", "CANCEL", "IGNORED", "ERROR"))


_REF_AUDIO_UNPACK_CACHE_MAX_ENTRIES = 16
_REF_AUDIO_UNPACK_CACHE: OrderedDict[tuple[int, bytes], torch.Tensor] = OrderedDict()
_REF_AUDIO_BYTES_ID_CACHE: OrderedDict[int, tuple[bytes, torch.Tensor]] = OrderedDict()
_REF_AUDIO_BYTES_SAMPLE_CACHE: OrderedDict[tuple[int, bytes, bytes, bytes], tuple[bytes, torch.Tensor]] = OrderedDict()
_REF_AUDIO_UNPACK_CACHE_LOCK = threading.Lock()
_BOOL_TRUE = torch.tensor(True, dtype=torch.bool)
_BOOL_FALSE = torch.tensor(False, dtype=torch.bool)
_EMPTY_LONG_CPU = torch.empty(0, dtype=torch.long)
_ZERO_LONG_CPU = torch.tensor([0], dtype=torch.long)
_EMPTY_U8_CPU = torch.empty(0, dtype=torch.uint8)


def _unpack_ref_audio_cached(value: object) -> object:
    """Cache deserialized packed ref-audio tensors across concurrent first chunks."""
    if not isinstance(value, bytes) or len(value) <= 1024:
        return unpack_handoff_tensor(value)
    obj_id = id(value)
    nbytes = len(value)
    mid = nbytes >> 1
    sample_key = (nbytes, value[:64], value[mid : mid + 64], value[-64:])
    with _REF_AUDIO_UNPACK_CACHE_LOCK:
        id_hit = _REF_AUDIO_BYTES_ID_CACHE.get(obj_id)
        if id_hit is not None and id_hit[0] is value:
            _REF_AUDIO_BYTES_ID_CACHE.move_to_end(obj_id)
            return id_hit[1]
        sample_hit = _REF_AUDIO_BYTES_SAMPLE_CACHE.get(sample_key)
    # Verify exact byte-for-byte equality outside the lock (~10 us memcmp vs ~350 us sha256).
    if sample_hit is not None and sample_hit[0] == value:
        with _REF_AUDIO_UNPACK_CACHE_LOCK:
            if sample_key in _REF_AUDIO_BYTES_SAMPLE_CACHE:
                _REF_AUDIO_BYTES_SAMPLE_CACHE.move_to_end(sample_key)
            _REF_AUDIO_BYTES_ID_CACHE[obj_id] = (value, sample_hit[1])
            _REF_AUDIO_BYTES_ID_CACHE.move_to_end(obj_id)
            while len(_REF_AUDIO_BYTES_ID_CACHE) > _REF_AUDIO_UNPACK_CACHE_MAX_ENTRIES * 2:
                _REF_AUDIO_BYTES_ID_CACHE.popitem(last=False)
        return sample_hit[1]
    cache_key = (nbytes, hashlib.sha256(value).digest())
    with _REF_AUDIO_UNPACK_CACHE_LOCK:
        cached = _REF_AUDIO_UNPACK_CACHE.get(cache_key)
        if cached is not None:
            _REF_AUDIO_UNPACK_CACHE.move_to_end(cache_key)
            _REF_AUDIO_BYTES_SAMPLE_CACHE[sample_key] = (value, cached)
            _REF_AUDIO_BYTES_SAMPLE_CACHE.move_to_end(sample_key)
            while len(_REF_AUDIO_BYTES_SAMPLE_CACHE) > _REF_AUDIO_UNPACK_CACHE_MAX_ENTRIES:
                _REF_AUDIO_BYTES_SAMPLE_CACHE.popitem(last=False)
            _REF_AUDIO_BYTES_ID_CACHE[obj_id] = (value, cached)
            _REF_AUDIO_BYTES_ID_CACHE.move_to_end(obj_id)
            while len(_REF_AUDIO_BYTES_ID_CACHE) > _REF_AUDIO_UNPACK_CACHE_MAX_ENTRIES * 2:
                _REF_AUDIO_BYTES_ID_CACHE.popitem(last=False)
            return cached
    with torch.inference_mode(False):
        unpacked = unpack_handoff_tensor(value)
    if isinstance(unpacked, torch.Tensor) and unpacked.dtype == torch.float32 and unpacked.device.type == "cpu":
        with torch.inference_mode(False):
            normalized = unpacked.reshape(-1).contiguous()
        with _REF_AUDIO_UNPACK_CACHE_LOCK:
            _REF_AUDIO_UNPACK_CACHE[cache_key] = normalized
            _REF_AUDIO_UNPACK_CACHE.move_to_end(cache_key)
            while len(_REF_AUDIO_UNPACK_CACHE) > _REF_AUDIO_UNPACK_CACHE_MAX_ENTRIES:
                _REF_AUDIO_UNPACK_CACHE.popitem(last=False)
            _REF_AUDIO_BYTES_SAMPLE_CACHE[sample_key] = (value, normalized)
            _REF_AUDIO_BYTES_SAMPLE_CACHE.move_to_end(sample_key)
            while len(_REF_AUDIO_BYTES_SAMPLE_CACHE) > _REF_AUDIO_UNPACK_CACHE_MAX_ENTRIES:
                _REF_AUDIO_BYTES_SAMPLE_CACHE.popitem(last=False)
            _REF_AUDIO_BYTES_ID_CACHE[obj_id] = (value, normalized)
            _REF_AUDIO_BYTES_ID_CACHE.move_to_end(obj_id)
            while len(_REF_AUDIO_BYTES_ID_CACHE) > _REF_AUDIO_UNPACK_CACHE_MAX_ENTRIES * 2:
                _REF_AUDIO_BYTES_ID_CACHE.popitem(last=False)
        return normalized
    return unpacked


def tts2code2wav_async_chunk(
    transfer_manager: Any,
    multimodal_output: Any,
    request: Any,
    is_finished: bool = False,
    *,
    unit_aligned: bool = False,
    _preextracted_delta: list[int] | None = None,
    _codec_cfg: tuple[int, int] | None = None,
    _early_first_tokens: int | None = None,
) -> OmniPayloadStruct | None:
    """Stream request-owned MiniCPM-o codec windows to Code2Wav."""
    external_id = getattr(request, "external_req_id", None)
    internal_id = getattr(request, "request_id", None)
    request_id = str(external_id if external_id is not None else internal_id)
    internal_id = str(internal_id if internal_id is not None else request_id)
    if isinstance(multimodal_output, Mapping) and not _codec_route_matches(multimodal_output, request_id):
        # A foreign turn fence or transcript must not mutate this request's stream.
        if not _is_aborted(request):
            return None
        multimodal_output = None
    output_meta = multimodal_output.get("meta") if isinstance(multimodal_output, Mapping) else None
    output_meta = output_meta if isinstance(output_meta, Mapping) else {}
    native_duplex = bool(_coerce_int(output_meta.get("native_duplex")))
    duplex_epoch = _coerce_int(output_meta.get("duplex_epoch"))
    duplex_turn_id = _coerce_int(output_meta.get("duplex_turn_id"))
    segment_text_utf8 = output_meta.get("llm_output_text_utf8")
    if isinstance(segment_text_utf8, (list, tuple)) and len(segment_text_utf8) > 0:
        segment_text_utf8 = segment_text_utf8[0]
    if not isinstance(segment_text_utf8, torch.Tensor):
        segment_text_utf8 = None
    turn_end = bool(_coerce_int(output_meta.get("turn_end")))
    speech_flush = bool(_coerce_int(output_meta.get(SPEECH_FLUSH_KEY)))
    text_without_audio = bool(_coerce_int(output_meta.get(TEXT_WITHOUT_AUDIO_KEY)))
    duplex_turn_key = (duplex_epoch, duplex_turn_id)
    # /v1/live/sessions: the request spans the whole session. Each unit's
    # segment end flushes its audio; only a turn end closes the stream, and
    # the next turn starts a fresh codec stream (official MiniCPMODuplex
    # resets Token2Wav per turn).
    live = bool(_coerce_int(output_meta.get("minicpmo_live")))
    live_turn_end = live and bool(_coerce_int(output_meta.get("live_turn_end")))

    request_payload = getattr(transfer_manager, "request_payload", None)
    if request_payload is None:
        request_payload = {}
        transfer_manager.request_payload = request_payload
    container = request_payload.get(request_id)
    if not isinstance(container, dict):
        container = {}
        request_payload[request_id] = container

    record = container.get(_MINICPMO45_STREAM_RECORD)
    if not isinstance(record, dict):
        record = {
            "internal_id": internal_id,
            "cache_epoch": 0,
            "chunk_seq": 0,
            "retired_internal_ids": set(),
            "last_terminal_turn": None,
        }
        container[_MINICPMO45_STREAM_RECORD] = record
    elif internal_id in record["retired_internal_ids"]:
        return None
    elif record["internal_id"] != internal_id:
        record["retired_internal_ids"].add(record["internal_id"])
        record["internal_id"] = internal_id
        record["cache_epoch"] = int(record["cache_epoch"]) + 1
        record["chunk_seq"] = 0
        record["last_terminal_turn"] = None
        record.pop("duplex_turn_key", None)
        record.pop("last_closed_condition", None)
        _drop_codec_state(transfer_manager, request_id)

    if _is_aborted(request):
        record["retired_internal_ids"].add(internal_id)
        _drop_codec_state(transfer_manager, request_id)
        return None

    if native_duplex and all(isinstance(value, int) and value >= 0 for value in duplex_turn_key):
        previous_turn = record.get("duplex_turn_key")
        if previous_turn is not None and duplex_turn_key < previous_turn:
            return None
        if previous_turn is not None and duplex_turn_key != previous_turn and _MINICPMO45_ASYNC_STATE in container:
            # Interruption keeps the request without sending a Talker turn end.
            # Drop its queued codes/text and left context before the next turn.
            # A normal turn end already retired this state and advanced the epoch.
            if record["chunk_seq"]:
                record["cache_epoch"] = int(record["cache_epoch"]) + 1
            record["chunk_seq"] = 0
            _drop_codec_state(transfer_manager, request_id)
        record["duplex_turn_key"] = duplex_turn_key

    # Async scheduling can publish lookahead outputs after this condition's
    # EOS, including after the next condition starts. Fence by the identity
    # captured with the output, not the request's mutable current metadata.
    condition_seq = _coerce_int(output_meta.get("streaming_condition_seq"))
    condition_key = None
    if native_duplex and all(isinstance(value, int) and value >= 0 for value in (*duplex_turn_key, condition_seq)):
        condition_key = (*duplex_turn_key, condition_seq)
        closed = record.get("last_closed_condition")
        if closed is not None and condition_key <= closed:
            return None

    if native_duplex and turn_end and record.get("last_terminal_turn") == duplex_turn_key:
        # Emit an empty replacement snapshot so Code2Wav cannot replay the
        # prior terminal audio when this control-only boundary arrives.
        return OmniPayloadStruct(
            meta=_MiniCPMO45MetaStruct(
                is_segment_finished=torch.tensor(True, dtype=torch.bool),
                replace_runtime_additional_information=True,
            ),
            request_id=request_id,
        )

    state = container.get(_MINICPMO45_ASYNC_STATE)
    if not isinstance(state, dict):
        state = {
            "internal_id": internal_id,
            "pending": [],
            "pending_text_utf8": bytearray(),
            "segment_text_recorded": False,
            "left_context": [],
            "codec_end": 0,
        }
        container[_MINICPMO45_ASYNC_STATE] = state

    pending = state["pending"]
    delta = (
        _preextracted_delta if _preextracted_delta is not None else _extract_codec_delta(multimodal_output, request_id)
    )
    pending.extend(delta)
    pending_text_utf8 = state.get("pending_text_utf8")
    if pending_text_utf8 is None:
        pending_text_utf8 = bytearray()
        state["pending_text_utf8"] = pending_text_utf8
    elif isinstance(pending_text_utf8, list):
        pending_text_utf8 = bytearray(pending_text_utf8)
        state["pending_text_utf8"] = pending_text_utf8
    if native_duplex and not state.get("segment_text_recorded", False) and isinstance(segment_text_utf8, torch.Tensor):
        if segment_text_utf8.numel():
            if (
                segment_text_utf8.device.type == "cpu"
                and segment_text_utf8.dtype == torch.uint8
                and segment_text_utf8.is_contiguous()
            ):
                pending_text_utf8.extend(memoryview(segment_text_utf8.detach().reshape(-1).numpy()))
            else:
                cpu_u8 = segment_text_utf8.detach().to(device="cpu", dtype=torch.uint8).reshape(-1).contiguous()
                pending_text_utf8.extend(memoryview(cpu_u8.numpy()))
            # Talker repeats the unit text on every codec step. Queue it once for
            # the first audio payload or an opted-in text-only unit boundary.
            state["segment_text_recorded"] = True
    request_finished = getattr(request, "is_finished", None)
    finished = bool(is_finished or (callable(request_finished) and request_finished()))
    request_terminal = finished
    # MRv2 materializes sampled ids before publishing this payload. A
    # resumable request is still alive at codec EOS; flush the segment using
    # its confirmed host-side token rather than closing on every turn_end row.
    if native_duplex:
        stop_ids = getattr(getattr(request, "sampling_params", None), "stop_token_ids", ()) or ()
        finished = finished or any(token in stop_ids for token in getattr(request, "sampled_token_ids", ()))
    if finished and condition_key is not None:
        record["last_closed_condition"] = condition_key
    is_first_unit_chunk = unit_aligned and not state["codec_end"]
    if _codec_cfg is None or is_first_unit_chunk:
        chunk_frames, left_context_frames = _codec_config(transfer_manager, first_chunk=is_first_unit_chunk)
    else:
        chunk_frames, left_context_frames = _codec_cfg
    early_first_tokens = (
        _early_first_packet_tokens(transfer_manager) if _early_first_tokens is None else _early_first_tokens
    )
    flush_pending = finished
    if live:
        last_chunk = bool(flush_pending and live_turn_end)
    else:
        last_chunk = bool(flush_pending and (not native_duplex or turn_end or speech_flush))
    early_first_flush = False
    if unit_aligned:
        left_context_frames = 0
        early_first_flush = (
            early_first_tokens > 0
            and not flush_pending
            and int(state["codec_end"]) == 0
            and len(pending) >= early_first_tokens
        )
        if not flush_pending and not early_first_flush:
            if not native_duplex or live or not 13 <= chunk_frames < MINICPMO45_DUPLEX_CODEC_TOKENS_PER_CHUNK - 1:
                return None
            if state.get("sent_partial"):
                return None
            if len(pending) >= chunk_frames:
                state["sent_partial"] = True
        elif flush_pending:
            state.pop("sent_partial", None)
    if not flush_pending and not early_first_flush and len(pending) < chunk_frames:
        return None

    # Native duplex may hold a sub-minimum tail across a segment boundary until
    # its turn-end flush. A Live unit's segment end is its only flush before the
    # next unit, so holding that tail would strand it until more codes arrive
    # (or lose it on abort).
    hold_short_unit = (
        not unit_aligned
        and native_duplex
        and flush_pending
        and not last_chunk
        and 0 < len(pending) < _MINICPMO45_MIN_STREAM_BODY_FRAMES
    )
    new_token_count = 0 if hold_short_unit else (len(pending) if (flush_pending or early_first_flush) else chunk_frames)
    new_codes = pending[:new_token_count]
    del pending[:new_token_count]
    codec_start = int(state["codec_end"])
    codec_end = codec_start + new_token_count

    if new_token_count:
        if codec_start == 0:
            context = [_MINICPMO45_SILENCE_CODE] * left_context_frames
        else:
            context = list(state["left_context"])
        output_codes = [*context, *new_codes]
        history = output_codes
        state["left_context"] = history[-left_context_frames:] if left_context_frames else []
    elif last_chunk and codec_start > 0 and state["left_context"]:
        context = list(state["left_context"])
        output_codes = context
    else:
        context = []
        output_codes = []
    state["codec_end"] = codec_end
    code_flat_numel = len(output_codes)
    final_text_only = False
    if native_duplex and (code_flat_numel > 0 or (unit_aligned and last_chunk) or (text_without_audio and finished)):
        if pending_text_utf8:
            segment_text_utf8 = torch.frombuffer(bytearray(pending_text_utf8), dtype=torch.uint8)
            pending_text_utf8.clear()
        else:
            segment_text_utf8 = _EMPTY_U8_CPU
        # A unit-aligned turn can end on units that carry text but no codes.
        # Flag that text so Code2Wav keeps it instead of dropping a placeholder.
        final_text_only = bool(unit_aligned and last_chunk and not code_flat_numel and segment_text_utf8.numel())
    elif native_duplex and unit_aligned:
        # Hold text from a unit without codes until codes or the turn end arrive.
        segment_text_utf8 = None
    if native_duplex and finished:
        state["segment_text_recorded"] = False
    if flush_pending and code_flat_numel == 0 and (not last_chunk or (native_duplex and not request_terminal)):
        # Keep the generic generation connector model-agnostic: a real token
        # makes this control-only TTS boundary schedulable, while the explicit
        # zero length tells Code2Wav to discard the placeholder. A native
        # speech/turn flush may close the vocoder while the request lives on.
        output_codes = [0]

    if last_chunk and not native_duplex and not live:
        record["retired_internal_ids"].add(internal_id)
        _drop_codec_state(transfer_manager, request_id)

    chunk_seq = int(record["chunk_seq"])
    record["chunk_seq"] = chunk_seq + 1
    ref_audio = None
    ref_audio_sr = None
    if int(record["cache_epoch"]) == 0 and chunk_seq == 0:
        codes_info = _request_intermediate_section(request, "codes")
        meta_info = _request_intermediate_section(request, "meta")
        raw_ref_audio = _unpack_ref_audio_cached(codes_info.get("ref"))
        raw_ref_audio_sr = meta_info.get("ref_audio_sr")
        ref_audio_sr = _coerce_int(raw_ref_audio_sr)
        if raw_ref_audio is not None:
            if (
                isinstance(raw_ref_audio, torch.Tensor)
                and raw_ref_audio.dtype == torch.float32
                and raw_ref_audio.device.type == "cpu"
                and raw_ref_audio.ndim == 1
            ):
                ref_audio = raw_ref_audio
            else:
                ref_audio = torch.as_tensor(raw_ref_audio, dtype=torch.float32).reshape(-1).cpu()
    finished_tensor = _BOOL_TRUE if last_chunk else _BOOL_FALSE
    terminal_tensor = (_BOOL_TRUE if request_terminal else _BOOL_FALSE) if native_duplex else finished_tensor
    if not output_codes:
        audio_codes_tensor = _EMPTY_LONG_CPU
    elif len(output_codes) == 1 and output_codes[0] == 0:
        audio_codes_tensor = _ZERO_LONG_CPU
    else:
        audio_codes_tensor = torch.tensor(output_codes, dtype=torch.long)
    payload = OmniPayloadStruct(
        codes=CodesStruct(
            audio=audio_codes_tensor,
            ref=ref_audio,
        ),
        meta=_MiniCPMO45MetaStruct(
            request_id=request_id,
            chunk_seq=chunk_seq,
            cache_epoch=int(record["cache_epoch"]),
            code_flat_numel=code_flat_numel,
            codec_chunk_frames=new_token_count,
            codec_left_context_frames=len(context),
            left_context_size=len(context),
            last_chunk=last_chunk,
            stream_finished=finished_tensor,
            finished=terminal_tensor,
            is_segment_finished=finished_tensor,
            req_id=[request_id],
            duplex_epoch=duplex_epoch,
            duplex_turn_id=duplex_turn_id,
            llm_output_text_utf8=segment_text_utf8,
            tts_is_last_chunk=flush_pending,
            turn_end=(live_turn_end if live else turn_end) and last_chunk,
            text_without_audio=text_without_audio or final_text_only,
            replace_runtime_additional_information=True,
            ref_audio_sr=ref_audio_sr,
        ),
        request_id=request_id,
    )
    if last_chunk and native_duplex:
        if turn_end:
            record["last_terminal_turn"] = duplex_turn_key
        record["cache_epoch"] = int(record["cache_epoch"]) + 1
        record["chunk_seq"] = 0
        _drop_codec_state(transfer_manager, request_id)
    elif last_chunk and live:
        record["cache_epoch"] = int(record["cache_epoch"]) + 1
        record["chunk_seq"] = 0
        _drop_codec_state(transfer_manager, request_id)
    return payload


_CODEC_D2H_PIN_LOCK = threading.Lock()
_CODEC_D2H_PIN_BUF: torch.Tensor | None = None


def prewarm_codec_delta_d2h_pin(min_elements: int = 4096) -> None:
    """Pre-allocate the shared pinned codec D2H scratch buffer at startup."""
    global _CODEC_D2H_PIN_BUF
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return
    with _CODEC_D2H_PIN_LOCK:
        if _CODEC_D2H_PIN_BUF is None or int(_CODEC_D2H_PIN_BUF.numel()) < min_elements:
            with torch.inference_mode(False):
                _CODEC_D2H_PIN_BUF = torch.empty(min_elements, dtype=torch.long, pin_memory=True)


def _batch_extract_codec_deltas(
    pooling_outputs: Sequence[Any],
    requests: Sequence[Any],
) -> list[list[int] | None]:
    """Coalesce device-to-host copies of per-request codec deltas across a step."""
    deltas: list[list[int] | None] = [None] * len(pooling_outputs)
    by_device: dict[torch.device, list[tuple[int, bool, torch.Tensor]]] = {}
    audio_rows: dict[int, torch.Tensor] = {}
    masks: dict[int, torch.Tensor] = {}

    for idx, (output, request) in enumerate(zip(pooling_outputs, requests, strict=True)):
        if not isinstance(output, Mapping):
            continue
        external_id = getattr(request, "external_req_id", None)
        request_id = str(external_id if external_id is not None else getattr(request, "request_id", None))
        if not _codec_route_matches(output, request_id):
            continue
        audio, valid = _codec_fields(output)
        if not isinstance(audio, torch.Tensor) or (valid is not None and not isinstance(valid, torch.Tensor)):
            continue
        if audio.device.type == "cpu" and (valid is None or valid.device.type == "cpu"):
            if audio.numel() == 0 and (valid is None or valid.numel() == 0):
                deltas[idx] = []
            continue
        if valid is not None:
            if not valid.numel() or audio.numel() % valid.numel():
                # Let the scalar path handle empty prefill and report malformed rows per request.
                continue
            mask = valid.detach().reshape(-1).bool()
            if mask.device.type == "cpu":
                masks[idx] = mask
            else:
                by_device.setdefault(mask.device, []).append((idx, True, mask.long()))
        flat = audio.detach().reshape(-1).long()
        if flat.device.type == "cpu":
            audio_rows[idx] = flat
        else:
            by_device.setdefault(flat.device, []).append((idx, False, flat))

    for dev, entries in by_device.items():
        combined_dev = entries[0][2] if len(entries) == 1 else torch.cat([tensor for _, _, tensor in entries])
        if dev.type == "cuda" and torch.version.hip is None:
            global _CODEC_D2H_PIN_BUF
            n_elems = int(combined_dev.numel())
            with _CODEC_D2H_PIN_LOCK:
                pin_buf = _CODEC_D2H_PIN_BUF
                if pin_buf is None or int(pin_buf.numel()) < n_elems:
                    with torch.inference_mode(False):
                        pin_buf = torch.empty(max(n_elems, 4096), dtype=torch.long, pin_memory=True)
                    _CODEC_D2H_PIN_BUF = pin_buf
                combined = pin_buf[:n_elems]
                combined.copy_(combined_dev, non_blocking=False)
                combined_np = combined.numpy()
                offset = 0
                for idx, is_mask, tensor in entries:
                    end = offset + int(tensor.numel())
                    if is_mask:
                        masks[idx] = combined_np[offset:end].astype(bool, copy=True)
                    else:
                        audio_rows[idx] = combined_np[offset:end].copy()
                    offset = end
        else:
            combined = combined_dev.cpu()
            offset = 0
            for idx, is_mask, tensor in entries:
                end = offset + tensor.numel()
                if is_mask:
                    masks[idx] = combined[offset:end].bool()
                else:
                    audio_rows[idx] = combined[offset:end]
                offset = end

    for idx, audio in audio_rows.items():
        mask = masks.get(idx)
        if isinstance(audio, torch.Tensor):
            if mask is not None:
                mask_t = mask if isinstance(mask, torch.Tensor) else torch.from_numpy(mask)
                if not bool(mask_t.all()):
                    audio = audio.reshape(mask_t.numel(), -1)[mask_t].reshape(-1)
            deltas[idx] = audio.tolist()
        else:
            if mask is not None:
                mask_np = mask.numpy() if isinstance(mask, torch.Tensor) else mask
                if not bool(mask_np.all()):
                    audio = audio.reshape(mask_np.size, -1)[mask_np].reshape(-1)
            deltas[idx] = audio.tolist()
    return deltas


def tts2code2wav_async_chunk_batch(
    transfer_manager: Any,
    pooling_outputs: list[Any],
    requests: list[Any],
    is_finished: list[bool],
    *,
    unit_aligned: bool = False,
) -> list[OmniPayloadStruct | Exception | None]:
    """Batch-coalesced peer of ``tts2code2wav_async_chunk`` (one D2H per device per step)."""
    if not (len(pooling_outputs) == len(requests) == len(is_finished)):
        raise ValueError("batch codec inputs must have identical lengths")
    deltas = _batch_extract_codec_deltas(pooling_outputs, requests)
    codec_cfg = _codec_config(transfer_manager)
    early_first_tokens = _early_first_packet_tokens(transfer_manager)
    payloads: list[OmniPayloadStruct | Exception | None] = []
    for pooling_output, request, finished, delta in zip(pooling_outputs, requests, is_finished, deltas):
        try:
            payloads.append(
                tts2code2wav_async_chunk(
                    transfer_manager=transfer_manager,
                    multimodal_output=pooling_output,
                    request=request,
                    is_finished=finished,
                    unit_aligned=unit_aligned,
                    _preextracted_delta=delta,
                    _codec_cfg=codec_cfg,
                    _early_first_tokens=early_first_tokens,
                )
            )
        except OmniClientError as exc:
            payloads.append(exc)
    return payloads


def tts2code2wav_full_payload(
    transfer_manager: Any,
    pooling_output: Any,
    request: Any,
) -> OmniPayloadStruct:
    """Build one terminal Code2Wav payload when async chunks are disabled."""
    external_id = getattr(request, "external_req_id", None)
    internal_id = getattr(request, "request_id", None)
    request_id = str(external_id if external_id is not None else internal_id)
    codes = _extract_codec_delta(pooling_output, request_id)
    _, left_context_frames = _codec_config(transfer_manager)
    context = [_MINICPMO45_SILENCE_CODE] * left_context_frames if codes else []
    output_codes = [*context, *codes]

    codes_info = _request_intermediate_section(request, "codes")
    meta_info = _request_intermediate_section(request, "meta")
    duplex_info = _request_intermediate_section(request, "duplex")

    ref_audio = unpack_handoff_tensor(codes_info.get("ref"))
    finished = torch.tensor(True, dtype=torch.bool)
    return OmniPayloadStruct(
        codes=CodesStruct(
            audio=torch.tensor(output_codes, dtype=torch.long),
            ref=torch.as_tensor(ref_audio, dtype=torch.float32).reshape(-1) if ref_audio is not None else None,
        ),
        meta=_MiniCPMO45MetaStruct(
            request_id=request_id,
            chunk_seq=0,
            cache_epoch=0,
            code_flat_numel=len(output_codes),
            codec_chunk_frames=len(codes),
            codec_left_context_frames=len(context),
            left_context_size=len(context),
            last_chunk=True,
            stream_finished=finished,
            finished=finished,
            req_id=[request_id],
            ref_audio_sr=_coerce_int(meta_info.get("ref_audio_sr")),
            replace_runtime_additional_information=True,
            native_duplex_segment_text=(
                str(meta_info["native_duplex_segment_text"])
                if isinstance(meta_info.get("native_duplex_segment_text"), str)
                else None
            ),
            duplex_turn_id=_coerce_int(duplex_info.get("model_turn_id", duplex_info.get("turn_id"))),
            duplex_epoch=_coerce_int(duplex_info.get("epoch")),
            segment_end=bool(meta_info.get("segment_end", False)),
            turn_end=bool(meta_info.get("turn_end", False)),
            tts_is_last_chunk=True,
        ),
        request_id=request_id,
    )


def tts2code2wav_token_only(
    source_outputs: list[Any],
    _prompt: Any = None,
    _requires_multimodal_data: bool = False,
) -> list[OmniTokensPrompt]:
    """Build the sync Code2Wav placeholder; codec data arrives by connector."""
    code2wav_inputs: list[OmniTokensPrompt] = []
    for talker_output in source_outputs:
        if not talker_output.finished:
            continue
        output = talker_output.outputs[0]
        multimodal_output = getattr(output, "multimodal_output", None)
        codes = multimodal_output.get("codes") if isinstance(multimodal_output, Mapping) else None
        audio = (
            codes.get("audio")
            if isinstance(codes, Mapping)
            else multimodal_output.get("codes.audio")
            if isinstance(multimodal_output, Mapping)
            else None
        )
        codec_codes = _codec_scalars(audio)
        if not codec_codes:
            continue
        prompt_len = len(codec_codes) + 3
        code2wav_inputs.append(
            OmniTokensPrompt(
                prompt_token_ids=[0] * prompt_len,
                additional_information=None,
                multi_modal_data=None,
                mm_processor_kwargs=None,
            )
        )
    return code2wav_inputs


def _special_token_ids_from_mm_output(mm_output):
    if not isinstance(mm_output, Mapping):
        return {}
    out: dict[str, int] = {}
    for source in (mm_output.get("special_token_ids"), mm_output.get("meta")):
        if not isinstance(source, dict):
            continue
        for key, value in source.items():
            coerced = _coerce_int(value)
            if coerced is not None and coerced >= 0:
                out[key] = coerced
    for key, value in mm_output.items():
        if not isinstance(key, str) or not key.startswith("meta."):
            continue
        coerced = _coerce_int(value)
        if coerced is not None and coerced >= 0:
            out[key[5:]] = coerced
    return out


def _has_native_duplex_prompt_metadata(mm_output):
    if not isinstance(mm_output, Mapping):
        return False
    return mm_output.get("duplex_prompt_token_ids") is not None or mm_output.get("ids.prompt") is not None


def _require_native_tts_boundary_metadata(special_token_ids):
    if special_token_ids.get("tts_bos_token_id") is None:
        raise ValueError(
            "MiniCPM-o native duplex TTS handoff requires tokenizer-derived "
            "<|tts_bos|> metadata; refusing to infer special token ids."
        )


def _native_tts_boundary_token_ids(special_token_ids):
    # Official duplex conditions the talker on mid-unit <|speak|> tokens AND
    # the <|turn_eos|> token+hidden (its embedding is the trained stop
    # signal); only chunk terminators and framing tokens bound the slice.
    return {
        token_id
        for token_id in (
            special_token_ids.get("tts_eos_token_id"),
            special_token_ids.get("tts_pad_token_id"),
            special_token_ids.get("listen_token_id"),
            special_token_ids.get("chunk_eos_token_id"),
            special_token_ids.get("chunk_tts_eos_token_id"),
            special_token_ids.get("unit_token_id"),
            special_token_ids.get("unit_end_token_id"),
        )
        if token_id is not None
    }


def _native_duplex_output_is_control_only(
    output_ids: Sequence[int],
    special_token_ids: Mapping[str, int],
) -> bool:
    if not output_ids:
        return True
    control_ids = {
        token_id
        for token_id in (
            special_token_ids.get("tts_eos_token_id"),
            special_token_ids.get("tts_pad_token_id"),
            special_token_ids.get("listen_token_id"),
            special_token_ids.get("chunk_eos_token_id"),
            special_token_ids.get("chunk_tts_eos_token_id"),
            special_token_ids.get("turn_eos_token_id"),
            special_token_ids.get("unit_token_id"),
            special_token_ids.get("unit_end_token_id"),
        )
        if token_id is not None
    }
    return bool(control_ids) and all(token_id in control_ids for token_id in output_ids)


def _decode_native_duplex_token_ids(
    token_ids: list[int],
    streaming_context,
    *,
    request_id: str,
    special_token_ids: Mapping[str, int] | None = None,
    incremental: bool = False,
) -> str | None:
    decode_token_ids = getattr(streaming_context, "source_token_decoder", None)
    if not callable(decode_token_ids):
        return None
    decode_ids = [int(token_id) for token_id in token_ids]
    if incremental:
        owner = getattr(decode_token_ids, "__self__", None)
        backend = getattr(owner, "backend_tokenizer", owner)
        states = getattr(streaming_context, "bridge_states", None)
        state = states.get("minicpmo45_tts_handoff") if isinstance(states, dict) else None
        if isinstance(backend, Tokenizer) and isinstance(state, dict):
            decoder = state.get("spoken_decoder")
            if decoder is None:
                state["spoken_decoder"] = decoder = DecodeStream(skip_special_tokens=True)
            return "".join(decoder.step(backend, token_id) or "" for token_id in decode_ids)

    def decode(ids: list[int]) -> str:
        try:
            return str(decode_token_ids(ids, skip_special_tokens=True))
        except TypeError:
            return str(decode_token_ids(ids))

    try:
        return decode_with_delegate_tags(decode_ids, decode, special_token_ids or {})
    except Exception:
        logger.exception("Failed to decode MiniCPM-o duplex token delta for request_id=%s", request_id)
        return ""


# Talker handoff sentence boundary. A finished sentence closes the turn-end
# condition with <text_eos>; a cut-off tail keeps the boundary mask.
_TURN_TEXT_TAIL_CHARS = MiniCPMO45DuplexPolicy.TURN_TEXT_TAIL_CHARS


def _native_duplex_segment_output_ids(
    output_ids: list[int],
    output_text: str,
    streaming_context,
    *,
    request_id: str,
    special_token_ids: Mapping[str, int] | None = None,
    spoken_tokens: Callable[[list[int], Mapping[str, int]], list[int]] | None = None,
) -> tuple[list[int], str, bool]:
    """Slice the cumulative thinker output down to the current segment.

    Tracks how many output tokens were already handed to the talker in the
    orchestrator's streaming bridge state. Segment transcript is decoded from
    the same token delta, not from a character cursor over cumulative text.
    """
    bridge_states = getattr(streaming_context, "bridge_states", None)
    if not isinstance(bridge_states, dict):
        if spoken_tokens is not None:
            spoken = spoken_tokens(output_ids, special_token_ids or {})
            return spoken, output_text if spoken == output_ids else "", True
        return output_ids, output_text, True
    state = bridge_states.setdefault("minicpmo45_tts_handoff", {})
    duplex_state = bridge_states.get("duplex")
    turn_id = duplex_state.get("model_turn_id", duplex_state.get("turn_id")) if isinstance(duplex_state, dict) else None
    if not isinstance(turn_id, int):
        turn_id = None
    if state.get("request_id") != request_id:
        state["request_id"] = request_id
        state["sent_output_len"] = 0
        state["sent_output_ids"] = []
        state["condition_seq"] = -1
    previous_turn_id = state.get("turn_id")
    sent_len = state.get("sent_output_len", 0)
    prev_output_ids = state.get("sent_output_ids", [])
    if not isinstance(sent_len, int) or sent_len < 0 or sent_len > len(output_ids):
        # Shrunken cumulative output = epoch reset after barge-in.
        sent_len = 0
    elif sent_len and isinstance(prev_output_ids, list):
        prev_prefix = prev_output_ids[:sent_len]
        current_prefix = output_ids[:sent_len]
        if current_prefix != prev_prefix:
            # Some runtimes restart output token ids after a turn boundary while
            # others keep returning cumulative ids. Detect restart from the
            # token prefix instead of clearing the cursor at turn_eos.
            sent_len = 0
    turn_start = sent_len == 0 or previous_turn_id != turn_id
    segment_ids = output_ids[sent_len:]
    if spoken_tokens is not None:
        spoken = spoken_tokens(segment_ids, special_token_ids or {})
        if spoken != segment_ids:
            output_text = ""
        segment_ids = spoken
    decoded_segment_text = _decode_native_duplex_token_ids(
        segment_ids,
        streaming_context,
        request_id=request_id,
        special_token_ids=special_token_ids,
    )
    if decoded_segment_text is not None:
        segment_text = decoded_segment_text
    elif sent_len == 0:
        # Non-orchestrator unit tests and legacy callers may not install a
        # decoder. Never slice cumulative text with a stale character cursor.
        segment_text = output_text
    else:
        logger.warning(
            "MiniCPM-o native duplex token delta decoder missing for request_id=%s; "
            "suppressing cumulative transcript fallback",
            request_id,
        )
        segment_text = ""
    state["sent_output_len"] = len(output_ids)
    state["sent_output_ids"] = list(output_ids)
    state["turn_id"] = turn_id
    if turn_start:
        state.pop("spoken_decoder", None)
        # The text handed to the Talker in this turn starts over (see
        # _native_duplex_append_turn_text).
        state["turn_text_tail"] = ""
        state["delegate_muted"] = False
        state["delegate_preflushed"] = False
        state["delegate_speech_active"] = False
    return segment_ids, segment_text, turn_start


def _native_duplex_append_turn_text(streaming_context, *, request_id: str, text: str) -> None:
    """Add text handed to the Talker to the end of the turn's text kept in the handoff state."""
    bridge_states = getattr(streaming_context, "bridge_states", None)
    state = bridge_states.get("minicpmo45_tts_handoff") if isinstance(bridge_states, dict) else None
    if not text or not isinstance(state, dict) or state.get("request_id") != request_id:
        return
    state["turn_text_tail"] = (str(state.get("turn_text_tail") or "") + text)[-_TURN_TEXT_TAIL_CHARS:]


def _native_duplex_turn_text_ends_sentence(streaming_context, *, request_id: str) -> bool:
    """Whether the text handed to the Talker so far in this turn ends a sentence."""
    bridge_states = getattr(streaming_context, "bridge_states", None)
    state = bridge_states.get("minicpmo45_tts_handoff") if isinstance(bridge_states, dict) else None
    if not isinstance(state, dict) or state.get("request_id") != request_id:
        return False
    return MiniCPMO45DuplexPolicy.turn_text_ends_sentence(str(state.get("turn_text_tail") or ""))


def _native_duplex_forwarded_hidden_rows(
    mm_output: Mapping[str, object],
    thinker_hidden_states: torch.Tensor,
    *,
    unit_ids: Sequence[int],
    slice_start: int,
    slice_end: int,
    request_id: str,
) -> torch.Tensor:
    """Return the rows the Thinker produced by forwarding ``unit_ids[slice]``.

    Stage 0 tags every accumulated hidden row with the token id and position
    that produced it (``latent_input_ids`` / ``latent_positions``). Rows are
    appended in forward order, so the payload can carry rows that are not this
    unit's decode rows: the audio prefill of the append, a later prefill, or
    the extra frame an asynchronous scheduler runs after the chunk terminator.
    Counting back from the tail therefore cannot identify the span. Instead
    anchor on the unit itself: its fed tokens (every decision but possibly the
    trailing chunk terminator, which is only forwarded by a lookahead frame)
    form one contiguous, position-monotonic block in the ledger. Match that
    whole block, take the latest occurrence, and slice inside it. The official
    Talker conditions on the hidden state *after* each token is fed, so the
    row for ``unit_ids[k]`` is the ledger row whose input is ``unit_ids[k]``.
    """
    row_ids = mm_output.get("latent_input_ids")
    row_positions = mm_output.get("latent_positions")
    if not isinstance(row_ids, torch.Tensor) or not isinstance(row_positions, torch.Tensor):
        raise ValueError(f"MiniCPM-o native duplex: missing latent row ledger for request_id={request_id}")
    ids = (
        row_ids.reshape(-1).tolist()
        if type(row_ids) is torch.Tensor and row_ids.dtype in _INT_TORCH_DTYPES
        else [int(token_id) for token_id in row_ids.reshape(-1).tolist()]
    )
    positions = (
        row_positions.reshape(-1).tolist()
        if type(row_positions) is torch.Tensor and row_positions.dtype in _INT_TORCH_DTYPES
        else [int(position) for position in row_positions.reshape(-1).tolist()]
    )
    if len(ids) != int(thinker_hidden_states.shape[0]) or len(positions) != len(ids):
        raise ValueError(
            "MiniCPM-o native duplex: latent row ledger mismatch "
            f"ids={len(ids)} positions={len(positions)} rows={int(thinker_hidden_states.shape[0])} "
            f"for request_id={request_id}"
        )
    unit = (
        list(unit_ids)
        if type(unit_ids) in (list, tuple) and all(type(token_id) is int for token_id in unit_ids)
        else [int(token_id) for token_id in unit_ids]
    )
    if not 0 <= slice_start < slice_end <= len(unit):
        raise ValueError(
            f"MiniCPM-o native duplex: invalid handoff slice [{slice_start}, {slice_end}) of {len(unit)} tokens"
        )

    def _latest_block(width: int) -> int | None:
        block = unit[:width]
        first_tok = block[0]
        last_tok = block[-1]
        last_off = width - 1
        for base in range(len(ids) - width, -1, -1):
            if ids[base] != first_tok or ids[base + last_off] != last_tok:
                continue
            if ids[base : base + width] != block:
                continue
            first = positions[base]
            if all(positions[base + k] == first + k for k in range(width)):
                return base
        return None

    # Compare both widths: an older complete unit must not outrank the current
    # unit just because its terminator has not been forwarded yet.
    latest_base: int | None = None
    for width in (len(unit), len(unit) - 1):
        if width < slice_end:
            continue
        base = _latest_block(width)
        if base is not None and (latest_base is None or base > latest_base):
            latest_base = base
    if latest_base is not None:
        return thinker_hidden_states[latest_base + slice_start : latest_base + slice_end].to(torch.float32).contiguous()
    raise ValueError(
        "MiniCPM-o native duplex: missing own-token hidden states for "
        f"{unit[slice_start:slice_end]} (unit={unit}, ledger tail={ids[-32:]}) request_id={request_id}"
    )


def _turn_hidden_rows(
    mm_output: Mapping[str, object],
    thinker_hidden_states: torch.Tensor,
    full_token_ids: Sequence[int],
    start: int,
    end: int,
    request_id: str,
) -> torch.Tensor:
    """Return one Thinker row per token of ``full_token_ids[start:end]``.

    The accumulated latent is not one row per token in order: the MRv2
    full-payload output reports each step's rows on both output channels, and
    a step that verified draft tokens also forwarded the rejected ones. The
    row ledger (``latent_input_ids`` / ``latent_positions``) names the token
    and position of every row, so take the latest row forwarded at each
    position. The slice ends at the first token with no row, e.g. the last
    sampled token, which is never forwarded. Without a ledger the rows are
    taken by position.

    Ledger positions are token indices: the Thinker's positions are 1-D
    (MiniCPM-o 4.5 has no M-RoPE), placeholder tokens included.
    """
    row_ids = mm_output.get("latent_input_ids")
    row_positions = mm_output.get("latent_positions")
    num_rows = int(thinker_hidden_states.shape[0])
    if not isinstance(row_ids, torch.Tensor) or not isinstance(row_positions, torch.Tensor):
        return thinker_hidden_states[start:end].to(torch.float32).contiguous()
    if row_ids.numel() != num_rows or row_positions.numel() != num_rows:
        logger.warning_once(
            "MiniCPM-o turn handoff: the Thinker row ledger does not match the latent rows; taking rows by index"
        )
        logger.debug(
            "MiniCPM-o turn handoff: req=%s ledger has %d ids and %d positions for %d latent rows",
            request_id,
            row_ids.numel(),
            row_positions.numel(),
            num_rows,
        )
        return thinker_hidden_states[start:end].to(torch.float32).contiguous()
    ids = row_ids.reshape(-1).tolist()
    latest_row = {
        int(position): row
        for row, position in enumerate(row_positions.reshape(-1).tolist())
        if start <= int(position) < end
    }
    rows: list[int] = []
    for position in range(start, end):
        row = latest_row.get(position)
        if row is None or int(ids[row]) != int(full_token_ids[position]):
            break
        rows.append(row)
    if len(rows) < end - start - 1:
        # Only the last sampled token is expected to have no row.
        logger.warning(
            "MiniCPM-o turn handoff: req=%s Thinker rows stop at token %d of %d (position %d); "
            "the Talker conditions only on the rows before it",
            request_id,
            len(rows),
            end - start,
            start + len(rows),
        )
    return thinker_hidden_states[rows].to(torch.float32).contiguous()


def _native_duplex_bridge_state(streaming_context) -> dict[str, object] | None:
    bridge_states = getattr(streaming_context, "bridge_states", None)
    if not isinstance(bridge_states, dict):
        return None
    duplex_state = bridge_states.get("duplex")
    if not isinstance(duplex_state, dict):
        return None
    return duplex_state


def _native_duplex_data_plane_metadata(streaming_context) -> dict[str, object] | None:
    duplex_state = _native_duplex_bridge_state(streaming_context)
    if duplex_state is None:
        return None

    # Talker only consumes fence/session identity from duplex metadata; omit
    # session_config and runtime_config (which carry ~670 KB of base64 ref
    # audio) from the Stage 1 IPC payload.
    metadata: dict[str, object] = {"data_plane": True}
    session_id = duplex_state.get("session_id")
    if isinstance(session_id, str) and session_id:
        metadata["session_id"] = session_id
    epoch = duplex_state.get("epoch")
    if isinstance(epoch, int):
        metadata["epoch"] = epoch
    turn_id = duplex_state.get("model_turn_id", duplex_state.get("turn_id"))
    if isinstance(turn_id, int):
        metadata["turn_id"] = turn_id
    return metadata


def _build_tts_scheduler_prompt_token_ids(
    tts_token_ids: torch.Tensor | None,
    llm_output_ids: list[int],
    prompt_token_ids: list[int],
) -> list[int]:
    if tts_token_ids is not None:
        ids = _coerce_token_id_list(tts_token_ids)
        if ids:
            return ids
    if llm_output_ids:
        return llm_output_ids
    if prompt_token_ids:
        return prompt_token_ids[-1:]
    raise ValueError("MiniCPM-o TTS stage requires at least one scheduler prompt token")


# Official MiniCPMODuplex.streaming_generate: max_token_per_chunk = 25 + 1.
MINICPMO45_LIVE_CODEC_TOKENS_PER_UNIT = 26


def _minicpmo45_live_marker(prompt_item) -> Mapping | None:
    """The /v1/live/sessions marker the Live processor puts on a request's
    first prompt (top-level ``"minicpmo_live"``, never sent to an engine)."""
    marker = prompt_item.get("minicpmo_live") if isinstance(prompt_item, Mapping) else None
    return marker if isinstance(marker, Mapping) else None


def _minicpmo45_live_unit_rows(
    mm_output: Mapping, latent: torch.Tensor, unit_ids: list[int], request_id: str
) -> torch.Tensor:
    """The latent rows the Thinker produced by feeding ``unit_ids``.

    Stage 0 tags every latent row with the token id and position that produced
    it (``latent_input_ids`` / ``latent_positions``), and the official Talker
    conditions on the hidden state after each token is fed. Rows that are not
    the unit's (the next update's prefill, an asynchronous lookahead step) can
    follow it, so the unit is the latest position-contiguous block of rows
    whose inputs are exactly ``unit_ids``.
    """
    row_ids = mm_output.get("latent_input_ids")
    row_positions = mm_output.get("latent_positions")
    if not isinstance(row_ids, torch.Tensor) or not isinstance(row_positions, torch.Tensor):
        raise ValueError(f"MiniCPM-o Live: missing latent row ledger for request_id={request_id}")
    ids = [int(token) for token in row_ids.reshape(-1).tolist()]
    positions = [int(position) for position in row_positions.reshape(-1).tolist()]
    if len(ids) != int(latent.shape[0]) or len(positions) != len(ids):
        raise ValueError(
            f"MiniCPM-o Live: latent row ledger mismatch ids={len(ids)} positions={len(positions)} "
            f"rows={int(latent.shape[0])} for request_id={request_id}"
        )
    width = len(unit_ids)
    for base in range(len(ids) - width, -1, -1):
        if ids[base : base + width] == unit_ids and all(
            positions[base + k] == positions[base] + k for k in range(width)
        ):
            return latent[base : base + width]
    raise ValueError(
        f"MiniCPM-o Live: no latent rows for unit {unit_ids} (ledger tail={ids[-32:]}) request_id={request_id}"
    )


def _minicpmo45_live_tts_input(llm_output, marker: Mapping) -> OmniTokensPrompt | None:
    """Talker input for the unit a /v1/live/sessions stage-0 segment just
    finished, derived from this output alone.

    Every unit's sampled tokens end with exactly one stop token (listen,
    chunk_eos, chunk_tts_eos), so the current unit is what follows the
    previous stop in ``cumulative_token_ids``. The unit's fed tokens are
    located in the latent through its row ledger (``_minicpmo45_live_unit_rows``).
    As in the official MiniCPMODuplex, a listen unit produces no speech, the unit's
    first token does not condition the Talker, a unit ending in
    ``<|turn_eos|>`` ends the turn, and a turn's first unit starts a fresh
    Talker context.
    """
    output = llm_output.outputs[0]
    ids = getattr(output, "cumulative_token_ids", None)
    if ids is None:
        ids = getattr(output, "token_ids", None)
    ids = [int(token) for token in (ids or [])]
    listen, turn_eos = int(marker["listen"]), int(marker["turn_eos"])
    stops = {listen, int(marker["chunk_eos"]), int(marker["chunk_tts_eos"])}
    stop_positions = [index for index, token in enumerate(ids) if token in stops]
    if not ids or ids[-1] not in stops or ids[-1] == listen:
        return None

    unit_start = stop_positions[-2] + 1 if len(stop_positions) > 1 else 0
    spoken = ids[unit_start:-1]
    rows = None
    if spoken:
        mm_output = getattr(llm_output, "multimodal_output", None)
        if not isinstance(mm_output, Mapping):
            mm_output = getattr(output, "multimodal_output", None)
        latent = mm_output.get("latent") if isinstance(mm_output, Mapping) else None
        if latent is None:
            latent = getattr(output, "hidden_states", None)
        if latent is None:
            raise ValueError("MiniCPM-o Live Talker handoff has no thinker latent")
        latent = latent.detach()
        if latent.ndim == 3 and latent.shape[0] == 1:
            latent = latent.squeeze(0)
        ledger = mm_output if isinstance(mm_output, Mapping) else {}
        rows = _minicpmo45_live_unit_rows(ledger, latent, spoken, llm_output.request_id)

    turn_end = bool(spoken) and spoken[-1] == turn_eos
    # The turn starts here unless the previous speaking unit did not end it.
    turn_start = True
    for position in range(len(stop_positions) - 2, -1, -1):
        stop_index = stop_positions[position]
        if ids[stop_index] == listen:
            continue
        previous_start = stop_positions[position - 1] + 1 if position > 0 else 0
        previous_spoken = ids[previous_start:stop_index]
        turn_start = bool(previous_spoken) and previous_spoken[-1] == turn_eos
        break

    condition_ids = spoken[1:]
    condition_rows = rows[1:].to(torch.float32).contiguous() if rows is not None else None
    budget = MINICPMO45_LIVE_CODEC_TOKENS_PER_UNIT
    buffer: dict = {
        "minicpmo_live": {
            "token_ids": condition_ids,
            "hidden_states": _to_transport_list(condition_rows) if condition_ids else [],
            "turn_start": turn_start,
            "turn_end": turn_end,
            "codec_max": budget,
            # Official: at least a chunk's worth of audio, except at a turn's
            # edges (allow <1 s at its start, stop freely at its end).
            "codec_min": 0 if turn_start or turn_end else budget,
        }
    }
    if turn_start:
        buffer["meta"] = {"replace_streaming_prompt": True}
    return OmniTokensPrompt(
        prompt_token_ids=[0] * (len(condition_ids) + 1),
        model_intermediate_buffer=buffer,
        multi_modal_data=None,
        mm_processor_kwargs=None,
    )


def llm2tts(
    source_outputs,
    prompt: OmniTokensPrompt | TextPrompt = None,
    requires_multimodal_data: bool = False,
    _streaming_context=None,
    *,
    unit_aligned: bool = False,
    spoken_tokens: Callable[[list[int], Mapping[str, int]], list[int]] | None = None,
    turn_tts_bos_id: int = 151703,
    turn_tts_end_ids: tuple[int, ...] = (151704, 151645),
):
    """Build Talker conditioning for ordinary and full-duplex streaming."""
    if not source_outputs:
        raise ValueError("source_outputs cannot be empty")

    llm_outputs = source_outputs
    tts_inputs = []

    if not isinstance(prompt, list):
        prompt = [prompt]

    multi_modal_data = {}
    reference_audio_by_request_id = {}
    live_markers = {}
    for llm_output, p in zip(llm_outputs, prompt):
        live_markers[llm_output.request_id] = _minicpmo45_live_marker(p)
        if isinstance(p, dict):
            multi_modal_data[llm_output.request_id] = p.get("multi_modal_data", None)
        else:
            multi_modal_data[llm_output.request_id] = getattr(p, "multi_modal_data", None)
        reference_audio_by_request_id[llm_output.request_id] = _extract_prompt_reference_audio(p)

    for llm_output in llm_outputs:
        live_marker = live_markers.get(llm_output.request_id)
        if live_marker is not None:
            live_input = _minicpmo45_live_tts_input(llm_output, live_marker)
            if live_input is not None:
                tts_inputs.append(live_input)
            continue
        output = llm_output.outputs[0]
        request_mm_output = getattr(llm_output, "multimodal_output", None)
        completion_mm_output = getattr(output, "multimodal_output", None)
        if isinstance(request_mm_output, Mapping):
            mm_output = request_mm_output
        elif isinstance(completion_mm_output, Mapping):
            mm_output = completion_mm_output
        else:
            mm_output = {}
        special_token_ids = _special_token_ids_from_mm_output(mm_output)
        prompt_token_ids = (
            _coerce_token_id_list(unpack_duplex_prompt_ids(mm_output.get("duplex_prompt_token_ids")))
            or _coerce_token_id_list(mm_output.get("ids.prompt"))
            or list(llm_output.prompt_token_ids)
        )
        llm_output_ids = getattr(output, "token_ids", None)
        cumulative_output_ids = getattr(output, "cumulative_token_ids", None)
        if llm_output_ids is None:
            llm_output_ids = cumulative_output_ids or []
        elif cumulative_output_ids is not None and len(cumulative_output_ids) > len(llm_output_ids):
            # DELTA outputs (any streaming client) carry only the newest tokens,
            # while the forwarded hidden states span prompt + whole reply. With
            # the delta alone, tts_bos lands at the end of full_token_ids, the
            # tts_bos..tts_eos slice collapses to nothing and the Talker is
            # conditioned on an empty span, so the reply is silent.
            llm_output_ids = cumulative_output_ids
        # Always copy: CompletionOutput.token_ids can alias the upstream
        # detokenizer's live token list. Forwarding that exact object as the
        # talker prompt makes the stage-1 streaming update extend the list
        # with itself (state and update bind the same object), doubling the
        # thinker's recorded output every segment until the TTS engine input
        # buffer overflows.
        llm_output_ids = list(llm_output_ids)
        thinker_text = getattr(output, "text", "") or ""
        is_native_duplex_handoff = _has_native_duplex_prompt_metadata(mm_output)
        native_turn_start = False
        if is_native_duplex_handoff:
            # The thinker's resumable duplex request reports cumulative
            # output ids/text, but earlier segments are already folded into
            # the prompt by the scheduler session update, and the forwarded
            # hidden states only cover the current prompt + current segment.
            # Hand stage 1 exactly one segment per handoff so token/hidden
            # alignment holds, the talker prompt grows linearly with new
            # tokens instead of quadratically, and downstream transcripts
            # carry per-unit deltas instead of re-sending the whole reply.
            llm_output_ids, thinker_text, native_turn_start = _native_duplex_segment_output_ids(
                llm_output_ids,
                thinker_text,
                _streaming_context,
                request_id=str(llm_output.request_id),
                special_token_ids=special_token_ids,
                spoken_tokens=spoken_tokens,
            )
        else:
            cumulative_text = getattr(output, "cumulative_text", None)
            if isinstance(cumulative_text, str):
                thinker_text = cumulative_text
        prompt_token_ids_len = len(prompt_token_ids)

        latent = mm_output.get("latent", None)
        if latent is None:
            latent = output.hidden_states if hasattr(output, "hidden_states") else None
            if latent is None:
                if is_native_duplex_handoff and _native_duplex_output_is_control_only(
                    llm_output_ids, special_token_ids
                ):
                    continue
                raise ValueError("No latent or hidden_states found in thinker output")

        thinker_hidden_states = latent.detach()
        if thinker_hidden_states.ndim == 3 and thinker_hidden_states.shape[0] == 1:
            thinker_hidden_states = thinker_hidden_states.squeeze(0)

        # Build full token sequence and extract TTS region
        full_token_ids = prompt_token_ids + llm_output_ids

        tts_bos_id = special_token_ids.get("tts_bos_token_id")
        if is_native_duplex_handoff:
            _require_native_tts_boundary_metadata(special_token_ids)
        tts_end_ids = _native_tts_boundary_token_ids(special_token_ids)
        if is_native_duplex_handoff and unit_aligned:
            tts_end_ids.discard(special_token_ids.get("tts_pad_token_id"))

        if tts_bos_id is None and not is_native_duplex_handoff:
            tts_bos_id = turn_tts_bos_id
            tts_end_ids.update(turn_tts_end_ids)

        tts_bos_idx = None
        search_start = max(0, prompt_token_ids_len - 1)
        for idx_t in range(search_start, len(full_token_ids)):
            if full_token_ids[idx_t] == tts_bos_id:
                tts_bos_idx = idx_t + 1
        if tts_bos_idx is None and not is_native_duplex_handoff and llm_output_ids:
            # Audio routing is a model-stage concern, not an OpenAI serving
            # default. Plain chat templates do not include <|tts_bos|>; in
            # that case condition the Talker on the generated assistant span.
            tts_bos_idx = prompt_token_ids_len

        tts_eos_idx = None
        if tts_bos_idx is not None:
            for idx_t in range(tts_bos_idx, len(full_token_ids)):
                if full_token_ids[idx_t] in tts_end_ids:
                    tts_eos_idx = idx_t
                    break

        tts_token_ids_slice = tts_hidden_slice = None
        native_segment_end = False
        native_speech_yield = False
        delegate_tags = (
            special_token_ids.get("delegate_open_token_id", -1),
            special_token_ids.get("delegate_close_token_id", -1),
        )
        has_delegation = min(delegate_tags) >= 0
        delegate_decision = None
        if not is_native_duplex_handoff:
            # Not guarded on the row count: a prefix-cache hit on Model Runner V2
            # forwards no rows for the cached tokens, and a reply with no rows
            # hands over an empty condition, which the Talker finishes up front.
            if tts_bos_idx is not None:
                end_idx = tts_eos_idx if tts_eos_idx is not None else len(full_token_ids)
                tts_hidden_slice = _turn_hidden_rows(
                    mm_output, thinker_hidden_states, full_token_ids, tts_bos_idx, end_idx, llm_output.request_id
                )
                tts_token_ids_slice = torch.tensor(
                    full_token_ids[tts_bos_idx : tts_bos_idx + tts_hidden_slice.shape[0]], dtype=torch.long
                )
        else:
            # Mirror the official streaming_generate unit loop. A segment delta
            # can start with SEVERAL unit decisions (forced/model listens from
            # chunks that produced no handoff accumulate ahead of the speak),
            # so skip leading listens and empty chunks already returned to the
            # session. The first decision (<|speak|>, a <|tts_bos|> boundary, or
            # the first text token when no marker is emitted) is fed back but
            # is not part of total_hidden_in_unit; TTS conditions on the
            # tokens after it, up to the chunk terminator. <|turn_eos|> is not
            # a chunk terminator: it and any subsequent tokens in this unit
            # are forwarded and handed to the Talker. Later text or speak
            # decisions reopen the turn, just as in streaming_generate.
            out_ids = llm_output_ids
            listen_id = special_token_ids.get("listen_token_id")
            delegate_id = special_token_ids.get("delegate_token_id")
            previous_unit_ends = {
                listen_id,
                special_token_ids.get("chunk_eos_token_id"),
                special_token_ids.get("chunk_tts_eos_token_id"),
            }
            unit_start = 0
            # Preserve the final token: it may be the current audio unit's
            # only terminator and still owes the Talker a segment boundary.
            # Empty text units are intercepted before reaching this handoff.
            while unit_start + 1 < len(out_ids):
                if out_ids[unit_start] in previous_unit_ends:
                    unit_start += 1
                    continue
                if delegate_id is not None and out_ids[unit_start] == delegate_id:
                    # A prior <|delegate|> unit was short-circuited via DIRECT_RESPONSE;
                    # skip the entire delegate payload through its terminator before
                    # slicing the current speaking unit's hidden rows.
                    end_idx = unit_start + 1
                    while end_idx < len(out_ids) and out_ids[end_idx] not in previous_unit_ends:
                        end_idx += 1
                    if end_idx + 1 < len(out_ids):
                        unit_start = end_idx + 1
                        continue
                break
            # Only the unit's opening decision (or a boundary folded as the last
            # prompt token) starts the slice. The policy also rewrites a mid-unit
            # <|listen|> into <|tts_bos|>; like the official loop, that token is
            # fed and handed to the Talker with the text before it, not used as
            # a new start that would drop the unit's earlier words. Stage 0
            # draws the chunk terminator on every uncapped step, so it can also
            # be a unit's FIRST decision: that unit has no speech but still
            # ends a segment, so its (empty) slice starts at the terminator and
            # takes the empty hand-off below. Dropping it would leave the unit
            # without the Talker segment end the runtime and the input clock
            # wait for, and the next speaking unit's end would be credited to
            # it instead.
            chunk_terminator_ids = {
                special_token_ids.get("chunk_eos_token_id"),
                special_token_ids.get("chunk_tts_eos_token_id"),
            }
            folded_boundary = (
                unit_start == 0 and prompt_token_ids_len > 0 and full_token_ids[prompt_token_ids_len - 1] == tts_bos_id
            )
            if folded_boundary:
                out_start = 0
            elif unit_start < len(out_ids) and out_ids[unit_start] not in tts_end_ids:
                out_start = unit_start + 1
                if has_delegation and out_ids[unit_start] in delegate_tags:
                    delegate_decision = out_ids[unit_start]
            elif unit_start < len(out_ids) and out_ids[unit_start] in chunk_terminator_ids:
                out_start = unit_start
            else:
                out_start = None
            if out_start is not None:
                out_end = len(out_ids)
                control_rows: list[Any] = []
                for idx_t in range(out_start, len(out_ids)):
                    token_id = out_ids[idx_t]
                    if token_id not in tts_end_ids:
                        continue
                    if out_end == len(out_ids):
                        out_end = idx_t
                        if token_id == special_token_ids.get("tts_pad_token_id"):
                            break
                    # Speech framing may precede the unit boundary. Stop at the first
                    # LISTEN or chunk terminator so lookahead cannot close this unit.
                    if token_id in previous_unit_ends:
                        native_segment_end = token_id in chunk_terminator_ids
                        native_speech_yield = (
                            token_id == listen_id
                            and idx_t == len(out_ids) - 1
                            and idx_t > out_start
                            and _coerce_int(mm_output.get("duplex_speech_yield")) == 1
                        )
                        terminal_eos = idx_t > out_end and out_ids[idx_t - 1] == special_token_ids.get(
                            "turn_eos_token_id"
                        )
                        # Tags after the speech cutoff still mute or reopen the next
                        # unit. Keep their rows aligned until the delegate filter.
                        if has_delegation and (
                            native_segment_end or native_speech_yield or terminal_eos or out_end > out_start
                        ):
                            control_rows.extend(i for i in range(out_end + 1, idx_t) if out_ids[i] in delegate_tags)
                        if terminal_eos:
                            control_rows.append(idx_t - 1)
                        break
                if out_end > out_start or control_rows:
                    slice_end = control_rows[-1] + 1 if control_rows else out_end
                    tts_hidden_slice = _native_duplex_forwarded_hidden_rows(
                        mm_output,
                        thinker_hidden_states,
                        unit_ids=out_ids[unit_start:],
                        slice_start=out_start - unit_start,
                        slice_end=slice_end - unit_start,
                        request_id=str(llm_output.request_id),
                    )
                    condition_ids = out_ids[out_start:out_end]
                    if control_rows:
                        # Retain only the control embeddings after the speech cutoff.
                        keep = [*range(len(condition_ids)), *(i - out_start for i in control_rows)]
                        tts_hidden_slice = tts_hidden_slice[keep]
                        condition_ids.extend(out_ids[i] for i in control_rows)
                    tts_token_ids_slice = torch.tensor(condition_ids, dtype=torch.long)
                elif native_segment_end or native_speech_yield:
                    # A speech unit can contain just speak + chunk_eos, or the
                    # chunk terminator alone. Either still owns a segment
                    # boundary: dropping it would leave
                    # the runtime waiting for TTS before the next silence unit.
                    # Talker's empty-condition path emits no audio and closes
                    # the segment through the normal downstream transport.
                    tts_token_ids_slice = torch.empty(0, dtype=torch.long)
                    tts_hidden_slice = thinker_hidden_states[:0]
                    if not has_delegation:
                        thinker_text = ""
        handoff_ids = _coerce_token_id_list(tts_token_ids_slice) if tts_token_ids_slice is not None else None
        native_turn_end_handoff = bool(
            is_native_duplex_handoff
            and handoff_ids is not None
            and (native_speech_yield or (handoff_ids and handoff_ids[-1] == special_token_ids.get("turn_eos_token_id")))
        )
        speech_flush = speech_restart = skip_speech = False
        spoken_text = None
        if is_native_duplex_handoff and handoff_ids:
            handoff_text = _decode_native_duplex_token_ids(
                handoff_ids,
                _streaming_context,
                request_id=str(llm_output.request_id),
                special_token_ids=special_token_ids,
                incremental=unit_aligned,
            )
            if handoff_text is not None:
                # Match the released streaming_generate contract: transcript
                # text comes from total_ids_in_unit, the same slice that
                # conditions the Talker.
                # Venus needs the complete current-unit text decoded above:
                # the omitted decision can itself open/close a delegate span.
                if not has_delegation:
                    thinker_text = handoff_text
                spoken_text = handoff_text
        if is_native_duplex_handoff and handoff_ids is not None and tts_hidden_slice is not None:
            bridge_states = getattr(_streaming_context, "bridge_states", None)
            handoff_state = bridge_states.get("minicpmo45_tts_handoff") if isinstance(bridge_states, dict) else None
            if handoff_state is None and has_delegation:
                handoff_state = {}
            if isinstance(handoff_state, dict):
                control_ids = [delegate_decision, *handoff_ids] if delegate_decision is not None else handoff_ids
                speech_ids, tts_hidden_slice = filter_delegate_condition(
                    control_ids,
                    tts_hidden_slice,
                    special_token_ids,
                    handoff_state,
                    condition_start=int(delegate_decision is not None),
                )
                if speech_ids is not handoff_ids:
                    spoken_text = _decode_native_duplex_token_ids(
                        speech_ids, _streaming_context, request_id=str(llm_output.request_id)
                    )
                if special_token_ids.get("delegate_open_token_id", -1) >= 0:
                    speech_flush, speech_restart, skip_speech = delegate_speech_boundary(
                        control_ids,
                        speech_ids,
                        turn_end_id=special_token_ids.get("turn_eos_token_id"),
                        state=handoff_state,
                    )
                    if skip_speech:
                        speech_ids = []
                        tts_hidden_slice = tts_hidden_slice[:0]
                handoff_ids = speech_ids
        if spoken_text:
            _native_duplex_append_turn_text(_streaming_context, request_id=str(llm_output.request_id), text=spoken_text)
        if is_native_duplex_handoff and handoff_ids is None:
            continue
        model_intermediate_buffer = build_duplex_intermediate_buffer(
            request_id=str(llm_output.request_id),
            prompt_token_ids=prompt_token_ids,
            output_token_ids=llm_output_ids,
            output_text=thinker_text,
            stream_output=is_native_duplex_handoff,
            native_duplex=is_native_duplex_handoff,
        )
        if is_native_duplex_handoff:
            turn_eos_id = special_token_ids.get("turn_eos_token_id")
            meta = model_intermediate_buffer.setdefault("meta", {})
            data_plane_metadata = _native_duplex_data_plane_metadata(_streaming_context)
            if data_plane_metadata is not None:
                model_intermediate_buffer["duplex"] = data_plane_metadata
            meta["native_duplex_segment_text"] = thinker_text
            override_keys = meta.setdefault("override_keys", [])
            assert isinstance(override_keys, list)
            override_keys.extend(
                [
                    "llm_output_text",
                    ["meta", "native_duplex_segment_text"],
                ]
            )
            if turn_eos_id is not None:
                # The Talker retains the EOS embedding in its condition, but
                # only a condition ending in EOS closes the turn.
                meta["turn_eos_token_id"] = int(turn_eos_id)
            meta["turn_start"] = native_turn_start or speech_restart
            if unit_aligned:
                meta["unit_aligned"] = True
            meta[SPEECH_FLUSH_KEY] = speech_flush
            # Delegation text must reach the parser even when a mixed speech
            # unit samples codec EOS before producing its first audio frame.
            meta[TEXT_WITHOUT_AUDIO_KEY] = has_delegation
            if native_segment_end:
                meta["segment_end"] = True
        ref_audio = reference_audio_by_request_id.get(llm_output.request_id)
        if ref_audio is not None:
            ref_waveform, ref_sr = ref_audio
            set_ref_audio(model_intermediate_buffer, pack_handoff_tensor(ref_waveform), ref_sr)
        elif is_native_duplex_handoff:
            packed_ref_audio = _pack_native_runtime_ref_audio(_native_duplex_bridge_state(_streaming_context))
            if packed_ref_audio is not None:
                set_ref_audio(model_intermediate_buffer, *packed_ref_audio)
        turn_text_ends_sentence = False
        set_tts_handoff(
            model_intermediate_buffer,
            handoff_ids,
            pack_handoff_tensor(tts_hidden_slice) if isinstance(tts_hidden_slice, torch.Tensor) else tts_hidden_slice,
        )
        if is_native_duplex_handoff:
            # Always write the flag: the connector merges per-request meta across
            # units, so a turn_end=True left by the previous turn's last unit would
            # otherwise stick and give every later unit the multi-unit turn-end
            # Talker budget (speech overruns each 1 s unit and repeats words).
            model_intermediate_buffer.setdefault("meta", {})["turn_end"] = native_turn_end_handoff
            # A turn that ends a sentence has its turn-end Talker condition closed
            # with <text_eos> and drained until the Talker falls silent; a turn cut
            # off mid-sentence keeps the boundary mask (#8807).
            turn_text_ends_sentence = native_turn_end_handoff and _native_duplex_turn_text_ends_sentence(
                _streaming_context, request_id=str(llm_output.request_id)
            )
            model_intermediate_buffer["meta"]["turn_text_ends_sentence"] = turn_text_ends_sentence

        condition_sequence_state = None
        condition_sequence_value = None
        if handoff_ids is not None and tts_hidden_slice is not None:
            # The condition ends with <audio_bos>; offline and closed turn-end
            # conditions put <text_eos> before it.
            if speech_flush:
                # Venus drains existing speech using only <audio_bos>.
                condition_suffix_length = 1
            elif unit_aligned and is_native_duplex_handoff:
                condition_suffix_length = 2 if native_turn_end_handoff else 1
            elif is_native_duplex_handoff and handoff_ids:
                condition_suffix_length = 2 if turn_text_ends_sentence else 1
            else:
                # Empty conditions use Talker's two boundary embeddings.
                condition_suffix_length = 2
            condition_length = max(len(handoff_ids), len(tts_hidden_slice)) + condition_suffix_length
            # Dummy ids only reserve scheduler slots; prefill overwrites the
            # embeddings. Talker.sample() blanks the whole prompt out of the
            # repetition penalty, so codec id 0 is not taxed from step one.
            scheduler_prompt_token_ids = [0] * condition_length
            handoff_meta = model_intermediate_buffer.setdefault("meta", {})
            handoff_meta["next_stage_prompt_len"] = condition_length
            if is_native_duplex_handoff:
                handoff_meta["next_stage_generation_tokens"] = (
                    MINICPMO45_DUPLEX_TURN_END_CODEC_TOKENS
                    if native_turn_end_handoff and not speech_flush and not unit_aligned
                    else MINICPMO45_DUPLEX_CODEC_TOKENS_PER_CHUNK
                )
                bridge_states = getattr(_streaming_context, "bridge_states", None)
                handoff_state = bridge_states.get("minicpmo45_tts_handoff") if isinstance(bridge_states, dict) else None
                if not isinstance(handoff_state, dict) or handoff_state.get("request_id") != str(llm_output.request_id):
                    raise ValueError("native duplex Talker handoff is missing request-local streaming state")
                previous_condition_seq = handoff_state.get("condition_seq", -1)
                if (
                    not isinstance(previous_condition_seq, int)
                    or isinstance(previous_condition_seq, bool)
                    or previous_condition_seq < -1
                ):
                    raise ValueError("native duplex Talker condition sequence state is invalid")
                condition_sequence_state = handoff_state
                condition_sequence_value = previous_condition_seq + 1
                handoff_meta["streaming_condition_seq"] = condition_sequence_value
            # Native duplex resumes one Talker request within a turn, but a new
            # assistant turn must discard the previous turn's prompt and KV.
            if not is_native_duplex_handoff or native_turn_start or speech_restart:
                handoff_meta["replace_streaming_prompt"] = True
        else:
            scheduler_prompt_token_ids = _build_tts_scheduler_prompt_token_ids(
                tts_token_ids_slice,
                llm_output_ids,
                prompt_token_ids,
            )
        tts_inputs.append(
            OmniTokensPrompt(
                prompt_token_ids=scheduler_prompt_token_ids,
                model_intermediate_buffer=model_intermediate_buffer,
                multi_modal_data=(
                    multi_modal_data[llm_output.request_id]
                    if requires_multimodal_data and multi_modal_data.get(llm_output.request_id) is not None
                    else None
                ),
                mm_processor_kwargs=None,
            )
        )
        if condition_sequence_state is not None:
            condition_sequence_state["condition_seq"] = condition_sequence_value
        if native_turn_end_handoff:
            bridge_states = getattr(_streaming_context, "bridge_states", None)
            duplex_state = bridge_states.get("duplex") if isinstance(bridge_states, dict) else None
            if isinstance(duplex_state, dict):
                current_model_turn_id = duplex_state.get("model_turn_id", duplex_state.get("turn_id", 0))
                if isinstance(current_model_turn_id, int):
                    duplex_state["model_turn_id"] = current_model_turn_id + 1

    return tts_inputs


def _resolve_talker_streaming_prompt_config(model_config: Any) -> tuple[int, int, bool]:
    """Return the Talker context limit and streaming recompute policy."""
    max_model_len = int(getattr(model_config, "max_model_len", 0) or 0)
    if getattr(model_config, "hf_config_name", None) != "tts_config":
        return max_model_len, 0, False
    hf_config = getattr(model_config, "hf_config", None)
    tts_config = getattr(hf_config, "tts_config", None)
    if tts_config is None:
        tts_config = hf_config
    if isinstance(tts_config, Mapping):
        tts_model_type = tts_config.get("model_type")
    else:
        tts_model_type = getattr(tts_config, "model_type", None)
    if tts_model_type not in {"conditional_chattts", "minicpmtts"}:
        return max_model_len, 0, False
    tts_max_model_len = (
        tts_config.get("max_position_embeddings", 0)
        if isinstance(tts_config, Mapping)
        else getattr(tts_config, "max_position_embeddings", 0)
    )
    tts_max_model_len = int(tts_max_model_len or 0)
    if tts_max_model_len > 0:
        max_model_len = min(max_model_len, tts_max_model_len) if max_model_len else tts_max_model_len
    attention_type = (
        tts_config.get("attention_type")
        if isinstance(tts_config, Mapping)
        else getattr(tts_config, "attention_type", None)
    )
    if tts_config is not None and attention_type is None:
        attention_type = "full_attention"
    if attention_type == "sliding_recompute":
        return max_model_len, 1, False
    if attention_type == "full_attention":
        return max_model_len, 1, True
    return max_model_len, 0, False


def _update_native_talker_prompt(model_config: Any, session: Any, payload: dict[str, Any]) -> bool | None:
    """Apply the Talker window policy to a runner-owned stream.

    Sender-only MRv2 stages receive conditions through StreamingUpdate.
    The request already owns the previous condition metadata and confirmed
    codec ledger, so no parallel request registry is needed.
    """
    from vllm_omni.distributed.omni_connectors.adapter import construct_next_stage_streaming_input_prompt

    limit, previous_chunks, on_capacity = _resolve_talker_streaming_prompt_config(model_config)
    if previous_chunks != 1 or payload.get("native_duplex") is not True:
        return None
    previous_info = getattr(session, "model_intermediate_buffer", None) or {}
    previous = previous_info.get("meta", {})
    meta = payload["meta"]
    previous_seq, seq = previous.get("streaming_condition_seq"), meta.get("streaming_condition_seq")
    if (
        not isinstance(previous_seq, int)
        or isinstance(previous_seq, bool)
        or not isinstance(seq, int)
        or isinstance(seq, bool)
        or seq != previous_seq + 1
    ):
        raise ValueError("native Talker streaming_condition_seq must advance by one")
    # Carry only confirmed codec ids, never the uncomputed sampled EOS.
    # This also seeds the MRv2 16-code penalty after a new condition.
    payload.setdefault("ids", {})["streaming_prompt_previous_codes"] = list(
        session._all_token_ids[session.num_prompt_tokens : session.num_computed_tokens]
    )
    return construct_next_stage_streaming_input_prompt(
        payload,
        session,
        max_model_len=limit,
        previous_condition_len=previous.get("next_stage_prompt_len"),
        previous_condition_seq=previous_seq,
        condition_seq=seq,
        recompute_previous_chunks=previous_chunks,
        recompute_on_capacity=on_capacity,
    )


setattr(tts2code2wav_async_chunk, "update_streaming_prompt_for_condition", _update_native_talker_prompt)
