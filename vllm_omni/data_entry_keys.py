# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Structured payload types for inter-stage communication.

Categories under ``OmniPayload``:
    hidden_states  – intermediate / output hidden-state tensors
    embed          – embedding tensors (prefill, decode, special tokens)
    ids            – token-ID sequences
    codes          – codec / audio code tensors
    meta           – scalar metadata, control flags, shapes
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, TypedDict

import msgspec
import numpy as np
import torch

# Internal output routing markers shared by first-frame producers and orchestration.
FIRST_AUDIO_KEY = "_omni_first_audio"
FIRST_AUDIO_REQUIRED_KEY = "_omni_first_audio_required"

REQUEST_ARTIFACT_DIRS_KEY = "_omni_request_artifact_dirs"
# Routing tag: the stage returns its full payload on its output instead of sending it to the
# next stage. Set on run requests whose next stage takes a full payload.
RETURN_STAGE_PAYLOAD_KEY = "omni_return_stage_payload"
TRANSFORM_OWNED_META_KEYS = frozenset({"minimax_h3_prepared_reference_videos"})
# Flattened payload keys whose producers intentionally wrap a single
# request-invariant tensor in a 1-element list (``[tensor]``) so dense pooler
# slicing does not split dim-0 when ``total_tokens == 1``. Any other singleton
# list is request-owned and must never broadcast across requests.
SHARED_SINGLETON_PAYLOAD_KEYS: frozenset[str] = frozenset(
    {
        "embed.tts_bos",
        "embed.tts_eos",
        "embed.tts_pad",
    }
)

# Prefix of the flat ``f"{NS}.<name>"`` additional_information keys that carry
# an async-chunk placeholder's prewarm payload. Values stay top-level tensors or
# scalars (a dict holding a tensor would come back as a list); the receiving
# scheduler pops these keys before the request reaches the model.
ASYNC_CHUNK_PREWARM_NS = "_async_chunk_prewarm"
# Last-sentence Talker unpark: the next 2150 is Code2Wav's request terminal.
# Duplex sentence TTS stamps this; independent Qwen3-TTS never does.
JOYAI_FINISH_ON_NEXT_STOP_KEY = "joyai_finish_on_next_stop"


def payload_flag_is_set(info: object, key: str) -> bool:
    """True when ``key`` is set on nested ``meta``, dotted ``meta.key``, or top-level.

    EngineCore may keep a plain dict or an ``AdditionalInformationPayload`` after
    serialize_payload / to_struct.
    """
    dotted = f"meta.{key}"

    def _truthy(value: object) -> bool:
        return value is True or value == 1

    if isinstance(info, dict):
        meta = info.get("meta")
        if isinstance(meta, dict) and _truthy(meta.get(key)):
            return True
        return _truthy(info.get(key)) or _truthy(info.get(dotted))
    entries = getattr(info, "entries", None)
    if not isinstance(entries, dict):
        return False
    for lookup in (dotted, key):
        entry = entries.get(lookup)
        if entry is not None and _truthy(getattr(entry, "scalar_data", None)):
            return True
    return False


def request_flag_is_set(request: object, key: str) -> bool:
    """True when ``_{key}`` is on the request or ``key`` is in its serialized info."""
    if bool(getattr(request, f"_{key}", False)):
        return True
    return payload_flag_is_set(getattr(request, "additional_information", None), key) or payload_flag_is_set(
        getattr(request, "model_intermediate_buffer", None), key
    )


if TYPE_CHECKING:
    from vllm_omni.engine import AdditionalInformationEntry, AdditionalInformationPayload


class HiddenStates(TypedDict, total=False):
    output: torch.Tensor
    trailing_text: torch.Tensor
    last: torch.Tensor
    layers: dict[int, torch.Tensor]


class Embeddings(TypedDict, total=False):
    decode_projection_keys: list[str] | None
    pending_projection_keys: list[str | None] | None
    prepared_prefill: torch.Tensor
    prefill: torch.Tensor
    decode: torch.Tensor
    # [1, H] embedding of the token sampled by a row's final prefill step (MRv2 producers).
    sampled: torch.Tensor
    decode_token_start: int
    decode_token_end: int
    cached_decode: torch.Tensor
    cached_decode_token_start: int
    cached_decode_token_end: int
    tts_bos: torch.Tensor
    tts_eos: torch.Tensor
    tts_pad: torch.Tensor
    tts_pad_projected: torch.Tensor
    voice: torch.Tensor
    speech_feat: torch.Tensor
    speech_token: torch.Tensor
    embedding: torch.Tensor
    thinker_reply: torch.Tensor


class Codes(TypedDict, total=False):
    audio: torch.Tensor
    ref: torch.Tensor


class Ids(TypedDict, total=False):
    prepared_prefill: torch.Tensor
    all: list[int]
    prompt: list[int]
    output: list[int]
    speech_token: list[int]
    prior_image: list[int]
    streaming_prompt_previous_codes: list[int]


class OmniPayloadMeta(TypedDict, total=False):
    finished: torch.Tensor
    skip_generation: bool
    is_segment_finished: torch.Tensor
    stream_finished: torch.Tensor
    request_id: str
    chunk_seq: int
    is_segment_start: bool
    cache_epoch: int
    codec_chunk_frames: int
    codec_left_context_frames: int
    code_flat_numel: int
    last_chunk: bool
    req_id: list[str]
    left_context_size: int
    right_holdback_size: int
    override_keys: list[tuple[str, str]]
    num_processed_tokens: int
    resumable: bool
    next_stage_prompt_len: int
    next_stage_generation_tokens: int
    replace_streaming_prompt: bool
    next_stage_prompt_ids: list[int]
    streaming_prompt_recompute: bool
    streaming_condition_seq: int
    replace_runtime_additional_information: bool
    ar_width: int
    eol_token_id: int
    visual_token_start_id: int
    visual_token_end_id: int
    gen_token_mask: torch.Tensor
    omni_task: list[str]
    height: int
    width: int
    decode_flag: bool
    codec_streaming: bool
    first_audio: bool | torch.Tensor
    codec_frame_valid: bool | torch.Tensor
    ref_code_len: int
    ref_context_size: int
    ref_context_request_id: str
    ref_context_included: bool
    talker_prefill_offset: int
    # JoyAI last-sentence Talker unpark: this 2150 is Code2Wav's request terminal.
    joyai_finish_on_next_stop: bool
    # embed.prefill also holds the accept-layer hidden state at multimodal
    # placeholder rows, so no hidden_states.output is sent (Qwen3-Omni chunk 0).
    prefill_holds_accept_hidden: bool
    omni_final_stage_id: int
    # Per-request audio seed. Stages that draw their own noise (flow-matching
    # / diffusion decoders) need the producing stage's seed to stay
    # reproducible, and the producing stage's SamplingParams do not travel
    # with the payload.
    audio_seed: int
    token_role_ids: torch.Tensor
    minimax_h3_prepared_reference_videos: str
    decode_span: bool
    committed_token_count: int
    consumed_input_span: bool
    has_seed_row: bool


class OmniPayload(TypedDict, total=False):
    hidden_states: HiddenStates
    embed: Embeddings
    ids: Ids
    codes: Codes
    meta: OmniPayloadMeta
    latent: torch.Tensor
    generated_len: int
    model_outputs: list[torch.Tensor]
    mtp_inputs: tuple[torch.Tensor, torch.Tensor]
    speaker: Any
    language: Any
    request_id: str
    additional_information: dict[str, Any]


# ── msgspec.Struct mirror of the TypedDicts (runtime-validated) ──


class _StructBase(  # type: ignore[call-arg]
    msgspec.Struct, omit_defaults=True, kw_only=True, forbid_unknown_fields=True
):
    pass


class HiddenStatesStruct(_StructBase):
    output: torch.Tensor | None = None
    output_shape: list[int] | None = None
    trailing_text: torch.Tensor | None = None
    last: torch.Tensor | None = None
    layers: dict[int, torch.Tensor] | None = None


class EmbeddingsStruct(_StructBase):
    decode_projection_keys: list[str] | None = None
    prefill: torch.Tensor | None = None
    prefill_shape: list[int] | None = None
    decode: torch.Tensor | None = None
    decode_token_start: int | None = None
    decode_token_end: int | None = None
    cached_decode: torch.Tensor | None = None
    cached_decode_token_start: int | None = None
    cached_decode_token_end: int | None = None
    tts_bos: torch.Tensor | None = None
    tts_eos: torch.Tensor | None = None
    tts_pad: torch.Tensor | None = None
    tts_pad_projected: torch.Tensor | None = None
    voice: torch.Tensor | None = None
    speech_feat: torch.Tensor | None = None
    speech_token: torch.Tensor | None = None
    speech_token_len: torch.Tensor | None = None
    embedding: torch.Tensor | None = None
    thinker_reply: torch.Tensor | None = None


class CodesStruct(_StructBase):
    audio: torch.Tensor | None = None
    ref: torch.Tensor | None = None


class IdsStruct(_StructBase):
    all: list[int] | None = None
    prompt: list[int] | None = None
    output: list[int] | None = None
    speech_token: list[int] | None = None
    prior_image: list[int] | None = None
    streaming_prompt_previous_codes: list[int] | None = None


class MetaStruct(_StructBase):
    finished: torch.Tensor | None = None
    skip_generation: bool | None = None
    is_segment_finished: torch.Tensor | None = None
    stream_finished: torch.Tensor | None = None
    request_id: str | None = None
    chunk_seq: int | None = None
    is_segment_start: bool | None = None
    cache_epoch: int | None = None
    last_chunk: bool | None = None
    req_id: list[str] | None = None
    left_context_size: int | None = None
    right_holdback_size: int | None = None
    override_keys: list[tuple[str, str]] | None = None
    num_processed_tokens: int | None = None
    # The model runner sets this when a streaming request is resumed.
    resumable: bool | None = None
    next_stage_prompt_len: int | None = None
    next_stage_generation_tokens: int | None = None
    replace_streaming_prompt: bool | None = None
    next_stage_prompt_ids: list[int] | None = None
    streaming_prompt_recompute: bool | None = None
    streaming_condition_seq: int | None = None
    replace_runtime_additional_information: bool | None = None
    ar_width: int | None = None
    eol_token_id: int | None = None
    visual_token_start_id: int | None = None
    visual_token_end_id: int | None = None
    gen_token_mask: torch.Tensor | None = None
    omni_task: list[str] | None = None
    height: int | None = None
    width: int | None = None
    decode_flag: bool | None = None
    codec_streaming: bool | None = None
    first_audio: torch.Tensor | None = None
    codec_frame_valid: torch.Tensor | None = None
    ref_code_len: int | None = None
    # Expected FINAL length of a growing async-chunk sequence, when the
    # producer knows it up front (e.g. a frame-locked AR stage whose
    # max_tokens is exact). Lets consumers size fixed-capacity state (such as
    # a CUDA-graph StaticCache bucket) optimally instead of assuming the
    # worst case.
    expected_total_tokens: int | None = None
    ref_context_size: int | None = None
    ref_context_request_id: str | None = None
    ref_context_included: bool | None = None
    talker_prefill_offset: int | None = None
    # Last JoyAI spoken sentence: Talker's coming 2150 finishes Code2Wav.
    joyai_finish_on_next_stop: bool | None = None
    prefill_holds_accept_hidden: bool | None = None
    codec_chunk_frames: int | None = None
    codec_left_context_frames: int | None = None
    code_flat_numel: int | None = None
    omni_final_stage_id: int | None = None
    audio_seed: int | None = None
    token_role_ids: torch.Tensor | None = None
    minimax_h3_prepared_reference_videos: str | None = None
    ace_condition_json: str | None = None
    # Assistant text-token count the request's prompt has reached when this
    # payload was produced: a running count over the request's text ids, which
    # covers every segment a resumable request has been fed so far.  A consumer
    # derives one segment's n_k as the increase between consecutive segment
    # boundaries; the value itself is not segment-local.
    request_text_tokens: int | None = None
    duplex_perf_chunk: list[int] | None = None
    decode_span: bool | None = None
    committed_token_count: int | None = None
    consumed_input_span: bool | None = None
    has_seed_row: bool | None = None


class OmniPayloadStruct(_StructBase):
    hidden: torch.Tensor | None = None
    hidden_states: HiddenStatesStruct | None = None
    embed: EmbeddingsStruct | None = None
    ids: IdsStruct | None = None
    codes: CodesStruct | None = None
    meta: MetaStruct | None = None
    latent: torch.Tensor | None = None
    generated_len: int | None = None
    model_outputs: list[torch.Tensor] | None = None
    mtp_inputs: tuple[torch.Tensor, torch.Tensor] | None = None
    speaker: list[str] | str | None = None
    language: list[str] | str | None = None
    request_id: str | None = None
    additional_information: dict[str, Any] | None = None
    past_key_values: list[int] | None = None
    kv_metadata: dict[str, Any] | None = None


_NESTED_STRUCTS: dict[str, type[_StructBase]] = {
    "hidden_states": HiddenStatesStruct,
    "embed": EmbeddingsStruct,
    "ids": IdsStruct,
    "codes": CodesStruct,
    "meta": MetaStruct,
}


_TENSOR_MARKER = "__tensor__"


def _msgspec_dec_hook(typ: type, obj: Any) -> Any:
    """Bridge non-msgspec types when decoding bytes/dicts into Structs."""
    if typ is torch.Tensor:
        if isinstance(obj, torch.Tensor):
            return obj
        if isinstance(obj, dict) and obj.get(_TENSOR_MARKER):
            arr = np.frombuffer(obj["data"], dtype=np.dtype(obj["dtype"]))
            arr = arr.reshape(obj["shape"])
            return torch.from_numpy(arr.copy())
        raise TypeError(f"cannot decode {type(obj).__name__} into torch.Tensor")
    raise NotImplementedError(f"no decoder for {typ}")


def to_struct(payload: dict[str, Any]) -> OmniPayloadStruct:
    """Convert a payload dict into ``OmniPayloadStruct``, validating types.

    Raises ``msgspec.ValidationError`` on:
      * unknown top-level keys (typos, legacy flat keys)
      * unknown sub-keys under any nested category
      * type mismatches (e.g., ``meta.left_context_size`` not an ``int``)
    """
    return msgspec.convert(payload, OmniPayloadStruct, dec_hook=_msgspec_dec_hook)


def validate_payload(payload: dict[str, Any] | None, *, context: str = "payload") -> None:
    """Validate a payload matches the ``OmniPayload`` schema, raising on drift.

    Wraps :func:`to_struct` and re-raises ``msgspec.ValidationError`` with
    the call-site ``context`` prepended.  ``None`` is allowed (treated as
    "no payload to check").
    """
    if payload is None:
        return
    try:
        to_struct(payload)
    except msgspec.ValidationError as exc:
        raise msgspec.ValidationError(f"{context}: {exc}") from exc


def to_dict(struct: OmniPayloadStruct) -> dict[str, Any]:
    """Convert ``OmniPayloadStruct`` to a plain dict, dropping ``None`` fields."""
    out: dict[str, Any] = {}
    for field in OmniPayloadStruct.__struct_fields__:
        value = getattr(struct, field)
        if value is None:
            continue
        if isinstance(value, _StructBase):
            sub: dict[str, Any] = {}
            for sk in value.__struct_fields__:
                sv = getattr(value, sk)
                if sv is not None:
                    sub[sk] = sv
            if sub:
                out[field] = sub
        else:
            out[field] = value
    return out


_DTYPE_TO_NAME: dict[torch.dtype, str] = {
    torch.float32: "float32",
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float64: "float64",
    torch.int64: "int64",
    torch.int32: "int32",
    torch.int16: "int16",
    torch.int8: "int8",
    torch.uint8: "uint8",
    torch.bool: "bool",
}


def _dtype_to_name(dtype: torch.dtype) -> str:
    return _DTYPE_TO_NAME.get(dtype, str(dtype).replace("torch.", ""))


# ── Keys whose values are nested dicts (TypedDict sub-categories) ──
_NESTED_KEYS = frozenset({"hidden_states", "embed", "ids", "codes", "meta"})


def flatten_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Flatten a nested ``OmniPayload`` to dotted keys.

    Nested sub-dicts under ``_NESTED_KEYS`` are expanded:
    ``{"codes": {"audio": tensor}}`` → ``{"codes.audio": tensor}``.
    ``hidden_states["layers"]`` is expanded to ``hidden_states.layer_N``.
    Top-level values are kept as-is.
    """
    if not payload:
        return {}
    flat: dict[str, Any] = {}
    for key, value in payload.items():
        if key in _NESTED_KEYS and isinstance(value, dict):
            for qual, val in value.items():
                if qual == "layers" and key == "hidden_states" and isinstance(val, dict):
                    for layer_idx, tensor in val.items():
                        flat[f"hidden_states.layer_{layer_idx}"] = tensor
                else:
                    flat[f"{key}.{qual}"] = val
        else:
            flat[key] = value
    return flat


def unflatten_payload(flat: dict[str, Any]) -> dict[str, Any]:
    """Unflatten dotted keys back to nested dicts.

    Reverse of :func:`flatten_payload`.
    ``hidden_states.layer_N`` keys are collected into ``hidden_states.layers``.
    """
    result: dict[str, Any] = {}
    for key, value in flat.items():
        if "." in key:
            type_key, qualifier = key.split(".", 1)
            sub = result.setdefault(type_key, {})
            if type_key == "hidden_states" and qualifier.startswith("layer_"):
                layers = sub.setdefault("layers", {})
                layer_idx = int(qualifier[len("layer_") :])
                layers[layer_idx] = value
            else:
                sub[qualifier] = value
        else:
            result[key] = value
    return result


def _serialize_tensor(t: torch.Tensor) -> AdditionalInformationEntry:
    from vllm_omni.engine import AdditionalInformationEntry

    t_cpu = t.detach().to("cpu").contiguous()
    return AdditionalInformationEntry(
        tensor_data=t_cpu.flatten().view(torch.uint8).numpy().tobytes(),
        tensor_shape=list(t_cpu.shape),
        tensor_dtype=_dtype_to_name(t_cpu.dtype),
    )


def _serialize_audio(wav: np.ndarray, sr: int | float) -> AdditionalInformationEntry:
    from vllm_omni.engine import AdditionalInformationEntry

    return AdditionalInformationEntry(
        audio_data=wav.tobytes(),
        audio_shape=list(wav.shape),
        audio_dtype=wav.dtype.str,
        audio_sr=sr,
    )


def _deserialize_tensor(entry: AdditionalInformationEntry) -> torch.Tensor:
    dtype_name = entry.tensor_dtype or "float32"
    dtype = getattr(torch, dtype_name, None)
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"Unsupported tensor dtype: {dtype_name}")

    if entry.tensor_shape is None:
        raise ValueError("Tensor shape is required")
    if not entry.tensor_data:
        return torch.empty(0, dtype=dtype).reshape(entry.tensor_shape)

    data = torch.frombuffer(bytearray(entry.tensor_data), dtype=torch.uint8)
    return data.view(dtype).reshape(entry.tensor_shape)


def _deserialize_audio(entry: AdditionalInformationEntry) -> list[tuple[np.ndarray, int | float]]:
    dt = np.dtype(entry.audio_dtype)
    arr = np.frombuffer(entry.audio_data, dtype=dt)  # type: ignore[arg-type]
    arr = arr.reshape(entry.audio_shape).copy()
    return [(arr, entry.audio_sr)]  # type: ignore[return-value]


def serialize_payload(
    payload: OmniPayload,
) -> AdditionalInformationPayload | None:
    """Serialize an ``OmniPayload`` for EngineCore transport.

    Uses :func:`flatten_payload` to produce dotted keys, then converts
    each value to an ``AdditionalInformationEntry``.
    """
    from vllm_omni.engine import (
        AdditionalInformationEntry,
        AdditionalInformationPayload,
    )

    flat = flatten_payload(payload)
    entries: dict[str, AdditionalInformationEntry] = {}

    for key, value in flat.items():
        if isinstance(value, torch.Tensor):
            entries[key] = _serialize_tensor(value)
        elif (
            isinstance(value, list)
            and len(value) == 1
            and isinstance(value[0], tuple)
            and len(value[0]) == 2
            and isinstance(value[0][0], np.ndarray)
            and isinstance(value[0][1], (int, float))
        ):
            entries[key] = _serialize_audio(value[0][0], value[0][1])
        elif isinstance(value, list):
            entries[key] = AdditionalInformationEntry(list_data=value)
        elif value is not None:
            entries[key] = AdditionalInformationEntry(scalar_data=value)

    return AdditionalInformationPayload(entries=entries) if entries else None


def deserialize_payload(
    wire: AdditionalInformationPayload,
) -> OmniPayload:
    """Deserialize an ``AdditionalInformationPayload`` back to ``OmniPayload``.

    Decodes entries to tensors/lists, then uses :func:`unflatten_payload`
    to reconstruct the nested structure.
    """
    flat: dict[str, Any] = {}

    for key, entry in wire.entries.items():
        if entry.audio_data is not None:
            flat[key] = _deserialize_audio(entry)
        elif entry.tensor_data is not None:
            flat[key] = _deserialize_tensor(entry)
        elif entry.list_data is not None:
            flat[key] = entry.list_data
        elif entry.scalar_data is not None:
            flat[key] = entry.scalar_data

    return unflatten_payload(flat)  # type: ignore[return-value]


def returns_stage_payload(tags: Mapping[str, object] | AdditionalInformationPayload | None) -> bool:
    """Return whether a request's routing tags ask its stage to return its full payload.

    Accepts either a plain mapping or a serialized ``AdditionalInformationPayload``
    so callers on both sides of the EngineCore wire boundary can inspect it.
    """
    if tags is None:
        return False
    if isinstance(tags, Mapping):
        return bool(tags.get(RETURN_STAGE_PAYLOAD_KEY))
    # Serialized tags: read the one scalar without decoding the payload's tensors.
    entry = tags.entries.get(RETURN_STAGE_PAYLOAD_KEY)
    return entry is not None and bool(entry.scalar_data)
