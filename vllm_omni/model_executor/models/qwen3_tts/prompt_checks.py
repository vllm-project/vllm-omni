# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Stage-0 prompt checks for Qwen3-TTS.

The Talker cannot serve a ``Base`` (voice clone) request without a voice
reference: it raises inside the engine core, which takes the engine down, and
an in-context request without a transcript silently drops to x-vector-only mode
and runs away. Reject both in the caller's process with the speech API's
messages, after the text check.
"""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch

from vllm_omni.config.stage_config import on_streaming_updates
from vllm_omni.core.sched.utils import streaming_update_replaces_prompt
from vllm_omni.model_executor.models.qwen3_tts.prompt_embeds_builder import (
    PRECOMPUTED_REF_CODE_KEY,
    PRECOMPUTED_REF_IDS_KEY,
    REF_AUDIO_CACHE_KEY,
    Qwen3TTSPromptEmbedsBuilder,
    check_text_prompt,
    check_text_update,
    coerce_ref_code_tensor,
    coerce_token_ids,
    first_value,
    resolve_x_vector_only,
)

_MISSING_REFERENCE = (
    "Base task requires 'ref_audio' or 'speaker_embedding' for voice cloning: pass "
    "additional_information['ref_audio'] as a list (e.g. ['ref.wav']), or 'voice_clone_prompt' with "
    "'ref_spk_embedding' and either 'x_vector_only_mode' enabled or codes['precomputed_ref']"
)
_MISSING_TRANSCRIPT = (
    "Base task requires non-empty 'ref_text' (transcript of the reference audio) unless 'x_vector_only_mode' is enabled"
)
_NOT_TRANSPORTABLE = (
    "Qwen3-TTS {field}[{key!r}] holds a NumPy array or a tensor in a form that does not reach the engine "
    "intact; pass {fix}"
)
_TRANSPORTABLE_FORMS = {
    "ref_audio": "a path/URL or the waveform as plain lists, e.g. ['ref.wav'] or [[waveform.tolist(), sr]]",
    "voice_clone_prompt": "its values as plain Python lists",
    "codes": "the precomputed_ref code as plain lists, e.g. [code.tolist()]",
}
_PROFILE_UPDATE = (
    "A plain Qwen3-TTS streaming update (without meta.replace_streaming_prompt) cannot set {keys} in "
    "model_intermediate_buffer without a usable 'ref_audio' or a 'voice_clone_prompt' in the same buffer; stage 0 "
    "cannot see the first chunk, so even an unchanged value is rejected. Omit {keys} if the first chunk's "
    "additional_information already selects the voice (earlier buffers are not kept). Otherwise send the reference "
    "in this buffer, or a replacement prompt (meta.replace_streaming_prompt) whose additional_information carries "
    "the text, task_type ['Base'], {keys}, and the voice: the stored 'speaker', or a reference with "
    "'x_vector_only_mode' enabled or 'ref_text'"
)


def _is_text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _has_array(value: object) -> bool:
    if isinstance(value, (torch.Tensor, np.ndarray)):
        return True
    if isinstance(value, dict):
        return any(_has_array(v) for v in value.values())
    # A list starting with a plain number is taken as all numbers (e.g. a waveform) rather than walked.
    if isinstance(value, (list, tuple)) and not (value and isinstance(value[0], (int, float))):
        return any(_has_array(v) for v in value)
    return False


def _reaches_engine(value: object) -> bool:
    # The engine-core msgpack round trip keeps only a top-level tensor (or one directly under a
    # nested key such as `codes`); an ndarray, or a tensor inside a list or another dict, arrives
    # as a raw [dtype, shape, buffer] list the Talker cannot read.
    return isinstance(value, torch.Tensor) or not _has_array(value)


def _is_token_ids(value: object) -> bool:
    # Whether the Talker can read a transcript from these ids: it takes ids[:, 3:-2] of one request.
    ids = coerce_token_ids(value, device=torch.device("cpu"))
    return ids is not None and ids.shape[0] == 1 and ids.shape[1] > 5


def _is_base(info: Mapping[str, Any]) -> bool:
    return first_value(info.get("task_type"), "CustomVoice") == "Base"


def _reference_values(info: Mapping[str, Any]) -> dict[str, Any]:
    codes = info.get("codes")
    values = {key: info.get(key) for key in ("ref_audio", "voice_clone_prompt", "ref_ids", PRECOMPUTED_REF_IDS_KEY)}
    return {**values, "codes": codes.get(PRECOMPUTED_REF_CODE_KEY) if isinstance(codes, Mapping) else None}


def _as_received(value: object) -> object:
    # The value as the engine core receives it: msgpack has no tuple type, so a tuple arrives as a list.
    # Lists and dicts without a tuple inside are returned as they are, and, as in _has_array, a list or
    # tuple starting with a plain number is taken as all numbers (a waveform) rather than walked. Arrays
    # and tensors are left alone: _reaches_engine rejects the ones that do not arrive intact.
    if isinstance(value, (list, tuple)):
        if value and isinstance(value[0], (int, float)):
            return list(value) if isinstance(value, tuple) else value
        items = [_as_received(v) for v in value]
        return items if isinstance(value, tuple) or any(a is not b for a, b in zip(items, value)) else value
    if isinstance(value, dict):
        received = {key: _as_received(v) for key, v in value.items()}
        return received if any(received[key] is not v for key, v in value.items()) else value
    return value


def _decodes(item: object) -> bool:
    try:
        Qwen3TTSPromptEmbedsBuilder.decode_inline_ref_audio(item)
    except (TypeError, ValueError):
        return False
    return True


def _received(payload: object) -> Any:
    """Check-only copy of a payload as the Talker reads it: tuples become lists, and an inline
    ``ref_audio`` it cannot decode (no samples or sample rate, or under 1024 samples) is no reference.
    The caller's payload is left as it is; an array or tensor is left to the transport check."""
    payload = _as_received(payload)
    ref_audio = payload.get("ref_audio") if isinstance(payload, dict) else None
    if not (isinstance(ref_audio, list) and ref_audio) or isinstance(ref_audio[0], str) or _has_array(ref_audio):
        return payload
    return payload if _decodes(ref_audio[0]) else {**payload, "ref_audio": [None, *ref_audio[1:]]}


def _has_ref_audio(info: Mapping[str, Any]) -> bool:
    ref_audio = info.get("ref_audio")
    first_ref = ref_audio[0] if isinstance(ref_audio, list) and ref_audio else None
    return _is_text(first_ref) if isinstance(first_ref, str) else first_ref is not None


def _is_stored_voice(info: Mapping[str, Any]) -> bool:
    # A stored voice: the Talker resolves its profile from a cache this process cannot see.
    speaker = info.get("speaker")
    return (
        not _has_ref_audio(info)
        and Qwen3TTSPromptEmbedsBuilder._voice_clone_prompt_dict(info.get("voice_clone_prompt")) is None
        and isinstance(speaker, list)
        and bool(speaker)
        and _is_text(speaker[0])
    )


def validate_voice_clone_request(info: Mapping[str, Any]) -> None:
    """Raise ``ValueError`` if a Base request lacks what the Talker needs."""
    if not _is_base(info):
        return
    values = _reference_values(info)
    for key, value in values.items():
        if not _reaches_engine(value):
            fix = _TRANSPORTABLE_FORMS.get(key, "a top-level tensor or plain Python lists")
            raise ValueError(_NOT_TRANSPORTABLE.format(field="additional_information", key=key, fix=fix))
    if _is_stored_voice(info):
        return
    has_ref_audio = _has_ref_audio(info)
    prompt = Qwen3TTSPromptEmbedsBuilder._voice_clone_prompt_dict(info.get("voice_clone_prompt")) or {}

    xvec = resolve_x_vector_only(dict(info))
    spk = prompt.get("ref_spk_embedding")
    has_spk = isinstance(spk, list) and bool(spk)
    # A voice_clone_prompt arrives as plain lists, but the Talker reads its ref_code only as a tensor
    # or array; codes['precomputed_ref'] works as a tensor or as [code.tolist()].
    has_ref_code = coerce_ref_code_tensor(values["codes"], device=torch.device("cpu")) is not None
    # Reference artifacts cached in the engine under this key; a miss raises there, as on main.
    has_cached_ref = _is_text(first_value(info.get(REF_AUDIO_CACHE_KEY)))
    if not (has_ref_audio or has_cached_ref or (has_spk and (xvec or has_ref_code))):
        raise ValueError(_MISSING_REFERENCE)

    ids = (info.get(PRECOMPUTED_REF_IDS_KEY), info.get("ref_ids"), prompt.get("ref_ids"), prompt.get("ref_id"))
    texts = (info.get("ref_text"), prompt.get("ref_text"))
    if not (xvec or any(map(_is_token_ids, ids)) or any(_is_text(first_value(t)) for t in texts)):
        raise ValueError(_MISSING_TRANSCRIPT)


def _overlay(base: Mapping[str, Any], top: Mapping[str, Any]) -> dict[str, Any]:
    # How the runners merge the two payloads: dict values one level deep, other values replaced.
    view = dict(base)
    for key, value in top.items():
        section = view.get(key)
        view[key] = {**section, **value} if isinstance(value, dict) and isinstance(section, dict) else value
    return view


def _check_received(info: Mapping[str, Any], buffer: object) -> None:
    # Both payloads as the Talker reads them (see _received).
    views = (info, _overlay(info, buffer), _overlay(buffer, info)) if isinstance(buffer, dict) and buffer else (info,)
    if len(views) > 1 and any(_is_base(view) for view in views):
        for key, value in _reference_values(buffer).items():
            if _has_array(value):
                fix = _TRANSPORTABLE_FORMS.get(key, "plain Python lists")
                raise ValueError(_NOT_TRANSPORTABLE.format(field="model_intermediate_buffer", key=key, fix=fix))
    for view in views:
        validate_voice_clone_request(view)


def check_voice_clone_prompt(prompt: Any, sampling_params_list: Sequence[Any]) -> Any:
    """Stage-0 ``prompt_transform_func``: validate Base prompts, return them unchanged.

    With a ``model_intermediate_buffer``, each Base view must pass: Model Runner V2
    lays the buffer over ``additional_information`` (``OmniIntermediateBuffer.add_request``),
    the V1 runner the reverse, and a plain streaming update replaces the buffer, so
    the reference must not live in the buffer alone. The buffer travels as a plain
    dict, so no tensor or array in it reaches the engine intact. Both payloads are
    checked as the Talker reads them: tuples as lists, and an inline ``ref_audio``
    only if it decodes.
    """
    for item in prompt if isinstance(prompt, list) else (prompt,):
        info = item.get("additional_information") if isinstance(item, dict) else None
        buffer = item.get("model_intermediate_buffer") if isinstance(item, dict) else None
        info = _received(info) if isinstance(info, Mapping) else {}
        _check_received(info, _received(buffer))
    return prompt


# A valid Base first chunk for each reference form that a plain update's buffer may be laid over.
_SPK = {"voice_clone_prompt": [{"ref_spk_embedding": [0.0]}]}
_STORED_VOICE = {"task_type": ["Base"], "speaker": ["stored"]}
_FIRST_CHUNKS = tuple(
    {"task_type": ["Base"], **reference}
    for reference in (
        {"ref_audio": ["ref.wav"], "ref_text": ["ref"]},
        {"ref_audio": ["ref.wav"], "x_vector_only_mode": [True]},
        {"ref_audio": ["ref.wav"], "ref_ids": [list(range(8))]},
        {"ref_audio": ["ref.wav"], PRECOMPUTED_REF_IDS_KEY: [list(range(8))]},
        {**_SPK, "x_vector_only_mode": [True]},
        {**_SPK, "codes": {PRECOMPUTED_REF_CODE_KEY: [[[0] * 16]]}, "ref_text": ["ref"]},
        {REF_AUDIO_CACHE_KEY: ["ref"], "ref_text": ["ref"]},
    )
) + (_STORED_VOICE,)
# Fields besides `speaker` that, over a stored voice, select the Talker's speaker-cache entry.
_PROFILE_KEYS = ("x_vector_only_mode", "voice_created_at")


def check_tts_update(prompt: Any, sampling_params_list: Sequence[Any]) -> Any:
    """Stage-0 update transform: the text check, then the voice-clone check of a replacement prompt,
    or of a plain update's buffer laid over each valid Base first chunk (the caller cannot see the
    real one), as Model Runner V2 does: re-sending a usable reference passes, clearing one fails.
    In a plain update, ``x_vector_only_mode`` and ``voice_created_at`` need a usable ``ref_audio``
    (a non-blank path or an inline waveform the Talker decodes) or a ``voice_clone_prompt`` dict in the
    same buffer (codes or the ref-audio cache key alone do not count), even when unchanged and whatever
    the first chunk's task, since the check sees neither, unless the buffer itself sets a task other than
    Base. The buffer is checked as the Talker reads it, as in ``check_voice_clone_prompt``."""
    check_text_update(prompt, sampling_params_list)
    for item in prompt if isinstance(prompt, list) else (prompt,):
        if not isinstance(item, dict):
            continue
        buffer = item.get("model_intermediate_buffer")
        if streaming_update_replaces_prompt((buffer, item.get("additional_information"))):
            check_voice_clone_prompt(item, sampling_params_list)
        elif isinstance(buffer, dict) and buffer:
            buffer = _received(buffer)
            keys = [key for key in _PROFILE_KEYS if key in buffer]
            stored = _overlay(_STORED_VOICE, buffer)
            if keys and _is_base(stored) and _is_stored_voice(stored):
                raise ValueError(_PROFILE_UPDATE.format(keys=" and ".join(map(repr, keys))))
            for first in _FIRST_CHUNKS:
                _check_received(first, buffer)
    return prompt


@on_streaming_updates(check_tts_update)
def check_tts_prompt(prompt: Any, sampling_params_list: Sequence[Any]) -> Any:
    """Stage-0 ``prompt_transform_func`` of both Qwen3-TTS pipelines: text, then voice clone."""
    check_text_prompt(prompt, sampling_params_list)
    return check_voice_clone_prompt(prompt, sampling_params_list)
