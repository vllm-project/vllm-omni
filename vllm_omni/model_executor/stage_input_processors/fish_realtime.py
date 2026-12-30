# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Fish Audio Realtime1-Mini Stage Input Processors (Thinker -> S2-Pro / Drama 3 / Qwen3-TTS).

Strips ``<think>...</think>`` reasoning and guards ``<tool_call>`` blocks via
``FishRealtimeOutputRouter`` before constructing downstream TTS stage prompts.
All three TTS backends compute exact placeholder/prompt token lengths from the
real stage tokenizer and model config (no heuristic fallbacks).
"""

from __future__ import annotations

import json
import math
from collections import OrderedDict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import regex as re
import torch

from vllm_omni.inputs.data import OmniTokensPrompt
from vllm_omni.model_executor.models.fish_realtime.duplex.output_router import (
    FishRealtimeOutputRouter,
)

_default_tts_model_paths: dict[str, str | None] = {
    "s2_pro": None,
    "drama3": None,
    "qwen3_tts": None,
}
_qwen3_tts_prompt_len_cache: dict[str, tuple[Any, Mapping[str, int] | None, Mapping[str, object] | None]] = {}
_tokenizer_cache: dict[tuple[str, bool], Any] = {}
_ref_audio_registry: OrderedDict[str, tuple[torch.Tensor, int, str]] = OrderedDict()
_ref_audio_owners: dict[str, set[str]] = {}
#: Bounded drain tail. Retention guarantee: an entry owned by at least one live
#: session is pinned and never evicted, so active sessions keep a stable voice.
#: When the last owner goes away (replace/clear/close), the entry lingers in
#: this best-effort LRU tail so in-flight stage prompts that already carry its
#: ``voice_name`` usually still resolve it — this is NOT a hard guarantee: under
#: eviction pressure beyond this cap the entry is dropped and ``thinker2s2pro``
#: falls back to a text-only prompt for the units still referencing it.
_MAX_UNOWNED_REF_AUDIO = 32

_FISH_CONTROL_TOKEN_RE = re.compile(r"<\|[^>]+\|>")
_FISH_ALLOWED_TAG_RE = re.compile(r"<\|(?:speaker:\d+|phoneme_(?:start|end))\|>")


def set_default_tts_model_path(backend: str, model_path: str | None) -> None:
    """Register the resolved TTS stage model path for a Fish Realtime duplex backend."""
    clean = model_path.strip() if isinstance(model_path, str) and model_path.strip() else None
    _default_tts_model_paths[str(backend)] = clean


def is_session_ref_audio_registered(session_id: str, voice_name: str) -> bool:
    """Return True when ``session_id`` already owns ``voice_name`` in the live registry."""
    if not session_id or not voice_name:
        return False
    return voice_name in _ref_audio_registry and session_id in _ref_audio_owners.get(voice_name, ())


def _evict_unowned_ref_audio_over_cap() -> None:
    """Evict oldest unowned registry entries beyond the drain-tail cap.

    Entries owned by at least one live session are pinned and never evicted, so
    an active session's voice stays stable. Unowned entries linger in LRU order
    only up to :data:`_MAX_UNOWNED_REF_AUDIO`, keeping in-flight downstream work
    resolvable while bounding long-lived servers.
    """
    unowned = [k for k in _ref_audio_registry if not _ref_audio_owners.get(k)]
    while len(unowned) > _MAX_UNOWNED_REF_AUDIO:
        evict_key = unowned.pop(0)
        _ref_audio_registry.pop(evict_key, None)


def release_session_ref_audio(session_id: str, *, keep_voice_name: str | None = None) -> None:
    """Release reference-voice entries owned by ``session_id``.

    Entries whose last owner goes away are not dropped immediately: they stay in the
    bounded LRU drain tail (see :data:`_MAX_UNOWNED_REF_AUDIO`) so stage prompts already
    carrying their ``voice_name`` usually still resolve during replace/clear/close drain.
    The tail is best-effort and capped; once evicted, ``thinker2s2pro`` falls back to a
    text-only prompt for that voice. Owned entries remain pinned and are never evicted.
    """
    if not session_id:
        return
    released_unowned = False
    for voice_name, owners in list(_ref_audio_owners.items()):
        if voice_name == keep_voice_name or session_id not in owners:
            continue
        owners.discard(session_id)
        if not owners:
            _ref_audio_owners.pop(voice_name, None)
            released_unowned = True
    if released_unowned:
        _evict_unowned_ref_audio_over_cap()


def register_ref_audio(
    voice_name: str,
    wav: np.ndarray | torch.Tensor,
    sr: int,
    ref_text: str,
    *,
    session_id: str | None = None,
) -> None:
    """Register a decoded reference voice clip for S2-Pro speaker cloning.

    When ``session_id`` is provided, retention is tied to live session ownership
    and released via :func:`release_session_ref_audio`; owned entries are pinned
    against eviction. Entries with no live owner linger in a bounded LRU drain
    tail so long-lived servers never leak reference clips while in-flight stage
    work can still resolve recently released ones.
    """
    wav_t = (
        wav.detach().to(dtype=torch.float32).reshape(-1).cpu()
        if isinstance(wav, torch.Tensor)
        else torch.from_numpy(np.asarray(wav, dtype=np.float32).reshape(-1))
    )
    key = str(voice_name)
    if wav_t.numel() <= 0 or int(sr) <= 0 or not ref_text.strip():
        return
    if session_id:
        release_session_ref_audio(session_id, keep_voice_name=key)
        _ref_audio_owners.setdefault(key, set()).add(session_id)
    _ref_audio_registry[key] = (wav_t, int(sr), ref_text.strip())
    _ref_audio_registry.move_to_end(key)
    _evict_unowned_ref_audio_over_cap()


def set_default_qwen3_tts_model_path(model_path: str | None) -> None:
    """Backwards-compatible helper registering the active Qwen3-TTS stage model path."""
    set_default_tts_model_path("qwen3_tts", model_path)


def _resolve_tts_model_path(info: Mapping[str, Any], *, backend: str, keys: tuple[str, ...]) -> str | None:
    for key in keys:
        raw = info.get(key)
        if isinstance(raw, list) and raw:
            raw = raw[0]
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
    return _default_tts_model_paths.get(backend)


def _load_cached_tokenizer(
    info: Mapping[str, Any],
    *,
    backend: str,
    keys: tuple[str, ...],
    trust_remote_code: bool,
    processor_name: str,
) -> Any:
    tokenizer = info.get("_tts_tokenizer")
    if tokenizer is not None:
        return tokenizer

    path = _resolve_tts_model_path(info, backend=backend, keys=keys)
    if not path:
        raise RuntimeError(
            f"{processor_name} requires a real {backend} tokenizer/config to compute exact "
            "prompt_token_ids length (pass '_tts_tokenizer' or 'tts_model' in "
            "additional_information, or configure the TTS stage model path)."
        )

    cache_key = (path, trust_remote_code)
    cached = _tokenizer_cache.get(cache_key)
    if cached is not None:
        return cached

    from transformers import AutoTokenizer

    loaded = AutoTokenizer.from_pretrained(path, trust_remote_code=trust_remote_code)
    _tokenizer_cache[cache_key] = loaded
    return loaded


def _load_qwen3_tts_prompt_len_tools(
    info: Mapping[str, Any],
) -> tuple[Any, Mapping[str, int] | None, Mapping[str, object] | None]:
    """Load real Qwen3-TTS tokenizer + talker config maps (cached by model path)."""
    tokenizer = info.get("_tts_tokenizer")
    if tokenizer is not None:
        talker_cfg = info.get("_tts_talker_config")
        codec_language_id = getattr(talker_cfg, "codec_language_id", None)
        spk_is_dialect = getattr(talker_cfg, "spk_is_dialect", None)
        return (
            tokenizer,
            codec_language_id if isinstance(codec_language_id, Mapping) else None,
            spk_is_dialect if isinstance(spk_is_dialect, Mapping) else None,
        )

    path = _resolve_tts_model_path(
        info,
        backend="qwen3_tts",
        keys=("tts_tokenizer", "tts_model", "qwen3_tts_model"),
    )
    if not path:
        raise RuntimeError(
            "thinker2qwen3tts requires a real Qwen3-TTS tokenizer/config to compute exact "
            "Talker prompt_token_ids length (pass '_tts_tokenizer' or 'tts_model' in "
            "additional_information, or configure the qwen3_tts stage model path)."
        )

    cached = _qwen3_tts_prompt_len_cache.get(path)
    if cached is not None:
        return cached

    from transformers import AutoConfig, AutoTokenizer

    loaded_tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True, padding_side="left")
    codec_language_id_map: Mapping[str, int] | None = None
    spk_is_dialect_map: Mapping[str, object] | None = None
    cfg_path = Path(path) / "config.json"
    if cfg_path.is_file():
        raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        talker = raw_cfg.get("talker_config") if isinstance(raw_cfg.get("talker_config"), dict) else raw_cfg
        if isinstance(talker, dict):
            if isinstance(talker.get("codec_language_id"), Mapping):
                codec_language_id_map = talker["codec_language_id"]
            if isinstance(talker.get("spk_is_dialect"), Mapping):
                spk_is_dialect_map = talker["spk_is_dialect"]
    else:
        hf_config = AutoConfig.from_pretrained(path, trust_remote_code=True)
        talker_cfg = getattr(hf_config, "talker_config", None) or hf_config
        raw_lang = getattr(talker_cfg, "codec_language_id", None)
        raw_dial = getattr(talker_cfg, "spk_is_dialect", None)
        if isinstance(raw_lang, Mapping):
            codec_language_id_map = raw_lang
        if isinstance(raw_dial, Mapping):
            spk_is_dialect_map = raw_dial

    tools = (loaded_tok, codec_language_id_map, spk_is_dialect_map)
    _qwen3_tts_prompt_len_cache[path] = tools
    return tools


def _extract_spoken_text(source_output: Any) -> str:
    """Extract only speakable text from a Thinker output (stripping ``<think>`` & ``<tool_call>``)."""
    outputs = getattr(source_output, "outputs", None)
    raw = ""
    if outputs:
        raw = str(getattr(outputs[0], "text", "") or "")
    elif isinstance(source_output, dict):
        raw = str(source_output.get("text", "") or "")
    if not raw:
        return ""
    if bool(getattr(source_output, "from_partial_router", False)):
        return raw.strip()
    # Thinker's generation prompt ends with ``<think>\n``, so raw outputs often
    # omit the opening ``<think>`` tag and contain only the closing ``</think>``.
    starts_in_think = raw.lstrip().startswith("<think>") or "</think>" in raw
    router = FishRealtimeOutputRouter(starts_in_think=starts_in_think)
    router.feed(raw, is_final=True)
    return router.spoken_full.strip()


def _sanitize_fish_speech_text(text: str) -> str:
    """Strip any stray Thinker special tokens unsupported by Fish Speech S2 Pro."""
    cleaned = _FISH_CONTROL_TOKEN_RE.sub(
        lambda m: m.group(0) if _FISH_ALLOWED_TAG_RE.fullmatch(m.group(0)) else "",
        text,
    )
    return cleaned.strip()


def _source_additional_info(source_output: Any, prompt: Any) -> dict[str, Any]:
    if isinstance(prompt, dict):
        info = prompt.get("additional_information")
        if isinstance(info, dict):
            return info
    if isinstance(prompt, list):
        req_id = getattr(source_output, "request_id", None)
        for item in prompt:
            if isinstance(item, dict):
                if req_id is None or item.get("request_id") == req_id:
                    info = item.get("additional_information")
                    if isinstance(info, dict):
                        return info
    return {}


def _unwrap_scalar(value: Any) -> Any:
    if isinstance(value, list) and len(value) == 1:
        return value[0]
    return value


def _extract_ref_audio_wav_sr(info: Mapping[str, Any]) -> tuple[torch.Tensor, int] | None:
    wav = _unwrap_scalar(info.get("ref_audio_wav", info.get("tts_ref_audio_wav")))
    sr_raw = _unwrap_scalar(info.get("ref_audio_sr", info.get("tts_ref_audio_sr")))
    if wav is None:
        ref_pair = _unwrap_scalar(info.get("ref_audio", info.get("tts_ref_audio")))
        if isinstance(ref_pair, (list, tuple)) and len(ref_pair) == 2:
            wav, sr_raw = ref_pair
    if wav is None or sr_raw is None:
        return None
    sr = int(sr_raw)
    if sr <= 0:
        return None
    if isinstance(wav, torch.Tensor):
        wav_t = wav.detach().to(dtype=torch.float32).reshape(-1)
    else:
        wav_t = torch.from_numpy(np.asarray(wav, dtype=np.float32).reshape(-1))
    if wav_t.numel() <= 0:
        return None
    return wav_t, sr


def _is_close_only(source_output: Any, info: Mapping[str, Any]) -> bool:
    if bool(getattr(source_output, "close_only", False)):
        return True
    if isinstance(source_output, Mapping) and bool(source_output.get("close_only", False)):
        return True
    return bool(_unwrap_scalar(info.get("fish_tts_close_only", False)))


def thinker2s2pro(
    source_outputs: list[Any],
    prompt: Any = None,
    requires_multimodal_data: bool = False,
) -> list[OmniTokensPrompt]:
    """Convert Thinker spoken clauses into Fish Speech S2 Pro (``fish_speech_slow_ar``) prompts.

    Matches ``FishSpeechAdapter._build_prompt`` so both text-only and reference
    voice-cloning modes receive exact prompt token IDs / placeholder lengths.
    """
    del requires_multimodal_data
    from vllm_omni.model_executor.models.fish_speech.dac_utils import (
        DAC_HOP_LENGTH,
        DAC_SAMPLE_RATE,
    )
    from vllm_omni.model_executor.models.fish_speech.prompt_utils import (
        build_fish_text_only_prompt_ids,
        estimate_fish_voice_clone_prompt_len_from_normalized,
        normalize_fish_voice_clone_texts,
    )

    next_inputs: list[OmniTokensPrompt] = []
    for source_output in source_outputs:
        info = _source_additional_info(source_output, prompt)
        close_only = _is_close_only(source_output, info)
        spoken = "" if close_only else _sanitize_fish_speech_text(_extract_spoken_text(source_output))
        if not spoken and not close_only:
            continue
        tokenizer = _load_cached_tokenizer(
            info,
            backend="s2_pro",
            keys=("tts_tokenizer", "tts_model", "fish_s2_pro_model"),
            trust_remote_code=True,
            processor_name="thinker2s2pro",
        )
        if close_only:
            prompt_ids, normalized_text = build_fish_text_only_prompt_ids(tokenizer, "")
            next_inputs.append(
                OmniTokensPrompt(
                    prompt_token_ids=prompt_ids,
                    additional_information={
                        "text": [normalized_text],
                        "max_new_tokens": [1],
                        "fish_tts_close_only": [True],
                    },
                )
            )
            continue
        max_new_tokens = _unwrap_scalar(info.get("tts_max_new_tokens"))
        ref_audio = _extract_ref_audio_wav_sr(info)
        ref_text = _unwrap_scalar(info.get("ref_text", info.get("tts_ref_text")))
        if ref_audio is None:
            vname = _unwrap_scalar(info.get("voice_name"))
            if isinstance(vname, str) and vname in _ref_audio_registry:
                reg_wav, reg_sr, reg_text = _ref_audio_registry[vname]
                ref_audio = (reg_wav, reg_sr)
                if not isinstance(ref_text, str) or not ref_text.strip():
                    ref_text = reg_text
        if ref_audio is None or not isinstance(ref_text, str) or not ref_text.strip():
            prompt_ids, normalized_text = build_fish_text_only_prompt_ids(tokenizer, spoken)
            s2_info: dict[str, Any] = {"text": [normalized_text]}
            if max_new_tokens is not None:
                s2_info["max_new_tokens"] = [int(max_new_tokens)]
            next_inputs.append(
                OmniTokensPrompt(
                    prompt_token_ids=prompt_ids,
                    additional_information=s2_info,
                )
            )
            continue

        wav_t, sr = ref_audio
        normalized_text, normalized_ref_text = normalize_fish_voice_clone_texts(spoken, ref_text)
        semantic_len = max(1, math.ceil(max(1, math.ceil(wav_t.numel() * DAC_SAMPLE_RATE / sr)) / DAC_HOP_LENGTH))
        prompt_len = estimate_fish_voice_clone_prompt_len_from_normalized(
            tokenizer,
            normalized_text,
            normalized_ref_text,
            semantic_len,
        )
        s2_clone_info: dict[str, Any] = {
            "text": normalized_text,
            "ref_text": normalized_ref_text,
            "ref_audio_wav": wav_t,
            "ref_audio_sr": int(sr),
            "fish_structured_voice_clone": True,
        }
        for key in ("voice_name", "voice_created_at"):
            val = _unwrap_scalar(info.get(key))
            if val is not None:
                s2_clone_info[key] = val
        if max_new_tokens is not None:
            s2_clone_info["max_new_tokens"] = int(max_new_tokens)
        next_inputs.append(
            OmniTokensPrompt(
                prompt_token_ids=[1] * prompt_len,
                additional_information=s2_clone_info,
            )
        )
    return next_inputs


def thinker2qwen3tts(
    source_outputs: list[Any],
    prompt: Any = None,
    requires_multimodal_data: bool = False,
) -> list[OmniTokensPrompt]:
    """Convert Thinker spoken text output into Qwen3-TTS Talker prompts."""
    del requires_multimodal_data
    next_inputs: list[OmniTokensPrompt] = []
    for source_output in source_outputs:
        info = _source_additional_info(source_output, prompt)
        close_only = _is_close_only(source_output, info)
        spoken = "" if close_only else _extract_spoken_text(source_output)
        if not spoken and not close_only:
            continue
        task_type = str(info.get("tts_task_type", "CustomVoice"))
        language = str(info.get("tts_language", "Auto"))
        instruct = str(info.get("tts_instruct", ""))
        tts_info: dict[str, Any] = {
            "task_type": [task_type],
            "language": [language],
            "instruct": [instruct],
            "text": [spoken],
            "max_new_tokens": [1 if close_only else int(info.get("tts_max_new_tokens", 2048))],
        }
        if close_only:
            tts_info["fish_tts_close_only"] = [True]
        if task_type == "Base":
            if info.get("tts_ref_audio") is not None:
                tts_info["ref_audio"] = [info["tts_ref_audio"]]
            if info.get("tts_ref_text") is not None:
                tts_info["ref_text"] = [info["tts_ref_text"]]
            tts_info["x_vector_only_mode"] = [bool(info.get("tts_x_vector_only_mode", False))]
        else:
            tts_info["speaker"] = [str(info.get("tts_speaker", "Vivian"))]
        prompt_len = _estimate_qwen3_tts_prompt_len(tts_info, task_type=task_type, info=info)
        next_inputs.append(
            OmniTokensPrompt(
                prompt_token_ids=[0] * prompt_len,
                additional_information=tts_info,
            )
        )
    return next_inputs


def _estimate_qwen3_tts_prompt_len(
    tts_info: dict[str, Any],
    *,
    task_type: str,
    info: dict[str, Any],
) -> int:
    """Compute exact Qwen3-TTS Talker placeholder length using the real tokenizer & config."""
    from vllm_omni.model_executor.models.qwen3_tts.prompt_embeds_builder import (
        Qwen3TTSPromptEmbedsBuilder,
    )

    tokenizer, codec_language_id, spk_is_dialect = _load_qwen3_tts_prompt_len_tools(info)
    return int(
        Qwen3TTSPromptEmbedsBuilder.estimate_prompt_len_from_additional_information(
            additional_information=tts_info,
            task_type=task_type,
            tokenize_prompt=lambda t: tokenizer(t, padding=False)["input_ids"],
            codec_language_id=dict(codec_language_id) if codec_language_id is not None else None,
            spk_is_dialect=dict(spk_is_dialect) if spk_is_dialect is not None else None,
        )
    )


def thinker2drama3(
    source_outputs: list[Any],
    prompt: Any = None,
    requires_multimodal_data: bool = False,
) -> list[OmniTokensPrompt]:
    """Convert Thinker spoken clauses into Fish Drama 3 (``fish_omni``) prompts.

    Matches ``FishOmniAdapter._build_prompt`` by sizing ``prompt_token_ids`` to the
    exact prompt row count computed by ``FishOmniForConditionalGeneration``.
    """
    del requires_multimodal_data
    from vllm_omni.model_executor.models.fish_omni.fish_omni_model import (
        FishOmniForConditionalGeneration,
    )

    next_inputs: list[OmniTokensPrompt] = []
    for source_output in source_outputs:
        info = _source_additional_info(source_output, prompt)
        close_only = _is_close_only(source_output, info)
        spoken = "" if close_only else _extract_spoken_text(source_output)
        if not spoken and not close_only:
            continue
        tokenizer = _load_cached_tokenizer(
            info,
            backend="drama3",
            keys=("tts_tokenizer", "tts_model", "drama3_model"),
            trust_remote_code=False,
            processor_name="thinker2drama3",
        )
        drama_info: dict[str, Any] = {"text": spoken}
        if close_only:
            drama_info["max_new_tokens"] = 1
            drama_info["fish_tts_close_only"] = True
        ref_codes = _unwrap_scalar(info.get("ref_codes", info.get("ref_audio_codes")))
        ref_text = _unwrap_scalar(info.get("ref_text", info.get("tts_ref_text")))
        if ref_codes is not None:
            drama_info["ref_codes"] = (
                ref_codes if isinstance(ref_codes, torch.Tensor) else torch.as_tensor(ref_codes, dtype=torch.long)
            )
            if isinstance(ref_text, str) and ref_text.strip():
                drama_info["ref_text"] = ref_text
        else:
            ref_audio = _extract_ref_audio_wav_sr(info)
            if ref_audio is not None and isinstance(ref_text, str) and ref_text.strip():
                wav_t, sr = ref_audio
                drama_info["ref_text"] = ref_text
                drama_info["ref_audio_wav"] = wav_t
                drama_info["ref_audio_sr"] = int(sr)
        for key in ("voice_name", "voice_created_at"):
            val = _unwrap_scalar(info.get(key))
            if val is not None:
                drama_info[key] = val
        prompt_len = int(
            FishOmniForConditionalGeneration.estimate_prompt_len_from_additional_information(
                drama_info,
                tokenizer=tokenizer,
            )
        )
        next_inputs.append(
            OmniTokensPrompt(
                prompt_token_ids=[1] * prompt_len,
                additional_information=drama_info,
            )
        )
    return next_inputs


__all__ = [
    "set_default_qwen3_tts_model_path",
    "set_default_tts_model_path",
    "thinker2drama3",
    "thinker2qwen3tts",
    "thinker2s2pro",
]
