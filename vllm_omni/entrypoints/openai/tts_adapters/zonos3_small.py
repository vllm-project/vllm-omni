# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""TTS serving adapter for Zonos3-Small (TTS, voice cloning, sound generation, audio continuation)."""

from __future__ import annotations

import math

import numpy as np
import torch
from vllm.inputs import tokens_input

from vllm_omni.entrypoints.openai.protocol.audio import OpenAICreateSpeechRequest
from vllm_omni.entrypoints.openai.tts_adapters import register_tts_adapter
from vllm_omni.entrypoints.openai.tts_adapters.base import (
    ARTTSAdapter,
    PreparedRequest,
    SpeechServingContext,
    apply_max_new_tokens,
)
from vllm_omni.model_executor.models.zonos3_small.codec_decoder import EXTERNAL_SAMPLES_PER_FRAME
from vllm_omni.model_executor.models.zonos3_small.codec_encoder import resample_to_44k
from vllm_omni.model_executor.models.zonos3_small.constants import (
    CODEBOOK_SIZE,
    MAX_PROMPT_ROWS,
    NUM_CODEBOOKS,
    REFCOMP_X_TTS,
    SAMPLE_RATE_HZ,
)
from vllm_omni.model_executor.models.zonos3_small.prompt import (
    Reference,
    Zonos3TextTokenizer,
    build_generate_prompt,
    build_raw_audio_prompt,
    build_tts_prompt,
    chunk_max_frames,
    count_rows,
    normalize_text,
    parse_history_turns,
)

_SUPPORTED_AUDIO_TASKS = ("tts", "generate", "continue")
ZONOS3_DEFAULT_MAX_FRAMES = 600 * 15


def _extra_params(request: OpenAICreateSpeechRequest) -> dict[str, object]:
    raw = getattr(request, "extra_params", None)
    return raw if isinstance(raw, dict) else {}


@register_tts_adapter
class Zonos3SmallTTSAdapter(ARTTSAdapter):
    """OpenAI ``/v1/audio/speech`` adapter for Zonos3-Small audio generation tasks."""

    stage_keys = frozenset({"zonos3_small"})
    model_archs = frozenset({"Zonos3SmallForConditionalGeneration"})
    name = "zonos3_small"
    supports_reference_codes = True
    reports_length_truncation = True
    max_new_tokens_max = ZONOS3_DEFAULT_MAX_FRAMES

    def __init__(self, ctx: SpeechServingContext) -> None:
        super().__init__(ctx)
        self._tokenizer: Zonos3TextTokenizer | None = None

    def _get_tokenizer(self) -> Zonos3TextTokenizer:
        if self._tokenizer is None:
            from transformers import AutoTokenizer

            engine_client = self.ctx.engine_client
            if engine_client is None:
                raise RuntimeError("zonos3_small serving requires an AR engine client")
            hf_tok = AutoTokenizer.from_pretrained(engine_client.model_config.model)
            self._tokenizer = Zonos3TextTokenizer(hf_tok)
        return self._tokenizer

    def _validate_reference_codes(self, rows: list[list[int]]) -> str | None:
        if len(rows) != NUM_CODEBOOKS:
            return f"'ref_audio_codes' must have {NUM_CODEBOOKS} codebook rows, got {len(rows)}"
        row_lengths: set[int] = set()
        for cb_idx, row in enumerate(rows):
            if not row:
                return f"'ref_audio_codes' row {cb_idx} cannot be empty"
            if min(row) < 0 or max(row) >= CODEBOOK_SIZE:
                return f"'ref_audio_codes' row {cb_idx} values must be in [0, {CODEBOOK_SIZE - 1}]"
            row_lengths.add(len(row))
        if len(row_lengths) != 1:
            return "'ref_audio_codes' rows must all have the same frame count"
        return None

    def _validate_sampling(self, request: OpenAICreateSpeechRequest) -> str | None:
        extra = _extra_params(request)
        task = extra.get("task", "tts")
        if task not in _SUPPORTED_AUDIO_TASKS:
            return f"extra_params.task must be one of {_SUPPORTED_AUDIO_TASKS}, got {task!r}"
        temp = extra.get("temperature")
        if temp is not None and (
            isinstance(temp, bool) or not isinstance(temp, (int, float)) or not math.isfinite(temp) or temp < 0
        ):
            return "extra_params.temperature must be a finite number >= 0"
        top_p = extra.get("top_p")
        if top_p is not None and (
            isinstance(top_p, bool) or not isinstance(top_p, (int, float)) or not (0.0 < float(top_p) <= 1.0)
        ):
            return "extra_params.top_p must be in (0, 1]"
        top_k = extra.get("top_k")
        if top_k is not None and (type(top_k) is not int or top_k < -1 or top_k == 0):
            return "extra_params.top_k must be -1 or a positive integer"
        raw_history = extra.get("history")
        if raw_history is not None:
            if not isinstance(raw_history, list):
                return "extra_params.history must be a list of turn objects"
            for idx, item in enumerate(raw_history):
                if not isinstance(item, dict) or not isinstance(item.get("text"), str):
                    return f"extra_params.history[{idx}] must be an object with a string 'text'"
                speaker = item.get("speaker", 1)
                if type(speaker) is not int or not (1 <= speaker <= 16):
                    return f"extra_params.history[{idx}].speaker must be an integer in 1..16"
        return None

    def validate(self, request: OpenAICreateSpeechRequest) -> str | None:
        extra = _extra_params(request)
        task = str(extra.get("task", "tts"))
        if task != "continue" and (not request.input or not request.input.strip()):
            return "Input text cannot be empty"
        ref_codes = getattr(request, "ref_audio_codes", None)
        if request.ref_audio is not None and ref_codes is not None:
            return "Provide either 'ref_audio' or 'ref_audio_codes', not both"
        if task == "continue" and request.ref_audio is None and ref_codes is None:
            return "task='continue' requires 'ref_audio' or 'ref_audio_codes'"
        if ref_codes is not None:
            err = self._validate_reference_codes(ref_codes)
            if err:
                return err
        return self._validate_max_new_tokens(request) or self._validate_sampling(request)

    async def build(
        self,
        request: OpenAICreateSpeechRequest,
        sampling_params_list: list,
        has_inline_ref_audio: bool,
    ) -> PreparedRequest:
        extra = _extra_params(request)
        task = str(extra.get("task", "tts"))
        language = extra.get("language")
        text = normalize_text(request.input, str(language)) if isinstance(language, str) else request.input
        instructions = request.instructions or extra.get("instructions")
        pauses = bool(extra.get("pauses", False))

        voices: list[Reference] = []
        ref_codes_raw = getattr(request, "ref_audio_codes", None)
        info: dict[str, object] = {
            "task": task,
            "text": text,
            "pauses": pauses,
        }
        if instructions is not None:
            info["instructions"] = instructions

        placeholder_codes: torch.Tensor | None = None
        if ref_codes_raw is not None:
            codes_arr = np.ascontiguousarray(np.asarray(ref_codes_raw, dtype=np.int64).T)
            codes_t = torch.from_numpy(codes_arr)
            placeholder_codes = codes_t
            voices.append(Reference(codes=codes_t, transcript=request.ref_text))
            info["ref_codes"] = codes_t
            if request.ref_text:
                info["ref_text"] = request.ref_text
        elif request.ref_audio is not None:
            wav_np, sr, _ = await self.ctx.server._resolve_ref_audio_array(request.ref_audio)
            wav_t = torch.from_numpy(np.ascontiguousarray(np.asarray(wav_np, dtype=np.float32)))
            if wav_t.ndim > 1:
                wav_t = wav_t.mean(dim=-1 if wav_t.shape[-1] <= 8 else 0)
            wav_44k = resample_to_44k(wav_t, int(sr)).contiguous()
            num_frames = max(1, math.ceil(wav_44k.shape[-1] / EXTERNAL_SAMPLES_PER_FRAME))
            placeholder_codes = torch.zeros((num_frames, NUM_CODEBOOKS), dtype=torch.long)
            voices.append(Reference(codes=placeholder_codes, transcript=request.ref_text))
            info["ref_audio_wav"] = wav_44k
            info["ref_audio_sr"] = SAMPLE_RATE_HZ
            if request.ref_text:
                info["ref_text"] = request.ref_text

        if request.voice and not has_inline_ref_audio and ref_codes_raw is None and request.ref_audio is None:
            info["voice_name"] = request.voice.lower()

        raw_history = extra.get("history")
        history = parse_history_turns(raw_history)
        if history:
            info["history"] = raw_history

        max_frames = request.max_new_tokens or (chunk_max_frames(text) if task == "tts" else 300)
        tok = self._get_tokenizer()
        engine_client = self.ctx.engine_client
        hf_cfg = getattr(getattr(engine_client, "model_config", None), "hf_config", None)
        x_tts = int(getattr(hf_cfg, "refcomp_x_tts", None) or REFCOMP_X_TTS)
        if task == "generate":
            task_prompt = build_generate_prompt(tok, text, max_frames=max_frames)
        elif task == "continue":
            assert placeholder_codes is not None
            task_prompt = build_raw_audio_prompt(placeholder_codes, max_frames=max_frames)
        else:
            task_prompt = build_tts_prompt(
                tok,
                text,
                voices=voices,
                instructions=instructions if isinstance(instructions, (str, list)) else None,
                pauses=pauses,
                history=history,
                max_frames=max_frames,
                x_tts=x_tts,
            )
        n_rows = count_rows(task_prompt.ops)
        if n_rows > MAX_PROMPT_ROWS:
            raise ValueError(f"Zonos3 prompt has {n_rows} rows, exceeding max_rows={MAX_PROMPT_ROWS}")

        if request.seed is not None:
            info["seed"] = int(request.seed)
        for key in ("temperature", "top_p", "top_k"):
            if key in extra and extra[key] is not None:
                info[key] = extra[key]
        info["max_frames"] = int(max_frames)

        prompt: dict[str, object] = dict(tokens_input(prompt_token_ids=[0] * n_rows))
        prompt["additional_information"] = info
        return PreparedRequest(prompt=prompt, tts_params={}, model_type="zonos3_small")

    def apply_sampling_overrides(
        self,
        sampling_params_list: list,
        request: OpenAICreateSpeechRequest,
        prompt: dict[str, object] | None = None,
        request_id: str | None = None,
    ) -> list:
        del prompt, request_id
        return apply_max_new_tokens(sampling_params_list, request)
