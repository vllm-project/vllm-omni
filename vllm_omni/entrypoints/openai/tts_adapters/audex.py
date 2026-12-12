# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Audex (Nemotron-Labs-Audex-2B) TTS serving adapter."""

import os
from typing import TYPE_CHECKING, Any

from vllm_omni.entrypoints.openai.tts_adapters import register_tts_adapter
from vllm_omni.entrypoints.openai.tts_adapters.base import ARTTSAdapter, PreparedRequest, apply_max_new_tokens
from vllm_omni.model_executor.models.audex.prompt import build_cond_prompt

if TYPE_CHECKING:
    from vllm_omni.entrypoints.openai.protocol.audio import OpenAICreateSpeechRequest


# Classifier-free guidance strength accepted on /v1/audio/speech via
# extra_params. 1.0 disables guidance (identical to omitting it); the
# official TTS quality setting is 1.5.
AUDEX_CFG_SCALE_MIN = 1.0
AUDEX_CFG_SCALE_MAX = 10.0

# Internal CFG pair-plumbing keys; injected by this adapter once it receives
# the final request id, never accepted from callers.
_AUDEX_INTERNAL_CFG_KEYS = ("cfg_role", "cfg_pair_id", "cfg_null_prompt")


def reject_empty_audex_audio(has_audio: bool) -> None:
    """Fail an Audex request whose thinker emitted zero or invalid codec tokens.

    That output reaches serving as empty audio. ``has_audio`` is whether the
    generation produced any audio samples. When it is false, raises
    ``ValueError``, so a stream ends with an error instead of completing with
    zero audio bytes and a non-streaming request is rejected instead of
    returning an empty WAV. Shared by the ``audex`` (TTS) and ``audex_tta``
    (text-to-audio) adapters.
    """
    if not has_audio:
        raise ValueError("Audex produced no audio (the thinker emitted zero or invalid codec tokens)")


@register_tts_adapter
class AudexAdapter(ARTTSAdapter):
    """Plain English TTS: single built-in voice, no reference audio, optional CFG."""

    stage_keys = frozenset({"audex_thinker", "audex_omni"})
    name = "audex"

    def __init__(self, ctx) -> None:
        super().__init__(ctx)
        self._tokenizer = None

    def _get_tokenizer(self):
        """Load and cache the tokenizer used only by the Audex TTS adapter."""
        if self._tokenizer is None:
            from vllm_omni.model_executor.models.audex.checkpoint import (
                ensure_audex_snapshot,
                load_audex_tokenizer,
            )

            stage_config = self.ctx.server._tts_stage
            topology = getattr(stage_config, "stage_pipeline_config", None)
            stage = getattr(topology, "model_stage", None)
            if stage is None:
                stage = getattr(getattr(stage_config, "engine_args", None), "model_stage", None)
            profile, folder = (
                ("full", "checkpoint_folder_full") if stage == "audex_omni" else ("tts", "checkpoint_folder_audiogen")
            )
            engine_client = self.ctx.engine_client
            assert engine_client is not None
            model_path = os.path.normpath(engine_client.model_config.model)
            root = (
                os.path.dirname(model_path)
                if os.path.basename(model_path).startswith("checkpoint_folder")
                else ensure_audex_snapshot(model_path, profile=profile)
            )
            self._tokenizer = load_audex_tokenizer(os.path.join(root, folder))
        return self._tokenizer

    @classmethod
    def stage_serves_speech(cls, model_stage: str | None, all_stage_keys: frozenset[str]) -> bool:
        """``audex_omni`` covers the audex_s2s deployment, whose TTS pass uses
        the same ``/v1/audio/speech`` surface. Without the speech decoder the
        same thinker is text-final and must not accept speech requests."""
        if model_stage == "audex_omni":
            return "audex_code2wav" in all_stage_keys
        return True

    def validate(self, request: "OpenAICreateSpeechRequest") -> str | None:
        if not request.input or not request.input.strip():
            return "Audex TTS requires non-empty input text"
        voice = (request.voice or "").strip().lower()
        if voice not in ("", "default"):
            return (
                f"Audex has a single built-in voice and no voice cloning; got voice={request.voice!r}. "
                "Omit 'voice' or pass 'default'."
            )
        if request.ref_audio is not None:
            return "Audex does not support reference audio (no voice cloning)."
        extra = request.extra_params or {}
        for key in _AUDEX_INTERNAL_CFG_KEYS:
            if key in extra:
                return f"extra_params.{key} is managed internally by the server; only cfg_scale may be set."
        cfg_scale = extra.get("cfg_scale")
        if cfg_scale is not None:
            try:
                cfg_value = float(cfg_scale)
            except (TypeError, ValueError):
                return (
                    f"extra_params.cfg_scale must be a number in "
                    f"[{AUDEX_CFG_SCALE_MIN}, {AUDEX_CFG_SCALE_MAX}]; got {cfg_scale!r}."
                )
            if not (AUDEX_CFG_SCALE_MIN <= cfg_value <= AUDEX_CFG_SCALE_MAX):
                return (
                    f"extra_params.cfg_scale must be within [{AUDEX_CFG_SCALE_MIN}, {AUDEX_CFG_SCALE_MAX}]; "
                    f"got {cfg_scale!r}. 1.0 disables guidance; 1.5 is the recommended quality setting."
                )
        return None

    async def build(
        self, request: "OpenAICreateSpeechRequest", sampling_params_list: list, has_inline_ref_audio: bool
    ) -> PreparedRequest:
        prompt = {"prompt": build_cond_prompt(request.input)}
        return PreparedRequest(prompt=prompt, tts_params={}, model_type="audex")

    def validate_stream_audio(self, *, has_audio: bool) -> None:
        """Raise ``ValueError`` if the stream produced no audio."""
        reject_empty_audex_audio(has_audio)

    def validate_nonstreaming_audio(self, *, has_audio: bool) -> None:
        """Raise ``ValueError`` if the final waveform is empty."""
        reject_empty_audex_audio(has_audio)

    def apply_sampling_overrides(
        self,
        sampling_params_list: list,
        request: "OpenAICreateSpeechRequest",
        prompt: dict[str, Any] | None = None,
        request_id: str | None = None,
    ) -> list:
        if request_id is None:
            raise ValueError("Audex CFG requires a request id")
        stage0_params = sampling_params_list[0]
        sampling_params_list[0] = self._inject_audex_cfg_pair_args(
            request_id=request_id,
            prompt=prompt,
            stage0_params=stage0_params,
            explicit_temperature=(
                request.temperature is not None or (request.extra_params or {}).get("temperature") is not None
            ),
        )
        return apply_max_new_tokens(sampling_params_list, request)

    def _inject_audex_cfg_pair_args(
        self, request_id: str, prompt: Any, stage0_params: Any, *, explicit_temperature: bool = False
    ) -> Any:
        """Complete the Audex CFG contract on a CLONE of the stage-0 params.

        The adapter validated ``cfg_scale``; here (where the final request id
        exists) the cond role, pair id, and the length-matched null prompt are
        attached. ``cfg_scale`` absent/1.0 returns a clone value-identical to
        the non-CFG flow (the key is dropped rather than forwarded).

        Returns the cloned params; the input is never mutated (it may be an
        element of the engine's shared ``default_sampling_params_list`` —
        see ``_inject_audex_tta_args``).
        """
        import copy

        stage0_params = copy.deepcopy(stage0_params)
        extra_args = getattr(stage0_params, "extra_args", None)
        if not extra_args or extra_args.get("cfg_scale") is None:
            if extra_args:
                extra_args.pop("cfg_scale", None)
            return stage0_params
        cfg_scale = float(extra_args["cfg_scale"])
        if cfg_scale <= 1.0:
            extra_args.pop("cfg_scale", None)
            return stage0_params

        from vllm_omni.model_executor.models.audex.prompt import build_null_prompt

        cond_prompt = prompt.get("prompt") if isinstance(prompt, dict) else prompt
        if not isinstance(cond_prompt, str) or not cond_prompt:
            raise ValueError("Audex CFG requires the adapter-built text prompt")
        null_prompt = build_null_prompt(cond_prompt, self._get_tokenizer())
        extra_args.update(
            {
                "cfg_scale": cfg_scale,
                "cfg_role": "cond",
                "cfg_pair_id": request_id,
                "cfg_null_prompt": null_prompt,
            }
        )
        # Guided decoding sharpens the distribution; the unguided default
        # temperature (0.1) adds excess sampling noise under CFG. Measured
        # on the en-24 gate corpus at cfg 1.5: temp 0.1 -> CER 7.31%,
        # temp 0.05 -> CER 6.87% (unguided baseline 7.24%). A caller-supplied
        # temperature wins over this tuned default.
        if not explicit_temperature:
            stage0_params.temperature = 0.05
        return stage0_params
