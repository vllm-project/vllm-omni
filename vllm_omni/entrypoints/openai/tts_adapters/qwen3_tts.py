# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Qwen3-TTS serving adapter."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import regex as re
from vllm.inputs import tokens_input
from vllm.logger import init_logger
from vllm.utils.async_utils import make_async

from vllm_omni.entrypoints.openai.tts_adapters import register_tts_adapter
from vllm_omni.entrypoints.openai.tts_adapters.base import (
    DEFAULT_TTS_LANGUAGES,
    ARTTSAdapter,
    IncrementalInputNotReadyError,
    IncrementalTTSInput,
    PreparedRequest,
    TextCommitmentCapabilities,
    conditioning_cache_salt,
)
from vllm_omni.entrypoints.openai.tts_adapters.capabilities import load_precomputed_speakers
from vllm_omni.model_executor.models.qwen3_tts.sampling_policy import (
    SUBTALKER_SAMPLING_PARAMS_KEY,
    validate_subtalker_sampling_params,
)
from vllm_omni.model_executor.models.qwen3_tts.streaming_tokenizer import (
    Qwen3TTSStreamingTokenizer,
    Qwen3TTSStreamingTokenizerSpec,
)
from vllm_omni.model_executor.models.qwen3_tts.text_lead import TEXT_LEAD_KEY, TextLeadError, text_lead_error
from vllm_omni.utils.speaker_cache import validate_qwen3_tts_profile

if TYPE_CHECKING:
    from vllm_omni.entrypoints.openai.protocol.audio import OpenAICreateSpeechRequest

logger = init_logger(__name__)
_REF_AUDIO_CACHE_KEY = "_qwen3_tts_ref_audio_cache_key"

# Talker-stage ``additional_config`` keys that tune the text-scaled budget.
# Each takes a number (applies to every task) or a ``{task_type: number}``
# mapping (tasks left out keep their defaults).
CODEC_BUDGET_FRAMES_PER_TEXT_TOKEN_KEY = "codec_budget_frames_per_text_token"
CODEC_BUDGET_MIN_FRAMES_KEY = "codec_budget_min_frames"
_QWEN3_TTS_TASKS = ("Base", "CustomVoice", "VoiceDesign")


def _make_warmup_ref_audio() -> str:
    """Create a short deterministic WAV data URI for Base warmup."""
    import io

    import pybase64 as base64
    import soundfile as sf

    sample_rate = 24_000
    duration_s = 1.05
    frequency_hz = 440
    amplitude = 0.1

    t = np.arange(int(sample_rate * duration_s), dtype=np.float32) / sample_rate
    waveform = amplitude * np.sin(2 * np.pi * frequency_hz * t)
    waveform = waveform.astype(np.float32, copy=False)

    buffer = io.BytesIO()
    sf.write(buffer, waveform, sample_rate, format="WAV", subtype="FLOAT")

    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:audio/wav;base64,{encoded}"


@dataclass(frozen=True)
class Qwen3TTSCodecBudget:
    """Text-scaled ceiling ``max(min_frames, ceil(frames_per_text_token * n))``.

    ``frames_per_text_token == 0`` disables the ceiling and keeps the
    configured stage ``max_tokens``.
    """

    frames_per_text_token: float
    min_frames: int

    @property
    def enabled(self) -> bool:
        return self.frames_per_text_token > 0

    def frames_for(self, text_tokens: int) -> int:
        return max(self.min_frames, math.ceil(self.frames_per_text_token * text_tokens))


# Defaults in 12.5 Hz codec frames per input text token (model tokenizer).
# On uncapped 1.7B generations (Seed-TTS EN/ZH, ZH hard cases and long
# paragraphs for Base and all nine CustomVoice speakers; VoiceDesign with
# slow-speech instructions), every EOS-terminated output that ASR confirms
# as valid stays at least 1.57x (Base), 1.61x (CustomVoice) and 2.3x
# (VoiceDesign) below these bounds. Built-in and designed voices need more
# room than Base: non-native speakers, repeated-word text that the tokenizer
# compresses, and slow-speech instructions reach 15-25 frames per token,
# while cloned references stay below 14.
DEFAULT_CODEC_BUDGETS: Mapping[str, Qwen3TTSCodecBudget] = {
    "Base": Qwen3TTSCodecBudget(frames_per_text_token=12.0, min_frames=192),
    "CustomVoice": Qwen3TTSCodecBudget(frames_per_text_token=40.0, min_frames=400),
    "VoiceDesign": Qwen3TTSCodecBudget(frames_per_text_token=40.0, min_frames=400),
}


def _budget_value(config: Mapping[str, Any], key: str, task_type: str, default: float) -> object:
    value = config.get(key, default)
    if isinstance(value, Mapping):
        unknown = set(value) - set(_QWEN3_TTS_TASKS)
        if unknown:
            raise ValueError(f"{key} has unknown Qwen3-TTS task types {sorted(unknown)}; use {list(_QWEN3_TTS_TASKS)}")
        return value.get(task_type, default)
    return value


def load_codec_budgets(config: Mapping[str, Any] | None) -> dict[str, Qwen3TTSCodecBudget]:
    """Resolve per-task budgets from the Talker stage ``additional_config``."""
    budgets: dict[str, Qwen3TTSCodecBudget] = {}
    for task_type, default in DEFAULT_CODEC_BUDGETS.items():
        if not config:
            budgets[task_type] = default
            continue
        rate = _budget_value(config, CODEC_BUDGET_FRAMES_PER_TEXT_TOKEN_KEY, task_type, default.frames_per_text_token)
        floor = _budget_value(config, CODEC_BUDGET_MIN_FRAMES_KEY, task_type, default.min_frames)
        try:
            rate_value = float(rate)  # type: ignore[arg-type]
            floor_float = float(floor)  # type: ignore[arg-type]
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid Qwen3-TTS {task_type} codec budget config: "
                f"{CODEC_BUDGET_FRAMES_PER_TEXT_TOKEN_KEY}={rate!r}, {CODEC_BUDGET_MIN_FRAMES_KEY}={floor!r}"
            ) from exc
        if isinstance(rate, bool) or not math.isfinite(rate_value) or rate_value < 0:
            raise ValueError(f"{CODEC_BUDGET_FRAMES_PER_TEXT_TOKEN_KEY} must be >= 0 (0 disables), got {rate!r}")
        if isinstance(floor, bool) or not floor_float.is_integer() or floor_float < 1:
            raise ValueError(f"{CODEC_BUDGET_MIN_FRAMES_KEY} must be a positive integer, got {floor!r}")
        budgets[task_type] = Qwen3TTSCodecBudget(frames_per_text_token=rate_value, min_frames=int(floor_float))
    return budgets


def _first_value(value: object) -> object:
    """Unwrap the list-wrapped ``additional_information`` value convention."""
    if isinstance(value, (list, tuple)):
        return value[0] if value else None
    return value


def _stage_additional_config(stage: Any) -> Mapping[str, Any] | None:
    """Return the Talker stage ``additional_config`` from typed or legacy stage configs."""
    for owner in (getattr(stage, "runtime_config", None), getattr(stage, "engine_args", None)):
        config = getattr(owner, "additional_config", None)
        if isinstance(config, Mapping):
            return config
    return None


def _ref_audio_wire_waveform(waveform: np.ndarray) -> dict[str, Any]:
    """Encode a float32 waveform as raw bytes for the engine request.

    A Python float list costs one msgpack value and one decoded object per
    sample; ``Qwen3TTSPromptEmbedsBuilder.normalize_ref_audio`` reads this
    ``__ndarray__`` form directly.
    """
    wav = np.ascontiguousarray(waveform, dtype=np.float32).reshape(-1)
    return {"__ndarray__": True, "data": wav.tobytes(), "dtype": "float32", "shape": [int(wav.size)]}


@dataclass
class _InitialTextEncoding:
    text: str
    final: bool
    encoder: Qwen3TTSStreamingTokenizer
    token_ids: list[int]


class _Qwen3TTSIncrementalInput:
    """Exact online tokenization for one interleaved model request."""

    def __init__(
        self,
        adapter: "Qwen3TTSAdapter",
        request: "OpenAICreateSpeechRequest",
        spec: Qwen3TTSStreamingTokenizerSpec,
    ) -> None:
        self.adapter = adapter
        self.request = request
        self._encoder = spec.create_stream()
        self._candidate: _InitialTextEncoding | None = None
        self._built = False

    def _encode_initial_text(self, text: str, *, final: bool) -> _InitialTextEncoding:
        if self._built:
            raise RuntimeError("Incremental input has already been built")
        if not isinstance(text, str) or type(final) is not bool:
            raise TypeError("Incremental input requires string text and boolean final")
        if self.request.non_streaming_mode is True:
            raise ValueError("Incremental text input requires interleaved prompt construction")
        if not text.strip():
            if final:
                raise ValueError("Initial text input cannot be empty or whitespace-only at EOF")
            raise IncrementalInputNotReadyError("Initial text has no stable Qwen3-TTS body token yet")

        previous = self._candidate
        if previous is not None and text.startswith(previous.text):
            encoder = previous.encoder.copy()
            tokens = previous.token_ids + encoder.feed(text[len(previous.text) :], final=final)
        else:
            encoder = self._encoder.copy()
            tokens = encoder.feed("<|im_start|>assistant\n" + text, final=final)
        self._candidate = _InitialTextEncoding(text, final, encoder, tokens)
        return self._candidate

    async def build(self, text: str, *, final: bool) -> PreparedRequest:
        encoding = await make_async(
            self._encode_initial_text, executor=getattr(self.adapter.ctx.server, "_tts_executor", None)
        )(text, final=final)
        header_len = len(self._encoder.spec.header_ids)
        if len(encoding.token_ids) <= header_len:
            if final:
                raise ValueError("Initial text has no Qwen3-TTS body token at EOF")
            raise IncrementalInputNotReadyError("Initial text has no stable Qwen3-TTS body token yet")

        from vllm_omni.model_executor.models.qwen3_tts.prompt_embeds_builder import PRECOMPUTED_TEXT_IDS_KEY

        tokens = encoding.token_ids[header_len:]
        params = self.adapter._build_tts_params(self.request)
        params["text"] = [text]  # Interleaved prefill has one text row, regardless of the unreleased suffix.
        params["non_streaming_mode"] = [False]
        params["input_stream"] = {"token_ids": tokens, "final": final}
        prompt_len = await self.adapter._estimate_prompt_len_async(params)
        max_model_len = self.adapter._talker_max_model_len()
        if max_model_len is not None and prompt_len >= max_model_len:
            raise ValueError(f"the prompt is {prompt_len} rows; the model's limit is {max(max_model_len - 1, 0)}")
        params[PRECOMPUTED_TEXT_IDS_KEY] = [encoding.token_ids + self._encoder.spec.footer_ids]
        prompt = tokens_input(prompt_token_ids=[1] * prompt_len)
        prompt["additional_information"] = params
        self._encoder = encoding.encoder
        self._candidate = None
        self._built = True
        return PreparedRequest(prompt=prompt, tts_params=params, model_type="CustomVoice")

    async def append(self, request_id: str, text: str, *, final: bool) -> None:
        if not self._built:
            raise RuntimeError("Incremental input must be built before appending text")
        tokens = await make_async(self._encoder.feed, executor=getattr(self.adapter.ctx.server, "_tts_executor", None))(
            text, final=final
        )
        if tokens or final:
            assert self.adapter.ctx.engine_client is not None
            await self.adapter.ctx.engine_client.append_text(request_id, tokens, final=final)


@register_tts_adapter
class Qwen3TTSAdapter(ARTTSAdapter):
    """Adapter for Qwen3-TTS (AR ``engine_client`` backend)."""

    supports_incremental_input = True
    # Length limits return the generated audio with a truncation signal.
    reports_length_truncation = True
    sequential_full_payload = True
    stage_keys = frozenset({"qwen3_tts"})
    name = "qwen3_tts"
    text_commitment = TextCommitmentCapabilities(
        profile="zh_en_special_v1",
        languages=frozenset({"Chinese", "English"}),
        independent_segments=True,
        preserves_cross_segment_context=False,
        streaming_audio=True,
        word_timestamps=True,
        retry_failed_segments=False,
    )
    supported_output_sample_rates = frozenset({8000, 24000})

    def __init__(self, ctx) -> None:
        super().__init__(ctx)
        self._streaming_tokenizer_spec: Qwen3TTSStreamingTokenizerSpec | None = None
        self._estimate_prompt_len_async = make_async(
            self._estimate_prompt_len, executor=getattr(ctx.server, "_tts_executor", None)
        )
        self.codec_budgets = load_codec_budgets(_stage_additional_config(getattr(ctx.server, "_tts_stage", None)))
        logger.info(
            "Qwen3-TTS default codec budgets (frames): %s",
            ", ".join(
                f"{task}=max({b.min_frames}, {b.frames_per_text_token:g} * text_tokens)" if b.enabled else f"{task}=off"
                for task, b in self.codec_budgets.items()
            ),
        )

    def _estimate_ref_code_len(self, ref_audio: object) -> int | None:
        codec_frame_rate = self.capabilities.codec_frame_rate
        if codec_frame_rate is None:
            return None
        try:
            item = ref_audio
            while isinstance(item, list) and item:
                if len(item) == 2 and isinstance(item[1], (int, float)):
                    break
                item = item[0]
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                return None
            wav, sr = item
            sr = int(sr)
            n_samples = len(wav) if hasattr(wav, "__len__") else wav.shape[-1]
            if sr <= 0 or n_samples <= 0:
                return None
            return math.ceil(n_samples / sr * codec_frame_rate)
        except Exception:
            return None

    def _get_model_variant(self) -> str | None:
        """Return the task supported by the loaded Qwen3-TTS checkpoint.

        Checkpoint metadata is authoritative. Metadata-less re-exports may be
        served from dated snapshot directories, so only when metadata is
        absent or unrecognized do we inspect path components from the leaf
        upwards. A marker must end a component to avoid inferring ``Base`` from
        names such as ``base_models`` or ``database``.
        """
        model_config = self.ctx.server.engine_client.model_config
        hf_config = getattr(model_config, "hf_config", None)
        configured_variant = getattr(hf_config, "tts_model_type", None)
        variants = {
            "customvoice": "CustomVoice",
            "voicedesign": "VoiceDesign",
            "base": "Base",
        }

        if isinstance(configured_variant, str):
            normalized = re.sub(r"[^a-z]", "", configured_variant.lower())
            if (variant := variants.get(normalized)) is not None:
                return variant

        model_path = getattr(model_config, "model", None)
        if not isinstance(model_path, str):
            return None
        for component in reversed(re.split(r"[\\/]+", model_path.rstrip("/\\"))):
            match = re.search(r"(?:^|[-_.])(custom[-_.]?voice|voice[-_.]?design|base)$", component.lower())
            if match is not None:
                return variants[re.sub(r"[-_.]", "", match.group(1))]
        return None

    async def warmup(self) -> None:
        """Run one short request for the loaded checkpoint's serving path."""
        from vllm_omni.entrypoints.openai.protocol.audio import OpenAICreateSpeechRequest

        server = self.ctx.server
        variant = self._get_model_variant()
        if variant is None:
            logger.info("Skipping Qwen3-TTS warmup because the model variant is unknown")
            return

        async def generate(
            request_id: str,
            *,
            task_type: str,
            ref_audio: str | None = None,
            ref_text: str | None = None,
            speaker_embedding: list[float] | None = None,
            instructions: str | None = None,
        ) -> None:
            request = OpenAICreateSpeechRequest(
                input="Warmup.",
                model=server.model_name,
                response_format="wav",
                stream=False,
                max_new_tokens=2,
                task_type=task_type,
                ref_audio=ref_audio,
                ref_text=ref_text,
                speaker_embedding=speaker_embedding,
                instructions=instructions,
            )
            await server._generate_audio_bytes(request, request_id=request_id)

        logger.info("Running Qwen3-TTS %s warmup request", variant)
        if variant == "Base":
            ref_audio = _make_warmup_ref_audio()
            await generate(
                "qwen3-tts-warmup-ref-audio",
                task_type="Base",
                ref_audio=ref_audio,
                ref_text="Warmup reference.",
            )
            speaker_embedding_dim = self._get_warmup_speaker_embedding_dim()
            if speaker_embedding_dim is None:
                logger.info(
                    "Skipping Qwen3-TTS Base speaker-embedding warmup because talker hidden size is unavailable"
                )
            else:
                speaker_embedding = np.random.default_rng(42).normal(size=speaker_embedding_dim)
                await generate(
                    "qwen3-tts-warmup-speaker-embedding",
                    task_type="Base",
                    speaker_embedding=speaker_embedding.tolist(),
                )
        elif variant == "CustomVoice":
            if self.capabilities.default_speaker is None:
                logger.info("Skipping Qwen3-TTS CustomVoice warmup because no default speaker is available")
                return
            await generate("qwen3-tts-warmup-custom-voice", task_type="CustomVoice")
        elif variant == "VoiceDesign":
            await generate(
                "qwen3-tts-warmup-voice-design",
                task_type="VoiceDesign",
                instructions="Speak clearly in a calm, natural voice.",
            )
        logger.info("Qwen3-TTS %s warmup complete", variant)

    def validate(self, request: "OpenAICreateSpeechRequest") -> str | None:
        """Validate Qwen TTS request parameters. Returns error message or None."""
        # Infer Base task when ref_audio or ref_text is provided without explicit task_type.
        server = self.ctx.server
        if request.task_type is None and (request.ref_audio is not None or request.ref_text is not None):
            request.task_type = "Base"

        # Normalize voice to lowercase for case-insensitive matching
        if request.voice is not None:
            request.voice = request.voice.lower()
            stored_voice = (
                request.voice in server.uploaded_speakers or request.voice in self.capabilities.precomputed_speakers
            )
            # _build_tts_params dispatches stored voices as Base. Normalize to
            # that effective task before model-variant validation so the
            # admission gate and builder cannot disagree.
            if stored_voice:
                request.task_type = "Base"
        task_type = request.task_type or "CustomVoice"

        model_variant = self._get_model_variant()
        if model_variant is not None and task_type != model_variant:
            return (
                f"Qwen3-TTS {model_variant} checkpoint does not support task_type='{task_type}'. "
                f"Use task_type='{model_variant}' or load the matching {task_type} checkpoint."
            )

        # Validate input is not empty
        if not request.input or not request.input.strip():
            return "Input text cannot be empty"

        extras = request.extra_params or {}
        if SUBTALKER_SAMPLING_PARAMS_KEY in extras:
            try:
                validate_subtalker_sampling_params(extras[SUBTALKER_SAMPLING_PARAMS_KEY])
            except ValueError as exc:
                return str(exc)

        # Validate language (case-insensitive; normalized to the title-cased config form)
        if request.language is not None:
            request.language = request.language.title()
            if request.language not in self.capabilities.supported_languages:
                return (
                    f"Invalid language '{request.language}'. Supported: "
                    f"{', '.join(sorted(self.capabilities.supported_languages))}"
                )

        # Validate speaker for CustomVoice task
        if task_type == "CustomVoice":
            available_speakers = server._get_available_speakers()
            if not available_speakers:
                return (
                    "This model does not support CustomVoice task (no speakers configured). "
                    "Use task_type='Base' with ref_audio/ref_text for voice cloning, "
                    "or use a CustomVoice model."
                )
            if request.voice is not None and request.voice not in available_speakers:
                return f"Invalid voice '{request.voice}'. Supported: {', '.join(sorted(available_speakers))}"
            if request.voice is None and self.capabilities.default_speaker is None:
                return (
                    "CustomVoice requires a 'voice' parameter when no default speaker "
                    "is configured. Supported: " + ", ".join(sorted(available_speakers))
                )

        # Validate speaker_embedding constraints
        if request.speaker_embedding is not None:
            if task_type != "Base":
                return "'speaker_embedding' is only valid for Base task"
            if not request.speaker_embedding:
                return "'speaker_embedding' must be a non-empty list of floats"
            # speaker_embedding implies x_vector_only_mode — set it before
            # Base task validation so callers don't need to pass it explicitly.
            request.x_vector_only_mode = True
            emb_len = len(request.speaker_embedding)
            dim_err = self.validate_tts_embedding_dim(emb_len)
            if dim_err is not None:
                return dim_err
        # Validate Base task requirements
        if task_type == "Base":
            if request.voice is None:
                # 1. Ensure a voice source is provided
                if request.ref_audio is None and getattr(request, "speaker_embedding", None) is None:
                    return "Base task requires 'ref_audio' or 'speaker_embedding' for voice cloning"
                # 2. Validate ref_audio format if it exists (using the helper from main)
                if request.ref_audio is not None:
                    fmt_err = server._validate_ref_audio_format(request.ref_audio)
                    if fmt_err:
                        return fmt_err
                # 3. Validate text requirements based on the mode
                if not getattr(request, "x_vector_only_mode", False):
                    if not request.ref_text or not request.ref_text.strip():
                        return (
                            "Base task requires non-empty 'ref_text' (transcript of "
                            "the reference audio) unless 'x_vector_only_mode' is enabled"
                        )
            else:
                voice_lower = request.voice.lower()
                if voice_lower in server.uploaded_speakers:
                    # Check if data file exists for uploaded speaker
                    speaker_info = server.uploaded_speakers[voice_lower]
                    file_path = Path(speaker_info["file_path"])
                    if not file_path.exists():
                        return f"Data file for uploaded speaker '{request.voice}' not found on disk"
                elif voice_lower in self.capabilities.precomputed_speakers:
                    profile = self.capabilities.precomputed_speakers[voice_lower]
                    mode = str(profile.get("mode") or "xvec").lower()
                    ref_text = request.ref_text or profile.get("ref_text")
                    if mode == "icl" and (not isinstance(ref_text, str) or not ref_text.strip()):
                        return (
                            f"Precomputed voice '{request.voice}' uses ICL mode but has no ref_text in "
                            "the request or custom voice manifest"
                        )
                else:
                    # need ref_audio for built-in speaker
                    if request.ref_audio is None:
                        return (
                            f"Base task with built-in speaker '{request.voice}' requires 'ref_audio' for voice cloning"
                        )
                    fmt_err = server._validate_ref_audio_format(request.ref_audio)
                    if fmt_err:
                        return fmt_err
                    if not getattr(request, "x_vector_only_mode", False) and (
                        not request.ref_text or not request.ref_text.strip()
                    ):
                        return (
                            "Base task requires non-empty 'ref_text' (transcript of "
                            "the reference audio) unless 'x_vector_only_mode' is enabled"
                        )

        # Validate cross-parameter dependencies
        if task_type != "Base":
            if request.ref_text is not None:
                return "'ref_text' is only valid for Base task"
            if request.x_vector_only_mode is not None:
                return "'x_vector_only_mode' is only valid for Base task"

        # Validate VoiceDesign task requirements
        if task_type == "VoiceDesign" and not request.instructions:
            return "VoiceDesign task requires 'instructions' to describe the voice"

        # Validate instructions length (using cached value from initialization)
        if request.instructions and len(request.instructions) > server._max_instructions_length:
            return f"Instructions too long (max {server._max_instructions_length} characters)"

        lead_err = self._validate_text_lead(request, task_type)
        if lead_err is not None:
            return lead_err

        # Validate max_new_tokens range
        return self._validate_max_new_tokens(request)

    @staticmethod
    def _validate_text_lead(request: "OpenAICreateSpeechRequest", task_type: str) -> str | None:
        """A text lead lays out the streaming CustomVoice prompt only; the prompt length estimate in ``build``
        bounds it by the text, off the event loop."""
        info: dict[str, Any] = {TEXT_LEAD_KEY: [getattr(request, "text_lead", None)]}
        if request.non_streaming_mode is not None:
            info["non_streaming_mode"] = [request.non_streaming_mode]
        return text_lead_error(info, task_type=task_type)

    def _build_tts_params(self, request: "OpenAICreateSpeechRequest") -> dict[str, Any]:
        """Build TTS parameters from request.

        Processes each parameter if present, skips if not.
        Values are wrapped in lists as required by the model.
        """
        server = self.ctx.server

        params: dict[str, Any] = {}

        # Text content (always required)
        params["text"] = [request.input]

        # Task type
        if request.task_type is not None:
            params["task_type"] = [request.task_type]
        else:
            params["task_type"] = ["CustomVoice"]

        # Language
        if request.language is not None:
            params["language"] = [request.language]
        else:
            params["language"] = ["Auto"]

        # Speaker (voice)
        if request.voice is not None:
            voice_lower = request.voice.lower()
            precomputed_speakers = self.capabilities.precomputed_speakers
            params["speaker"] = [request.voice]
            params["voice_created_at"] = [server._voice_created_at(voice_lower)]

            # Uploaded voices use task_type="Base" (CustomVoice requires built-in spk_id).
            # If ref_text was provided at upload time, use in-context cloning; otherwise x_vector only.
            if voice_lower in server.uploaded_speakers and request.ref_audio is None:
                speaker_info = server.uploaded_speakers[voice_lower]

                # Check if this voice was uploaded with a pre-computed embedding.
                # Populate request.speaker_embedding so the existing code path
                # (below) handles voice_clone_prompt and x_vector_only_mode.
                embedding = server._get_uploaded_speaker_embedding(request.voice)
                if embedding is not None:
                    request.speaker_embedding = embedding
                    params["speaker"] = [voice_lower]
                    params["task_type"] = ["Base"]
                    logger.info("Auto-set speaker_embedding for uploaded voice: %s", request.voice)
                else:
                    audio_data = server._get_uploaded_audio_data(request.voice)
                    if not audio_data:
                        raise ValueError(f"Audio file for uploaded voice '{request.voice}' is missing or corrupted")
                    stored_ref_text = speaker_info.get("ref_text")
                    params["speaker"] = [voice_lower]
                    params["ref_audio"] = [audio_data]
                    params["task_type"] = ["Base"]
                    if stored_ref_text:
                        params["ref_text"] = [stored_ref_text]
                        params["x_vector_only_mode"] = [False]
                    else:
                        params["x_vector_only_mode"] = [True]
                    logger.info(
                        "Auto-set ref_audio for uploaded voice: %s (icl=%s)", request.voice, bool(stored_ref_text)
                    )
            elif voice_lower in precomputed_speakers and request.ref_audio is None:
                profile = precomputed_speakers[voice_lower]
                mode = str(profile.get("mode") or "xvec").lower()
                params["speaker"] = [voice_lower]
                params["task_type"] = ["Base"]
                params["x_vector_only_mode"] = [mode != "icl"]
                ref_text = request.ref_text or profile.get("ref_text")
                if isinstance(ref_text, str) and ref_text.strip():
                    params["ref_text"] = [ref_text]
                ref_code_length = profile.get("ref_code_length")
                if mode == "icl" and ref_code_length:
                    params["ref_code_length"] = [int(ref_code_length)]
                logger.info("Using precomputed Qwen3-TTS custom voice profile: %s (mode=%s)", voice_lower, mode)

        elif params["task_type"][0] == "CustomVoice":
            if self.capabilities.default_speaker is not None:
                params["speaker"] = [self.capabilities.default_speaker]
            else:
                available = sorted(self.capabilities.supported_speakers) if self.capabilities.supported_speakers else []
                logger.warning(
                    "CustomVoice task requires a speaker but no default speaker is "
                    "configured in the model's spk_id config. Available speakers: %s. "
                    "Request will fail downstream with error from model.",
                    ", ".join(available) if available else "none",
                )
                params["speaker"] = None

        # Instructions for style/emotion control
        if request.instructions is not None:
            params["instruct"] = [request.instructions]
        else:
            params["instruct"] = [""]

        # Voice clone: ref_audio resolved in create_speech(), not here.
        if request.ref_text is not None:
            params["ref_text"] = [request.ref_text]
        if request.speaker_embedding is not None:
            # Store as plain float list (not tensor) so it survives msgspec
            # serialization through the EngineCore IPC boundary.  The talker's
            # _build_prompt_embeds converts it back to a tensor on the GPU.
            params["voice_clone_prompt"] = [
                {
                    "ref_spk_embedding": list(request.speaker_embedding),
                }
            ]
            # speaker_embedding implies x_vector_only_mode
            params["x_vector_only_mode"] = [True]
        elif request.x_vector_only_mode is not None:
            params["x_vector_only_mode"] = [request.x_vector_only_mode]

        # Generation parameters
        if request.max_new_tokens is not None:
            params["max_new_tokens"] = [request.max_new_tokens]
        else:
            params["max_new_tokens"] = [2048]

        if request.initial_codec_chunk_frames is not None:
            params["initial_codec_chunk_frames"] = [request.initial_codec_chunk_frames]

        if request.non_streaming_mode is not None:
            params["non_streaming_mode"] = [request.non_streaming_mode]
        # Preserve the legacy VoiceDesign fallback when the request omits an
        # explicit override. CustomVoice and Base rely on model defaults
        # (True and False respectively).
        elif params["task_type"][0] == "VoiceDesign":
            params["non_streaming_mode"] = [True]

        # Batch items and other request forms have no text_lead field.
        text_lead = getattr(request, "text_lead", None)
        if text_lead:
            params[TEXT_LEAD_KEY] = [text_lead]

        # Do not set ``full_utterance_decode`` here. That flag is an explicit
        # Code2Wav emit opt-in (offline / advanced callers via
        # additional_information) and must stay independent of prompt-mode
        # ``non_streaming_mode`` (#4198 / #6898). Online serving keeps the
        # default windowed async-chunk path (incl. #5202 incremental decode).

        return params

    def _load_text_tokenizer(self) -> None:
        server = self.ctx.server
        if server._tts_tokenizer is not None:
            return
        import transformers
        from transformers import AutoTokenizer

        # Same construction as the engine's text tokenizer
        # (Qwen3TTSPromptEmbedsBuilder.get_text_tokenizer), so the ids computed
        # here can be handed to the engine.
        kwargs: dict[str, Any] = dict(trust_remote_code=True, use_fast=True, padding_side="left")
        if transformers.__version__ < "5":
            kwargs["fix_mistral_regex"] = True
        assert self.ctx.engine_client is not None
        model_name = self.ctx.engine_client.model_config.model
        server._tts_tokenizer = AutoTokenizer.from_pretrained(model_name, **kwargs)

    def _talker_max_model_len(self) -> int | None:
        """Return the deployed Talker's configured ``max_model_len`` when available."""
        stage = getattr(self.ctx.server, "_tts_stage", None)
        engine_client = self.ctx.engine_client or getattr(self.ctx.server, "engine_client", None)
        for config in (
            getattr(stage, "model_config", None),
            getattr(engine_client, "model_config", None),
        ):
            limit = getattr(config, "max_model_len", None)
            if isinstance(limit, int) and not isinstance(limit, bool):
                return limit
        return None

    def _estimate_prompt_len(self, tts_params: dict[str, Any]) -> int:
        """Estimate prompt length so the placeholder matches model-side embeddings."""
        try:
            from vllm_omni.model_executor.models.qwen3_tts.prompt_embeds_builder import (
                PRECOMPUTED_TEXT_IDS_KEY,
                Qwen3TTSPromptEmbedsBuilder,
                build_assistant_text,
            )

            server = self.ctx.server
            engine_client = self.ctx.engine_client
            if engine_client is None or engine_client.model_config is None:
                raise RuntimeError("Qwen3-TTS model configuration is unavailable")
            self._load_text_tokenizer()
            hf_config = engine_client.model_config.hf_config
            talker_config = hf_config.talker_config
            task_type = (tts_params.get("task_type") or ["CustomVoice"])[0]
            text = (tts_params.get("text") or [""])[0]
            assistant_text = build_assistant_text(text) if isinstance(text, str) else None
            assistant_ids: list[list[int]] = []

            def tokenize_prompt(t: str) -> list[int]:
                ids = server._tts_tokenizer(t, padding=False)["input_ids"]
                if t == assistant_text:
                    assistant_ids.append(ids)
                return ids

            prompt_len = Qwen3TTSPromptEmbedsBuilder.estimate_prompt_len_from_additional_information(
                additional_information=tts_params,
                task_type=task_type,
                tokenize_prompt=tokenize_prompt,
                codec_language_id=getattr(talker_config, "codec_language_id", None),
                spk_is_dialect=getattr(talker_config, "spk_is_dialect", None),
                estimate_ref_code_len=self._estimate_ref_code_len,
            )
            if assistant_ids:
                # Spares the engine tokenizing the same text on its step thread.
                tts_params[PRECOMPUTED_TEXT_IDS_KEY] = [assistant_ids[0]]
            return prompt_len
        except TextLeadError:
            raise  # a client error (a 400), not a reason for the fallback length
        except Exception as e:
            if tts_params.get(TEXT_LEAD_KEY):
                # The fallback length fits no lead layout, and the lead went unchecked. The request itself
                # may be valid, so this is a server error (a 500), not a TextLeadError.
                raise RuntimeError(f"'text_lead' needs the prompt length estimate, which failed: {e}") from e
            logger.warning("Failed to estimate TTS prompt length, using fallback 2048: %s", e)
            return 2048

    async def create_incremental_input(self, request: "OpenAICreateSpeechRequest") -> IncrementalTTSInput:
        # Incremental input always lays out the streaming prompt (build() refuses an explicit true).
        # Record that on the request, so its validation sees the mode a text lead applies to.
        if request.non_streaming_mode is None:
            request.non_streaming_mode = False

        def create() -> _Qwen3TTSIncrementalInput:
            self._load_text_tokenizer()
            if self._streaming_tokenizer_spec is None:
                self._streaming_tokenizer_spec = Qwen3TTSStreamingTokenizerSpec(
                    self.ctx.server._tts_tokenizer.backend_tokenizer
                )
            return _Qwen3TTSIncrementalInput(self, request, self._streaming_tokenizer_spec)

        return await make_async(create, executor=getattr(self.ctx.server, "_tts_executor", None))()

    async def build(
        self, request: "OpenAICreateSpeechRequest", sampling_params_list: list, has_inline_ref_audio: bool
    ) -> PreparedRequest:
        """Build prompt + tts_params for Qwen3-TTS."""
        server = self.ctx.server
        # Inline Base cloning derives its voice from ref_audio, not the
        # OpenAI-compatible voice label.
        if has_inline_ref_audio and request.task_type == "Base" and request.voice is not None:
            logger.info(
                "Ignoring voice=%r for Qwen3-TTS Base request because inline ref_audio takes precedence",
                request.voice,
            )
            request = request.model_copy(update={"voice": None})
        tts_params = self._build_tts_params(request)
        # Resolve ref_audio (explicit or auto-set for uploaded voices) to the
        # decoded waveform so the model doesn't re-decode base64.
        ref_audio_source = request.ref_audio
        if ref_audio_source is None and isinstance(tts_params.get("ref_audio"), list):
            # Uploaded voice: ref_audio was auto-set as [base64_data_url]
            ref_audio_source = tts_params["ref_audio"][0]
        if ref_audio_source is not None and isinstance(ref_audio_source, str):
            waveform, sr, cache_key = await server._resolve_ref_audio_array(ref_audio_source)
            tts_params["ref_audio_cache_key"] = cache_key
            artifact_key = server._get_resolved_ref_audio_artifact_key(cache_key)
            if artifact_key:
                tts_params[_REF_AUDIO_CACHE_KEY] = [artifact_key]
            ref_code_length = self._estimate_ref_code_len([waveform, sr])
            if ref_code_length is not None:
                tts_params["ref_code_length"] = [int(ref_code_length)]
            # Always ship the waveform. The engine's per-ref-audio artifact
            # cache is a bounded LRU per replica that evicts on its own, so
            # this process cannot know whether the artifact is still resident.
            # The artifact key lets a cache hit skip ref_code / speaker
            # encoding; a miss recomputes from this payload instead of failing.
            tts_params["ref_audio"] = [[_ref_audio_wire_waveform(waveform), sr]]

        ph_len = await self._estimate_prompt_len_async(tts_params)
        prompt = tokens_input(prompt_token_ids=[1] * ph_len)
        prompt["additional_information"] = tts_params
        prompt["cache_salt"] = conditioning_cache_salt(request, tts_params)
        return PreparedRequest(
            prompt=prompt,
            tts_params=tts_params,
            model_type=tts_params.get("task_type", ["unknown"])[0],
        )

    def _get_expected_speaker_embedding_dim(self) -> int:
        """Return the loaded Qwen3-TTS speaker embedding dim, if known.

        The user-provided speaker embedding is concatenated directly with
        talker codec embeddings, so the real compatibility requirement is the
        talker hidden size.
        """
        hf_config = self.ctx.server.engine_client.model_config.hf_config
        talker_config = hf_config.talker_config
        return int(talker_config.hidden_size)

    def _get_warmup_speaker_embedding_dim(self) -> int | None:
        """Return the Talker hidden size for warmup, or None when unavailable."""
        try:
            config = self.ctx.server.engine_client.model_config.hf_config.talker_config
            if isinstance(config, dict):
                hidden_size = config.get("hidden_size")
            else:
                hidden_size = getattr(config, "hidden_size", None)
            if hidden_size is None:
                logger.warning("Could not determine Qwen3-TTS talker hidden size; skipping speaker-embedding warmup")
                return None
            return int(hidden_size)
        except Exception as exc:
            logger.warning("Could not read Qwen3-TTS talker hidden size: %s", exc)
            return None

    def _load_precomputed_speakers(self) -> dict[str, dict]:
        return load_precomputed_speakers(
            self.ctx.server.engine_client,
            expected_model_type=self.name,
            validate_profile=lambda profile, tensors: validate_qwen3_tts_profile(
                profile,
                tensors,
                expected_embedding_dim=self._get_expected_speaker_embedding_dim(),
            ),
        )

    def _load_supported_languages(self) -> frozenset[str]:
        try:
            config = self.ctx.server.engine_client.model_config.hf_config.talker_config

            if isinstance(config, dict):
                codec_language_id = config.get("codec_language_id")
            else:
                codec_language_id = getattr(config, "codec_language_id", None)

            if codec_language_id and isinstance(codec_language_id, Mapping):
                return frozenset(str(language).title() for language in codec_language_id) | {"Auto"}

            logger.warning("No codec_language_id found in talker_config; falling back to default languages")
        except Exception as exc:
            logger.warning("Could not load languages from model config: %s", exc)
        return DEFAULT_TTS_LANGUAGES

    def validate_tts_embedding_dim(self, emb_dim: int) -> str | None:
        expected_dim = self._get_expected_speaker_embedding_dim()
        if emb_dim != expected_dim:
            return f"speaker_embedding has {emb_dim} dimensions; expected {expected_dim} for the loaded Qwen3-TTS model"
        return None

    def apply_sampling_overrides(
        self,
        sampling_params_list: list,
        request: "OpenAICreateSpeechRequest",
        prompt: dict[str, Any] | None = None,
        request_id: str | None = None,
    ) -> list:
        """Apply a text-scaled safety ceiling to codec generation.

        Qwen3-TTS can rarely enter a repetitive state in which codec EOS is no
        longer reachable through top-k sampling. A fixed 4096-frame ceiling
        turns that into several minutes of unusable audio. Bound the default
        budget of every task by text length (``self.codec_budgets``, tunable
        per task through the Talker stage ``additional_config``), while
        preserving an explicit caller ``max_new_tokens`` override.
        """
        import copy

        del request_id
        server = self.ctx.server
        # Only scalar fields on stage 0 are changed below. Shallow-copy each
        # stage so the shared defaults stay immutable without deep-copying the
        # complete sampling configuration on every request.
        sampling_params_list = [copy.copy(params) for params in sampling_params_list]
        configured_cap = getattr(sampling_params_list[0], "max_tokens", None)
        additional_information = prompt.get("additional_information") if isinstance(prompt, dict) else None
        if not isinstance(additional_information, dict):
            additional_information = None
        # The built prompt carries the effective task (stored voices dispatch
        # as Base); fall back to the request for prompt-less callers.
        task_type = _first_value((additional_information or {}).get("task_type")) or request.task_type or "CustomVoice"
        budget = self.codec_budgets.get(str(task_type))
        text_tokens = None
        dynamic_cap = None
        effective_cap: int | None

        if request.max_new_tokens is not None:
            # An explicit request budget opts out of the automatic ceiling.
            effective_cap = int(request.max_new_tokens)
        elif additional_information is not None and "input_stream" in additional_information:
            effective_cap = int(configured_cap) if configured_cap is not None else None
        elif budget is not None and budget.enabled:
            counted_text_tokens = server._count_usage_text_tokens(request.input)
            if counted_text_tokens > 0:
                text_tokens = counted_text_tokens
                dynamic_cap = budget.frames_for(text_tokens)
                effective_cap = min(dynamic_cap, int(configured_cap)) if configured_cap is not None else dynamic_cap
            else:
                # Token counting is best-effort. If the tokenizer is missing or
                # rejects the input, preserve the configured budget instead of
                # truncating an otherwise valid request at the minimum ceiling.
                effective_cap = int(configured_cap) if configured_cap is not None else None
        else:
            effective_cap = int(configured_cap) if configured_cap is not None else None

        if effective_cap is not None:
            effective_cap = max(1, effective_cap)
            sampling_params_list[0].max_tokens = effective_cap
            sampling_params_list[0].min_tokens = min(
                int(getattr(sampling_params_list[0], "min_tokens", 0) or 0),
                effective_cap,
            )

        # Propagate the deploy/YAML stage seed to residual MTP sampling. The
        # generic serving layer applies an explicit request.seed afterwards,
        # so the request value still has higher precedence.
        stage0_params = sampling_params_list[0]
        default_seed = getattr(stage0_params, "seed", None)
        if default_seed is not None:
            if stage0_params.extra_args is None:
                stage0_params.extra_args = {}
            stage0_params.extra_args.setdefault("tts_local_seed", int(default_seed))

        logger.debug(
            "Qwen3-TTS codec budget: task_type=%s text_tokens=%s dynamic_cap=%s "
            "configured_cap=%s request_cap=%s effective_cap=%s",
            task_type,
            text_tokens,
            dynamic_cap,
            configured_cap,
            request.max_new_tokens,
            effective_cap,
        )
        return sampling_params_list
