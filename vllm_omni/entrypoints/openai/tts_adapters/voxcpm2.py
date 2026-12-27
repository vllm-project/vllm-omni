# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""VoxCPM2 serving adapter (AR base-LM + diffusion side-computation)."""

import itertools
import os
import time
import zlib
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import numpy as np
from vllm.logger import init_logger

from vllm_omni.entrypoints.openai.protocol.audio import OpenAICreateSpeechRequest
from vllm_omni.entrypoints.openai.tts_adapters import register_tts_adapter
from vllm_omni.entrypoints.openai.tts_adapters.base import ARTTSAdapter, PreparedRequest, apply_max_new_tokens
from vllm_omni.entrypoints.openai.tts_adapters.capabilities import load_precomputed_speakers
from vllm_omni.entrypoints.openai.tts_adapters.voxcpm2_digits import (
    normalize_voxcpm2_text,
    shape_voxcpm2_edge_digits,
)
from vllm_omni.utils.speaker_cache import validate_voxcpm2_profile

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

logger = init_logger(__name__)


@lru_cache(maxsize=1)
def _text_normalizer():
    """Lazy TextNormalizer singleton (None when unavailable = TN off)."""
    try:
        from voxcpm.utils.text_normalize import TextNormalizer

        return TextNormalizer()
    except Exception:
        logger.warning("VoxCPM2 TextNormalizer unavailable, TN disabled")
        return None


def _load_wav_mono(path: str) -> tuple[bytes, int] | None:
    """Decode a WAV clip to mono float32 PCM bytes plus its sample rate.

    Supports 16/24/32-bit sample widths and mixes multi-channel input down
    to mono. Returns ``None`` with a warning when the file is unreadable,
    empty, or uses an unsupported sample width.
    """
    try:
        import wave as _wave

        with _wave.open(path, "rb") as w:
            sr = w.getframerate()
            channels = w.getnchannels()
            sample_width = w.getsampwidth()
            frames = w.readframes(w.getnframes())
        if sample_width == 2:
            x = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        elif sample_width == 4:
            x = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
        elif sample_width == 3:
            raw = np.frombuffer(frames, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
            x = raw[:, 0] | (raw[:, 1] << 8) | (raw[:, 2] << 16)
            x = np.where(x >= 1 << 23, x - (1 << 24), x).astype(np.float32) / 8388608.0
        else:
            raise ValueError(f"unsupported sample width {sample_width}")
        if channels > 1:
            x = x.reshape(-1, channels).mean(axis=1).astype(np.float32)
        if sr <= 0 or x.size == 0:
            raise ValueError("no frames" if x.size == 0 else f"invalid sample rate {sr}")
        return np.ascontiguousarray(x, dtype=np.float32).tobytes(), sr
    except Exception as exc:
        logger.warning("Failed to read anchor WAV %s: %s", path, exc)
        return None


@lru_cache(maxsize=1)
def _anchor_pool() -> tuple[tuple[str, bytes, int], ...] | None:
    """Env-configured pool of screened anchor clips for zero-shot requests.

    When ``VLLM_OMNI_SPEECH_ANCHOR_POOL`` names a directory of WAV clips,
    zero-shot requests (no request reference audio, no uploaded voice, no
    resolvable voice profile) are anchored round-robin across the pool,
    giving per-request voice variety at anchored quality. Loaded once and
    cached for the process lifetime; ``None`` when unset, unreadable, or
    containing no readable WAV clips (zero-shot then stays free-running).
    """
    pool_dir = os.environ.get("VLLM_OMNI_SPEECH_ANCHOR_POOL")
    if not pool_dir:
        return None
    try:
        names = sorted(name for name in os.listdir(pool_dir) if name.lower().endswith(".wav"))
    except Exception as exc:
        logger.warning("Anchor pool directory %s unreadable: %s", pool_dir, exc)
        return None
    clips: list[tuple[str, bytes, int]] = []
    for name in names:
        clip = _load_wav_mono(os.path.join(pool_dir, name))
        if clip is not None:
            clips.append((name, clip[0], clip[1]))
    if not clips:
        logger.warning("Anchor pool directory %s has no readable WAV clips", pool_dir)
        return None
    logger.info("Anchor pool loaded: %d clip(s) from %s (round-robin)", len(clips), pool_dir)
    return tuple(clips)


_ANCHOR_POOL_CURSOR = itertools.count()


def _next_anchor_pool_clip() -> tuple[int, str, bytes, int] | None:
    """Pick the next pool clip round-robin, or ``None`` when no pool is active."""
    pool = _anchor_pool()
    if not pool:
        return None
    idx = next(_ANCHOR_POOL_CURSOR) % len(pool)
    name, clip_bytes, clip_sr = pool[idx]
    logger.debug("Anchor pool: using %s", name)
    return idx, name, clip_bytes, clip_sr


def _reset_anchor_pool_cursor() -> None:
    """Restart round-robin rotation at the first sorted pool clip."""
    global _ANCHOR_POOL_CURSOR
    _ANCHOR_POOL_CURSOR = itertools.count()


def anchor_cache_created_at(ref_text: str | None) -> int:
    """Cache-key discriminator for anchored prompts.

    ``0`` for audio-only anchors; otherwise a stable per-transcript value,
    so an audio-only warmed entry can never be reused by a request that
    carries a transcript (and vice versa).
    """
    return 0 if ref_text is None else zlib.crc32(ref_text.encode("utf-8"))


def resolve_ref_with_anchor_pool(
    request_ref_text: str | None,
    ref_audio: bytes | None,
    ref_sr: int | None,
    voice_profile: dict[str, Any] | None,
    request_voice: str | None = None,
) -> tuple[bytes | None, int | None, str | None, str | None]:
    """Apply an anchor-pool clip to a zero-shot request.

    Zero-shot means no request reference audio, no uploaded voice and no
    resolvable voice profile; the ``default`` voice placeholder is the
    zero-shot speaker. A request that names a real voice which cannot be
    loaded raises instead of silently substituting a pool clip. Returns
    ``(ref_audio, ref_sr, ref_text, anchor_speaker)`` where
    ``anchor_speaker`` is a unique per-member speaker-cache name
    (``None`` when no clip was injected). The caller tags anchored prompts
    with it so the talker encodes each pool member's reference once.
    """
    ref_text = request_ref_text
    anchor_speaker = None
    if ref_audio is None and voice_profile is None and _anchor_pool():
        if request_voice is not None and request_voice.strip().lower() != "default":
            raise ValueError(f"Voice '{request_voice}' could not be loaded; refusing to substitute the anchor clip")
        clip = _next_anchor_pool_clip()
        if clip is not None:
            idx, name, clip_bytes, clip_sr = clip
            ref_audio, ref_sr = clip_bytes, clip_sr
            anchor_speaker = f"default_ref_anchor_{idx}_{name}"
            ref_text = ref_text or os.environ.get("VLLM_OMNI_SPEECH_ANCHOR_POOL_TEXT") or None
    return ref_audio, ref_sr, ref_text, anchor_speaker


@register_tts_adapter
class VoxCPM2Adapter(ARTTSAdapter):
    """VoxCPM2 shares ``latent_generator`` with VoxCPM; selected when no ``vae``
    stage is present (and/or via ``model_arch``)."""

    stage_keys = frozenset({"latent_generator"})
    model_archs = frozenset({"VoxCPM2TalkerForConditionalGeneration"})
    name = "voxcpm2"
    # Stage-0 logits are a stop head; audio latents come from a diffusion
    # sampler, so SamplingParams.temperature has no effect.
    supports_temperature = False
    # The talker architecture is authoritative and is tested ahead of every
    # stage key, so a VoxCPM2 talker deployed under a stage key another model
    # claims still resolves to VoxCPM2.
    detect_priority = 10

    def __init__(self, ctx) -> None:
        super().__init__(ctx)
        self._tokenizer: PreTrainedTokenizerBase | None = None
        self._split_map: dict[int, list[int]] = {}

    def _encode(self, text: str) -> list[int]:
        from transformers import AutoTokenizer

        from vllm_omni.model_executor.models.voxcpm2.voxcpm2_talker import (
            build_cjk_split_map,
            split_multichar_chinese,
        )

        if self._tokenizer is None:
            assert self.ctx.engine_client is not None
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.ctx.engine_client.model_config.model, trust_remote_code=True
            )
            self._split_map = build_cjk_split_map(self._tokenizer)
            logger.info("VoxCPM2 serving: built multichar split map (%d entries)", len(self._split_map))
        assert self._tokenizer is not None
        ids = self._tokenizer.encode(text, add_special_tokens=True)
        return split_multichar_chinese(ids, self._split_map)

    async def _build_prompt(
        self,
        request: "OpenAICreateSpeechRequest",
        uploaded_ref: tuple[np.ndarray, int] | None = None,
    ) -> dict[str, Any]:
        """Build the full-length VoxCPM2 prefill prompt.

        ``uploaded_ref`` supplies an uploaded voice waveform when the request
        has no explicit ``ref_audio`` so prefill-length accounting includes it.
        """
        from vllm_omni.model_executor.models.voxcpm2.voxcpm2_talker import build_voxcpm2_prompt

        server = self.ctx.server
        assert self.ctx.engine_client is not None
        self._encode("")
        ref_audio = None
        ref_sr = None
        voice_profile = None
        if request.ref_audio is not None:
            wav_np, ref_sr, _ = await server._resolve_ref_audio_array(request.ref_audio)
            ref_audio = np.ascontiguousarray(wav_np, dtype=np.float32).tobytes()
        elif uploaded_ref is not None:
            wav_np, ref_sr = uploaded_ref
            ref_audio = np.ascontiguousarray(wav_np, dtype=np.float32).tobytes()
        elif request.voice is not None:
            voice_profile = self.capabilities.precomputed_speakers.get(request.voice.lower())
        ref_audio, ref_sr, ref_text, anchor_speaker = resolve_ref_with_anchor_pool(
            request.ref_text, ref_audio, ref_sr, voice_profile, request_voice=request.voice
        )
        # Edge digit-run prosody shaping (comma lead-in / sentence-final stop /
        # lone-zero sentinel) BEFORE tokenization, then TextNormalizer on the
        # shaped text; see voxcpm2_digits for the measured rationale.
        text = shape_voxcpm2_edge_digits(request.input)
        text = normalize_voxcpm2_text(text, _text_normalizer())
        prompt = build_voxcpm2_prompt(
            hf_config=self.ctx.engine_client.model_config.hf_config,
            tokenizer=self._tokenizer,
            split_map=self._split_map,
            text=text,
            ref_audio=ref_audio,
            ref_sr=ref_sr,
            ref_text=ref_text,
            voice_profile=voice_profile,
        )
        if anchor_speaker is not None and not getattr(self, "_anchor_cache_untagged", False):
            additional = prompt.setdefault("additional_information", {})
            additional["voice_name"] = anchor_speaker
            additional["voice_created_at"] = anchor_cache_created_at(ref_text)
        return prompt

    def validate(self, request: "OpenAICreateSpeechRequest") -> str | None:
        """Validate VoxCPM2 request parameters. Returns error message or None."""
        server = self.ctx.server
        if not request.input or not request.input.strip():
            return "Input text cannot be empty"

        if request.ref_audio is not None:
            fmt_err = server._validate_ref_audio_format(request.ref_audio)
            if fmt_err:
                return fmt_err

        if request.voice is not None:
            request.voice = request.voice.lower()
            available_voices = server._get_available_speakers()
            if request.voice not in available_voices:
                supported = ", ".join(sorted(available_voices)) or "none"
                return f"Invalid voice '{request.voice}'. Supported: {supported}"

        return self._validate_max_new_tokens(request)

    async def build(
        self, request: "OpenAICreateSpeechRequest", sampling_params_list: list, has_inline_ref_audio: bool
    ) -> PreparedRequest:
        server = self.ctx.server
        # VoxCPM2 needs the raw waveform tuple for prefill-length accounting, so
        # it loads uploaded audio directly rather than via _apply_uploaded_speaker.
        uploaded_ref = None
        if request.voice:
            voice_lower = request.voice.lower()
            if voice_lower in server.uploaded_speakers and not has_inline_ref_audio:
                if server.uploaded_speakers[voice_lower].get("embedding_source") == "direct":
                    raise ValueError(
                        f"Uploaded voice '{request.voice}' uses a speaker embedding (Qwen3-only). "
                        f"Re-upload with an audio file for VoxCPM2."
                    )
                if request.ref_audio is None:
                    uploaded_ref = server._load_uploaded_audio(voice_lower)
        prompt = await self._build_prompt(request, uploaded_ref=uploaded_ref)
        tts_params = {}
        if request.voice and not has_inline_ref_audio:
            voice_lower = request.voice.lower()
            if voice_lower in server.uploaded_speakers or voice_lower in self.capabilities.precomputed_speakers:
                created_at = server._voice_created_at(voice_lower)
                additional = prompt.setdefault("additional_information", {})
                additional["voice_name"] = voice_lower
                additional["voice_created_at"] = created_at
                # conditioning_cache_salt() reads voice_created_at from
                # tts_params, so a re-upload mints a fresh derived salt.
                tts_params["voice_created_at"] = created_at
        return PreparedRequest(prompt=prompt, tts_params=tts_params, model_type="voxcpm2")

    async def warmup(self) -> None:
        """Warm up VoxCPM2 through a synthetic serving request.

        VoxCPM2 needs to warm up its PagedAttention scaffold/residual LLMs. CUDA
        Graph capture requires a vLLM ``ForwardContext`` containing attention
        metadata and slot mappings, which is only available during inference. The
        request also pays the one-time torch.compile cost for LocDiT, feat_encoder,
        AudioVAE, and projection helpers.
        """
        server = self.ctx.server
        t0 = time.time()
        logger.info("Running warmup speech request for model_type=%s", self.name)
        # VoxCPM2 has no predefined speaker presets — "default" means zero-shot
        # mode (no voice cloning).  The voice field is required by the OpenAI
        # API schema but semantically ignored by the model.
        warmup_req = OpenAICreateSpeechRequest(
            input="Warmup.",
            voice="default",
            response_format="wav",
            speed=1.0,
            stream=False,
            model=server.model_name,
        )
        pool = _anchor_pool()
        pool_size = len(pool) if pool is not None else 0
        if pool_size:
            logger.info("Anchor pool active: pre-warming %d clip(s)", pool_size)
        try:
            if pool_size:
                # The first generation after startup can encode a reference
                # differently from steady-state calls (one-time kernel/compile
                # warmup). Prime the model with an untagged anchored call so
                # that transient result cannot seed a pool member's speaker
                # cache entry, then run one tagged warmup per member.
                self._anchor_cache_untagged = True
                await server._generate_audio_bytes(warmup_req, request_id="speech-warmup-prime")
                self._anchor_cache_untagged = False
                for i in range(pool_size):
                    await server._generate_audio_bytes(warmup_req, request_id=f"speech-warmup-{i}")
                _reset_anchor_pool_cursor()
            else:
                await server._generate_audio_bytes(warmup_req, request_id="speech-warmup")
        except Exception as exc:
            logger.warning("Speech warmup failed (non-fatal): %s", exc)
            return
        finally:
            self._anchor_cache_untagged = False

        elapsed = time.time() - t0
        logger.info("Speech warmup complete in %.1fs", elapsed)

    def _load_precomputed_speakers(self) -> dict[str, dict]:
        return load_precomputed_speakers(
            self.ctx.engine_client,
            expected_model_type=self.name,
            validate_profile=validate_voxcpm2_profile,
        )

    def _load_supported_speakers(self) -> list[str]:
        return ["default"]

    def apply_sampling_overrides(
        self,
        sampling_params_list: list,
        request: "OpenAICreateSpeechRequest",
        prompt: dict[str, Any] | None = None,
        request_id: str | None = None,
    ) -> list:
        return apply_max_new_tokens(sampling_params_list, request)
