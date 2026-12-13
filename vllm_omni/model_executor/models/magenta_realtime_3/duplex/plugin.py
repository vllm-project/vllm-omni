# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Session admission, MusicCoCa conditioning and 25 Hz append planning."""

from __future__ import annotations

import asyncio
import binascii
import io
import secrets
import threading
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import pybase64 as base64
import soundfile as sf
from vllm.sampling_params import RequestOutputKind, SamplingParams

from vllm_omni.engine.duplex.config import DuplexCapabilities, DuplexSessionConfig
from vllm_omni.engine.duplex.contracts import DuplexAppendPlan, DuplexFence
from vllm_omni.engine.duplex.plugin import DefaultDuplexModelSessionState, DuplexModelPlugin, DuplexRuntimeConfigError
from vllm_omni.model_executor.common.duplex.payload import decode_pcm_f32le_payload
from vllm_omni.protocol.duplex import RealtimeInputDefaults

from ..constants import (
    AUDIO_GUIDANCE_OFFSET,
    DEFAULT_AUDIO_GUIDANCE,
    DEFAULT_ROLE_GUIDANCE,
    DEFAULT_STYLE_GUIDANCE,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_K,
    ROLE_GUIDANCE_OFFSET,
    ROLE_NAMES,
    ROLE_OFFSET,
    STYLE_CHANNELS,
    STYLE_GUIDANCE_OFFSET,
)
from ..weights import resource
from .capabilities import magenta_realtime_3_capabilities
from .data_plane import MagentaRealtime3DataPlane
from .input import FRAME_SAMPLES_INTERLEAVED, SAMPLE_RATE, MagentaRealtime3PcmAppendBuffer

if TYPE_CHECKING:
    from vllm.config import ModelConfig

    from vllm_omni.config.omni_config import StageConfigType
    from vllm_omni.engine.duplex.plugin import EncodeAudio


def _integer(name: str, value: object, low: int, high: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or not low <= value <= high:
        raise DuplexRuntimeConfigError(f"{name} must be an integer in [{low}, {high}]")
    return value


def _scalar(name: str, value: object, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
        raise DuplexRuntimeConfigError(f"{name} must be in [{low}, {high}]")
    return float(value)


def _style_tokens(value: object) -> list[int]:
    if not isinstance(value, (list, tuple)) or len(value) != STYLE_CHANNELS:
        raise DuplexRuntimeConfigError("style_tokens requires 12 raw MusicCoCa codes")
    return [_integer("style token", item, -1, 1023) for item in value]


def controls(config: DuplexSessionConfig, style: list[int]) -> list[int | float]:
    extra = config.extra_body
    role = extra.get("role")
    if role is not None and role not in ROLE_NAMES:
        raise DuplexRuntimeConfigError("Invalid MRT3 role", code="invalid_role")
    guidance = extra.get("guidance", {})
    if not isinstance(guidance, Mapping) or set(guidance) - {"musiccoca", "audio", "role"}:
        raise DuplexRuntimeConfigError("guidance accepts musiccoca, audio and role")
    style_cfg = _scalar("musiccoca", guidance.get("musiccoca", DEFAULT_STYLE_GUIDANCE), -1, 4)
    audio_cfg = _scalar("audio", guidance.get("audio", DEFAULT_AUDIO_GUIDANCE), 0, 2)
    role_cfg = _scalar("role", guidance.get("role", DEFAULT_ROLE_GUIDANCE), -1, 4)
    levels = _integer("style_rvq_levels", extra.get("style_rvq_levels", 6), 0, STYLE_CHANNELS)
    temperature = DEFAULT_TEMPERATURE if config.temperature is None else config.temperature
    # Prefix sums of eight input vocabularies (1031 each), role (14),
    # style guidance (32), audio guidance (27). Only role has a dropout id.
    return [
        *style[:levels],
        *([-1] * (STYLE_CHANNELS - levels)),
        ROLE_OFFSET + 7 + (ROLE_NAMES.index(role) if role is not None else -1),
        STYLE_GUIDANCE_OFFSET + 6 + round((style_cfg + 1) / 0.2),
        AUDIO_GUIDANCE_OFFSET + 6 + round(audio_cfg / 0.1),
        ROLE_GUIDANCE_OFFSET + 6 + round((role_cfg + 1) / 0.2),
        _scalar("temperature", temperature, 0, 10),
        _integer("top_k", extra.get("top_k", DEFAULT_TOP_K), 1, 1024),
    ]


class MagentaRealtime3DuplexPlugin(DuplexModelPlugin):
    plugin_id = "magenta_realtime_3"
    supports_input_clock = True
    input_audio_channels = 2
    silence_continuation_samples = FRAME_SAMPLES_INTERLEAVED
    silence_continuation_sample_rate_hz = SAMPLE_RATE

    def __init__(self, encode_audio: EncodeAudio) -> None:
        super().__init__(encode_audio)
        self.data_plane = MagentaRealtime3DataPlane(encode_audio)
        self._style_lock = threading.Lock()
        self._musiccoca = None
        self._download_dir: str | None = None

    def configure_resolved_stages(self, stages: Sequence[StageConfigType], *, local_full_pipeline: bool) -> None:
        (stage,) = stages
        self._download_dir = stage.load_config.download_dir

    def _embed(self, model_config: ModelConfig, text: str | None, reference: str | None) -> list[int]:
        # The official CPU LiteRT interpreters are mutable. Never run them in
        # the session owner loop or inside the GPU frame path.
        from magenta_rt import audio, musiccoca

        if reference:
            if not reference.startswith("data:audio/") or ";base64," not in reference or len(reference) > 8 << 20:
                raise ValueError("ref_audio must be an audio data URI up to 8 MiB")
            data = base64.b64decode(reference.split(";base64,", 1)[1], validate=True)
            with sf.SoundFile(io.BytesIO(data)) as file:
                if (
                    file.channels not in (1, 2)
                    or not 8000 <= file.samplerate <= 96000
                    or not 0 < len(file) <= 30 * file.samplerate
                ):
                    raise ValueError("ref_audio requires 0-30 s of mono or stereo audio")
                prompt = audio.Waveform(file.read(dtype="float32", always_2d=True), sample_rate=file.samplerate)
        else:
            prompt = text
        with self._style_lock:
            files = (
                ["audio_preprocessor.tflite", "music_encoder.tflite"]
                if reference
                else ["text_encoder.tflite", "mapper.tflite", "spm.model"]
            )
            for file_name in files:
                resource(
                    model_config.model,
                    f"resources/musiccoca/{file_name}",
                    model_config.revision,
                    self._download_dir,
                )
            if self._musiccoca is None:
                path = resource(
                    model_config.model,
                    "resources/musiccoca/pretrained_vector_quantizer.tflite",
                    model_config.revision,
                    self._download_dir,
                )
                self._musiccoca = musiccoca.MusicCoCa(resource_dir=path.parent)
            return _style_tokens(
                self._musiccoca.tokenize(self._musiccoca.embed(prompt, use_mapper=not reference)).tolist()
            )

    def configure_sampling_params(
        self, *, runtime_config: dict[str, object], defaults: tuple[object, ...]
    ) -> tuple[object, ...]:
        if not defaults or not isinstance(defaults[0], SamplingParams):
            return defaults
        params = defaults[0].clone()
        params.max_tokens = 1
        params.detokenize = False
        params.output_kind = RequestOutputKind.DELTA
        return (params,)

    def plan_append(
        self,
        *,
        request_id: str,
        fence: DuplexFence,
        runtime_config: dict[str, object],
        seq: int,
        payload: object,
        session_config: dict[str, object],
        turn_seq: int,
        final: bool,
        sampling_params: object,
    ) -> DuplexAppendPlan:
        raw = decode_pcm_f32le_payload(
            payload,
            sample_rate_hz=SAMPLE_RATE,
            exact_samples=FRAME_SAMPLES_INTERLEAVED,
            model="MRT3",
            allow_raw_bytes=True,
        )
        return DuplexAppendPlan(
            prompt={
                "prompt_token_ids": [0],
                "model_intermediate_buffer": {
                    "request_id": request_id,
                    "global_request_id": [fence.session_id],
                    "duplex": {
                        "data_plane": True,
                        "session_id": fence.session_id,
                        "epoch": fence.epoch,
                        "seq": seq,
                        "payload": {"audio": raw},
                        "controls": runtime_config["controls"],
                        "seed": runtime_config["seed"],
                    },
                },
            }
        )

    def decide_output(self, **_: object) -> None:
        return None

    def create_session_state(self) -> DefaultDuplexModelSessionState:
        return DefaultDuplexModelSessionState(audio_buffer=MagentaRealtime3PcmAppendBuffer())

    def capabilities(self, *, max_sessions: int) -> DuplexCapabilities:
        return magenta_realtime_3_capabilities(max_sessions=max_sessions)

    async def prepare_runtime_config(
        self, config: DuplexSessionConfig, *, model_config: ModelConfig | None
    ) -> dict[str, object]:
        self._validate_audio(config, RealtimeInputDefaults())
        style = [-1] * STYLE_CHANNELS
        if config.instructions or config.ref_audio:
            if model_config is None:
                raise DuplexRuntimeConfigError("MRT3 style conditioning requires a resolved model config")
            if config.instructions and len(config.instructions) > 4096:
                raise DuplexRuntimeConfigError("MRT3 needs a model path and at most 4096 style characters")
            if (config.instructions and config.ref_audio) or "style_tokens" in config.extra_body:
                raise DuplexRuntimeConfigError("Choose one of instructions, ref_audio or style_tokens")
            try:
                style = await asyncio.to_thread(self._embed, model_config, config.instructions, config.ref_audio)
            except (ValueError, RuntimeError, OSError, ImportError, binascii.Error) as exc:
                raise DuplexRuntimeConfigError(
                    "MRT3 style encoding failed; check magenta-rt and MusicCoCa resources"
                ) from exc
        seed = _integer(
            "seed",
            config.extra_body.get("seed", config.seed if config.seed is not None else secrets.randbits(63)),
            0,
            2**63 - 1,
        )
        return self.runtime_config_for_update(
            config, {"seed": seed, "style": style, "instructions": config.instructions}
        )

    @staticmethod
    def _validate_audio(config: DuplexSessionConfig, defaults: RealtimeInputDefaults) -> None:
        # The engine stores the sanitized wire payload, excluding extra_body.
        # Typed Python sessions have no wire defaults and supply PCM directly.
        payload = config.extra_body.get("realtime_session_payload")
        if isinstance(payload, Mapping):
            defaults = defaults.with_session_payload(payload)
            if defaults.input_audio_format != "pcm_f32le" or defaults.input_sample_rate_hz != SAMPLE_RATE:
                raise DuplexRuntimeConfigError(
                    "MRT3 requires pcm_f32le input at 48000 Hz", code="unsupported_audio_format"
                )
        if (
            config.speed not in (1, None)
            or config.response_format not in ("wav", "pcm")
            or defaults.output_sample_rate_hz not in (None, SAMPLE_RATE)
            or config.extra_body.get("realtime_output_audio_format") in ("g711_ulaw", "g711_alaw")
        ):
            raise DuplexRuntimeConfigError("MRT3 supports 48 kHz stereo PCM16 or WAV at speed 1")

    def runtime_config_for_update(
        self, config: DuplexSessionConfig, current: Mapping[str, object]
    ) -> dict[str, object]:
        # Every previously accepted session has exactly this input contract.
        self._validate_audio(config, RealtimeInputDefaults("pcm_f32le", SAMPLE_RATE))
        extra = config.extra_body
        if extra.get("realtime_turn_detection"):
            raise DuplexRuntimeConfigError("Set turn_detection to null for music")
        if (
            config.instructions != current["instructions"]
            or extra.get("seed", current["seed"]) != current["seed"]
            or (config.seed is not None and config.seed != current["seed"])
        ):
            raise DuplexRuntimeConfigError(
                "Set instructions and seed at session creation; use style_tokens for live control"
            )
        style = _style_tokens(extra.get("style_tokens", current["style"]))
        return {**current, "style": style, "controls": controls(config, style)}

    def silence_unit_payload(self) -> dict[str, object]:
        return {
            "type": "audio",
            "format": "pcm_f32le",
            "sample_rate_hz": SAMPLE_RATE,
            "duration_ms": 40,
            "audio": base64.b64encode(b"\0" * (FRAME_SAMPLES_INTERLEAVED * 4)).decode(),
        }
