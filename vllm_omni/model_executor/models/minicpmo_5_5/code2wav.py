# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Streaming S3 codes to 24 kHz speech using the MiniCPM-o 5.5 causal HiFT weights."""

from copy import copy
from dataclasses import dataclass
from pathlib import Path

import torch
from vllm.utils.torch_utils import set_default_torch_dtype

from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.token2wav import BatchedToken2WavState
from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_code2wav import (
    MiniCPMO45Code2Wav,
    _RequestState,
    _resolve_model_dir,
    _WorkItem,
)

SAMPLE_RATE = 24000
SILENCE_CODE = 4218
CODES_PER_SECOND = 25
FIRST_FLUSH_MIN = 10


@dataclass(frozen=True)
class _TurnState(BatchedToken2WavState):
    pending: tuple[int, ...] = ()
    flushed: bool = False
    mel_floor: int = 0
    samples: int = 0


def _smooth_start(decoder, mel, last_chunk, vocode):
    """Suppress the turn-start transient without changing the flow cache."""
    frames = min(decoder.mel_floor, mel.shape[-1])
    if frames:
        mel = mel.clone()
        mel[..., :frames] = mel.amin(dim=-1, keepdim=True)
        decoder.mel_floor -= frames
    first = bool(decoder.hift_cache_dict["first_chunk"].item())
    speech = vocode(mel, last_chunk)
    pad = decoder.source_cache_len if first and not last_chunk and speech.numel() else 0
    count = speech.shape[-1] - pad
    center = 6 * decoder.hop_samples
    half = int(0.03 * SAMPLE_RATE)
    start = decoder.samples
    decoder.samples += count
    if count and start < center + half and start + count > center - half:
        offset = torch.arange(start, start + count, device=speech.device, dtype=torch.float64) - center
        gain = 0.5 - 0.5 * torch.cos(torch.pi * (offset.abs() / half).clamp_max(1))
        speech = speech.clone()
        speech[..., pad:] *= gain.to(speech.dtype)
    return speech


class CausalVocoder:
    """Share weights and prompt features, keeping mutable stream caches per request."""

    def __init__(self, model_path: Path, *, silence_prefix: bool = True):
        try:
            from stepaudio2 import Token2wav
        except ImportError as exc:
            raise ImportError("MiniCPM-o 5.5 speech synthesis requires minicpmo-utils with StepAudio2") from exc

        class DuplexToken2wav(Token2wav):
            def _stream_vocode(self, chunk_mel, last_chunk):
                return _smooth_start(self, chunk_mel, last_chunk, super()._stream_vocode)

        self.silence_prefix = silence_prefix
        backend = DuplexToken2wav if silence_prefix else Token2wav
        with set_default_torch_dtype(torch.float32):
            self.decoder = backend(str(model_path), float16=False, n_timesteps=10)
        if not hasattr(self.decoder, "bounded_vocoder"):
            raise ValueError("MiniCPM-o 5.5 requires the causal streaming version of StepAudio2")

    def evict_prompt(self, cache_id: str, path: str) -> None:
        self.decoder.cache.pop(path, None)

    def decode(self, item: _WorkItem) -> tuple[torch.Tensor, _TurnState]:
        """Consume fresh codes, retaining the causal lookahead across units."""
        decoder = copy(self.decoder)
        decoder.bounded_vocoder = copy(self.decoder.bounded_vocoder)
        if item.previous is None:
            decoder.set_stream_cache(item.prompt_wav)
            pending = [SILENCE_CODE] * 3 if self.silence_prefix else []
            decoder.mel_floor = 2 if self.silence_prefix else 0
            decoder.samples = 0
            flushed = False
        else:
            previous = item.previous.token2wav
            decoder.stream_cache = previous.flow_cache
            decoder.hift_cache_dict = previous.hift_cache
            decoder._stream_prompt = item.prompt_wav
            pending = list(previous.pending)
            decoder.mel_floor = previous.mel_floor
            decoder.samples = previous.samples
            flushed = previous.flushed

        pending.extend(item.tokens.tolist())
        audio = self._render(decoder, pending, flushed, item.last_chunk)
        if not item.last_chunk:
            self._isolate_flow_cache(decoder)
        state = _TurnState(
            decoder.stream_cache,
            decoder.hift_cache_dict,
            pending=tuple(pending),
            flushed=flushed or bool(audio.numel()),
            mel_floor=decoder.mel_floor,
            samples=decoder.samples,
        )
        return audio, state

    @staticmethod
    def _isolate_flow_cache(decoder) -> None:
        """Keep a later stream from overwriting this turn's flow history."""
        solver = getattr(decoder.flow, "decoder", None)
        for kind in ("cnn", "att"):
            key = f"estimator_{kind}_cache"
            value = decoder.stream_cache.get(key)
            scratch = getattr(solver, f"{kind}_cache_buffer", None)
            if (
                value is not None
                and scratch is not None
                and value.untyped_storage().data_ptr() == scratch.untyped_storage().data_ptr()
            ):
                decoder.stream_cache[key] = value.clone(memory_format=torch.contiguous_format)

    def _render(self, decoder, pending: list[int], flushed: bool, final: bool) -> torch.Tensor:
        lookahead = decoder.flow.pre_lookahead_len
        block = CODES_PER_SECOND + lookahead
        threshold = block if flushed or final else FIRST_FLUSH_MIN
        parts = []
        while len(pending) >= threshold:
            codes = pending[:block]
            parts.append(decoder.stream(codes, last_chunk=False, return_waveform=True))
            del pending[: len(codes) - lookahead]
        if final:
            if self.silence_prefix and not flushed and not parts and len(pending) < 8:
                pending.extend([SILENCE_CODE] * (8 - len(pending)))
            parts.append(decoder.stream(pending.copy(), last_chunk=True, return_waveform=True))
            pending.clear()
        if not parts:
            return torch.empty(0, dtype=torch.float32)
        audio = torch.cat([torch.as_tensor(wave, dtype=torch.float32).flatten() for wave in parts])
        if not final and 0 < audio.numel() < SAMPLE_RATE:
            audio = torch.nn.functional.pad(audio, (SAMPLE_RATE - audio.numel(), 0))
        return audio


class MiniCPMO55Code2Wav(MiniCPMO45Code2Wav):
    """Reuse transport, reference audio normalization and epoch handling from 4.5."""

    def _prepare_reference(self, audio, sample_rate: int) -> tuple[torch.Tensor, int]:
        wave = torch.as_tensor(audio, dtype=torch.float32, device="cpu")
        if wave.ndim == 2:
            wave = wave.mean(dim=0)
        if wave.ndim != 1:
            raise ValueError("Expected a mono or channels-first reference waveform")
        return wave.contiguous(), sample_rate

    def _build_backend(self) -> None:
        if self.backend is None:
            self.model_path = _resolve_model_dir(self.model_path, self._model_revision)
            self._default_prompt_missing = not Path(self._default_prompt_wav).is_file()
            self._ref_prefetch_enabled = False
            self.backend = CausalVocoder(
                Path(self.model_path) / "assets" / "token2wav_causal_vocoder",
                silence_prefix=self.vllm_config.additional_config.get("tts_silence_prefix", True),
            )

    def _synthesize(self, items: list[_WorkItem], outputs: list[torch.Tensor]) -> dict[str, _RequestState | None]:
        pending = {}
        for item in items:
            if not item.has_payload:
                continue
            if not item.tokens.numel() and item.last_chunk and item.previous is None:
                pending[item.state_id] = None
                continue
            outputs[item.output_index], state = self.backend.decode(item)
            pending[item.state_id] = (
                None
                if item.last_chunk
                else _RequestState(item.cache_epoch, item.chunk_seq, item.prompt_cache_id, item.prompt_wav, state)
            )
        return pending
