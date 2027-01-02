# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Synthesize 24 kHz speech with the causal or original HiFT bundled with MiniCPM-o 5.5."""

from copy import copy
from dataclasses import dataclass, replace
from pathlib import Path

import torch
from vllm.utils.torch_utils import set_default_torch_dtype

from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.token2wav import BatchedToken2WavState
from vllm_omni.model_executor.models.minicpmo_4_5.config import read_bool_flag
from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_code2wav import (
    MiniCPMO45Code2Wav,
    _RequestState,
    _resolve_model_dir,
    _WorkItem,
    load_default_prompt_audio,
)
from vllm_omni.platforms import current_omni_platform

SAMPLE_RATE = 24000
SILENCE_CODE = 4218
CODES_PER_SECOND = 25
FIRST_FLUSH_MIN = 10


@dataclass(frozen=True)
class _TurnState(BatchedToken2WavState):
    pending: tuple[int, ...] = ()
    pending_text: torch.Tensor | None = None
    flushed: bool = False
    mel_floor: int = 0
    started: bool = True
    partial_frames: int = 0


class CausalVocoder:
    """Share weights and prompt features, keeping mutable stream caches per request."""

    _setup = None
    _cache_setup = False
    _stream_block_frames = CODES_PER_SECOND
    _first_flush_min = FIRST_FLUSH_MIN

    def __init__(
        self,
        model_path: Path,
        *,
        silence_prefix: bool = True,
        flow_steps: int = 10,
        flow_fp16: bool = False,
        cache_setup: bool = False,
        cuda_graphs: bool = False,
        hift_fp16: bool = False,
        warmup_variable_chunks: bool = False,
        stream_block_frames: int = CODES_PER_SECOND,
        first_flush_min: int = FIRST_FLUSH_MIN,
    ):
        if not 1 <= flow_steps <= 16:
            raise ValueError("The causal Flow solver supports 1 to 16 steps.")
        if not 13 <= stream_block_frames <= CODES_PER_SECOND:
            raise ValueError("Expected a causal block of 13 to 25 frames")
        if not 8 <= first_flush_min <= stream_block_frames:
            raise ValueError("First flush must cover the causal delay and fit in a streaming block")
        self._first_flush_min = first_flush_min
        self._stream_block_frames = stream_block_frames
        self._cache_setup = cache_setup
        try:
            from stepaudio2 import Token2wav
        except ImportError as exc:
            raise ImportError("MiniCPM-o 5.5 speech synthesis requires minicpmo-utils[tts]>=2.0.2") from exc

        self.silence_prefix = silence_prefix
        with set_default_torch_dtype(torch.float32):
            self.decoder = Token2wav(str(model_path), float16=flow_fp16, n_timesteps=flow_steps)
        if not hasattr(self.decoder, "prefix_wave_notch"):
            raise ValueError("MiniCPM-o 5.5 speech synthesis requires minicpmo-utils[tts]>=2.0.2")
        self.decoder.prefix_wave_notch = (6, 1.5) if silence_prefix else None
        self._size_solver_workspace()
        if cuda_graphs:
            from .causal_graphs import enable_causal_graphs

            with set_default_torch_dtype(torch.float32):
                enable_causal_graphs(self.decoder, hift_fp16=hift_fp16)
                reference = model_path.parent / "ref_audio_en.wav"
                if reference.is_file():
                    self._warmup(str(reference), variable_chunks=warmup_variable_chunks)

    @torch.inference_mode()
    def _warmup(self, reference: str, *, variable_chunks: bool = False) -> None:
        """Move first-use solver, FFT and convolution initialization off the first live unit."""
        decoder = copy(self.decoder)
        decoder.bounded_vocoder = copy(self.decoder.bounded_vocoder)
        lookahead = decoder.flow.pre_lookahead_len
        block = CODES_PER_SECOND + lookahead
        tails = range(CODES_PER_SECOND) if variable_chunks else (0,)
        for tail in tails:
            first = max(self._first_flush_min, block - tail)
            for _ in range(3):
                self._start_turn(decoder, reference)
                pending = [SILENCE_CODE] * first
                self._render(decoder, pending, False, False)
                for _ in range(3):
                    pending.extend([SILENCE_CODE] * CODES_PER_SECOND)
                    self._render(decoder, pending, True, False)
                pending.extend([SILENCE_CODE] * tail)
                self._render(decoder, pending, True, True)
        if self._stream_block_frames < CODES_PER_SECOND:
            for _ in range(3):
                self._start_turn(decoder, reference)
                pending = [SILENCE_CODE] * lookahead if self.silence_prefix else []
                for flushed, n in (
                    (False, self._stream_block_frames),
                    (True, CODES_PER_SECOND - self._stream_block_frames),
                ):
                    pending.extend([SILENCE_CODE] * n)
                    self._render(decoder, pending, flushed, False, unit_frames=n)
        self.evict_prompt("", reference)

    @torch.inference_mode()
    def warmup_stream(self, reference: str, *, warmup_tails: bool = False) -> None:
        """Prime the split opening and both growing and full 100-frame histories."""
        decoder = copy(self.decoder)
        decoder.bounded_vocoder = copy(self.decoder.bounded_vocoder)
        self._start_turn(decoder, reference)
        pending = [SILENCE_CODE] * decoder.flow.pre_lookahead_len if self.silence_prefix else []
        decoder.prefix_mel_floor_frames = 2 if self.silence_prefix else 0
        first = self._stream_block_frames
        opening = (first, CODES_PER_SECOND - first) if first < CODES_PER_SECOND else (first,)
        for index, frames in enumerate((*opening, CODES_PER_SECOND, CODES_PER_SECOND, CODES_PER_SECOND)):
            pending.extend([SILENCE_CODE] * frames)
            self._render(decoder, pending, index > 0, False, unit_frames=frames)
            self._isolate_flow_cache(decoder)
        # A final call can update Flow history in place and finalize HiFT.
        # Give each tail length the same pre-flush state.
        flow, hift = decoder.stream_cache, decoder.hift_cache_dict
        for tail in range(CODES_PER_SECOND if warmup_tails else 1):
            if warmup_tails:
                decoder.stream_cache = self._clone_cache(flow)
            decoder.hift_cache_dict = self._clone_cache(hift)
            self._render(decoder, pending + [SILENCE_CODE] * tail, True, True)

    def _size_solver_workspace(self) -> None:
        """Keep the per-session flow caches at the number of active Euler steps."""
        solver = self.decoder.flow.decoder
        steps = self.decoder.n_timesteps
        for name in ("cnn_cache_buffer", "att_cache_buffer"):
            buffer = getattr(solver, name)
            if buffer.shape[0] > steps:
                setattr(solver, name, buffer.new_zeros((steps, *buffer.shape[1:])))

    def evict_prompt(self, cache_id: str, path: str) -> None:
        self.decoder.cache.pop(path, None)
        if self._setup is not None and self._setup[0] == path:
            self._setup = None

    @classmethod
    def _clone_value(cls, value):
        if isinstance(value, torch.Tensor):
            return value.clone(memory_format=torch.contiguous_format)
        if isinstance(value, dict):
            return {k: cls._clone_value(v) for k, v in value.items()}
        if isinstance(value, list):
            return [cls._clone_value(v) for v in value]
        if type(value) is tuple:
            return tuple(cls._clone_value(v) for v in value)
        return copy(value)

    @classmethod
    def _clone_cache(cls, cache):
        return {name: cls._clone_value(value) for name, value in cache.items()}

    def _start_turn(self, decoder, prompt: str) -> None:
        if self._cache_setup and self._setup is not None and self._setup[0] == prompt:
            _, flow, hift = self._setup
            decoder.stream_cache = self._clone_cache(flow)
            decoder.hift_cache_dict = self._clone_cache(hift)
            decoder._stream_prompt = prompt
            return
        decoder.set_stream_cache(prompt)
        if self._cache_setup:
            self._setup = (prompt, self._clone_cache(decoder.stream_cache), self._clone_cache(decoder.hift_cache_dict))

    def decode(self, item: _WorkItem) -> tuple[torch.Tensor, _TurnState]:
        """Consume fresh codes, retaining the causal lookahead across units."""
        decoder = copy(self.decoder)
        decoder.bounded_vocoder = copy(self.decoder.bounded_vocoder)
        if item.previous is None or not item.previous.token2wav.started:
            self._start_turn(decoder, item.prompt_wav)
            pending = [SILENCE_CODE] * 3 if self.silence_prefix else []
            decoder.prefix_mel_floor_frames = 2 if self.silence_prefix else 0
            flushed = False
        else:
            previous = item.previous.token2wav
            decoder.stream_cache = previous.flow_cache
            decoder.hift_cache_dict = previous.hift_cache
            decoder._stream_prompt = item.prompt_wav
            pending = list(previous.pending)
            decoder.prefix_mel_floor_frames = previous.mel_floor
            flushed = previous.flushed

        pending.extend(item.tokens.tolist())
        partial = 0
        unit_frames = CODES_PER_SECOND
        if item.previous is not None and item.previous.token2wav.partial_frames:
            unit_frames -= item.previous.token2wav.partial_frames
            if item.tts_is_last_chunk and not item.last_chunk:
                pending.extend([SILENCE_CODE] * (unit_frames - len(item.tokens)))
        elif 13 <= len(item.tokens) < CODES_PER_SECOND and not item.last_chunk and not item.tts_is_last_chunk:
            partial = unit_frames = len(item.tokens)
        audio = self._render(decoder, pending, flushed, item.last_chunk, unit_frames=unit_frames)
        if not item.last_chunk:
            self._isolate_flow_cache(decoder)
        state = _TurnState(
            decoder.stream_cache,
            decoder.hift_cache_dict,
            pending=tuple(pending),
            flushed=flushed or bool(audio.numel()),
            mel_floor=decoder.prefix_mel_floor_frames,
            partial_frames=partial,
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

    def _render(
        self,
        decoder,
        pending: list[int],
        flushed: bool,
        final: bool,
        *,
        unit_frames: int = CODES_PER_SECOND,
    ) -> torch.Tensor:
        lookahead = decoder.flow.pre_lookahead_len
        block = unit_frames + lookahead
        parts = []
        while len(pending) >= (block if flushed or final or parts else self._first_flush_min):
            codes = pending[:block]
            parts.append(decoder.stream(codes, last_chunk=False, return_waveform=True))
            del pending[: len(codes) - lookahead]
        if final:
            if self.silence_prefix and not flushed and not parts and len(pending) < 8:
                pending.extend([SILENCE_CODE] * (8 - len(pending)))
            parts.append(decoder.stream(pending.copy(), last_chunk=True, return_waveform=True))
            pending.clear()
        target = unit_frames * (SAMPLE_RATE // CODES_PER_SECOND)
        if not parts:
            return torch.empty(0, dtype=torch.float32)
        audio = torch.cat([torch.as_tensor(wave, dtype=torch.float32).flatten() for wave in parts])
        if not final and 0 < audio.numel() < target:
            audio = torch.nn.functional.pad(audio, (target - audio.numel(), 0))
        return audio


class MiniCPMO55Code2Wav(MiniCPMO45Code2Wav):
    """Reuse transport, reference audio normalization and epoch handling from 4.5."""

    default_prompt_names = ("ref_audio_en.wav", "ref_audio_zh.wav")
    _token2wav_asset_dir = "token2wav_causal_vocoder"
    _original_hift = True
    _batched_turn = False

    def _prepare_reference(self, audio, sample_rate: int) -> tuple[torch.Tensor, int]:
        if self._batched_turn:
            return super()._prepare_reference(audio, sample_rate)
        wave = torch.as_tensor(audio, dtype=torch.float32, device="cpu")
        if wave.ndim == 2:
            wave = wave.mean(dim=0)
        if wave.ndim != 1:
            raise ValueError("Expected a mono or channels-first reference waveform")
        return wave.contiguous(), sample_rate

    def _build_backend(self) -> None:
        if self.backend is None:
            self._batched_turn = self.vllm_config.model_config.session_mode == "turn"
            if self._batched_turn:
                super()._build_backend()
                return
            self.model_path = _resolve_model_dir(self.model_path, self._model_revision)
            self._default_prompt_missing = not Path(self._default_prompt_wav).is_file()
            self._ref_prefetch_enabled = False
            options = self.vllm_config.additional_config or {}
            connector = self._extra_config()
            is_npu = current_omni_platform.is_npu()
            max_graphs = 0
            if is_npu and read_bool_flag(options, "code2wav_enable_npu_graph", False):
                max_graphs = int(options.get("code2wav_max_npu_graphs", 8))
            if max_graphs > 0:
                from vllm_omni.platforms.npu.models.minicpmo_4_5_code2wav import prepare_code2wav_graph_runtime

                prepare_code2wav_graph_runtime()
            self.backend = CausalVocoder(
                Path(self.model_path) / "assets" / "token2wav_causal_vocoder",
                silence_prefix=options.get("tts_silence_prefix", True),
                flow_steps=options.get("tts_flow_steps", 10),
                flow_fp16=read_bool_flag(options, "tts_flow_fp16", False),
                cache_setup=options.get("tts_cache_setup", False),
                cuda_graphs=not is_npu and options.get("tts_causal_cuda_graphs", False),
                hift_fp16=options.get("tts_hift_fp16", False),
                warmup_variable_chunks=options.get("tts_warmup_variable_chunks", False),
                stream_block_frames=int(
                    connector.get("codec_first_chunk_frames", connector.get("codec_chunk_frames", CODES_PER_SECOND))
                ),
                first_flush_min=options.get("tts_first_flush_min", FIRST_FLUSH_MIN),
            )
            if is_npu and "tts_hift_block_frames" in options:
                frames = options["tts_hift_block_frames"]
                if isinstance(frames, bool) or not isinstance(frames, int) or frames <= 0:
                    raise ValueError("tts_hift_block_frames must be a positive integer")
                self.backend.decoder.bounded_vocoder.block_frames = frames
            if max_graphs > 0:
                from vllm_omni.platforms.npu.models.minicpmo_5_5_code2wav import enable_causal_flow_graphs

                name = options.get("code2wav_npu_graph_warmup_ref")
                self._warmup_ref = load_default_prompt_audio(self.model_path, prompt_names=(name,)) if name else None
                self._precapture_pending = self._warmup_ref is not None
                self._warmup_tails = self._precapture_pending and read_bool_flag(
                    options, "code2wav_npu_graph_warmup_tails", False
                )
                self._flow_graphs = enable_causal_flow_graphs(
                    self.backend.decoder, max_graphs, replay_tails=self._warmup_tails
                )

    def _precapture_default_prompt(self) -> None:
        if self._batched_turn:
            return super()._precapture_default_prompt()
        self._precapture_pending = False
        # Use the same cache key and WAV as a live session with this reference.
        _, entry = self._materialize_runtime_prompt(*self._warmup_ref)
        self._warmup_ref = None
        with set_default_torch_dtype(torch.float32):
            self.backend.warmup_stream(entry.path, warmup_tails=self._warmup_tails)
        if self._warmup_tails:
            # Never stall a live turn capturing a short-history tail.
            self._flow_graphs.freeze()
        self._trim_runtime_prompts()

    def _synthesize(self, items: list[_WorkItem], outputs: list[torch.Tensor]) -> dict[str, _RequestState | None]:
        if self._batched_turn:
            return super()._synthesize(items, outputs)
        pending = {}
        for index, item in enumerate(items):
            if not item.has_payload:
                continue
            if not item.tokens.numel() and (item.previous is None or not item.previous.token2wav.started):
                state = _TurnState({}, {}, started=False)
            else:
                outputs[item.output_index], state = self.backend.decode(item)
            previous = item.previous.token2wav if item.previous is not None else None
            text = item.segment_text_utf8
            if previous is not None and previous.pending_text is not None:
                text = torch.cat((previous.pending_text, text))
            if text.numel() and not item.last_chunk and not outputs[item.output_index].numel():
                state = replace(state, pending_text=text)
                text = text[:0]
            if item.last_chunk and text.numel() and not outputs[item.output_index].numel():
                items[index] = replace(item, segment_text_utf8=text, text_without_audio=True)
            elif text is not item.segment_text_utf8:
                items[index] = replace(item, segment_text_utf8=text)
            pending[item.state_id] = (
                None
                if item.last_chunk
                else _RequestState(item.cache_epoch, item.chunk_seq, item.prompt_cache_id, item.prompt_wav, state)
            )
        return pending
