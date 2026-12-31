# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""In-process E/PD split helpers and one-batch lookahead for MiniCPM-o duplex serving."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from functools import wraps
from typing import TYPE_CHECKING, Any, Concatenate, ParamSpec, TypeVar

import numpy as np
from vllm.logger import init_logger

from vllm_omni.core.sched.duplex_stage_work import DuplexInputWork, duplex_input_work
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.policy import INTERRUPTION_KEY

if TYPE_CHECKING:
    import torch

    from .stage0 import MiniCPMO45Stage0DuplexRuntime, _MiniCPMO45Stage0SessionState

logger = init_logger(__name__)

_P = ParamSpec("_P")
_T = TypeVar("_T")

SPLIT_ENCODERS_CONFIG_KEY = "minicpmo_duplex_split_encoders"
ENCODER_LOOKAHEAD_CONFIG_KEY = "minicpmo_duplex_encoder_lookahead"


def validate_split_encoders_config(additional_config: Mapping[str, Any] | None) -> tuple[bool, bool | None]:
    """Validate the boolean E/PD split and lookahead flags in Stage 0 ``additional_config``."""
    config = additional_config or {}
    split_encoders = config.get(SPLIT_ENCODERS_CONFIG_KEY, False)
    if not isinstance(split_encoders, bool):
        raise ValueError(f"{SPLIT_ENCODERS_CONFIG_KEY} must be a boolean")
    lookahead = config.get(ENCODER_LOOKAHEAD_CONFIG_KEY)
    if lookahead is not None and not isinstance(lookahead, bool):
        raise ValueError(f"{ENCODER_LOOKAHEAD_CONFIG_KEY} must be a boolean")
    return split_encoders, lookahead


def on_encoder(
    fn: Callable[Concatenate[Any, _P], _T],
) -> Callable[Concatenate[Any, _P], _T]:
    """Run the tower on its device, leaving session caches there and returning only embeddings."""

    @wraps(fn)
    def dispatch(self: Any, /, *args: _P.args, **kwargs: _P.kwargs) -> _T:
        if self.encoder_device is None or getattr(self, "_in_encoder_dispatch", False):
            return fn(self, *args, **kwargs)
        import torch

        self._in_encoder_dispatch = True
        try:
            with torch.cuda.stream(torch.cuda.current_stream(self.encoder_device)):
                return self.transfer_embeddings(fn(self, *args, **kwargs))
        finally:
            self._in_encoder_dispatch = False

    return dispatch


def move_encoders_to_device(
    thinker: Any,
    towers: Iterable[str],
    *,
    decoder_prefix: str,
    decoder_device: torch.device,
    encoder_device: torch.device,
    label: str = "MiniCPM-o",
) -> None:
    """Move encoder towers to ``encoder_device`` and verify parameter placement."""
    for name in towers:
        getattr(thinker, name).to(encoder_device)
    for name, param in thinker.named_parameters():
        expected = decoder_device if name.startswith(decoder_prefix) else encoder_device
        if param.device != expected:
            raise RuntimeError(f"Unexpected parameter placement {name}: {param.device} != {expected}")
    for dev in (decoder_device, encoder_device):
        size = sum(p.numel() * p.element_size() for p in thinker.parameters() if p.device == dev)
        logger.info("%s Stage 0 weights on %s: %.3f GiB", label, dev, size / 2**30)


@dataclass
class _Unit:
    state: _MiniCPMO45Stage0SessionState
    identity: tuple[int | None, int]
    waveform: np.ndarray
    chunk: np.ndarray
    frames: tuple[object, ...]
    work: DuplexInputWork | None
    vision: list[list[torch.Tensor]] | None = None
    audio: torch.Tensor | None = None
    ready: torch.Event | None = None


class EncoderLookahead:
    """Keep the audio cache and graph buffers on their existing owner stream.

    Only the decoder-side transfer stream changes. Copying to the Thinker's
    current stream would put the next batch behind this batch's forward, and
    put this batch's sampling behind the next batch's encoders.
    """

    def __init__(self, runtime: MiniCPMO45Stage0DuplexRuntime, limit: int):
        import torch

        self.runtime = runtime
        self.limit = limit
        self.copy_stream = torch.Stream(device=runtime.decoder_device)
        self.selected: list[tuple[str, dict]] = []
        self.pending: dict[str, _Unit] = {}
        self.hits = 0
        logger.info("MiniCPM-o encoder lookahead enabled for up to %d waiting sessions", limit)

    def select(self, inputs: Iterable[tuple[str, dict]]) -> None:
        """Snapshot only accepted updates left waiting after the scheduling pass."""
        self.selected.clear()
        # Current prefill inputs still occupy pending slots until preprocessing.
        # Warm the next batch's CPU jobs now, even if every slot is occupied.
        owners = self.runtime.stage_model._minicpmo45_duplex_request_session_map()
        seen = set(self.pending)
        for request_id, buffer in inputs:
            duplex = buffer.get("duplex")
            if not isinstance(duplex, dict) or duplex.get("data_plane") is not True:
                continue
            session = owners.get(request_id)
            if session is None or session in seen or session != duplex.get("session_id"):
                continue
            self.runtime.prefetch_vision_cpu(buffer)
            seen.add(session)
            self.selected.append((session, buffer))
            if len(self.selected) == self.limit:
                break

    def _prepare(self, session: str, buffer: dict) -> tuple[_Unit, list[Any]] | None:
        helper = self.runtime
        duplex = buffer["duplex"]
        key = helper._vision_prefetch_key(duplex)
        payload = duplex.get("payload")
        if key is None or not isinstance(payload, dict) or payload.get(INTERRUPTION_KEY):
            return None
        state = helper.sessions.get(session)
        if (
            state is None
            or state.encoder_error
            or state.audio_encoder_chunk_idx == 0
            or state.streaming_processor is None
            or state.prepared_append_identity != (key[1], key[2] - 1)
            or state.attempted_append_identity != state.prepared_append_identity
        ):
            return None
        try:
            waveform = helper._decode_audio_payload(payload)
            size = helper._streaming_chunk_size(state.streaming_processor)
        except (TypeError, ValueError):
            return None
        if not len(waveform) or len(state.audio_buffer) + len(waveform) < size:
            return None
        frames = payload.get("video_frames") or []
        prepared: list[Any] = []
        if frames:
            if not isinstance(frames, list):
                return None
            ready_frames = helper._take_ready_early_vision_frames(key, tuple(frames), timeout=0.004)
            if ready_frames is None:
                return None
            prepared = ready_frames
        chunk = np.concatenate((state.audio_buffer, waveform))[:size]
        return _Unit(state, key[1:], waveform, chunk, tuple(frames), duplex_input_work(buffer)), prepared

    def launch(self) -> None:
        """Enqueue E(n+1) once PD(n) has been submitted, before sampling synchronizes."""
        import torch

        from .stage0 import EncoderRequestError, _MiniCPMO45AudioEncodeRequest

        selected, self.selected = self.selected, []
        # Charge only unconsumed work. Never take a frame or advance audio for a slot we cannot keep.
        room = self.limit - len(self.pending)
        if not selected or room <= 0:
            return
        batch = [row for session, buf in selected[:room] if (row := self._prepare(session, buf)) is not None]
        if not batch:
            return
        helper = self.runtime
        start = time.monotonic_ns()
        with torch.inference_mode(), self.copy_stream:
            frames = [frame for _, prepared in batch for frame in prepared]
            if frames:
                encoded = helper._encode_processed_vision_batch(frames)
                if encoded is None or len(encoded) != len(frames):
                    return
                offset = 0
                for unit, prepared in batch:
                    if prepared:
                        unit.vision = encoded[offset : offset + len(prepared)]
                        offset += len(prepared)
            requests = []
            active = []
            for unit, _ in batch:
                state = unit.state
                try:
                    feature = helper._streaming_audio_feature(
                        unit.chunk, state.audio_encoder_chunk_idx, state.streaming_processor
                    )
                except Exception as exc:
                    state.encoder_error = str(exc) or "MiniCPM-o streaming feature preparation failed"
                    continue
                active.append(unit)
                requests.append(_MiniCPMO45AudioEncodeRequest(feature, state))
            if not requests:
                return
            try:
                embeddings = helper._stage_audio_embeddings_batch(requests)
            except EncoderRequestError as exc:
                for unit in active:
                    unit.state.encoder_error = str(exc) or "MiniCPM-o pipelined streaming audio failed"
                return
            ready = self.copy_stream.record_event()
        end = time.monotonic_ns()
        for unit, embedding in zip(active, embeddings, strict=True):
            if embedding is None:
                unit.state.encoder_error = "MiniCPM-o pipelined streaming audio returned empty"
                continue
            unit.audio, unit.ready = embedding, ready
            self.pending[unit.state.session_id] = unit
            if unit.work is not None:
                unit.work.spans.add((start, end))

    def vision(self, duplex: dict) -> list[list[torch.Tensor]] | None:
        key = self.runtime._vision_prefetch_key(duplex)
        if key is None:
            return None
        unit = self.pending.get(key[0])
        if unit is None or unit.identity != key[1:] or unit.vision is None:
            return None
        if self.runtime.sessions.get(key[0]) is not unit.state:
            return None
        payload = duplex.get("payload")
        frames = payload.get("video_frames") if isinstance(payload, dict) else None
        return unit.vision if isinstance(frames, list) and tuple(frames) == unit.frames else None

    def release(self, session_id: str) -> None:
        self.pending.pop(session_id, None)
        if not self.runtime.sessions and self.hits:
            logger.info("MiniCPM-o encoder lookahead drained after %d reused units", self.hits)

    def consume(
        self,
        state: _MiniCPMO45Stage0SessionState,
        identity: tuple[int | None, int | None],
        waveform: np.ndarray | None,
        *,
        encoded_frames: Any = None,
        has_unencoded_frames: bool = False,
        first_audio: tuple[int, torch.Tensor] | None = None,
    ) -> tuple[int, torch.Tensor] | None:
        unit = self.pending.pop(state.session_id, None)
        if unit is None or unit.state is not state:
            return first_audio
        if (
            waveform is None
            or unit.identity != identity
            or not np.array_equal(unit.waveform, waveform)
            or unit.vision is not encoded_frames
            or has_unencoded_frames
        ):
            state.encoder_error = "MiniCPM-o pipelined input no longer matches the accepted append"
            return first_audio
        import torch

        assert unit.ready is not None and unit.audio is not None
        owner = torch.accelerator.current_stream(self.runtime.decoder_device)
        owner.wait_event(unit.ready)
        unit.audio.record_stream(owner)
        for blocks in unit.vision or ():
            for block in blocks:
                block.record_stream(owner)
        self.hits += 1
        if self.hits == 1 or self.hits % 500 == 0:
            logger.info("MiniCPM-o reused %d pipelined encoder units", self.hits)
        return (len(unit.chunk), unit.audio)
