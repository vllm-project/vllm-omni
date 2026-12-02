# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Same-worker acoustic batches, using the upstream bounded synthesis job."""

import logging
import math
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from functools import partial

import torch

from .batched_nar import BatchedCachedNAR
from .yue2 import (
    CODEC_OFFSET,
    CODEC_SIZE,
    CONTEXT,
    ODE_STEPS,
    SAMPLE_RATE,
    VAE_CORE_FRAMES,
    VAE_HALO_FRAMES,
    CachedNAR,
    _SynthesisJob,
    _SynthesisQueue,
    chunk_ranges,
    song_chunks,
)

logger = logging.getLogger(__name__)


def decode_tiles_iter(vae, latents, batch_size, core_frames=VAE_CORE_FRAMES, cancelled=None):
    """Batch equal-shaped halo windows, then scatter their exact output cores.

    No padding, cross-song concatenation, or wait to fill a batch. A batch may
    contain tiles from the same song or different songs already in this job.
    """
    if core_frames < 1 or batch_size < 1 or VAE_HALO_FRAMES < vae.required_halo(core_frames):
        raise ValueError("Invalid VAE tile size, batch size, or insufficient halo")
    cancelled = cancelled if cancelled is not None else set()
    waves, buckets = [], defaultdict(list)
    for index, latent in enumerate(latents):
        z = vae._latent(latent.T.unsqueeze(0), check_finite=False)
        frames = z.shape[-1]
        total = vae.natural_output_length(frames)
        wave = z.new_zeros((vae.config.audio_channels, total), dtype=torch.float32)
        waves.append(wave)
        for start in range(0, frames, core_frames):
            end = min(frames, start + core_frames)
            left, right = max(0, start - VAE_HALO_FRAMES), min(frames, end + VAE_HALO_FRAMES)
            ratio = vae.config.downsampling_ratio
            a, b = start * ratio, min(end * ratio, total)
            buckets[right - left].append((index, z[..., left:right], a, b, (start - left) * ratio))
    for tasks in buckets.values():
        while tasks:
            batch, tasks = tasks[:batch_size], tasks[batch_size:]
            batch = [task for task in batch if task[0] not in cancelled]
            if not batch:
                continue
            tiles = batch[0][1] if len(batch) == 1 else torch.cat([task[1] for task in batch])
            decoded = vae.decode(tiles, check_finite=False)
            for row, (index, _, a, b, crop_start) in enumerate(batch):
                crop = decoded[row, :, crop_start : crop_start + b - a]
                if crop.shape[-1] != b - a:
                    raise RuntimeError("VAE tile did not cover its output core")
                waves[index][:, a:b].copy_(crop)
            yield
    return waves


@dataclass
class _DenoiseSlot:
    state: object
    chunks: list
    page_slot: int
    index: int = 0
    evaluation: int = 0
    run_alone: bool = False
    value: torch.Tensor | None = None
    midpoint: torch.Tensor | None = None
    engine: CachedNAR | None = None
    pieces: list = field(default_factory=list)

    @property
    def view(self):
        return self.state.first_chunk_kv


def _midpoint_times():
    return tuple(
        math.log(t / (1 - t)) if t < 1 else 20.0
        for t in (1 - index / (2 * ODE_STEPS) for index in range(2 * ODE_STEPS))
    )


class ContinuousSynthesisQueue(_SynthesisQueue):
    """Keep running rows and admit ready songs into free velocity slots."""

    _times = _midpoint_times()

    def __init__(self, model, nar_batch_size, vae_batch_size, tile_frames, batch_wait_ms=0, batch_max_tokens=0):
        if (
            isinstance(batch_wait_ms, bool)
            or not isinstance(batch_wait_ms, (int, float))
            or not math.isfinite(batch_wait_ms)
            or batch_wait_ms < 0
        ):
            raise ValueError("YuE2 NAR batch wait must be finite nonnegative milliseconds")
        if isinstance(batch_max_tokens, bool) or not isinstance(batch_max_tokens, int) or batch_max_tokens < 0:
            raise ValueError("YuE2 NAR batch token budget must be a nonnegative integer")
        super().__init__(nar_batch_size=nar_batch_size)
        self.batch_wait_s = batch_wait_ms / 1000
        self.batch_max_tokens = batch_max_tokens
        self.model = model
        self.context = min(getattr(model, "max_position_embeddings", CONTEXT), CONTEXT)
        self.nar_batch_size = nar_batch_size
        self.vae_batch_size = vae_batch_size
        self.tile_frames = tile_frames
        self.members = []
        self.ready = {}
        self.retired: set[str] = set()
        self.slots = [None] * self.nar_batch_size
        self.token_reservation: str | None = None
        self.packed = {}
        self.inflight = deque()
        self.releasing = []
        self.vae_waiting = deque()
        self.nar_tail = {}
        self.completed_borrowers = set()
        self.nar_failures = []

    def submit(self, state):
        codec = [token - CODEC_OFFSET for token in state.history]
        if not codec or min(codec) < 0 or max(codec) >= CODEC_SIZE:
            self.ready[state.request_id] = self._payload(torch.zeros((2, 0)), True, state.truncated)
            return
        if self.batch_max_tokens or state.first_chunk_kv is None:
            try:
                ranges = chunk_ranges(len(codec), len(state.prefix_ids), self.context)
            except ValueError:
                self.ready[state.request_id] = self._payload(torch.zeros((2, 0)), True, state.truncated)
                return
            # Both conditioning and NAR contain the chunk's codec frames.
            state.acoustic_batch_tokens = len(state.prefix_ids) + 2 * max(b - a for a, b in ranges) + 3
        # The runner pumps once after all rows in this AR step are submitted.
        state.acoustic_ready_at = time.monotonic()
        self.waiting.append(state)

    @staticmethod
    def _payload(audio, failed, truncated):
        return {
            # Native output transport may outlive this job. Do not export
            # views of its shared pinned batch buffer to another request.
            "audio": audio.clone(memory_format=torch.contiguous_format),
            "sr": torch.tensor(SAMPLE_RATE, dtype=torch.int32),
            "meta.error": torch.tensor(int(failed)),
            "meta.truncated": torch.tensor(int(truncated)),
        }

    def poll(self, *, report_progress: bool = False):
        submitted = self.pump()
        ready, self.ready = self.ready, {}
        return (ready, submitted) if report_progress else ready

    def _admit(self):
        running = [slot for slot in self.slots if slot is not None]
        if not self.waiting or len(running) == len(self.slots):
            return
        if not running and len(self.waiting) < len(self.slots):
            if time.monotonic() < self.waiting[0].acoustic_ready_at + self.batch_wait_s:
                return
        temporary_tokens = sum(slot.state.acoustic_batch_tokens for slot in running if slot.view is None)
        private_blocked = False
        tokens = 0
        if self.batch_max_tokens:
            for slot in running:
                chunk = slot.chunks[slot.index]
                tokens += len(chunk.ar_tokens) + len(chunk.noise) + 2
        for index, slot in enumerate(self.slots):
            if slot is not None:
                continue
            oldest_token_blocked = None
            for candidate in self.waiting:
                if private_blocked and candidate.first_chunk_kv is None:
                    continue
                cost = candidate.acoustic_batch_tokens if self.batch_max_tokens else 0
                if tokens and tokens + cost > self.batch_max_tokens > 0:
                    if self.token_reservation == candidate.request_id:
                        return
                    if oldest_token_blocked is None:
                        oldest_token_blocked = candidate.request_id
                    if candidate.first_chunk_kv is None:
                        private_blocked = True
                    continue
                if candidate.first_chunk_kv is None:
                    if candidate.acoustic_batch_tokens + temporary_tokens > self.context:
                        private_blocked = True
                        continue
                self.waiting.remove(candidate)
                if self.token_reservation == candidate.request_id:
                    self.token_reservation = None
                try:
                    chunks = song_chunks(
                        candidate.prefix_ids,
                        [t - CODEC_OFFSET for t in candidate.history],
                        candidate.constants.seed,
                        context=self.context,
                    )
                except ValueError:
                    self.ready[candidate.request_id] = self._payload(torch.zeros((2, 0)), True, candidate.truncated)
                    break
                self.slots[index] = _DenoiseSlot(candidate, chunks, index)
                if oldest_token_blocked is not None and self.token_reservation is None:
                    self.token_reservation = oldest_token_blocked
                if candidate.first_chunk_kv is None:
                    temporary_tokens += candidate.acoustic_batch_tokens
                tokens += cost
                break

    def _prepare(self, slot):
        chunk = slot.chunks[slot.index]
        view = slot.view

        weight = next(self.model.vae2llm.parameters())
        if view is not None:
            view.wait_ready()
        device = weight.device
        engine = CachedNAR(
            self.model,
            chunk,
            self.graph_pool.handle(device),
            paged_kv=view,
            graph_pool_obj=self.graph_pool,
        )
        return engine, chunk.noise.to(device=device, dtype=engine.dtype, non_blocking=True)

    def _retire(self, *items, request_id=None):
        if not items and request_id is None:
            return
        event = torch.cuda.Event()
        event.record(self.stream())
        self.releasing.append((event, items, request_id))

    def _velocity_step(self, rows):
        for slot in rows:
            if slot.engine is None:
                slot.engine, slot.value = self._prepare(slot)
        members = tuple((slot.state.request_id, slot.index) for slot in rows)
        paged = all(slot.view is not None for slot in rows)
        layout = paged
        previous, engine = self.packed.get(layout, ((), None))
        if members != previous:
            if engine is not None:
                self._retire(engine)
            self.packed.pop(layout, None)
            engine = BatchedCachedNAR(
                self.model,
                [slot.chunks[slot.index] for slot in rows],
                self.graph_pool.handle(rows[0].value.device) if rows[0].value.is_cuda else None,
                paged_views=[slot.engine.paged_kv for slot in rows] if paged else None,
                graph_pool_obj=self.graph_pool if paged else None,
            )
            for _ in engine.prefill_iter(prepared=[slot.engine for slot in rows]):
                pass
            self.packed[layout] = (members, engine)
        inputs = [slot.value if slot.evaluation % 2 == 0 else slot.midpoint for slot in rows]
        times = [self._times[slot.evaluation] for slot in rows]
        outputs = engine.velocity(inputs, times).split(engine.lengths)
        # Consume graph-owned output on the synthesis stream before another
        # replay. Only the new, eagerly allocated ODE state survives this call.
        for slot, velocity in zip(rows, outputs, strict=True):
            if slot.evaluation % 2 == 0:
                if slot.midpoint is None:
                    slot.midpoint = torch.empty_like(slot.value)
                torch.sub(slot.value, velocity * (0.5 / ODE_STEPS), out=slot.midpoint)
            else:
                slot.value.sub_(velocity * (1.0 / ODE_STEPS))
            slot.evaluation += 1

    def _drop_packed(self, slot):
        layout = slot.view is not None
        if layout in self.packed:
            _, engine = self.packed.pop(layout)
            self._retire(engine)

    def _collect_chunks(self):
        for index, slot in enumerate(self.slots):
            if slot is None or slot.evaluation != 2 * ODE_STEPS:
                continue
            self._drop_packed(slot)
            if slot.engine is not None:
                self._retire(slot.engine)
            slot.pieces.append(slot.value.float())
            slot.index += 1
            slot.engine = slot.value = slot.midpoint = None
            slot.evaluation = 0
            if slot.index == len(slot.chunks):
                if slot.view is not None:
                    self.completed_borrowers.add(slot.state.request_id)
                self.vae_waiting.append((slot.state, slot.pieces))
                self._release_slot(index)

    def _release_slot(self, index):
        self.slots[index] = None

    def _decode_song(self, pieces, keep):
        latent = pieces[0] if len(pieces) == 1 else torch.cat(pieces)
        keep.append(latent)
        vae = self.model._vae_model(latent.device)
        waves = yield from decode_tiles_iter(vae, [latent], self.vae_batch_size, self.tile_frames)
        return waves[0]

    def _pump_vae(self):
        submitted = False
        if self.active is not None:
            before = self.active.submitted_work
            done = self.active.done()
            submitted = before != self.active.submitted_work
            if not done:
                return submitted
            if self.active.error is not None:
                if self.active.event is None:
                    self.active._record_completion()
                    submitted = True
                if not self.active.event.query():
                    return submitted
            state = self.members.pop()
            audio, failed = self.active.finish()
            self.ready[state.request_id] = self._payload(audio, failed, state.truncated)
            self.active = None
        if self.vae_waiting:
            state, pieces = self.vae_waiting.popleft()
            self.members = [state]
            self.active = _SynthesisJob(state.request_id, partial(self._decode_song, pieces))
            self._start_job(self.active)
            submitted |= self.active.submitted_work > 0
        return submitted

    def pump(self) -> bool:
        for entry in self.releasing[:]:
            event, items, request_id = entry
            if event.query():
                for item in items:
                    item.close()
                if request_id is not None:
                    self.retired.add(request_id)
                self.releasing.remove(entry)
        for state in self.nar_failures[:]:
            if state.request_id not in self.nar_tail or self.nar_tail[state.request_id].query():
                self.ready[state.request_id] = self._payload(torch.zeros((2, 0)), True, state.truncated)
                self.nar_failures.remove(state)
        for rid, event in list(self.nar_tail.items()):
            if event.query():
                del self.nar_tail[rid]
                if rid in self.completed_borrowers:
                    self.completed_borrowers.remove(rid)
                    self.retired.add(rid)
        while self.inflight and self.inflight[0].query():
            self.inflight.popleft()
        submitted = self._pump_vae()
        if len(self.inflight) >= _SynthesisJob.MAX_INFLIGHT:
            return submitted
        self._admit()
        rows = [slot for slot in self.slots if slot is not None]
        if not rows:
            return submitted
        # Packed attention requires a single backing store. If both stores
        # are present, interleave them so both groups make forward progress.
        paged = [slot for slot in rows if not slot.run_alone and slot.view is not None]
        chunk_owned = [slot for slot in rows if not slot.run_alone and slot.view is None]
        groups = [group for group in (paged, chunk_owned) if group]
        groups.extend([slot] for slot in rows if slot.run_alone)
        with torch.cuda.stream(self.stream()), torch.inference_mode():
            for group in groups:
                progress = [slot.evaluation for slot in group]
                try:
                    self._velocity_step(group)
                except (RuntimeError, ValueError) as error:
                    logger.exception("YuE2 continuous NAR batch failed")
                    self._drop_packed(group[0])
                    if (
                        len(group) > 1
                        and isinstance(error, (torch.OutOfMemoryError, ValueError))
                        and progress == [slot.evaluation for slot in group]
                    ):
                        for slot in group:
                            slot.run_alone = True
                        continue
                    for index, slot in enumerate(self.slots):
                        if any(slot is member for member in group):
                            if slot.engine is not None:
                                self._retire(slot.engine)
                            # Delivery of failure also releases the scheduler's
                            # lease, so wait for the recorded event first.
                            self.nar_failures.append(slot.state)
                            self._release_slot(index)
            self._collect_chunks()
            event = torch.cuda.Event()
            event.record(self.stream())
            self.inflight.append(event)
            self.nar_tail.update((slot.state.request_id, event) for slot in rows)
        return True

    def cancel_request(self, request_id) -> bool:
        if self.token_reservation == request_id:
            self.token_reservation = None
        self.completed_borrowers.discard(request_id)
        if any(retiring == request_id for _, _, retiring in self.releasing):
            return False
        self.nar_failures[:] = [state for state in self.nar_failures if state.request_id != request_id]
        self.vae_waiting = deque(
            (state, pieces) for state, pieces in self.vae_waiting if state.request_id != request_id
        )
        for index, slot in enumerate(self.slots):
            if slot is not None and slot.state.request_id == request_id:
                self._release_slot(index)
                self._drop_packed(slot)
                self.nar_tail.pop(request_id, None)
                self._retire(*([slot.engine] if slot.engine is not None else []), request_id=request_id)
                return False
        self.waiting[:] = [state for state in self.waiting if state.request_id != request_id]
        self.ready.pop(request_id, None)
        if self.active is not None and self.members[0].request_id == request_id:
            self.active.cancel()
            self.active = None
            self.members.clear()
        event = self.nar_tail.pop(request_id, None)
        if event is not None and not event.query():
            self.releasing.append((event, (), request_id))
            return False
        return True
