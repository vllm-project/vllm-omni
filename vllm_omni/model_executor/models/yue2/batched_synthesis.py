# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Same-worker acoustic batches, using the upstream bounded synthesis job."""

import logging
import math
import time
from collections import defaultdict
from itertools import zip_longest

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
    _NARGraphPool,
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


class BatchedSynthesisQueue(_SynthesisQueue):
    """Run fixed FCFS batches through NAR and VAE in one synthesis job."""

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
        super().__init__()
        self._completion_events: list[torch.cuda.Event] = []
        # Two layout solvers can have live graphs in the same chunk round.
        self.paged_graph_pool = _NARGraphPool()
        self.waiting = []
        self.batch_wait_s = batch_wait_ms / 1000
        self.batch_max_tokens = batch_max_tokens
        self.model = model
        self.context = min(getattr(model, "max_position_embeddings", CONTEXT), CONTEXT)
        self.vae_batch_size = vae_batch_size
        self.tile_frames = tile_frames
        self.ready = {}
        self.retired: set[str] = set()
        self.nar_batch_size = nar_batch_size
        self.members = []
        self.cancelled = set()
        self.retrying = []
        self.nar_tail = {}
        self.nar_finished = False
        self.sizes = []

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

    def _work(self, keep):
        pieces = yield from self._denoise(keep)
        self.nar_finished = True
        event = torch.cuda.Event()
        for state in self.members:
            if state.first_chunk_kv is not None:
                self.nar_tail[state.request_id] = event
        yield event

        owners = [index for index, parts in enumerate(pieces) if parts]
        latents = [torch.cat(pieces[index]) if len(pieces[index]) > 1 else pieces[index][0] for index in owners]
        keep.extend(latents)
        vae = self.model._vae_model(latents[0].device)
        waves = yield from decode_tiles_iter(vae, latents, self.vae_batch_size, self.tile_frames)
        sizes = dict(zip(owners, (wave.shape[-1] for wave in waves), strict=True))
        self.sizes = [sizes.get(index, 0) for index in range(len(self.members))]
        return waves[0] if len(waves) == 1 else torch.cat(waves, dim=-1)

    def pump(self) -> bool:
        for rid, event in list(self.nar_tail.items()):
            if event.query():
                self.retired.add(rid)
                del self.nar_tail[rid]
        submitted = False
        if self.active is not None:
            job = self.active
            before = job.submitted_work
            if all(state.request_id in self.cancelled for state in self.members):
                job.cancelled = True
            elif not job.done():
                return job.submitted_work != before
            submitted = job.submitted_work != before
            if job.event is None:
                job._record_completion()
                submitted = True
            if not job.event.query():
                return submitted

            # After the NAR fence, borrowed pages may already have been returned.
            retry = (
                len(self.members) > 1
                and (job.error is None or isinstance(job.error, (torch.OutOfMemoryError, ValueError)))
                and (not self.nar_finished or all(state.first_chunk_kv is None for state in self.members))
            )
            audio, failed = job.finish()
            waves = [audio] * len(self.members) if failed else audio.split(self.sizes, dim=-1)
            retry = retry and failed
            for state, wave in zip(self.members, waves, strict=True):
                rid = state.request_id
                if rid in self.cancelled:
                    self.retired.add(rid)
                elif retry:
                    self.retrying.append(state)
                else:
                    self.ready[rid] = self._payload(wave, failed, state.truncated)
            self.active = None
            self.members = []
            self.cancelled.clear()
            self.sizes = []
            self.nar_finished = False
        self._admit()
        return submitted or (self.active is not None and self.active.submitted_work > 0)

    def poll(self, *, report_progress: bool = False):
        submitted = self.pump()
        ready, self.ready = self.ready, {}
        return (ready, submitted) if report_progress else ready

    def cancel_request(self, request_id) -> bool:
        if any(state.request_id == request_id for state in self.members):
            self.cancelled.add(request_id)
            return False
        self.waiting[:] = [state for state in self.waiting if state.request_id != request_id]
        self.retrying[:] = [state for state in self.retrying if state.request_id != request_id]
        self.ready.pop(request_id, None)
        return request_id not in self.nar_tail

    def _start_job(self, job: _SynthesisJob) -> None:
        job.completion_event_pool = self._completion_events
        job.start(self.stream())

    def _admit(self):
        if self.active is not None:
            return
        if self.retrying:
            self.members = [self.retrying.pop(0)]
        elif self.waiting:
            count, tokens, temporary_tokens = 0, 0, 0
            for state in self.waiting[: self.nar_batch_size]:
                cost = state.acoustic_batch_tokens if self.batch_max_tokens else 0
                temporary_cost = state.acoustic_batch_tokens if state.first_chunk_kv is None else 0
                if (count and self.batch_max_tokens and tokens + cost > self.batch_max_tokens) or (
                    temporary_tokens + temporary_cost > self.context
                ):
                    break
                count += 1
                tokens += cost
                temporary_tokens += temporary_cost
            if not count:
                return
            full = (
                count == self.nar_batch_size
                or count < len(self.waiting)
                or (self.batch_max_tokens and tokens >= self.batch_max_tokens)
            )
            if not full and time.monotonic() < self.waiting[0].acoustic_ready_at + self.batch_wait_s:
                return
            self.members = self.waiting[:count]
            del self.waiting[:count]
        else:
            return
        self.active = _SynthesisJob(self.members[0].request_id, self._work)
        self._start_job(self.active)

    def _denoise(self, keep):
        chunks = [
            song_chunks(
                state.prefix_ids,
                [token - CODEC_OFFSET for token in state.history],
                state.constants.seed,
                context=self.context,
            )
            for state in self.members
        ]
        pieces = [[] for _ in chunks]
        device = next(self.model.vae2llm.parameters()).device

        def solve(engine, owners):
            value = yield from engine.solve_iter(ODE_STEPS)
            for owner, piece in zip(owners, value.split(engine.lengths), strict=True):
                pieces[owner].append(piece)

        for row in zip_longest(*chunks):
            by_layout = defaultdict(list)
            for owner, chunk in enumerate(row):
                state = self.members[owner]
                if chunk is not None and state.request_id not in self.cancelled:
                    by_layout[state.first_chunk_kv is not None].append(owner)
            solvers = []
            engines = []
            for paged, owners in by_layout.items():
                # Another layout's prefill may yield before this engine binds.
                owners = [owner for owner in owners if self.members[owner].request_id not in self.cancelled]
                if not owners:
                    continue
                graph_pool = self.paged_graph_pool if paged else self.graph_pool
                pool = graph_pool.handle(device) if device.type == "cuda" else None
                engine = BatchedCachedNAR(
                    self.model,
                    [row[owner] for owner in owners],
                    pool,
                    paged_views=[self.members[owner].first_chunk_kv for owner in owners] if paged else None,
                )
                engines.append(engine)
                keep.append(engine)
                yield from engine.prefill_iter()
                solvers.append(solve(engine, owners))
            # Both layouts advance one evaluation per work unit with a scalar timestep.
            for _ in zip_longest(*solvers):
                yield
            if engines:
                event = torch.cuda.Event()
                event.record(self.stream())
                for engine in engines:
                    engine.last_use = event
        return pieces
