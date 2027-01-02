# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MRV2 owns request slots. Output snapshots own one step's latent boundary."""

from dataclasses import dataclass, replace
from threading import RLock

import numpy as np
import torch
from vllm.config.compilation import CUDAGraphMode

from vllm_omni.worker.model_states.omni_model_state import OmniModelState

from .vae import Decode, Pending, WindowDecoder


@dataclass(frozen=True)
class Window:
    start: int
    end: int
    left: int
    right: int

    def crop(self, audio: torch.Tensor, samples_per_frame: int) -> torch.Tensor:
        if audio.shape[-1] != (self.right - self.left) * samples_per_frame:
            raise ValueError("MsVAE returned an unexpected number of samples")
        return audio[..., (self.start - self.left) * samples_per_frame : (self.end - self.left) * samples_per_frame]


@dataclass(frozen=True)
class Step:
    end: int
    regular: tuple[Window, ...]


class LatentRing:
    """A new owner is created on slot reuse. Old snapshots never follow the slot."""

    def __init__(self, storage: torch.Tensor, core: int = 250, overlap: int = 50):
        if core <= 0 or overlap < 0 or len(storage) < core + overlap * 2:
            raise ValueError("Invalid latent ring dimensions")
        self.storage = storage
        self.core = core
        self.overlap = overlap
        self.generated_frames = self.submitted_frames = self.consumed_frames = 0
        self.closed = False
        self.cancelled = False
        self.last_read = None
        self.lock = RLock()

    def append(self, patch: torch.Tensor) -> Step:
        with self.lock:
            if self.closed:
                return Step(0, ())
            end = self.generated_frames + len(patch)
            oldest = max(0, self.consumed_frames - self.overlap)
            if end - oldest > len(self.storage):
                raise BufferError("GroovaMusic output queue exceeded its reserved latent capacity")
            offset = self.generated_frames % len(self.storage)
            first = min(len(patch), len(self.storage) - offset)
            self.storage[offset : offset + first].copy_(patch[:first])
            if first < len(patch):
                self.storage[: len(patch) - first].copy_(patch[first:])
            self.generated_frames = end
            ready = []
            while end >= self.submitted_frames + self.core + self.overlap:
                start = self.submitted_frames
                self.submitted_frames += self.core
                ready.append(
                    Window(
                        start, self.submitted_frames, max(0, start - self.overlap), self.submitted_frames + self.overlap
                    )
                )
            return Step(end, tuple(ready))

    def read(self, window: Window) -> torch.Tensor:
        offset = window.left % len(self.storage)
        length = window.right - window.left
        data = self.storage[offset : offset + length]
        if len(data) < length:
            data = torch.cat((data, self.storage[: length - len(data)]))
        return data

    def finish(self, step: Step) -> list[Window]:
        """Freeze writes before taking the tail. Never trust a later speculative end."""
        with self.lock:
            if self.closed:
                return []
            self.closed = True
            start = self.consumed_frames
            if not start <= step.end <= self.generated_frames:
                raise RuntimeError("Out-of-order GroovaMusic completion")
            self.submitted_frames = start
            self.generated_frames = step.end
            tail = []
            while start < step.end:
                end = min(start + self.core, step.end)
                tail.append(Window(start, end, max(0, start - self.overlap), min(step.end, end + self.overlap)))
                start = end
            self.submitted_frames = start
            return tail

    def consume(self, window: Window) -> None:
        with self.lock:
            if window.start != self.consumed_frames or window.end > self.submitted_frames:
                raise RuntimeError("Duplicate or out-of-order GroovaMusic window")
            self.consumed_frames = window.end

    def cancel(self):
        with self.lock:
            self.closed = True
            self.cancelled = True
            if self.last_read is not None:
                torch.cuda.current_stream(self.storage.device).wait_event(self.last_read)

    def snapshot_tail(self, window):
        with self.lock:
            if self.cancelled:
                return None
            owned = self.read(window).clone()
            if owned.is_cuda:
                self.last_read = torch.cuda.current_stream(owned.device).record_event()
            return owned


@dataclass
class AudioSnapshot:
    decoder: WindowDecoder
    rows: list[tuple[LatentRing, Step]]
    flags: torch.Tensor
    pending: list[Pending]

    def to_cpu(self, copy_stream, copy_tensor):
        return AudioSnapshot(self.decoder, self.rows, copy_tensor(self.flags), self.pending)

    @torch.inference_mode()
    def get_output(self):
        valid, ended = self.flags.tolist()
        chunks = [[] for _ in self.rows]
        for batch in self.pending:
            batch.collect(chunks, valid, self.decoder.samples_per_frame)
        tails = []
        for i, (ring, step) in enumerate(self.rows):
            if valid[i] and ended[i]:
                tails.extend(Decode(i, ring, w) for w in ring.finish(step))
        for batch in self.decoder.submit(tails, tail=True):
            batch.collect(chunks, valid, self.decoder.samples_per_frame)
        return [
            {"model_outputs": torch.cat(parts, dim=-1).contiguous(), "sr": torch.tensor(48000, dtype=torch.int32)}
            if parts
            else None
            for parts in chunks
        ]


@dataclass
class Batch:
    state: "GroovaMusicModelState"
    abc: bool
    indices: list[int]
    slots: torch.Tensor
    row_indices: torch.Tensor
    decode_mask: torch.Tensor
    last: torch.Tensor
    first: torch.Tensor
    keep: np.ndarray
    at_limit: torch.Tensor
    keep_gpu: torch.Tensor
    scores: torch.Tensor | None = None


class GroovaMusicModelState(OmniModelState):
    def __init__(self, vllm_config, model, encoder_cache, device):
        super().__init__(vllm_config, model, encoder_cache, device)
        cfg = model.config
        n = self.scheduler_config.max_num_seqs
        p = cfg.patch_size
        history = cfg.dit_config.cond_history_patches * p
        dtype = model.abc_head.weight.dtype
        self.feedback = torch.zeros(n, cfg.lm_config.hidden_size, device=device, dtype=dtype)
        self.history = torch.zeros(n, history, cfg.feat_dim, device=device, dtype=dtype)
        self.history_valid = torch.zeros(n, history, device=device, dtype=torch.bool)
        self.active = torch.zeros(n, device=device, dtype=torch.bool)
        capacity = 350 + (vllm_config.max_concurrent_batches + 1) * p
        self.storage = torch.empty(n, capacity, cfg.feat_dim, device=device, dtype=dtype)
        self.generators = {}
        self.rings = {}
        self.abc = {}
        self.snapshot = None

    def prepare_attn(self, input_batch, cudagraph_mode, *args, **kwargs):
        # Startup uses dummy runs, which bypass the runner-assisted replay hook.
        if self.model.capture_phase:
            tokens = input_batch.num_tokens
            bound = tokens if tokens > self.model.max_requests else 1
            input_batch = replace(input_batch, max_query_len=bound)
            cudagraph_mode = CUDAGraphMode.FULL
            kwargs["for_capture"] = True
        return super().prepare_attn(input_batch, cudagraph_mode, *args, **kwargs)

    def add_request(self, req_index, new_req_data):
        super().add_request(req_index, new_req_data)
        args = new_req_data.sampling_params.extra_args or {}
        self.abc[req_index] = args.get("groova_phase") == "abc"
        if not self.abc[req_index]:
            seed = new_req_data.sampling_params.seed
            self.generators[req_index] = torch.Generator(device=self.device).manual_seed(42 if seed is None else seed)
            self.rings[req_index] = LatentRing(self.storage[req_index])
            self.history[req_index].zero_()
            self.history_valid[req_index].zero_()
            self.feedback[req_index].zero_()
            self.active[req_index] = True

    def remove_request(self, req_index_or_id):
        i = self._resolve_req_index(req_index_or_id)
        self.abc.pop(i, None)
        self.generators.pop(i, None)
        ring = self.rings.pop(i, None)
        if ring is not None:
            ring.cancel()
        super().remove_request(req_index_or_id)

    def prepare_inputs(self, input_batch, req_states):
        inputs = super().prepare_inputs(input_batch, req_states)
        b = input_batch
        n = b.num_reqs
        indices = b.idx_mapping_np[:n].tolist()
        if not indices or not all(i in self.abc for i in indices):
            return inputs
        phases = {self.abc[i] for i in indices}
        if len(phases) != 1:
            raise RuntimeError("Mixed GroovaMusic phases in a single forward")
        prefill = b.is_prefilling_np[:n]
        counts = np.asarray(b.num_scheduled_tokens[:n])
        row = np.repeat(np.arange(n), counts)

        def upload(x):
            return torch.as_tensor(x, device="cpu").pin_memory().to(self.device, non_blocking=True)

        keep = self._sample_keep_mask(b).copy()
        inputs["groova_batch"] = Batch(
            self,
            phases.pop(),
            indices,
            b.idx_mapping[:n].long(),
            upload(row),
            upload(~prefill[row])[:, None],
            upload(counts.cumsum() - 1),
            upload(prefill),
            keep,
            upload(b.num_computed_tokens_np[:n] + counts + 1 >= req_states.max_seq_len[indices]),
            upload(keep),
        )
        return inputs

    def flow_noise(self, batch):
        # Draw both inputs before replay so graph selection and row order
        # cannot change a request's random stream.
        cfg = self.model.config
        noise = self.history.new_zeros(len(batch.indices), cfg.feat_dim, cfg.patch_size)
        length = self.history.size(1) if self.model.feat_decoder.noisy else 0
        jitter = self.history.new_zeros(len(batch.indices), cfg.feat_dim, length)
        for row, idx in enumerate(batch.indices):
            if batch.keep[row]:
                noise[row].normal_(generator=self.generators[idx])
                if length:
                    jitter[row].normal_(generator=self.generators[idx])
        return noise, jitter

    def commit(self, batch, patch, feedback, scores):
        slots = batch.slots
        self.valid = self.active.index_select(0, slots) & batch.keep_gpu
        width = patch.size(1)
        for storage, values in (
            (self.feedback, feedback),
            (self.history, patch),
            (self.history_valid, torch.ones(patch.shape[:2], device=self.device, dtype=torch.bool)),
        ):
            prev = storage.index_select(0, slots)
            if storage is not self.feedback:
                values = torch.cat([prev[:, width:], values], dim=1)
            mask = self.valid.view(-1, *([1] * (values.ndim - 1)))
            storage.index_copy_(0, slots, torch.where(mask, values, prev))
        rows = []
        jobs = []
        for i, idx in enumerate(batch.indices):
            ring = self.rings[idx]
            step = ring.append(patch[i]) if batch.keep[i] else Step(0, ())
            rows.append((ring, step))
            jobs.extend(Decode(i, ring, w) for w in step.regular)
            if step.end <= 11 * width:
                # Scalar assignment synchronizes the stream for a host-to-device copy.
                scores[i, 1].fill_(-torch.inf)
        batch.scores = scores
        self.rows = rows
        self.pending = self.model.decoder.submit(jobs)

    def postprocess_model_output(self, model_output, input_batch, req_states):
        batch = self.model.batch
        return model_output, ({"stop_logits": batch.scores} if batch is not None and not batch.abc else {})

    def post_sample(
        self, input_batch, text_hidden, sampled_token_ids, multimodal_outputs, mtp_batch_descriptor_dispatcher=None
    ):
        batch = self.model.batch
        if batch is None or batch.abc:
            return
        ended = self.valid & ((sampled_token_ids[: len(batch.indices), 0] == 1) | batch.at_limit)
        self.active.index_copy_(0, batch.slots, self.active.index_select(0, batch.slots) & ~ended)
        self.snapshot = AudioSnapshot(self.model.decoder, self.rows, torch.stack([self.valid, ended]), self.pending)

    def prepare_streaming_audio_output(self, input_batch, req_states, outputs):
        snapshot, self.snapshot = self.snapshot, None
        return snapshot
