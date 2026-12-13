# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Single-worker MRT3 Base. One scheduler append clocks one codec frame."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import torch
from safetensors import safe_open
from torch import Tensor, nn
from vllm.config import VllmConfig

from vllm_omni.model_executor.models.model_local_kv import ModelLocalKVScope, ModelLocalKVSpec, RowDriver
from vllm_omni.platforms import current_omni_platform
from vllm_omni.utils.device_copy import index_to_device, to_device_nonblocking

from .codec import StreamingSpectroStream
from .constants import (
    ATTENTION_WINDOW,
    AUDIO_CHANNELS,
    CODEBOOK_SIZE,
    CONTROL_WIDTH,
    DEFAULT_TOP_K,
    LOOKAHEAD_BYTES,
    OUTPUT_CODEBOOKS,
    SAMPLES_PER_FRAME,
    STFT_HOP,
)
from .depthformer import Depthformer
from .weights import CHECKPOINT, Weights, resource

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache

    from .model_state import MagentaRT3ModelState


class _Graph(Protocol):
    def replay(self) -> None: ...


FrameInputs = tuple[Tensor, Tensor, Tensor, Tensor, Tensor]


@dataclass
class Session:
    slot: int
    generator: torch.Generator
    previous_pcm: bytes
    epoch: int
    seq: int
    position: int = 0


class MagentaRT3ForConditionalGeneration(nn.Module):
    have_multimodal_outputs = True
    omni_pooler_payload_include_hidden = False
    resume_streaming_rows_in_place = True
    requires_full_prefix_cached_hidden_states = False

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        self.vllm_config = vllm_config
        cfg = vllm_config.model_config
        self.config = cfg.hf_config
        parallel = vllm_config.parallel_config
        if (parallel.tensor_parallel_size, parallel.pipeline_parallel_size) != (1, 1):
            raise ValueError("MRT3 requires a single GPU per replica")
        if cfg.dtype is not torch.float32 or cfg.quantization is not None:
            raise ValueError("MRT3 requires an unquantized FP32 checkpoint for parity")
        if cfg.session_mode != "duplex" or vllm_config.speculative_config is not None:
            raise ValueError("MRT3 requires duplex MRv2 and no speculative decoding")
        if vllm_config.cache_config.enable_prefix_caching or vllm_config.scheduler_config.async_scheduling:
            raise ValueError("MRT3 requires prefix caching and async scheduling off")
        self.capacity = vllm_config.scheduler_config.max_num_seqs
        max_sessions = int(getattr(cfg, "duplex_max_sessions", 1) or 1)
        if max_sessions > self.capacity:
            raise ValueError("MRT3 max_sessions must not exceed max_num_seqs")
        if (self.config.hidden_size, self.config.vocab_size) != (3072, 12294):
            raise ValueError("MRT3 Base requires hidden_size=3072 and vocab_size=12294")
        weights = Weights(cfg.dtype)
        self.codec = StreamingSpectroStream(weights, self.capacity)
        self.lm = Depthformer(weights, self.capacity)
        self._weight_targets = weights.resolve(self)
        self.sessions: dict[str, Session] = {}
        self.free = list(reversed(range(self.capacity)))
        self.graphs: dict[int, tuple[_Graph, FrameInputs, tuple[Tensor, Tensor]]] = {}
        self.audio: Tensor | None = None
        self.audio_rows: list[int] = []

    def _allocate_slot(self, request_id: str) -> int:
        if not self.free:
            raise RuntimeError(
                f"MRT3 session capacity exhausted: active={len(self.sessions)} "
                f"capacity={self.capacity} request={request_id}"
            )
        return self.free.pop()

    def model_local_kv_specs(self) -> list[ModelLocalKVSpec]:
        return [
            ModelLocalKVSpec(
                name="mrt3_stream",
                layers=30,
                kv_heads=24,
                head_dim=128,
                dtype=self.lm.head.dtype,
                physical_capacity_positions=ATTENTION_WINDOW + 1,
                capacity_source="50 past frames plus current",
                scope=ModelLocalKVScope.MODEL,
                rows=RowDriver.MAX_NUM_SEQS,
                allocation_note="Preallocated encoder, temporal self and cross KV rings",
            ),
            ModelLocalKVSpec(
                name="mrt3_depth",
                layers=6,
                kv_heads=8,
                head_dim=128,
                dtype=self.lm.head.dtype,
                physical_capacity_positions=OUTPUT_CODEBOOKS,
                capacity_source="12 RVQ levels",
                scope=ModelLocalKVScope.MODEL,
                rows=RowDriver.MAX_NUM_SEQS,
                allocation_note="Depth scratch overwritten within each frame",
            ),
        ]

    def load_weights(self, weights: Iterable[tuple[str, Tensor]]) -> set[str]:
        # The default loader's lazy root glob does not cover checkpoints/.
        cfg = self.vllm_config.model_config
        if self.sessions:
            raise RuntimeError("Drain MRT3 streams before replacing weights")
        path = resource(cfg.model, CHECKPOINT, cfg.revision, self.vllm_config.load_config.download_dir)
        self.release_auxiliary_graphs()
        with safe_open(path, framework="pt", device="cpu") as f:
            Weights.load_into(self, self._weight_targets, ((key, f.get_tensor(key)) for key in f.keys()))
        self.codec.prepare()
        return set(dict(self.named_parameters()))

    def _apply(self, fn: Callable[[Tensor], Tensor], recurse: bool = True):
        if self.sessions:
            raise RuntimeError("Drain MRT3 streams before moving the model")
        self.release_auxiliary_graphs()
        return super()._apply(fn, recurse=recurse)

    def _frame(
        self, pcm: Tensor, controls: Tensor, slots: Tensor, positions: Tensor, noise: Tensor
    ) -> tuple[Tensor, Tensor]:
        with self._parity_precision():
            audio = self.codec.encode(pcm, slots)
            hidden, codes = self.lm.step(audio, controls, slots, positions, noise)
            return hidden, self.codec.decode(codes, slots, positions == 0)

    @contextmanager
    def _parity_precision(self) -> Iterator[None]:
        old_cudnn = torch.backends.cudnn.allow_tf32
        old_matmul = torch.get_float32_matmul_precision()
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        try:
            yield
        finally:
            torch.backends.cudnn.allow_tf32 = old_cudnn
            torch.set_float32_matmul_precision(old_matmul)

    def release_auxiliary_graphs(self) -> None:
        self.graphs.clear()
        self.audio = None
        self.audio_rows = []

    @torch.inference_mode()
    def capture_auxiliary_graphs(self) -> None:
        """Worker-owned warmup phase, after weights and before live sessions."""
        device = self.lm.head.device
        if device.type != "cuda" or self.graphs or self.vllm_config.model_config.enforce_eager:
            return
        if self.sessions:
            raise RuntimeError("Drain MRT3 streams before capturing graphs")
        for n in sorted(set(self.config.mrt3_graph_sizes)):
            if n < 1 or n > self.capacity:
                continue
            controls = torch.zeros(n, CONTROL_WIDTH, device=device, dtype=torch.float32)
            controls[:, -1] = DEFAULT_TOP_K
            inputs = (
                torch.zeros(n, SAMPLES_PER_FRAME + STFT_HOP, AUDIO_CHANNELS, device=device, dtype=torch.float32),
                controls,
                torch.arange(n, device=device),
                torch.zeros(n, dtype=torch.long, device=device),
                torch.zeros(n, OUTPUT_CODEBOOKS, CODEBOOK_SIZE, device=device, dtype=torch.float32),
            )
            self._frame(*inputs)
            graph_outputs: list[Tensor] = []
            graph = current_omni_platform.capture_graph(lambda: graph_outputs.extend(self._frame(*inputs)))
            if graph is not None:
                self.graphs[n] = graph, inputs, (graph_outputs[0], graph_outputs[1])
        slots = torch.arange(self.capacity, device=device)
        self.codec.reset(slots)
        self.lm.reset(slots)

    def _run(self, inputs: FrameInputs) -> tuple[Tensor, Tensor]:
        captured = self.graphs.get(len(inputs[0]))
        if captured is None:
            return self._frame(*inputs)
        graph, buffers, outputs = captured
        for buffer, value in zip(buffers, inputs, strict=True):
            buffer.copy_(value)
        graph.replay()
        return outputs

    def create_mrv2_model_state(
        self, vllm_config: VllmConfig, encoder_cache: EncoderCache | None, device: torch.device
    ) -> MagentaRT3ModelState:
        from .model_state import MagentaRT3ModelState

        return MagentaRT3ModelState(vllm_config, self, encoder_cache, device)

    def embed_input_ids(self, input_ids: Tensor) -> Tensor:
        return self.lm.head.new_zeros((input_ids.shape[0], self.config.hidden_size))

    def compute_logits(self, hidden_states: Tensor) -> Tensor:
        # Only used for vLLM's synthetic warmups; real draws occur inside the frame.
        return hidden_states.new_zeros((len(hidden_states), self.config.vocab_size), dtype=torch.float32)

    def forward(
        self,
        input_ids: Tensor | None,
        positions: Tensor,
        model_intermediate_buffer: Sequence[dict] | None = None,
        seq_token_counts: Sequence[int] | None = None,
        inputs_embeds: Tensor | None = None,
        intermediate_tensors: object = None,
    ) -> Tensor:
        """Emit only new PCM. The first append primes the reverse-causal STFT."""
        self.audio = None
        self.audio_rows = []
        token_rows = []
        device = positions.device
        hidden = self.lm.head.new_zeros((positions.shape[-1], self.config.hidden_size))
        active = []
        controls = []
        pcm = bytearray()
        rows = model_intermediate_buffer or ()
        counts = seq_token_counts if seq_token_counts is not None else [1] * len(rows)
        offset = 0
        for row, (info, count) in enumerate(zip(rows, counts, strict=False)):
            token_offset = offset
            offset += int(count)
            duplex = info.get("duplex")
            if not duplex:
                continue
            if count != 1:
                raise RuntimeError("Expected exactly one MRT3 frame per scheduled row")
            request = info["req_id"]
            raw = duplex["payload"]["audio"]
            epoch, seq = duplex["epoch"], duplex["seq"]
            session = self.sessions.get(request)
            if session is None or epoch > session.epoch:
                if session is not None:
                    self.on_requests_finished([request])
                generator = torch.Generator(device=device).manual_seed(duplex["seed"])
                self.sessions[request] = Session(self._allocate_slot(request), generator, raw, epoch, seq)
                continue
            if epoch < session.epoch or seq <= session.seq:
                continue
            pcm.extend(session.previous_pcm)
            pcm.extend(raw[:LOOKAHEAD_BYTES])
            session.previous_pcm = raw
            session.seq = seq
            active.append(session)
            controls.append(duplex["controls"])
            self.audio_rows.append(row)
            token_rows.append(token_offset)
        if not active:
            return hidden
        n = len(active)
        slots = index_to_device([s.slot for s in active], device)
        offsets = index_to_device([s.position for s in active], device)
        wave = torch.frombuffer(pcm, dtype=torch.float32).view(n, SAMPLES_PER_FRAME + STFT_HOP, AUDIO_CHANNELS)
        params = torch.tensor(controls, dtype=torch.float32, device="cpu")
        noise = torch.empty((n, OUTPUT_CODEBOOKS, CODEBOOK_SIZE), device=device, dtype=torch.float32)
        for dst, session in zip(noise.unbind(), active, strict=True):
            dst.exponential_(generator=session.generator).clamp_min_(torch.finfo(torch.float32).tiny)
            session.position += 1
        # -log(Exp(1)) is Gumbel. Generators follow requests, not graph slots.
        inputs = (
            to_device_nonblocking(wave, device),
            to_device_nonblocking(params, device),
            slots,
            offsets,
            noise.log_().neg_(),
        )
        features, self.audio = self._run(inputs)
        hidden.index_copy_(0, index_to_device(token_rows, device), features)
        return hidden

    def on_requests_finished(self, req_ids: Iterable[str]) -> None:
        released = [s.slot for rid in req_ids if (s := self.sessions.pop(rid, None)) is not None]
        if released:
            slots = index_to_device(released, self.lm.head.device)
            self.codec.reset(slots)
            self.lm.reset(slots)
            self.free.extend(released)
