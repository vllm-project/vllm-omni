# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2025-2026 SGLang-Omni Team
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Request-owned incremental Qwen3-Omni vocoder state.

Modified for vLLM-Omni's request lifecycle and CUDA/NPU graph replay. Use the
vLLM model's loaded weights and activations. History tables and graph inputs
stay on device.
"""

from collections import defaultdict
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Protocol

import torch
import torch.nn.functional as F
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import apply_rotary_pos_emb
from vllm.logger import init_logger

logger = init_logger(__name__)

_NPU_WARMUP_ITERS = 3


class _ReplayGraph(Protocol):
    def replay(self) -> None: ...


def _ensure_npu_graph_runtime_ready() -> None:
    """Validate Ascend NPUGraph prerequisites and configure ACLNN Code2Wav runtime."""
    npu = getattr(torch, "npu", None)
    required = ("NPUGraph", "graph", "Stream", "stream", "current_stream", "synchronize")
    if npu is None or not all(hasattr(npu, name) for name in required):
        raise RuntimeError("Code2Wav incremental NPUGraph capture requires torch.npu graph and stream APIs.")
    from vllm_omni.platforms.npu.models.code2wav_graph import prepare_code2wav_graph_runtime

    prepare_code2wav_graph_runtime()


def _reset_npu_graph_best_effort(graph: object) -> None:
    """Reset a captured NPUGraph without masking an earlier error."""
    reset_fn = getattr(graph, "reset", None)
    if not callable(reset_fn):
        return
    try:
        reset_fn()
    except RuntimeError as error:
        logger.warning("Failed to reset Code2Wav NPUGraph during cleanup: %s", error)


@dataclass
class Replay:
    graph: _ReplayGraph
    codes: torch.Tensor
    slots: torch.Tensor
    starts: torch.Tensor
    output: torch.Tensor


class CodecStream:
    def __init__(self, capacity: int, first: int, steady: int):
        self.capacity = capacity
        self.first = first or steady
        self.steady = steady
        self.free = list(reversed(range(capacity)))
        self.owners: dict[str, tuple[int, int, int]] = {}
        self.tables: dict[object, torch.Tensor] = {}
        self.graphs: dict[tuple[bool, int], Replay] = {}
        self.batches = [1]
        self.calls = 0
        self.first_rows = self.continuation_rows = self.fallback_rows = 0

    def release_requests(self, request_ids):
        for rid in request_ids:
            state = self.owners.pop(rid, None)
            if state is not None:
                self.free.append(state[0])

    def _table(self, key, example, shape):
        table = self.tables.get(key)
        if table is None:
            table = self.tables[key] = example.new_zeros((self.capacity, *shape))
        return table

    def _history(self, key, x, keep, slots, cold, *, pad_cold=True):
        if not keep:
            return x
        table = self._table(key, x, (*x.shape[1:-1], keep))
        if cold:
            joined = F.pad(x, (keep, 0))
        else:
            joined = torch.cat((table.index_select(0, slots), x), dim=-1)
        table.index_copy_(0, slots, joined[..., -keep:].contiguous())
        return x if cold and not pad_cold else joined

    def _conv(self, module, x, slots, cold):
        frames = x.shape[-1]
        full = self._history(module, x, module.padding, slots, cold)
        return module.conv(full)[..., :frames]

    def _transpose(self, module, x, slots, cold):
        conv = module.conv
        if not module.right_pad:
            return conv(x)
        y = F.conv_transpose1d(x, conv.weight, stride=conv.stride)
        emitted = x.shape[-1] * conv.stride[0]
        overlap = self._table(module, y, (y.shape[1], module.right_pad))
        if not cold:
            y[..., : module.right_pad].add_(overlap.index_select(0, slots))
        overlap.index_copy_(0, slots, y[..., emitted:].contiguous())
        start = module.left_pad if cold else 0
        return y[..., start:emitted] + conv.bias[None, :, None]

    def _waveform(self, model, x, slots, cold):
        for transconv, block in model.upsample:
            x = self._transpose(transconv, x, slots, cold)
            hidden = self._conv(block.dwconv, x, slots, cold).transpose(1, 2)
            hidden = block.pwconv2(block.act(block.pwconv1(block.norm(hidden))))
            x = x + (hidden * block.gamma).transpose(1, 2)
        x = self._conv(model.decoder[0], x, slots, cold)
        for block in model.decoder[1:-2]:
            act, transconv, *units = block.block
            x = self._transpose(transconv, act(x), slots, cold)
            for unit in units:
                hidden = self._conv(unit.conv1, unit.act1(x), slots, cold)
                x = x + self._conv(unit.conv2, unit.act2(hidden), slots, cold)
        return self._conv(model.decoder[-1], model.decoder[-2](x), slots, cold).clamp(-1, 1)

    def decode(self, model, codes, slots, starts, cold):
        embedded = model.code_embedding(codes + model.code_offset)
        x = embedded.mean(1).to(embedded.dtype)
        transformer = model.pre_transformer
        window = transformer.window_size
        positions = starts[:, None] + torch.arange(x.shape[1], device=x.device)
        cos, sin = transformer.rotary_emb(x, positions)
        mask = None
        if not cold or x.shape[1] > window:
            before = 0 if cold else window - 1
            key_pos = starts[:, None, None] + torch.arange(-before, x.shape[1], device=x.device)
            distance = positions[:, :, None] - key_pos
            mask = ((key_pos >= 0) & (distance >= 0) & (distance < window))[:, None]
        for layer in transformer.layers:
            attn = layer.self_attn
            normed = layer.input_layernorm(x)
            shape = (*x.shape[:2], -1, attn.head_dim)
            q = attn.q_proj(normed).view(shape).transpose(1, 2)
            k = attn.k_proj(normed).view(shape).transpose(1, 2)
            v = attn.v_proj(normed).view(shape).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            k = self._history(attn.k_proj, k.transpose(-2, -1), window - 1, slots, cold, pad_cold=False)
            v = self._history(attn.v_proj, v.transpose(-2, -1), window - 1, slots, cold, pad_cold=False)
            k = k.transpose(-2, -1).contiguous()
            v = v.transpose(-2, -1).contiguous()
            y = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=mask,
                is_causal=mask is None,
                scale=attn.scaling,
                enable_gqa=attn.num_key_value_groups > 1,
            )
            y = y.transpose(1, 2).reshape(*x.shape[:2], -1)
            x = x + layer.self_attn_layer_scale(attn.o_proj(y))
            x = x + layer.mlp_layer_scale(layer.mlp(layer.post_attention_layernorm(x)))
        return self._waveform(model, transformer.norm(x).transpose(1, 2), slots, cold)

    def reset(self) -> None:
        npu_device = next(
            (replay.codes.device for replay in self.graphs.values() if replay.codes.device.type == "npu"),
            None,
        )
        try:
            if npu_device is not None:
                npu = getattr(torch, "npu", None)
                device_ctx = npu.device(npu_device) if npu is not None and hasattr(npu, "device") else nullcontext()
                with device_ctx:
                    if npu is not None and hasattr(npu, "synchronize"):
                        npu.synchronize()
                    for replay in self.graphs.values():
                        _reset_npu_graph_best_effort(replay.graph)
        finally:
            self.graphs.clear()
            self.tables.clear()
            self.release_requests(tuple(self.owners))

    @torch.inference_mode()
    def warmup(self, model, batch_sizes):
        if self.graphs or self.tables:
            self.reset()
        device = model.code_offset.device
        # Only capture common shapes. Other row counts are partitioned into
        # exact captured batches, without padding live slots with duplicate IDs.
        batches = sorted({1, *(int(n) for n in batch_sizes if 0 < int(n) <= min(8, self.capacity))}, reverse=True)
        if device.type == "npu":
            graphs = self._warmup_npu(model, device, batches)
        else:
            graphs = self._warmup_cuda(model, device, batches)
        self.batches = batches
        self.graphs = graphs
        logger.info(
            "Code2Wav incremental codec ready (%s): %d slots, %d graphs",
            device.type,
            self.capacity,
            len(self.graphs),
        )

    def _warmup_cuda(self, model, device: torch.device, batches: list[int]) -> dict[tuple[bool, int], Replay]:
        """Capture per-batch CUDA graphs for cold and steady incremental chunks."""
        pool = torch.cuda.graph_pool_handle()
        captured: dict[tuple[bool, int], Replay] = {}
        for cold in (True, False):
            frames = self.first if cold else self.steady
            for n in batches:
                codes = torch.zeros(n, model.config.num_quantizers, frames, dtype=torch.long, device=device)
                slots = torch.arange(n, device=device)
                starts = torch.full_like(slots, 0 if cold else self.first)
                cudnn = torch.backends.cudnn
                search = (
                    cudnn.flags(
                        enabled=cudnn.enabled,
                        benchmark=True,
                        benchmark_limit=10,
                        deterministic=cudnn.deterministic,
                        allow_tf32=cudnn.allow_tf32,
                    )
                    if model._cudnn_benchmark
                    else nullcontext()
                )
                with search:
                    self.decode(model, codes, slots, starts, cold)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=pool):
                    out = self.decode(model, codes, slots, starts, cold)
                captured[cold, n] = Replay(graph, codes, slots, starts, out)
        return captured

    def _warmup_npu(self, model, device: torch.device, batches: list[int]) -> dict[tuple[bool, int], Replay]:
        """Capture per-batch Ascend NPUGraphs and clear dummy warmup state in-place."""
        _ensure_npu_graph_runtime_ready()
        npu = getattr(torch, "npu")
        device_ctx = npu.device(device) if hasattr(npu, "device") else nullcontext()
        captured: dict[tuple[bool, int], Replay] = {}
        active_graph: object | None = None
        completed = False

        with device_ctx:
            pool = npu.graph_pool_handle() if hasattr(npu, "graph_pool_handle") else None
            capture_stream = npu.Stream(device=device)
            try:
                for cold in (True, False):
                    frames = self.first if cold else self.steady
                    for n in batches:
                        codes = torch.zeros(n, model.config.num_quantizers, frames, dtype=torch.long, device=device)
                        slots = torch.arange(n, device=device)
                        starts = torch.full_like(slots, 0 if cold else self.first)
                        capture_stream.wait_stream(npu.current_stream())
                        try:
                            with npu.stream(capture_stream):
                                for _ in range(_NPU_WARMUP_ITERS):
                                    self.decode(model, codes, slots, starts, cold)
                        finally:
                            npu.current_stream().wait_stream(capture_stream)
                        npu.synchronize()
                        graph = npu.NPUGraph()
                        active_graph = graph
                        try:
                            with (
                                npu.stream(capture_stream),
                                npu.graph(graph, stream=capture_stream, pool=pool),
                            ):
                                out = self.decode(model, codes, slots, starts, cold)
                        finally:
                            npu.current_stream().wait_stream(capture_stream)
                        npu.synchronize()
                        captured[cold, n] = Replay(graph, codes, slots, starts, out)
                        active_graph = None

                for table in self.tables.values():
                    table.zero_()
                if hasattr(npu, "empty_cache"):
                    npu.empty_cache()
                completed = True
            finally:
                if not completed:
                    try:
                        for replay in captured.values():
                            _reset_npu_graph_best_effort(replay.graph)
                        if active_graph is not None:
                            _reset_npu_graph_best_effort(active_graph)
                    finally:
                        self.tables.clear()
        return captured

    def run(self, model, codes, lengths, contexts, request_ids, chunk_seqs, segment_starts):
        output = [None] * len(lengths)
        groups = defaultdict(list)
        fallback = []
        metadata = zip(request_ids, chunk_seqs, lengths, contexts, segment_starts, strict=True)
        for row, (rid, seq, length, left, fresh) in enumerate(metadata):
            state = self.owners.get(rid)
            frames = length - left
            width = self.first if fresh else self.steady
            if fresh or state is None or state[1] != seq:
                self.release_requests((rid,))
                state = None
            if seq is not None and fresh and self.free and 0 < frames <= width:
                state = self.free.pop(), seq, 0
            if seq is None or state is None or not 0 < frames <= width:
                self.release_requests((rid,))
                fallback.append(row)
                continue
            slot, _, start = state
            self.owners[rid] = slot, seq + 1, start + frames
            groups[fresh].append((row, slot, start, left, frames))
        for cold, group in groups.items():
            pos = 0
            while pos < len(group):
                n = next(n for n in self.batches if n <= len(group) - pos)
                batch = group[pos : pos + n]
                replay = self.graphs[cold, n]
                # No host sync: the copy and graph are ordered on the caller's stream.
                # Copy directly into the graph inputs. Causal decoding never
                # observes the unused suffix of a terminal row before its cut.
                for i, (row, _, _, left, frames) in enumerate(batch):
                    replay.codes[i, :, :frames].copy_(codes[row, :, left : left + frames])
                # Pinned staging lets the queued copies outlive these locals.
                use_pinned = replay.slots.device.type in ("cuda", "npu")
                replay.slots.copy_(
                    torch.tensor([b[1] for b in batch], dtype=replay.slots.dtype, device="cpu", pin_memory=use_pinned),
                    non_blocking=use_pinned,
                )
                replay.starts.copy_(
                    torch.tensor([b[2] for b in batch], dtype=replay.starts.dtype, device="cpu", pin_memory=use_pinned),
                    non_blocking=use_pinned,
                )
                replay.graph.replay()
                # Preserve outputs across replays of the same shared graph pool.
                waves = replay.output.clone()
                trim = replay.codes.shape[-1] * model.total_upsample - waves.shape[-1]
                for i, (row, _, _, _, frames) in enumerate(batch):
                    output[row] = waves[i, :, : max(0, frames * model.total_upsample - trim)]
                    if frames < replay.codes.shape[-1]:
                        # A padded terminal chunk must never seed a later continuation.
                        self.release_requests((request_ids[row],))
                pos += n
        if fallback:
            values = model.chunked_decode_streaming(
                codes[fallback],
                [contexts[i] for i in fallback],
                [lengths[i] * model.config.num_quantizers for i in fallback],
            )
            for i, wave in zip(fallback, values, strict=True):
                output[i] = wave
        self.calls += 1
        self.first_rows += len(groups.get(True, ()))
        self.continuation_rows += len(groups.get(False, ()))
        self.fallback_rows += len(fallback)
        if self.calls == 1 or self.calls % 128 == 0:
            logger.info(
                "Code2Wav incremental codec batch %d: cumulative first=%d continuation=%d fallback=%d, active=%d",
                self.calls,
                self.first_rows,
                self.continuation_rows,
                self.fallback_rows,
                len(self.owners),
            )
        return output
