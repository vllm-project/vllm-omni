# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2025-2026 SGLang-Omni Team
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Request-owned incremental Qwen3-Omni vocoder state.

Modified for vLLM-Omni's request lifecycle and CUDA graph replay. Use the vLLM
model's loaded weights and activations. History tables and graph inputs stay
on device.
"""

from __future__ import annotations

import weakref
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import apply_rotary_pos_emb
from vllm import envs
from vllm.logger import init_logger
from vllm.triton_utils import HAS_TRITON, triton

if TYPE_CHECKING:
    from vllm_omni.model_executor.models.qwen3_tts.tokenizer_12hz.streaming_decoder import StreamingCodecDecoder

logger = init_logger(__name__)

_CONV_KERNEL_SIZE = 7


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _default_rope_theta(cfg) -> float | None:
    theta: float | None = None
    for attr in ("rope_parameters", "rope_scaling"):
        params = getattr(cfg, attr, None)
        if params is None:
            continue
        if not isinstance(params, dict):
            return None
        rope_type = params.get("rope_type", params.get("type", "default"))
        if rope_type not in (None, "default"):
            return None
        if "rope_theta" in params and theta is None:
            theta = float(params["rope_theta"])
    if theta is None:
        legacy = getattr(cfg, "rope_theta", None)
        theta = float(legacy) if legacy is not None else 10000.0
    return theta


def _supports_time_major_stream(model) -> bool:
    if not HAS_TRITON or envs.VLLM_BATCH_INVARIANT or getattr(model, "_time_major_stack", None) is None:
        return False
    if model.code_offset.device.type != "cuda" or model.code_embedding.weight.dtype not in (
        torch.float32,
        torch.bfloat16,
        torch.float16,
    ):
        return False
    cfg = model.config
    transformer = model.pre_transformer
    if (
        cfg.num_attention_heads != cfg.num_key_value_heads
        or cfg.attention_bias
        or cfg.hidden_act != "silu"
        or getattr(cfg, "rms_norm_eps", None) is None
        or getattr(model, "total_upsample", None) is None
        or _default_rope_theta(cfg) is None
        or not _is_power_of_two(int(cfg.hidden_size))
        or int(transformer.window_size) <= 0
        or getattr(getattr(transformer, "norm", None), "weight", None) is None
    ):
        return False
    if not transformer.layers:
        return False
    for layer in transformer.layers:
        attn = getattr(layer, "self_attn", None)
        mlp = getattr(layer, "mlp", None)
        attn_scale = getattr(getattr(layer, "self_attn_layer_scale", None), "scale", None)
        mlp_scale = getattr(getattr(layer, "mlp_layer_scale", None), "scale", None)
        if (
            attn is None
            or mlp is None
            or getattr(getattr(layer, "input_layernorm", None), "weight", None) is None
            or getattr(getattr(layer, "post_attention_layernorm", None), "weight", None) is None
            or attn_scale is None
            or attn_scale.ndim != 1
            or mlp_scale is None
            or mlp_scale.ndim != 1
            or not all(hasattr(attn, proj) for proj in ("q_proj", "k_proj", "v_proj", "o_proj"))
            or not all(hasattr(mlp, proj) for proj in ("gate_proj", "up_proj", "down_proj"))
        ):
            return False
    head_dim = int(getattr(cfg, "head_dim", None) or transformer.layers[0].self_attn.head_dim)
    if not _is_power_of_two(head_dim) or head_dim < 2:
        return False
    for trans, block in model.upsample:
        tconv = trans.conv
        dw = block.dwconv.conv
        if (
            tconv.kernel_size[0] != tconv.stride[0]
            or trans.left_pad != 0
            or trans.right_pad != 0
            or dw.kernel_size[0] != _CONV_KERNEL_SIZE
            or dw.dilation[0] != 1
            or dw.stride[0] != 1
            or dw.groups != tconv.out_channels
            or not _is_power_of_two(tconv.out_channels)
        ):
            return False
    dec = model.decoder
    if len(dec) < 3:
        return False
    cin, cout = dec[0].conv, dec[-1].conv
    if (
        cin.kernel_size[0] != _CONV_KERNEL_SIZE
        or cin.stride[0] != 1
        or cin.dilation[0] != 1
        or cin.groups != 1
        or cout.kernel_size[0] != _CONV_KERNEL_SIZE
        or cout.stride[0] != 1
        or cout.dilation[0] != 1
        or cout.groups != 1
        or cout.out_channels != 1
    ):
        return False
    for blk in dec[1:-2]:
        _snake, trans, *units = blk.block
        tconv = trans.conv
        r = tconv.stride[0]
        if tconv.kernel_size[0] != 2 * r or trans.right_pad != r or not 0 <= trans.left_pad <= r:
            return False
        for u in units:
            c1, c2 = u.conv1.conv, u.conv2.conv
            if (
                c1.kernel_size[0] != _CONV_KERNEL_SIZE
                or c1.stride[0] != 1
                or c1.groups != 1
                or c2.kernel_size[0] != 1
                or c2.stride[0] != 1
                or c2.dilation[0] != 1
                or c2.groups != 1
            ):
                return False
    return True


@dataclass
class Replay:
    graph: torch.cuda.CUDAGraph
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
        self._tm_decoder: StreamingCodecDecoder | None = None
        self._tm_stack_ref: weakref.ReferenceType[object] | None = None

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

    def _clear_time_major_decoder(self) -> None:
        self._tm_decoder = None
        self._tm_stack_ref = None

    def _get_time_major_decoder(self, model, codes: torch.Tensor, cold: bool) -> StreamingCodecDecoder | None:
        if not codes.is_cuda or not _supports_time_major_stream(model):
            self._clear_time_major_decoder()
            return None
        stack = model._time_major_stack
        max_frames = max(self.first, self.steady, int(codes.shape[-1]))
        needs_rebuild = (
            self._tm_decoder is None
            or self._tm_stack_ref is None
            or self._tm_stack_ref() is not stack
            or self._tm_decoder.device != codes.device
            or self._tm_decoder.dtype != model.code_embedding.weight.dtype
            or (cold and not self.owners and max_frames > self._tm_decoder.max_frames)
        )
        if needs_rebuild:
            from vllm_omni.model_executor.models.qwen3_tts.tokenizer_12hz.streaming_decoder import (
                StreamingCodecDecoder,
            )

            window = int(model.pre_transformer.window_size)
            ring = max(StreamingCodecDecoder.RING, triton.next_power_of_2(window + max(1, max_frames)))
            theta = _default_rope_theta(model.config)
            self._tm_decoder = StreamingCodecDecoder(
                model,
                self.capacity,
                dtype=model.code_embedding.weight.dtype,
                has_rvq=False,
                ring_size=ring,
                extra_scratch_slot=False,
                rope_theta=theta,
            )
            self._tm_stack_ref = weakref.ref(stack)
        return self._tm_decoder

    def decode(self, model, codes, slots, starts, cold):
        """Decode ``codes`` ``[B, NQ, T]`` for ``slots`` at ``starts``; ``cold=True`` expects ``starts == 0``."""
        tm = self._get_time_major_decoder(model, codes, cold)
        if tm is not None:
            embedded = model.code_embedding(codes + model.code_offset)
            x_in = embedded.mean(1).to(embedded.dtype)
            wav = tm.forward_hidden(x_in, slots, starts, cold_trim=cold, initial=cold, per_request_igemm=True)
            return wav.to(tm.dtype).unsqueeze(1)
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
        self.graphs.clear()
        self.tables.clear()
        self._clear_time_major_decoder()
        self.release_requests(tuple(self.owners))

    @torch.inference_mode()
    def warmup(self, model, batch_sizes):
        device = model.code_offset.device
        # Only capture common shapes. Other row counts are partitioned into
        # exact captured batches, without padding live slots with duplicate IDs.
        self.batches = sorted({1, *(int(n) for n in batch_sizes if 0 < int(n) <= min(8, self.capacity))}, reverse=True)
        pool = torch.cuda.graph_pool_handle()
        for cold in (True, False):
            frames = self.first if cold else self.steady
            for n in self.batches:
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
                self.graphs[cold, n] = Replay(graph, codes, slots, starts, out)
        logger.info(
            "Code2Wav incremental codec ready: %d slots, %d graphs%s",
            self.capacity,
            len(self.graphs),
            " (time-major)" if self._tm_decoder is not None else "",
        )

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
                replay.slots.copy_(
                    torch.tensor([b[1] for b in batch], device="cpu", pin_memory=replay.slots.is_cuda),
                    non_blocking=True,
                )
                replay.starts.copy_(
                    torch.tensor([b[2] for b in batch], device="cpu", pin_memory=replay.starts.is_cuda),
                    non_blocking=True,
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
