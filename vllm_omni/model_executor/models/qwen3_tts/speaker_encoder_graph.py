# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from vllm.logger import init_logger

logger = init_logger(__name__)

DEFAULT_SPEAKER_ENCODER_GRAPH_BUCKETS: tuple[int, ...] = (384, 512, 768, 1024)


def reflect_index(length: torch.Tensor, width: int, pad: int) -> torch.Tensor:
    """Gather indices matching reflect padding around the first ``length`` frames."""
    pos = torch.arange(-pad, width + pad, device=length.device)
    idx = pos.abs()
    over = idx - (length - 1)
    idx = torch.where(over > 0, (length - 1) - over, idx)
    return idx.clamp(0, width - 1)


def tdnn_bucketed(block: nn.Module, x: torch.Tensor, indices: dict[int, torch.Tensor]) -> torch.Tensor:
    conv = block.conv
    pad = conv.dilation[0] * (conv.kernel_size[0] - 1) // 2
    if pad:
        x = x.index_select(2, indices[pad])
    return F.relu(F.conv1d(x, conv.weight, conv.bias, dilation=conv.dilation))


def masked_mean(x: torch.Tensor, mask_bool: torch.Tensor, length: torch.Tensor) -> torch.Tensor:
    zeroed = torch.where(mask_bool, x, x.new_zeros(()))
    acc_dtype = torch.promote_types(x.dtype, torch.float32)
    return (zeroed.sum(dim=2, keepdim=True, dtype=acc_dtype) / length.to(acc_dtype)).to(x.dtype)


def encode_ecapa_bucketed(
    encoder: nn.Module,
    mels_bwt: torch.Tensor,
    length: torch.Tensor,
    pads: tuple[int, ...],
) -> torch.Tensor:
    """Run ECAPATimeDelayNet on a fixed-width ``(1, W, mel_dim)`` buffer using exact length ``length``."""
    x = mels_bwt.transpose(1, 2)
    width = x.shape[2]
    indices = {p: reflect_index(length, width, p) for p in pads}
    mask_bool = (torch.arange(width, device=x.device) < length)[None, None, :]
    mask = mask_bool.to(x.dtype)

    x = tdnn_bucketed(encoder.blocks[0], x, indices)
    outs = []
    for layer in encoder.blocks[1:]:
        residual = x
        x = tdnn_bucketed(layer.tdnn1, x, indices)
        parts = list(torch.chunk(x, layer.res2net_block.scale, dim=1))
        out_parts = [parts[0]]
        for i, block in enumerate(layer.res2net_block.blocks, start=1):
            inp = parts[i] if i == 1 else parts[i] + out_parts[-1]
            out_parts.append(tdnn_bucketed(block, inp, indices))
        x = tdnn_bucketed(layer.tdnn2, torch.cat(out_parts, dim=1), indices)
        se = layer.se_block
        mean = masked_mean(x, mask_bool, length)
        x = x * torch.sigmoid(se.conv2(F.relu(se.conv1(mean)))) + residual
        outs.append(x)

    x = tdnn_bucketed(encoder.mfa, torch.cat(outs, dim=1), indices)
    asp = encoder.asp
    total = mask.sum(dim=2, keepdim=True)
    mean, std = asp._compute_statistics(x, mask / total)
    attn = torch.cat(
        [x, mean.unsqueeze(2).expand(-1, -1, width), std.unsqueeze(2).expand(-1, -1, width)],
        dim=1,
    )
    attn = asp.conv(torch.tanh(tdnn_bucketed(asp.tdnn, attn, indices)))
    attn = F.softmax(attn.masked_fill(~mask_bool, float("-inf")), dim=2)
    mean, std = asp._compute_statistics(x, attn)
    pooled = torch.cat((mean, std), dim=1).unsqueeze(2)
    return encoder.fc(pooled).squeeze(-1)


def collect_nonzero_pads(encoder: nn.Module) -> tuple[int, ...]:
    pads: set[int] = set()
    for m in encoder.modules():
        if isinstance(m, nn.Conv1d):
            p = m.dilation[0] * (m.kernel_size[0] - 1) // 2
            if p > 0:
                pads.add(p)
    return tuple(sorted(pads))


@dataclass
class CapturedBucket:
    graph: torch.cuda.CUDAGraph
    static_in: torch.Tensor
    static_len: torch.Tensor
    static_out: torch.Tensor


class ECAPASpeakerGraphRunner:
    """Pre-captured bucketed CUDA Graph runner for ``ECAPATimeDelayNet`` (batch=1)."""

    def __init__(
        self,
        encoder: nn.Module,
        *,
        device: torch.device,
        dtype: torch.dtype,
        mel_dim: int = 128,
        buckets: Sequence[int] = DEFAULT_SPEAKER_ENCODER_GRAPH_BUCKETS,
    ) -> None:
        self.encoder = encoder
        self.params = tuple(encoder.parameters())
        self.device = self.params[0].device if self.params else device
        self.dtype = dtype
        self.mel_dim = int(mel_dim)
        self.buckets = tuple(sorted({int(b) for b in buckets if int(b) > 0}))
        self.pads = collect_nonzero_pads(encoder)
        self.max_pad = max(self.pads, default=0)
        self.param_ptrs: tuple[int, ...] = ()
        self.captured: dict[int, CapturedBucket] = {}

    def params_intact(self) -> bool:
        """Verify captured weight storages were not replaced (e.g., via ``.to()`` round-trip)."""
        current = tuple(self.encoder.parameters())
        return len(current) == len(self.param_ptrs) and all(
            old is new and new.data_ptr() == ptr
            for old, new, ptr in zip(self.params, current, self.param_ptrs, strict=True)
        )

    def capture(self) -> None:
        if not self.buckets or self.device.type != "cuda" or getattr(torch.version, "hip", None) is not None:
            return
        t0 = time.perf_counter()
        pool = torch.cuda.graph_pool_handle()
        captured: dict[int, CapturedBucket] = {}
        with torch.inference_mode():
            for width in self.buckets:
                static_in = torch.zeros((1, width, self.mel_dim), device=self.device, dtype=self.dtype)
                static_len = torch.tensor(width, device=self.device, dtype=torch.long)
                for _ in range(2):
                    _ = encode_ecapa_bucketed(self.encoder, static_in, static_len, self.pads)
                torch.accelerator.synchronize(self.device)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=pool):
                    static_out = encode_ecapa_bucketed(self.encoder, static_in, static_len, self.pads)
                captured[width] = CapturedBucket(
                    graph=graph,
                    static_in=static_in,
                    static_len=static_len,
                    static_out=static_out,
                )
        torch.accelerator.synchronize(self.device)
        self.param_ptrs = tuple(p.data_ptr() for p in self.params)
        self.captured = captured
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        logger.info(
            "Captured ECAPA speaker encoder CUDA graphs: buckets=%s dtype=%s elapsed_ms=%.1f",
            list(self.captured),
            self.dtype,
            elapsed_ms,
        )

    def maybe_encode(self, mels: torch.Tensor) -> torch.Tensor | None:
        """Replay a captured bucket if eligible; return None to fall back to eager."""
        if (
            not self.captured
            or self.encoder.training
            or torch.is_grad_enabled()
            or (self.device.type == "cuda" and torch.cuda.is_current_stream_capturing())
            or mels.ndim != 3
            or mels.shape[0] != 1
            or mels.shape[2] != self.mel_dim
            or mels.device != self.device
            or mels.dtype != self.dtype
            or not self.params_intact()
        ):
            return None
        length = int(mels.shape[1])
        # Match PyTorch F.pad(mode="reflect"): padding must be strictly less than input length.
        if length <= self.max_pad:
            return None
        target = None
        for width in self.buckets:
            if width >= length:
                target = width
                break
        if target is None:
            return None
        bucket = self.captured[target]
        bucket.static_in[:, :length, :].copy_(mels)
        bucket.static_len.fill_(length)
        bucket.graph.replay()
        return bucket.static_out.clone()
