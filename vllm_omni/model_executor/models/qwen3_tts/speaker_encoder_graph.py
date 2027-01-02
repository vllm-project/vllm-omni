# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import time
from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from vllm.logger import init_logger

from .reference_encoder_graph import CapturedBucket, CUDAEncoderGraphRunner

logger = init_logger(__name__)

DEFAULT_SPEAKER_ENCODER_GRAPH_BUCKETS: tuple[int, ...] = (384, 512, 768, 1024)
DEFAULT_SPEAKER_ENCODER_BATCH_BUCKETS: tuple[int, ...] = (1, 2, 4, 8)


def reflect_index(length: torch.Tensor, width: int, pad: int) -> torch.Tensor:
    """Gather indices matching reflect padding around the first ``length`` frames."""
    if length.ndim == 0:
        pos = torch.arange(-pad, width + pad, device=length.device)
        idx = pos.abs()
        over = idx - (length - 1)
        idx = torch.where(over > 0, (length - 1) - over, idx)
        return idx.clamp(0, width - 1)
    pos = torch.arange(-pad, width + pad, device=length.device)[None, :]
    idx = pos.abs()
    lim = (length - 1)[:, None]
    over = idx - lim
    idx = torch.where(over > 0, lim - over, idx)
    return idx.clamp(0, width - 1)


def tdnn_bucketed(block: nn.Module, x: torch.Tensor, indices: dict[int, torch.Tensor]) -> torch.Tensor:
    conv = block.conv
    pad = conv.dilation[0] * (conv.kernel_size[0] - 1) // 2
    if pad:
        idx = indices[pad]
        if idx.ndim == 1:
            x = x.index_select(2, idx)
        else:
            x = x.gather(2, idx.unsqueeze(1).expand(x.shape[0], x.shape[1], -1))
    return F.relu(F.conv1d(x, conv.weight, conv.bias, dilation=conv.dilation))


def masked_mean(x: torch.Tensor, mask_bool: torch.Tensor, length: torch.Tensor) -> torch.Tensor:
    zeroed = torch.where(mask_bool, x, x.new_zeros(()))
    acc_dtype = torch.promote_types(x.dtype, torch.float32)
    denom = length.to(acc_dtype) if length.ndim == 0 else length.to(acc_dtype)[:, None, None]
    return (zeroed.sum(dim=2, keepdim=True, dtype=acc_dtype) / denom).to(x.dtype)


def encode_ecapa_bucketed(
    encoder: nn.Module,
    mels_bwt: torch.Tensor,
    length: torch.Tensor,
    pads: tuple[int, ...],
) -> torch.Tensor:
    """Run ECAPATimeDelayNet on a fixed-width ``(B, W, mel_dim)`` buffer using exact length(s) ``length``."""
    x = mels_bwt.transpose(1, 2)
    width = x.shape[2]
    indices = {p: reflect_index(length, width, p) for p in pads}
    if length.ndim == 0:
        mask_bool = (torch.arange(width, device=x.device) < length)[None, None, :]
    else:
        mask_bool = (torch.arange(width, device=x.device)[None, :] < length[:, None])[:, None, :]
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


class ECAPASpeakerGraphRunner(CUDAEncoderGraphRunner):
    """Pre-captured bucketed CUDA Graph runner for ``ECAPATimeDelayNet`` (batch=1)."""

    def __init__(
        self,
        encoder: nn.Module,
        *,
        device: torch.device,
        dtype: torch.dtype,
        mel_dim: int = 128,
        buckets: Sequence[int] = DEFAULT_SPEAKER_ENCODER_GRAPH_BUCKETS,
        batch_buckets: Sequence[int] = DEFAULT_SPEAKER_ENCODER_BATCH_BUCKETS,
    ) -> None:
        super().__init__(encoder, device, dtype)
        self.mel_dim = int(mel_dim)
        self.buckets = tuple(sorted({int(b) for b in buckets if int(b) > 0}))
        self.batch_buckets = tuple(sorted({int(b) for b in batch_buckets if int(b) > 0}))
        self.pads = collect_nonzero_pads(encoder)
        self.max_pad = max(self.pads, default=0)
        self.captured: dict[int, CapturedBucket] = {}
        self.captured_batch: dict[tuple[int, int], CapturedBucket] = {}

    def capture(self) -> None:
        if (
            not self.buckets
            or self.device.type not in ("cuda", "npu")
            or getattr(torch.version, "hip", None) is not None
        ):
            return
        t0 = time.perf_counter()
        is_npu = self.device.type == "npu"
        pool = torch.npu.graph_pool_handle() if is_npu else torch.cuda.graph_pool_handle()
        stream = torch.npu.Stream(device=self.device) if is_npu else None
        captured: dict[int, CapturedBucket] = {}
        captured_batch: dict[tuple[int, int], CapturedBucket] = {}
        if is_npu:
            prev_internal_format = torch.npu.config.allow_internal_format
            torch.npu.config.allow_internal_format = False
        try:
            with torch.inference_mode():
                for b in self.batch_buckets:
                    for width in self.buckets:
                        static_in = torch.zeros((b, width, self.mel_dim), device=self.device, dtype=self.dtype)
                        static_len = (
                            torch.tensor(width, device=self.device, dtype=torch.long)
                            if b == 1
                            else torch.full((b,), width, device=self.device, dtype=torch.long)
                        )
                        if is_npu:
                            assert stream is not None
                            stream.wait_stream(torch.npu.current_stream(self.device))
                            with torch.npu.stream(stream):
                                for _ in range(2):
                                    _ = encode_ecapa_bucketed(self.encoder, static_in, static_len, self.pads)
                            torch.npu.current_stream(self.device).wait_stream(stream)
                            torch.npu.synchronize(self.device)
                            graph = torch.npu.NPUGraph()
                            with torch.npu.graph(graph, stream=stream, pool=pool):
                                static_out = encode_ecapa_bucketed(self.encoder, static_in, static_len, self.pads)
                            torch.npu.current_stream(self.device).wait_stream(stream)
                        else:
                            for _ in range(2):
                                _ = encode_ecapa_bucketed(self.encoder, static_in, static_len, self.pads)
                            torch.accelerator.synchronize(self.device)
                            graph = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(graph, pool=pool):
                                static_out = encode_ecapa_bucketed(self.encoder, static_in, static_len, self.pads)
                        cb = CapturedBucket(
                            graph=graph,
                            static_in=static_in,
                            static_len=static_len,
                            static_out=static_out,
                        )
                        captured_batch[(b, width)] = cb
                        if b == 1:
                            captured[width] = cb
            torch.accelerator.synchronize(self.device)
        finally:
            if is_npu:
                torch.npu.config.allow_internal_format = prev_internal_format
        self.param_ptrs = tuple(p.data_ptr() for p in self.params)
        self.captured = captured
        self.captured_batch = captured_batch
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        logger.info(
            "Captured ECAPA speaker encoder %s graphs: batches=%s buckets=%s dtype=%s elapsed_ms=%.1f",
            "NPU" if is_npu else "CUDA",
            self.batch_buckets,
            list(self.captured),
            self.dtype,
            elapsed_ms,
        )

    def maybe_encode_batch(self, mels_list: Sequence[torch.Tensor]) -> torch.Tensor | None:
        """Replay a batched ECAPA graph for a list of ``(1, T_i, mel_dim)`` tensors."""
        bsz = len(mels_list)
        if bsz == 0 or not self.captured_batch:
            return None
        if bsz == 1:
            return self.maybe_encode(mels_list[0])
        first = mels_list[0]
        if not self.can_replay(first) or first.shape[2] != self.mel_dim:
            return None
        max_b = self.batch_buckets[-1]
        if bsz > max_b:
            outs = []
            for start in range(0, bsz, max_b):
                chunk = self.maybe_encode_batch(mels_list[start : start + max_b])
                if chunk is None:
                    return None
                outs.append(chunk)
            return torch.cat(outs, dim=0)
        lengths = [int(m.shape[1]) for m in mels_list]
        if min(lengths) <= self.max_pad:
            return None
        max_len = max(lengths)
        target_b = next((b for b in self.batch_buckets if b >= bsz), None)
        target_w = next((w for w in self.buckets if w >= max_len), None)
        if target_b is None or target_w is None:
            return None
        bucket = self.captured_batch.get((target_b, target_w))
        if bucket is None:
            return None
        for i, m in enumerate(mels_list):
            bucket.static_in[i, : lengths[i], :].copy_(m[0])
        pad_lengths = lengths + [target_w] * (target_b - bsz)
        pin = getattr(self, "_len_pinned", None)
        if pin is None or pin.numel() < target_b:
            pin = torch.empty(
                max(target_b, 16),
                dtype=torch.long,
                device="cpu",
                pin_memory=self.device.type != "cpu",
            )
            self._len_pinned = pin
        pin_slice = pin[:target_b]
        for i, v in enumerate(pad_lengths):
            pin_slice[i] = v
        bucket.static_len.copy_(pin_slice)
        bucket.graph.replay()
        return bucket.static_out[:bsz].clone()

    def maybe_encode(self, mels: torch.Tensor) -> torch.Tensor | None:
        """Replay a captured bucket if eligible; return None to fall back to eager."""
        if not self.captured or not self.can_replay(mels) or mels.shape[0] != 1 or mels.shape[2] != self.mel_dim:
            return None
        length = int(mels.shape[1])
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
