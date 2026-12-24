# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Audio/video token exchange experiments for the Avatar Mini Refiner."""

from __future__ import annotations

import math
import os
from typing import Literal

import torch
import torch.distributed as dist
from torch import Tensor

RefinerExchangeMode = Literal["off", "qkv", "output", "both"]
RefinerAsyncMode = Literal["off", "qkv", "output", "both", "video-output", "video-qkv"]


class PendingHeadExchange:
    def __init__(self, send: Tensor, recv: Tensor, work: dist.Work) -> None:
        self.send = send  # Keep the input alive until the process group has consumed it.
        self.recv = recv
        self.work = work

    def wait(self) -> Tensor:
        self.work.wait()
        return self.recv


class RefinerAsyncAudioExchange:
    """Schedule head exchange ahead of independent work on the compute stream."""

    def __init__(self, group: dist.ProcessGroup, mode: RefinerAsyncMode) -> None:
        self.group = group
        self.rank = dist.get_rank(group)
        self.size = dist.get_world_size(group)
        self.async_qkv = mode in ("qkv", "both")
        self.async_output = mode in ("output", "both")
        self.async_video_output = mode == "video-output"
        self.async_video_qkv = mode == "video-qkv"
        self.fixed_video_heads = os.environ.get("VIDU_PRO_FIXED_HEAD_EXCHANGE") == "1"
        self.pad_av_output = os.getenv("VIDU_PRO_PAD_AV_OUTPUT") == "1"
        self.audio_mlp_stream = torch.npu.Stream() if os.getenv("VIDU_PRO_AUDIO_MLP_STREAM") == "1" else None
        self.query_stream = torch.npu.Stream() if os.getenv("VIDU_PRO_REF_QUERY_SIDE") == "1" else None
        self._audio_rows = {}

    def output_equal_av(self, video, audio, counts):
        # Each destination receives its video rows plus the same number of
        # audio slots. Repeat only a discarded padding row on shorter ranks.
        rows = self._audio_rows.get(counts)
        width = max(counts)
        if rows is None:
            indices = [sum(counts[:rank]) + min(i, n-1) for rank, n in enumerate(counts) for i in range(width)]
            rows = torch.tensor(indices, dtype=torch.long, device=audio.device)
            self._audio_rows[counts] = rows
        v = video.unflatten(0, (self.size, -1))
        a = audio.index_select(0, rows).unflatten(0, (self.size, width))
        send = torch.cat((v, a), dim=1)
        recv = torch.empty_like(send)
        dist.all_to_all_single(recv, send, group=self.group)
        local = recv.transpose(0, 1).contiguous().flatten(1, 2)
        return local[:v.size(1)], local[v.size(1):v.size(1)+counts[self.rank]]

    def start_qkv(self, value: Tensor, counts: tuple[int, ...], *, out: Tensor | None = None) -> PendingHeadExchange:
        local = counts[self.rank]
        tail = (value.shape[1] // self.size, *value.shape[2:])
        send = value.reshape(local, self.size, *tail).movedim(1, 0).contiguous().flatten(0, 1)
        shape = (sum(counts), *tail)
        if out is None:
            recv = value.new_empty(shape)
        else:
            if not (out.is_contiguous() and out.dtype == value.dtype and out.device == value.device):
                raise ValueError("Head exchange output must be contiguous and match input dtype and device")
            recv = out.view(shape)
        fixed = self.fixed_video_heads and counts == (4128, 4128, 4128, 4128)
        work = dist.all_to_all_single(recv, send, None if fixed else list(counts),
                                      None if fixed else [local] * self.size, group=self.group, async_op=True)
        return PendingHeadExchange(send, recv, work)

    def start_output(self, value: Tensor, counts: tuple[int, ...]) -> PendingHeadExchange:
        local = counts[self.rank]
        send = value.contiguous()
        recv = value.new_empty((self.size * local, *value.shape[1:]))
        work = dist.all_to_all_single(recv, send, [local] * self.size, list(counts), group=self.group, async_op=True)
        return PendingHeadExchange(send, recv, work)

    def finish_output(self, pending: PendingHeadExchange) -> Tensor:
        from .utils import reassemble_head_bands
        recv = pending.wait()
        return reassemble_head_bands(recv, self.size, recv.size(0) // self.size)


class RefinerPackedAVExchange:
    """Reuse a send/receive pair across serial Refiner blocks on one stream.

    Every peer's wire segment contains its video tokens followed by its audio
    tokens. Splitting by source rank restores the two original token sequences,
    including uneven audio splits. No projection or attention shape changes.
    """

    def __init__(self, group: dist.ProcessGroup, mode: RefinerExchangeMode) -> None:
        self.group = group
        self.rank = dist.get_rank(group)
        self.size = dist.get_world_size(group)
        self.pack_qkv = mode in ("qkv", "both")
        self.pack_output = mode in ("output", "both")
        self._send: Tensor | None = None
        self._recv: Tensor | None = None

    @staticmethod
    def _buffer(like: Tensor, buffer: Tensor | None, shape: tuple[int, ...]) -> tuple[Tensor, Tensor]:
        length = math.prod(shape)
        if buffer is None or buffer.numel() < length or buffer.device != like.device or buffer.dtype != like.dtype:
            buffer = like.new_empty(length)
        return buffer, buffer[:length].view(shape)

    def _buffers(self, like: Tensor, send_shape: tuple[int, ...], recv_shape: tuple[int, ...]) -> tuple[Tensor, Tensor]:
        self._send, send = self._buffer(like, self._send, send_shape)
        self._recv, recv = self._buffer(like, self._recv, recv_shape)
        return send, recv

    def qkv(
        self, video: Tensor, audio: Tensor, video_counts: tuple[int, ...], audio_counts: tuple[int, ...]
    ) -> tuple[Tensor, Tensor]:
        """[local tokens, all heads, B, 3, D] -> [all tokens, local heads, B, 3, D]."""
        size = self.size
        v_local, a_local = video_counts[self.rank], audio_counts[self.rank]
        local = v_local + a_local
        counts = [v + a for v, a in zip(video_counts, audio_counts, strict=True)]
        tail = (video.shape[1] // size, *video.shape[2:])
        send, recv = self._buffers(video, (size, local, *tail), (sum(counts), *tail))
        video = video.reshape(v_local, size, *tail).movedim(1, 0)
        audio = audio.reshape(a_local, size, *tail).movedim(1, 0)
        torch.cat((video, audio), dim=1, out=send)
        dist.all_to_all_single(recv, send.flatten(0, 1), counts, [local] * size, group=self.group)
        parts = recv.split(counts)
        return (
            torch.cat([part[:count] for part, count in zip(parts, video_counts, strict=True)]),
            torch.cat([part[count:] for part, count in zip(parts, video_counts, strict=True)]),
        )

    def output(
        self, video: Tensor, audio: Tensor, video_counts: tuple[int, ...], audio_counts: tuple[int, ...]
    ) -> tuple[Tensor, Tensor]:
        """[all tokens, local heads, B, D] -> [local tokens, all heads, B, D]."""
        size = self.size
        v_local, a_local = video_counts[self.rank], audio_counts[self.rank]
        local = v_local + a_local
        counts = [v + a for v, a in zip(video_counts, audio_counts, strict=True)]
        tail = tuple(video.shape[1:])
        send, recv = self._buffers(video, (sum(counts), *tail), (size, local, *tail))
        parts = tuple(
            part for pair in zip(video.split(video_counts), audio.split(audio_counts), strict=True) for part in pair
        )
        torch.cat(parts, dim=0, out=send)
        dist.all_to_all_single(recv.flatten(0, 1), send, [local] * size, counts, group=self.group)
        video, audio = recv.split((v_local, a_local), dim=1)
        return self._unpack_output(video), self._unpack_output(audio)

    @staticmethod
    def _unpack_output(value: Tensor) -> Tensor:
        # As in heads_to_sequence, restore head order and hand the projection
        # the same contiguous layout; don't return a view into reusable space.
        value = value.movedim(0, 1)
        if value.is_contiguous():
            return value.clone().flatten(1, 2)
        return value.flatten(1, 2).contiguous()
