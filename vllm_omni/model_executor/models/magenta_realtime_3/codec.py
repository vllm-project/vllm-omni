# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Based on Google LLC's magenta_rt/jax/spectrostream.py (Apache-2.0, 2026).
"""Streaming 48 kHz stereo SpectroStream. Time is the first spatial axis."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .constants import CODEBOOK_SIZE, INPUT_CODEBOOKS, OUTPUT_CODEBOOKS, SAMPLES_PER_FRAME
from .weights import Weights

_STRIDES = ((1, 2), (1, 2), (1, 3), (1, 2), (1, 2), (2, 2), (2, 1))
_HOP = 480


class Conv(nn.Module):
    """Cache only causal context (or the un-biased transpose overlap) per live slot."""

    def __init__(self, weights: Weights, name: str, cin: int, cout: int, kernel=(1, 1), stride=(1, 1), *, up=False):
        super().__init__()
        shape = (*kernel, cin, cout)
        self.weight = weights.bind(f"soundstream/{name}/conv/kernel", shape, "transpose" if up else "conv", fp32=True)
        self.bias = weights.bind(f"soundstream/{name}/conv/bias", (cout,), fp32=True)
        self.stride = stride
        self.pad = (kernel[1] - stride[1]) // 2
        self.extra = (kernel[1] - stride[1]) % 2
        self.context = kernel[0] - stride[0]
        self.up = up
        self.register_buffer("state", None, persistent=False)

    def __call__(self, x: Tensor, slots: Tensor, capacity: int) -> Tensor:
        if not self.context:
            return F.conv2d(x, self.weight, self.bias)
        if self.up:
            x = F.conv_transpose2d(x, self.weight, stride=self.stride, padding=(0, self.pad))
            if self.extra:
                x = x[..., :-1]
        # Shared stereo blocks fold L/R into the batch. Keep both channels
        # under the same session index, including when the batch reorders.
        groups = x.shape[0] // slots.shape[0]
        if self.state is None:
            self.state = x.new_zeros((capacity, groups, x.shape[1], self.context, x.shape[-1]))
        history = self.state.index_select(0, slots).flatten(0, 1)
        if self.up:
            x[:, :, : self.context].add_(history)
        else:
            x = torch.cat((history, x), dim=2)
        self.state.index_copy_(0, slots, x[:, :, -self.context :].unflatten(0, (-1, groups)))
        if self.up:
            return x[:, :, : -self.context] + self.bias[None, :, None, None]
        if self.extra:
            x = F.pad(x, (0, 1))
        return F.conv2d(x, self.weight, self.bias, stride=self.stride, padding=(0, self.pad))


class Residual(nn.Module):
    def __init__(self, weights: Weights, name: str, cin: int, cout: int, stride=(1, 1), *, up=False):
        super().__init__()
        self.stride = stride
        self.up = up
        kernel = tuple(max(3, 2 * s) for s in stride)
        size = f"{kernel[0]}x{kernel[1]}"
        key = f"conv2dtranspose_{size}" if up and stride != (1, 1) else f"conv2d_{size}_a"
        self.resize = Conv(weights, f"{name}/{key}", cin, cout, kernel, stride, up=up and stride != (1, 1))
        mid = cout if up else cin
        self.conv = Conv(weights, f"{name}/conv2d_3x3", mid, mid, (3, 3))
        self.shortcut = Conv(weights, f"{name}/shortcut_layer/conv1x1", cin, cout) if cin != cout else None

    def __call__(self, x: Tensor, slots: Tensor, capacity: int) -> Tensor:
        skip = x
        if not self.up and self.stride != (1, 1):
            skip = F.avg_pool2d(skip, self.stride)
        if self.shortcut is not None:
            skip = self.shortcut(skip, slots, capacity)
        if self.up and self.stride != (1, 1):
            skip = F.interpolate(skip, scale_factor=self.stride, mode="nearest")
        first, second = (self.resize, self.conv) if self.up else (self.conv, self.resize)
        return skip + second(F.elu(first(F.elu(x), slots, capacity)), slots, capacity)


class StreamingSpectroStream(nn.Module):
    def __init__(self, weights: Weights, capacity: int):
        super().__init__()
        self.capacity = capacity
        self.base = Conv(weights, "encoder/base_conv_first", 2, 32, (7, 7))
        self.encoder = nn.ModuleList(
            [
                Residual(weights, f"encoder/encoder_{i}", cin, cout, stride)
                for i, (cin, cout, stride) in enumerate(
                    zip((32, 64, 64, 128, 128, 128, 512), (64, 64, 128, 128, 128, 256, 256), _STRIDES, strict=True)
                )
            ]
        )
        self.bottleneck = Residual(weights, "encoder/bottleneck", 256, 256)
        enc = "encoder/output_convs"
        self.last = Conv(weights, f"{enc}/conv1x1_last", 1280, 256)
        self.enc1 = Conv(weights, f"{enc}/shortcut_layer/conv1x1_b1", 1280, 1280)
        self.enc2 = Conv(weights, f"{enc}/shortcut_layer/conv1x1_b2", 1280, 256)
        self.table = weights.bind("soundstream/quantizer/embedding", (64, CODEBOOK_SIZE, 256), fp32=True)
        dec = "decoder/input_layer"
        self.first = Conv(weights, f"{dec}/conv1x1_first", 256, 2560)
        self.dec1 = Conv(weights, f"{dec}/shortcut_layer/conv1x1_b1", 256, 2560)
        self.dec2 = Conv(weights, f"{dec}/shortcut_layer/conv1x1_b2", 2560, 2560)
        self.expand = Residual(weights, "decoder/input_layers_residual_unit", 512, 512, up=True)
        self.decoder = nn.ModuleList(
            [
                Residual(weights, f"decoder/decoder_{i}", cin, cout, stride, up=True)
                for i, (cin, cout, stride) in enumerate(
                    zip(
                        (512, 512, 256, 256, 256, 128, 128),
                        (1024, 256, 256, 256, 128, 128, 64),
                        reversed(_STRIDES),
                        strict=True,
                    )
                )
            ]
        )
        self.out = Conv(weights, "decoder/output_layer/base_conv_last", 64, 2, (7, 7))
        self.register_buffer(
            "window", torch.hann_window(2 * _HOP, device=self.table.device, dtype=torch.float32), persistent=False
        )
        self.register_buffer(
            "inverse", self.window / (self.window.square() + self.window.roll(_HOP).square()), persistent=False
        )
        self.register_buffer("tail", self.table.new_zeros((capacity, 2, _HOP)), persistent=False)
        self.register_buffer("levels", torch.arange(OUTPUT_CODEBOOKS, device=self.table.device), persistent=False)

    def reset(self, slots: Tensor) -> None:
        self.tail.index_fill_(0, slots, 0)
        for block in [self.base, *self.encoder, self.bottleneck, self.expand, *self.decoder, self.out]:
            for conv in [block] if isinstance(block, Conv) else [block.conv, block.resize, block.shortcut]:
                if conv is None:
                    continue
                if conv.state is not None:
                    conv.state.index_fill_(0, slots, 0)

    def prepare(self) -> None:
        self.norms = self.table[:INPUT_CODEBOOKS].square().sum(-1)

    def encode(self, pcm: Tensor, slots: Tensor) -> Tensor:
        """One stereo frame plus 480 samples of right context -> eight raw RVQ ids."""
        batch = pcm.shape[0]
        frames = pcm.transpose(1, 2).unfold(-1, 2 * _HOP, _HOP)
        spectrum = torch.fft.rfft(frames * self.window)[..., :-1]
        x = torch.view_as_real(spectrum).flatten(0, 1).permute(0, 3, 1, 2)
        args = slots, self.capacity
        x = self.base(x, *args)
        for i, layer in enumerate(self.encoder):
            if i == 6:
                x = x.reshape(batch, 512, 2, 5)
            x = layer(x, *args)
        x = self.bottleneck(x, *args).transpose(1, 3).reshape(batch, 1280, 1, 1)
        x = self.last(x, *args) + self.enc2(F.elu(self.enc1(F.elu(x), *args)), *args)
        residual = x.flatten(1)
        codes = []
        for level in range(INPUT_CODEBOOKS):
            table = self.table[level]
            ids = (self.norms[level] - 2 * F.linear(residual, table)).argmin(-1)
            residual = residual - F.embedding(ids, table)
            codes.append(ids)
        return torch.stack(codes, dim=1)

    def decode(self, codes: Tensor, slots: Tensor, first: Tensor) -> Tensor:
        """One 12-level frame -> interleaved [batch, 1920, 2] PCM16 delta."""
        batch = codes.shape[0]
        args = slots, self.capacity
        x = self.table[self.levels, codes].sum(1)[:, :, None, None]
        x = self.first(x, *args) + self.dec2(F.elu(self.dec1(x, *args)), *args)
        x = self.expand(x.reshape(batch, 1, 5, 512).permute(0, 3, 1, 2), *args)
        for i, layer in enumerate(self.decoder):
            if i == 1:
                x = x.reshape(batch * 2, 512, 2, 5)
            x = layer(x, *args)
        x = self.out(F.elu(x), *args).permute(0, 2, 3, 1).contiguous()
        # Nyquist is not predicted. Mask the decoder's one-frame lookahead
        # before overlap-add, while retaining its convolution state.
        spectrum = F.pad(torch.view_as_complex(x), (0, 1))
        frames = torch.fft.irfft(spectrum).reshape(batch, 2, 4, -1) * self.inverse
        frames = frames.masked_fill(first[:, None, None, None], 0)
        left, right = frames.split(_HOP, dim=-1)
        overlap = torch.cat((self.tail.index_select(0, slots).unsqueeze(2), right[:, :, :-1]), dim=2)
        self.tail.index_copy_(0, slots, right[:, :, -1])
        samples = (left + overlap).reshape(batch, 2, SAMPLES_PER_FRAME).transpose(1, 2)
        return samples.mul(16384).sub(0.5).round().clamp(-32768, 32767).short().contiguous()
