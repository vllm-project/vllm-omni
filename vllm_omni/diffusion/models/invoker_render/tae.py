# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
#
# Portions adapted from madebyollin/taehv and CodeWorldModel under the MIT license.
# Copyright (c) 2025 Ollin Boer Bohan
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

from dataclasses import dataclass, field
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F

from .assets import PACKET_FRAMES, TAIL_FRAMES


def _conv(in_channels: int, out_channels: int, **kwargs) -> nn.Conv2d:
    return nn.Conv2d(in_channels, out_channels, 3, padding=1, **kwargs)


class _MemoryBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            _conv(128, 64),
            nn.ReLU(inplace=True),
            _conv(64, 64),
            nn.ReLU(inplace=True),
            _conv(64, 64),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        past = F.pad(values, (0, 0, 0, 0, 0, 0, 1, 0))[:-1]
        return F.relu(self.conv(torch.cat((values, past), dim=1)) + values, inplace=True)

    def forward_stateful(self, values: torch.Tensor, prev: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        if prev is None:
            past = F.pad(values, (0, 0, 0, 0, 0, 0, 1, 0))[:-1]
        elif values.shape[0] == 1:
            past = prev
        else:
            past = torch.cat((prev, values[:-1]), dim=0)
        # Clone only the single tail frame so the full chunk activation can be freed.
        next_prev = values[-1:].detach().clone()
        return F.relu(self.conv(torch.cat((values, past), dim=1)) + values, inplace=True), next_prev


class _TemporalPool(nn.Module):
    def __init__(self, stride: int):
        super().__init__()
        self.stride = stride
        self.conv = nn.Conv2d(64 * stride, 64, 1, bias=False)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.conv(values.reshape(-1, 64 * self.stride, *values.shape[-2:]))


def _make_encoder() -> nn.Sequential:
    layers: list[nn.Module] = [_conv(12, 64), nn.ReLU(inplace=True)]
    for stride in (2, 2, 1):
        layers.extend((_TemporalPool(stride), _conv(64, 64, stride=2, bias=False)))
        layers.extend(_MemoryBlock() for _ in range(3))
    layers.append(_conv(64, 24))
    return nn.Sequential(*layers)


@dataclass
class TAEStreamState:
    block_frames: int = 0
    memory: list[torch.Tensor | None] = field(default_factory=list)


class TAEProxyEncoder(nn.Module):
    def __init__(self, weights_file: Path, device: torch.device):
        super().__init__()
        with torch.device("meta"):
            self.encoder = _make_encoder()
        if weights_file.suffix in (".safetensors", ".safetensor"):
            weights = load_file(str(weights_file), device="cpu")
        else:
            weights = torch.load(weights_file, map_location="cpu", weights_only=True)
        self.encoder.load_state_dict(
            {name.removeprefix("encoder."): value for name, value in weights.items() if name.startswith("encoder.")},
            strict=True,
            assign=True,
        )
        self.to(device=device, dtype=torch.float32).eval().requires_grad_(False)
        self._num_memory_blocks = sum(isinstance(layer, _MemoryBlock) for layer in self.encoder)

    def start_stream(self) -> TAEStreamState:
        return TAEStreamState(0, [None] * self._num_memory_blocks)

    def _run_stateful_block(self, chunk: torch.Tensor, memory: list[torch.Tensor | None]) -> torch.Tensor:
        x = F.pixel_unshuffle(chunk, 2)
        mem_idx = 0
        with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=x.device.type != "cpu"):
            for layer in self.encoder:
                if isinstance(layer, _MemoryBlock):
                    x, memory[mem_idx] = layer.forward_stateful(x, memory[mem_idx])
                    mem_idx += 1
                else:
                    x = layer(x)
        return x.transpose(0, 1).to(torch.bfloat16).contiguous()

    def encode_stream_chunk(self, state: TAEStreamState, pixels: torch.Tensor) -> torch.Tensor:
        if pixels.ndim != 4 or pixels.shape[1] != 3 or pixels.shape[0] < 1:
            raise ValueError("Invoker-Render TAE stream chunk expects non-empty TCHW RGB frames")
        if len(state.memory) != self._num_memory_blocks:
            state.memory = [None] * self._num_memory_blocks
        latents = []
        offset = 0
        total = pixels.shape[0]
        while offset < total:
            remaining = PACKET_FRAMES - state.block_frames
            take = min(total - offset, remaining)
            chunk = pixels[offset : offset + take]
            if state.block_frames == 0:
                chunk = F.pad(chunk, (0, 0, 0, 0, 0, 0, 3, 0))
            if chunk.shape[0] % 4:
                raise ValueError("Invoker-Render TAE stream chunk must end on a complete latent")
            latents.append(self._run_stateful_block(chunk, state.memory))
            state.block_frames += take
            if state.block_frames == PACKET_FRAMES:
                state.block_frames = 0
                state.memory = [None] * self._num_memory_blocks
            offset += take
        return latents[0] if len(latents) == 1 else torch.cat(latents, dim=1)

    def encode_prefix(self, pixels: torch.Tensor) -> torch.Tensor:
        frames = len(pixels)
        if not 1 <= frames <= PACKET_FRAMES or (frames - 1) % 4:
            raise ValueError("Invoker-Render TAE prefix must end on a complete latent")
        if frames < PACKET_FRAMES:
            pixels = torch.cat((pixels, pixels[-1:].expand(PACKET_FRAMES - frames, -1, -1, -1)))
        return self(pixels, eos=False)[:, : (frames + 3) // 4]

    def forward(self, pixels: torch.Tensor, *, eos: bool) -> torch.Tensor:
        expected_frames = TAIL_FRAMES if eos else PACKET_FRAMES
        if pixels.ndim != 4 or pixels.shape[:2] != (expected_frames, 3):
            raise ValueError(f"Invoker-Render TAE expects {expected_frames} frames in TCHW RGB")
        if eos:
            pixels = torch.cat((pixels, pixels[-1:].expand(PACKET_FRAMES - TAIL_FRAMES, -1, -1, -1)))
        # Each packet begins with three zero alignment frames and fresh temporal memory.
        pixels = F.pixel_unshuffle(F.pad(pixels, (0, 0, 0, 0, 0, 0, 3, 0)), 2)
        with torch.autocast(device_type=pixels.device.type, dtype=torch.bfloat16, enabled=pixels.device.type != "cpu"):
            latents = self.encoder(pixels)
        if eos:
            latents = latents[:2]
        return latents.transpose(0, 1).to(torch.bfloat16).contiguous()
