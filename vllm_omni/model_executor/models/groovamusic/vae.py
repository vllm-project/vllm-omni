# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MsVAE runs on a separate stream, but never outlives the returning output."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass
from threading import Lock
from typing import TYPE_CHECKING

import torch
from safetensors import safe_open
from torch import nn
from torch.nn.utils.parametrizations import weight_norm
from torch.nn.utils.parametrize import remove_parametrizations

from vllm_omni.model_executor.models.common.alias_free_activation import AliasFreeActivation1d
from vllm_omni.model_executor.models.common.snake_activation import SnakeBeta

if TYPE_CHECKING:
    from .model_state import LatentRing, Window


def _activation(channels, logscale):
    return AliasFreeActivation1d(SnakeBeta(channels, alpha_logscale=logscale))


class ResidualStack(nn.Module):
    def __init__(self, channels, kernel, dilations, logscale):
        super().__init__()

        def conv(d):
            return weight_norm(nn.Conv1d(channels, channels, kernel, padding=d * (kernel - 1) // 2, dilation=d))

        self.convs1 = nn.ModuleList(conv(d) for d in dilations)
        self.convs2 = nn.ModuleList(conv(1) for _ in dilations)
        self.activations = nn.ModuleList(_activation(channels, logscale) for _ in range(2 * len(dilations)))

    def forward(self, x):
        for i, (first, second) in enumerate(zip(self.convs1, self.convs2, strict=True)):
            y = first(self.activations[2 * i](x))
            x = x + second(self.activations[2 * i + 1](y))
        return x


class MsVAE(nn.Module):
    decode_chunk_size = 1920
    msvae_dtype = torch.float32

    def __init__(self, config):
        super().__init__()
        rates = config["upsample_rates"]
        if (
            config["num_mels"] != 64
            or math.prod(rates) != self.decode_chunk_size
            or config["activation"] != "snakebeta"
            or config["resblock"] != "1"
            or config.get("attn_proj")
        ):
            raise ValueError("Expected a 25 Hz, 64-channel GroovaMusic MsVAE")
        channels = config["upsample_initial_channel"]
        logscale = config["snake_logscale"]
        self.conv_pre = weight_norm(nn.Conv1d(64, channels, 7, padding=3))
        self.ups = nn.ModuleList()
        self.resblocks = nn.ModuleList()
        kernels = config["resblock_kernel_sizes"]
        self.branches = len(kernels)
        for stride, size in zip(rates, config["upsample_kernel_sizes"], strict=True):
            up = nn.ConvTranspose1d(channels, channels // 2, size, stride, padding=(size - stride) // 2)
            self.ups.append(nn.Sequential(weight_norm(up)))
            channels //= 2
            for kernel, dilations in zip(kernels, config["resblock_dilation_sizes"], strict=True):
                self.resblocks.append(ResidualStack(channels, kernel, dilations, logscale))
        self.activation_post = _activation(channels, logscale)
        self.conv_post = weight_norm(nn.Conv1d(channels, 2, 7, padding=3, bias=config.get("use_bias_at_final", True)))
        self.tanh = config.get("use_tanh_at_final", True)

    @classmethod
    def from_checkpoint(cls, root, dtype, device):
        config = json.loads((root / "bigvgan_v2_48khz_25hz_base_vae64.json").read_text())
        with torch.device("cpu"):
            model = cls(config).float()
        state = {}
        with safe_open(root / "model.safetensors", framework="pt", device="cpu") as file:
            for key in file.keys():
                prefix, sep, name = key.partition("decoder.")
                if not sep or (prefix and not prefix.endswith(".")):
                    continue
                if name in state:
                    raise ValueError(f"Duplicate MsVAE tensor {name}")
                state[name] = file.get_tensor(key)
            # Shared alias-free layers have nonpersistent filter buffers.
            for name, layer in model.named_modules():
                if isinstance(layer, AliasFreeActivation1d):
                    for part, suffix in (
                        (layer.upsample, "upsample.filter"),
                        (layer.downsample, "downsample.lowpass.filter"),
                    ):
                        part.filter.copy_(state.pop(f"{name}.{suffix}"))
            model.load_state_dict(state, strict=True)
        # Match Producer rounding before folding the frozen weight norms in FP32.
        model.to(dtype).float().to(device)
        for layer in list(model.modules()):
            if isinstance(layer, (nn.Conv1d, nn.ConvTranspose1d)):
                remove_parametrizations(layer, "weight")
            elif isinstance(layer, SnakeBeta):
                layer.precompute_exp_cache()
        return model.eval()

    def _synthesize(self, frames):
        x = self.conv_pre(frames.transpose(1, 2))
        blocks = iter(self.resblocks)
        for up in self.ups:
            x = up(x)
            y = next(blocks)(x)
            for _ in range(1, self.branches):
                y = y + next(blocks)(x)
            x = y / self.branches
        pcm = self.conv_post(self.activation_post(x))
        return pcm.tanh() if self.tanh else pcm.clamp(-1, 1)


@dataclass
class Decode:
    row: int
    ring: LatentRing
    window: Window


@dataclass
class Pending:
    items: list[Decode]
    pcm: torch.Tensor
    done: torch.cuda.Event | None = None

    def collect(self, result, valid, samples_per_frame):
        if self.done is not None:
            self.done.synchronize()
        for item, audio in zip(self.items, self.pcm, strict=True):
            if valid[item.row] and not item.ring.cancelled:
                chunk = item.window.crop(audio, samples_per_frame)
                item.ring.consume(item.window)
                result[item.row].append(chunk)


class WindowDecoder:
    def __init__(self, decoder, device, batch_size):
        if batch_size < 1:
            raise ValueError("vae_batch_size must be positive")
        self.decoder = decoder
        self.device = device
        self.batch_size = batch_size
        self.samples_per_frame = decoder.decode_chunk_size
        self.graphs = {}
        self.lock = Lock()
        self.stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None
        self.copy = torch.cuda.Stream(device=device) if self.stream is not None else None

    def _decode(self, frames):
        return self.decoder._synthesize(frames.to(self.decoder.msvae_dtype)).float()

    def capture(self, feature_dim, lengths):
        if self.stream is None:
            return
        # VAE can overlap the runner, but its own replays share one stream.
        pool = torch.cuda.graph_pool_handle()
        self.stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(self.stream):
            for size in range(1, self.batch_size + 1):
                for length in lengths:
                    x = torch.zeros(size, length, feature_dim, device=self.device, dtype=torch.float32)
                    for _ in range(2):
                        self._decode(x)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, pool=pool, stream=self.stream):
                        out = self._decode(x)
                    self.graphs[size, length] = graph, x, out
        self.stream.synchronize()

    def submit(self, jobs, *, tail=False):
        groups = defaultdict(list)
        for job in jobs:
            groups[job.window.right - job.window.left].append(job)
        batches = []
        for group in groups.values():
            for pos in range(0, len(group), self.batch_size):
                items = group[pos : pos + self.batch_size]
                # This gather owns its inputs before the producer can wrap the ring.
                if tail:
                    pairs = [(j, j.ring.snapshot_tail(j.window)) for j in items]
                    items = [j for j, x in pairs if x is not None]
                    if not items:
                        continue
                    frames = torch.stack([x for _, x in pairs if x is not None])
                else:
                    frames = torch.stack([j.ring.read(j.window) for j in items])
                if self.stream is None:
                    batches.append(Pending(items, self._decode(frames)))
                    continue
                ready = torch.cuda.current_stream(self.device).record_event()
                with self.lock, torch.cuda.stream(self.stream):
                    # Source readiness is recorded by the caller before stream switch.
                    self.stream.wait_event(ready)
                    frames.record_stream(self.stream)
                    entry = None if tail else self.graphs.get(tuple(frames.shape[:2]))
                    if entry is None:
                        pcm = self._decode(frames)
                    else:
                        graph, x, out = entry
                        x.copy_(frames)
                        graph.replay()
                        # A later replay may overwrite the graph output during D2H.
                        pcm = out.clone()
                    host = torch.empty_like(pcm, device="cpu", pin_memory=True)
                    self.copy.wait_stream(self.stream)
                    with torch.cuda.stream(self.copy):
                        host.copy_(pcm, non_blocking=True)
                        pcm.record_stream(self.copy)
                        done = self.copy.record_event()
                    batches.append(Pending(items, host, done))
        return batches
