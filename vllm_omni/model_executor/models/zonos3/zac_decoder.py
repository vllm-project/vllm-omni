# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""ZAC-1 keep2_plain eager decode, adapted from Zyphra's Apache-2.0 ZAC-1.

See LICENSE.Zyphra for upstream notices. The quantizer is derived from
descript-audio-codec (MIT, Copyright (c) 2023-present Descript).
"""

import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import weight_norm
from torchaudio.transforms import Resample

KEPT_STAGES = 9
SAMPLE_RATE = 44100
HOP = 2940


def wn_conv(*args, **kwargs):
    return weight_norm(nn.Conv1d(*args, **kwargs))


class VectorQuantize(nn.Module):
    def __init__(self, input_dim, size, dim):
        super().__init__()
        self.in_proj = wn_conv(input_dim, dim, 1)
        self.out_proj = wn_conv(dim, input_dim, 1)
        self.codebook = nn.Embedding(size, dim)

    def decode(self, ids):
        return self.out_proj(self.codebook(ids).transpose(1, 2))


class ResidualVectorQuantize(nn.Module):
    def __init__(self, input_dim, books, size, dim):
        super().__init__()
        dims = [dim] * books if isinstance(dim, int) else dim
        self.quantizers = nn.ModuleList(VectorQuantize(input_dim, size, d) for d in dims)


class DualQuantizer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        dim = cfg["codebook_dim"]
        self.semantic_quantizer = ResidualVectorQuantize(
            cfg["dual_encoding"]["width"], 1, cfg["semantic_codebook_size"], dim
        )
        self.quantizer = ResidualVectorQuantize(1024, cfg["residual_codebooks"], cfg["residual_codebook_size"], dim)


class SemanticConvNeXt(nn.Module):
    """Causal form of DualCodec's depthwise-conv/MLP residual block."""

    def __init__(self, width, hidden):
        super().__init__()
        self.dwconv = nn.Conv1d(width, width, 7, groups=width)
        self.norm = nn.LayerNorm(width, eps=1e-6)
        self.pwconv1 = nn.Linear(width, hidden)
        self.pwconv2 = nn.Linear(hidden, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dwconv(F.pad(x, (6, 0))).transpose(1, 2)
        h = self.pwconv2(F.gelu(self.pwconv1(self.norm(h))))
        return x + h.transpose(1, 2)


class Patch(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.size = size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, t = x.shape
        h = self.size
        return x.reshape(b, c // h, h, t).permute(0, 1, 3, 2).reshape(b, c // h, t * h)


class MossLayer(nn.Module):
    def __init__(self, spec):
        super().__init__()
        d = spec["d_model"]
        self.heads = spec["num_heads"]
        self.head_dim = d // self.heads
        self.context = spec["context_frames"]
        self.norm1 = nn.LayerNorm(d, eps=1e-5)
        self.norm2 = nn.LayerNorm(d, eps=1e-5)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.attention_out = nn.Linear(d, d, bias=False)
        self.ffn = nn.Sequential(
            nn.Linear(d, spec["dim_feedforward"], bias=False),
            nn.GELU(),
            nn.Identity(),
            nn.Linear(spec["dim_feedforward"], d, bias=False),
        )
        self.attention_scale = nn.Parameter(torch.full((d,), spec["layer_scale"]))
        self.ffn_scale = nn.Parameter(torch.full((d,), spec["layer_scale"]))

    def attention(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v = self.qkv(x).reshape(b, t, 3, self.heads, self.head_dim).unbind(2)
        frequency = torch.exp(
            torch.arange(self.head_dim // 2, device=x.device, dtype=torch.float32)
            * (-math.log(10000.0) * 2 / self.head_dim)
        )
        phase = torch.arange(t, device=x.device, dtype=torch.float32)[:, None] * frequency[None, :]
        cos, sin = phase.cos()[None, :, None, :], phase.sin()[None, :, None, :]

        def rope(z):
            zf = z.float().reshape(b, t, self.heads, self.head_dim // 2, 2)
            r, i = zf.unbind(-1)
            return torch.stack((r * cos - i * sin, r * sin + i * cos), -1).flatten(-2).to(z.dtype)

        q, k = rope(q), rope(k)
        q, k, v = (z.transpose(1, 2) for z in (q, k, v))
        outputs = []
        for start in range(0, t, 512):
            end = min(t, start + 512)
            left = max(0, start - self.context + 1)
            qp = torch.arange(start, end, device=x.device)
            kp = torch.arange(left, end, device=x.device)
            delta = qp[:, None] - kp[None, :]
            valid = (delta >= 0) & (delta < self.context)
            width = end - left
            bias = x.new_full((end - start, (width + 7) // 8 * 8), float("-inf"))
            bias[:, :width].masked_fill_(valid, 0)
            outputs.append(
                F.scaled_dot_product_attention(
                    q[:, :, start:end],
                    k[:, :, left:end],
                    v[:, :, left:end],
                    attn_mask=bias[:, :width],
                )
            )
        return self.attention_out(torch.cat(outputs, dim=2).transpose(1, 2).reshape(b, t, d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention_scale * self.attention(self.norm1(x))
        return x + self.ffn_scale * self.ffn(self.norm2(x))


class MossStage(nn.Module):
    def __init__(self, spec, layers, *, last):
        super().__init__()
        self.input_proj = nn.Linear(spec["input_dimension"], spec["d_model"], bias=False)
        self.layers = nn.ModuleList(MossLayer(spec) for _ in layers)
        self.output_proj = nn.Identity() if last else nn.Linear(spec["d_model"], spec["output_dimension"], bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(x.transpose(1, 2))
        for layer in self.layers:
            x = layer(x)
        return self.output_proj(x).transpose(1, 2)


class MultiResISTFTHead(nn.Module):
    def __init__(self, dim, depth, hidden, n_ffts, hop, fir_kernel=127):
        super().__init__()
        self.hop = int(hop)
        self.n_ffts = [int(n) for n in n_ffts]
        for n in self.n_ffts:
            if n % self.hop or n // self.hop < 2:
                raise ValueError("every n_fft must be an integer multiple (>= 2) of the hop")
        self.blocks = nn.Sequential(*[SemanticConvNeXt(dim, hidden) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.outs = nn.ModuleList([nn.Linear(dim, n + 2) for n in self.n_ffts])
        for i, n in enumerate(self.n_ffts):
            self.register_buffer(f"window_{i}", torch.hann_window(n, periodic=True), persistent=False)
        if fir_kernel % 2 == 0:
            raise ValueError("fir_kernel must be odd (zero-phase at init)")
        self.mixer = nn.Conv1d(len(self.n_ffts), 1, fir_kernel, padding=(fir_kernel - 1) // 2, bias=False)
        self.max_log_magnitude = math.log(100.0)

    def spectra(self, x: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """x [batch, dim, frames] -> list of (magnitude, phase) [batch, n_fft//2+1, frames] (fp32)."""
        h = self.norm(self.blocks(x).transpose(1, 2))
        out = []
        for lin in self.outs:
            y = lin(h)
            log_magnitude, phase = y.float().chunk(2, dim=-1)
            magnitude = torch.exp(log_magnitude.clamp(max=self.max_log_magnitude))
            out.append((magnitude.transpose(1, 2), phase.transpose(1, 2)))
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        frames = x.shape[-1]
        branches = []
        with torch.autocast(x.device.type, enabled=False):
            for i, (magnitude, phase) in enumerate(self.spectra(x.float())):
                spec = torch.complex(magnitude * torch.cos(phase), magnitude * torch.sin(phase))
                n = self.n_ffts[i]
                branches.append(
                    torch.istft(
                        spec,
                        n,
                        hop_length=self.hop,
                        win_length=n,
                        window=getattr(self, f"window_{i}"),
                        center=True,
                        length=frames * self.hop,
                    )
                )
            stacked = torch.stack(branches, dim=1)
            return self.mixer(stacked.float())


class ZacDecoder(nn.Module):
    """Ten codebooks at 15 Hz to 44.1 kHz PCM."""

    def __init__(self, cfg: dict[str, Any], head_cfg: dict[str, Any]) -> None:
        super().__init__()
        stage_specs = cfg["decoder_stages"][:KEPT_STAGES]
        if head_cfg["type"] != "mr_istft" or len(stage_specs) != KEPT_STAGES:
            raise ValueError("Expected the matched ZAC-1 keep2_plain decoder")
        self.stage_layers = {int(k): v for k, v in head_cfg["stage_layers"].items()}
        self.stages = nn.Sequential(
            *(
                Patch(spec["patch_size"])
                if spec["type"] == "PatchedPretransform"
                else MossStage(spec, self.stage_layers[index], last=index == KEPT_STAGES - 1)
                for index, spec in enumerate(stage_specs)
            )
        )
        self.quantizer = DualQuantizer(cfg)
        branch = cfg["dual_encoding"]
        width = branch["width"]
        self.semantic_head = nn.Sequential(
            *(SemanticConvNeXt(width, branch["hidden"]) for _ in range(branch["depth"])),
            wn_conv(width, 1024, 1),
        )
        self.to_external = Resample(44160, SAMPLE_RATE, lowpass_filter_width=16, rolloff=0.99)
        self.head = MultiResISTFTHead(
            stage_specs[-1]["d_model"],
            head_cfg["depth"],
            head_cfg["hidden"],
            head_cfg["n_ffts"],
            head_cfg["hop"],
            head_cfg["fir_kernel"],
        )

    def load_release_weights(self, generator: dict[str, torch.Tensor], head_state: dict[str, Any]) -> None:
        """Project the training generator onto the kept layers, then overlay the fine-tuned head."""
        weights = {}
        for key, value in generator.items():
            if key.startswith("decoder."):
                parts = key.split(".")
                stage = int(parts[1])
                if stage >= KEPT_STAGES or (stage == KEPT_STAGES - 1 and parts[2] == "output_proj"):
                    continue
                if parts[2] == "layers":
                    retained = self.stage_layers[stage]
                    layer = int(parts[3])
                    if layer not in retained:
                        continue
                    parts[3] = str(retained.index(layer))
                weights["stages." + ".".join(parts[1:])] = value
            elif key.startswith(("quantizer.", "semantic_head.", "to_external.")):
                weights[key] = value
        trainable = head_state.get("trainable")
        if trainable is None:
            trainable = {f"head.{name}": value for name, value in head_state["head"].items()}
        expected = {name for name in self.state_dict() if name.startswith(("stages.", "head."))}
        if set(trainable) not in (expected, {name for name in expected if name.startswith("head.")}):
            raise ValueError("Unexpected keep2_plain fine-tuning state")
        self.load_state_dict({**weights, **trainable}, strict=True)

    def latent(self, codes: torch.Tensor) -> torch.Tensor:
        q = self.quantizer
        semantic = q.semantic_quantizer.quantizers[0].decode(codes[:, 0])
        latent = self.semantic_head(semantic).float()
        for index, quantizer in enumerate(q.quantizer.quantizers, start=1):
            latent = latent + quantizer.decode(codes[:, index])
        return latent

    def forward(self, codes: torch.Tensor) -> torch.Tensor:
        """Decode codebook-major `[batch, 10, frames]` into `[batch, 1, samples]`."""
        with torch.autocast(codes.device.type, enabled=False):
            latent = self.latent(codes)
        with torch.autocast(codes.device.type, dtype=torch.bfloat16, enabled=codes.device.type == "cuda"):
            features = self.stages(latent)
        with torch.autocast(codes.device.type, enabled=False):
            waveform = self.head(features.float())
            return self.to_external(waveform)[..., : codes.shape[-1] * HOP]
