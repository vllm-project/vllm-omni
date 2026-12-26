# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Zonos3-Small reference audio encoding and compression from waveforms or ZAC-1 codes."""

from __future__ import annotations

import json
import math
import os
import threading
from collections.abc import Sequence
from itertools import accumulate, pairwise
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import nn
from torch.nn.attention import sdpa_kernel
from vllm.logger import init_logger
from vllm.transformers_utils.repo_utils import try_to_load_from_cache

from vllm_omni.model_executor.models.zonos3_small.audio_tokenizer import (
    CODEC_ATTENTION_BACKENDS,
    DECODER_FILE,
    SemanticResidualQuantizer,
    sinc_kernel,
    sinc_resample,
)
from vllm_omni.model_executor.models.zonos3_small.constants import compressed_rows
from vllm_omni.transformers_utils.configs.zonos3_small import Zonos3SmallConfig

logger = init_logger(__name__)

WAVE_ENCODER_FILE = "wave_encoder.safetensors"
QUERY_BLOCK_TOKENS = 256
BLOCKS_PER_PASS = 64
LAYER_NORM_EPSILON = 1e-5
ROTATION_PERIOD = 10000.0


def rope_table(
    head_dim: int, max_seqlen: int, theta: float = 10000.0, device: torch.device | None = None
) -> torch.Tensor:
    """Return fp32 ``[max_seqlen, head_dim // 2, 2]`` (cos, sin) table."""
    inv = (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)) ** -1
    t = torch.arange(max_seqlen, device=device, dtype=torch.float32)
    phases = torch.outer(t, inv)
    return torch.view_as_real(torch.polar(torch.ones_like(phases), phases))


def apply_interleaved_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply interleaved RoPE to ``x [..., H, D]`` with fp32 ``cos``/``sin`` broadcastable to ``[..., H, D/2]``."""
    xf = x.float().unflatten(-1, (-1, 2))
    x0, x1 = xf[..., 0], xf[..., 1]
    return torch.stack((x0 * cos - x1 * sin, x0 * sin + x1 * cos), dim=-1).flatten(-2).type_as(x)


class WaveLayer(nn.Module):
    """One transformer layer over a clip's tokens ``[tokens, width]``."""

    def __init__(self, width: int, heads: int, feedforward: int, context: int, lookahead: int) -> None:
        super().__init__()
        self.heads = heads
        self.head_width = width // heads
        self.context = context
        self.lookahead = lookahead
        self.norm1 = nn.LayerNorm(width, eps=LAYER_NORM_EPSILON)
        self.norm2 = nn.LayerNorm(width, eps=LAYER_NORM_EPSILON)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.attention_out = nn.Linear(width, width, bias=False)
        self.ffn = nn.Sequential(
            nn.Linear(width, feedforward, bias=False),
            nn.GELU(),
            nn.Identity(),
            nn.Linear(feedforward, width, bias=False),
        )
        self.attention_scale = nn.Parameter(torch.empty(width))
        self.ffn_scale = nn.Parameter(torch.empty(width))
        self.rotations: dict[tuple[int, torch.device], tuple[torch.Tensor, torch.Tensor]] = {}

    def rotation(self, positions: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        key = (positions, device)
        if key not in self.rotations:
            frequencies = torch.exp(
                torch.arange(self.head_width // 2, device=device, dtype=torch.float64)
                * (-math.log(ROTATION_PERIOD) * 2 / self.head_width)
            )
            phases = torch.arange(positions, device=device, dtype=torch.float64)[:, None] * frequencies[None]
            self.rotations[key] = (phases.cos()[:, None].float(), phases.sin()[:, None].float())
        return self.rotations[key]

    def attend(self, tokens: torch.Tensor, first: int, last: int) -> torch.Tensor:
        token_count, width = tokens.shape
        reach_back = self.context - 1
        window = QUERY_BLOCK_TOKENS + reach_back + self.lookahead
        block_count = -(-(last - first) // QUERY_BLOCK_TOKENS)
        padded = block_count * QUERY_BLOCK_TOKENS + reach_back + self.lookahead
        wide_first = max(0, first - reach_back)
        wide_last = min(token_count, first + padded - reach_back)
        query, key, value = (
            self.qkv(self.norm1(tokens[wide_first:wide_last]))
            .view(wide_last - wide_first, 3, self.heads, self.head_width)
            .unbind(1)
        )
        before = wide_first - (first - reach_back)
        after = padded - before - (wide_last - wide_first)
        key_blocks, value_blocks = (
            F.pad(x, (0, 0, 0, 0, before, after)).unfold(0, window, QUERY_BLOCK_TOKENS).permute(0, 3, 1, 2)
            for x in (key, value)
        )
        query_first = first - wide_first
        query_blocks = F.pad(
            query[query_first : query_first + last - first],
            (0, 0, 0, 0, 0, block_count * QUERY_BLOCK_TOKENS - (last - first)),
        ).view(block_count, QUERY_BLOCK_TOKENS, self.heads, self.head_width)
        cosines, sines = self.rotation(window, tokens.device)
        query_blocks = apply_interleaved_rope(
            query_blocks,
            cosines[reach_back : reach_back + QUERY_BLOCK_TOKENS],
            sines[reach_back : reach_back + QUERY_BLOCK_TOKENS],
        )
        key_blocks = apply_interleaved_rope(key_blocks, cosines, sines)
        in_clip = torch.zeros(padded, dtype=torch.bool, device=tokens.device)
        in_clip[before : before + wide_last - wide_first] = True
        distance = (
            torch.arange(QUERY_BLOCK_TOKENS, device=tokens.device)[:, None]
            + reach_back
            - torch.arange(window, device=tokens.device)[None]
        )
        in_band = (distance >= -self.lookahead) & (distance < self.context)
        mask = (in_band[None] & in_clip.unfold(0, window, QUERY_BLOCK_TOKENS)[:, None]) | (distance == 0)[None]
        attended = F.scaled_dot_product_attention(
            query_blocks.transpose(1, 2),
            key_blocks.transpose(1, 2),
            value_blocks.transpose(1, 2),
            attn_mask=mask[:, None],
        )
        return self.attention_out(attended.transpose(1, 2).reshape(-1, width)[: last - first])

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        pass_tokens = BLOCKS_PER_PASS * QUERY_BLOCK_TOKENS
        parts: list[torch.Tensor] = []
        for first in range(0, tokens.shape[0], pass_tokens):
            last = min(tokens.shape[0], first + pass_tokens)
            part = tokens[first:last] + self.attention_scale * self.attend(tokens, first, last)
            parts.append(part + self.ffn_scale * self.ffn(self.norm2(part)))
        return torch.cat(parts)


class WaveStage(nn.Module):
    """Layers at one token rate between input/output projections, followed by temporal token merge."""

    def __init__(
        self,
        input_width: int | None,
        width: int,
        output_width: int,
        layers: int,
        heads: int,
        feedforward: int,
        context: int,
        lookahead: int,
        merge_after: int,
    ) -> None:
        super().__init__()
        self.input_proj: nn.Module = nn.Identity() if input_width is None else nn.Linear(input_width, width, bias=False)
        self.layers = nn.ModuleList(WaveLayer(width, heads, feedforward, context, lookahead) for _ in range(layers))
        self.output_proj = nn.Linear(width, output_width, bias=False)
        self.merge_after = merge_after

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        tokens = self.input_proj(tokens)
        for layer in self.layers:
            tokens = layer(tokens)
        tokens = self.output_proj(tokens)
        return (
            tokens.view(-1, self.merge_after, tokens.shape[1])
            .transpose(1, 2)
            .reshape(-1, self.merge_after * tokens.shape[1])
        )


class WaveEncoder(nn.Module):
    """Mono float32 audio ``[samples]`` at 44.1 kHz -> float32 latents ``[frames, latent_dim]`` at 15 Hz."""

    def __init__(self, layout: dict, shapes: dict[str, tuple[int, ...]]) -> None:
        super().__init__()
        self.sample_rate = int(layout["sample_rate"])
        self.internal_sample_rate = int(layout["internal_sample_rate"])
        self.frame_samples = int(layout["frame_samples"])
        self.internal_frame_samples = int(layout["internal_frame_samples"])
        self.patch_samples = int(layout["patch_samples"])
        gcd = math.gcd(self.sample_rate, self.internal_sample_rate)
        self.input_ratio = self.sample_rate // gcd
        self.output_ratio = self.internal_sample_rate // gcd
        kernel = sinc_kernel(
            self.sample_rate,
            self.internal_sample_rate,
            phase_dtype=torch.int64,
            lowpass_filter_width=int(layout["resample"]["lowpass_filter_width"]),
            rolloff=float(layout["resample"]["rolloff"]),
        )
        self.register_buffer("resample_kernel", kernel, persistent=False)
        self.encoder = nn.ModuleDict()
        for stage in layout["stages"]:
            prefix = str(stage["prefix"])
            layer_count = len(
                {name[len(prefix) :].split(".")[2] for name in shapes if name.startswith(f"{prefix}.layers.")}
            )
            feedforward, stage_width = shapes[f"{prefix}.layers.0.ffn.0.weight"]
            input_shape = shapes.get(f"{prefix}.input_proj.weight")
            name = prefix.replace(".", "/")
            self.encoder[name] = WaveStage(
                input_width=None if input_shape is None else input_shape[1],
                width=stage_width,
                output_width=shapes[f"{prefix}.output_proj.weight"][0],
                layers=layer_count,
                heads=int(stage["heads"]),
                feedforward=feedforward,
                context=int(stage["context"]),
                lookahead=int(layout["lookahead"]),
                merge_after=int(stage["merge_after"]),
            )
        last_stage = next(reversed(self.encoder.values()))
        self.latent_dim = last_stage.output_proj.out_features * last_stage.merge_after
        self.lock = threading.Lock()

    def checkpoint_state(self, weights: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        prefixes = {name.replace("/", "."): name for name in self.encoder}
        state: dict[str, torch.Tensor] = {}
        for checkpoint_name, tensor in weights.items():
            prefix = max((c for c in prefixes if checkpoint_name.startswith(f"{c}.")), key=len)
            state[f"encoder.{prefixes[prefix]}{checkpoint_name[len(prefix) :]}"] = tensor
        return state

    @torch.no_grad()
    def encode(self, waveform: torch.Tensor) -> torch.Tensor:
        """Encode a 44.1 kHz mono clip to float32 latents ``[frames, latent_dim]`` on CPU."""
        samples = waveform.reshape(-1)
        frame_count = -(-samples.shape[0] // self.frame_samples)
        if frame_count == 0:
            return torch.zeros((0, self.latent_dim), dtype=torch.float32)
        device = self.resample_kernel.device
        with self.lock:
            padded = torch.zeros((frame_count + 3) * self.frame_samples, dtype=torch.float32, device=device)
            padded[self.frame_samples : self.frame_samples + samples.shape[0]] = samples.to(
                device=device, dtype=torch.float32
            )
            with torch.autocast(device.type, enabled=False):
                internal = sinc_resample(
                    padded[None], self.resample_kernel, self.input_ratio, self.output_ratio, use_matmul=True
                )[0]
            tokens = internal[self.internal_frame_samples : (frame_count + 1) * self.internal_frame_samples].view(
                -1, self.patch_samples
            )
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                for stage in self.encoder.values():
                    tokens = stage(tokens)
            return tokens.float().cpu()


def resolve_wave_encoder_path(
    model_name_or_path: str,
    wave_encoder_file: str = WAVE_ENCODER_FILE,
    *,
    revision: str | None = None,
) -> Path | None:
    """Resolve ``wave_encoder.safetensors`` from a local model directory or Hugging Face Hub repo."""
    candidate = Path(wave_encoder_file)
    if candidate.is_file():
        return candidate
    local_dir = Path(model_name_or_path)
    if local_dir.is_dir():
        p = local_dir / wave_encoder_file
        return p if p.is_file() else None
    cached = try_to_load_from_cache(model_name_or_path, wave_encoder_file, revision=revision)
    if isinstance(cached, str) and os.path.isfile(cached):
        return Path(cached)
    try:
        from vllm_omni.transformers_utils.repo_utils import hf_api

        downloaded = hf_api().hf_hub_download(model_name_or_path, wave_encoder_file, revision=revision)
        return Path(downloaded) if os.path.isfile(downloaded) else None
    except (OSError, ValueError) as exc:
        logger.debug("Wave encoder %s not resolved from %s: %s", wave_encoder_file, model_name_or_path, exc)
        return None


def load_wave_encoder(path: str | os.PathLike, device: torch.device | str) -> WaveEncoder:
    """Load ``wave_encoder.safetensors`` (float32 weights + layout metadata) onto ``device``."""
    with safe_open(str(path), framework="pt") as weights_file:
        metadata = weights_file.metadata() or {}
        weights = {name: weights_file.get_tensor(name).float() for name in weights_file.keys()}
    encoder = WaveEncoder(
        json.loads(metadata["layout"]),
        {name: tuple(tensor.shape) for name, tensor in weights.items()},
    )
    state = encoder.checkpoint_state(weights)
    missing, unexpected = encoder.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise ValueError(f"wave encoder weights do not match: missing={missing}, unexpected={unexpected}")
    encoder.requires_grad_(False)
    encoder.eval()
    encoder.to(device)
    logger.info(
        "Loaded Zonos3 wave encoder (step=%s, params=%s) from %s on %s",
        metadata.get("step"),
        metadata.get("parameters"),
        path,
        device,
    )
    return encoder


def frame_index_mixed(lengths: Sequence[int], xs: Sequence[int], width: int) -> torch.Tensor:
    """Build ``[G, width]`` int64 frame gather indices; padded slots are ``-1``."""
    width_i = int(width)
    rows: list[torch.Tensor] = []
    offset = 0
    slots = torch.arange(width_i)
    for n, x in zip(lengths, xs, strict=True):
        n_i, x_i = int(n), int(x)
        if not 1 <= x_i <= width_i:
            raise ValueError(f"segment x must be in [1, {width_i}], got {x_i}")
        g = compressed_rows(n_i, x_i)
        local = torch.arange(g)[:, None] * x_i + slots
        valid = (slots < x_i) & (local < n_i)
        rows.append(torch.where(valid, local + offset, -1))
        offset += n_i
    return torch.cat(rows) if rows else torch.zeros((0, width_i), dtype=torch.long)


def segment_positions(cu_frames: torch.Tensor, n_frames: int) -> torch.Tensor:
    """Per-frame position ``[F]`` inside its own segment."""
    cu = cu_frames.to(torch.long)
    positions = torch.arange(n_frames, device=cu.device)
    seq_idx = torch.bucketize(positions, cu, right=True) - 1
    return positions - cu[seq_idx]


def group_frames(frames: torch.Tensor, frame_index: torch.Tensor, x: int) -> torch.Tensor:
    """Gather ``[F, D]`` frames by ``[G, x]`` indices -> ``[G, x * D]`` (zero where index is -1)."""
    n_frames = frames.shape[0]
    padded = torch.cat((frames, frames.new_zeros((1, frames.shape[1]))), dim=0)
    index = torch.where(frame_index < 0, n_frames, frame_index)
    return padded[index.long()].reshape(index.shape[0], int(x) * frames.shape[1])


class RefcompDequantizer(SemanticResidualQuantizer):
    """Frozen FP32 dequantizer mapping ``codes [F, 10]`` -> ``z [F, 1024]`` per segment."""

    @classmethod
    def from_artifact(cls, codec_dir: str | Path, device: torch.device | str) -> RefcompDequantizer:
        with safe_open(Path(codec_dir) / DECODER_FILE, framework="pt", device="cpu") as checkpoint:
            weights = {
                name.removeprefix("quantizer."): checkpoint.get_tensor(name)
                for name in checkpoint.keys()
                if name.startswith("quantizer.")
            }
        with torch.device("cpu"):
            dequantizer = cls()
        dequantizer.load_state_dict(weights)
        return dequantizer.to(device=device, dtype=torch.float32).eval().requires_grad_(False)

    @torch.no_grad()
    def latents(self, codes: torch.Tensor, cu_frames: torch.Tensor) -> torch.Tensor:
        blocks, projection = self.semantic_head[:-1], self.semantic_head[-1]
        device = projection.weight.device
        codes = codes.to(device=device, dtype=torch.long)
        cu = cu_frames.to(device=device, dtype=torch.long)
        n_frames = codes.shape[0]
        if n_frames == 0:
            return torch.zeros((0, projection.out_channels), device=device, dtype=torch.float32)
        gap = blocks[0].dwconv.left_padding if blocks else 0
        positions = torch.arange(n_frames, device=device)
        segment = torch.searchsorted(cu[1:].contiguous(), positions, right=True)
        gidx = positions + gap * (segment + 1)
        n_flat = n_frames + gap * (cu.numel() - 1)
        q = torch.zeros((n_flat, projection.in_channels), device=device, dtype=torch.float32)
        keep = torch.zeros((n_flat, 1), device=device, dtype=torch.float32)
        q[gidx] = self.semantic_quantizer.decode(codes[:, 0])
        keep.index_fill_(0, gidx, 1.0)
        for block in blocks:
            q = block((q * keep).t().unsqueeze(0))[0].t()
        z = F.linear(q[gidx], projection.weight.squeeze(-1), projection.bias)
        for i, quantizer in enumerate(self.residual_quantizers, start=1):
            z = z + quantizer.decode(codes[:, i])
        return z


class RefcompTransformerLayer(nn.Module):
    """Single bidirectional transformer layer inside ``refcomp_transformer``."""

    def __init__(self, dim: int, head_dim: int, ffn_hidden: int, eps: float) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.num_heads = dim // head_dim
        self.attention_norm = nn.RMSNorm(dim, eps=eps)
        self.wqkv = nn.Linear(dim, 3 * dim, bias=False)
        self.temp = nn.Parameter(torch.ones(1, self.num_heads, 1))
        self.wo = nn.Linear(dim, dim, bias=False)
        self.ffn_norm = nn.RMSNorm(dim, eps=eps)
        self.w13 = nn.Linear(dim, 2 * ffn_hidden, bias=False)
        self.w2 = nn.Linear(ffn_hidden, dim, bias=False)

    def forward(
        self,
        h: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cu: list[int],
    ) -> torch.Tensor:
        a = self.attention_norm(h)
        qkv = self.wqkv(a).unflatten(-1, (-1, self.head_dim))
        q, k, v = qkv.split(self.num_heads, dim=-2)
        q = F.rms_norm(q, (self.head_dim,), eps=1e-6) * self.temp.abs().view(1, self.num_heads, 1).to(q.dtype)
        k = F.rms_norm(k, (self.head_dim,), eps=1e-6)
        q = apply_interleaved_rope(q, cos, sin)
        k = apply_interleaved_rope(k, cos, sin)

        out = torch.empty_like(q)
        with sdpa_kernel(CODEC_ATTENTION_BACKENDS):
            for lo, hi in pairwise(cu):
                if hi > lo:
                    qs = q[lo:hi].transpose(0, 1).unsqueeze(0)
                    ks = k[lo:hi].transpose(0, 1).unsqueeze(0)
                    vs = v[lo:hi].transpose(0, 1).unsqueeze(0)
                    out[lo:hi] = F.scaled_dot_product_attention(qs, ks, vs, is_causal=False)[0].transpose(0, 1)

        h = h + self.wo(out.flatten(-2))
        ag, g = self.w13(self.ffn_norm(h)).chunk(2, dim=-1)
        return h + self.w2(ag * F.silu(g))


class RefcompTransformer(nn.Module):
    """16-layer reference audio encoder matching HF ``model.refcomp_transformer.*`` weights."""

    def __init__(self, config: Zonos3SmallConfig) -> None:
        super().__init__()
        dim = config.refcomp_enc_dim
        latent_dim = config.refcomp_latent_dim
        ffn_hidden = config.refcomp_enc_hidden
        eps = config.rms_norm_eps
        self.x = config.refcomp_x
        self.in_norm = nn.RMSNorm(latent_dim, eps=eps)
        self.w_in = nn.Linear(latent_dim, dim, bias=False)
        self.layers = nn.ModuleList(
            RefcompTransformerLayer(dim, config.refcomp_enc_head_dim, ffn_hidden, eps)
            for _ in range(config.refcomp_enc_layers)
        )
        self.out_norm = nn.RMSNorm(dim, eps=eps)
        self.proj1 = nn.Linear(dim * self.x, config.hidden_size, bias=False)
        self.proj2 = nn.Linear(config.hidden_size, config.hidden_size, bias=False)

    def forward(
        self,
        z: torch.Tensor,
        cu_frames: torch.Tensor,
        frame_index: torch.Tensor,
        rope: torch.Tensor,
    ) -> torch.Tensor:
        cs = rope[segment_positions(cu_frames, z.shape[0])]
        cos, sin = cs[..., 0].unsqueeze(1), cs[..., 1].unsqueeze(1)
        h = self.w_in(self.in_norm(z))
        cu = cu_frames.tolist()
        for layer in self.layers:
            h = layer(h, cos, sin, cu)
        h = self.out_norm(h)
        rows = group_frames(h, frame_index, self.x)
        return self.proj2(F.gelu(self.proj1(rows)))


class RefcompModule(nn.Module):
    """Complete reference-audio compressor: ``refcomp_projection + refcomp_transformer``."""

    def __init__(self, config: Zonos3SmallConfig) -> None:
        super().__init__()
        self.x = config.refcomp_x
        self.hidden_size = config.hidden_size
        self.head_dim = config.refcomp_enc_head_dim
        self.max_seqlen = config.max_position_embeddings
        self.rope_theta = config.rope_theta
        self.refcomp_projection = nn.Linear(config.refcomp_latent_dim * config.refcomp_x, config.hidden_size, bias=True)
        self.refcomp_transformer = RefcompTransformer(config)
        self.dequantizer: RefcompDequantizer | None = None
        self._rope_cache: torch.Tensor | None = None

    def _get_rope(self, device: torch.device) -> torch.Tensor:
        if self._rope_cache is None or self._rope_cache.device != device:
            self._rope_cache = rope_table(self.head_dim, self.max_seqlen, self.rope_theta, device=device)
        return self._rope_cache

    @torch.no_grad()
    def encode_segments(self, segments: Sequence[tuple[torch.Tensor, int]]) -> torch.Tensor:
        """Compress ``[(codes_or_latents, x), ...]`` -> ``[G, hidden_size]`` reference rows.

        Integer segments ``[F, 10]`` are ZAC-1 codec codes passed through the frozen dequantizer;
        floating-point segments ``[F, latent_dim]`` are wave-encoder latents and bypass the dequantizer.
        """
        device = self.refcomp_projection.weight.device
        dtype = self.refcomp_projection.weight.dtype
        if not segments:
            return torch.zeros((0, self.hidden_size), device=device, dtype=dtype)
        lengths = [int(c.shape[0]) for c, _ in segments]
        cu = torch.tensor(list(accumulate(lengths, initial=0)), dtype=torch.long, device=device)
        fi = frame_index_mixed(lengths, [x for _, x in segments], self.x).to(device)
        inputs = [c for c, _ in segments]
        if len(inputs) > 1 and not any(c.is_floating_point() for c in inputs):
            inputs = [torch.cat([c.to(device=device, dtype=torch.long) for c in inputs])]
        parts = []
        for c in inputs:
            if not c.is_floating_point():
                if self.dequantizer is None:
                    raise RuntimeError(
                        "RefcompDequantizer is not loaded; call attach_codec_components() with ZAC-1 codec weights."
                    )
                offsets = cu if len(inputs) == 1 else cu.new_tensor([0, c.shape[0]])
                c = self.dequantizer.latents(c, offsets)
            parts.append(c.to(device=device, dtype=torch.bfloat16))
        z = (parts[0] if len(parts) == 1 else torch.cat(parts)).to(dtype)
        proj = self.refcomp_projection(group_frames(z, fi, self.x))
        enc = self.refcomp_transformer(z, cu, fi, self._get_rope(device))
        return proj + enc
