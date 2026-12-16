# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Adapted from SGLang's runtime/models/vaes/vidu_s3.py.
"""Vidu S3 video codec: Wan2.2 encoder + LightVAE decoder.

Backed by ``OmniAutoencoderKLWan``, vLLM-Omni's distributed Wan VAE.
The encoder uses the teacher Wan2.2 checkpoint; the decoder uses the pruned
LightVAE checkpoint (``decoder_base_dim=64``).  Both are loaded into a single
``OmniAutoencoderKLWan`` instance with ``decoder_base_dim=64``.

Chunked causal decode
---------------------
A video is decoded one refiner window at a time, and each window continues the
causal decoder state (``vae._feat_map``) left by the previous one.  Two paths
would break that chain without the ``OmniAutoencoderKLWan`` support hooks:

* ``decode`` clears the cache on every call, so ``decode_chunk`` passes
  ``keep_cache=True`` with an explicit ``first_chunk``.
* Editing re-encodes the last decoded frame between windows, and every Wan
  encode path calls ``clear_cache()``, which also drops the decoder state.
  ``encode`` therefore restores the decoder's ``_feat_map`` afterwards.

Weight layout on disk::

    <root>/local/video_vae/Wan2.2_VAE.pth   # Wan2.2 encoder (or <root>/Wan2.2_VAE.pth)
    <root>/lightvae/decoder.safetensors     # LightVAE EMA decoder
"""

from __future__ import annotations

from pathlib import Path
from types import MethodType

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_wan import (
    OmniAutoencoderKLWan,
)

from .utils import resolve_gpu_device

# ---------------------------------------------------------------------------
# Architecture constants
# ---------------------------------------------------------------------------

# Latent-space statistics from Wan2.2 (used to normalise/denormalise latents).
LATENTS_MEAN: tuple[float, ...] = (
    -0.2289,
    -0.0052,
    -0.1323,
    -0.2339,
    -0.2799,
    0.0174,
    0.1838,
    0.1557,
    -0.1382,
    0.0542,
    0.2813,
    0.0891,
    0.157,
    -0.0098,
    0.0375,
    -0.1825,
    -0.2246,
    -0.1207,
    -0.0698,
    0.5109,
    0.2665,
    -0.2108,
    -0.2158,
    0.2502,
    -0.2055,
    -0.0322,
    0.1109,
    0.1567,
    -0.0729,
    0.0899,
    -0.2799,
    -0.123,
    -0.0313,
    -0.1649,
    0.0117,
    0.0723,
    -0.2839,
    -0.2083,
    -0.052,
    0.3748,
    0.0152,
    0.1957,
    0.1433,
    -0.2944,
    0.3573,
    -0.0548,
    -0.1681,
    -0.0667,
)
LATENTS_STD: tuple[float, ...] = (
    0.4765,
    1.0364,
    0.4514,
    1.1677,
    0.5313,
    0.499,
    0.4818,
    0.5013,
    0.8158,
    1.0344,
    0.5894,
    1.0901,
    0.6885,
    0.6165,
    0.8454,
    0.4978,
    0.5759,
    0.3523,
    0.7135,
    0.6804,
    0.5833,
    1.4146,
    0.8986,
    0.5659,
    0.7069,
    0.5338,
    0.4889,
    0.4917,
    0.4069,
    0.4999,
    0.6866,
    0.4093,
    0.5709,
    0.6065,
    0.6415,
    0.4944,
    0.5726,
    1.2042,
    0.5458,
    1.6887,
    0.3971,
    1.06,
    0.3943,
    0.5537,
    0.5444,
    0.4089,
    0.7468,
    0.7744,
)

# Shared autoencoder structure (Wan2.2 / Vidu S3 compatible).
VAE_BASE_CONFIG: dict = {
    "_class_name": "AutoencoderKLWan",
    "base_dim": 160,
    "z_dim": 48,
    "dim_mult": [1, 2, 4, 4],
    "num_res_blocks": 2,
    "attn_scales": [],
    "temperal_downsample": [False, True, True],
    "dropout": 0.0,
    "in_channels": 12,
    "out_channels": 12,
    "patch_size": 2,
    "scale_factor_temporal": 4,
    "scale_factor_spatial": 16,
    "is_residual": True,
    "latents_mean": list(LATENTS_MEAN),
    "latents_std": list(LATENTS_STD),
}

# Wan2.2 encoder uses base_dim=256 decoder; LightVAE decoder is pruned to 64.
UNIFIED_CONFIG = {**VAE_BASE_CONFIG, "decoder_base_dim": 64}


def install_image_conv2d(vae: OmniAutoencoderKLWan) -> int:
    """Specialize encoder convolutions for a single frame with no causal cache."""
    from diffusers.models.autoencoders.autoencoder_kl_wan import WanCausalConv3d

    def specialize(conv: WanCausalConv3d) -> None:
        original = conv.forward
        conv.register_buffer("_vidu_image_weight", conv.weight[:, :, -1].contiguous(), persistent=False)

        def forward(self, x, cache_x=None):
            if x.shape[2] != 1 or cache_x is not None:
                return original(x, cache_x)
            x = F.pad(x[:, :, 0], self._padding[:4])
            return F.conv2d(
                x,
                self._vidu_image_weight,
                self.bias,
                self.stride[1:],
                dilation=self.dilation[1:],
                groups=self.groups,
            ).unsqueeze(2)

        conv.forward = MethodType(forward, conv)

    count = 0
    for name, conv in vae.named_modules():
        if (
            type(conv) is WanCausalConv3d
            and (name.startswith("encoder.") or name == "quant_conv")
            and conv.stride[0] == conv.dilation[0] == 1
            and conv._padding[4:] == (conv.kernel_size[0] - 1, 0)
        ):
            specialize(conv)
            count += 1
    return count


def install_decoder_implicit_spatial_padding(vae: OmniAutoencoderKLWan) -> int:
    """Pass symmetric spatial padding to Conv3D while keeping the causal time input."""
    from diffusers.models.autoencoders.autoencoder_kl_wan import WanCausalConv3d

    def specialize(conv: WanCausalConv3d, pad_w: int, pad_h: int, left: int) -> None:
        def forward(self, x, cache_x=None):
            tpad = left
            if cache_x is not None and left:
                cache_x = cache_x.to(x.device)
                x = torch.cat((cache_x, x), dim=2)
                tpad -= cache_x.shape[2]
            if tpad:
                x = F.pad(x, (0, 0, 0, 0, tpad, 0))
            return F.conv3d(
                x,
                self.weight,
                self.bias,
                padding=(0, pad_h, pad_w),
                groups=self.groups,
            )

        conv.forward = MethodType(forward, conv)

    count = 0
    for conv in vae.decoder.modules():
        if type(conv) is not WanCausalConv3d or conv.stride != (1, 1, 1) or conv.dilation != (1, 1, 1):
            continue
        pad_w, right, pad_h, bottom, left, end = conv._padding
        if pad_w == right and pad_h == bottom and end == 0 and (pad_w or pad_h):
            specialize(conv, pad_w, pad_h, left)
            count += 1
    return count


# ---------------------------------------------------------------------------
# Codec
# ---------------------------------------------------------------------------


class ViduS3VideoCodec(nn.Module):
    """Vidu S3 video codec backed by one ``OmniAutoencoderKLWan``.

    The encoder weights come from the Wan2.2 checkpoint; the decoder weights
    come from the pruned LightVAE checkpoint (``decoder_base_dim=64``).

    Each video starts with empty causal state,
    then ``decode_chunk()`` runs once per refiner window, in order
    (``encode()`` may run in between). With a ``group`` of more than one
    rank, encode and decode are split spatially across its ranks. Use
    ``decode_group`` to shard only decode and keep the encoder replicated.
    """

    def __init__(
        self,
        teacher: Path,
        student: Path,
        group: dist.ProcessGroup | None = None,
        device: torch.device | str | int | None = None,
        *,
        decode_group: dist.ProcessGroup | None = None,
        compact_decode_gather: bool = False,
    ) -> None:
        super().__init__()
        self.group = group
        self.decode_group = group if decode_group is None else decode_group
        self.compact_decode_gather = compact_decode_gather
        self.vae: OmniAutoencoderKLWan = self.load_vae(teacher, student)
        # create _feat_map now so encode() always has decoder state to restore
        self.vae.clear_cache()

        mean = torch.tensor(LATENTS_MEAN, dtype=torch.bfloat16).view(1, 48, 1, 1, 1)
        std = torch.tensor(LATENTS_STD, dtype=torch.bfloat16).view_as(mean)
        self.register_buffer("mean", mean, persistent=False)
        self.register_buffer("inv_std", 1 / std, persistent=False)
        device = resolve_gpu_device(device, default="cpu")
        self.causal_decode_started = False
        self.to(device).eval().requires_grad_(False)

    @property
    def device(self) -> torch.device:
        return self.mean.device

    def load_vae(self, teacher: Path, student: Path) -> OmniAutoencoderKLWan:
        """Build one ``OmniAutoencoderKLWan`` with Wan2.2 encoder + LightVAE decoder."""
        from .weights import load_vidu_s3_vae_weights

        state = load_vidu_s3_vae_weights(teacher, student)

        with torch.device("meta"):
            vae = OmniAutoencoderKLWan.from_config(UNIFIED_CONFIG)

        # We load keys that exist in this unified config's state_dict.
        # The encoder weights come from teacher (decoder_base_dim=256 portion
        # shares keys with our decoder_base_dim=64 build for the encoder side).
        vae_state: dict[str, torch.Tensor] = {}
        for name, target in vae.state_dict().items():
            source = state.get(name)
            if source is None:
                raise ValueError(f"Missing Vidu S3 VAE weight: {name}")
            if tuple(source.shape) != tuple(target.shape):
                raise ValueError(f"{name}: expected {tuple(target.shape)}, got {tuple(source.shape)}")
            vae_state[name] = source.to(torch.bfloat16)

        unused = set(state) - set(vae_state)
        if unused:
            raise ValueError(f"Unused Vidu S3 VAE weights: {sorted(unused)[:5]}…")

        vae.load_state_dict(vae_state, strict=True, assign=True)
        return vae.eval().requires_grad_(False)

    # ── normalisation helpers ────────────────────────────────────────────────

    def to_latent(self, z: torch.Tensor) -> torch.Tensor:
        return (z.to(self.mean) - self.mean) * self.inv_std

    def from_latent(self, z: torch.Tensor) -> torch.Tensor:
        return z.to(self.mean) / self.inv_std + self.mean

    # ── encode ───────────────────────────────────────────────────────────────

    def encode_tile(self, pixels: torch.Tensor) -> torch.Tensor:
        posterior = self.vae.encode(pixels.contiguous()).latent_dist
        return self.to_latent(posterior.mode())

    def encode_tiles(self, pixels: torch.Tensor) -> torch.Tensor:
        """Tiled encode for large spatial inputs with blended seam."""
        rows = [
            [self.encode_tile(pixels[..., y : y + 256, x : x + 256]) for x in range(0, pixels.size(-1), 192)]
            for y in range(0, pixels.size(-2), 192)
        ]
        for i, row in enumerate(rows):
            for j, tile in enumerate(row):
                for dim, prev in ((-2, rows[i - 1][j] if i else None), (-1, row[j - 1] if j else None)):
                    if prev is None:
                        continue
                    ov = min(4, tile.size(dim), prev.size(dim))
                    shape = [1] * tile.ndim
                    shape[dim] = ov
                    w = torch.linspace(0, 1, ov, device=tile.device, dtype=tile.dtype).view(shape)
                    head = tile.narrow(dim, 0, ov)
                    head.copy_(prev.narrow(dim, prev.size(dim) - ov, ov) * (1 - w) + head * w)
        return torch.cat(
            [torch.cat([t[..., :12, :12] for t in row], dim=-1) for row in rows],
            dim=-2,
        )

    @torch.inference_mode()
    def encode(self, pixels: torch.Tensor, *, image: bool = False) -> torch.Tensor:
        """Spatially-sharded encode; returns float32 normalised latents.

        When ``world_size == 1`` the encode runs locally without any
        collective. Otherwise each rank encodes a horizontal/vertical shard
        and the results are all-gathered.

        diffusers' ``AutoencoderKLWan._encode`` calls ``clear_cache()`` on its
        first line (and again when it returns), which would wipe the decoder's
        causal ``_feat_map`` accumulated by ``decode_chunk``.  Save and restore
        the decoder state around the encode so the causal decode chain
        survives.  Only ``_feat_map`` needs restoring: every decoder call
        resets ``_conv_idx`` itself and ``_conv_num`` never changes.
        """
        saved_feat_map = self.vae._feat_map
        try:
            pixels = pixels.to(self.mean)
            size = 1 if self.group is None else dist.get_world_size(self.group)
            if size == 1:
                use_tiling = not image and pixels.size(-2) * pixels.size(-1) > 1376 * 224
                result = (self.encode_tiles(pixels) if use_tiling else self.encode_tile(pixels)).float()
            else:
                rank = dist.get_rank(self.group)
                h, w = pixels.shape[-2:]
                pad_h, pad_w = (-h // 16) % size, (-w // 16) % size
                axis = -1 if pad_w <= pad_h else -2
                pad = min(pad_h, pad_w)
                original = pixels.size(axis) // 16
                pixels = F.pad(pixels, (0, 16 * pad, 0, 0) if axis == -1 else (0, 0, 0, 16 * pad))
                width = pixels.size(axis) // (16 * size)
                start = rank * width
                left = min(max(start - 1, 0), max(0, width * size - width - 2))
                end = min(left + width + 2, width * size)
                local = pixels.narrow(axis, left * 16, (end - left) * 16)
                use_tiling = not image and local.size(-2) * local.size(-1) > 1376 * 224
                z = self.encode_tiles(local) if use_tiling else self.encode_tile(local)
                z = z.narrow(axis, start - left, width).contiguous()
                parts = [torch.empty_like(z) for rank_index in range(size)]
                dist.all_gather(parts, z, group=self.group)
                result = torch.cat(parts, dim=axis).narrow(axis, 0, original).float()
            return result
        finally:
            # Restore the decoder state wiped by the encoder's clear_cache().
            self.vae._feat_map = saved_feat_map

    # ── decode ───────────────────────────────────────────────────────────────

    @torch.inference_mode()
    def reset_causal_state(self) -> None:
        self.vae.clear_cache()
        self.causal_decode_started = False

    @torch.inference_mode()
    def decode_chunk(self, z: torch.Tensor) -> torch.Tensor:
        """Causally decode one latent window; preserves decoder ``_feat_map``.

        Returns ``[1, 3, F, H, W]`` float32 in ``[-1, 1]``.

        ``_decode_temporal(keep_cache=True)`` skips the ``clear_cache()`` at
        the end of each chunk; the decoder's ``_feat_map`` therefore survives
        the interleaved ``encode()`` calls that build the next chunk's editing
        reference.
        """
        group = self.decode_group
        size = 1 if group is None else dist.get_world_size(group)
        z_scaled = self.from_latent(z)

        if size == 1:
            return self.decode_local(z_scaled)

        rank = dist.get_rank(group)
        axis = -2 if z_scaled.size(-2) >= z_scaled.size(-1) else -1
        total = z_scaled.size(axis)
        halo = 4
        if size >= 3 and total - 2 * halo >= size:
            base, rem = divmod(total - 2 * halo, size)
            widths = [base] * size
            widths[0] += halo
            widths[-1] += halo
            for i in range(rem):
                widths[1 + i % (size - 2)] += 1
        else:
            base, rem = divmod(total, size)
            widths = [base + int(i < rem) for i in range(size)]
        start = sum(widths[:rank])
        left = max(0, start - halo)
        end = min(total, start + widths[rank] + halo)
        local = z_scaled.narrow(axis, left, end - left)
        pixels = self.decode_local(local, keep_dtype=self.compact_decode_gather)
        pixels = pixels.narrow(axis, (start - left) * 16, widths[rank] * 16).contiguous()
        pad = (max(widths) - widths[rank]) * 16
        padded = F.pad(pixels, (0, pad) if axis == -1 else (0, 0, 0, pad))
        if self.compact_decode_gather:
            packed = padded.new_empty((size, *padded.shape))
            dist.all_gather_into_tensor(packed.flatten(0, 1), padded.contiguous(), group=group)
            parts = packed.unbind()
        else:
            parts = [torch.empty_like(padded) for _ in widths]
            dist.all_gather(parts, padded, group=group)
        frames = torch.cat([p.narrow(axis, 0, w * 16) for p, w in zip(parts, widths)], dim=axis)
        return frames.float()

    def decode_local(self, z_scaled: torch.Tensor, *, keep_dtype: bool = False) -> torch.Tensor:
        """Single-rank frame-by-frame causal decode via ``_decode_temporal``."""
        result = self.vae._decode_temporal(
            z_scaled,
            keep_cache=True,
            first_chunk=not self.causal_decode_started,
            return_dict=False,
        )
        self.causal_decode_started = True
        # _decode_temporal(keep_cache=True) returns a tuple (tensor,)
        return result[0] if keep_dtype else result[0].float()
