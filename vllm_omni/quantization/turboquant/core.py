# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""PyTorch reference implementation of TurboQuant (arXiv:2504.19874).

Input layout is [..., tokens, head_dim]. Each leading index has its own
channel partition, shared across the tokens in this block. Rotations and
Gaussian sketches are regenerated from seeds, not stored with each block.
"""

from dataclasses import dataclass
from math import pi, sqrt

import torch
import torch.nn.functional as F
from torch import Tensor

from .config import TurboQuantConfig

# Positive half of the standard normal Lloyd-Max codebooks. Iterate conditional
# Gaussian means between adjacent midpoints, with outer bounds at +/- infinity.
_CENTROIDS = {
    1: (0.797884561,),
    2: (0.452780035, 1.510417608),
    3: (0.245094179, 0.756005281, 1.343909279, 2.151945705),
    4: (0.128395030, 0.388048299, 0.656759119, 0.942340456, 1.256231197, 1.618046386, 2.069017227, 2.732589571),
}


def _levels(bits: int, device: torch.device) -> Tensor:
    positive = torch.tensor(_CENTROIDS[bits], dtype=torch.float32, device=device)
    return torch.cat((-positive.flip(0), positive))


def _pack(codes: Tensor, bits: int) -> Tensor:
    """Pack bit planes, least significant bit first within each byte."""
    planes = torch.arange(bits, device=codes.device, dtype=torch.uint8)
    binary = (codes.to(torch.uint8).unsqueeze(-2) >> planes[:, None]) & 1
    stream = binary.flatten(-2)
    stream = F.pad(stream, (0, -stream.size(-1) % 8))
    shifts = torch.arange(8, device=codes.device, dtype=torch.uint8)
    return (stream.unflatten(-1, (-1, 8)) << shifts).sum(-1, dtype=torch.uint8)


def _unpack(payload: Tensor, bits: int, width: int) -> Tensor:
    shifts = torch.arange(8, device=payload.device, dtype=torch.uint8)
    stream = ((payload.unsqueeze(-1) >> shifts) & 1).flatten(-2)
    binary = stream[..., : bits * width].unflatten(-1, (bits, width))
    return (binary << shifts[:bits, None]).sum(-2)


def _hadamard(x: Tensor) -> Tensor:
    """Orthonormal Walsh-Hadamard transform, its own inverse."""
    width = x.size(-1)
    step = 1
    while step < width:
        left, right = x.unflatten(-1, (-1, 2, step)).unbind(-2)
        x = torch.stack((left + right, left - right), dim=-2).flatten(-3)
        step *= 2
    return x / sqrt(width)


def _rotation_signs(width: int, seed: int, device: torch.device) -> Tensor:
    # Generate on CPU so the same payload can also be decoded on another device.
    rng = torch.Generator(device="cpu").manual_seed(seed)
    signs = torch.randint(2, (width,), generator=rng, device="cpu")
    return (2 * signs - 1).to(device=device, dtype=torch.float32)


def _projection(width: int, seed: int, device: torch.device) -> Tensor:
    rng = torch.Generator(device="cpu").manual_seed(seed + 1)
    return torch.randn(width, width, generator=rng, device="cpu", dtype=torch.float32).to(device)


@dataclass(frozen=True)
class _Group:
    channels: int
    bits: int
    seed: int
    codes: Tensor
    scale: Tensor
    signs: Tensor | None
    residual_rms: Tensor | None

    @property
    def nbytes(self) -> int:
        return sum(t.nbytes for t in (self.codes, self.scale, self.signs, self.residual_rms) if t is not None)

    def decode(self) -> Tensor:
        width = 1 << (self.channels - 1).bit_length()
        device = self.codes.device
        mse_bits = self.bits - int(self.signs is not None)
        levels = _levels(mse_bits, device)
        rotated = levels[_unpack(self.codes, mse_bits, width)] * self.scale.float()
        if self.signs is not None and self.residual_rms is not None:
            signs = 2 * _unpack(self.signs, 1, width).float() - 1
            # For each Gaussian row s, E[sign(s @ r) s] = sqrt(2/pi) r / ||r||.
            # Average over all padded coordinates *before* inverting and cropping.
            correction = signs @ _projection(width, self.seed, device)
            rotated += correction * (sqrt(pi / (2 * width))) * self.residual_rms.float()
        x = _hadamard(rotated) * _rotation_signs(width, self.seed, device)
        return x[..., : self.channels]


def _encode_group(x: Tensor, bits: int, use_qjl: bool, seed: int) -> _Group:
    channels = x.size(-1)
    width = 1 << (channels - 1).bit_length()
    padded = F.pad(x.float(), (0, width - channels))
    rotated = _hadamard(padded * _rotation_signs(width, seed, x.device))
    scale = (rotated.norm(dim=-1, keepdim=True) / sqrt(width)).to(x.dtype)
    mse_bits = bits - int(use_qjl)
    levels = _levels(mse_bits, x.device)
    boundaries = (levels[1:] + levels[:-1]) / 2
    normalized = rotated / torch.where(scale == 0, 1.0, scale.float())
    indices = torch.bucketize(normalized, boundaries)
    signs = residual_rms = None
    if use_qjl:
        # Form the residual against the *stored* scale, including its rounding.
        residual = rotated - levels[indices] * scale.float()
        projected = residual @ _projection(width, seed, x.device).T
        signs = _pack(projected >= 0, 1)
        # Store ||r|| / sqrt(width) so a finite FP16 vector whose norm
        # exceeds 65504 does not overflow its metadata. Decode folds
        # sqrt(width) into the QJL coefficient.
        residual_rms = (residual.norm(dim=-1, keepdim=True) / sqrt(width)).to(x.dtype)
    return _Group(channels, bits, seed, _pack(indices, mse_bits), scale, signs, residual_rms)


@dataclass(frozen=True)
class QuantizedTensor:
    """A self-contained block with one or two independently encoded groups."""

    groups: tuple[_Group, ...]
    permutation: Tensor | None

    @property
    def nbytes(self) -> int:
        """Resident tensor bytes including scales, residual norms, padding and indices."""
        indices = 0 if self.permutation is None else self.permutation.nbytes
        return indices + sum(group.nbytes for group in self.groups)

    def _decode_float(self) -> Tensor:
        if self.permutation is None:
            return self.groups[0].decode()
        ordered = torch.cat([group.decode() for group in self.groups], dim=-1)
        return torch.empty_like(ordered).scatter_(-1, self.permutation.expand_as(ordered), ordered)

    def dequantize(self) -> Tensor:
        """Restore the original layout and dtype for ordinary attention."""
        return self._decode_float().to(self.groups[0].scale.dtype)

    def inner_product(self, query: Tensor) -> Tensor:
        """Return unscaled Q @ K.T in float32, unbiased over QJL sketches up to rounding."""
        with torch.autocast(device_type=query.device.type, enabled=False):
            return query.float() @ self._decode_float().transpose(-1, -2)


def _validate(x: Tensor) -> None:
    if x.ndim < 2 or x.numel() == 0:
        raise ValueError("expected a nonempty [..., tokens, head_dim] tensor")
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("expected float16, bfloat16 or float32")


@torch.no_grad()
def quantize(x: Tensor, config: TurboQuantConfig) -> QuantizedTensor:
    """Encode a key or value block. Ranking always precedes mixing and padding."""
    _validate(x)
    layout = config.resolve_groups(x.size(-1))
    permutation = None
    if len(layout) > 1:
        samples = x.float()
        scores = samples.var(dim=-2, correction=0, keepdim=True) if x.size(-2) > 1 else samples.abs()
        permutation = scores.argsort(dim=-1, descending=True, stable=True)
        x = x.gather(-1, permutation.expand_as(x))
    chunks = x.split([count for count, _ in layout], dim=-1)
    # Reserve two independent seeds (rotation, projection) per group.
    groups = tuple(
        _encode_group(chunk, bits, config.use_qjl, 4 * config.seed + 2 * i)
        for i, (chunk, (_, bits)) in enumerate(zip(chunks, layout))
    )
    return QuantizedTensor(groups, permutation)


def _sparse_keys(keys: Tensor, threshold: float) -> bool:
    # A single sparse head protects the entire key block. This optional
    # data-dependent decision synchronizes once on accelerators.
    normalized = F.normalize(keys.float(), dim=-1)
    kurtosis = keys.size(-1) * normalized.pow(4).sum(-1)
    return bool((kurtosis.mean(-1) >= threshold).any())


@torch.no_grad()
def quantize_kv(
    keys: Tensor,
    values: Tensor,
    config: TurboQuantConfig,
    *,
    qk_norm_detected: bool = False,
) -> tuple[Tensor | QuantizedTensor, QuantizedTensor]:
    """Keep the original K by reference when guarded. V is always compressed."""
    _validate(keys)
    _validate(values)
    if keys.shape[:-1] != values.shape[:-1] or keys.device != values.device:
        raise ValueError("keys and values must have matching batch, head, token dimensions and device")
    threshold = config.key_kurtosis_threshold
    guard = config.qk_norm_v_only and (qk_norm_detected or (threshold is not None and _sparse_keys(keys, threshold)))
    encoded_keys = keys if guard else quantize(keys, config)
    return encoded_keys, quantize(values, config)
