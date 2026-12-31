# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Opt-in PyTorch reference codec for KV blocks with channels last."""

import math
from dataclasses import dataclass
from functools import lru_cache

import torch
import torch.nn.functional as F

from .config import RotorQuantConfig
from .rotor import CliffordRotation

_POSITIVE_CENTROIDS = {
    2: (0.4527800346, 1.5104176085),
    3: (0.2450941789, 0.7560052812, 1.3439092785, 2.1519457045),
    4: (0.1283950299, 0.3880482995, 0.6567591185, 0.9423404565, 1.2562311973, 1.6180463860, 2.0690172265, 2.7325895710),
}


@lru_cache
def _codebook(width: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Return Gaussian Lloyd-Max conditional means and midpoint boundaries."""
    pos = _POSITIVE_CENTROIDS[width]
    centers = torch.tensor([-v for v in reversed(pos)] + list(pos), dtype=torch.float32, device=device)
    return centers, (centers[:-1] + centers[1:]) * 0.5


def _join_groups(parts: list[torch.Tensor]) -> torch.Tensor:
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)


def _pack_codes(codes: torch.Tensor, config: RotorQuantConfig) -> torch.Tensor:
    """Pack consecutive codes least-significant bit first, padding only at the end."""
    shifts = torch.arange(8, dtype=torch.uint8, device=codes.device)
    parts = []
    start = 0
    for size, width in config.groups:
        group = codes[..., start : start + size, None]
        parts.append(((group >> shifts[:width]) & 1).flatten(-2))
        start += size
    bits = _join_groups(parts)
    if padding := -bits.shape[-1] % 8:
        bits = F.pad(bits, (0, padding))
    return (bits.unflatten(-1, (config.packed_bytes, 8)) << shifts).sum(-1, dtype=torch.uint8)


def _unpack_codes(data: torch.Tensor, config: RotorQuantConfig) -> torch.Tensor:
    shifts = torch.arange(8, dtype=torch.uint8, device=data.device)
    bits = ((data.unsqueeze(-1) >> shifts) & 1).flatten(-2)
    parts = []
    start = 0
    for size, width in config.groups:
        end = start + size * width
        group = bits[..., start:end].unflatten(-1, (size, width))
        parts.append((group << shifts[:width]).sum(-1, dtype=torch.uint8))
        start = end
    return _join_groups(parts)


@dataclass(frozen=True)
class PackedRotorQuantTensor:
    """One byte-aligned code stream and one FP32 RMS scale per head vector."""

    data: torch.Tensor
    scale: torch.Tensor
    dtype: torch.dtype
    config: RotorQuantConfig

    @property
    def nbytes(self) -> int:
        """Tensor storage, including scales but excluding shared codec state."""
        return self.data.nbytes + self.scale.nbytes


class RotorQuantKVCodec:
    """Encode K or V of shape (..., head_dim), independently per token and head."""

    def __init__(self, config: RotorQuantConfig) -> None:
        self.config = config
        self._rotations: dict[torch.device, CliffordRotation] = {}

    def _rotation(self, device: torch.device) -> CliffordRotation:
        if device not in self._rotations:
            self._rotations[device] = CliffordRotation(self.config, device)
        return self._rotations[device]

    @torch.no_grad()
    def quantize(self, tensor: torch.Tensor) -> PackedRotorQuantTensor:
        """Rotate and scale to unit RMS before Gaussian scalar quantization."""
        x = self._rotation(tensor.device).rotate(tensor)
        scale = torch.linalg.vector_norm(x, dim=-1, keepdim=True) / math.sqrt(self.config.head_dim)
        normalized = x / torch.where(scale == 0, 1.0, scale)
        codes = []
        start = 0
        for size, width in self.config.groups:
            _, boundaries = _codebook(width, x.device)
            group = normalized[..., start : start + size].contiguous()
            codes.append(torch.bucketize(group, boundaries, out_int32=True).to(torch.uint8))
            start += size
        data = _pack_codes(_join_groups(codes), self.config)
        return PackedRotorQuantTensor(data, scale, tensor.dtype, self.config)

    def _decode_rotated(self, packed: PackedRotorQuantTensor) -> torch.Tensor:
        if packed.config != self.config:
            raise ValueError("Packed tensor and codec must have the same RotorQuantConfig")
        if packed.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            raise ValueError("Invalid source dtype for packed tensor")
        data, scale = packed.data, packed.scale
        if not data.ndim or data.shape[-1] != self.config.packed_bytes or data.dtype != torch.uint8:
            raise ValueError("Invalid packed byte layout")
        if scale.shape != (*data.shape[:-1], 1) or scale.dtype != torch.float32 or scale.device != data.device:
            raise ValueError("Expected one FP32 scale per vector on the packed data device")
        codes = _unpack_codes(data, self.config)
        parts = []
        start = 0
        for size, width in self.config.groups:
            centers, _ = _codebook(width, data.device)
            parts.append(centers[codes[..., start : start + size].long()])
            start += size
        return _join_groups(parts) * scale

    def dequantize(self, packed: PackedRotorQuantTensor) -> torch.Tensor:
        """Reconstruct in the original basis, shape and dtype."""
        x = self._decode_rotated(packed)
        return self._rotation(x.device).inverse(x).to(packed.dtype)

    def attention_score_proxy(self, q: torch.Tensor, packed_k: PackedRotorQuantTensor) -> torch.Tensor:
        """Return FP32 QK^T/sqrt(d) for (..., queries, d) and (..., keys, d).

        Orthogonality lets us rotate only Q and score in the decoded K basis.
        This materializes FP32 rotated keys, without applying an inverse to K.
        """
        if q.device != packed_k.data.device or packed_k.data.ndim < 2:
            raise ValueError("Expected a key sequence on the query device")
        k = self._decode_rotated(packed_k)
        rotated_q = self._rotation(q.device).rotate(q)
        with torch.autocast(device_type=q.device.type, enabled=False):
            return (rotated_q @ k.transpose(-1, -2)) / math.sqrt(self.config.head_dim)
