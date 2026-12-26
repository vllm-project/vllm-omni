# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import math

import numpy as np
import torch
from torch import nn


def normalize_shift(value: float | str, *, name: str) -> float:
    """Convert a shift to a positive finite float, raising ``ValueError`` otherwise."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number, not a boolean, got {value!r}.")
    try:
        shift = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is too large to represent as a float.") from exc
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number, got {value!r}.") from exc
    if not math.isfinite(shift):
        raise ValueError(f"{name} must be a finite float, got {value!r}.")
    if shift <= 0:
        raise ValueError(f"{name} must be greater than 0, got {value!r}.")
    return shift


def safe_linalg_solve(matrix: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    try:
        return torch.linalg.solve(matrix, rhs)
    except RuntimeError as exc:
        if matrix.device.type != "cpu" or "requires compiling PyTorch with LAPACK" not in str(exc):
            raise
        # Some ROCm wheels still fail here at runtime even when the LAPACK probe reports support.
        solved = np.linalg.solve(matrix.detach().cpu().numpy(), rhs.detach().cpu().numpy())
        return torch.from_numpy(solved).to(device=matrix.device, dtype=matrix.dtype)


def swish(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x)


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, embedding_dim: int) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        timesteps = timesteps.float()
        B, T = timesteps.shape
        device = timesteps.device

        half_dim = self.embedding_dim // 2
        exponent = -torch.arange(half_dim, dtype=torch.float, device=device) * (math.log(10000.0) / half_dim)
        freqs = timesteps.unsqueeze(-1) * exponent.exp()  # (B, T, half_dim)
        enc = torch.cat([torch.sin(freqs), torch.cos(freqs)], dim=-1)  # (B, T, embedding_dim)
        return enc


def flow_sde_step(
    data: torch.Tensor,
    noise: torch.Tensor,
    sigma: torch.Tensor,
    eps: torch.Tensor,
    *,
    t: float,
    t_next: float,
    return_logprob: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Sample from predicted endpoints in noise-time coordinates (1 = noise, 0 = data)."""
    delta = t - t_next
    mean = data * (1.0 - t_next) + noise * (t_next - sigma.square() * delta / (2.0 * t))
    std = math.sqrt(delta) * sigma
    sample = mean + eps * std
    if not return_logprob:
        return sample, None
    deterministic = std == 0
    safe_std = torch.where(deterministic, 1.0, std)
    logprob = -torch.log(safe_std) - 0.5 * math.log(2.0 * math.pi) - 0.5 * ((sample - mean) / safe_std) ** 2
    return sample, torch.where(deterministic, 0.0, logprob)
