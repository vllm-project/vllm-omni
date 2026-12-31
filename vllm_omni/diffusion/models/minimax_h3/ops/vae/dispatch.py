# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Hardware dispatch for MiniMax H3 VAE operators."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
from vllm.triton_utils import HAS_TRITON

from vllm_omni.platforms import current_omni_platform

from .causal_reflect_pad import try_causal_reflect_pad_exact, try_causal_reflect_pad_exact_torch_silu
from .qk_norm_rope import try_qk_norm_rope_exact
from .scaled_residual import try_scaled_residual_exact

QKNormRopeOp = Callable[
    [
        torch.Tensor,
        torch.Tensor,
        tuple[torch.Tensor, torch.Tensor],
        float,
    ],
    tuple[torch.Tensor, torch.Tensor] | None,
]
ScaledResidualOp = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor],
    torch.Tensor | None,
]
CausalReflectPadOp = Callable[..., torch.Tensor | None]


@dataclass(frozen=True)
class H3VAEOperatorSet:
    """One validated hardware implementation of the H3 VAE operations."""

    supports: Callable[[torch.device], bool]
    # None keeps the eager QK RMSNorm + RoPE on this target.
    qk_norm_rope: QKNormRopeOp | None
    scaled_residual: ScaledResidualOp
    causal_reflect_pad: CausalReflectPadOp | None = None


def _supports_cuda_capability(device: torch.device, expected: int) -> bool:
    if (
        not HAS_TRITON
        or device.type != "cuda"
        or torch.version.hip is not None
        or not current_omni_platform.is_cuda()
        or not current_omni_platform.is_available()
    ):
        return False
    device_index = 0 if device.index is None else int(device.index)
    capability = current_omni_platform.get_device_capability(device_index)
    return capability is not None and int(capability.to_int()) == expected


def _supports_cuda_sm89(device: torch.device) -> bool:
    return _supports_cuda_capability(device, 89)


def _supports_cuda_sm90(device: torch.device) -> bool:
    return _supports_cuda_capability(device, 90)


def _supports_cuda_sm100(device: torch.device) -> bool:
    return _supports_cuda_capability(device, 100)


def _supports_cuda_sm103(device: torch.device) -> bool:
    return _supports_cuda_capability(device, 103)


def _supports_cuda_sm120(device: torch.device) -> bool:
    return _supports_cuda_capability(device, 120)


def _supports_rocm_gfx12(device: torch.device) -> bool:
    if (
        not HAS_TRITON
        or device.type != "cuda"
        or torch.version.hip is None
        or not current_omni_platform.is_rocm()
        or not current_omni_platform.is_available()
    ):
        return False
    device_index = torch.accelerator.current_device_index() if device.index is None else int(device.index)
    # RDNA4 (gfx1200/gfx1201) only; gfx1250 is a different family and untested.
    return torch.cuda.get_device_properties(device_index).gcnArchName.startswith("gfx120")


# Keep hardware selection flat: adding a backend means adding one operator set,
# without changing the installer or the model execution path.
H3_VAE_OPERATOR_TABLE: tuple[H3VAEOperatorSet, ...] = (
    H3VAEOperatorSet(
        supports=_supports_cuda_sm89,
        qk_norm_rope=try_qk_norm_rope_exact,
        scaled_residual=try_scaled_residual_exact,
    ),
    H3VAEOperatorSet(
        supports=_supports_cuda_sm90,
        qk_norm_rope=try_qk_norm_rope_exact,
        scaled_residual=try_scaled_residual_exact,
        causal_reflect_pad=try_causal_reflect_pad_exact,
    ),
    H3VAEOperatorSet(
        supports=_supports_cuda_sm100,
        qk_norm_rope=try_qk_norm_rope_exact,
        scaled_residual=try_scaled_residual_exact,
    ),
    H3VAEOperatorSet(
        supports=_supports_cuda_sm103,
        qk_norm_rope=try_qk_norm_rope_exact,
        scaled_residual=try_scaled_residual_exact,
    ),
    H3VAEOperatorSet(
        supports=_supports_cuda_sm120,
        qk_norm_rope=try_qk_norm_rope_exact,
        scaled_residual=try_scaled_residual_exact,
    ),
    H3VAEOperatorSet(
        supports=_supports_rocm_gfx12,
        # The exact QK kernel is written with PTX packed-half arithmetic.
        qk_norm_rope=None,
        scaled_residual=try_scaled_residual_exact,
    ),
)


def resolve_h3_vae_operators(device: torch.device) -> H3VAEOperatorSet | None:
    for operators in H3_VAE_OPERATOR_TABLE:
        if operators.supports(device):
            return operators
    return None


def resolve_h3_vae_encoder_pad(device: torch.device) -> CausalReflectPadOp | None:
    """The exact padded-input operator for the encoder fusion. XPU gets it without the decoder operators,
    with SiLU left to ``F.silu`` (the kernel's SiLU is not bitwise equal to the eager one there)."""
    operators = resolve_h3_vae_operators(device)
    if operators is not None and operators.causal_reflect_pad is not None:
        return operators.causal_reflect_pad
    if HAS_TRITON and device.type == "xpu" and current_omni_platform.is_xpu():
        return try_causal_reflect_pad_exact_torch_silu
    return None


__all__ = [
    "H3VAEOperatorSet",
    "H3_VAE_OPERATOR_TABLE",
    "resolve_h3_vae_encoder_pad",
    "resolve_h3_vae_operators",
]
