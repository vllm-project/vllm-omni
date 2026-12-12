# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Optional QuACK (CuteDSL) gated BF16 GEMM for the MiniMax-H3 DiT ``fc1`` on Hopper.

``fc1`` plus the SiLU multiply becomes one gated GEMM with a SwiGLU epilogue,
which is faster than cuBLAS plus the separate activation on the H3 shapes.

``additional_config`` key:

``minimax_h3_quack_bf16``
    ``bool``. Route ``fc1`` through QuACK. Default: auto, enabled when ``quack``
    imports on an SM90 device.

The gated GEMM pairs adjacent weight rows, so ``fc1.weight`` is permuted in
place from ``[gate; up]`` to ``[gate_0, up_0, gate_1, up_1, ...]`` while the
block is eligible for the kernel. The owner of the block keeps the layout in
sync before the block runs, so a compiled forward never mutates its weights;
``load_weights`` clears the flag of every block whose ``fc1`` it reloads.

The kernel is registered as a custom operator, so it dispatches inside a
``torch.compile`` graph as well as in eager mode.

Only the DiT blocks run on this kernel. The token refiner keeps cuBLAS: its
rows are small and its output parity is measured on that path.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
from vllm.logger import init_logger
from vllm.lora.layers import BaseLayerWithLoRA
from vllm.model_executor.layers.linear import UnquantizedLinearMethod

from vllm_omni.quantization import quack_setup

logger = init_logger(__name__)

FC1_GATED_CONFIG = "minimax_h3_quack_bf16"

_gemm_interface: Any = None


@dataclass(frozen=True)
class MiniMaxH3QuackOptions:
    """Which H3 projections run on QuACK, resolved once per model."""

    fc1_gated: bool = False


DISABLED = MiniMaxH3QuackOptions()


def _hopper_quack() -> Any:
    """Return ``quack.gemm_interface`` on SM90, or ``None``.

    ROCm reports Hopper-shaped capabilities for MI300/MI325 through the CUDA
    shim; quack there is a different, unmeasured path.
    """
    try:
        if torch.version.hip is not None or not torch.cuda.is_available():
            return None
        if torch.cuda.get_device_capability()[0] != 9:
            return None
    except Exception:  # noqa: BLE001
        return None
    return _load_quack()


def _load_quack() -> Any:
    """Import ``quack.gemm_interface`` once, or return ``None``.

    CuteDSL exports ``Arch`` through ``cutlass.base_dsl.arch`` only in some
    releases, while ``quack`` imports it from ``cutlass.base_dsl``.
    """
    global _gemm_interface
    if _gemm_interface is not None:
        return _gemm_interface or None
    try:
        quack_setup.set_cache_dir()
        import cutlass
        import cutlass.base_dsl
        import cutlass.base_dsl.arch as arch

        if not hasattr(cutlass.base_dsl, "Arch"):
            cutlass.base_dsl.Arch = arch.Arch

        import quack.gemm_interface as gemm_interface

        quack_setup.configure_compilation()
        _gemm_interface = gemm_interface
        logger.info("Quack BF16 gated fc1 GEMM enabled for MiniMax-H3 (CuteDSL, SM90).")
        return gemm_interface
    except Exception as exc:  # noqa: BLE001
        logger.info("Quack BF16 GEMM unavailable, keeping cuBLAS/Triton: %s", exc)
        _gemm_interface = False
        return None


def resolve_options(additional_config: Mapping[str, Any] | None) -> MiniMaxH3QuackOptions:
    """Resolve the per-model QuACK selection from ``additional_config``."""
    config = additional_config or {}
    enabled = config.get(FC1_GATED_CONFIG)
    if enabled is not None and type(enabled) is not bool:
        raise ValueError(f"MiniMax H3 additional_config.{FC1_GATED_CONFIG} must be a boolean")
    if enabled is None:
        enabled = _hopper_quack() is not None
    elif enabled:
        available = _hopper_quack() is not None
        if not available:
            logger.warning(
                "MiniMax H3 additional_config.%s is set, but quack is unavailable on this device; "
                "keeping cuBLAS/Triton kernels.",
                FC1_GATED_CONFIG,
            )
        enabled = available
    return MiniMaxH3QuackOptions(fc1_gated=enabled)


def module_has_hooks(module: torch.nn.Module) -> bool:
    """Whether a forward or pre-forward hook would observe this module's call."""
    from torch.nn.modules import module as module_hooks

    return bool(
        getattr(module, "_forward_hooks", None)
        or getattr(module, "_forward_pre_hooks", None)
        or module_hooks._global_forward_hooks
        or module_hooks._global_forward_pre_hooks
    )


def module_eligible(module: torch.nn.Module) -> bool:
    """Whether ``module`` is a plain unquantized BF16 projection without adapter or hook.

    LoRA, hooks, quantization and a bias keep the original module: the
    replacement path owns none of them.
    """
    if isinstance(module, BaseLayerWithLoRA) or module_has_hooks(module):
        return False
    if type(getattr(module, "quant_method", None)) is not UnquantizedLinearMethod:
        return False
    weight = getattr(module, "weight", None)
    return weight is not None and getattr(module, "bias", None) is None and weight.dtype is torch.bfloat16


def projection_applicable(module: torch.nn.Module, x: torch.Tensor) -> bool:
    """Whether the gated GEMM may replace ``module``'s call for input ``x``."""
    return x.is_cuda and x.dtype is torch.bfloat16 and module_eligible(module)


def interleave_gate_up_(weight: torch.Tensor) -> None:
    """Permute ``[gate; up]`` rows into the adjacent pairs ``gemm_gated`` reads."""
    half = weight.shape[0] // 2
    with torch.no_grad():
        weight.copy_(torch.stack((weight[:half], weight[half:]), dim=1).reshape_as(weight))


def deinterleave_gate_up_(weight: torch.Tensor) -> None:
    """Restore ``[gate; up]`` rows after an in-place gated permutation."""
    half = weight.shape[0] // 2
    with torch.no_grad():
        paired = weight.reshape(half, 2, -1)
        weight.copy_(torch.cat((paired[:, 0], paired[:, 1]), dim=0))


@torch.library.custom_op("vllm_omni::minimax_h3_quack_gated_swiglu", mutates_args=())
def _gated_swiglu_op(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    gemm = _load_quack()
    rows = x.reshape(-1, x.shape[-1]).contiguous()
    _, out = gemm.gemm_gated(rows, weight.t(), activation="swiglu", store_preact=False)
    return out.view(*x.shape[:-1], weight.shape[0] // 2)


@_gated_swiglu_op.register_fake
def _(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0] // 2))


def gemm_gated_swiglu(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``fc1`` + ``silu(gate) * up`` in one gated GEMM; ``weight`` must be interleaved."""
    return _gated_swiglu_op(x, weight)


def gated_swiglu_interleaved(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Same math as ``gemm_gated_swiglu`` without QuACK, for an interleaved weight.

    Used when the kernel is unavailable in this context (a non-BF16 or non-CUDA
    input) and the weight storage is already permuted.
    """
    paired = torch.nn.functional.linear(x, weight).unflatten(-1, (-1, 2))
    return torch.nn.functional.silu(paired[..., 0]) * paired[..., 1]


__all__ = [
    "DISABLED",
    "FC1_GATED_CONFIG",
    "MiniMaxH3QuackOptions",
    "deinterleave_gate_up_",
    "gated_swiglu_interleaved",
    "gemm_gated_swiglu",
    "interleave_gate_up_",
    "module_eligible",
    "module_has_hooks",
    "projection_applicable",
    "resolve_options",
]
