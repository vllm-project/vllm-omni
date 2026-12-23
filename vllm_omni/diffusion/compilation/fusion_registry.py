# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Platform contract for diffusion graph fusions.

Fusion passes describe *which* subgraph to replace in a device-agnostic way.
Platforms describe *how*: the operator the pass matches, the fused operator that
replaces it and the constraints under which the replacement is valid. A platform
opts in by returning :class:`FusedOpSpec` entries from
``OmniPlatform.get_diffusion_fused_ops()``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch._ops import OpOverload
from vllm.model_executor.layers.quantization.utils.quant_utils import QuantKey

ACT_SILU_AND_MUL = "silu_and_mul"


@dataclass(frozen=True)
class FusionKey:
    """Identifies a fusion: the activation producing the quantizer's input and
    the quantization scheme of the consumer."""

    act: str
    quant: QuantKey

    def __str__(self) -> str:
        return f"{self.act}+{self.quant}"


def _default_bind_fused_args(gate_up: torch.Tensor) -> tuple[torch.Tensor, ...]:
    return (gate_up,)


@dataclass(frozen=True)
class FusedOpSpec:
    """A platform-provided replacement for ``quant_op(act(x))``.

    ``fused_op`` must return exactly what ``quant_op`` returns (same outputs,
    shapes, dtypes and scale layout) for the flattened ``[M, 2F]`` activation
    input, so the downstream GEMM is unchanged.
    """

    quant_op: OpOverload
    """Quantizer the pass matches, called as ``quant_op(h, *quant_extra_args)`` with a 2-D ``h``."""
    fused_op: OpOverload
    """Replacement, called as ``fused_op(*bind_fused_args(x))``."""
    group_size: int
    """Quantization group size along the activation's last dimension."""
    quant_extra_args: tuple[None, ...] = ()
    """Trailing default (``None``) arguments the model's quantizer call passes, e.g. ``dtype=None``."""
    supported_input_dtypes: tuple[torch.dtype, ...] = (torch.bfloat16, torch.float16)
    variant_id: str = "v1"
    """Bump when the kernel contract changes so Inductor's FX graph cache is invalidated."""
    validate_match: Callable[[torch.Tensor], bool] | None = None
    """Optional platform check on the (fake) ``[M, 2F]`` activation input."""
    bind_fused_args: Callable[[torch.Tensor], tuple[torch.Tensor, ...]] = _default_bind_fused_args
    """Maps the flattened activation input to the ``fused_op`` arguments."""

    def identity(self) -> str:
        """Stable description of the contract, folded into the pass ``uuid()`` (Inductor cache key)."""
        dtypes = ",".join(str(d) for d in self.supported_input_dtypes)
        return (
            f"{self.quant_op}{self.quant_extra_args}->{self.fused_op}@g{self.group_size}"
            f"[{dtypes}]:{self.variant_id}:{_callable_id(self.validate_match)}:{_callable_id(self.bind_fused_args)}"
        )


def _callable_id(fn: Callable[..., object] | None) -> str:
    if fn is None:
        return "-"
    return f"{getattr(fn, '__module__', '?')}.{getattr(fn, '__qualname__', type(fn).__qualname__)}"


def get_platform_fused_ops(platform: object) -> dict[FusionKey, FusedOpSpec]:
    """Return the platform's fused ops, or ``{}`` when it registers none."""
    getter = getattr(platform, "get_diffusion_fused_ops", None)
    if getter is None:
        return {}
    return dict(getter())
