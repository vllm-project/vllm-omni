# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

from collections.abc import Callable
from importlib.util import find_spec
from typing import TYPE_CHECKING, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from vllm.logger import init_logger

from vllm_omni.diffusion import envs
from vllm_omni.diffusion.layers.custom_op import CustomOp

if TYPE_CHECKING:
    from vllm.distributed.parallel_state import GroupCoordinator

logger = init_logger(__name__)

_HAS_MINDIESD = find_spec("mindiesd") is not None


def _is_npu_tensor(x: torch.Tensor) -> bool:
    return x.device.type == "npu"


class LayerNorm(nn.LayerNorm, CustomOp):
    """
    LayerNorm implementation that inherits from both ``nn.LayerNorm`` and ``CustomOp``.
    NPU:
        Uses ``mindiesd.fast_layernorm(self, x)`` when MindIE-SD is installed.
    CUDA / HIP / XPU / native:
        Falls back to FP32 nn.LayerNorm implementation.
    """

    def __init__(self, dim: int, eps: float = 1e-6, elementwise_affine: bool = True):
        super().__init__(  # type: ignore[call-arg]
            normalized_shape=dim,
            eps=eps,
            elementwise_affine=elementwise_affine,
        )
        # CustomOp.__init__ cannot be called here because it would re-run
        # nn.Module initialization and clear LayerNorm parameters.
        self._forward_method = CustomOp.dispatch_forward(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._forward_method(x)

    def forward_cuda(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_native(x)

    def forward_hip(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_native(x)

    def forward_npu(self, x: torch.Tensor) -> torch.Tensor:
        if not _is_npu_tensor(x):
            return self.forward_native(x)
        if _HAS_MINDIESD:
            try:
                from mindiesd import fast_layernorm

                return fast_layernorm(self, x)
            except ImportError as e:
                # warning_once caches its arguments; pass a string so the cache
                # does not retain the traceback frame holding ``x``.
                logger.warning_once(
                    "mindiesd.fast_layernorm import failed, falling back to FP32 layer_norm: %s",
                    str(e),
                )

        return self.forward_native(x)

    def forward_native(self, x: torch.Tensor) -> torch.Tensor:
        origin_dtype = x.dtype
        return F.layer_norm(
            x.float(),
            self.normalized_shape,
            self.weight.float() if self.weight is not None else None,
            self.bias.float() if self.bias is not None else None,
            self.eps,
        ).to(origin_dtype)


class RMSNorm(CustomOp):
    def __new__(cls, *args, **kwargs) -> CustomOp:
        if kwargs.get("native_mode") == "projection":
            return nn.Module.__new__(cls)
        return super().__new__(cls, *args, **kwargs)

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        dtype: torch.dtype | None = None,
        *,
        use_fused_kernel: bool = True,
        native_mode: Literal["standard", "projection"] = "standard",
        tp_group: GroupCoordinator | None = None,
    ) -> None:
        self.use_fused_kernel = use_fused_kernel
        self.native_mode = native_mode
        self.tp_group = tp_group
        self.tp_size = tp_group.world_size if tp_group is not None else 1
        super().__init__()
        weight_dtype = dtype or torch.get_default_dtype()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=weight_dtype))
        self.hidden_size = hidden_size
        self.variance_epsilon = eps

    @property
    def eps(self) -> float:
        """Expose the same epsilon to callers that normalize sharded projections directly."""
        return self.variance_epsilon

    def dispatch_forward(self) -> Callable:
        forward = super().dispatch_forward()
        if not self.use_fused_kernel or (self.native_mode == "projection" and forward != self.forward_npu):
            return self.forward_native
        return forward

    def _forward_fused(self, x: torch.Tensor) -> torch.Tensor:
        from vllm._custom_ops import rms_norm as fused_rms_norm

        orig_shape = x.shape
        hidden_size = orig_shape[-1]
        x_2d = x.reshape(-1, hidden_size)
        out = torch.empty_like(x_2d)
        fused_rms_norm(out, x_2d, self.weight.data, self.variance_epsilon)
        return out.reshape(orig_shape)

    def forward_cuda(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if residual is not None:
            return self.forward_native(x, residual)
        # During torch.compile tracing, fused_rms_norm writes to `out` in-place
        # (returns None) and accesses self.weight.data, which is a DTensor under
        # HSDP. Both patterns confuse inductor's compute_ancestors scheduler.
        # Fall back to forward_native so inductor can fuse the pure-PyTorch ops
        # itself. The fused kernel also cannot launch on an empty tensor.
        if torch.compiler.is_compiling() or x.numel() == 0:
            return self.forward_native(x)
        try:
            return self._forward_fused(x)
        except Exception:
            return self.forward_native(x)

    def forward_hip(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        # Opt-in: select the reference before launching a potentially
        # incompatible prebuilt kernel, since an invalid HIP image can poison
        # later operations (no try/except fallback is possible).
        if envs.VLLM_OMNI_ROCM_NATIVE_DIFFUSION_OPS:
            return self.forward_native(x, residual)
        return self.forward_cuda(x, residual)

    def forward_musa(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if residual is not None:
            return self.forward_native(x, residual)
        # Preserve the aten::rms_norm graph so dynamic Inductor can fuse the
        # H3 Q/K norm with its inline RoPE path on MUSA.
        return F.rms_norm(
            x,
            (self.hidden_size,),
            self.weight,
            self.variance_epsilon,
        )

    def forward_npu(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Normalize NPU inputs, fusing residual addition for matching dtypes.

        With a residual, return the normalized output and updated residual.
        Mixed-dtype inputs use a separate addition with PyTorch's dtype
        promotion. Non-NPU tensors use the native path.
        """
        if not self.use_fused_kernel or not _is_npu_tensor(x):
            return self.forward_native(x, residual)
        if self.native_mode == "projection" and (
            self.tp_size > 1
            or residual is not None
            or x.dtype not in (torch.float16, torch.bfloat16, torch.float32)
            or self.weight.dtype not in (x.dtype, torch.float32)
        ):
            return self.forward_native(x, residual)

        import torch_npu

        if residual is None:
            return torch_npu.npu_rms_norm(x, gamma=self.weight, epsilon=self.variance_epsilon)[0]
        if x.dtype == residual.dtype:
            output, _, updated_residual = torch_npu.npu_add_rms_norm(
                x,
                residual,
                self.weight,
                self.variance_epsilon,
            )
            return output, updated_residual

        updated_residual = residual + x
        output = torch_npu.npu_rms_norm(
            updated_residual,
            gamma=self.weight.to(updated_residual.dtype),
            epsilon=self.variance_epsilon,
        )[0]
        return output, updated_residual

    def forward_native(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if residual is not None:
            residual = residual + x
            x = residual
        input_dtype = x.dtype
        x = x.to(torch.float32)
        if self.native_mode == "projection":
            sum_of_squares = x.pow(2).sum(dim=-1, keepdim=True)
            element_count = x.shape[-1]
            if self.tp_size > 1 and self.tp_group is not None:
                sum_of_squares = self.tp_group.all_reduce(sum_of_squares)
                element_count *= self.tp_size
            rms = torch.sqrt(sum_of_squares / element_count + self.variance_epsilon)
            out = x / rms * self.weight.float()
        else:
            variance = x.pow(2).mean(-1, keepdim=True)
            out = x * torch.rsqrt(variance + self.variance_epsilon)
            out = self.weight.to(torch.float32) * out
        out = out.to(input_dtype)
        return (out, residual) if residual is not None else out
