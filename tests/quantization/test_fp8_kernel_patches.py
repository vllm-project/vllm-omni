# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Omni's FP8 kernel patches must bind to the pinned vLLM's kernel classes.

The patches skip themselves on ImportError, so an upstream module rename
disables them silently.
"""

from dataclasses import dataclass

import pytest
import torch
from vllm.model_executor.kernels.linear.fp8 import flashinfer as fp8_flashinfer
from vllm.model_executor.kernels.linear.fp8.base import Fp8LinearKernel

import vllm_omni.patch  # noqa: F401  # Installs the patches.

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@dataclass(frozen=True)
class _FakeKernelConfig:
    out_dtype: torch.dtype | None = None


@dataclass(frozen=True)
class _FakeLinearLayer:
    weight: torch.Tensor
    weight_scale: torch.Tensor


class _EchoKernel(Fp8LinearKernel):
    """Skip quantization and the GEMM; report what the base class hands over."""

    @classmethod
    def is_supported(cls, compute_capability=None):
        return True, None

    @classmethod
    def can_implement(cls, c):
        return True, None

    def input_quant_key(self):
        return None

    def apply_scaled_mm(self, *, A, B, out_dtype, As, Bs, bias, output_shape):  # noqa: N803
        return A.reshape(output_shape)


def test_fp8_linear_accepts_non_contiguous_batched_activation() -> None:
    kernel = object.__new__(_EchoKernel)
    kernel.config = _FakeKernelConfig()
    kernel.fp8_dtype = torch.float8_e4m3fn
    kernel.layer_param_names = ("weight", "weight_scale", "input_scale", "input_scale_ub")
    kernel.quant_fp8 = lambda x, scale, scale_ub: (x, scale)
    layer = _FakeLinearLayer(weight=torch.zeros(4, 4), weight_scale=torch.ones(1))
    x = torch.arange(24.0).reshape(3, 2, 4).transpose(0, 1)
    assert not x.is_contiguous()

    torch.testing.assert_close(kernel.apply_weights(layer, x), x)


def test_flashinfer_fp8_kernel_restores_batched_output_shape(monkeypatch) -> None:
    monkeypatch.setattr(fp8_flashinfer, "flashinfer_scaled_fp8_mm", lambda A, B, **_: A @ B)  # noqa: N803
    kernel = object.__new__(fp8_flashinfer.FlashInferFp8LinearKernel)

    out = kernel.apply_scaled_mm(
        A=torch.ones(6, 4),
        B=torch.ones(4, 5),
        out_dtype=torch.float32,
        As=torch.ones(1),
        Bs=torch.ones(1),
        bias=None,
        output_shape=[2, 3, 5],
    )

    assert out.shape == (2, 3, 5)
