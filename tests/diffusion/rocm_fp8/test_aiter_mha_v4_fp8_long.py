# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Long-context D128 constant-value checks for the single-GPU ROCm Nightly suite."""

from importlib import import_module
from importlib.util import find_spec
from inspect import signature

import pytest
import torch

from tests.helpers.mark import hardware_test

pytestmark = [pytest.mark.full_model, pytest.mark.diffusion]


@hardware_test(res={"rocm": "MI325"}, num_cards=1)
@pytest.mark.parametrize("seq_len", [19320, 75600])
@torch.inference_mode()
def test_fp8_constant_v_long(mocker, seq_len):
    """A constant per-head V gives an analytic reference without a quadratic score matrix."""
    mha = import_module("aiter.ops.mha_v4")
    fmt = mha.native_fp8_format()
    packed_signature = signature(mha.mha_v4_packed)
    packed = mocker.spy(mha, "mha_v4_packed")
    generator = torch.Generator(device="cuda").manual_seed(17)
    q = torch.randn(1, seq_len, 2, 128, dtype=torch.bfloat16, device="cuda", generator=generator) * 0.1
    expected = q.new_tensor([0.5, -0.5]).view(1, 1, 2, 1)
    v = expected.expand_as(q).contiguous()
    backend = "vllm_omni.diffusion.attention.backends.aiter_mha_v4"
    if find_spec(backend) is None:
        print("Running AITER only because Omni MHA v4 is unavailable")
        out = mha.mha_v4(q, q, v, fmt, fmt, fmt, softmax_scale=128**-0.5)
    else:
        print("Omni AITER_MHA_V4")
        impl = import_module(backend).AiterMhaV4Impl(
            num_heads=2, head_size=128, softmax_scale=128**-0.5, backend_kwargs={"format": "fp8"}
        )
        out = impl.forward_hip(q, q, v)

    packed.assert_called_once()
    args = packed_signature.bind(*packed.call_args.args, **packed.call_args.kwargs).arguments
    for name in ("q", "k", "v"):
        assert args[f"{name}_format"] == fmt
        assert args[f"{name}_scale_mode"] == mha.AttentionScaleMode.F32_PER_TENSOR
    assert out.shape == q.shape and out.dtype == q.dtype and out.device == q.device
    assert torch.isfinite(out).all()
    max_abs = (out.float() - expected.float()).abs().max().item()
    print(f"format={fmt.name} seq_len={seq_len} max_abs_error={max_abs}")
    torch.testing.assert_close(out.float(), expected.float().expand_as(q), rtol=0.02, atol=0.02)
