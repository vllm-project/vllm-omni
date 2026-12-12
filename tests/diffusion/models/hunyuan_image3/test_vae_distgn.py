# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Native fallback must retain GroupNorm numerics and autograd on CPU."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture(scope="module")
def adapter():
    root = Path(__file__).resolve().parents[4]
    path = root / "vllm_omni/diffusion/models/hunyuan_image3/layers/npu/normalization.py"
    spec = importlib.util.spec_from_file_location("vae_distgn_adapter_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.vae_group_norm_silu


@pytest.mark.parametrize("shape", [(2, 128, 3, 4, 5), (1, 96, 4, 5), (1, 128, 0, 4, 5)])
def test_native_fallback_output_and_gradient(adapter, shape):
    x = torch.randn(shape, requires_grad=True).transpose(-1, -2)
    norm = torch.nn.GroupNorm(32, shape[1], eps=1e-6)
    actual = adapter(x, norm)
    expected = torch.nn.functional.silu(norm(x))
    assert torch.equal(actual, expected)
    if actual.numel():
        grad_actual = torch.autograd.grad(actual.sum(), x, retain_graph=True)[0]
        grad_expected = torch.autograd.grad(expected.sum(), x)[0]
        assert torch.equal(grad_actual, grad_expected)


@pytest.mark.parametrize("activation", ["swish", "identity"])
def test_mixed_conv_path_preserves_cpu_autograd(adapter, activation):
    fused = adapter.__globals__["vae_group_norm_for_conv"]
    x = torch.randn(1, 128, 2, 3, 4, requires_grad=True).transpose(-1, -2)
    norm = torch.nn.GroupNorm(32, 128, eps=1e-6)
    expected = norm(x)
    if activation == "swish":
        expected = torch.nn.functional.silu(expected)
    actual = fused(x, norm, activation)
    assert actual.dtype == expected.dtype
    assert torch.equal(actual, expected)
    assert torch.equal(
        torch.autograd.grad(actual.sum(), x, retain_graph=True)[0],
        torch.autograd.grad(expected.sum(), x)[0],
    )


def test_mixed_conv_path_rejects_unknown_activation(adapter):
    fused = adapter.__globals__["vae_group_norm_for_conv"]
    with pytest.raises(ValueError, match="activation"):
        fused(torch.randn(1, 128, 2, 3), torch.nn.GroupNorm(32, 128), "relu")


def test_spatial_group_norm_forwards_mindiesd_contract(adapter, monkeypatch):
    from contextlib import nullcontext

    from vllm_omni.diffusion.models.hunyuan_image3.layers.native.vae_context import (
        VAE_SPATIAL_CONTEXT,
        VaeSpatialContext,
    )

    x = torch.randn(1, 32, 1, 2, 2)
    norm = torch.nn.GroupNorm(32, 32)
    group = object()
    calls = []

    def kernel(*args, **kwargs):
        calls.append((args, kwargs))
        return x

    monkeypatch.setitem(sys.modules, "mindiesd", SimpleNamespace(dist_group_norm=kernel))
    token = VAE_SPATIAL_CONTEXT.set(VaeSpatialContext(group, nullcontext))
    try:
        assert adapter(x, norm) is x
    finally:
        VAE_SPATIAL_CONTEXT.reset(token)

    assert len(calls) == 1
    args, kwargs = calls[0]
    assert args[0] is x
    assert args[1] == norm.num_groups
    assert args[2] is norm.weight
    assert args[3] is norm.bias
    assert args[4] == norm.eps
    assert kwargs == {
        "activation": "swish",
        "device_group": group,
        "layout": "NCTHW",
        "communication_guard": nullcontext,
    }


@pytest.mark.parametrize("activation", ["swish", "identity"])
def test_independent_tiles_keep_native_norm_even_for_large_npu_shapes(adapter, activation):
    x = SimpleNamespace(
        device=SimpleNamespace(type="npu"),
        dtype=torch.float32,
        ndim=5,
        is_contiguous=lambda: True,
        numel=lambda: 16 * 1024 * 1024,
    )
    expected = torch.randn(1, 32, 1, 2, 2)
    calls = []

    class NativeNorm:
        num_groups = 32
        weight = torch.ones(32)
        bias = torch.zeros(32)
        eps = 1e-6

        def __call__(self, actual):
            assert actual is x
            calls.append(actual)
            return expected

    with torch.no_grad():
        actual = adapter.__globals__["vae_group_norm_for_conv"](x, NativeNorm(), activation)
    reference = torch.nn.functional.silu(expected) if activation == "swish" else expected
    assert torch.equal(actual, reference)
    assert len(calls) == 1
