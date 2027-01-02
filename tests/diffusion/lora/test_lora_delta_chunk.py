# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import pytest
import torch

from vllm_omni.lora.layers import base_linear as omni_base_linear
from vllm_omni.lora.layers.base_linear import DiffusionBaseLinearLayerWithLoRA

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _ZeroQuantMethod:
    """Base output is zero, so the result is the LoRA delta alone."""

    def apply(self, _base_layer, x: torch.Tensor, bias: torch.Tensor | None):
        return torch.zeros(x.shape[0], _ZeroQuantMethod.out_features, dtype=x.dtype)


_ZeroQuantMethod.out_features = 8


@pytest.fixture(autouse=True)
def _clear_env(monkeypatch):
    monkeypatch.delenv(omni_base_linear.LORA_DELTA_CHUNK_MB_ENV, raising=False)
    yield


def _layer(rows: int, in_dim: int = 4, rank: int = 3, out_dim: int = 8):
    layer = DiffusionBaseLinearLayerWithLoRA.__new__(DiffusionBaseLinearLayerWithLoRA)
    layer.tp_size = 1
    layer.lora_config = None
    layer.base_layer = type("Base", (), {})()
    _ZeroQuantMethod.out_features = out_dim
    layer.base_layer.quant_method = _ZeroQuantMethod()
    generator = torch.Generator().manual_seed(7)
    a = torch.randn(rank, in_dim, generator=generator)
    b = torch.randn(out_dim, rank, generator=generator)
    layer.lora_a_stacked = (a[None, None],)
    layer.lora_b_stacked = (b[None, None],)
    layer.output_slices = (out_dim,)
    layer._diffusion_lora_active_slices = (True,)
    x = torch.randn(rows, in_dim, generator=generator)
    return layer, x, a, b


def test_chunk_rows_follow_the_target_size(monkeypatch):
    # 8 float32 outputs per row = 32 B, so 1 MB is 31250 rows before the floor.
    assert omni_base_linear._lora_delta_chunk_rows(8, 4) is None
    monkeypatch.setenv(omni_base_linear.LORA_DELTA_CHUNK_MB_ENV, "1")
    assert omni_base_linear._lora_delta_chunk_rows(1024, 4) == 256  # 1e6 / 4096 = 244 -> floor 256
    assert omni_base_linear._lora_delta_chunk_rows(8, 4) == 31250
    monkeypatch.setenv(omni_base_linear.LORA_DELTA_CHUNK_MB_ENV, "off")
    assert omni_base_linear._lora_delta_chunk_rows(1024, 4) is None


@pytest.mark.parametrize("spec", ["abc", "-1", "nan", "inf"])
def test_invalid_specs_are_rejected(monkeypatch, spec):
    monkeypatch.setenv(omni_base_linear.LORA_DELTA_CHUNK_MB_ENV, spec)
    with pytest.raises(ValueError):
        omni_base_linear._lora_delta_chunk_rows(1024, 4)


def test_chunked_delta_matches_the_single_call(monkeypatch):
    layer, x, a, b = _layer(rows=1024)
    with torch.inference_mode():
        expected = (x @ a.T) @ b.T
        assert torch.allclose(layer.apply(x), expected, rtol=1e-5, atol=1e-6)
        monkeypatch.setenv(omni_base_linear.LORA_DELTA_CHUNK_MB_ENV, "1")
        assert torch.allclose(layer.apply(x), expected, rtol=1e-5, atol=1e-6)


def test_chunked_delta_honours_the_epilogue_scale(monkeypatch):
    layer, x, a, b = _layer(rows=1024)
    layer._diffusion_lora_epilogue_scale = 1.37
    monkeypatch.setenv(omni_base_linear.LORA_DELTA_CHUNK_MB_ENV, "1")
    with torch.inference_mode():
        expected = ((x @ a.T) @ b.T) * 1.37
        assert torch.allclose(layer.apply(x), expected, rtol=1e-5, atol=1e-6)


def test_short_inputs_keep_the_single_call(monkeypatch):
    layer, x, a, b = _layer(rows=64)
    calls = []
    original_addmm = torch.addmm

    def _record_addmm(input, mat1, mat2, *, out=None):
        calls.append(out)
        return original_addmm(input, mat1, mat2, out=out)

    monkeypatch.setenv(omni_base_linear.LORA_DELTA_CHUNK_MB_ENV, "1")
    monkeypatch.setattr(torch, "addmm", _record_addmm)
    with torch.inference_mode():
        layer.apply(x)
    assert len(calls) == 1


def test_autograd_keeps_the_functional_fallback(monkeypatch):
    layer, x, a, b = _layer(rows=1024)
    x = x.clone().requires_grad_(True)
    monkeypatch.setenv(omni_base_linear.LORA_DELTA_CHUNK_MB_ENV, "1")

    def _unexpected_addmm(*args, **kwargs):
        raise AssertionError("chunking must not run with autograd enabled")

    monkeypatch.setattr(torch, "addmm", _unexpected_addmm)
    out = layer.apply(x)
    out.sum().backward()
    assert x.grad is not None
