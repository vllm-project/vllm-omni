# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Bitwise comparisons and dispatch checks for the released MAGI-2 attention."""

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.models.magi2 import modeling
from vllm_omni.diffusion.models.magi2.layers.cuda import row_kernels
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.diffusion, pytest.mark.core_model]
_CUDA = {"cuda": ["B200", "H100", "H200", "L4"]}


def _sm80():
    capability = current_omni_platform.get_device_capability()
    return capability is not None and (capability.major, capability.minor) == (8, 0)


def _bits(x):
    return x.contiguous().view(torch.uint8)


@hardware_test(res=_CUDA, num_cards=1)
@pytest.mark.parametrize("heads", [8, 16, 32, 64])
@pytest.mark.parametrize("padding", [0, 3])
@pytest.mark.parametrize("transposed", [True, False])
@torch.inference_mode()
def test_sink_matches_eager_and_clears_padding(heads, padding, transposed, monkeypatch):
    monkeypatch.setattr(modeling.execution_policy, "deterministic", lambda: False)
    gen = torch.Generator(device="cuda").manual_seed(870)
    valid = 497
    x = torch.randn((valid, heads, 128), dtype=torch.bfloat16, device="cuda", generator=gen)
    lse = torch.randn((heads, valid), device="cuda", generator=gen) * 20
    lse[:, :5] = torch.tensor([float("-inf"), -90, 0, 90, float("inf")], device="cuda")
    if transposed:
        lse = lse.T.contiguous().T
    sinks = torch.randn((heads,), device="cuda", generator=gen)
    q = x.new_empty(valid + padding, heads, 128)
    expected = torch.zeros_like(q)
    expected[:valid] = (x.float() * torch.sigmoid(lse.T - sinks)[..., None]).bfloat16()
    hits = []
    original = row_kernels.try_scale_sink

    def record(*args):
        result = original(*args)
        hits.append(result is not None)
        return result

    monkeypatch.setattr(row_kernels, "try_scale_sink", record)
    actual = modeling._scale_sink(x, lse, sinks, q)
    assert torch.equal(_bits(actual), _bits(expected))
    if current_omni_platform.is_cuda():
        assert hits == [_sm80()]


@hardware_test(res=_CUDA, num_cards=1)
@pytest.mark.parametrize("reason", ["deterministic", "strided", "dtype", "width", "grad", "capability"])
def test_sink_fallback_preserves_the_eager_result(monkeypatch, reason):
    heads, rows = 8, 17
    dtype = torch.float16 if reason == "dtype" else torch.bfloat16
    width = 64 if reason == "width" else 128
    x = torch.randn(rows, heads, width, device="cuda", dtype=dtype)
    sinks = torch.randn(heads, device="cuda")
    lse = torch.randn(heads, rows, device="cuda")
    if reason == "strided":
        x = x.transpose(0, 1).contiguous().transpose(0, 1)
    if reason == "capability":
        monkeypatch.setattr(current_omni_platform, "get_device_capability", lambda device: None)
    monkeypatch.setattr(modeling.execution_policy, "deterministic", lambda: reason == "deterministic")
    original = row_kernels.try_scale_sink
    decisions = []

    def record(*args):
        result = original(*args)
        decisions.append(result is not None)
        return result

    monkeypatch.setattr(row_kernels, "try_scale_sink", record)
    with torch.set_grad_enabled(reason == "grad"):
        actual = modeling._scale_sink(x, lse, sinks, x)
        expected = (x.float() * torch.sigmoid(lse.T - sinks)[..., None]).to(dtype)
        assert torch.equal(_bits(actual), _bits(expected))
    assert decisions == ([] if reason == "deterministic" or not current_omni_platform.is_cuda() else [False])


@pytest.mark.cpu
def test_sink_declines_cpu():
    x = torch.zeros(4, 8, 128, dtype=torch.bfloat16)
    assert row_kernels.try_scale_sink(x, torch.zeros(8, 4), torch.zeros(8), x) is None
