# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Bitwise comparisons and dispatch checks for the released MAGI-2 attention."""

from types import SimpleNamespace

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.models.magi2 import modeling
from vllm_omni.diffusion.models.magi2.layers.cuda import attention_gate
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.diffusion, pytest.mark.core_model]
_CUDA = {"cuda": ["B200", "H100", "H200", "L4"]}


def _sm80():
    capability = current_omni_platform.get_device_capability()
    return capability is not None and (capability.major, capability.minor) == (8, 0)


def _gate(rows, groups):
    generator = torch.Generator(device="cuda").manual_seed(79)
    x = torch.randn(rows, 6144, generator=generator, device="cuda", dtype=torch.bfloat16)
    g = modeling.Magi2GroupedLinear(6144, 64, groups, dtype=torch.float32, parallel_mode="column").to("cuda").eval()
    g.weight.normal_(generator=generator)
    return x, g


def _bits(x):
    return x.contiguous().view(torch.uint8)


@hardware_test(res=_CUDA, num_cards=1)
@pytest.mark.parametrize(
    "sizes,groups",
    [([6359, 0, 0], 1), ([6185, 87, 87], 3), ([6359, 0, 0], 3), ([4096, 0, 0], 1), ([25088, 0, 0], 1), ([87, 0, 0], 1)],
)
@torch.inference_mode()
def test_gate_dispatch_matches_full_fp32(sizes, groups, monkeypatch):
    monkeypatch.setattr(attention_gate, "_verified", {})
    x, g = _gate(sum(sizes), groups)
    expected = g(x.float(), sizes)
    for overlap in (False, True):
        actual = modeling.Magi2Attention._gate(SimpleNamespace(linear_g=g), x, sizes, overlap=overlap)
        assert torch.equal(_bits(actual), _bits(expected))
    if not _sm80() or sizes[0] < 3072:
        assert not attention_gate._verified
    elif torch.get_float32_matmul_precision() == "highest":
        assert (x.device, sizes[0], groups == 1) in attention_gate._verified


@hardware_test(res=_CUDA, num_cards=1)
@torch.inference_mode()
def test_gate_rejects_a_changed_reduction(monkeypatch):
    if not _sm80() or torch.get_float32_matmul_precision() != "highest":
        pytest.skip("Needs the SM80 FP32 kernel")
    monkeypatch.setattr(attention_gate, "_verified", {})
    x, g = _gate(6359, 1)
    seen = []

    def corrupt(x, w, out):
        seen.append(1)
        out.fill_(1)

    monkeypatch.setattr(attention_gate, "_project", corrupt)
    for _ in range(2):
        actual = modeling.Magi2Attention._gate(SimpleNamespace(linear_g=g), x, [6359], overlap=False)
        assert torch.equal(_bits(actual), _bits(g(x.float(), [6359])))
    assert seen == [1]


@hardware_test(res=_CUDA, num_cards=1)
@pytest.mark.parametrize(
    "reason", ["hook", "training", "custom_forward", "autocast", "deterministic", "quantized", "tp", "registry"]
)
@torch.inference_mode()
def test_gate_preserves_module_execution(monkeypatch, reason):
    monkeypatch.setattr(attention_gate, "_verified", {})
    x, g = _gate(6359, 1)
    sizes = [6359]
    change = reason in ("hook", "custom_forward", "quantized")
    seen = []
    if reason == "hook":

        def hook(mod, args):
            seen.append(args[0].shape)
            return args[0] + 1, args[1]

        g.register_forward_pre_hook(hook)
    elif reason == "custom_forward":
        original = g.forward
        g.forward = lambda x, sizes: original(x + 1, sizes)
    elif reason == "quantized":
        g.quant_method = SimpleNamespace(apply=lambda layer, x, sizes: torch.nn.functional.linear(x + 1, layer.weight))
    elif reason == "tp":
        g.tp_group = SimpleNamespace(world_size=2)
    elif reason == "registry":
        g._hook_registry = object()
    elif reason == "training":
        g.train()
    elif reason == "deterministic":
        monkeypatch.setattr(modeling.execution_policy, "deterministic", lambda: True)

    with torch.autocast("cuda", enabled=reason == "autocast", dtype=torch.bfloat16):
        actual = modeling.Magi2Attention._gate(SimpleNamespace(linear_g=g), x, sizes, overlap=False)
        expected = torch.nn.functional.linear(x.float() + 1 if change else x.float(), g.weight)
    assert torch.equal(_bits(actual), _bits(expected))
    assert not attention_gate._verified
    if reason == "hook":
        assert seen == [x.shape]


@hardware_test(res=_CUDA, num_cards=1)
@torch.inference_mode()
def test_gate_checks_a_nonzero_input_and_reuses_only_a_matching_projection(monkeypatch):
    if not _sm80() or torch.get_float32_matmul_precision() != "highest":
        pytest.skip("Needs the SM80 FP32 kernel")
    monkeypatch.setattr(attention_gate, "_verified", {})
    x, g = _gate(6359, 1)
    sizes = [len(x)]
    calls = []

    def exact_projection(x, weight, out):
        calls.append(len(x))
        torch.mm(x.float(), weight.T, out=out)

    monkeypatch.setattr(attention_gate, "_project", exact_projection)
    assert attention_gate.try_project_gate(torch.zeros_like(x), g.weight, sizes, 1) is None
    assert not attention_gate._verified
    for inp in (x, -x):
        projected = attention_gate.try_project_gate(inp, g.weight, sizes, 1)
        assert projected is not None
        assert torch.equal(_bits(projected), _bits(g(inp.float(), sizes)))
    assert calls == sizes * 3
    assert attention_gate._verified == {(x.device, len(x), True): True}


@pytest.mark.cpu
def test_gate_declines_cpu():
    x = torch.zeros(4, 6144, dtype=torch.bfloat16)
    assert attention_gate.try_project_gate(x, torch.zeros(64, 6144), [4], 1) is None
