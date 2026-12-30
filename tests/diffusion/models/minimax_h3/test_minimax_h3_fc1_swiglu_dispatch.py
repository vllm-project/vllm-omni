# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The MLP takes the fused fc1 + SwiGLU kernel only for a bare unquantized fc1, never for a LoRA-wrapped one."""

import pytest
import torch
from vllm.lora.layers import BaseLayerWithLoRA
from vllm.model_executor.layers.linear import UnquantizedLinearMethod

import vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks as blocks_mod
from vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks import MiniMaxH3MLP

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


class _Linear(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.quant_method = UnquantizedLinearMethod()
        self.bias = None
        self.weight = torch.nn.Parameter(torch.zeros(256, 64), requires_grad=False)


class _LoRAWrapped(BaseLayerWithLoRA):
    def __init__(self, base_layer: torch.nn.Module) -> None:
        torch.nn.Module.__init__(self)
        self.base_layer = base_layer


def _mlp(fc1: torch.nn.Module) -> MiniMaxH3MLP:
    mlp = MiniMaxH3MLP.__new__(MiniMaxH3MLP)
    torch.nn.Module.__init__(mlp)
    mlp.fc1 = fc1
    return mlp


@pytest.fixture(autouse=True)
def _kernel_supported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(blocks_mod, "fc1_swiglu_supported", lambda x, weight: True)


def test_bare_unquantized_fc1_takes_the_fused_kernel() -> None:
    assert _mlp(_Linear())._fuse_fc1_swiglu(torch.zeros(2, 64))


def test_lora_wrapped_fc1_keeps_its_own_forward() -> None:
    assert not _mlp(_LoRAWrapped(_Linear()))._fuse_fc1_swiglu(torch.zeros(2, 64))


def _image_mlp() -> MiniMaxH3MLP:
    mlp = _mlp(_Linear())
    mlp.act_fn = torch.nn.Identity()
    mlp.fc2 = _Linear()
    mlp.fc1.tp_size = mlp.fc2.tp_size = 1
    return mlp


@pytest.mark.parametrize("projection", ["fc1", "fc2"])
@pytest.mark.parametrize("case", ["lora", "bias", "sharded", "quantized", "hook"])
def test_full_ffn_requires_two_plain_local_projections(projection: str, case: str) -> None:
    mlp = _image_mlp()
    layer = getattr(mlp, projection)
    if case == "hook":
        layer.register_forward_hook(lambda *args: None)
    elif case == "lora":
        setattr(mlp, projection, _LoRAWrapped(layer))
    elif case == "bias":
        layer.bias = torch.zeros(1)
    elif case == "sharded":
        layer.tp_size = 2
    else:
        layer.quant_method = object()
    assert not mlp._can_bypass_projections()


@pytest.mark.parametrize("hook", ["_global_forward_hooks", "_global_forward_pre_hooks"])
def test_full_ffn_preserves_global_hooks(monkeypatch: pytest.MonkeyPatch, hook: str) -> None:
    mlp = _image_mlp()
    monkeypatch.setattr(torch.nn.modules.module, hook, {0: object()})
    assert not mlp._can_bypass_projections()


@pytest.mark.parametrize("pre_hook", [True, False])
def test_full_ffn_preserves_activation_hooks(monkeypatch: pytest.MonkeyPatch, pre_hook: bool) -> None:
    mlp = _image_mlp()
    monkeypatch.setattr(blocks_mod, "fc1_swiglu_supported", lambda x, weight: False)
    monkeypatch.setattr(mlp.fc1, "forward", lambda value: (value, None))
    monkeypatch.setattr(mlp.fc2, "forward", lambda value: (value, None))
    mlp.fused_ffn = lambda value, up, down: value
    if pre_hook:
        mlp.act_fn.register_forward_pre_hook(lambda module, inputs: (inputs[0] + 1,))
    else:
        mlp.act_fn.register_forward_hook(lambda module, inputs, output: output + 1)
    x = torch.zeros(2, 64)
    assert torch.equal(mlp(x), x + 1)


def test_full_ffn_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    mlp = _image_mlp()
    x = torch.zeros(2, 64)
    expected = torch.ones_like(x)

    def fused(value: torch.Tensor, up: torch.Tensor, down: torch.Tensor) -> torch.Tensor:
        assert value is x and up is mlp.fc1.weight and down is mlp.fc2.weight
        return expected

    mlp.fused_ffn = fused
    assert mlp(x) is expected
    monkeypatch.setattr(blocks_mod, "fc1_swiglu", lambda value, weight: value + 1)
    monkeypatch.setattr(mlp.fc2, "forward", lambda value: (value + 1, None))
    mlp.fused_ffn = lambda *args: None
    assert torch.equal(mlp(x), x + 2)
    mlp.fused_ffn = fused
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    assert torch.equal(mlp(x), x + 2)


def test_ffn_rejects_unsupported_plugin(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    from types import ModuleType

    from vllm_omni.platforms.npu.models.minimax_h3_image_kernels import _mindiesd_ffn

    layer = ModuleType("mindiesd.layers.eagle_ffn_linear")
    monkeypatch.setattr(layer, "eagle_ffn_linear", lambda *args: None, raising=False)
    monkeypatch.setitem(sys.modules, layer.__name__, layer)
    assert _mindiesd_ffn.__wrapped__() is None


def test_ffn_runtime_errors_are_visible() -> None:
    mlp = _image_mlp()

    def fail(x, up, down):
        raise RuntimeError("FFN kernel failed")

    mlp.fused_ffn = fail
    with pytest.raises(RuntimeError, match="FFN kernel failed"):
        mlp(torch.zeros(2, 64))
