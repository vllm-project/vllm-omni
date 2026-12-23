# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch

from vllm_omni.diffusion.lora.layers.base_linear import DiffusionBaseLinearLayerWithLoRA
from vllm_omni.lora.layers.column_parallel_linear import OmniMergedColumnParallelLinearWithLoRA

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@dataclass
class _DummyLoRAConfig:
    fully_sharded_loras: bool = False


class _DummyQuantMethod:
    def __init__(self, weight: torch.Tensor):
        self._weight = weight

    def apply(self, _base_layer, x: torch.Tensor, bias: torch.Tensor | None):
        y = x @ self._weight.t()
        if bias is not None:
            y = y + bias
        return y


def test_diffusion_base_linear_apply_multi_slice(monkeypatch):
    # Build a fake diffusion LoRA layer with 2 slices and rank=2.
    layer = DiffusionBaseLinearLayerWithLoRA.__new__(DiffusionBaseLinearLayerWithLoRA)
    layer.tp_size = 1
    layer.lora_config = _DummyLoRAConfig()

    in_dim = 3
    out_slices = (2, 1)
    rank = 2

    # Base weight: identity-ish mapping to make base output easy to reason about.
    base_weight = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    layer.base_layer = type("Base", (), {})()
    layer.base_layer.quant_method = _DummyQuantMethod(base_weight)

    # Allocate stacked weights: (max_loras=1, 1, rank, in_dim) and (1, 1, out_slice, rank)
    a0 = torch.zeros((1, 1, rank, in_dim))
    b0 = torch.zeros((1, 1, out_slices[0], rank))
    a1 = torch.zeros((1, 1, rank, in_dim))
    b1 = torch.zeros((1, 1, out_slices[1], rank))

    # Slice 0: delta0 = (x @ A0.T) @ B0.T
    A0 = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])  # (2, 3)
    B0 = torch.tensor([[1.0, 0.0], [0.0, 1.0]])  # (2, 2)
    a0[0, 0, :, :] = A0
    b0[0, 0, :, :] = B0

    # Slice 1: delta1 = (x @ A1.T) @ B1.T
    A1 = torch.tensor([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])  # (2, 3)
    B1 = torch.tensor([[2.0, 0.0]])  # (1, 2)
    a1[0, 0, :, :] = A1
    b1[0, 0, :, :] = B1

    layer.lora_a_stacked = (a0, a1)
    layer.lora_b_stacked = (b0, b1)
    layer.output_slices = out_slices

    addmm_calls = []
    original_addmm = torch.addmm

    def _record_addmm(input, mat1, mat2, *, out=None):
        addmm_calls.append((input, out))
        return original_addmm(input, mat1, mat2, out=out)

    monkeypatch.setattr(torch, "addmm", _record_addmm)

    x = torch.tensor([[1.0, 2.0, 3.0]])
    with torch.inference_mode():
        out = layer.apply(x)

    # Base output is identity: [1,2,3]
    base_out = x @ base_weight.t()
    # delta0:
    # (x @ A0.T) = [1,2]
    # [1,2] @ B0.T = [1,2]
    delta0 = torch.tensor([[1.0, 2.0]])
    # delta1:
    # (x @ A1.T) = [3,1]
    # [3,1] @ B1.T = [6]
    delta1 = torch.tensor([[6.0]])
    expected = torch.cat([base_out[:, :2] + delta0, base_out[:, 2:3] + delta1], dim=-1)
    assert torch.allclose(out, expected)
    assert len(addmm_calls) == 2
    assert all(input is out for input, out in addmm_calls)


def test_diffusion_base_linear_apply_preserves_autograd(monkeypatch):
    layer = DiffusionBaseLinearLayerWithLoRA.__new__(DiffusionBaseLinearLayerWithLoRA)
    layer.tp_size = 1
    layer.lora_config = _DummyLoRAConfig()

    layer.base_layer = type("Base", (), {})()
    layer.base_layer.quant_method = _DummyQuantMethod(torch.eye(2))

    a = torch.tensor([[[[1.0, 2.0]]]], requires_grad=True)
    b = torch.tensor([[[[3.0], [4.0]]]], requires_grad=True)
    layer.lora_a_stacked = (a,)
    layer.lora_b_stacked = (b,)
    layer.output_slices = (2,)
    layer._diffusion_lora_active_slices = (True,)

    def _unexpected_addmm(*args, **kwargs):
        raise AssertionError("the out= fast path must not run with autograd enabled")

    monkeypatch.setattr(torch, "addmm", _unexpected_addmm)

    x = torch.tensor([[2.0, 1.0]], requires_grad=True)
    out = layer.apply(x)
    assert torch.allclose(out, torch.tensor([[14.0, 17.0]]))

    out.sum().backward()
    assert torch.allclose(x.grad, torch.tensor([[8.0, 15.0]]))
    assert torch.allclose(a.grad, torch.tensor([[[[14.0, 7.0]]]]))
    assert torch.allclose(b.grad, torch.tensor([[[[4.0], [4.0]]]]))


def test_diffusion_base_linear_apply_falls_back_for_mixed_output_dtype(monkeypatch):
    layer = DiffusionBaseLinearLayerWithLoRA.__new__(DiffusionBaseLinearLayerWithLoRA)
    layer.tp_size = 1
    layer.lora_config = _DummyLoRAConfig()

    class _Float64OutputQuantMethod(_DummyQuantMethod):
        def apply(self, base_layer, x: torch.Tensor, bias: torch.Tensor | None):
            return super().apply(base_layer, x, bias).to(torch.float64)

    layer.base_layer = type("Base", (), {})()
    layer.base_layer.quant_method = _Float64OutputQuantMethod(torch.eye(2))
    layer.lora_a_stacked = (torch.ones((1, 1, 1, 2)),)
    layer.lora_b_stacked = (torch.tensor([[[[1.0], [2.0]]]]),)
    layer.output_slices = (2,)
    layer._diffusion_lora_active_slices = (True,)

    def _unexpected_addmm(*args, **kwargs):
        raise AssertionError("mixed output and LoRA dtypes must use the functional fallback")

    monkeypatch.setattr(torch, "addmm", _unexpected_addmm)

    with torch.inference_mode():
        out = layer.apply(torch.tensor([[1.0, 2.0]]))

    assert out.dtype == torch.float64
    assert torch.allclose(out, torch.tensor([[4.0, 8.0]], dtype=torch.float64))


@pytest.mark.parametrize("output_dtype", [torch.bfloat16, torch.float32])
def test_epilogue_scaling_preserves_native_bf16_order(output_dtype):
    layer = DiffusionBaseLinearLayerWithLoRA.__new__(DiffusionBaseLinearLayerWithLoRA)
    layer.tp_size = 1
    layer.lora_config = _DummyLoRAConfig()
    layer.base_layer = type("Base", (), {})()

    class _Output:
        def apply(self, _layer, x, _bias):
            return x.to(output_dtype).clone()

    generator = torch.Generator().manual_seed(12)
    a = torch.randn(3, 4, generator=generator).bfloat16()
    b = torch.randn(4, 3, generator=generator).bfloat16()
    x = torch.randn(5, 4, generator=generator)  # Native hook casts input to the adapter dtype.
    layer.base_layer.quant_method = _Output()
    layer.lora_a_stacked = (a[None, None],)
    layer.lora_b_stacked = (b[None, None],)
    layer.output_slices = (4,)
    layer._diffusion_lora_epilogue_scale = 1.37
    with torch.inference_mode():
        expected = x.to(output_dtype).clone()
        low_rank = x.bfloat16() @ a.T
        if output_dtype == torch.bfloat16:
            expected.addmm_(low_rank, b.T, alpha=1.37)
        else:
            expected.add_(((low_rank @ b.T) * 1.37).to(output_dtype))
        torch.testing.assert_close(layer.apply(x), expected, rtol=0, atol=0)


def test_diffusion_lora_buffer_device_persists_across_reallocation(monkeypatch):
    from vllm.lora.layers.base_linear import BaseLinearLayerWithLoRA

    layer = DiffusionBaseLinearLayerWithLoRA.__new__(DiffusionBaseLinearLayerWithLoRA)
    torch.nn.Module.__init__(layer)
    layer.base_layer = torch.nn.Module()
    layer.n_slices = 1
    layer.lora_a_stacked = (torch.zeros(2),)
    layer.lora_b_stacked = (torch.zeros(3),)

    layer._set_diffusion_lora_buffer_device(torch.device("meta"))
    assert all(tensor.is_meta for tensor in (*layer.lora_a_stacked, *layer.lora_b_stacked))

    def recreate_on_cpu(self, max_loras, lora_config, model_config):
        self.lora_a_stacked = (torch.zeros(4),)
        self.lora_b_stacked = (torch.zeros(5),)

    monkeypatch.setattr(BaseLinearLayerWithLoRA, "create_lora_weights", recreate_on_cpu)
    layer.create_lora_weights(max_loras=1, lora_config=object())

    assert all(tensor.is_meta for tensor in (*layer.lora_a_stacked, *layer.lora_b_stacked))


def test_diffusion_base_linear_reset_lora_disables_fast_path(monkeypatch):
    # Verify that after reset_lora(), apply() skips LoRA matmuls even if the
    # LoRA tensors are still allocated and non-empty.
    from vllm.lora.layers.base_linear import BaseLinearLayerWithLoRA

    layer = DiffusionBaseLinearLayerWithLoRA.__new__(DiffusionBaseLinearLayerWithLoRA)
    layer.tp_size = 1
    layer.lora_config = _DummyLoRAConfig()

    in_dim = 2
    out_dim = 2
    rank = 1

    base_weight = torch.eye(in_dim)
    layer.base_layer = type("Base", (), {})()
    layer.base_layer.quant_method = _DummyQuantMethod(base_weight)

    a = torch.ones((1, 1, rank, in_dim))
    b = torch.tensor([[[[1.0], [2.0]]]])  # (1,1,out_dim,rank)

    layer.lora_a_stacked = (a,)
    layer.lora_b_stacked = (b,)
    layer.output_slices = (out_dim,)
    layer._diffusion_lora_active_slices = (True,)

    x = torch.tensor([[1.0, 2.0]])
    out_active = layer.apply(x)
    assert torch.allclose(out_active, torch.tensor([[4.0, 8.0]]))

    monkeypatch.setattr(BaseLinearLayerWithLoRA, "reset_lora", lambda self, index: None)
    layer.reset_lora(0)

    assert layer._diffusion_lora_active_slices == (False,)
    out_inactive = layer.apply(x)
    assert torch.allclose(out_inactive, x)


def test_diffusion_base_linear_apply_respects_inactive_slices():
    # Build a fake diffusion LoRA layer with 2 slices and rank=2.
    layer = DiffusionBaseLinearLayerWithLoRA.__new__(DiffusionBaseLinearLayerWithLoRA)
    layer.tp_size = 1
    layer.lora_config = _DummyLoRAConfig()

    in_dim = 3
    out_slices = (2, 1)
    rank = 2

    base_weight = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    layer.base_layer = type("Base", (), {})()
    layer.base_layer.quant_method = _DummyQuantMethod(base_weight)

    a0 = torch.zeros((1, 1, rank, in_dim))
    b0 = torch.zeros((1, 1, out_slices[0], rank))
    a1 = torch.zeros((1, 1, rank, in_dim))
    b1 = torch.zeros((1, 1, out_slices[1], rank))

    A0 = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])  # (2, 3)
    B0 = torch.tensor([[1.0, 0.0], [0.0, 1.0]])  # (2, 2)
    a0[0, 0, :, :] = A0
    b0[0, 0, :, :] = B0

    A1 = torch.tensor([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])  # (2, 3)
    B1 = torch.tensor([[2.0, 0.0]])  # (1, 2)
    a1[0, 0, :, :] = A1
    b1[0, 0, :, :] = B1

    layer.lora_a_stacked = (a0, a1)
    layer.lora_b_stacked = (b0, b1)
    layer.output_slices = out_slices
    layer._diffusion_lora_active_slices = (True, False)

    x = torch.tensor([[1.0, 2.0, 3.0]])
    out = layer.apply(x)

    # Only the first slice should be adapted.
    expected = torch.tensor([[2.0, 4.0, 3.0]])
    assert torch.allclose(out, expected)


def test_batch_invariant_switch_keeps_cpu_on_torch_gemms(monkeypatch):
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    layer = DiffusionBaseLinearLayerWithLoRA.__new__(DiffusionBaseLinearLayerWithLoRA)
    layer.tp_size = 1
    layer.lora_config = _DummyLoRAConfig()
    layer.base_layer = type("Base", (), {})()
    layer.base_layer.quant_method = _DummyQuantMethod(torch.eye(2))
    layer.lora_a_stacked = (torch.ones(1, 1, 1, 2),)
    layer.lora_b_stacked = (torch.ones(1, 1, 2, 1),)
    layer.output_slices = (2,)

    addmm_calls = []
    original_addmm = torch.addmm

    def _record_addmm(input, mat1, mat2, *, out=None):
        addmm_calls.append(out)
        return original_addmm(input, mat1, mat2, out=out)

    monkeypatch.setattr(torch, "addmm", _record_addmm)

    with torch.inference_mode():
        out = layer.apply(torch.tensor([[1.0, 2.0]]))

    assert torch.equal(out, torch.tensor([[4.0, 5.0]]))
    assert len(addmm_calls) == 1


@pytest.mark.parametrize(
    "rows,expected", [(3073, [3073]), (4096, [1024] * 4), (4312, [1024] * 4 + [216]), (4313, [4313]), (6152, [6152])]
)
def test_h3_lora_expand_slice(monkeypatch, rows, expected):
    from vllm_omni.diffusion.models.minimax_h3.npu import lora_expand

    monkeypatch.setattr(lora_expand, "_eligible_layout", lambda y, buffer, weight: True)
    layer = DiffusionBaseLinearLayerWithLoRA.__new__(DiffusionBaseLinearLayerWithLoRA)
    torch.nn.Module.__init__(layer)
    layer.base_layer = torch.nn.Module()
    import sys
    from types import SimpleNamespace

    monkeypatch.setitem(
        sys.modules, "torch_npu", SimpleNamespace(npu=SimpleNamespace(get_device_name=lambda _: "Ascend910B2"))
    )
    monkeypatch.setattr("vllm.distributed.get_tensor_model_parallel_world_size", lambda: 1)
    block = SimpleNamespace(
        attn=SimpleNamespace(qkv_proj=layer.base_layer, out_proj=torch.nn.Module()),
        mlp=SimpleNamespace(fc1=torch.nn.Module(), fc2=torch.nn.Module()),
    )
    lora_expand.configure(SimpleNamespace(blocks=[block]), torch.device("cpu"))
    monkeypatch.setattr(layer, "_allocate_lora_buffers", lambda *args: None)
    layer.create_lora_weights(1, _DummyLoRAConfig())
    layer.create_lora_weights(1, _DummyLoRAConfig())
    assert layer._omni_lora_expand is lora_expand.expand
    layer.output_slices = (8, 8, 8)
    layer._diffusion_lora_active_slices = (True, False, True)
    layer.lora_a_stacked = tuple(torch.ones(1, 1, 4, 2) for _ in range(3))
    layer.lora_b_stacked = tuple(torch.ones(1, 1, 8, 4) for _ in range(3))
    x = torch.arange(rows * 2, dtype=torch.float32).reshape(rows, 2)
    y = torch.ones(rows, 24)
    addmm = torch.addmm
    calls = []

    def record(dst, a, b, *, out):
        assert out is dst
        calls.append((dst.shape[0], dst.storage_offset() % 24))
        return addmm(dst, a, b, out=out)

    monkeypatch.setattr(torch, "addmm", record)
    with torch.no_grad():
        result = layer._add_lora_delta(x, y)
    assert calls == [(n, offset) for offset in (0, 16) for n in expected]
    assert result.data_ptr() == y.data_ptr()
    assert torch.equal(y[:, 8:16], torch.ones(rows, 8))
    for offset in (0, 16):
        assert torch.equal(y[:, offset : offset + 8], (1 + 4 * x.sum(dim=1, keepdim=True)).expand(-1, 8))


@pytest.mark.parametrize(
    "device,rank,width,contiguous,weight_contiguous,dtype,stride1,expected",
    [
        ("npu", 128, 5376, True, True, torch.bfloat16, 1, True),
        ("cpu", 128, 5376, True, True, torch.bfloat16, 1, False),
        ("npu", 16, 5376, True, True, torch.bfloat16, 1, False),
        ("npu", 128, 1024, True, True, torch.bfloat16, 1, False),
        ("npu", 128, 5376, False, True, torch.bfloat16, 1, False),
        ("npu", 128, 5376, True, False, torch.bfloat16, 1, False),
        ("npu", 128, 5376, True, True, torch.float16, 1, False),
        ("npu", 128, 5376, True, True, torch.bfloat16, 2, False),
    ],
)
def test_h3_lora_layout_gate(device, rank, width, contiguous, weight_contiguous, dtype, stride1, expected):
    from types import SimpleNamespace

    from vllm_omni.diffusion.models.minimax_h3.npu.lora_expand import _eligible_layout

    y = SimpleNamespace(
        device=SimpleNamespace(type=device), dtype=dtype, stride=lambda _: stride1, size=lambda _: width
    )
    buffer = SimpleNamespace(size=lambda _: rank, is_contiguous=lambda: contiguous)
    weight = SimpleNamespace(is_contiguous=lambda: weight_contiguous)
    assert _eligible_layout(y, buffer, weight) is expected


@pytest.mark.parametrize(
    "tp,soc,automatic,expected",
    [
        (1, "Ascend910B2", True, "expand_default"),
        (1, "Ascend910B2", False, "expand"),
        (2, "Ascend910B2", True, None),
        (1, "Ascend910B4", True, None),
    ],
)
def test_h3_lora_configure_install_gate(monkeypatch, tp, soc, automatic, expected):
    import sys
    from types import SimpleNamespace

    from vllm_omni.diffusion.models.minimax_h3.npu import lora_expand

    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu=SimpleNamespace(get_device_name=lambda _: soc)))
    monkeypatch.setattr("vllm.distributed.get_tensor_model_parallel_world_size", lambda: tp)
    projection = torch.nn.Module()
    block = SimpleNamespace(
        attn=SimpleNamespace(qkv_proj=projection, out_proj=projection),
        mlp=SimpleNamespace(fc1=projection, fc2=projection),
    )
    lora_expand.configure(SimpleNamespace(blocks=[block]), torch.device("cpu"), automatic=automatic)
    assert vars(projection).get("_omni_lora_expand") is (getattr(lora_expand, expected) if expected else None)


@pytest.fixture
def merged_lora():
    layer = OmniMergedColumnParallelLinearWithLoRA.__new__(OmniMergedColumnParallelLinearWithLoRA)
    torch.nn.Module.__init__(layer)
    layer.tp_size = 1
    layer.n_slices = 2
    layer.output_slices = (4, 4)
    layer.lora_a_stacked = tuple(torch.zeros(1, 1, 2, 3, dtype=torch.bfloat16) for _ in range(2))
    layer.lora_b_stacked = tuple(torch.zeros(1, 1, 4, 2, dtype=torch.bfloat16) for _ in range(2))
    return layer


@torch.inference_mode()
def test_shared_a_merged_update_and_adapter_switch(merged_lora, mocker):
    mocker.patch("vllm_omni.lora.layers.column_parallel_linear.current_platform", device_type="npu")
    layer = merged_lora
    a = torch.arange(6, dtype=torch.bfloat16).reshape(2, 3)
    gate = torch.arange(8, dtype=torch.bfloat16).reshape(4, 2)
    up = -gate * 0.5
    x = torch.arange(15, dtype=torch.bfloat16).reshape(5, 3)
    base = torch.ones(5, 8, dtype=torch.bfloat16)
    addmm = mocker.spy(torch, "addmm")

    def compare(expected_calls):
        expected = DiffusionBaseLinearLayerWithLoRA._add_lora_delta(layer, x, base.clone())
        addmm.reset_mock()
        result = base.clone()
        actual = layer._add_lora_delta(x, result)
        assert addmm.call_count == expected_calls
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))

    layer.set_lora(0, [a, a], [gate, up])
    compare(1)
    layer.suspend_lora()
    compare(0)
    layer.resume_lora()
    compare(1)
    layer.set_lora(0, [a, a.clone()], [gate, up])
    compare(2)
    layer.set_lora(0, [a, -a], [gate, up])
    compare(2)
    layer.set_lora(0, [a, a], [gate, None])
    compare(1)
    layer.reset_lora(0)
    compare(0)


@torch.inference_mode()
def test_shared_a_keeps_per_slice_updates_off_npu(merged_lora, mocker):
    mocker.patch("vllm_omni.lora.layers.column_parallel_linear.current_platform", device_type="cpu")
    a = torch.ones(2, 3, dtype=torch.bfloat16)
    b = torch.ones(4, 2, dtype=torch.bfloat16)
    merged_lora.set_lora(0, [a, a], [b, b])
    addmm = mocker.spy(torch, "addmm")
    output = merged_lora._add_lora_delta(torch.ones(1, 3, dtype=a.dtype), torch.zeros(1, 8, dtype=a.dtype))
    assert addmm.call_count == 2
    assert torch.equal(output, torch.full_like(output, 6))


@torch.inference_mode()
def test_shared_a_respects_configured_expand(merged_lora, mocker):
    from vllm_omni.diffusion.models.minimax_h3.npu import lora_expand

    mocker.patch("vllm_omni.lora.layers.column_parallel_linear.current_platform", device_type="npu")
    mocker.patch.object(lora_expand, "_eligible_layout", return_value=True)
    expand = mocker.spy(lora_expand, "expand_default")
    merged_lora._omni_lora_expand = expand
    a = torch.ones(2, 3, dtype=torch.bfloat16)
    b = torch.ones(4, 2, dtype=torch.bfloat16)
    merged_lora.set_lora(0, [a, a], [b, -b])
    output = merged_lora._add_lora_delta(torch.ones(4256, 3, dtype=a.dtype), torch.zeros(4256, 8, dtype=a.dtype))

    assert expand.call_count == 2
    assert torch.equal(output, torch.tensor([[6] * 4 + [-6] * 4], dtype=a.dtype).expand_as(output))
