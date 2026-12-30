# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from pathlib import Path

import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file

from vllm_omni.diffusion.models.minimax_h3.apply_curve_lora import _locate_adaln
from vllm_omni.diffusion.models.minimax_h3.lora import load_minimax_h3_native_adapter
from vllm_omni.diffusion.models.minimax_h3.lora_fold_int8 import (
    CurveNativeBank,
    HybridInt8MergedBank,
    _Entry,
    _fold_mode,
    try_create_bank,
)
from vllm_omni.lora.request import LoRARequest

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def test_fold_mode_accepts_off_and_sr_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("U24_LORA_FOLD", raising=False)
    assert _fold_mode() == "off"
    for value in ("0", "off", "false", "no"):
        monkeypatch.setenv("U24_LORA_FOLD", value)
        assert _fold_mode() == "off"
    for value in ("1", "on", "true", "yes", "sr", "new"):
        monkeypatch.setenv("U24_LORA_FOLD", value)
        assert _fold_mode() == "sr"
    for value in ("det", "rr", "round", "old", "deterministic"):
        monkeypatch.setenv("U24_LORA_FOLD", value)
        with pytest.raises(ValueError, match="Deterministic LoRA folding was removed"):
            _fold_mode()
    for value in ("maybe", "2", "enabled"):
        monkeypatch.setenv("U24_LORA_FOLD", value)
        with pytest.raises(ValueError, match="Unsupported U24_LORA_FOLD value"):
            _fold_mode()


def test_fold_mode_ignores_legacy_sr_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("U24_LORA_FOLD", "1")
    monkeypatch.setenv("U24_LORA_FOLD_SR", "0")
    assert _fold_mode() == "sr"


class _FakeBase(nn.Module):
    def __init__(self, weight: torch.Tensor, weight_scale: torch.Tensor | None = None) -> None:
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)
        if weight_scale is not None:
            self.weight_scale = nn.Parameter(weight_scale, requires_grad=False)


class _FakeLoRALayer:
    def __init__(self, base: _FakeBase, lora_a: torch.Tensor, lora_b: torch.Tensor) -> None:
        self.base_layer = base
        self.lora_a_stacked = [lora_a[None, None]]
        self.lora_b_stacked = [lora_b[None, None]]
        self._diffusion_lora_active_slices = (True,)
        self.output_slices = (lora_b.shape[0],)


def test_dense_fold_bank_lifecycle_restores_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("U24_LORA_FOLD", "sr")
    torch.manual_seed(0)
    weight = torch.randn(4, 8)
    lora_a = torch.randn(2, 8)
    lora_b = torch.randn(4, 2)
    base = _FakeBase(weight.clone())
    layer = _FakeLoRALayer(base, lora_a.clone(), lora_b.clone())
    bank = HybridInt8MergedBank({"blocks.0.attn.out_proj": layer})
    expected = weight + lora_b @ lora_a
    torch.testing.assert_close(base.weight.detach(), expected)
    bank.suspend()
    torch.testing.assert_close(base.weight.detach(), weight)
    bank.activate()
    torch.testing.assert_close(base.weight.detach(), expected)
    bank.close()
    torch.testing.assert_close(base.weight.detach(), weight)


def test_int8_fold_uses_stochastic_rounding_and_restores(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("U24_LORA_FOLD", "sr")
    torch.manual_seed(1)
    rows, in_features = 4, 256
    weight = torch.full((rows, in_features), 10, dtype=torch.int8)
    weight[0, 0] = 127
    weight[0, 1] = -127
    weight_scale = torch.full((rows,), 0.01, dtype=torch.float32)
    lora_a = torch.randn(2, in_features) * 0.002
    lora_b = torch.randn(rows, 2)
    base = _FakeBase(weight.clone(), weight_scale.clone())
    layer = _FakeLoRALayer(base, lora_a.clone(), lora_b.clone())
    bank = HybridInt8MergedBank({"blocks.0.attn.qkv_proj": layer})
    assert bank._entries["blocks.0.attn.qkv_proj"].kind == "int8"
    assert base.weight.dtype == torch.int8
    assert base.weight_scale.dtype == torch.float32
    assert not torch.equal(base.weight.detach(), weight) or not torch.equal(
        base.weight_scale.detach(), weight_scale
    )
    folded_w = base.weight.detach().clone()
    folded_s = base.weight_scale.detach().clone()
    # Repeating the fold is reproducible (seeded stochastic rounding).
    layer2 = _FakeLoRALayer(_FakeBase(weight.clone(), weight_scale.clone()), lora_a.clone(), lora_b.clone())
    HybridInt8MergedBank({"blocks.0.attn.qkv_proj": layer2})
    torch.testing.assert_close(layer2.base_layer.weight.detach(), folded_w)
    torch.testing.assert_close(layer2.base_layer.weight_scale.detach(), folded_s)
    bank.suspend()
    torch.testing.assert_close(base.weight.detach(), weight)
    torch.testing.assert_close(base.weight_scale.detach(), weight_scale)
    bank.close()


def test_fold_disabled_returns_no_bank(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("U24_LORA_FOLD", "off")
    assert try_create_bank(modules={}) is None


def test_serialized_convrot_runtime_lora_gate_follows_fold_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_omni.diffusion.models.minimax_h3.qat import h3_quantization_lora_error
    from vllm_omni.quantization.convrot_config import SerializedConvRotInt8Config

    config = SerializedConvRotInt8Config({"blocks.0.attn.qkv_proj": 256})
    monkeypatch.delenv("U24_LORA_FOLD", raising=False)
    assert h3_quantization_lora_error(config) is not None
    monkeypatch.setenv("U24_LORA_FOLD", "sr")
    assert h3_quantization_lora_error(config) is None


def test_fold_entry_restores_cpu_offloaded_device_on_suspend_and_close() -> None:
    class _FakeTensor:
        def __init__(self, device: torch.device) -> None:
            self.device = device
            self.shape = (1,)
            self.copies = 0

        def to(self, device, *args, **kwargs):
            del args, kwargs
            return _FakeTensor(torch.device(device))

        def reshape(self, *shape):
            del shape
            return self

        def copy_(self, source, *args, **kwargs):
            del source, args, kwargs
            self.copies += 1
            return self

    class _FakeParam:
        def __init__(self, device: torch.device) -> None:
            self.data = _FakeTensor(device)

        @property
        def device(self) -> torch.device:
            return self.data.device

        @property
        def shape(self):
            return self.data.shape

    cpu = torch.device("cpu")
    adapter_device = torch.device("cuda:0")
    weight = _FakeParam(adapter_device)
    scale = _FakeParam(adapter_device)
    entry = _Entry(
        "int8",
        weight,
        scale,
        _FakeTensor(cpu),
        _FakeTensor(cpu),
        _FakeTensor(cpu),
        _FakeTensor(cpu),
        weight_restore_device=cpu,
        scale_restore_device=cpu,
        fold_device=adapter_device,
    )
    bank = HybridInt8MergedBank.__new__(HybridInt8MergedBank)
    bank._entries = {"layer": entry}
    bank._pending_moves = []
    bank._state = "folded"

    bank.suspend()
    assert weight.device == cpu and scale.device == cpu
    bank.activate()
    assert weight.device == adapter_device and scale.device == adapter_device
    bank.close()
    assert weight.device == cpu and scale.device == cpu


def test_curve_sidecar_rejects_curve_only_adapter(tmp_path: Path) -> None:
    path = tmp_path / "curve_only.safetensors"
    save_file(
        {
            "blocks.0.adaln_proj.linear.lora_A.weight": torch.zeros(2, 8),
            "blocks.0.adaln_proj.linear.lora_B.weight": torch.zeros(96768, 2),
            "blocks.0.adaln_proj.linear.diff_b": torch.zeros(96768),
        },
        path,
    )
    request = LoRARequest("curve", 1, str(path))
    with pytest.raises(ValueError, match="curve-native-only adapters are not supported"):
        load_minimax_h3_native_adapter(
            transformer=nn.Module(),
            lora_request=request,
            lora_path=path,
            dtype=torch.float32,
        )


def test_curve_lora_adaln_key_mapping() -> None:
    assert _locate_adaln("transformer_blocks.3.adaln_proj.linear") == ("block", 3)
    assert _locate_adaln("blocks.4.adaln_proj.linear") == ("block", 4)
    assert _locate_adaln("norm_out.linear") == ("final", None)
    assert _locate_adaln("final_layer.adaln_proj.linear") == ("final", None)
    assert _locate_adaln("unrelated") == (None, None)


def test_curve_native_bank_attaches_suspends_and_clears() -> None:
    class _Adaln:
        def __init__(self) -> None:
            self.calls: list[tuple] = []
            self.cleared = 0

        def set_curve_lora_native(self, a, b, diff_b, scale) -> None:
            self.calls.append((tuple(a.shape), tuple(b.shape), diff_b, scale))

        def clear_curve_lora_native(self) -> None:
            self.cleared += 1

    class _Block:
        def __init__(self) -> None:
            self.adaln_proj = _Adaln()

    class _Transformer:
        def __init__(self) -> None:
            self.blocks = [_Block(), _Block()]

    transformer = _Transformer()
    a = torch.zeros(2, 8)
    b = torch.zeros(8, 2)
    diff_b = torch.zeros(8)
    payload = {
        "blocks.0.adaln_proj.linear": (a, b, diff_b, 0.25),
        "blocks.1.adaln_proj.linear": (a, b, None, 0.5),
    }
    bank = CurveNativeBank(transformer, payload, 2.0)
    assert transformer.blocks[0].adaln_proj.calls == [((2, 8), (8, 2), diff_b, 0.5)]
    assert transformer.blocks[1].adaln_proj.calls == [((2, 8), (8, 2), None, 1.0)]
    bank.suspend()
    assert transformer.blocks[0].adaln_proj.cleared == 1
    assert transformer.blocks[1].adaln_proj.cleared == 1
    bank.activate()
    assert len(transformer.blocks[0].adaln_proj.calls) == 2
    bank.close()
    assert transformer.blocks[0].adaln_proj.cleared == 2
    assert transformer.blocks[1].adaln_proj.cleared == 2
