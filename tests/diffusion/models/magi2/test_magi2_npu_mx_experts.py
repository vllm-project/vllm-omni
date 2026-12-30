# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exercise the actual MAGI-2 checkpoint loader with MX expert weights on CPU."""

import sys
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from tests.diffusion.models.magi2.test_magi2_model import _checkpoint_dir, _is_expert_bank, _oracle, _tiny_config
from vllm_omni.diffusion.models.magi2 import attention_parallel, modeling
from vllm_omni.diffusion.models.magi2.parallel import Magi2ParallelGroup

pytestmark = [pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.core_model]


@pytest.fixture
def mx_modules(monkeypatch):
    # Preserve input markers for the loader checks. Device tests check the actual MX bytes.
    def quantize(x, *, dst_type, axis, block_size, round_mode, scale_alg, dst_type_max=None):
        assert x.is_contiguous() and x.dtype == torch.bfloat16
        assert (axis, block_size, round_mode) == (-1, 32, "rint")
        fp4 = dst_type is npu.float4_e2m1fn_x2
        assert (scale_alg, dst_type_max) == ((2, 7.25) if fp4 else (1, None))
        markers = x[..., ::2] if fp4 else x
        scales = x[..., ::block_size].abs().byte() + 1
        return markers.to(torch.int8).view(torch.uint8), scales.unflatten(-1, (-1, 2))

    npu = SimpleNamespace(float4_e2m1fn_x2=object(), float8_e4m3fn=torch.float8_e4m3fn, npu_dynamic_mx_quant=quantize)
    with patch.dict(sys.modules, {"torch_npu": npu}):
        from vllm_omni.diffusion.models.magi2.layers.npu import mh_moe, mh_moe_quant

        monkeypatch.setattr(mh_moe_quant, "current_omni_platform", SimpleNamespace(device_type="cpu"))
        monkeypatch.setattr(mh_moe, "_mhmoe_available", lambda mode: True)
        monkeypatch.setattr(
            mh_moe, "dist", SimpleNamespace(is_initialized=lambda: True, get_world_size=lambda: 2, get_rank=lambda: 1)
        )
        monkeypatch.setattr(modeling, "_npu_kernels_enabled", lambda: True)
        monkeypatch.setattr(modeling.Magi2MultiHeadMoE, "supports_npu_experts", lambda self: True)
        monkeypatch.setattr(attention_parallel, "agree_enabled", lambda group, enabled: enabled)
        yield mh_moe, mh_moe_quant


def _config(mode=None):
    config = _tiny_config()
    moe = replace(
        config.moe,
        npu_precision_mode=mode,
        split_merge_intermediate_size=256,
        expert_intermediate_size=64,
        shared_expert_intermediate_size=64,
        modality_specific_expert_intermediate_size=64,
    )
    return replace(config, moe=moe)


@pytest.mark.parametrize("mode", ["mxfp8", "mxfp4_mxfp8"])
@pytest.mark.parametrize("from_shards", [True, False])
@torch.inference_mode()
def test_rank_local_mx_load_and_rebind(mx_modules, monkeypatch, tmp_path, mode, from_shards):
    mh_moe, quant = mx_modules
    oracle = _oracle(_config())
    src = oracle.layers[1].mlp
    # Only rank 1 sees these expert rows. Exercise the split gate/up and the separate down bank.
    src.moe_mlp.W_gate_up[12:, :64].fill_(1)
    src.moe_mlp.W_gate_up[12:, 64:].fill_(-2)
    src.moe_mlp.W_down[12:].fill_(4)
    src.shared_gate_up_proj.weight.fill_(1)
    src.modality_gate_up_proj.weight.fill_(-2)
    state = oracle.state_dict()
    if from_shards:
        _checkpoint_dir(oracle, str(tmp_path))
    group = Magi2ParallelGroup(None, 2, 1)
    monkeypatch.setattr(modeling, "get_magi2_ulysses_group", lambda: group)
    model = modeling.Magi2Transformer(_config(mode))
    layer = model.layers[1].mlp
    assert layer.moe_mlp.W_gate_up.is_meta and layer.moe_mlp.W_down.is_meta
    mh_moe.enable_mhmoe_if_available(model)
    with pytest.raises(RuntimeError, match="not loaded"):
        quant.finalize_mhmoe_weights(model)
    weights = ((name, value) for name, value in state.items() if not from_shards or not _is_expert_bank(name))
    assert model.load_weights(weights, expert_checkpoint_dir=str(tmp_path) if from_shards else None) == set(state)
    quant.finalize_mhmoe_weights(model)
    assert not any(t.is_meta for t in model.parameters())
    assert not any(t.is_inference() for t in layer.buffers(recurse=False))
    mixed = mode == "mxfp4_mxfp8"
    assert layer.gate.shape == (12, 64, 32 if mixed else 64)
    assert layer.gate_scale.shape == (12, 64, 2)
    assert (layer.gate == 1).all() and (layer.up.view(torch.int8) == -2).all()
    assert (layer.gate_scale == 2).all() and (layer.down_scale == 5).all()
    assert (layer.fc1[:1] == 1).all() and (layer.fc1[1:].view(torch.int8) == -2).all()
    assert layer.fc1.shape == (4, 128, 64)
    prepare = Mock()
    sd = SimpleNamespace(prepare_mhmoe_weights=prepare, fused_mhmoe=lambda rows, *_args, **_kw: rows)
    monkeypatch.setitem(sys.modules, "mindiesd", sd)
    ctx = SimpleNamespace(split_sizes=[2, 3], sizes=[1, 0, 2])
    x = torch.randn(3, 64, dtype=torch.bfloat16)
    for _ in range(2):
        mh_moe.fused_mhmoe(layer, x, ctx)
        args = prepare.call_args.kwargs
        gate, scale = args["gate_weight"]
        assert gate is layer.gate and scale is layer.gate_scale
        for shared, modality, stack in zip(
            args["shared_expert"],
            args["modality_expert"],
            (layer.fc1, layer.fc2, layer.fc1_scale, layer.fc2_scale),
            strict=True,
        ):
            assert shared.data_ptr() == stack.data_ptr()
            assert modality.data_ptr() == stack[1:].data_ptr()
        # Rebind the weights and scales as DLO would for a new layer.
        for name, tensor in layer.named_buffers(recurse=False):
            setattr(layer, name, tensor.clone())


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_mx_rejects_nonfinite_weights(mx_modules, bad):
    _, quant = mx_modules
    weight = torch.ones(1, 64, 64, dtype=torch.bfloat16)
    weight[0, 1, 2] = bad
    with pytest.raises(ValueError, match="must be finite"):
        quant._pack_experts(torch.nn.Module(), "gate", weight)


def test_mx_requires_all_ranks_before_conversion(mx_modules, monkeypatch):
    mh_moe, _ = mx_modules
    monkeypatch.setattr(modeling, "get_magi2_ulysses_group", lambda: Magi2ParallelGroup(None, 2, 1))
    model = modeling.Magi2Transformer(_config("mxfp8"))
    monkeypatch.setattr(attention_parallel, "agree_enabled", lambda group, enabled: False)
    with pytest.raises(RuntimeError, match="all HP ranks"):
        mh_moe.enable_mhmoe_if_available(model)
    assert not hasattr(model.layers[1].mlp.moe_mlp.W_gate_up, "weight_loader")
