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
    with patch.dict(sys.modules, {"torch_npu": SimpleNamespace()}):
        from vllm_omni.diffusion.models.magi2.layers.npu import mh_moe, mh_moe_quant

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
        npu_mx=mode,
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
    # For 1.0 the normalized weight is 4 (packed E2M1, low nibble first) or 256 (E4M3).
    mixed = mode == "mxfp4_mxfp8"
    assert layer.gate.shape == (12, 64, 32 if mixed else 64)
    assert layer.gate_scale.shape == (12, 64, 2)
    assert (layer.gate == (0x66 if mixed else 0x78)).all()
    assert (layer.up == (0xEE if mixed else 0xF8)).all()
    assert (layer.gate_scale == (125 if mixed else 119)).all()
    assert (layer.down_scale == (127 if mixed else 121)).all()
    assert (layer.fc1[:1] == 0x78).all() and (layer.fc1[1:] == 0xF8).all()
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


def test_mx_requires_all_ranks_before_conversion(mx_modules, monkeypatch):
    mh_moe, _ = mx_modules
    monkeypatch.setattr(modeling, "get_magi2_ulysses_group", lambda: Magi2ParallelGroup(None, 2, 1))
    model = modeling.Magi2Transformer(_config("mxfp8"))
    monkeypatch.setattr(attention_parallel, "agree_enabled", lambda group, enabled: False)
    with pytest.raises(RuntimeError, match="all HP ranks"):
        mh_moe.enable_mhmoe_if_available(model)
    assert not hasattr(model.layers[1].mlp.moe_mlp.W_gate_up, "weight_loader")
