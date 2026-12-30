# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MAGI-2 online MX routing and rank-local loading without an accelerator."""

import sys
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from tests.diffusion.models.magi2.test_magi2_model import _checkpoint_dir, _is_expert_bank, _oracle
from tests.diffusion.models.magi2.test_magi2_w8a8 import _sharded_config
from vllm_omni.diffusion.models.magi2 import attention_parallel, modeling, weight_loading
from vllm_omni.diffusion.models.magi2.configuration import Magi2Config, Magi2MoEConfig
from vllm_omni.diffusion.models.magi2.parallel import Magi2ParallelGroup
from vllm_omni.platforms.interface import OmniPlatform, OmniPlatformEnum
from vllm_omni.quantization import build_quant_config

pytestmark = [pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.core_model]

_FP8 = {"transformer": {"method": "fp8"}}
_MXFP8 = {"transformer": {"method": "mxfp8"}}
_SHARED = "transformer.shared_experts"
_MIXED = {"transformer": {"method": "mxfp4"}, _SHARED: {"method": "mxfp8"}}


def _config(monkeypatch, platform, spec, **options):
    device = OmniPlatform()
    device._omni_enum = OmniPlatformEnum(platform)
    monkeypatch.setattr(weight_loading, "current_omni_platform", device)
    options.setdefault("enable_distributed_layerwise_offload", True)
    options.setdefault("dlo_use_allgather", False)
    return SimpleNamespace(
        dtype=torch.bfloat16,
        parallel_config=SimpleNamespace(ulysses_degree=8, sequence_parallel_size=8, tensor_parallel_size=1),
        quantization_config=build_quant_config(spec),
        **options,
    )


@pytest.mark.parametrize(
    "platform, spec, expected, resident",
    [
        *[("npu", _MXFP8, Magi2MoEConfig(npu_precision_mode="mxfp8"), k) for k in (0, 8)],
        *[("npu", _MIXED, Magi2MoEConfig(npu_precision_mode="mxfp4_mxfp8"), k) for k in (0, 8)],
        ("xpu", _MXFP8, Magi2MoEConfig(online_mxfp8=True), 0),
        ("cuda", {"moe": "mxfp8"}, Magi2MoEConfig(stage_experts_on_cpu=True), 0),
        *[(p, _FP8, Magi2MoEConfig(online_fp8=True), 0) for p in ("cuda", "npu", "xpu", "musa")],
    ],
)
def test_online_expert_layout(monkeypatch, platform, spec, expected, resident):
    config = _config(monkeypatch, platform, spec, dlo_resident_layers=resident)
    config.enable_distributed_layerwise_offload = not expected.online_mxfp8
    weight_loading.validate_base_weights(config)
    supports_cpu = weight_loading.Magi2WeightsMixin.supports_cpu_load_with_online_quantization
    assert supports_cpu(config.quantization_config, torch.device("cpu"))
    assert weight_loading.flashinfer_precision(config) == ("mxfp8" if expected.stage_experts_on_cpu else None)
    monkeypatch.setattr(modeling, "Magi2Transformer", lambda config, parallel_config: SimpleNamespace(config=config))
    assert weight_loading.build_base_transformer(Magi2Config(), config).config.moe == expected


def test_mx_layout_must_be_supported_and_unambiguous():
    with pytest.raises(ValueError, match="Unknown MAGI-2 NPU MX"):
        Magi2MoEConfig(npu_precision_mode="mxfp4")
    with pytest.raises(ValueError, match="another expert weight layout"):
        Magi2MoEConfig(npu_precision_mode="mxfp8", online_mxfp8=True)


@pytest.mark.parametrize(
    "platform, spec, options, error",
    [
        ("cuda", _MXFP8, {}, "requires XPU or NPU"),
        ("xpu", _MXFP8, {}, "does not support offload"),
        *[(p, _MIXED, {}, "MAGI-2") for p in ("cuda", "xpu", "musa")],
        ("npu", {"transformer": {"method": "mxfp4"}}, {}, "requires online fp8"),
        ("npu", {_SHARED: {"method": "mxfp8"}}, {}, "mixed MX"),
        ("npu", {**_MXFP8, _SHARED: {"method": "mxfp8"}}, {}, "mixed MX"),
        ("npu", {**_MIXED, _SHARED: {"method": "mxfp4"}}, {}, "mixed MX"),
        ("npu", {**_MIXED, "transformer.linear_qkv": {"method": "mxfp8"}}, {}, "mixed MX"),
        ("npu", {**_MIXED, "transformer": {"method": "mxfp4", "w4a8_fallback_steps": [1]}}, {}, "mixed MX"),
        ("npu", {**_MIXED, _SHARED: {"method": "mxfp8", "ignored_layers": ["linear_proj"]}}, {}, "mixed MX"),
        ("npu", {"transformer": {"method": "mxfp8", "is_checkpoint_mxfp8_serialized": True}}, {}, "BF16"),
        ("npu", _MIXED, {"enable_distributed_layerwise_offload": False}, "pinned rank-local"),
        ("npu", _MIXED, {"pin_cpu_memory": False}, "pinned rank-local"),
        ("npu", _MIXED, {"dlo_use_allgather": True}, "dlo-no-use-allgather"),
        ("npu", _MIXED, {"host_weight_runtime_mode": "restore"}, "HWR"),
        ("npu", _MIXED, {"weight_transfer_config": object()}, "weight updates"),
    ],
)
def test_unsupported_mx(monkeypatch, platform, spec, options, error):
    config = _config(monkeypatch, platform, spec, **options)
    with pytest.raises(ValueError, match=error):
        weight_loading.validate_base_weights(config)


@pytest.fixture
def mx_modules(monkeypatch):
    # Preserve shard markers on CPU. The A5 test checks the actual encoding.
    def quantize(x, *, dst_type, block_size, **kwargs):
        markers = x[..., ::2] if dst_type is npu.float4_e2m1fn_x2 else x
        scales = x[..., ::block_size].abs().byte() + 1
        return markers.to(torch.int8), scales.unflatten(-1, (-1, 2))

    npu = SimpleNamespace(float4_e2m1fn_x2=object(), float8_e4m3fn=torch.float8_e4m3fn, npu_dynamic_mx_quant=quantize)
    with patch.dict(sys.modules, {"torch_npu": npu}):
        from vllm_omni.diffusion.models.magi2.layers.npu import mh_moe, mh_moe_quant

        monkeypatch.setattr(mh_moe_quant, "current_omni_platform", SimpleNamespace(device_type="cpu"))
        yield mh_moe, mh_moe_quant


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_mx_rejects_nonfinite_weights(mx_modules, bad):
    _, quant = mx_modules
    weight = torch.ones(1, 64, 64, dtype=torch.bfloat16)
    weight[0, 1, 2] = bad
    with pytest.raises(ValueError, match="must be finite"):
        quant._pack_experts(torch.nn.Module(), "gate", weight)


@pytest.mark.parametrize("mode", ["mxfp8", "mxfp4_mxfp8"])
@pytest.mark.parametrize("from_shards", [True, False])
@torch.inference_mode()
def test_rank_local_mx_load_and_rebind(mx_modules, monkeypatch, tmp_path, mode, from_shards):
    mh_moe, quant = mx_modules
    config = _sharded_config(offline=False)
    oracle = _oracle(config)
    src = oracle.layers[1].mlp
    src.moe_mlp.W_gate_up[2:, :128].fill_(1)
    src.moe_mlp.W_gate_up[2:, 128:].fill_(-2)
    src.moe_mlp.W_down[2:].fill_(4)
    src.shared_gate_up_proj.weight.fill_(1)
    src.modality_gate_up_proj.weight.fill_(-2)
    if from_shards:
        _checkpoint_dir(oracle, str(tmp_path))

    monkeypatch.setattr(modeling, "get_magi2_ulysses_group", lambda: Magi2ParallelGroup(None, 2, 1))
    monkeypatch.setattr(modeling, "_npu_kernels_enabled", lambda: True)
    monkeypatch.setattr(modeling.Magi2MultiHeadMoE, "supports_npu_experts", lambda self: True)
    monkeypatch.setattr(mh_moe, "_mhmoe_available", lambda requested: requested == mode)
    dist = SimpleNamespace(is_initialized=lambda: True, get_world_size=lambda: 2, get_rank=lambda: 1)
    monkeypatch.setattr(mh_moe, "dist", dist)
    model = modeling.Magi2Transformer(replace(config, moe=replace(config.moe, npu_precision_mode=mode)))
    layer = model.layers[1].mlp
    assert layer.moe_mlp.W_gate_up.is_meta and layer.moe_mlp.W_down.is_meta
    monkeypatch.setattr(attention_parallel, "agree_enabled", lambda group, enabled: False)
    with pytest.raises(RuntimeError, match="all HP ranks"):
        mh_moe.enable_mhmoe_if_available(model)
    assert not hasattr(layer.moe_mlp.W_gate_up, "weight_loader")
    monkeypatch.setattr(attention_parallel, "agree_enabled", lambda group, enabled: enabled)
    mh_moe.enable_mhmoe_if_available(model)
    with pytest.raises(RuntimeError, match="not loaded"):
        quant.finalize_mhmoe_weights(model)

    state = oracle.state_dict()
    weights = ((name, value) for name, value in state.items() if not from_shards or not _is_expert_bank(name))
    assert model.load_weights(weights, expert_checkpoint_dir=str(tmp_path) if from_shards else None) == set(state)
    quant.finalize_mhmoe_weights(model)
    assert not any(t.is_meta for t in model.parameters())
    assert not any(t.is_inference() for t in layer.buffers(recurse=False))
    assert layer.gate.shape == (2, 128, 64 if mode == "mxfp4_mxfp8" else 128)
    assert layer.gate_scale.shape == (2, 128, 4)
    assert (layer.gate == 1).all() and (layer.up.view(torch.int8) == -2).all()
    assert (layer.gate_scale == 2).all() and (layer.down_scale == 5).all()
    assert layer.fc1.shape == (4, 256, 128)
    assert (layer.fc1[:1] == 1).all() and (layer.fc1[1:].view(torch.int8) == -2).all()

    sd = Mock()
    monkeypatch.setitem(sys.modules, "mindiesd", sd)
    ctx = SimpleNamespace(split_sizes=[2, 3], sizes=[1, 0, 2])
    for _ in range(2):
        mh_moe.fused_mhmoe(layer, torch.randn(3, 128, dtype=torch.bfloat16), ctx)
        args = sd.prepare_mhmoe_weights.call_args.kwargs
        gate, scale = args["gate_weight"]
        assert gate is layer.gate and scale is layer.gate_scale
        stacks = (layer.fc1, layer.fc2, layer.fc1_scale, layer.fc2_scale)
        for shared, modality, stack in zip(args["shared_expert"], args["modality_expert"], stacks, strict=True):
            assert shared.data_ptr() == stack.data_ptr()
            assert modality.data_ptr() == stack[1:].data_ptr()
        for name, tensor in layer.named_buffers(recurse=False):
            setattr(layer, name, tensor.clone())
