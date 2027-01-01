# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Offline W8A8 block-128 loading and MUSA-only fast-path dispatch."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

import vllm_omni.diffusion.models.magi2.layers as layers_module
import vllm_omni.diffusion.models.magi2.modeling as modeling
import vllm_omni.diffusion.models.magi2.weight_loading as weight_loading
from tests.diffusion.models.magi2.test_magi2_model import _initialize, _inputs, _oracle, _write_checkpoint
from vllm_omni.diffusion.data import DiffusionParallelConfig
from vllm_omni.diffusion.model_loader.checkpoint_adapters.direct_mmap import _Magi2DirectMmapAdapter
from vllm_omni.diffusion.models.magi2.configuration import Magi2Config, Magi2MoEConfig
from vllm_omni.diffusion.models.magi2.layers.musa import fp8_ops, sage_attention_ops, sage_ulysses_ops
from vllm_omni.diffusion.models.magi2.layers.musa.offline_fp8 import dequantize_block128
from vllm_omni.diffusion.models.magi2.modeling import (
    EXPERT_BANK_NAMES,
    Magi2Transformer,
)
from vllm_omni.diffusion.models.magi2.parallel import Magi2ParallelGroup

pytestmark = [pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.core_model]

_TEXT_CHANNELS = 40


@pytest.fixture
def musa_platform(monkeypatch):
    platform = SimpleNamespace(is_musa=lambda: True)
    monkeypatch.setattr(weight_loading, "current_omni_platform", platform)
    monkeypatch.setattr(layers_module, "current_omni_platform", platform)
    monkeypatch.setattr(modeling, "current_omni_platform", platform)
    return platform


def _aligned_config(*, offline: bool = False) -> Magi2Config:
    """Small enough for CPU, but every offline-FP8 GEMM shape is block-128 aligned."""

    return Magi2Config(
        num_layers=4,
        hidden_size=128,
        head_dim=32,
        num_heads_q=4,
        num_heads_kv=2,
        video_in_channels=48,
        audio_in_channels=64,
        text_in_channels=_TEXT_CHANNELS,
        intermediate_size=128,
        multimodal_layers=(0, 3),
        num_streams=4,
        moe=Magi2MoEConfig(
            num_heads=1,
            num_experts=2,
            top_k=1,
            route_scale=5.16,
            layers=(1, 2),
            expert_intermediate_size=128,
            shared_expert_intermediate_size=128,
            modality_specific_expert_intermediate_size=128,
            split_merge_intermediate_size=128,
            offline_fp8_block128=offline,
        ),
    )


def _sharded_config(*, offline: bool = True) -> Magi2Config:
    config = _aligned_config(offline=offline)
    return replace(config, moe=replace(config.moe, num_heads=2, split_merge_intermediate_size=256))


def _quantize_block128(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if weight.ndim < 2 or weight.shape[-2] % 128 or weight.shape[-1] % 128:
        raise ValueError(f"test weight is not block-128 aligned: {tuple(weight.shape)}")
    blocks = weight.float().reshape(*weight.shape[:-2], weight.shape[-2] // 128, 128, weight.shape[-1] // 128, 128)
    scale = blocks.abs().amax(dim=(-3, -1)) / 448
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    quantized = (blocks / scale.unsqueeze(-1).unsqueeze(-3)).reshape_as(weight).to(torch.float8_e4m3fn)
    return quantized, scale


def _offline_checkpoint(offline: Magi2Transformer, source: dict[str, torch.Tensor]):
    state: dict[str, torch.Tensor] = {}
    quantized_weights: set[str] = set()
    for name, target in offline.state_dict().items():
        if name.endswith("_scale_inv"):
            continue
        if target.dtype == torch.float8_e4m3fn:
            weight, scale = _quantize_block128(source[name])
            state[name] = weight
            state[f"{name}_scale_inv"] = scale
            quantized_weights.add(name)
        else:
            state[name] = source[name].clone()
    if set(state) != set(offline.state_dict()):
        missing = sorted(set(offline.state_dict()) - set(state))
        extra = sorted(set(state) - set(offline.state_dict()))
        raise AssertionError(f"offline checkpoint mismatch: missing={missing[:4]} extra={extra[:4]}")
    return state, quantized_weights


@torch.no_grad()
def test_offline_fp8_dequantize_block128_matches_block_math():
    generator = torch.Generator().manual_seed(3)
    weight = (torch.randn(256, 128, generator=generator) * 0.3).to(torch.float8_e4m3fn)
    scale = torch.rand(2, 1, generator=generator) + 0.01
    actual = dequantize_block128(weight, scale)
    expected = (weight.float().reshape(2, 128, 1, 128) * scale[:, None, :, None]).reshape(256, 128).to(torch.bfloat16)
    assert actual.dtype == torch.bfloat16
    assert torch.equal(actual, expected)
    with pytest.raises(ValueError, match="scale shape"):
        dequantize_block128(weight, torch.ones(1, 1))
    with pytest.raises(ValueError, match="block-128 aligned"):
        dequantize_block128(torch.zeros(129, 128, dtype=torch.float8_e4m3fn), torch.ones(1, 1))


def test_offline_fp8_config_and_tp_policy_are_musa_only(monkeypatch):
    config = SimpleNamespace(is_checkpoint_fp8_serialized=True, weight_block_size=(128, 128))
    musa = SimpleNamespace(is_musa=lambda: True, is_npu=lambda: False)
    monkeypatch.setattr(weight_loading, "current_omni_platform", musa)
    assert weight_loading.offline_fp8_block128_enabled(config)
    assert weight_loading._quantization_mode(config) == (None, "fp8")
    assert not weight_loading.offline_fp8_block128_enabled(
        SimpleNamespace(is_checkpoint_fp8_serialized=True, weight_block_size=(64, 64))
    )
    assert not weight_loading.offline_fp8_block128_enabled(
        SimpleNamespace(is_checkpoint_fp8_serialized=False, weight_block_size=(128, 128))
    )
    monkeypatch.setattr(weight_loading, "current_omni_platform", SimpleNamespace(is_musa=lambda: False))
    assert not weight_loading.offline_fp8_block128_enabled(config)

    monkeypatch.setattr(weight_loading, "current_omni_platform", musa)
    assert not weight_loading.Magi2WeightsMixin.supports_cpu_load_with_online_quantization(config, torch.device("cpu"))
    od_config = SimpleNamespace(
        parallel_config=DiffusionParallelConfig(tensor_parallel_size=2, data_parallel_size=1),
        quantization_config=config,
    )
    with pytest.raises(ValueError, match="requires tensor parallelism 1"):
        weight_loading.validate_base_weights(od_config)


def test_generic_grouped_layer_has_no_musa_only_options():
    import inspect

    from vllm_omni.diffusion.models.magi2.modeling import Magi2GroupedLinear as GenericLayer

    parameters = inspect.signature(GenericLayer).parameters
    assert "offline_fp8_block128" not in parameters
    assert "w8a8" not in parameters


def test_grouped_layer_factory_rejects_offline_fp8_without_musa(monkeypatch):
    import vllm_omni.diffusion.models.magi2.layers as layers_module

    monkeypatch.setattr(layers_module, "current_omni_platform", SimpleNamespace(is_musa=lambda: False))
    with pytest.raises(ValueError, match="require the MUSA layer"):
        layers_module.make_base_grouped_linear(128, 128, dtype=torch.float8_e4m3fn)


def test_offline_fp8_build_sets_w8a8_config_without_online_flags(musa_platform):
    config = SimpleNamespace(is_checkpoint_fp8_serialized=True, weight_block_size=(128, 128))
    od_config = SimpleNamespace(
        parallel_config=DiffusionParallelConfig(data_parallel_size=1),
        quantization_config=config,
        lora_application="runtime",
    )
    model = weight_loading.build_base_transformer(_aligned_config(), od_config)
    assert model.config.moe.offline_fp8_block128
    assert not model.config.moe.online_fp8 and not model.config.moe.online_mxfp8
    assert model.block.layers[0].attention.linear_qkv.weight.dtype == torch.float8_e4m3fn
    assert model.block.layers[0].attention.linear_proj.weight.dtype == torch.float8_e4m3fn
    assert model.block.layers[0].attention.linear_qkv.w8a8
    assert model.block.layers[0].attention.linear_proj.w8a8
    assert model.block.layers[0].attention.linear_g.weight.dtype == torch.float32
    assert not hasattr(model.block.layers[0].attention.linear_g, "w8a8")
    assert model.block.layers[0].mlp.gate_up_proj.weight.dtype == torch.float8_e4m3fn
    assert not model.block.layers[0].mlp.gate_up_proj.w8a8
    scale = model.block.layers[1].mlp.moe_mlp.W_gate_up_scale_inv
    assert scale.shape == (2, 2, 1)


@torch.no_grad()
def test_offline_fp8_loads_scale_banks_and_matches_dequantized_reference(tmp_path, musa_platform):
    oracle = _oracle(_aligned_config())
    offline = Magi2Transformer(_aligned_config(offline=True)).eval()
    state, quantized_weights = _offline_checkpoint(offline, oracle.state_dict())
    _write_checkpoint(state, str(tmp_path))
    dense = [(name, tensor) for name, tensor in state.items() if name.rpartition(".")[2] not in EXPERT_BANK_NAMES]
    assert offline.load_weights(dense, expert_checkpoint_dir=str(tmp_path)) == set(offline.state_dict())
    for name, target in offline.state_dict().items():
        assert torch.equal(target, state[name]), name

    reference = Magi2Transformer(_aligned_config()).eval()
    dequantized = {}
    for name in reference.state_dict():
        if name in quantized_weights:
            dequantized[name] = dequantize_block128(state[name], state[f"{name}_scale_inv"])
        else:
            dequantized[name] = state[name]
    reference.load_weights(dequantized.items())

    inputs = _inputs(width=128, video_rows=8, audio_rows=4, text_rows=4)
    actual = offline(*inputs)
    expected = reference(*inputs)
    assert actual.shape == expected.shape
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


@torch.no_grad()
@pytest.mark.parametrize("rank", [0, 1])
def test_offline_fp8_sharded_expert_banks_load_local_rows(tmp_path, musa_platform, monkeypatch, rank):
    oracle = Magi2Transformer(_sharded_config(offline=False)).eval()
    _initialize(oracle)
    offline = Magi2Transformer(_sharded_config()).eval()
    state, _ = _offline_checkpoint(offline, oracle.state_dict())
    _write_checkpoint(state, str(tmp_path))

    monkeypatch.setattr(modeling, "get_magi2_ulysses_group", lambda: Magi2ParallelGroup(None, 2, rank))
    sharded = Magi2Transformer(_sharded_config()).eval()
    dense = [(name, tensor) for name, tensor in state.items() if name.rpartition(".")[2] not in EXPERT_BANK_NAMES]
    assert sharded.load_weights(dense, expert_checkpoint_dir=str(tmp_path)) == set(sharded.state_dict())
    for name, target in sharded.state_dict().items():
        expected = state[name].chunk(2)[rank] if name.rpartition(".")[2] in EXPERT_BANK_NAMES else state[name]
        assert torch.equal(target, expected), name


def test_offline_fp8_direct_mmap_adapter_accepts_scale_backed_expert_weights():
    class Owner(nn.Module):
        def __init__(self, with_scale: bool):
            super().__init__()
            self.W_gate_up = nn.Parameter(torch.empty(1, dtype=torch.float8_e4m3fn), requires_grad=False)
            if with_scale:
                self.register_buffer("W_gate_up_scale_inv", torch.empty(1))

    pipeline = nn.Module()
    pipeline.moe = Owner(with_scale=True)
    adapter = _Magi2DirectMmapAdapter(pipeline)
    policy = adapter.policy_for("moe.W_gate_up", torch.empty(1, dtype=torch.float8_e4m3fn))
    assert policy.transform is None

    pipeline.moe = Owner(with_scale=False)
    with pytest.raises(ValueError, match="online FP8 requires loader-generated expert scales"):
        adapter.policy_for("moe.W_gate_up", torch.empty(1, dtype=torch.float8_e4m3fn))


@torch.no_grad()
def test_offline_fp8_grouped_projection_reference_and_attention_dispatch(monkeypatch):
    generator = torch.Generator().manual_seed(17)
    weight = (torch.randn(256, 128, generator=generator) * 0.3).to(torch.float8_e4m3fn)
    scale = torch.rand(2, 1, generator=generator) + 0.01
    x = torch.randn(5, 128, generator=generator).to(torch.bfloat16)
    sizes = [2, 3]
    tp = Magi2ParallelGroup(None, 1, 0)
    dequantized = dequantize_block128(weight, scale)
    expected = torch.cat(
        [
            torch.nn.functional.linear(rows, dequantized[index * 128 : (index + 1) * 128])
            for index, rows in enumerate(x.split(sizes))
        ]
    )

    from vllm_omni.diffusion.models.magi2.layers.musa.grouped_linear import (
        Magi2GroupedLinear as MusaLayer,
    )

    reference = MusaLayer(128, 128, num_modality=2, dtype=torch.float8_e4m3fn, w8a8=False, tp_group=tp)
    with torch.no_grad():
        reference.weight.copy_(weight)
        reference.weight_scale_inv.copy_(scale)
    dense = reference(x, sizes)
    torch.testing.assert_close(dense, expected, rtol=2e-2, atol=2e-2)

    sentinel = torch.full((5, 128), 7.0, dtype=torch.bfloat16)
    monkeypatch.setattr(fp8_ops, "musa_w8a8_grouped_linear", lambda *args, **kwargs: sentinel)
    layer = MusaLayer(128, 128, num_modality=2, dtype=torch.float8_e4m3fn, tp_group=tp)
    with torch.no_grad():
        layer.weight.copy_(weight)
        layer.weight_scale_inv.copy_(scale)
    assert layer(x, sizes) is sentinel


def test_musa_sage_predicates_default_on_without_private_env(monkeypatch):
    q = SimpleNamespace(
        device=SimpleNamespace(type="musa"),
        dtype=torch.bfloat16,
        shape=(16, 4, 128),
    )
    monkeypatch.delenv("MAGI2_DETERMINISTIC", raising=False)
    monkeypatch.setattr(sage_attention_ops, "current_omni_platform", SimpleNamespace(is_musa=lambda: True))
    monkeypatch.setattr(sage_attention_ops, "deterministic", lambda: False)
    assert sage_attention_ops.is_musa_sage_attention_enabled(q)
    monkeypatch.setenv("MAGI2_DETERMINISTIC", "1")
    assert not sage_attention_ops.is_musa_sage_attention_enabled(q)
    monkeypatch.delenv("MAGI2_DETERMINISTIC", raising=False)
    monkeypatch.setattr(sage_attention_ops, "current_omni_platform", SimpleNamespace(is_musa=lambda: False))
    assert not sage_attention_ops.is_musa_sage_attention_enabled(q)

    monkeypatch.setattr(sage_ulysses_ops, "current_omni_platform", SimpleNamespace(is_musa=lambda: True))
    monkeypatch.setattr(sage_ulysses_ops, "HAS_TRITON", True)
    monkeypatch.setattr(sage_ulysses_ops, "deterministic", lambda: False)
    monkeypatch.setattr(sage_ulysses_ops, "_is_musa_mp31_or_newer", lambda device: True)
    assert sage_ulysses_ops.is_musa_sage_ulysses_enabled(q)
    monkeypatch.setenv("MAGI2_DETERMINISTIC", "1")
    assert not sage_ulysses_ops.is_musa_sage_ulysses_enabled(q)
