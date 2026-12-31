# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from safetensors.torch import save_file

import vllm_omni.diffusion.models.magi2.modeling as modeling
import vllm_omni.diffusion.models.magi2.weight_loading as weight_loading
from tests.diffusion.models.magi2.test_magi2_model import (
    _checkpoint_dir,
    _inputs,
    _is_expert_bank,
    _oracle,
    _tiny_config,
    _write_checkpoint,
)
from vllm_omni.diffusion.component_staging import BackingKind, OffloadPlan
from vllm_omni.diffusion.data import DiffusionParallelConfig, uses_rank_local_dp_concurrency
from vllm_omni.diffusion.lora.manager import DiffusionLoRAManager
from vllm_omni.diffusion.model_loader.host_weight_plan import build_checkpoint_mmap_plan
from vllm_omni.diffusion.models.magi2.parallel import Magi2ParallelGroup, get_magi2_replica_group
from vllm_omni.diffusion.models.magi2.pipeline import Magi2VideoPipeline
from vllm_omni.diffusion.models.magi2.weight_loading import build_base_transformer, validate_base_weights
from vllm_omni.lora.capability import resolve_merged_lora_spec
from vllm_omni.lora.request import TensorLoRARequest
from vllm_omni.quantization import build_quant_config
from vllm_omni.quantization.fp8_config import DiffusionFp8Config

pytestmark = [pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.core_model]


def _config(**kwargs):
    kwargs.setdefault("parallel_config", DiffusionParallelConfig(data_parallel_size=1))
    kwargs.setdefault("quantization_config", None)
    return SimpleNamespace(**kwargs)


def _pipeline(model):
    pipeline = Magi2VideoPipeline.__new__(Magi2VideoPipeline)
    nn.Module.__init__(pipeline)
    pipeline.transformer = model
    return pipeline


@torch.no_grad()
def test_online_expert_banks_are_rank_local_and_scale_by_output_row(tmp_path):
    oracle = _oracle()
    state = oracle.state_dict()
    _checkpoint_dir(oracle, str(tmp_path))
    config = _config(quantization_config=build_quant_config({"transformer": {"method": "fp8"}}))
    validate_base_weights(config)
    model = build_base_transformer(_tiny_config(), config).eval()
    dense = [(key, tensor) for key, tensor in state.items() if not _is_expert_bank(key)]
    assert model.load_weights(dense, expert_checkpoint_dir=str(tmp_path)) == set(state)
    for name, value in model.state_dict().items():
        if not _is_expert_bank(name):
            assert torch.equal(value, state[name])
            continue
        assert value.dtype == torch.float8_e4m3fn
        scale = model.get_buffer(f"{name}_scale")
        expected = state[name].float()
        torch.testing.assert_close(scale, expected.abs().amax(-1) / 448)
        torch.testing.assert_close(value.float() * scale[..., None], expected, rtol=0.065, atol=1e-5)
    assert torch.isfinite(model(*_inputs())).all()


def _serialized_fp8_config():
    return _config(quantization_config=build_quant_config({"method": "fp8", "is_checkpoint_fp8_serialized": True}))


@pytest.fixture
def serialized_checkpoint(monkeypatch):
    return _make_serialized_checkpoint(_tiny_config(), monkeypatch)


def _make_serialized_checkpoint(cfg, monkeypatch):
    online = build_base_transformer(cfg, _config(quantization_config=DiffusionFp8Config())).eval()
    online.load_weights(_oracle(cfg).state_dict().items())
    state = online.state_dict()
    for name in online.expert_weight_names():
        state[f"{name}_scale"] = online.get_buffer(f"{name}_scale").clone()
    monkeypatch.setattr(weight_loading.current_omni_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(weight_loading, "load_fp8_bank", lambda *args: pytest.fail("unexpected online quantization"))
    return online, state


@torch.no_grad()
@pytest.mark.parametrize("from_directory", [False, True])
@pytest.mark.parametrize("world_size, rank", [(1, 0), (2, 1), (3, 2)])
def test_serialized_fp8_experts(tmp_path, monkeypatch, serialized_checkpoint, from_directory, world_size, rank):
    online, state = serialized_checkpoint
    config = _serialized_fp8_config()
    if world_size > 1:
        monkeypatch.setattr(modeling, "get_magi2_ulysses_group", lambda: Magi2ParallelGroup(None, world_size, rank))
        config.parallel_config = DiffusionParallelConfig(
            data_parallel_size=1, ulysses_degree=world_size, ulysses_mode="advanced_uaa"
        )
    validate_base_weights(config)
    model = build_base_transformer(_tiny_config(), config).eval()
    assert model.config.moe.offline_fp8_rowwise
    if from_directory:
        _write_checkpoint(state, str(tmp_path))
        dense = ((k, v) for k, v in state.items() if not _is_expert_bank(k.removesuffix("_scale")))
        loaded = model.load_weights(dense, expert_checkpoint_dir=str(tmp_path))
    else:
        loaded = model.load_weights(state.items())
    actual = model.state_dict()
    assert loaded == set(state) == set(actual)
    for name in online.expert_weight_names():
        for key in (name, f"{name}_scale"):
            value = actual[key]
            assert value.dtype == state[key].dtype
            if world_size == 3:
                fill = 1e-12 / 448 if key.endswith("_scale") else 0
                assert torch.equal(value.float(), torch.full_like(value.float(), fill))
            else:
                expected = state[key].chunk(world_size)[rank]
                assert torch.equal(value.view(torch.uint8), expected.view(torch.uint8)), key
    if world_size == 1:
        inputs = _inputs()
        assert torch.equal(model(*inputs), online(*inputs))


@torch.no_grad()
@pytest.mark.parametrize("from_directory", [False, True])
def test_serialized_fp8_partially_padded_rank(tmp_path, monkeypatch, from_directory):
    cfg = _tiny_config()
    cfg = replace(cfg, moe=replace(cfg.moe, num_heads=16, split_merge_intermediate_size=128))
    online, state = _make_serialized_checkpoint(cfg, monkeypatch)
    for i, name in enumerate(online.expert_weight_names(), 1):
        scale = state[f"{name}_scale"]
        scale.copy_(i + torch.arange(scale.numel()).view_as(scale) / scale.numel())

    monkeypatch.setattr(modeling, "get_magi2_ulysses_group", lambda: Magi2ParallelGroup(None, 3, 2))
    config = _serialized_fp8_config()
    config.parallel_config = DiffusionParallelConfig(
        data_parallel_size=1, ulysses_degree=3, ulysses_mode="advanced_uaa"
    )
    model = build_base_transformer(cfg, config).eval()

    def load():
        if from_directory:
            _write_checkpoint(state, str(tmp_path))
            dense = ((k, v) for k, v in state.items() if not _is_expert_bank(k.removesuffix("_scale")))
            return model.load_weights(dense, expert_checkpoint_dir=str(tmp_path))
        return model.load_weights(state.items())

    assert load() == set(state)
    actual = model.state_dict()
    real_heads, padded_heads = 4, 2
    real_rows = real_heads * cfg.moe.num_experts
    padded_rows = padded_heads * cfg.moe.num_experts
    for name in online.expert_weight_names():
        for key in (name, f"{name}_scale"):
            source = state[key]
            fill = 1e-12 / 448 if key.endswith("_scale") else 0
            expected = source.new_full((real_rows + padded_rows, *source.shape[1:]), fill)
            expected[:real_rows].copy_(source[-real_rows:])
            assert torch.equal(actual[key].view(torch.uint8), expected.view(torch.uint8)), key

    state[f"{online.expert_weight_names()[0]}_scale"][-1, -1] = 0
    with pytest.raises(ValueError, match="finite and positive"):
        load()


def test_serialized_fp8_requires_cuda(monkeypatch):
    monkeypatch.setattr(weight_loading.current_omni_platform, "is_cuda", lambda: False)
    with pytest.raises(ValueError, match="CUDA"):
        validate_base_weights(_serialized_fp8_config())


@pytest.mark.parametrize(
    "options",
    [
        {"weight_block_size": [128, 128]},
        {"activation_scheme": "static"},
        {"ignored_layers": ["block"]},
        {"store_dtype": "float16"},
    ],
)
def test_serialized_fp8_rejects_overrides(monkeypatch, options):
    monkeypatch.setattr(weight_loading.current_omni_platform, "is_cuda", lambda: True)
    spec = {"method": "fp8", "is_checkpoint_fp8_serialized": True, **options}
    with pytest.raises(ValueError, match="row-wise FP8"):
        validate_base_weights(_config(quantization_config=build_quant_config(spec)))


def test_serialized_fp8_scope_and_format_guards(monkeypatch):
    spec = {"method": "fp8", "is_checkpoint_fp8_serialized": True}
    with pytest.raises(ValueError, match="only targets"):
        validate_base_weights(_config(quantization_config=build_quant_config({"text_encoder": spec})))
    with pytest.raises(ValueError, match="single expert format"):
        replace(_tiny_config().moe, online_fp8=True, offline_fp8_rowwise=True)
    with pytest.raises(ValueError, match="single expert format"):
        replace(_tiny_config().moe, npu_precision_mode="mxfp8", offline_fp8_rowwise=True)
    platform = SimpleNamespace(is_musa=lambda: True, is_cuda=lambda: False)
    monkeypatch.setattr(weight_loading, "current_omni_platform", platform)
    block = build_quant_config({**spec, "weight_block_size": [128, 128]})
    assert weight_loading._quantization_mode(block) == (None, "fp8")
    with pytest.raises(ValueError, match="CUDA"):
        validate_base_weights(_serialized_fp8_config())


def test_serialized_fp8_rejects_alternate_scale_format(monkeypatch):
    monkeypatch.setattr(weight_loading.current_omni_platform, "is_cuda", lambda: True)
    config = _serialized_fp8_config()
    config.quantization_config.scale_fmt = "ue8m0"
    with pytest.raises(ValueError, match="row-wise FP8"):
        validate_base_weights(config)


def test_serialized_fp8_checkpoint_index(tmp_path, serialized_checkpoint):
    online, state = serialized_checkpoint
    spec = {"transformer": {"method": "fp8", "is_checkpoint_fp8_serialized": True}}
    config = _config(quantization_config=build_quant_config(spec))
    assert Magi2VideoPipeline.supports_cpu_load_with_online_quantization(
        config.quantization_config, torch.device("cuda")
    )
    model = build_base_transformer(_tiny_config(), config)
    scale = online.expert_weight_names()[0] + "_scale"
    _write_checkpoint(state | {scale + "_inv": state[scale].clone()}, str(tmp_path))
    with pytest.raises(ValueError, match="scale_inv"):
        model.load_expert_weights(str(tmp_path))
    del state[scale]
    _write_checkpoint(state, str(tmp_path))
    with pytest.raises(KeyError, match="missing"):
        model.load_expert_weights(str(tmp_path))


def test_serialized_fp8_rejects_invalid_experts(serialized_checkpoint):
    online, state = serialized_checkpoint
    model = build_base_transformer(_tiny_config(), _serialized_fp8_config())
    name = online.expert_weight_names()[0]
    key = f"{name}_scale"
    with pytest.raises(ValueError, match=name):
        model.load_weights((state | {name: state[name].bfloat16()}).items())
    scale = state.pop(key)
    with pytest.raises(ValueError, match="missing"):
        model.load_weights(state.items())
    invalid = [scale[:, :-1], scale.bfloat16()]
    for value in (0, -1, torch.nan, torch.inf):
        bad = scale.clone()
        bad[-1, -1] = value
        invalid.append(bad)
    for bad in invalid:
        state[key] = bad
        with pytest.raises(ValueError, match="scale"):
            model.load_weights(state.items())


@pytest.mark.parametrize("world_size, rank", [(2, 1), (3, 2), (6, 5)])
def test_musa_int4_loads_dense_and_rank_local_experts(tmp_path, monkeypatch, world_size, rank):
    from compressed_tensors.compressors import pack_to_int32
    from compressed_tensors.quantization import DEFAULT_QUANTIZATION_METHOD

    config = _tiny_config()
    config = replace(config, moe=replace(config.moe, expert_intermediate_size=256, split_merge_intermediate_size=512))
    state = modeling.Magi2Transformer(config).state_dict()
    dense = "block.layers.0.attention.linear_proj.weight"
    router = "block.layers.1.mlp.moe_mlp.router.weight"
    expert = "block.layers.1.mlp.moe_mlp.W_down"
    tensors = {name: value for name, value in state.items() if _is_expert_bank(name) and name != expert}
    router_rows = state[router].shape[0]
    router_scale = torch.linspace(1, 2, router_rows, dtype=torch.bfloat16).unsqueeze(-1)
    targets = [name.removesuffix(".weight") for name in (dense, router, expert)]
    base = tmp_path / "base"
    base.mkdir()
    weight_spec = {"num_bits": 4, "type": "int", "strategy": "group", "group_size": 128, "symmetric": True}
    spec = {
        "quant_method": DEFAULT_QUANTIZATION_METHOD,
        "format": "pack-quantized",
        "config_groups": {"group_0": {"targets": targets, "weights": weight_spec}},
    }
    (base / "config.json").write_text(json.dumps({"quantization_config": spec}))
    for name, module in zip((dense, router, expert), targets):
        shape = state[name].shape
        codes = torch.tensor([-8, 7], dtype=torch.int8).repeat(shape[-1] // 2).expand(shape).clone()
        scale = torch.ones(*shape[:-1], shape[-1] // 128, dtype=torch.bfloat16)
        if name == router:
            scale = router_scale
        elif name == expert:
            codes[..., 128:] = torch.tensor([-1, -8], dtype=torch.int8).repeat(64)
            scale[12:, ..., 1] = 2
        tensors[f"{module}.weight_packed"] = pack_to_int32(codes, 4)
        tensors[f"{module}.weight_scale"] = scale
        tensors[f"{module}.weight_shape"] = torch.tensor(shape)
    save_file(tensors, base / "model.safetensors")
    index = {"weight_map": dict.fromkeys(tensors, "model.safetensors")}
    (base / modeling.CHECKPOINT_INDEX_FILE).write_text(json.dumps(index))

    monkeypatch.setattr(modeling, "get_magi2_ulysses_group", lambda: Magi2ParallelGroup(None, world_size, rank))
    monkeypatch.setattr(
        weight_loading, "current_omni_platform", SimpleNamespace(is_musa=lambda: True, is_npu=lambda: False)
    )
    parallel = DiffusionParallelConfig(data_parallel_size=1, ulysses_degree=world_size, ulysses_mode="advanced_uaa")
    od_config = _config(
        model=str(tmp_path),
        parallel_config=parallel,
        dtype=torch.bfloat16,
        enable_distributed_layerwise_offload=True,
        dlo_use_allgather=False,
    )
    model = build_base_transformer(config, od_config)
    checkpoint = model.int4_checkpoint
    assert checkpoint is not None
    plan = checkpoint.offload_plan(OffloadPlan())
    assert plan.component_backing["transformer"] is BackingKind.PINNED
    pipeline = _pipeline(model)
    pipeline.checkpoint_root = str(tmp_path)
    pipeline._flashinfer_packed = False
    pipeline._moe_precision = None
    pipeline._offload_plan = plan
    pipeline._parallel_group = Magi2ParallelGroup(None, world_size, rank)
    ordinary = {key: value for key, value in state.items() if key not in (dense, router) and not _is_expert_bank(key)}
    assert set(checkpoint.dense_keys) == {
        f"{module}.{part}" for module in targets[:2] for part in ("weight_packed", "weight_scale", "weight_shape")
    }
    ordinary.update((key, tensors[key]) for key in reversed(checkpoint.dense_keys))
    loaded = pipeline.load_weights((f"transformer.{name}", value) for name, value in ordinary.items())
    assert loaded == {f"transformer.{name}" for name in state}
    weights = model.state_dict()
    expected = torch.tensor([-8, 7] * 64, dtype=torch.bfloat16)
    assert torch.equal(weights[dense], expected.expand_as(weights[dense]))
    assert weights[router].dtype == torch.float32
    assert weights[router].shape == (24 if world_size == 2 else 36, 128)
    assert torch.equal(weights[router][:router_rows], router_scale.float() * expected.float())
    assert not torch.count_nonzero(weights[router][router_rows:])
    if world_size == 2:
        row = torch.cat((expected, torch.tensor([-2, -16] * 64, dtype=torch.bfloat16)))
        assert torch.equal(weights[expert], row.expand_as(weights[expert]))
    else:
        assert not torch.count_nonzero(weights[expert])
    with pytest.raises(ValueError, match="duplicate"):
        pipeline.load_weights([(f"transformer.{dense}", state[dense])])
    with pytest.raises(ValueError, match="Incomplete"):
        pipeline.load_weights([(f"transformer.{targets[0]}.weight_shape", torch.tensor(state[dense].shape))])
    tensors[f"{expert}.weight_shape"] += 1
    save_file(tensors, base / "model.safetensors")
    with pytest.raises(ValueError, match="weight_shape"):
        pipeline.load_weights([])
    del index["weight_map"][f"{expert}.weight_scale"]
    (base / modeling.CHECKPOINT_INDEX_FILE).write_text(json.dumps(index))
    with pytest.raises(ValueError, match="same shard"):
        build_base_transformer(config, od_config)


def test_check_source_geometry_before_expert_partitioning(monkeypatch):
    state = _oracle().state_dict()
    monkeypatch.setattr(modeling, "get_magi2_ulysses_group", lambda: Magi2ParallelGroup(None, 2, 0))
    model = modeling.Magi2Transformer(_tiny_config())
    name = next(key for key in state if _is_expert_bank(key))
    with pytest.raises(ValueError, match="global expert rows"):
        model.load_weights([(name, state[name][:12])])
    with pytest.raises(ValueError, match="duplicate"):
        model.load_weights([(name, state[name]), ("transformer." + name, state[name])])


@pytest.mark.parametrize("world_size, rank", [(2, 1), (3, 2), (6, 5)])
def test_dlo_direct_mmap_binds_only_local_expert_rows(tmp_path, monkeypatch, world_size, rank):
    checkpoint = _oracle()
    directory = tmp_path / "base"
    directory.mkdir()
    _checkpoint_dir(checkpoint, str(directory))
    monkeypatch.setattr(modeling, "get_magi2_ulysses_group", lambda: Magi2ParallelGroup(None, world_size, rank))
    parallel = DiffusionParallelConfig(data_parallel_size=1, ulysses_degree=world_size, ulysses_mode="advanced_uaa")
    with torch.device("meta"):
        model = modeling.Magi2Transformer(_tiny_config(), parallel_config=parallel)
    model.requires_grad_(False)
    pipeline = _pipeline(model)
    source = SimpleNamespace(model_or_path=str(tmp_path), subfolder="base", revision=None, prefix="transformer.")
    result = build_checkpoint_mmap_plan(
        pipeline,
        dit_modules=(("transformer", model),),
        sources=(source,),
        model_path=str(tmp_path),
        tensor_parallel_size=1,
        use_hsdp=False,
        online_quantization=False,
    )
    assert result.plan is not None, result.fallback_reason
    state = checkpoint.state_dict()
    ordinary = modeling.Magi2Transformer(_tiny_config(), parallel_config=parallel)
    ordinary.load_weights(
        [(k, v) for k, v in state.items() if not _is_expert_bank(k)], expert_checkpoint_dir=str(directory)
    )
    for key, expected in ordinary.state_dict().items():
        transform = result.plan.bindings[f"transformer.{key}"].transform
        actual = transform(state[key]) if transform else state[key]
        assert torch.equal(actual, expected), key
        if _is_expert_bank(key):
            if world_size == 2:
                assert torch.equal(actual, state[key].chunk(2)[rank])
            else:
                assert not torch.count_nonzero(actual)


def test_hsdp_ignores_sp_shards_and_unselected_blocks():
    model = _oracle()
    model.configure_hsdp(shard_layers=2, local_experts=True)
    assert model._hsdp_ignored_modules == ["block.layers.1.mlp.moe_mlp", "block.layers.2", "block.layers.3"]
    model.configure_hsdp(shard_layers=-1, local_experts=False)
    assert not model._hsdp_ignored_modules
    with pytest.raises(ValueError, match="layer count"):
        model.configure_hsdp(shard_layers=0, local_experts=False)


@pytest.mark.parametrize(
    ("settings", "reason"),
    [
        (dict(enable_distributed_layerwise_offload=True), "rank-local"),
        (
            dict(
                quantization_config=DiffusionFp8Config(),
                parallel_config=SimpleNamespace(use_hsdp=True, sequence_parallel_size=1),
                hsdp_weight_load_strategy="pre_sharded",
            ),
            "unquantized",
        ),
        (dict(quantization_config=DiffusionFp8Config(ignored_layers=["layer"])), "ignored"),
        (dict(lora_application="merged", enable_layerwise_offload=True), "merged LoRA"),
        (dict(lora_path="adapter"), "merged"),
        (dict(lora_application="merged", enable_moe_lora=True), "routed expert banks"),
        (dict(quantization_config=build_quant_config({"text_encoder": {"method": "fp8"}})), "only targets"),
        (dict(parallel_config=SimpleNamespace(use_hsdp=True, sequence_parallel_size=1)), "pre_sharded"),
    ],
)
def test_unsafe_ownership_combinations_are_rejected(settings, reason):
    with pytest.raises(ValueError, match=reason):
        validate_base_weights(_config(**settings))


@torch.no_grad()
def test_merged_lora_native_grouped_projection_round_trip(monkeypatch):
    monkeypatch.setattr("vllm.lora.lora_model.PIN_MEMORY", False)
    monkeypatch.setattr("vllm.distributed.parallel_state._TP", SimpleNamespace(world_size=1, rank_in_group=0))
    oracle = _oracle()
    config = _config(lora_application="merged")
    validate_base_weights(config)
    model = build_base_transformer(_tiny_config(), config).eval()
    model.load_weights(oracle.state_dict().items())
    pipeline = _pipeline(model)
    with pytest.raises(ValueError, match="lora_application=merged"):
        pipeline._validate_diffusion_lora_load()
    pipeline.od_config = config
    spec = resolve_merged_lora_spec(pipeline, require_protocol=True)
    assert spec.components == ("transformer",)
    inputs = _inputs()
    reference = oracle(*inputs)
    assert torch.equal(model(*inputs), reference)
    name = "transformer.block.layers.0.attention.linear_qkv"
    layer = pipeline.get_submodule(name)
    original = layer.weight.clone()
    a = torch.ones(1, original.shape[1], dtype=torch.float32)
    b = torch.full((original.shape[0], 1), 0.125, dtype=torch.float32)
    manager = DiffusionLoRAManager(pipeline, torch.device("cpu"), torch.bfloat16, lora_application="merged")
    request = TensorLoRARequest(
        "projection",
        1,
        "tensor",
        lora_tensors={f"base_model.model.{name}.lora_A.weight": a, f"base_model.model.{name}.lora_B.weight": b},
        peft_config={"r": 1, "lora_alpha": 1, "target_modules": ["linear_qkv"]},
    )
    manager.merge_adapter(request)
    assert torch.equal(layer.weight, (original.float() + b @ a).bfloat16())
    assert not torch.equal(model(*inputs), reference)
    assert manager.remove_adapter(1)
    assert torch.equal(model(*inputs), reference)


def _check_tp_merged_projection(rank, oracle):
    """Merging sliced factors must equal slicing the fully updated checkpoint."""
    parallel = DiffusionParallelConfig(tensor_parallel_size=2, data_parallel_size=1)
    config = _config(parallel_config=parallel, lora_application="merged")
    validate_base_weights(config)
    tp = SimpleNamespace(world_size=2, rank_in_group=rank, device_group=dist.group.WORLD)
    with patch("vllm.distributed.parallel_state._TP", tp), patch("vllm.lora.lora_model.PIN_MEMORY", False):
        model = build_base_transformer(_tiny_config(), config).eval()
        checkpoint = oracle.state_dict()
        model.load_weights(checkpoint.items())
        pipeline = _pipeline(model)
        pipeline.od_config = config
        manager = DiffusionLoRAManager(pipeline, torch.device("cpu"), torch.bfloat16, lora_application="merged")
        updated, factors = dict(checkpoint), {}
        targets = ["attention.linear_qkv", "attention.linear_proj", "mlp.gate_up_proj", "mlp.down_proj"]
        generator = torch.Generator().manual_seed(23)
        for target in targets:
            name = f"block.layers.0.{target}"
            weight = checkpoint[name + ".weight"]
            a = torch.randn(2, weight.shape[1], generator=generator) / 4
            b = torch.randn(weight.shape[0], 2, generator=generator) / 4
            factors[f"base_model.model.transformer.{name}.lora_A.weight"] = a
            factors[f"base_model.model.transformer.{name}.lora_B.weight"] = b
            updated[name + ".weight"] = (weight.float() + b @ a).bfloat16()
        peft = {"r": 2, "lora_alpha": 2, "target_modules": [key.split(".")[-1] for key in targets]}
        manager.merge_adapter(TensorLoRARequest("tp", 1, "tensor", lora_tensors=factors, peft_config=peft))
        expected = modeling.Magi2Transformer(_tiny_config(), parallel_config=parallel).eval()
        expected.load_weights(updated.items())
        target_state = expected.state_dict()
        for name, param in model.state_dict().items():
            assert torch.equal(param, target_state[name]), name
        inputs = _inputs()
        assert torch.equal(model(*inputs), expected(*inputs))


def _weights_worker(rank: int, rendezvous: str, root: str):
    from vllm.config import LoadConfig

    from vllm_omni.diffusion.distributed import hsdp
    from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
    from vllm_omni.diffusion.offloader.module_collector import PipelineModules

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        world = SimpleNamespace(world_size=2, rank_in_group=rank)
        with (
            patch.object(hsdp, "get_world_group", return_value=world),
            patch.object(hsdp, "current_omni_platform", SimpleNamespace(device_type="cpu")),
            torch.no_grad(),
        ):
            oracle = _oracle()
            for dp in (False, True):
                parallel = DiffusionParallelConfig(
                    use_hsdp=True, hsdp_shard_size=2, hsdp_data_parallel=dp, data_parallel_size=1
                )
                parallel.resolve_data_parallel_size(2)
                config = _config(
                    model=root,
                    parallel_config=parallel,
                    hsdp_weight_load_strategy="pre_sharded",
                    num_weight_load_threads=1,
                )
                validate_base_weights(config)
                assert uses_rank_local_dp_concurrency(config) == dp
                replica = get_magi2_replica_group(parallel.data_parallel_size)
                assert (replica.world_size, replica.rank) == ((1, 0) if dp else (2, rank))
                model = build_base_transformer(_tiny_config(), config).eval().requires_grad_(False)
                pipeline = _pipeline(model)
                loader = DiffusersPipelineLoader(LoadConfig(), config)
                pipeline.weights_sources = [
                    loader.ComponentSource(model_or_path=root, subfolder="base", revision=None, prefix="transformer.")
                ]
                modules = PipelineModules([model], ["transformer"], [], [], [])
                options = hsdp.HSDPInferenceConfig(enabled=True, hsdp_shard_size=2)
                loader._load_model_with_pre_sharded_hsdp(pipeline, modules, options, torch.device("cpu"))
                bank = model.block.layers[1].mlp.moe_mlp.W_gate_up.to_local()
                assert torch.equal(bank, oracle.block.layers[1].mlp.moe_mlp.W_gate_up.chunk(2)[rank])
                inputs = _inputs()
                if dp:
                    inputs[0].add_(rank)
                assert torch.equal(model(*inputs), oracle(*inputs))
            for quant in (None, DiffusionFp8Config()):
                parallel = DiffusionParallelConfig(use_hsdp=True, ulysses_degree=2, data_parallel_size=1)
                config = _config(parallel_config=parallel, quantization_config=quant)
                validate_base_weights(config)
                local = Magi2ParallelGroup(dist.group.WORLD, 2, rank)
                with patch.object(modeling, "get_magi2_ulysses_group", return_value=local):
                    model = build_base_transformer(_tiny_config(), config).eval().requires_grad_(False)
                model.load_weights(oracle.state_dict().items())
                inputs = _inputs()
                reference = model(*inputs)
                bank = model.block.layers[1].mlp.moe_mlp.W_gate_up
                hsdp.apply_hsdp_to_model(model, options, torch.device("cpu"))
                assert model.block.layers[1].mlp.moe_mlp.W_gate_up is bank
                assert torch.equal(model(*inputs), reference)
            _check_tp_merged_projection(rank, oracle)
    finally:
        dist.destroy_process_group()


def test_distributed_weight_placement_and_merged_projections(tmp_path):
    directory = tmp_path / "base"
    directory.mkdir()
    _checkpoint_dir(_oracle(), str(directory))
    torch.multiprocessing.spawn(_weights_worker, args=((tmp_path / "rendezvous").as_uri(), str(tmp_path)), nprocs=2)


def test_online_fp8_rank_local_offload_keeps_expert_scales():
    config = _config(
        quantization_config=DiffusionFp8Config(), enable_distributed_layerwise_offload=True, dlo_use_allgather=False
    )
    validate_base_weights(config)
    assert Magi2VideoPipeline.supports_cpu_load_with_online_quantization(
        config.quantization_config, torch.device("cuda")
    )
    model = build_base_transformer(_tiny_config(), config)
    model.load_weights(_oracle().state_dict().items())
    _check_fp8_offload(model)


def _check_fp8_offload(model):
    from vllm_omni.diffusion.offloader.distributed_layerwise_backend import DistributedLayerwiseOffloadHook

    block = model.block.layers[1]
    params, buffers = dict(block.named_parameters()), dict(block.named_buffers())
    shards, metadata = DistributedLayerwiseOffloadHook._shard_and_pin(params, buffers, 1, 0, False)
    tensors = {**params, **buffers}
    assert torch.float8_e4m3fn in shards
    assert "mlp.moe_mlp.W_gate_up_scale" in buffers
    assert "mlp.moe_mlp.W_down_scale" in buffers
    for dtype, items in metadata.items():
        for item in items:
            restored = shards[dtype].as_strided(item["shape"], item["stride"], item["offset"])
            expected = tensors[item["name"]]
            assert torch.equal(restored.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8))


@pytest.mark.parametrize("serialized_fp8", [False, True])
def test_online_experts_require_ordinary_loader_even_with_matching_fp8_keys(tmp_path, serialized_fp8):
    config = _config(quantization_config=build_quant_config({"transformer": {"method": "fp8"}}))
    model = build_base_transformer(_tiny_config(), config).eval().requires_grad_(False)
    directory = tmp_path / "base"
    directory.mkdir()
    _checkpoint_dir(model if serialized_fp8 else _oracle(), str(directory))
    _check_mmap_fallback(tmp_path, model)
    if serialized_fp8:
        with pytest.raises(ValueError, match="BF16 checkpoint rows"):
            model.load_expert_weights(str(directory))


def test_serialized_fp8_offload_uses_ordinary_loader(tmp_path, monkeypatch, serialized_checkpoint):
    _, state = serialized_checkpoint
    config = _serialized_fp8_config()
    monkeypatch.setattr(modeling, "get_magi2_ulysses_group", lambda: Magi2ParallelGroup(None, 2, 1))
    config.parallel_config = DiffusionParallelConfig(data_parallel_size=1, ulysses_degree=2)
    config.enable_distributed_layerwise_offload = True
    config.dlo_use_allgather = False
    validate_base_weights(config)
    model = build_base_transformer(_tiny_config(), config).eval().requires_grad_(False)
    directory = tmp_path / "base"
    directory.mkdir()
    _write_checkpoint(state, str(directory))
    _check_mmap_fallback(tmp_path, model, "serialized FP8 expert scales")
    dense = ((k, v) for k, v in state.items() if not _is_expert_bank(k.removesuffix("_scale")))
    model.load_weights(dense, expert_checkpoint_dir=str(directory))
    for name in model.expert_weight_names():
        assert torch.equal(model.state_dict()[name].view(torch.uint8), state[name].chunk(2)[1].view(torch.uint8))
    _check_fp8_offload(model)


def _check_mmap_fallback(tmp_path, model, reason="online FP8 requires loader-generated expert scales"):
    source = SimpleNamespace(model_or_path=str(tmp_path), subfolder="base", revision=None, prefix="transformer.")
    result = build_checkpoint_mmap_plan(
        _pipeline(model),
        dit_modules=(("transformer", model),),
        sources=(source,),
        model_path=str(tmp_path),
        tensor_parallel_size=1,
        use_hsdp=False,
        online_quantization=False,
    )
    assert result.plan is None
    assert reason in result.fallback_reason
