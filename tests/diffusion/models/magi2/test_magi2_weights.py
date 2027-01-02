# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from safetensors.torch import save_file
from vllm.config.weight_transfer import WeightTransferConfig

import vllm_omni.diffusion.models.magi2.modeling as modeling
import vllm_omni.diffusion.models.magi2.weight_loading as weight_loading
import vllm_omni.diffusion.worker.diffusion_worker as diffusion_worker
from tests.diffusion.models.magi2.test_magi2_model import (
    _checkpoint_dir,
    _inputs,
    _is_expert_bank,
    _oracle,
    _tiny_config,
)
from vllm_omni.diffusion.component_staging import BackingKind, OffloadPlan
from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniSleepTask, uses_rank_local_dp_concurrency
from vllm_omni.diffusion.lora.manager import DiffusionLoRAManager
from vllm_omni.diffusion.model_loader.host_weight_plan import build_checkpoint_mmap_plan
from vllm_omni.diffusion.model_loader.weight_reload import prepare_model_for_weight_reload
from vllm_omni.diffusion.models.magi2.lora import Magi2MergedProjection
from vllm_omni.diffusion.models.magi2.parallel import Magi2ParallelGroup, get_magi2_replica_group
from vllm_omni.diffusion.models.magi2.pipeline import Magi2VideoPipeline, _Magi2StagedComponent
from vllm_omni.diffusion.models.magi2.weight_loading import build_base_transformer, validate_base_weights
from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker
from vllm_omni.engine.stage_init_utils import validate_diffusion_stage_sleep
from vllm_omni.lora.capability import resolve_merged_lora_spec
from vllm_omni.lora.request import TensorLoRARequest
from vllm_omni.lora.weight_transfer import MergedLoRAIPCUpdateInfo, MergedLoRAIPCWeightTransferEngine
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
    from vllm_omni.diffusion.offloader.distributed_layerwise_backend import DistributedLayerwiseOffloadHook

    config = _config(
        quantization_config=DiffusionFp8Config(), enable_distributed_layerwise_offload=True, dlo_use_allgather=False
    )
    validate_base_weights(config)
    assert Magi2VideoPipeline.supports_cpu_load_with_online_quantization(
        config.quantization_config, torch.device("cuda")
    )
    model = build_base_transformer(_tiny_config(), config)
    model.load_weights(_oracle().state_dict().items())
    block = model.block.layers[1]
    params, buffers = dict(block.named_parameters()), dict(block.named_buffers())
    shards, metadata = DistributedLayerwiseOffloadHook._shard_and_pin(params, buffers, 1, 0, False)
    tensors = {**params, **buffers}
    assert torch.float8_e4m3fn in shards
    assert "mlp.moe_mlp.W_gate_up_scale" in buffers
    for dtype, items in metadata.items():
        for item in items:
            restored = shards[dtype].as_strided(item["shape"], item["stride"], item["offset"])
            assert torch.equal(restored.float(), tensors[item["name"]].float())


@pytest.mark.parametrize("serialized_fp8", [False, True])
def test_online_experts_require_ordinary_loader_even_with_matching_fp8_keys(tmp_path, serialized_fp8):
    config = _config(quantization_config=build_quant_config({"transformer": {"method": "fp8"}}))
    model = build_base_transformer(_tiny_config(), config).eval().requires_grad_(False)
    directory = tmp_path / "base"
    directory.mkdir()
    _checkpoint_dir(model if serialized_fp8 else _oracle(), str(directory))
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
    assert "expert scales" in result.fallback_reason
    if serialized_fp8:
        with pytest.raises(ValueError, match="BF16 checkpoint rows"):
            model.load_expert_weights(str(directory))


def _reload_od_config(**kwargs):
    kwargs.setdefault("parallel_config", DiffusionParallelConfig(data_parallel_size=1))
    kwargs.setdefault("quantization_config", None)
    kwargs.setdefault("lora_application", "merged")
    kwargs.setdefault("weight_transfer_config", {"backend": "omni_lora_ipc"})
    kwargs.setdefault("cache_backend", "none")
    kwargs.setdefault("enable_cpu_offload", False)
    kwargs.setdefault("enable_layerwise_offload", False)
    kwargs.setdefault("enable_distributed_layerwise_offload", False)
    return SimpleNamespace(**kwargs)


def test_weight_reload_preparation_and_guards(monkeypatch):
    monkeypatch.setattr("vllm.distributed.parallel_state._TP", SimpleNamespace(world_size=1, rank_in_group=0))
    assert Magi2VideoPipeline.supports_weight_reload is True
    assert Magi2VideoPipeline.supports_dense_weight_reload is False
    od_config = _reload_od_config()
    validate_base_weights(od_config)
    model = build_base_transformer(_tiny_config(), od_config).eval()
    pipeline = _pipeline(model)
    pipeline.od_config = od_config
    staged_modules = ("text_encoder", "image_vae", "video_decoder", "audio_vae")
    for attr in staged_modules:
        setattr(pipeline, attr, _Magi2StagedComponent(nn.Linear(4, 4, bias=False), "cuda:0", pin_memory=False))

    recorded = []
    monkeypatch.setattr(
        "vllm_omni.diffusion.model_loader.weight_reload.record_metadata_for_reloading",
        lambda m: recorded.append(m),
    )
    prepare_model_for_weight_reload(pipeline, od_config, torch.device("meta"))
    assert pipeline._omni_weight_reload_prepared is True
    assert recorded == []
    spec = resolve_merged_lora_spec(pipeline, stage="diffusion", require_protocol=True)
    assert spec.components == ("transformer",)
    for attr in staged_modules:
        staged = getattr(pipeline, attr)
        for param in staged.module.parameters():
            assert param.device.type == "cpu"

    for backend in ("ipc", "nccl"):
        bad_cfg = _reload_od_config(lora_application="runtime", weight_transfer_config={"backend": backend})
        with pytest.raises(ValueError, match="omni_lora_ipc"):
            validate_base_weights(bad_cfg)
        with pytest.raises(ValueError, match="adapter-only weight reloading"):
            prepare_model_for_weight_reload(pipeline, bad_cfg, torch.device("cpu"))

    with pytest.raises(ValueError, match="cache_backend"):
        validate_base_weights(_reload_od_config(cache_backend="cache_dit"))
    with pytest.raises(ValueError, match="cache_backend"):
        prepare_model_for_weight_reload(pipeline, _reload_od_config(cache_backend="cache_dit"), torch.device("cpu"))
    with pytest.raises(ValueError, match="unquantized"):
        prepare_model_for_weight_reload(
            pipeline, _reload_od_config(quantization_config=DiffusionFp8Config()), torch.device("cpu")
        )
    with pytest.raises(ValueError, match="HSDP"):
        prepare_model_for_weight_reload(
            pipeline,
            _reload_od_config(parallel_config=DiffusionParallelConfig(data_parallel_size=1, use_hsdp=True)),
            torch.device("cpu"),
        )


@pytest.mark.parametrize(
    ("lora_application", "weight_transfer_config"),
    [
        ("merged", {"backend": "ipc"}),
        ("merged", {"backend": "nccl"}),
        ("merged", {}),
        ("merged", WeightTransferConfig(backend="ipc")),
        ("merged", WeightTransferConfig(backend="nccl")),
        ("runtime", {"backend": "omni_lora_ipc"}),
        ("startup-merge", {"backend": "omni_lora_ipc"}),
        ("runtime", WeightTransferConfig(backend="omni_lora_ipc")),
        ("startup-merge", WeightTransferConfig(backend="omni_lora_ipc")),
    ],
)
def test_adapter_only_weight_reload_rejects_half_invalid_configs(monkeypatch, lora_application, weight_transfer_config):
    monkeypatch.setattr("vllm.distributed.parallel_state._TP", SimpleNamespace(world_size=1, rank_in_group=0))
    od_config = _reload_od_config(
        lora_application=lora_application,
        weight_transfer_config=weight_transfer_config,
    )
    model = build_base_transformer(_tiny_config(), _reload_od_config(lora_application="merged")).eval()
    pipeline = _pipeline(model)
    pipeline.od_config = od_config

    with pytest.raises(ValueError):
        validate_base_weights(od_config)
    with pytest.raises(ValueError):
        prepare_model_for_weight_reload(pipeline, od_config, torch.device("cpu"))
    assert not getattr(pipeline, "_omni_weight_reload_prepared", False)

    worker = object.__new__(DiffusionWorker)
    worker.weight_transfer_engine = None
    worker.lora_manager = None
    worker.device = torch.device("cpu")
    worker.od_config = od_config
    wt_obj = (
        weight_transfer_config
        if isinstance(weight_transfer_config, WeightTransferConfig)
        else WeightTransferConfig(backend=weight_transfer_config.get("backend", "ipc"))
    )
    worker.vllm_config = SimpleNamespace(
        weight_transfer_config=wt_obj,
        parallel_config=None,
        model_config=None,
        lora_config=None,
    )
    worker.model_runner = SimpleNamespace(pipeline=pipeline)
    worker.init_lora_manager = MagicMock()
    with pytest.raises(RuntimeError, match="no weight-reload metadata"):
        worker._init_weight_transfer_engine()
    assert worker.weight_transfer_engine is None


@pytest.mark.parametrize(
    "weight_transfer_config",
    [
        {"backend": "omni_lora_ipc"},
        WeightTransferConfig(backend="omni_lora_ipc"),
    ],
)
def test_adapter_only_weight_reload_accepts_omni_lora_ipc_with_merged_lora(monkeypatch, weight_transfer_config):
    monkeypatch.setattr("vllm.distributed.parallel_state._TP", SimpleNamespace(world_size=1, rank_in_group=0))
    od_config = _reload_od_config(
        lora_application="merged",
        weight_transfer_config=weight_transfer_config,
    )
    validate_base_weights(od_config)
    model = build_base_transformer(_tiny_config(), od_config).eval()
    pipeline = _pipeline(model)
    pipeline.od_config = od_config

    recorded = []
    monkeypatch.setattr(
        "vllm_omni.diffusion.model_loader.weight_reload.record_metadata_for_reloading",
        lambda m: recorded.append(m),
    )
    prepare_model_for_weight_reload(pipeline, od_config, torch.device("cpu"))
    assert pipeline._omni_weight_reload_prepared is True
    assert recorded == []


@pytest.mark.parametrize("stub_kind", ["namespace", "module"])
def test_load_weights_on_stubs_without_initial_weights_flag_reaches_dlo_guard(stub_kind):
    plan = OffloadPlan(retain_resident_storage=True)
    controller = SimpleNamespace(has_resident_layers=True)
    if stub_kind == "namespace":
        stub = SimpleNamespace(_offload_plan=plan, _dlo_residency_controller=controller)
    else:
        stub = nn.Module()
        stub._offload_plan = plan
        stub._dlo_residency_controller = controller
    with pytest.raises(RuntimeError, match="Disable DLO"):
        Magi2VideoPipeline.load_weights(stub, ())


@pytest.mark.parametrize("level", [0, 1, 2, 3, True])
def test_magi2_sleep_only_allows_level1_and_xpu_encoder_swap_guard(tmp_path, monkeypatch, level):
    (tmp_path / "base").mkdir()
    (tmp_path / "base" / "model.safetensors.index.json").write_text("{}")
    (tmp_path / "turbo_vae").mkdir()
    (tmp_path / "turbo_vae" / "model.safetensors").write_bytes(b"")

    class _CustomMagiSubclass(Magi2VideoPipeline):
        pass

    stage_cfgs = [
        SimpleNamespace(
            diffusion_config=SimpleNamespace(
                model_class_name="Magi2VideoPipeline",
                additional_config={},
                custom_pipeline_args={},
            )
        ),
        SimpleNamespace(
            model_config=SimpleNamespace(model_arch="Magi2VideoPipeline", model=None),
            diffusion_config=SimpleNamespace(
                model_class_name=None,
                additional_config={},
                custom_pipeline_args={},
            ),
        ),
        SimpleNamespace(
            model_config=SimpleNamespace(model_arch=None, model=str(tmp_path)),
            diffusion_config=SimpleNamespace(
                model_class_name=None,
                additional_config={},
                custom_pipeline_args={},
            ),
        ),
        SimpleNamespace(
            diffusion_config=SimpleNamespace(
                model_class_name="FluxPipeline",
                additional_config={},
                custom_pipeline_args={"pipeline_class": "vllm_omni.diffusion.models.magi2.pipeline.Magi2VideoPipeline"},
            )
        ),
        SimpleNamespace(
            diffusion_config=SimpleNamespace(
                model_class_name="FluxPipeline",
                additional_config={},
                custom_pipeline_args={"pipeline_class": _CustomMagiSubclass},
            )
        ),
    ]
    for stage_cfg in stage_cfgs:
        if not isinstance(level, bool) and level == 1:
            validate_diffusion_stage_sleep(stage_cfg, level=level)
        else:
            with pytest.raises(ValueError, match="sleep\\(level="):
                validate_diffusion_stage_sleep(stage_cfg, level=level)

    monkeypatch.setattr("vllm.distributed.parallel_state._TP", SimpleNamespace(world_size=1, rank_in_group=0))
    od_config = _reload_od_config(enable_sleep_mode=True)
    model = build_base_transformer(_tiny_config(), od_config).eval()
    pipeline = _pipeline(model)
    pipeline.od_config = od_config
    pipeline._keep_encoder = False
    pipeline._hsdp_dp = False

    monkeypatch.setattr(
        "vllm_omni.diffusion.models.magi2.pipeline.current_omni_platform",
        SimpleNamespace(is_xpu=lambda: True),
    )
    assert pipeline._make_room_for_encoder() is None

    fake_alloc = MagicMock()
    fake_alloc.get_current_usage.return_value = 1024
    fake_platform = SimpleNamespace(
        get_free_memory=lambda *a, **k: 10**9,
        empty_cache=lambda: None,
        synchronize=lambda: None,
        get_device_total_memory=lambda *a, **k: 2 * 10**9,
        get_device_name=lambda: "FakeGPU",
    )
    monkeypatch.setattr(diffusion_worker, "_get_mem_allocator_instance", lambda: fake_alloc)
    monkeypatch.setattr(diffusion_worker, "current_omni_platform", fake_platform)
    monkeypatch.setattr(diffusion_worker, "_all_gather_rank_values", lambda val: [val])

    worker = object.__new__(DiffusionWorker)
    worker.rank = 0
    worker.stage_id = 0
    worker.device = torch.device("cpu")
    worker.od_config = od_config
    worker.model_runner = SimpleNamespace(
        pipeline=pipeline,
        offload_backend=None,
        _kv_receive_progress=None,
        release_captured_graphs=lambda: None,
    )
    if not isinstance(level, bool) and level == 1:
        ack = worker.handle_sleep_task(OmniSleepTask(task_id="sleep-1", level=1))
        assert ack is not None
        assert ack.status == "SUCCESS"
        fake_alloc.sleep.assert_called_once_with(offload_tags=("weights",))
        assert worker._sleep_discarded_weights is False
    else:
        with pytest.raises(ValueError):
            worker._sleep(level=level)
        fake_alloc.sleep.assert_not_called()

        ack = worker.handle_sleep_task(OmniSleepTask(task_id=f"sleep-{level}", level=level))
        assert ack is not None
        assert ack.status == "ERROR"
        fake_alloc.sleep.assert_not_called()
        assert worker._sleep_discarded_weights is False


@pytest.mark.parametrize(
    ("lora_application", "with_wte"),
    [("merged", True), ("merged", False), ("runtime", False)],
)
@torch.no_grad()
def test_post_init_dense_weight_reload_fails_closed(tmp_path, monkeypatch, lora_application, with_wte):
    monkeypatch.setattr("vllm.distributed.parallel_state._TP", SimpleNamespace(world_size=1, rank_in_group=0))
    oracle = _oracle()
    base_dir = tmp_path / "base"
    base_dir.mkdir()
    _checkpoint_dir(oracle, str(base_dir))
    od_config = _reload_od_config(
        lora_application=lora_application,
        weight_transfer_config={"backend": "omni_lora_ipc"} if with_wte else None,
    )
    validate_base_weights(od_config)
    model = build_base_transformer(_tiny_config(), od_config).eval()
    pipeline = _pipeline(model)
    pipeline.od_config = od_config
    pipeline.checkpoint_root = str(tmp_path)
    pipeline._parallel_group = Magi2ParallelGroup(None, 1, 0)
    if with_wte:
        prepare_model_for_weight_reload(pipeline, od_config, torch.device("cpu"))

    state = oracle.state_dict()
    dense = [(f"transformer.{key}", value) for key, value in state.items() if not _is_expert_bank(key)]

    with pytest.raises(ValueError, match="Unexpected MAGI-2 checkpoint key"):
        pipeline.load_weights([("unexpected.weight", torch.zeros(1))])
    assert pipeline._initial_weights_loaded is False

    loaded = pipeline.load_weights(dense)
    assert loaded == {f"transformer.{key}" for key in state}
    assert pipeline._initial_weights_loaded is True

    with pytest.raises(NotImplementedError, match="post-init dense weight reload"):
        pipeline.load_weights(dense)


@torch.no_grad()
def test_merged_lora_two_adapter_swap_and_dense_wte_rejection_preserve_policy(monkeypatch):
    monkeypatch.setattr("vllm.lora.lora_model.PIN_MEMORY", False)
    monkeypatch.setattr("vllm.distributed.parallel_state._TP", SimpleNamespace(world_size=1, rank_in_group=0))
    oracle = _oracle()
    od_config = _reload_od_config()
    validate_base_weights(od_config)
    model = build_base_transformer(_tiny_config(), od_config).eval()
    model.load_weights(oracle.state_dict().items())
    pipeline = _pipeline(model)
    pipeline.od_config = od_config
    prepare_model_for_weight_reload(pipeline, od_config, torch.device("cpu"))

    merged_targets = [
        (name, layer) for name, layer in model.named_modules() if isinstance(layer, Magi2MergedProjection)
    ]
    assert merged_targets
    target_suffixes = sorted({name.rsplit(".", 1)[-1] for name, _ in merged_targets})
    base_dense = {name: layer.weight.clone() for name, layer in merged_targets}
    expert_snapshot = {key: value.clone() for key, value in model.state_dict().items() if _is_expert_bank(key)}
    fp32_snapshot = {
        key: value.clone()
        for key, value in model.state_dict().items()
        if value.dtype == torch.float32 and not _is_expert_bank(key)
    }
    assert expert_snapshot
    assert fp32_snapshot

    inputs = _inputs()
    reference = oracle(*inputs)
    assert torch.equal(model(*inputs), reference)

    def _make_adapter(seed: int, rank: int, alpha: int):
        gen = torch.Generator().manual_seed(seed)
        tensors = {}
        expected = {}
        scale = float(alpha) / float(rank)
        for name, weight in base_dense.items():
            a = torch.randn(rank, weight.shape[1], generator=gen, dtype=torch.float32) * 0.1
            b = torch.randn(weight.shape[0], rank, generator=gen, dtype=torch.float32) * 0.1
            tensors[f"base_model.model.transformer.{name}.lora_A.weight"] = a
            tensors[f"base_model.model.transformer.{name}.lora_B.weight"] = b
            expected[name] = (weight.float() + scale * (b @ a)).bfloat16()
        peft_cfg = {"r": rank, "lora_alpha": alpha, "target_modules": target_suffixes}
        return tensors, expected, peft_cfg

    default_tensors, default_expected, default_peft = _make_adapter(seed=11, rank=2, alpha=4)
    old_tensors, old_expected, old_peft = _make_adapter(seed=29, rank=2, alpha=2)

    manager = DiffusionLoRAManager(pipeline, torch.device("cpu"), torch.bfloat16, lora_application="merged")
    manager.merge_adapter(
        TensorLoRARequest("default", 1, "tensor", lora_tensors=default_tensors, peft_config=default_peft)
    )
    assert len(manager._merged_bank._base) == len(merged_targets)
    assert all(tensor.device.type == "cpu" for tensor in manager._merged_bank._base.values())
    for name, layer in merged_targets:
        assert torch.equal(layer.weight, default_expected[name]), name
    default_out = model(*inputs)
    assert not torch.equal(default_out, reference)

    engine = object.__new__(MergedLoRAIPCWeightTransferEngine)
    engine.model = pipeline
    engine.lora_manager = manager
    engine.start_weight_update()
    dense_chunk = MergedLoRAIPCUpdateInfo(names=[], dtype_names=[], shapes=[], ipc_handles=[], peft_config=None)
    with pytest.raises(NotImplementedError, match="post-init dense weight reload"):
        engine.receive_weights(dense_chunk)
    assert engine._kind is None
    assert 1 in manager.list_adapters()
    assert len(manager._merged_bank._base) == len(merged_targets)
    for name, layer in merged_targets:
        assert torch.equal(layer.weight, default_expected[name]), name
    assert torch.equal(model(*inputs), default_out)

    for key, expected in expert_snapshot.items():
        assert torch.equal(model.state_dict()[key], expected), key
    for key, expected in fp32_snapshot.items():
        assert torch.equal(model.state_dict()[key], expected), key

    manager.merge_adapter(TensorLoRARequest("old", 2, "tensor", lora_tensors=old_tensors, peft_config=old_peft))
    assert all(tensor.device.type == "cpu" for tensor in manager._merged_bank._base.values())
    for name, layer in merged_targets:
        assert torch.equal(layer.weight, old_expected[name]), name
    old_out = model(*inputs)
    assert not torch.equal(old_out, default_out)
    assert not torch.equal(old_out, reference)

    for key, expected in expert_snapshot.items():
        assert torch.equal(model.state_dict()[key], expected), key
    for key, expected in fp32_snapshot.items():
        assert torch.equal(model.state_dict()[key], expected), key

    assert manager.remove_adapter(2)
    for name, layer in merged_targets:
        assert torch.equal(layer.weight, base_dense[name]), name
    assert torch.equal(model(*inputs), reference)
