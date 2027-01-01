# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import MiniMaxH3DiTArchConfig, MiniMaxH3DiTModel
from vllm_omni.diffusion.models.minimax_h3.qat import (
    h3_quantization_lora_error,
    is_serialized_mxfp4,
    resolve_h3_transformer_checkpoint,
    resolve_h3_transformer_quant_config,
    validate_h3_transformer_offload,
)

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.mark.parametrize("from_disk", [False, True])
@pytest.mark.parametrize(
    "offload_options, rejected",
    [
        ({"enable_layerwise_offload": True}, True),
        ({"enable_distributed_layerwise_offload": True}, True),
        ({"enable_distributed_layerwise_offload": True, "dlo_use_allgather": False}, True),
        ({"enable_submodule_offload": True}, True),
        ({"diffusion_offload_config": {"mode": "layer", "components": ["dit"]}}, True),
        (
            {
                "diffusion_offload_config": {
                    "mode": "layer",
                    "components": ["dit", "text_encoder"],
                    "layer_options": {"dit": {"weight_transfer": "allgather"}},
                }
            },
            True,
        ),
        ({"diffusion_offload_config": {"mode": "layer", "components": ["text_encoder"]}}, False),
        (
            {
                "diffusion_offload_config": {
                    "mode": "layer",
                    "components": ["text_encoder"],
                    "layer_options": {"text_encoder": {"weight_transfer": "allgather"}},
                }
            },
            False,
        ),
        ({"enable_cpu_offload": True}, False),
        ({}, False),
    ],
)
def test_native_c7_rejects_resolved_dit_block_offload(from_disk, offload_options, rejected):
    from vllm_omni.diffusion.offloader.config import resolve_offload
    from vllm_omni.quantization import build_quant_config

    metadata = {"quant_method": "mxfp4", "mxfp4_recipe": "mxfp4_c7"}
    requested = None if from_disk else build_quant_config(metadata)
    resolved = resolve_h3_transformer_quant_config(requested, metadata, diffusers_weights=False, runtime_lora=False)
    offload = resolve_offload(SimpleNamespace(**offload_options))
    if rejected:
        with pytest.raises(ValueError, match="native C7 does not support transformer"):
            validate_h3_transformer_offload(resolved, offload)
    else:
        validate_h3_transformer_offload(resolved, offload)


@pytest.mark.parametrize("method", [None, "mxfp4", "mxfp4_fake"])
def test_other_quantization_policies_keep_dit_offload(method):
    from vllm_omni.diffusion.offloader.config import resolve_offload
    from vllm_omni.quantization import build_quant_config

    validate_h3_transformer_offload(
        build_quant_config(method), resolve_offload(SimpleNamespace(enable_distributed_layerwise_offload=True))
    )


@pytest.mark.parametrize(
    "task_type,quantized_partition",
    [("fl2va", "FL2VA"), ("ref2va", "Ref2VA"), ("combined", "FL2VA"), ("combined", "Ref2VA")],
)
@pytest.mark.parametrize(
    "offload_options,rejected",
    [
        ({"enable_distributed_layerwise_offload": True}, True),
        ({"enable_submodule_offload": True}, True),
        ({"diffusion_offload_config": {"mode": "layer", "components": ["dit"]}}, True),
        ({"diffusion_offload_config": {"mode": "layer", "components": ["text_encoder"]}}, False),
    ],
    ids=["distributed-dit", "submodule-dit", "layerwise-dit", "text-encoder-only"],
)
def test_pipeline_checkpoint_c7_offload_admission_before_model_construction(
    tmp_path, mocker, task_type, quantized_partition, offload_options, rejected
):
    from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as pipeline_module

    for name, partition, tasks in (
        ("FL2VA", "fl2va", ["t2va", "fl2va"]),
        ("Ref2VA", "ref2va", ["ref2va"]),
    ):
        directory = tmp_path / name
        (directory / "transformer").mkdir(parents=True)
        (directory / "model_index.json").write_text(
            json.dumps({"_minimax_h3": {"partition": partition, "tasks": tasks}})
        )
        metadata = (
            {"quantization_config": {"quant_method": "mxfp4", "mxfp4_recipe": "mxfp4_c7"}}
            if name == quantized_partition
            else {}
        )
        (directory / "transformer" / "config.json").write_text(json.dumps(metadata))

    mocker.patch.object(pipeline_module, "get_local_device", return_value=torch.device("cpu"))
    dit = mocker.patch.object(pipeline_module, "MiniMaxH3DiTModel", side_effect=[nn.Module(), nn.Module()])
    encoder = mocker.patch.object(pipeline_module, "MiniMaxH3Qwen3VLEncoder", return_value=nn.Module())
    video_vae = mocker.patch.object(pipeline_module, "MiniMaxH3VideoVAE", return_value=nn.Module())
    audio_vae = mocker.patch.object(pipeline_module, "MiniMaxH3AudioVAE", return_value=nn.Module())
    tokenizer = mocker.patch.object(pipeline_module.Qwen2TokenizerFast, "from_pretrained")
    processor = mocker.patch.object(pipeline_module.Qwen3VLProcessor, "from_pretrained")
    config = OmniDiffusionConfig(
        model=str(tmp_path),
        task_type=task_type,
        parallel_config=DiffusionParallelConfig(cfg_parallel_size=1, text_encoder_tp_size=1),
        **offload_options,
    )
    assert config.quantization_config is None
    if rejected:
        with pytest.raises(ValueError, match="native C7 does not support transformer"):
            pipeline_module.MiniMaxH3Pipeline(od_config=config)
        for factory in (dit, encoder, video_vae, audio_vae, tokenizer, processor):
            factory.assert_not_called()
        return

    pipeline = pipeline_module.MiniMaxH3Pipeline(od_config=config)
    expected_partitions = ["FL2VA", "Ref2VA"] if task_type == "combined" else [quantized_partition]
    assert dit.call_count == len(expected_partitions)
    for name, call in zip(expected_partitions, dit.call_args_list, strict=True):
        quant_config = call.kwargs["quant_config"]
        if name == quantized_partition:
            assert quant_config.get_name() == "mxfp4"
            assert quant_config.mxfp4_recipe == "mxfp4_c7"
        else:
            assert quant_config is None
    encoder.assert_called_once()
    video_vae.assert_called_once()
    audio_vae.assert_called_once()
    tokenizer.assert_called_once()
    processor.assert_called_once()
    assert pipeline.text_encoder is encoder.return_value


@pytest.mark.parametrize("task_type,partition", [("fl2va", "FL2VA"), ("ref2va", "Ref2VA")])
@pytest.mark.parametrize(
    "checkpoint_quantization",
    [None, "empty", "c7", "nvfp4", "fp8", "int8", "nvfp4-metadata", "unknown", "missing-method", "string-fp8"],
)
def test_pipeline_controlnet_checks_checkpoint_quantization_before_model_construction(
    tmp_path, mocker, task_type, partition, checkpoint_quantization
):
    from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as pipeline_module

    model_path = tmp_path / partition
    (model_path / "transformer").mkdir(parents=True)
    (model_path / "model_index.json").write_text(
        json.dumps({"_minimax_h3": {"partition": task_type, "tasks": [task_type]}})
    )
    metadata: dict[str, object] = (
        {"quantization_config": {"quant_method": "mxfp4", "mxfp4_recipe": "mxfp4_c7"}}
        if checkpoint_quantization == "c7"
        else {}
    )
    if checkpoint_quantization == "empty":
        metadata = {"quantization_config": {}}
    elif checkpoint_quantization in {"fp8", "int8", "nvfp4-metadata", "unknown"}:
        metadata = {"quantization_config": {"quant_method": checkpoint_quantization.removesuffix("-metadata")}}
    elif checkpoint_quantization == "missing-method":
        metadata = {"quantization_config": {"bits": 8}}
    elif checkpoint_quantization == "string-fp8":
        metadata = {"quantization_config": "fp8"}
    (model_path / "transformer" / "config.json").write_text(json.dumps(metadata))
    control_path = tmp_path / "control.safetensors"
    control_path.touch()
    if checkpoint_quantization == "nvfp4":
        from vllm_omni.diffusion.models.minimax_h3.checkpoint_quantization import FastH3NVFP4Config

        (model_path / "transformer" / "nvfp4_weights.safetensors").touch()
        mocker.patch("vllm_omni.diffusion.models.minimax_h3.vae_nvfp4.require_nvfp4_linear")
        mocker.patch("vllm.distributed.get_tensor_model_parallel_rank", return_value=0)
        mocker.patch.object(FastH3NVFP4Config, "from_dit", return_value=FastH3NVFP4Config({}, rank=0))

    mocker.patch.object(pipeline_module, "get_local_device", return_value=torch.device("cpu"))
    dit = mocker.patch.object(pipeline_module, "MiniMaxH3DiTModel", return_value=nn.Module())
    encoder = mocker.patch.object(pipeline_module, "MiniMaxH3Qwen3VLEncoder", return_value=nn.Module())
    video_vae = mocker.patch.object(pipeline_module, "MiniMaxH3VideoVAE", return_value=nn.Module())
    audio_vae = mocker.patch.object(pipeline_module, "MiniMaxH3AudioVAE", return_value=nn.Module())
    tokenizer = mocker.patch.object(pipeline_module.Qwen2TokenizerFast, "from_pretrained")
    processor = mocker.patch.object(pipeline_module.Qwen3VLProcessor, "from_pretrained")
    config = OmniDiffusionConfig(
        model=str(model_path),
        task_type=task_type,
        controlnet_model_path=str(control_path),
        parallel_config=DiffusionParallelConfig(cfg_parallel_size=1, text_encoder_tp_size=1),
    )
    assert config.quantization_config is None
    if checkpoint_quantization not in (None, "empty"):
        with pytest.raises(ValueError, match="H3 control requires dense weights"):
            pipeline_module.MiniMaxH3Pipeline(od_config=config)
        for factory in (dit, encoder, video_vae, audio_vae, tokenizer, processor):
            factory.assert_not_called()
    else:
        pipeline_module.MiniMaxH3Pipeline(od_config=config)
        for factory in (dit, encoder, video_vae, audio_vae, tokenizer, processor):
            factory.assert_called_once()
        assert dit.call_args.kwargs["quant_config"] is None


_WeightCall = tuple[str, torch.Tensor, tuple[int | str, ...]]


def _native_model():
    model = MiniMaxH3DiTModel.__new__(MiniMaxH3DiTModel)
    nn.Module.__init__(model)
    model.arch = MiniMaxH3DiTArchConfig(num_attention_heads=2, attention_head_dim=1)
    model.blocks = nn.ModuleList([nn.Module()])
    model.blocks[0].attn = nn.Module()
    model.blocks[0].attn.qkv_proj = nn.Module()
    model.blocks[0].mlp = nn.Module()
    model.blocks[0].mlp.fc1 = nn.Module()
    return model


def _target(module: nn.Module, field: str, value: torch.Tensor, calls: list[_WeightCall]) -> None:
    param = nn.Parameter(torch.empty_like(value), requires_grad=False)

    def loader(param: nn.Parameter, weight: torch.Tensor, *shard: int | str) -> None:
        del param
        calls.append((field, weight.clone(), shard))

    param.weight_loader = loader
    module.register_parameter(field, param)


def test_native_qkv_scales_follow_weight_rows_and_smooth_keeps_input_order():
    model = _native_model()
    calls: list[_WeightCall] = []
    values = {
        "weight": torch.arange(12, dtype=torch.float32).reshape(6, 2),
        "weight_scale": torch.arange(12, dtype=torch.uint8).reshape(6, 2),
        "weight_dual_scale": torch.arange(12, dtype=torch.float32).reshape(6, 2, 1),
        "mul_scale": torch.tensor([1.25, 2.5]),
    }
    for field, value in values.items():
        _target(model.blocks[0].attn.qkv_proj, field, value, calls)
    loaded = model.load_weights((f"blocks.0.attn.qkv_proj.{field}", value) for field, value in values.items())
    assert len(loaded) == len(values)
    for field in ("weight", "weight_scale", "weight_dual_scale"):
        parts = [(shard, tensor) for name, tensor, shard in calls if name == field]
        assert [shard for shard, _ in parts] == [("q",), ("k",), ("v",)]
        for index, (_, tensor) in enumerate(parts):
            torch.testing.assert_close(tensor, values[field][index::3])
    assert len(calls) == 10
    assert calls[-1][0] == "mul_scale" and calls[-1][2] == ()
    torch.testing.assert_close(calls[-1][1], values["mul_scale"])


def test_native_fc1_scales_split_gate_up_and_smooth_is_replicated():
    model = _native_model()
    calls: list[_WeightCall] = []
    values = {
        "weight": torch.arange(8, dtype=torch.float32).reshape(4, 2),
        "weight_scale": torch.arange(8, dtype=torch.uint8).reshape(4, 2),
        "weight_dual_scale": torch.arange(8, dtype=torch.float32).reshape(4, 2, 1),
        "mul_scale": torch.tensor([1.25, 2.5]),
    }
    for field, value in values.items():
        _target(model.blocks[0].mlp.fc1, field, value, calls)
    model.load_weights((f"blocks.0.mlp.fc1.{field}", value) for field, value in values.items())
    for field in ("weight", "weight_scale", "weight_dual_scale"):
        assert [(value.tolist(), shard) for name, value, shard in calls if name == field] == [
            (values[field][:2].tolist(), (0,)),
            (values[field][2:].tolist(), (1,)),
        ]
    assert calls[-1][0] == "mul_scale"
    assert calls[-1][1].tolist() == [1.25, 2.5]
    assert calls[-1][2] == ()


def test_native_mxfp4_loads_floating_sla_projection_in_same_stream():
    model = _native_model()
    model._serialized_mxfp4 = True
    model.blocks[0].attn.sla_module = nn.Module()
    model.blocks[0].attn.sla_module.proj_l = nn.Linear(1, 1, dtype=torch.bfloat16)
    calls: list[_WeightCall] = []
    values = {"weight": torch.ones(6, 2), "weight_scale": torch.ones(6, 1, dtype=torch.uint8)}
    for field, value in values.items():
        _target(model.blocks[0].attn.qkv_proj, field, value, calls)
    stream = [(f"blocks.0.attn.qkv_proj.{field}", value) for field, value in values.items()]
    for name, param in model.blocks[0].attn.sla_module.proj_l.named_parameters():
        stream.append((f"blocks.0.attn.sla_module.proj_l.{name}", torch.full_like(param, 0.25)))
    loaded = model.load_weights(stream)
    assert len(loaded) == 4
    for param in model.blocks[0].attn.sla_module.proj_l.parameters():
        assert param.dtype == torch.bfloat16
        torch.testing.assert_close(param, torch.full_like(param, 0.25))


@pytest.mark.parametrize("missing", ["weight", "weight_scale", "weight_dual_scale", "mul_scale"])
def test_serialized_mxfp4_rejects_incomplete_checkpoint(missing):
    model = _native_model()
    model._serialized_mxfp4 = True
    calls: list[_WeightCall] = []
    values = {
        "weight": torch.ones(6, 2),
        "weight_scale": torch.ones(6, 2, dtype=torch.uint8),
        "weight_dual_scale": torch.ones(6, 1, 1),
        "mul_scale": torch.ones(2),
    }
    for field, value in values.items():
        _target(model.blocks[0].attn.qkv_proj, field, value, calls)
    with pytest.raises(ValueError, match="MXFP4 checkpoint is missing weights"):
        model.load_weights(
            (f"blocks.0.attn.qkv_proj.{field}", value) for field, value in values.items() if field != missing
        )


@pytest.mark.parametrize(
    "method,flag", [("mxfp4", "is_checkpoint_mxfp4_serialized"), ("mxfp4_dualscale", "is_checkpoint_serialized")]
)
def test_resolve_serialized_mxfp4_uses_checkpoint_policy(method, flag):
    from vllm_omni.quantization import build_quant_config

    active = build_quant_config({"method": method, "ignored_layers": ["blocks.0.attn.out_proj"]})
    resolved = resolve_h3_transformer_quant_config(
        active,
        {"quant_method": method, flag: True, "ignored_layers": ["blocks.0.mlp.fc2"]},
        diffusers_weights=False,
        runtime_lora=False,
    )
    assert is_serialized_mxfp4(resolved)
    assert resolved is not None
    assert resolved.ignored_layers == ["blocks.0.mlp.fc2"]


@pytest.mark.parametrize(
    "diffusers,lora,message", [(True, False, "native H3 tensor names"), (False, True, "LoRA to be merged")]
)
def test_serialized_mxfp4_rejects_unsupported_combinations(diffusers, lora, message):
    with pytest.raises(ValueError, match=message):
        resolve_h3_transformer_quant_config(
            None,
            {"quant_method": "mxfp4", "is_checkpoint_mxfp4_serialized": True},
            diffusers_weights=diffusers,
            runtime_lora=lora,
        )


def test_mxfp4_mismatch_fails_before_loading():
    from vllm_omni.quantization import build_quant_config

    with pytest.raises(ValueError, match="active quantization config"):
        resolve_h3_transformer_quant_config(
            build_quant_config("mxfp4"),
            {"quant_method": "mxfp4_dualscale", "is_checkpoint_serialized": True},
            diffusers_weights=False,
            runtime_lora=False,
        )


def test_explicit_serialized_config_without_disk_metadata_still_rejects_lora():
    from vllm_omni.quantization import build_quant_config

    config = build_quant_config({"method": "mxfp4", "is_checkpoint_mxfp4_serialized": True})
    with pytest.raises(ValueError, match="LoRA to be merged"):
        resolve_h3_transformer_quant_config(config, None, diffusers_weights=False, runtime_lora=True)


def test_unrelated_checkpoint_format_is_unchanged():
    assert (
        resolve_h3_transformer_quant_config(
            None, {"quant_method": "modelopt"}, diffusers_weights=True, runtime_lora=False
        )
        is None
    )


def test_serialized_mxfp4_rejects_dynamic_adapter_before_file_access(mocker):
    from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
    from vllm_omni.errors import OmniClientError
    from vllm_omni.quantization import build_quant_config

    pipeline = MiniMaxH3Pipeline.__new__(MiniMaxH3Pipeline)
    nn.Module.__init__(pipeline)
    pipeline.transformer = _native_model()
    pipeline.transformer._quantization_lora_error = h3_quantization_lora_error(
        build_quant_config({"method": "mxfp4", "is_checkpoint_mxfp4_serialized": True})
    )
    with pytest.raises(OmniClientError, match="LoRA to be merged"):
        pipeline._load_diffusion_lora_adapter(
            lora_request=mocker.Mock(), lora_path="/does-not-exist.safetensors", dtype=torch.bfloat16
        )


@pytest.mark.parametrize("metadata", [{"quant_scheme": "mxfp4_c7"}, {"use_torch_fake_quant": True}])
def test_training_only_metadata_cannot_silently_select_runtime_quantization(metadata):
    from vllm_omni.quantization import build_quant_config

    disk_config = {"quant_method": "mxfp4", **metadata}
    assert resolve_h3_transformer_quant_config(None, disk_config, diffusers_weights=False, runtime_lora=False) is None
    with pytest.raises(ValueError, match="training fake-quant metadata"):
        resolve_h3_transformer_quant_config(
            build_quant_config("mxfp4"), disk_config, diffusers_weights=False, runtime_lora=False
        )


@pytest.mark.parametrize("metadata", [{"quant_scheme": "mxfp4_c7"}, {"use_torch_fake_quant": True}])
@pytest.mark.parametrize("diffusers_weights", [False, True])
@pytest.mark.parametrize("disk_recipe", [None, "mxfp4_c7"])
def test_native_c7_accepts_explicit_training_metadata(metadata, diffusers_weights, disk_recipe):
    from vllm_omni.quantization import build_quant_config

    config = build_quant_config({"method": "mxfp4", "mxfp4_recipe": "mxfp4_c7"})
    disk = {"quant_method": "mxfp4", **metadata}
    if disk_recipe is not None:
        disk["mxfp4_recipe"] = disk_recipe
    resolved = resolve_h3_transformer_quant_config(
        config, disk, diffusers_weights=diffusers_weights, runtime_lora=False
    )
    assert resolved is config


@pytest.mark.parametrize("disk_method", [None, "mxfp4", "mxfp4_fake"])
@pytest.mark.parametrize("diffusers_weights", [False, True])
def test_native_c7_rejects_conflicting_disk_recipe(disk_method, diffusers_weights):
    from vllm_omni.quantization import build_quant_config

    config = build_quant_config({"method": "mxfp4", "mxfp4_recipe": "mxfp4_c7"})
    disk = {"quant_method": disk_method, "mxfp4_recipe": "default"}
    with pytest.raises(ValueError, match="mxfp4_recipe.*checkpoint policy"):
        resolve_h3_transformer_quant_config(config, disk, diffusers_weights=diffusers_weights, runtime_lora=False)


@pytest.mark.parametrize("training", [{"quant_scheme": "mxfp4_c7"}, {"use_torch_fake_quant": True}])
@pytest.mark.parametrize(
    "runtime",
    [
        {"is_checkpoint_mxfp4_serialized": True},
        {"is_checkpoint_serialized": True},
        {"mxfp4_recipe": "mxfp4_c7"},
        {"mxfp4_recipe": "default"},
    ],
)
@pytest.mark.parametrize("diffusers_weights", [False, True])
def test_mixed_training_runtime_metadata_cannot_fall_back_to_dense(training, runtime, diffusers_weights):
    disk = {"quant_method": "mxfp4", **training, **runtime}
    with pytest.raises(ValueError, match="mixes training metadata.*runtime quantization policy"):
        resolve_h3_transformer_quant_config(None, disk, diffusers_weights=diffusers_weights, runtime_lora=False)


@pytest.mark.parametrize("training", [{"quant_scheme": "mxfp4_c7"}, {"use_torch_fake_quant": True}])
def test_training_only_metadata_with_floating_storage_remains_dense(training):
    disk = {
        "quant_method": "mxfp4",
        "is_checkpoint_mxfp4_serialized": False,
        "is_checkpoint_serialized": False,
        **training,
    }
    assert resolve_h3_transformer_quant_config(None, disk, diffusers_weights=False, runtime_lora=False) is None


@pytest.mark.parametrize(
    "disk,lora,message",
    [
        ({"is_checkpoint_mxfp4_serialized": True}, False, "floating checkpoint"),
        ({"is_checkpoint_serialized": True}, False, "floating checkpoint"),
        ({"quant_method": "fp8"}, False, "floating MXFP4"),
        ({"ignored_layers": ["blocks.0.attn.out_proj"]}, False, "ignored_layers"),
        ("fp8", False, "floating MXFP4"),
        (None, True, "LoRA to be merged"),
    ],
)
def test_native_c7_rejects_incompatible_checkpoint_metadata(disk, lora, message):
    from vllm_omni.quantization import build_quant_config

    config = build_quant_config({"method": "mxfp4", "mxfp4_recipe": "mxfp4_c7"})
    with pytest.raises(ValueError, match=message):
        resolve_h3_transformer_quant_config(config, disk, diffusers_weights=False, runtime_lora=lora)


@pytest.mark.parametrize(
    "options",
    [
        {"method": "mxfp4", "mxfp4_recipe": "mxfp4_c7"},
        {"method": "mxfp4_fake", "recipe": "mxfp4_c7"},
        {"method": "mxfp4_fake", "recipe": "e2m1_rne"},
    ],
)
@pytest.mark.parametrize(
    "policy",
    [
        {"modules_to_not_convert": ["blocks.0.attn.out_proj"]},
        {"ignored_layers": [], "modules_to_not_convert": ["blocks.0.attn.out_proj"]},
        {"ignored_layers": None, "modules_to_not_convert": ["blocks.0.attn.out_proj"]},
        {"ignored_layers": ["blocks.0.attn.out_proj"], "modules_to_not_convert": ["blocks.0.mlp.fc2"]},
        {"ignored_layers": ["blocks.0.attn.out_proj"]},
        {"ignored_layers": []},
        {"modules_to_not_convert": []},
        {"ignored_layers": None},
    ],
)
@pytest.mark.parametrize("matching", [False, True])
def test_explicit_quantization_checks_checkpoint_exclusion_aliases(options, policy, matching):
    from vllm_omni.quantization import build_quant_config
    from vllm_omni.quantization.mxfp4_config import DiffusionMXFP4Config

    disk = {"quant_method": "mxfp4", **policy}
    expected = DiffusionMXFP4Config.from_config(disk).ignored_layers
    active_layers = expected if matching else ["blocks.1.mlp.fc2"]
    config = build_quant_config({**options, "ignored_layers": active_layers})
    if matching:
        assert resolve_h3_transformer_quant_config(config, disk, diffusers_weights=False, runtime_lora=False) is config
    else:
        with pytest.raises(ValueError, match="ignored_layers.*match.*checkpoint policy"):
            resolve_h3_transformer_quant_config(config, disk, diffusers_weights=False, runtime_lora=False)


@pytest.mark.parametrize(
    "options",
    [
        {"method": "mxfp4", "mxfp4_recipe": "mxfp4_c7"},
        {"method": "mxfp4_fake", "recipe": "mxfp4_c7"},
        {"method": "mxfp4_fake", "recipe": "e2m1_rne"},
    ],
)
def test_method_only_metadata_preserves_explicit_quantization_exclusions(options):
    from vllm_omni.quantization import build_quant_config

    config = build_quant_config({**options, "ignored_layers": ["blocks.0.attn.out_proj"]})
    assert (
        resolve_h3_transformer_quant_config(
            config, {"quant_method": "mxfp4"}, diffusers_weights=False, runtime_lora=False
        )
        is config
    )


@pytest.mark.parametrize("recipe", ["e2m1_rne", "mxfp4_c7"])
def test_explicit_fake_recipe_accepts_c7_training_metadata(recipe):
    from vllm_omni.quantization import build_quant_config

    config = build_quant_config(
        {"method": "mxfp4_fake", "recipe": recipe, "ignored_layers": ["token_refiner.blocks.0.attn.qkv_proj"]}
    )
    disk = {
        "quant_method": "mxfp4",
        "quant_scheme": "mxfp4_c7",
        "use_torch_fake_quant": True,
        "ignored_layers": ["token_refiner.blocks.0.attn.qkv_proj"],
    }
    resolved = resolve_h3_transformer_quant_config(config, disk, diffusers_weights=False, runtime_lora=False)
    assert resolved is config and resolved.recipe == recipe
    invalid_options: list[tuple[dict[str, object], bool, str]] = [
        (disk, True, "LoRA to be merged"),
        ({**disk, "is_checkpoint_mxfp4_serialized": True}, False, "floating weights"),
        ({**disk, "ignored_layers": []}, False, "explicitly match"),
        ({"quant_method": "fp8"}, False, "floating MXFP4"),
    ]
    for metadata, lora, message in invalid_options:
        with pytest.raises(ValueError, match=message):
            resolve_h3_transformer_quant_config(config, metadata, diffusers_weights=False, runtime_lora=lora)


def test_fake_reference_rejects_dynamic_lora_before_file_access(mocker):
    from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
    from vllm_omni.errors import OmniClientError
    from vllm_omni.quantization import build_quant_config

    pipeline = MiniMaxH3Pipeline.__new__(MiniMaxH3Pipeline)
    nn.Module.__init__(pipeline)
    pipeline.transformer = nn.Module()
    pipeline.transformer._quantization_lora_error = h3_quantization_lora_error(build_quant_config("mxfp4_fake"))
    with pytest.raises(OmniClientError, match="LoRA to be merged"):
        pipeline._load_diffusion_lora_adapter(
            lora_request=mocker.Mock(), lora_path="/does-not-exist.safetensors", dtype=torch.bfloat16
        )


def _merged_checkpoint(tmp_path, *, config=None, release=None):
    root = tmp_path / "merged" / "transformer"
    root.mkdir(parents=True)
    (root / "config.json").write_text(json.dumps(config or {}))
    (root / "model.safetensors").touch()
    if release is None:
        release = {
            "partition": "fl2va",
            "tasks": ["t2va"],
            "base_schedule": [1, 0.7, 0.4, 0.15, 0],
            "sigma_shift_scales": {"video": 12, "audio": 3},
        }
    (root.parent / "model_index.json").write_text(json.dumps({"_minimax_h3": release}))
    return root


def _resolve_checkpoint(path, **kwargs):
    return resolve_h3_transformer_checkpoint(
        str(path), **{"partition": "fl2va", "modular": False, "runtime_lora": False, "base_config": {}, **kwargs}
    )


def test_merged_transformer_keeps_its_four_step_sampling_and_quant_metadata(tmp_path):
    path = _merged_checkpoint(tmp_path, config={"quantization_config": {"quant_method": "mxfp4"}})
    checkpoint = _resolve_checkpoint(path)
    assert checkpoint.path == path
    assert checkpoint.config["quantization_config"]["quant_method"] == "mxfp4"
    assert checkpoint.release["base_schedule"] == [1, 0.7, 0.4, 0.15, 0]
    assert checkpoint.release["tasks"] == ["t2va"]
    assert checkpoint.release["sigma_shift_scales"] == {"video": 12, "audio": 3}


@pytest.mark.parametrize("missing", ["config.json", "model.safetensors", "../model_index.json"])
def test_merged_transformer_requires_complete_packaging(tmp_path, missing):
    path = _merged_checkpoint(tmp_path)
    (path / missing).unlink()
    with pytest.raises(ValueError, match="requires config.json, safetensors weights"):
        _resolve_checkpoint(path)


@pytest.mark.parametrize(
    "options, message",
    [
        ({"partition": "combined"}, "single native H3 partition"),
        ({"modular": True}, "single native H3 partition"),
        ({"runtime_lora": True}, "merged adapters"),
        ({"base_config": {"hidden_size": 256}}, "architecture must match"),
        ({"base_config": {"rope_theta": 20000}}, "architecture must match"),
    ],
)
def test_merged_transformer_rejects_unsupported_or_incompatible_configuration(tmp_path, options, message):
    with pytest.raises(ValueError, match=message):
        _resolve_checkpoint(_merged_checkpoint(tmp_path), **options)


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"partition": "ref2va"}, "partition/tasks"),
        ({"tasks": ["d2d"]}, "partition/tasks"),
        ({"base_schedule": None}, "declare its distilled base_schedule"),
        ({"base_schedule": [1, 0.4, 0.7, 0]}, "strictly decreasing"),
        ({"sigma_shift_scales": {"video": float("nan"), "audio": 3}}, "finite positive"),
        ({"sigma_shift_scales": {"video": 12}}, "finite positive"),
        ({"sigma_shift_scales": {"video": 12, "audio": 0}}, "finite positive"),
    ],
)
def test_merged_transformer_rejects_invalid_release_contract(tmp_path, changes, message):
    path = _merged_checkpoint(tmp_path)
    index = json.loads((path.parent / "model_index.json").read_text())
    index["_minimax_h3"].update(changes)
    (path.parent / "model_index.json").write_text(json.dumps(index))
    with pytest.raises(ValueError, match=message):
        _resolve_checkpoint(path)


def test_merged_transformer_rejects_dynamic_adapter_before_file_access(mocker):
    from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
    from vllm_omni.errors import OmniClientError

    pipeline = MiniMaxH3Pipeline.__new__(MiniMaxH3Pipeline)
    nn.Module.__init__(pipeline)
    pipeline._transformer_checkpoint = object()
    with pytest.raises(OmniClientError, match="merged adapters"):
        pipeline._load_diffusion_lora_adapter(
            lora_request=mocker.Mock(), lora_path="/does-not-exist.safetensors", dtype=torch.bfloat16
        )


@pytest.mark.parametrize("runtime_lora", [False, True])
def test_disk_detected_native_c7_enforces_lora_policy(runtime_lora):
    disk = {"quant_method": "mxfp4", "mxfp4_recipe": "mxfp4_c7"}
    if runtime_lora:
        with pytest.raises(ValueError, match="native C7 requires LoRA to be merged"):
            resolve_h3_transformer_quant_config(None, disk, diffusers_weights=False, runtime_lora=True)
    else:
        resolved = resolve_h3_transformer_quant_config(None, disk, diffusers_weights=False, runtime_lora=False)
        assert resolved.mxfp4_recipe == "mxfp4_c7"


@pytest.mark.parametrize("partition", ["transformer", "transformers_ref"])
@pytest.mark.parametrize("tensor_request", [False, True])
@pytest.mark.parametrize("quant_method", ["c7", "fake", "serialized", "merged_checkpoint"])
def test_h3_rejects_adapter_before_file_or_tensor_load(mocker, partition, tensor_request, quant_method):
    from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
    from vllm_omni.errors import OmniClientError
    from vllm_omni.lora.manager import LoRAManager
    from vllm_omni.lora.request import LoRARequest, TensorLoRARequest
    from vllm_omni.quantization import build_quant_config

    pipeline = MiniMaxH3Pipeline.__new__(MiniMaxH3Pipeline)
    nn.Module.__init__(pipeline)
    transformer = nn.Module()
    setattr(pipeline, partition, transformer)
    configs = {
        "c7": {"method": "mxfp4", "mxfp4_recipe": "mxfp4_c7"},
        "fake": "mxfp4_fake",
        "serialized": {"method": "mxfp4", "is_checkpoint_mxfp4_serialized": True},
    }
    if quant_method == "merged_checkpoint":
        pipeline._transformer_checkpoint = object()
    else:
        transformer._quantization_lora_error = h3_quantization_lora_error(build_quant_config(configs[quant_method]))
    clear_cache = mocker.patch.object(pipeline, "_clear_adaln_caches")
    prune = mocker.patch.object(pipeline, "_prune_lora_specs")
    file_path = mocker.patch("vllm_omni.lora.manager.get_adapter_absolute_path")
    tensor_loader = mocker.patch("vllm_omni.lora.manager.LoRAModel.from_lora_tensors")
    manager = LoRAManager.__new__(LoRAManager)
    manager.pipeline = pipeline
    manager._expected_lora_modules = {"qkv_proj"}
    request_type = TensorLoRARequest if tensor_request else LoRARequest
    request = request_type("adapter", 1, "/does-not-exist")
    if not tensor_request:
        with pytest.raises(OmniClientError, match="merged"):
            pipeline._load_diffusion_lora_adapter(
                lora_request=request, lora_path="/does-not-exist", dtype=torch.bfloat16
            )
    with pytest.raises(OmniClientError, match="merged"):
        manager._load_adapter(request)
    clear_cache.assert_not_called()
    prune.assert_not_called()
    file_path.assert_not_called()
    tensor_loader.assert_not_called()


@pytest.mark.parametrize("method", [None, "mxfp4"])
def test_dense_and_default_recipe_keep_h3_dynamic_lora(method, mocker):
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as pipeline_module
    from vllm_omni.lora.request import LoRARequest
    from vllm_omni.quantization import build_quant_config

    pipeline = pipeline_module.MiniMaxH3Pipeline.__new__(pipeline_module.MiniMaxH3Pipeline)
    nn.Module.__init__(pipeline)
    pipeline.transformer = nn.Module()
    pipeline.transformer._quantization_lora_error = h3_quantization_lora_error(build_quant_config(method))
    pipeline._turbo_lora_specs = {}
    pipeline._native_lora_specs = {}
    pipeline.partition = "fl2va"
    mocker.patch.object(pipeline, "_clear_adaln_caches")
    mocker.patch.object(pipeline, "_prune_lora_specs")
    result = (mocker.Mock(), mocker.Mock(), mocker.Mock())
    loader = mocker.patch.object(pipeline_module, "load_minimax_h3_turbo_lora", return_value=result)
    loaded = pipeline._load_diffusion_lora_adapter(
        lora_request=LoRARequest("adapter", 1, "/adapter"), lora_path="/adapter", dtype=torch.bfloat16
    )
    assert loaded == result[:2]
    loader.assert_called_once()
