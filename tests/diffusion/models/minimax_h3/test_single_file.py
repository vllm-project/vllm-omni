# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from vllm.config.load import LoadConfig
from vllm.distributed import parallel_state

from tests.diffusion.models.minimax_h3.test_minimax_h3_quantization import _FakeAttention
from tests.diffusion.offloader.helpers import patch_offload_runtime
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
from vllm_omni.diffusion.model_loader.host_weight_plan import build_checkpoint_mmap_plan
from vllm_omni.diffusion.models.minimax_h3 import adaln_cache, offline_quantization, qat
from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_blocks as blocks
from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as pipeline_module
from vllm_omni.diffusion.models.minimax_h3.single_file import (
    BASE_MODEL,
    BASE_REVISION,
    base_source,
)
from vllm_omni.diffusion.offloader import distributed_layerwise_backend
from vllm_omni.diffusion.offloader.plan_resolver import ResolvedComponent
from vllm_omni.model_executor.models.minimax_h3.checkpoint import resolve_minimax_h3_encoder_model_root

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.fixture
def checkpoint_tensors():
    shapes = {
        "adaln_t_table": (3, 2),
        "adaln_basis": (2, 4),
        "adaln_mean": (4,),
        "video_patch_proj.weight": (8, 96),
        "video_patch_proj.bias": (8,),
        "audio_patch_proj.weight": (8, 32),
        "audio_patch_proj.bias": (8,),
        "condition_proj.weight": (8, 5120),
        "condition_proj.bias": (8,),
        "rope.inv_freq": (1,),
        "token_refiner.final_norm.weight": (8,),
        "final_layer.norm.weight": (8,),
        "final_layer.video_out.weight": (96, 8),
        "final_layer.video_out.bias": (96,),
        "final_layer.audio_out.weight": (32, 8),
        "final_layer.audio_out.bias": (32,),
    }
    for prefix, width in (("blocks.0", 144), ("blocks.1", 144), ("final_layer", 16)):
        shapes |= {f"{prefix}.adaln_proj.linear.weight": (width, 2), f"{prefix}.adaln_proj.linear.bias": (width,)}
    for prefix in ("blocks.0", "blocks.1", "token_refiner.blocks.0", "token_refiner.blocks.1"):
        for suffix, shape in {
            "norm1.weight": (8,),
            "norm2.weight": (8,),
            "attn.q_norm.weight": (6,),
            "attn.k_norm.weight": (6,),
            "attn.qkv_proj.weight": (36, 8),
            "attn.out_proj.weight": (8, 12),
            "mlp.fc1.weight": (32, 8),
            "mlp.fc2.weight": (8, 16),
        }.items():
            shapes[f"{prefix}.{suffix}"] = shape
    return {name: torch.zeros(shape, dtype=torch.bfloat16) for name, shape in shapes.items()}


@pytest.mark.parametrize(
    "change, message", [("quantized", "only BF16/FP16/FP32"), ("dense", "compressed AdaLN layout")]
)
def test_header_rejects(tmp_path, checkpoint_tensors, change, message):
    if change == "quantized":
        key = "blocks.0.attn.qkv_proj.weight"
        checkpoint_tensors[key] = checkpoint_tensors[key].to(torch.int8)
    else:
        del checkpoint_tensors["adaln_t_table"]
    with pytest.raises(ValueError, match=message):
        _config(tmp_path / "unsupported.safetensors", checkpoint_tensors)


def test_enrich_config(tmp_path, checkpoint_tensors):
    config = _config(tmp_path / "hybrid.safetensors", checkpoint_tensors, model_class_name="MiniMaxH3ModularPipeline")
    assert config.model_class_name == "MiniMaxH3Pipeline"
    assert config.tf_model_config.params == {
        "num_layers": 2,
        "token_refiner_num_layers": 2,
        "hidden_size": 8,
        "num_attention_heads": 2,
        "attention_head_dim": 6,
        "ffn_hidden_size": 16,
        "latents_dim": 24,
        "audio_latents_dim": 32,
        "text_dim": 5120,
        "time_embed_dim": 2,
        "adaln_curve_grid": 3,
        "adaln_out_features": 144,
        "final_adaln_out_features": 16,
        "rope_inv_freq_len": 1,
    }
    assert config.supports_multimodal_inputs
    assert config.supports_mixed_reference_inputs


def test_encoder_requires_tree(tmp_path):
    path = tmp_path / "hybrid.safetensors"
    path.touch()
    with pytest.raises(ValueError, match="need a component tree"):
        resolve_minimax_h3_encoder_model_root(str(path), None, "fl2va")


@pytest.fixture
def base(tmp_path, monkeypatch, mocker):
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: SimpleNamespace(world_size=1, rank_in_group=0))
    monkeypatch.setattr(blocks, "build_attention", _FakeAttention)
    monkeypatch.setattr(pipeline_module.current_omni_platform, "is_cuda", lambda: False)
    monkeypatch.setattr(pipeline_module, "get_local_device", lambda: torch.device("cpu"))
    paths = []

    def record(path, *args, **kwargs):
        paths.append(path)
        return torch.nn.Module()

    for name in ("MiniMaxH3VideoVAE", "MiniMaxH3AudioVAE", "MiniMaxH3Qwen3VLEncoder"):
        monkeypatch.setattr(pipeline_module, name, record)
    monkeypatch.setattr(pipeline_module.Qwen2TokenizerFast, "from_pretrained", record)
    monkeypatch.setattr(pipeline_module.Qwen3VLProcessor, "from_pretrained", record)
    root = tmp_path / "base"
    for partition, release in (
        ("FL2VA", {"partition": "fl2va", "base_schedule": [1, 0]}),
        ("Ref2VA", {"partition": "ref2va"}),
    ):
        (root / partition).mkdir(parents=True)
        (root / partition / "model_index.json").write_text(json.dumps({"_minimax_h3": release}))
    download = mocker.patch.object(pipeline_module, "download_weights_from_hf_specific", return_value=str(root))
    return SimpleNamespace(root=root, paths=paths, download=download)


def _config(path, checkpoint_tensors, **options):
    save_file(checkpoint_tensors, path)
    config = OmniDiffusionConfig(
        model=str(path),
        **{"model_class_name": "MiniMaxH3Pipeline", "task_type": "fl2va"} | options,
    )
    config.enrich_config()
    return config


@pytest.mark.parametrize(
    ("task", "as_symlink", "custom_args", "relative_path", "dtype"),
    [
        ("fl2va", False, {}, "H3[beta]/hybrid[beta5].safetensors", torch.bfloat16),
        ("ref2va", True, None, "H3*star?/x]y/m*?[.safetensors", torch.float16),
        (
            "t2va",
            False,
            {"base_model": "Contoso/H3-Components", "base_revision": "caller-selected-revision"},
            "h3.safetensors",
            torch.float32,
        ),
    ],
)
def test_loads_weights(
    tmp_path, checkpoint_tensors, base, monkeypatch, task, as_symlink, custom_args, relative_path, dtype
):
    path = tmp_path / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(checkpoint_tensors, path.parent / "unrelated.safetensors")
    checkpoint_tensors["adaln_t_table"] = torch.tensor([[0, 4], [2, 8], [10, -4]], dtype=torch.bfloat16)
    qkv = ["blocks.0.attn.qkv_proj.weight", "token_refiner.blocks.0.attn.qkv_proj.weight"]
    for name in qkv:
        checkpoint_tensors[name] = torch.arange(288, dtype=torch.bfloat16).reshape(36, 8)
    checkpoint_tensors["blocks.0.adaln_proj.linear.weight"] = torch.linspace(0.1, 0.9, 288, dtype=dtype).reshape(144, 2)
    custom_args = {"base_model": str(base.root)} if custom_args is None else custom_args
    config = _config(
        path, checkpoint_tensors, task_type=task, custom_pipeline_args=custom_args, model_loaded={"text_encoder": False}
    )
    if as_symlink:
        path.symlink_to(path.rename(tmp_path / "blob_without_extension"))
    (path.parent / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(checkpoint_tensors, "unrelated.safetensors")})
    )
    pipeline = pipeline_module.MiniMaxH3Pipeline(od_config=config)
    DiffusersPipelineLoader(LoadConfig(), config).load_weights(pipeline)
    transformer = pipeline._transformer_for_task(task)
    times = torch.tensor([-0.1, 0.0, 0.2, 0.5, 0.75, 1.0, 1.1], dtype=torch.float64)
    expected = torch.tensor([[0, 4], [0, 4], [0.8, 5.6], [2, 8], [6, 2], [10, -4], [10, -4]])
    torch.testing.assert_close(transformer.time_embedder(times), expected, rtol=0, atol=0)
    assert set(base.paths) == {str(base.root / "FL2VA" / component) for component in ("video_vae", "audio_vae")}
    assert pipeline.supported_tasks == ({"ref2va"} if task == "ref2va" else {"t2va", "fl2va"})
    base_model, base_revision = base_source(custom_args)
    assert [
        (call.kwargs["model_name_or_path"], call.kwargs["revision"], call.kwargs["allow_patterns"])
        for call in base.download.call_args_list
    ] == (
        []
        if base_model == str(base.root)
        else [(base_model, base_revision, ["FL2VA/model_index.json", "FL2VA/video_vae/**", "FL2VA/audio_vae/**"])]
    )
    plan = build_checkpoint_mmap_plan(
        pipeline,
        dit_modules=(("transformer", transformer),),
        sources=pipeline.weights_sources,
        model_path=config.model,
        tensor_parallel_size=1,
        use_hsdp=False,
        online_quantization=False,
    ).plan
    assert all(plan.bindings[f"transformer.{name}"].transform is None for name in qkv)
    targets = pipeline.state_dict()
    assert {binding.file_path for binding in plan.bindings.values()} == {str(path)}

    backend = object.__new__(distributed_layerwise_backend.DistributedLayerwiseOffloadBackend)
    backend._mmap_transforms_by_tensor_id = {}
    backend._mmap_fused_by_tensor_id = {}
    backend._load_weights_via_mmap(
        pipeline, (ResolvedComponent(path="transformer", module=transformer, selected=True),), plan
    )
    torch.testing.assert_close(pipeline.state_dict(), targets, rtol=0, atol=0)
    assert id(transformer.time_embedder.table) not in backend._mmap_transforms_by_tensor_id

    patch_offload_runtime(monkeypatch, distributed_layerwise_backend.current_omni_platform)
    hook = distributed_layerwise_backend.DistributedLayerwiseOffloadHook(
        next_block=torch.nn.ModuleList([transformer.blocks[0], transformer.time_embedder]),
        device=torch.device("cpu"),
        dp_group=None,
        dp_size=1,
        rank=0,
        pin_memory=False,
        rank_local_mmap=True,
        tensor_transforms=backend._mmap_transforms_by_tensor_id,
    )
    hook.initialize_hook(torch.nn.Identity())
    hook.cpu_staging_buffers = backend._allocate_shared_cpu_staging_buffers([hook])
    hook.prefetch_layer(slot=0, non_blocking=False)
    torch.testing.assert_close(pipeline.state_dict(), targets, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("option", "value", "name"),
    [
        ("task_type", None, "the combined partition"),
        ("controlnet_model_path", "control.safetensors", "--controlnet-model-path"),
        ("lora_path", "adapter.safetensors", "--lora-path"),
        ("quantization_config", "fp8", "DiT quantization"),
        (
            "additional_config",
            {"offline_quantization": {"path": "offline", "execution_mode": "dequantize"}},
            "offline_quantization",
        ),
        ("additional_config", {"transformer_checkpoint": "merged/transformer"}, "transformer_checkpoint"),
        ("additional_config", {"minimax_h3_file_backed_offload": True}, "minimax_h3_file_backed_offload"),
    ],
)
def test_rejects_incompatible_options(tmp_path, checkpoint_tensors, monkeypatch, option, value, name):
    config = _config(tmp_path / "h3.safetensors", checkpoint_tensors, enforce_eager=True, **{option: value})
    monkeypatch.setattr(pipeline_module, "get_local_device", lambda: torch.device("cuda"))
    monkeypatch.setattr(pipeline_module, "current_omni_platform", SimpleNamespace(is_cuda=lambda: True))
    monkeypatch.setattr(offline_quantization, "OfflineComponentCheckpoint", lambda *args: args)
    monkeypatch.setattr(pipeline_module, "_resolve_minimax_h3_model_root", pytest.fail)
    with pytest.raises(ValueError, match=f"does not support {name}"):
        pipeline_module.MiniMaxH3Pipeline(od_config=config)


def test_ignores_base_metadata(tmp_path, checkpoint_tensors, monkeypatch, base):
    config = _config(
        tmp_path / "h3.safetensors",
        checkpoint_tensors,
        quantization_config={"text_encoder": {"method": "fp8"}},
        cache_config={"minimax_h3_adaln_cache_path": "sidecar.safetensors"},
    )
    sidecar_requests = []
    monkeypatch.setattr(adaln_cache, "MiniMaxH3AdalnCache", lambda *args, **kwargs: sidecar_requests.append(kwargs))
    monkeypatch.setattr(qat, "read_transformer_quant_metadata", pytest.fail)
    (base.root / "FL2VA" / "transformer").mkdir()
    (base.root / "FL2VA" / "transformer" / "nvfp4_weights.safetensors").touch()
    pipeline = pipeline_module.MiniMaxH3Pipeline(od_config=config)
    assert sidecar_requests == []
    assert pipeline._base_schedule_for_task("fl2va") is None


@pytest.mark.parametrize(
    ("custom_args", "expected"),
    [
        (None, (BASE_MODEL, BASE_REVISION)),
        ({"base_model": BASE_MODEL}, (BASE_MODEL, BASE_REVISION)),
        ({"base_revision": "main"}, (BASE_MODEL, "main")),
        ({"base_model": "/models/minimax-h3"}, ("/models/minimax-h3", None)),
        ({"base_model": "org/fork", "base_revision": "abc"}, ("org/fork", "abc")),
    ],
)
def test_base_source(custom_args, expected):
    assert base_source(custom_args) == expected


@pytest.mark.parametrize("partition", ["FL2VA", "Ref2VA"])
def test_encoder_source(tmp_path, checkpoint_tensors, base, partition):
    config = _config(tmp_path / "h3.safetensors", checkpoint_tensors, task_type=partition.lower())
    pipeline = pipeline_module.MiniMaxH3Pipeline(od_config=config)
    shared = base.root / "FL2VA"
    assert base.download.call_args.kwargs["allow_patterns"] == [
        f"{partition}/model_index.json",
        *(f"FL2VA/{name}/**" for name in ("video_vae", "audio_vae", "text_encoder", "tokenizer", "processor")),
    ]
    assert base.paths[:3] == [str(shared), str(shared), str(shared / "text_encoder")]
    assert [
        (source.model_or_path, source.subfolder, source.revision)
        for source in pipeline.weights_sources
        if source.prefix == "text_encoder."
    ] == [(str(shared), "text_encoder", None)]
