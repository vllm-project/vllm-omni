# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
from dataclasses import replace
from fnmatch import fnmatch
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from vllm.config.load import LoadConfig
from vllm.distributed import parallel_state

from tests.diffusion.models.minimax_h3.test_minimax_h3_quantization import _FakeAttention
from vllm_omni.config.config_factory import StageConfigFactory
from vllm_omni.config.resolver import resolve_omni_config
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
from vllm_omni.diffusion.model_loader.host_weight_plan import (
    build_checkpoint_binding_plan,
    build_checkpoint_mmap_plan,
)
from vllm_omni.diffusion.models.minimax_h3 import adaln_cache
from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_blocks as blocks
from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_transformer as h3
from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as pipeline_module
from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3_decoder as decoder_module
from vllm_omni.diffusion.models.minimax_h3.single_file import (
    MINIMAX_H3_BASE_MODEL,
    MINIMAX_H3_BASE_REVISION,
    resolve_minimax_h3_base_source,
    single_file_transformer_config,
)
from vllm_omni.diffusion.models.taomate_h3.pipeline import TaoMateH3Pipeline
from vllm_omni.diffusion.offloader.distributed_layerwise_backend import DistributedLayerwiseOffloadBackend
from vllm_omni.diffusion.offloader.plan_resolver import ResolvedComponent
from vllm_omni.engine.async_omni_engine import AsyncOmniEngine
from vllm_omni.errors import OmniClientError
from vllm_omni.model_executor.models.minimax_h3 import checkpoint as checkpoint_module
from vllm_omni.model_extras.registry import should_preserve_reference_image_size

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
        "blocks.0.adaln_proj.linear.weight": (144, 2),
        "blocks.0.adaln_proj.linear.bias": (144,),
        "final_layer.adaln_proj.linear.weight": (16, 2),
        "final_layer.adaln_proj.linear.bias": (16,),
        "final_layer.norm.weight": (8,),
        "final_layer.video_out.weight": (96, 8),
        "final_layer.video_out.bias": (96,),
        "final_layer.audio_out.weight": (32, 8),
        "final_layer.audio_out.bias": (32,),
    }
    for prefix in ("blocks.0", "token_refiner.blocks.0"):
        for suffix, shape in {
            "norm1.weight": (8,),
            "norm2.weight": (8,),
            "attn.q_norm.weight": (8,),
            "attn.k_norm.weight": (8,),
            "attn.qkv_proj.weight": (48, 8),
            "attn.out_proj.weight": (8, 16),
            "mlp.fc1.weight": (32, 8),
            "mlp.fc2.weight": (8, 16),
        }.items():
            shapes[f"{prefix}.{suffix}"] = shape
    return {name: torch.zeros(shape, dtype=torch.bfloat16) for name, shape in shapes.items()}


def test_inspect_compressed_checkpoint_derives_native_architecture(tmp_path, checkpoint_tensors):
    path = tmp_path / "hybrid.safetensors"
    save_file(checkpoint_tensors, path)
    config = single_file_transformer_config(path)
    assert config["hidden_size"] == 8
    assert config["num_layers"] == 1
    assert config["token_refiner_num_layers"] == 1
    assert config["num_attention_heads"] == 2
    assert config["attention_head_dim"] == 8
    assert config["time_embed_dim"] == 2
    assert config["adaln_curve_grid"] == 3
    assert config["latents_dim"] == 24
    assert config["audio_latents_dim"] == 32
    assert config["text_dim"] == 5120
    assert config["ffn_hidden_size"] == 16


def test_inspect_accepts_fp16_adaln_projections(tmp_path, checkpoint_tensors):
    for name in checkpoint_tensors:
        if ".adaln_proj." in name:
            checkpoint_tensors[name] = checkpoint_tensors[name].half()
    path = tmp_path / "comfy_org_pruned.safetensors"
    save_file(checkpoint_tensors, path)
    assert single_file_transformer_config(path)["num_layers"] == 1


@pytest.mark.parametrize(
    "change, message",
    [
        ("missing_projection", "missing"),
        ("bad_projection_shape", "shape"),
        ("quantized", "only BF16/FP16/FP32"),
        ("unknown_tensor", "unsupported"),
        ("missing_block", "contiguous"),
        ("invalid_grid", "curve"),
        ("dense_embedder", "unsupported"),
        ("incomplete_basis", "basis"),
        ("blob_without_suffix", "needs a .safetensors file"),
        ("narrow_audio", "audio_latents_dim=32, got 16"),
        ("wide_rope", "RoPE"),
    ],
)
def test_inspect_rejects_incomplete_or_unsupported_files(tmp_path, checkpoint_tensors, change, message):
    tensors = checkpoint_tensors
    if change == "missing_projection":
        del tensors["final_layer.audio_out.weight"]
    elif change == "bad_projection_shape":
        tensors["blocks.0.adaln_proj.linear.weight"] = torch.zeros(144, 4, dtype=torch.bfloat16)
    elif change == "quantized":
        tensors["blocks.0.attn.qkv_proj.weight"] = tensors["blocks.0.attn.qkv_proj.weight"].to(torch.int8)
    elif change == "unknown_tensor":
        tensors["text_encoder.unexpected.weight"] = torch.ones(1, dtype=torch.bfloat16)
    elif change == "missing_block":
        tensors.update(
            {
                key.replace("blocks.0.", "blocks.2."): value.clone()
                for key, value in list(tensors.items())
                if key.startswith("blocks.0.")
            }
        )
    elif change == "invalid_grid":
        tensors["adaln_t_table"] = torch.zeros(1, 2, dtype=torch.bfloat16)
    elif change == "dense_embedder":
        tensors["time_embedder.proj_in.weight"] = torch.ones(4, 4, dtype=torch.bfloat16)
    elif change == "incomplete_basis":
        del tensors["adaln_mean"]
    elif change == "wide_rope":
        tensors["rope.inv_freq"] = torch.zeros(2, dtype=torch.bfloat16)
    elif change == "narrow_audio":
        tensors["audio_patch_proj.weight"] = torch.zeros(8, 16, dtype=torch.bfloat16)
        tensors["final_layer.audio_out.weight"] = torch.zeros(16, 8, dtype=torch.bfloat16)
        tensors["final_layer.audio_out.bias"] = torch.zeros(16, dtype=torch.bfloat16)
    path = tmp_path / ("blob" if change == "blob_without_suffix" else "invalid.safetensors")
    save_file(tensors, path)
    with pytest.raises(ValueError, match=message):
        single_file_transformer_config(path)


def test_single_file_config_preserves_h3_architecture_and_reference_inputs(tmp_path, checkpoint_tensors):
    path = tmp_path / "hybrid.safetensors"
    save_file(checkpoint_tensors, path)
    for option in (
        {"diffusion_load_format": "dummy"},
        {"custom_pipeline_args": {"pipeline_class": "vllm_omni.diffusion.models.anima.pipeline_anima.AnimaPipeline"}},
    ):
        with pytest.raises(ValueError, match="needs the default load format and no pipeline_class override"):
            OmniDiffusionConfig(model=str(path), model_class_name="MiniMaxH3Pipeline", **option).enrich_config()
    config = OmniDiffusionConfig(model=str(path), model_class_name="MiniMaxH3ModularPipeline")
    config.enrich_config()
    assert config.model_class_name == "MiniMaxH3Pipeline"
    assert config.diffusion_load_format == "default"
    assert config.tf_model_config.to_dict()["adaln_curve_grid"] == 3
    assert config.tf_model_config.to_dict()["hidden_size"] == 8
    assert config.supports_multimodal_inputs
    assert config.supports_mixed_reference_inputs


@pytest.mark.parametrize(
    ("filename", "selected_class", "frontend_class"),
    [
        ("hybrid.safetensors", "MiniMaxH3Pipeline", "MiniMaxH3Pipeline"),
        ("glm_image.safetensors", "MiniMaxH3Pipeline", "MiniMaxH3Pipeline"),
        ("hybrid.safetensors", "AnimaPipeline", None),
    ],
)
def test_single_file_resolves_serving_stage_without_hub_discovery(
    tmp_path, checkpoint_tensors, monkeypatch, filename, selected_class, frontend_class
):
    def unexpected_discovery(*args, **kwargs):
        pytest.fail("single-file H3 must not resolve its local filename as a Hub repository")

    monkeypatch.setattr(StageConfigFactory, "create_from_model", unexpected_discovery)
    path = tmp_path / filename
    save_file(checkpoint_tensors, path)

    def resolve(model_class_name):
        return resolve_omni_config(
            str(path),
            trust_remote_code=False,
            deploy_config_path=None,
            cli_overrides={"model_class_name": model_class_name},
            stage_overrides=None,
            strategy_config_path=None,
        )

    resolved = resolve(selected_class)
    assert len(resolved.stage_configs) == 1
    engine = object.__new__(AsyncOmniEngine)
    engine.model = str(tmp_path)
    engine.pipeline_config = StageConfigFactory.get_pipeline_config(
        model=str(path), trust_remote_code=False, deploy_config_path=None, revision=None
    )
    engine._config_resolution = resolved
    engine._diffusion_od_config_view = None
    od_config = engine.get_diffusion_od_config()
    assert od_config.model_class_name == frontend_class
    assert should_preserve_reference_image_size(od_config.model_class_name, model=str(path)) is (
        frontend_class is not None
    )
    engine._config_resolution = replace(
        resolved, stage_configs=(*resolved.stage_configs, *resolve("AnimaPipeline").stage_configs)
    )
    engine._diffusion_od_config_view = None
    assert engine.get_diffusion_od_config().model_class_name == frontend_class


def test_frontend_class_lookup_leaves_component_trees_to_discovery(tmp_path):
    resolved = resolve_omni_config(
        str(tmp_path),
        trust_remote_code=False,
        deploy_config_path=None,
        cli_overrides={"model_class_name": "MiniMaxH3Pipeline"},
        stage_overrides=None,
        strategy_config_path=None,
    )
    engine = object.__new__(AsyncOmniEngine)
    engine.model = str(tmp_path)
    engine.pipeline_config = None
    engine._config_resolution = resolved
    engine._diffusion_od_config_view = None
    assert engine.get_diffusion_od_config().model_class_name is None


@pytest.mark.parametrize(
    "resolve_stage_model",
    [
        checkpoint_module.resolve_minimax_h3_encoder_model_root,
        pipeline_module.resolve_minimax_h3_diffusion_model_path,
        decoder_module.resolve_minimax_h3_decoder_model_path,
    ],
)
def test_disaggregated_stages_reject_single_file(tmp_path, monkeypatch, resolve_stage_model):
    for module in (checkpoint_module, pipeline_module, decoder_module):
        monkeypatch.setattr(module, "download_weights_from_hf_specific", pytest.fail)
    path = tmp_path / "hybrid.safetensors"
    path.touch()
    with pytest.raises(ValueError, match="need a component tree"):
        resolve_stage_model(str(path), None, "fl2va")


@pytest.mark.parametrize(
    ("task", "as_symlink", "base_source", "expected_revision"),
    [
        ("fl2va", False, "default", "42ed227ee7df40d41602854ae760620d6eb651fe"),
        ("ref2va", True, "local", None),
        ("t2va", False, "explicit", "caller-selected-revision"),
        ("fl2va", False, "custom-remote", None),
        (None, False, "default", "42ed227ee7df40d41602854ae760620d6eb651fe"),
    ],
)
@pytest.mark.parametrize(
    ("folders", "filename"),
    [
        (["H3[beta]"], "hybrid[beta5].safetensors"),
        (["H3[a][b]"], "x[1][2].safetensors"),
        (["a[1]", "b[2]"], "m[3].safetensors"),
        (["H3[[beta]]"], "m[[x]].safetensors"),
        (["H3[beta", "x]y"], "m]x[.safetensors"),
        (["H3[a-z]"], "m[0-9].safetensors"),
        (["H3[!x]"], "m[!y].safetensors"),
        (["H3*star?"], "m*?.safetensors"),
        (["H3 [test]"], "model [b].safetensors"),
    ],
)
def test_pipeline_loads_selected_file_for_each_task(
    tmp_path, checkpoint_tensors, monkeypatch, task, as_symlink, base_source, expected_revision, folders, filename
):
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: SimpleNamespace(world_size=1, rank_in_group=0))
    monkeypatch.setattr(blocks, "build_attention", _FakeAttention)
    monkeypatch.setattr(h3, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(h3.current_omni_platform, "get_device_capability", lambda *args, **kwargs: (8, 9))
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    monkeypatch.setattr(pipeline_module, "get_local_device", lambda: torch.device("cpu"))
    component_paths = []

    def vae(path, *args, **kwargs):
        component_paths.append(path)
        return torch.nn.Module()

    for name in ("MiniMaxH3VideoVAE", "MiniMaxH3AudioVAE"):
        monkeypatch.setattr(pipeline_module, name, vae)
    base = tmp_path / "base"
    for partition, tasks in (("FL2VA", ["t2va", "fl2va"]), ("Ref2VA", ["ref2va"])):
        root = base / partition
        root.mkdir(parents=True)
        (root / "model_index.json").write_text(
            json.dumps({"_minimax_h3": {"partition": partition.lower(), "tasks": tasks}})
        )
    base_download_calls = []

    def download_base(**kwargs):
        base_download_calls.append(kwargs)
        return str(base)

    monkeypatch.setattr(pipeline_module, "download_weights_from_hf_specific", download_base)
    checkpoint_tensors["adaln_t_table"] = torch.tensor([[0, 4], [2, 8], [10, -4]], dtype=torch.bfloat16)
    checkpoint_tensors["blocks.0.attn.qkv_proj.weight"] = (torch.arange(384) % 127).reshape(48, 8).to(torch.bfloat16)
    checkpoint_dir = tmp_path.joinpath(*folders)
    checkpoint_dir.mkdir(parents=True)
    path = checkpoint_dir / filename
    save_file(checkpoint_tensors, path)
    if as_symlink:
        blob = tmp_path / "blobs" / "blob_without_extension"
        blob.parent.mkdir()
        path.rename(blob)
        path.symlink_to(blob)
    decoy = checkpoint_tensors | {"adaln_t_table": torch.zeros(3, 2, dtype=torch.bfloat16)}
    save_file(decoy, checkpoint_dir / "unrelated.safetensors")
    (checkpoint_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {key: "unrelated.safetensors" for key in checkpoint_tensors}})
    )
    config = OmniDiffusionConfig(
        model=str(path),
        model_class_name="MiniMaxH3Pipeline",
        task_type=task,
        model_loaded={"text_encoder": False, "vae_encoder": True},
        custom_pipeline_args={
            "local": {"base_model": str(base)},
            "default": {},
            "explicit": {"base_revision": expected_revision},
            "custom-remote": {"base_model": "Contoso/H3-Components"},
        }[base_source],
    )
    config.enrich_config()
    if task is None:
        with pytest.raises(ValueError, match="does not support the combined partition"):
            pipeline_module.MiniMaxH3Pipeline(od_config=config)
        assert base_download_calls == []
        return
    pipeline = pipeline_module.MiniMaxH3Pipeline(od_config=config)
    loader = DiffusersPipelineLoader(LoadConfig(), config)
    sources = pipeline.weights_sources
    assert len(sources) == 1
    weights = (item for source in sources for item in loader._get_weights_iterator(source, model=pipeline))
    loaded = pipeline.load_weights(weights)
    expected = torch.tensor([[1.0, 6.0]])
    transformer = pipeline._transformer_for_task(task)
    torch.testing.assert_close(transformer.time_embedder(torch.tensor([0.25])), expected, rtol=0, atol=0)
    assert "transformer.time_embedder.table" in loaded
    assert all(source.model_or_path == str(path.parent) for source in sources)
    assert set(component_paths) == {str(base / "FL2VA" / component) for component in ("video_vae", "audio_vae")}
    if base_source == "local":
        assert base_download_calls == []
    else:
        assert len(base_download_calls) == 1
        expected_model = "Contoso/H3-Components" if base_source == "custom-remote" else "MiniMaxAI/MiniMax-H3"
        assert base_download_calls[0]["model_name_or_path"] == expected_model
        assert base_download_calls[0]["revision"] == expected_revision
        assert base_download_calls[0]["allow_patterns"] == [
            "FL2VA/model_index.json",
            "FL2VA/video_vae/**",
            "FL2VA/audio_vae/**",
            *(["Ref2VA/model_index.json"] if task == "ref2va" else []),
        ]
    result = build_checkpoint_binding_plan(
        pipeline,
        dit_modules=tuple((name, getattr(pipeline, name)) for name in pipeline._dit_modules),
        sources=sources,
        model_path=str(path),
        tensor_parallel_size=1,
        online_quantization=False,
    )
    assert result.plan is not None, result.fallback_reason
    mmap_result = build_checkpoint_mmap_plan(
        pipeline,
        dit_modules=tuple((name, getattr(pipeline, name)) for name in pipeline._dit_modules),
        sources=sources,
        model_path=str(path),
        tensor_parallel_size=1,
        use_hsdp=False,
        online_quantization=False,
    )
    assert mmap_result.plan is not None, mmap_result.fallback_reason
    assert mmap_result.plan.bindings["transformer.time_embedder.table"].checkpoint_key == "adaln_t_table"
    targets = dict(pipeline.named_parameters()) | dict(pipeline.named_buffers())
    for name, binding in result.plan.bindings.items():
        assert binding.file_path == str(path)
        stored = checkpoint_tensors[binding.checkpoint_key]
        restored = stored if binding.transform is None else binding.transform(stored)
        assert restored.dtype == targets[name].dtype
        torch.testing.assert_close(restored, targets[name], rtol=0, atol=0)

    backend = object.__new__(DistributedLayerwiseOffloadBackend)
    backend.device = torch.device("cpu")
    backend._using_rank_local_mmap = True
    backend._mmap_transforms_by_tensor_id = {}
    backend._mmap_fused_by_tensor_id = {}
    backend._load_weights_via_mmap(
        pipeline,
        (ResolvedComponent(path="transformer", module=transformer, selected=True),),
        mmap_result.plan,
    )
    assert transformer.video_patch_proj.weight.dtype == torch.float32
    assert transformer.time_embedder.table.dtype == torch.float32
    torch.testing.assert_close(transformer.time_embedder.table, checkpoint_tensors["adaln_t_table"].float())
    assert id(transformer.time_embedder.table) not in backend._mmap_transforms_by_tensor_id


def _single_file_pipeline_inputs(tmp_path, checkpoint_tensors, monkeypatch, **options):
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: SimpleNamespace(world_size=1, rank_in_group=0))
    monkeypatch.setattr(blocks, "build_attention", _FakeAttention)
    monkeypatch.setattr(h3, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(h3.current_omni_platform, "get_device_capability", lambda *args, **kwargs: (8, 9))
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    monkeypatch.setattr(pipeline_module, "get_local_device", lambda: torch.device("cpu"))
    for name in ("MiniMaxH3VideoVAE", "MiniMaxH3AudioVAE"):
        monkeypatch.setattr(pipeline_module, name, lambda *args, **kwargs: torch.nn.Module())
    base = tmp_path / "base"
    root = base / "FL2VA"
    root.mkdir(parents=True)
    (root / "model_index.json").write_text(
        json.dumps(
            {
                "_minimax_h3": {
                    "partition": "fl2va",
                    "tasks": ["t2va", "fl2va"],
                    "base_schedule": [0.99, 0.74, 0.5, 0.25, 0],
                }
            }
        )
    )
    path = tmp_path / "h3.safetensors"
    save_file(checkpoint_tensors, path)
    config = OmniDiffusionConfig(
        model=str(path),
        model_class_name="MiniMaxH3Pipeline",
        task_type=options.pop("task_type", "fl2va"),
        model_loaded=options.pop("model_loaded", {"text_encoder": False, "vae_encoder": True}),
        custom_pipeline_args={"base_model": str(base)},
        **options,
    )
    config.enrich_config()
    return root, config


@pytest.mark.parametrize(
    ("option", "value", "name"),
    [
        ("controlnet_model_path", "", "--controlnet-model-path"),
        ("revision", "", "--revision"),
        ("lora_path", [], "--lora-path"),
        ("lora_backend", "distill", "--lora-backend distill"),
        ("quantization_config", "fp8", "DiT quantization"),
        ("hsdp_weight_load_strategy", "pre_sharded", "hsdp_weight_load_strategy=pre_sharded"),
        ("additional_config", {"transformer_checkpoint": ""}, "transformer_checkpoint"),
        ("additional_config", {"minimax_h3_file_backed_offload": True}, "minimax_h3_file_backed_offload"),
        ("additional_config", {"minimax_h3_adaln_online": 0}, "minimax_h3_adaln_online"),
    ],
)
def test_single_file_rejects_incompatible_options_before_resolving_components(
    tmp_path, checkpoint_tensors, monkeypatch, option, value, name
):
    _, config = _single_file_pipeline_inputs(
        tmp_path, checkpoint_tensors, monkeypatch, num_gpus=1, enforce_eager=True, **{option: value}
    )
    monkeypatch.setattr(pipeline_module, "get_local_device", lambda: torch.device("cuda"))
    monkeypatch.setattr(pipeline_module, "current_omni_platform", SimpleNamespace(is_cuda=lambda: True))
    monkeypatch.setattr(pipeline_module, "_resolve_minimax_h3_model_root", pytest.fail)
    with pytest.raises(ValueError, match=f"does not support {name}"):
        pipeline_module.MiniMaxH3Pipeline(od_config=config)


def test_single_file_ignores_dit_metadata_and_decoder_variants_in_base_tree(tmp_path, checkpoint_tensors, monkeypatch):
    root, config = _single_file_pipeline_inputs(
        tmp_path,
        checkpoint_tensors,
        monkeypatch,
        quantization_config={"text_encoder": {"method": "fp8"}},
        cache_config={"minimax_h3_adaln_cache_path": str(tmp_path / "sidecar.safetensors")},
    )
    sidecar_requests = []
    monkeypatch.setattr(adaln_cache, "MiniMaxH3AdalnCache", lambda *args, **kwargs: sidecar_requests.append(kwargs))
    monkeypatch.setattr("vllm.distributed.get_tensor_model_parallel_world_size", lambda: 1)
    (root / "transformer").mkdir()
    for name in ("nvfp4_weights.safetensors", "config.json"):
        (root / "transformer" / name).write_bytes(b"not read in single-file mode")
    (root / "vae_decoder_nvfp4").mkdir()
    (root / "vae_decoder_nvfp4" / "decoder-nvfp4.safetensors").write_bytes(b"not selected in single-file mode")
    video_vae_options = {}
    monkeypatch.setattr(
        pipeline_module,
        "MiniMaxH3VideoVAE",
        lambda *args, **kwargs: video_vae_options.update(kwargs) or torch.nn.Module(),
    )
    pipeline = pipeline_module.MiniMaxH3Pipeline(od_config=config)
    assert video_vae_options["decoder_source"] is None
    assert sidecar_requests == []
    assert [source.prefix for source in pipeline.weights_sources] == ["transformer."]
    assert pipeline.weights_sources[0].model_or_path == str(tmp_path)
    assert pipeline._base_schedule_for_task("fl2va") is None
    with pytest.raises(OmniClientError, match="does not support LoRA adapters"):
        pipeline._load_diffusion_lora_adapter(
            lora_request=None, lora_path=tmp_path / "absent.safetensors", dtype=torch.bfloat16
        )


@pytest.mark.parametrize("partition", ["fl2va", "ref2va"])
def test_single_file_base_download_excludes_dense_dits(monkeypatch, tmp_path, partition):
    captured = {}

    def download(**kwargs):
        captured.update(kwargs)
        return str(tmp_path)

    monkeypatch.setattr(pipeline_module, "download_weights_from_hf_specific", download)
    monkeypatch.setattr(pipeline_module, "is_minimax_h3_modular", lambda *args: False)
    pipeline_module._resolve_minimax_h3_model_root(
        "MiniMaxAI/MiniMax-H3",
        "pinned-base-revision",
        partition,
        load_text_encoder=True,
        load_transformer=False,
    )
    patterns = captured["allow_patterns"]
    for folder in ("FL2VA", "Ref2VA"):
        assert not any(fnmatch(f"{folder}/transformer/model.safetensors", p) for p in patterns)
    shared = "FL2VA"
    for component in ("text_encoder", "video_vae", "audio_vae", "tokenizer", "processor"):
        assert any(fnmatch(f"{shared}/{component}/config.json", p) for p in patterns)
    assert ("Ref2VA/model_index.json" in patterns) is (partition == "ref2va")
    assert captured["revision"] == "pinned-base-revision"


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        (None, (MINIMAX_H3_BASE_MODEL, MINIMAX_H3_BASE_REVISION)),
        ({"base_model": MINIMAX_H3_BASE_MODEL}, (MINIMAX_H3_BASE_MODEL, MINIMAX_H3_BASE_REVISION)),
        ({"base_model": None, "base_revision": "main"}, (MINIMAX_H3_BASE_MODEL, "main")),
        ({"base_model": "/models/minimax-h3"}, ("/models/minimax-h3", None)),
        ({"base_model": "org/fork", "base_revision": "abc"}, ("org/fork", "abc")),
    ],
)
def test_base_source_pins_only_the_default_repository(args, expected):
    assert resolve_minimax_h3_base_source(args) == expected


def test_base_source_rejects_revision_for_local_tree(tmp_path):
    with pytest.raises(ValueError, match="does not apply to a local base_model"):
        resolve_minimax_h3_base_source({"base_model": str(tmp_path), "base_revision": "main"})


@pytest.mark.parametrize("base_model", ["", 7])
def test_base_source_rejects_invalid_base_model(base_model):
    with pytest.raises(ValueError, match="base_model must be a Hub ID or a local directory"):
        resolve_minimax_h3_base_source({"base_model": base_model})


def test_single_file_base_is_the_named_directory_even_when_called_like_a_partition(tmp_path):
    base = tmp_path / "Ref2VA"
    (base / "FL2VA").mkdir(parents=True)
    (tmp_path / "FL2VA").mkdir()
    root = pipeline_module._resolve_minimax_h3_model_root(
        str(base), None, "fl2va", load_text_encoder=False, load_transformer=False
    )
    assert root == base


def test_single_file_ref2va_needs_shared_components_before_building_the_dit(tmp_path, checkpoint_tensors, monkeypatch):
    root, config = _single_file_pipeline_inputs(tmp_path, checkpoint_tensors, monkeypatch, task_type="ref2va")
    root.rename(root.with_name("Ref2VA"))
    (root.with_name("Ref2VA") / "model_index.json").write_text(json.dumps({"_minimax_h3": {"partition": "ref2va"}}))
    monkeypatch.setattr(pipeline_module.MiniMaxH3Pipeline, "_transformer_cls", pytest.fail)
    with pytest.raises(ValueError, match="takes its shared components from"):
        pipeline_module.MiniMaxH3Pipeline(od_config=config)


def test_single_file_ref2va_loads_encoder_components_from_fl2va(tmp_path, checkpoint_tensors, monkeypatch):
    root, config = _single_file_pipeline_inputs(
        tmp_path, checkpoint_tensors, monkeypatch, task_type="ref2va", model_loaded={"text_encoder": True}
    )
    ref2va = root.with_name("Ref2VA")
    ref2va.mkdir()
    (ref2va / "model_index.json").write_text(json.dumps({"_minimax_h3": {"partition": "ref2va"}}))
    loaded = []

    def record(path, *args, **kwargs):
        loaded.append(path)
        return torch.nn.Module()

    monkeypatch.setattr(pipeline_module, "MiniMaxH3Qwen3VLEncoder", record)
    monkeypatch.setattr(pipeline_module.Qwen2TokenizerFast, "from_pretrained", record)
    monkeypatch.setattr(pipeline_module.Qwen3VLProcessor, "from_pretrained", record)
    pipeline = pipeline_module.MiniMaxH3Pipeline(od_config=config)
    assert loaded == [str(root), str(root), str(root / "text_encoder")]
    assert [
        (source.model_or_path, source.subfolder, source.revision)
        for source in pipeline.weights_sources
        if source.prefix == "text_encoder."
    ] == [(str(root), "text_encoder", None)]


def test_single_file_rejects_h3_pipeline_subclasses(tmp_path, checkpoint_tensors, monkeypatch):
    _, config = _single_file_pipeline_inputs(tmp_path, checkpoint_tensors, monkeypatch)
    monkeypatch.setattr(pipeline_module, "_resolve_minimax_h3_model_root", pytest.fail)
    with pytest.raises(ValueError, match="does not support TaoMateH3Pipeline"):
        TaoMateH3Pipeline(od_config=config)


def test_single_file_rejects_custom_dispatch_from_another_pipeline_class(tmp_path, checkpoint_tensors, monkeypatch):
    path = tmp_path / "h3.safetensors"
    save_file(checkpoint_tensors, path)
    config = OmniDiffusionConfig(
        model=str(path),
        model_class_name="AnimaPipeline",
        task_type="fl2va",
        custom_pipeline_args={"pipeline_class": f"{pipeline_module.__name__}.MiniMaxH3Pipeline"},
    )
    config.enrich_config()
    monkeypatch.setattr(pipeline_module, "_resolve_minimax_h3_model_root", pytest.fail)
    with pytest.raises(ValueError, match="does not support custom_pipeline_args.pipeline_class"):
        pipeline_module.MiniMaxH3Pipeline(od_config=config)
