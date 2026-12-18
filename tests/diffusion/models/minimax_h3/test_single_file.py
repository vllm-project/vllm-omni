# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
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
from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_blocks as blocks
from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_transformer as h3
from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as pipeline_module
from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import resolve_minimax_h3_diffusion_model_path
from vllm_omni.diffusion.models.minimax_h3.single_file import (
    MINIMAX_H3_BASE_MODEL,
    MINIMAX_H3_BASE_REVISION,
    MiniMaxH3SingleFileSpec,
    resolve_minimax_h3_base_source,
)
from vllm_omni.diffusion.offloader.distributed_layerwise_backend import DistributedLayerwiseOffloadBackend
from vllm_omni.diffusion.offloader.plan_resolver import ResolvedComponent
from vllm_omni.engine import stage_init_utils
from vllm_omni.model_executor.models.minimax_h3.checkpoint import resolve_minimax_h3_encoder_model_root

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.fixture
def checkpoint_tensors():
    shapes = {
        "adaln_t_table": (3, 2),
        "adaln_basis": (2, 4),
        "adaln_mean": (4,),
        "video_patch_proj.weight": (8, 8),
        "video_patch_proj.bias": (8,),
        "audio_patch_proj.weight": (8, 2),
        "audio_patch_proj.bias": (8,),
        "condition_proj.weight": (8, 6),
        "condition_proj.bias": (8,),
        "rope.inv_freq": (2,),
        "token_refiner.final_norm.weight": (8,),
        "blocks.0.adaln_proj.linear.weight": (144, 2),
        "blocks.0.adaln_proj.linear.bias": (144,),
        "final_layer.adaln_proj.linear.weight": (16, 2),
        "final_layer.adaln_proj.linear.bias": (16,),
        "final_layer.norm.weight": (8,),
        "final_layer.video_out.weight": (8, 8),
        "final_layer.video_out.bias": (8,),
        "final_layer.audio_out.weight": (2, 8),
        "final_layer.audio_out.bias": (2,),
    }
    for prefix in ("blocks.0", "token_refiner.blocks.0"):
        for suffix, shape in {
            "norm1.weight": (8,),
            "norm2.weight": (8,),
            "attn.q_norm.weight": (4,),
            "attn.k_norm.weight": (4,),
            "attn.qkv_proj.weight": (24, 8),
            "attn.out_proj.weight": (8, 8),
            "mlp.fc1.weight": (32, 8),
            "mlp.fc2.weight": (8, 16),
        }.items():
            shapes[f"{prefix}.{suffix}"] = shape
    return {name: torch.zeros(shape, dtype=torch.bfloat16) for name, shape in shapes.items()}


def test_inspect_compressed_checkpoint_derives_native_architecture(tmp_path, checkpoint_tensors):
    path = tmp_path / "hybrid.safetensors"
    save_file(checkpoint_tensors, path)
    spec = MiniMaxH3SingleFileSpec.from_file(path)
    config = spec.transformer_config
    assert config["hidden_size"] == 8
    assert config["num_layers"] == 1
    assert config["token_refiner_num_layers"] == 1
    assert config["num_attention_heads"] == 2
    assert config["attention_head_dim"] == 4
    assert config["time_embed_dim"] == 2
    assert config["adaln_curve_grid"] == 3
    assert config["latents_dim"] == 2
    assert config["audio_latents_dim"] == 2
    assert config["text_dim"] == 6
    assert config["ffn_hidden_size"] == 16


def test_inspect_accepts_fp16_adaln_projections(tmp_path, checkpoint_tensors):
    for name in checkpoint_tensors:
        if ".adaln_proj." in name:
            checkpoint_tensors[name] = checkpoint_tensors[name].half()
    path = tmp_path / "comfy_org_pruned.safetensors"
    save_file(checkpoint_tensors, path)
    assert MiniMaxH3SingleFileSpec.from_file(path).transformer_config["num_layers"] == 1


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
    path = tmp_path / "invalid.safetensors"
    save_file(tensors, path)
    with pytest.raises(ValueError, match=message):
        MiniMaxH3SingleFileSpec.from_file(path)


def test_single_file_config_preserves_h3_architecture_and_reference_inputs(tmp_path, checkpoint_tensors):
    path = tmp_path / "hybrid.safetensors"
    save_file(checkpoint_tensors, path)
    config = OmniDiffusionConfig(model=str(path), model_class_name="MiniMaxH3ModularPipeline")
    config.enrich_config()
    assert config.model_class_name == "MiniMaxH3Pipeline"
    assert config.diffusion_load_format == "default"
    assert config.tf_model_config.to_dict()["adaln_curve_grid"] == 3
    assert config.tf_model_config.to_dict()["hidden_size"] == 8
    assert config.supports_multimodal_inputs
    assert config.supports_mixed_reference_inputs


def test_single_file_resolves_serving_stage_without_hub_discovery(tmp_path, checkpoint_tensors, monkeypatch):
    def unexpected_discovery(*args, **kwargs):
        pytest.fail("single-file H3 must not resolve its local filename as a Hub repository")

    monkeypatch.setattr(StageConfigFactory, "create_from_model", unexpected_discovery)
    path = tmp_path / "hybrid.safetensors"
    save_file(checkpoint_tensors, path)
    resolved = resolve_omni_config(
        str(path),
        trust_remote_code=False,
        deploy_config_path=None,
        cli_overrides={"model_class_name": "MiniMaxH3Pipeline"},
        stage_overrides=None,
        strategy_config_path=None,
    )
    assert len(resolved.stage_configs) == 1


@pytest.mark.parametrize("task", ["fl2va", "ref2va"])
@pytest.mark.parametrize("custom_base", [False, True])
def test_single_file_disaggregated_uses_file_for_dit_and_base_for_encoder(tmp_path, monkeypatch, task, custom_base):
    path = tmp_path / "hybrid.safetensors"
    path.touch()
    base = tmp_path / "base"
    (base / "FL2VA" / "text_encoder").mkdir(parents=True)
    args = {"base_model": str(base), "base_revision": "custom-revision"} if custom_base else {}
    resolved = resolve_omni_config(
        str(path),
        trust_remote_code=False,
        deploy_config_path="vllm_omni/deploy/minimax_h3_disaggregated.yaml",
        cli_overrides={"model_class_name": "MiniMaxH3Pipeline", "task_type": task, "custom_pipeline_args": args},
        stage_overrides=None,
        strategy_config_path=None,
    )
    encoder, dit = resolved.stage_configs
    assert encoder.model_config.model == (str(base) if custom_base else MINIMAX_H3_BASE_MODEL)
    assert encoder.model_config.revision == ("custom-revision" if custom_base else MINIMAX_H3_BASE_REVISION)
    assert encoder.model_config.task_type == "fl2va"
    assert dit.model_config.model == str(path)
    assert dit.diffusion_config.custom_pipeline_args == args
    assert resolve_minimax_h3_diffusion_model_path(str(path), None, task) == str(path)
    if custom_base:
        assert resolve_minimax_h3_encoder_model_root(str(base), "custom-revision", "fl2va") == str(
            base / "FL2VA" / "text_encoder"
        )
        monkeypatch.setattr(stage_init_utils, "resolve_worker_cls", lambda _args: None)
        encoder_args = stage_init_utils.build_engine_args_dict_from_omni_stage_config(encoder, model=str(path))
        dit_args = stage_init_utils.build_engine_args_dict_from_omni_stage_config(dit, model=str(path))
        assert encoder_args["model"] == str(base / "FL2VA" / "text_encoder")
        assert dit_args["model"] == str(path)


def test_single_file_disaggregated_decoder_uses_base_components(tmp_path, monkeypatch):
    path = tmp_path / "hybrid.safetensors"
    path.touch()
    base = str(tmp_path / "base")
    (tmp_path / "base" / "FL2VA").mkdir(parents=True)
    resolved = resolve_omni_config(
        str(path),
        trust_remote_code=False,
        deploy_config_path="vllm_omni/deploy/minimax_h3_disaggregated_decode.yaml",
        cli_overrides={
            "model_class_name": "MiniMaxH3Pipeline",
            "task_type": "ref2va",
            "custom_pipeline_args": {"base_model": base, "base_revision": "revision"},
        },
        stage_overrides=None,
        strategy_config_path=None,
    )
    encoder, dit, decoder = resolved.stage_configs
    assert encoder.model_config.model == base
    assert dit.model_config.model == str(path)
    assert decoder.model_config.model == decoder.diffusion_config.model == base
    assert decoder.model_config.revision == decoder.diffusion_config.revision == "revision"
    assert decoder.model_config.task_type == decoder.diffusion_config.task_type == "fl2va"
    monkeypatch.setattr(stage_init_utils, "resolve_worker_cls", lambda _args: None)
    decoder_args = stage_init_utils.build_engine_args_dict_from_omni_stage_config(decoder, model=str(path))
    assert decoder_args["model"] == str(tmp_path / "base" / "FL2VA")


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
    checkpoint_tensors["blocks.0.attn.qkv_proj.weight"] = torch.arange(192).reshape(24, 8).to(torch.bfloat16)
    checkpoint_dir = tmp_path.joinpath(*folders)
    checkpoint_dir.mkdir(parents=True)
    path = checkpoint_dir / filename
    save_file(checkpoint_tensors, path)
    if as_symlink:
        blob = tmp_path / "blobs" / "blob_without_extension"
        blob.parent.mkdir()
        path.rename(blob)
        path.symlink_to(blob)
    save_file(checkpoint_tensors, checkpoint_dir / "unrelated.safetensors")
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
        with pytest.raises(ValueError, match="holds one DiT"):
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


def test_single_file_rejects_file_backed_offload(tmp_path, checkpoint_tensors, monkeypatch):
    monkeypatch.setattr(pipeline_module, "get_local_device", lambda: torch.device("cuda"))
    monkeypatch.setattr(pipeline_module, "current_omni_platform", SimpleNamespace(is_cuda=lambda: True))
    root = tmp_path / "base" / "FL2VA"
    root.mkdir(parents=True)
    (root / "model_index.json").write_text(json.dumps({"_minimax_h3": {"partition": "fl2va"}}))
    path = tmp_path / "h3.safetensors"
    save_file(checkpoint_tensors, path)
    config = OmniDiffusionConfig(
        model=str(path),
        model_class_name="MiniMaxH3Pipeline",
        task_type="fl2va",
        num_gpus=1,
        enforce_eager=True,
        custom_pipeline_args={"base_model": str(tmp_path / "base")},
        additional_config={"minimax_h3_file_backed_offload": True},
    )
    config.enrich_config()
    with pytest.raises(ValueError, match="file-backed offload requires native BF16 FL2VA"):
        pipeline_module.MiniMaxH3Pipeline(od_config=config)


def _single_file_pipeline_inputs(tmp_path, checkpoint_tensors, monkeypatch):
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
        json.dumps({"_minimax_h3": {"partition": "fl2va", "tasks": ["t2va", "fl2va"]}})
    )
    path = tmp_path / "h3.safetensors"
    save_file(checkpoint_tensors, path)
    config = OmniDiffusionConfig(
        model=str(path),
        model_class_name="MiniMaxH3Pipeline",
        task_type="fl2va",
        model_loaded={"text_encoder": False, "vae_encoder": True},
        custom_pipeline_args={"base_model": str(base)},
    )
    config.enrich_config()
    return root, config


@pytest.mark.parametrize("adapter", ["vdn", "regenerate", "fasth3"])
def test_single_file_rejects_grouped_qkv_fusion_adapters(tmp_path, checkpoint_tensors, monkeypatch, adapter):
    _, config = _single_file_pipeline_inputs(tmp_path, checkpoint_tensors, monkeypatch)
    if adapter == "vdn":
        vdn = SimpleNamespace(check_serving_contract=lambda **_kwargs: None, config=None)
        monkeypatch.setattr(pipeline_module.VDNCheckpoint, "from_od_config", staticmethod(lambda *_args: vdn))
        monkeypatch.setattr(h3.MiniMaxH3DiTModel, "enable_vdn", lambda self, _config: None)
    elif adapter == "regenerate":
        regenerate = SimpleNamespace(check_serving_contract=lambda **_kwargs: None)
        monkeypatch.setattr(pipeline_module, "resolve_regenerate_adapter", lambda *_args: regenerate)
    else:
        monkeypatch.setattr(
            pipeline_module, "resolve_fasth3_fusion", lambda *_args: SimpleNamespace(requires_vsa=False)
        )
    with pytest.raises(ValueError, match="grouped QKV layout"):
        pipeline_module.MiniMaxH3Pipeline(od_config=config)


@pytest.mark.parametrize(
    ("option", "message"),
    [("controlnet_model_path", "full-width AdaLN"), ("transformer_checkpoint", "both supply the DiT")],
)
def test_single_file_rejects_other_dit_inputs_before_loading_components(
    tmp_path, checkpoint_tensors, monkeypatch, option, message
):
    _, config = _single_file_pipeline_inputs(tmp_path, checkpoint_tensors, monkeypatch)
    if option == "controlnet_model_path":
        config.controlnet_model_path = str(tmp_path / "control.safetensors")
    else:
        config.additional_config[option] = str(tmp_path / "merged" / "transformer")
    resolve_root = SimpleNamespace(calls=0)

    def record_root(*args, **kwargs):
        resolve_root.calls += 1
        raise AssertionError("components must not be resolved")

    monkeypatch.setattr(pipeline_module, "_resolve_minimax_h3_model_root", record_root)
    with pytest.raises(ValueError, match=message):
        pipeline_module.MiniMaxH3Pipeline(od_config=config)
    assert resolve_root.calls == 0


def test_single_file_ignores_packed_dit_in_base_tree(tmp_path, checkpoint_tensors, monkeypatch):
    root, config = _single_file_pipeline_inputs(tmp_path, checkpoint_tensors, monkeypatch)
    (root / "transformer").mkdir()
    (root / "transformer" / "nvfp4_weights.safetensors").write_bytes(b"not read in single-file mode")
    pipeline = pipeline_module.MiniMaxH3Pipeline(od_config=config)
    assert [source.prefix for source in pipeline.weights_sources] == ["transformer."]
    assert pipeline.weights_sources[0].model_or_path == str(tmp_path)


def test_single_file_disaggregated_reads_base_from_dit_stage_args(tmp_path):
    path = tmp_path / "hybrid.safetensors"
    path.touch()
    base = tmp_path / "yaml-base"
    (base / "FL2VA").mkdir(parents=True)
    deploy = open("vllm_omni/deploy/minimax_h3_disaggregated_decode.yaml", encoding="utf-8").read()
    stage = "  - stage_id: 1\n"
    assert deploy.count(stage) == 1
    deploy = deploy.replace(
        stage, f"{stage}    custom_pipeline_args:\n      base_model: {base}\n      base_revision: yaml-revision\n"
    )
    deploy_path = tmp_path / "deploy.yaml"
    deploy_path.write_text(deploy, encoding="utf-8")
    resolved = resolve_omni_config(
        str(path),
        trust_remote_code=False,
        deploy_config_path=str(deploy_path),
        cli_overrides={"model_class_name": "MiniMaxH3Pipeline", "task_type": "fl2va"},
        stage_overrides=None,
        strategy_config_path=None,
    )
    encoder, dit, decoder = resolved.stage_configs
    assert dit.diffusion_config.custom_pipeline_args["base_model"] == str(base)
    assert encoder.model_config.model == decoder.model_config.model == decoder.diffusion_config.model == str(base)
    assert encoder.model_config.revision == decoder.diffusion_config.revision == "yaml-revision"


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
    assert captured["revision"] == "pinned-base-revision"


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        (None, (MINIMAX_H3_BASE_MODEL, MINIMAX_H3_BASE_REVISION)),
        ({"base_model": MINIMAX_H3_BASE_MODEL}, (MINIMAX_H3_BASE_MODEL, MINIMAX_H3_BASE_REVISION)),
        ({"base_revision": "main"}, (MINIMAX_H3_BASE_MODEL, "main")),
        ({"base_model": "/models/minimax-h3"}, ("/models/minimax-h3", None)),
        ({"base_model": "org/fork", "base_revision": "abc"}, ("org/fork", "abc")),
    ],
)
def test_base_source_pins_only_the_default_repository(args, expected):
    assert resolve_minimax_h3_base_source(args) == expected
