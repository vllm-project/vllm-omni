# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Native H3 construction/source parity, without a downloaded weight payload."""

import importlib
import json
import os
import shutil
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn
from transformers.dynamic_module_utils import get_class_from_dynamic_module
from vllm.utils.torch_utils import set_default_torch_dtype

from vllm_omni.diffusion.models.minimax_h3.unified_build import (
    _vae_writer,
    declare_native_components,
    validate_native_profile,
    write_native_vae,
)
from vllm_omni.diffusion.models.minimax_h3.vae import MiniMaxH3AudioVAE, MiniMaxH3VideoVAE
from vllm_omni.diffusion.weight_management.errors import ConstructionError
from vllm_omni.diffusion.weight_management.interfaces import WeightBackend
from vllm_omni.diffusion.weight_management.loader.catalog import build_catalog
from vllm_omni.diffusion.weight_management.loader.context import StructureContext
from vllm_omni.diffusion.weight_management.loader.loader import StructureFacts, _modules, _postcheck, _sources
from vllm_omni.diffusion.weight_management.startup import clear_process_weight_backend, set_process_weight_backend
from vllm_omni.model_executor.models.minimax_h3.conditioning import MiniMaxH3EncoderMediaInput
from vllm_omni.model_executor.models.minimax_h3.encoder_processing import PreparedEncoderInputs

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.fixture
def unified():
    owner = object()
    set_process_weight_backend(WeightBackend.UNIFIED, owner=owner)
    try:
        yield
    finally:
        clear_process_weight_backend(owner=owner)


def _config(**overrides):
    values = dict(
        model="MiniMaxAI/MiniMax-H3",
        additional_config={},
        enforce_eager=True,
        cache_config={"minimax_h3_adaln_cache": False},
        task_type="fl2va",
        cache_backend="none",
    )
    values.update(overrides)
    return SimpleNamespace(**values)


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"additional_config": {"minimax_h3_adaln_cache_path": "unopened.safetensors"}}, "adaln_cache_path"),
        ({"additional_config": {"video_vae_decoder": "unopened.safetensors"}}, "video_vae_decoder"),
        ({"additional_config": {"lightvae_decoder_path": "unopened.safetensors"}}, "lightvae_decoder_path"),
        ({"additional_config": {"offline_quantization": {"components": {"video_vae": {}}}}}, "offline_quantization"),
        ({"quantization_config": object()}, "quantization_config"),
        ({"cache_config": {"minimax_h3_adaln_cache": False, "minimax_h3_adaln_offload": True}}, "adaln_offload"),
        ({"task_type": "ref2va"}, "select fl2va"),
    ],
)
def test_native_profile_rejects_unsupported_options_before_tensor_reads(unified, overrides, match):
    with StructureContext() as context:
        with pytest.raises(ConstructionError, match=match):
            validate_native_profile(_config(**overrides))
        context.check_violations()


@pytest.mark.parametrize("task", [None, "auto"])
def test_native_profile_resolves_local_partition(unified, tmp_path, task):
    local = tmp_path / "FL2VA"
    local.mkdir()
    validate_native_profile(_config(model=str(local), task_type=task))
    with pytest.raises(ConstructionError, match="select fl2va"):
        validate_native_profile(_config(model=str(tmp_path), task_type=task))


@pytest.mark.parametrize(
    "cache_config",
    [
        None,
        {},
        {"minimax_h3_adaln_cache": True},
        {"minimax_h3_adaln_cache": False},
        SimpleNamespace(minimax_h3_adaln_cache=True),
    ],
)
def test_native_profile_accepts_in_memory_adaln_cache_without_payload_reads(unified, cache_config):
    with StructureContext() as context:
        validate_native_profile(_config(cache_config=cache_config))
        context.check_violations()


def test_native_profile_accepts_postcommit_generic_compilation(unified):
    with StructureContext() as context:
        validate_native_profile(_config(enforce_eager=False))
        context.check_violations()


def test_native_profile_keeps_legacy_options_untouched():
    validate_native_profile(_config(lora_path="legacy.safetensors", cache_config={}))


def test_native_profile_defers_dynamic_peft_headers_to_loader(unified):
    with StructureContext() as context:
        validate_native_profile(_config(lora_path="unopened.safetensors", max_lora_rank=8))
        context.check_violations()


def test_native_profile_accepts_online_fp8_for_registered_loader_processing(unified):
    """Online method layouts are validated by Loader before any payload reads."""
    from vllm_omni.quantization.factory import build_quant_config

    validate_native_profile(_config(quantization_config=build_quant_config("fp8")))


@pytest.mark.parametrize("source", ["checkpoint", "release", "tilde", "hub"])
def test_native_profile_resolves_configured_vdn_before_admission(unified, tmp_path, monkeypatch, source):
    """Admit the existing VDN resolver's sources without changing configured identity."""
    from tests.diffusion.models.minimax_h3.test_vdnh3 import _write_artifact
    from vllm_omni.diffusion.models.minimax_h3 import vdnh3

    release = tmp_path / "release"
    root = release / vdnh3.VDN_CHECKPOINT
    _write_artifact(root)
    prefetch = Mock()
    snapshot = Mock(return_value=str(release))
    monkeypatch.setattr(vdnh3, "prefetch_subfolders", prefetch)
    monkeypatch.setattr(vdnh3.hf_api(), "snapshot_download", snapshot)
    path = {
        "checkpoint": str(root),
        "release": str(release),
        "tilde": "~/" + os.path.relpath(release, Path.home()),
        "hub": "OpenVDN/vdn-minimax-h3",
    }[source]
    config = _config(lora_path=path, diffusion_attention_backend="VDNH3_ATTN", parallel_config=SimpleNamespace())
    with StructureContext() as context:
        validate_native_profile(config)
        checkpoint = vdnh3.VDNCheckpoint.from_od_config(
            config, SimpleNamespace(arch=SimpleNamespace(attention_head_dim=4))
        )
        checkpoint.check_serving_contract(partition="fl2va", od_config=config)
        context.check_violations()
    assert checkpoint.root.resolve() == root.resolve()
    assert config.lora_path == path
    if source == "hub":
        prefetch.assert_called_with(path, [vdnh3.VDN_CHECKPOINT], include_root_metadata=False)
        snapshot.assert_called_with(
            repo_id=path,
            allow_patterns=[f"{vdnh3.VDN_CHECKPOINT}/*", f"{vdnh3.VDN_CHECKPOINT}/**"],
            local_files_only=True,
        )
    else:
        prefetch.assert_not_called()
        snapshot.assert_not_called()


def test_unified_decoder_does_not_claim_constructor_weights():
    from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3_decoder import MiniMaxH3DecoderPipeline

    decoder = MiniMaxH3DecoderPipeline.__new__(MiniMaxH3DecoderPipeline)
    nn.Module.__init__(decoder)
    decoder.codec = nn.Linear(2, 2)
    decoder._unified_weights = True
    assert decoder.load_weights(iter(())) == set()
    decoder._unified_weights = False
    assert decoder.load_weights(iter(())) == {"codec.weight", "codec.bias"}


def test_unified_output_release_does_not_depend_on_legacy_offloader_hooks(monkeypatch):
    from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline

    pipeline = MiniMaxH3Pipeline.__new__(MiniMaxH3Pipeline)
    nn.Module.__init__(pipeline)
    pipeline._unified_weights = True
    pipeline._release_stage_outputs = True
    pipeline._model_cpu_offload_modules = []
    monkeypatch.setattr(pipeline, "_is_output_owner_rank", lambda: False)
    output = pipeline._offload_model_cpu_stage_output(torch.ones(2, 3, dtype=torch.uint8))
    assert output.is_meta and output.shape == (2, 3) and output.dtype == torch.uint8
    pipeline._unified_weights = False
    original = torch.ones(2, 3)
    assert pipeline._offload_model_cpu_stage_output(original) is original


def test_vae_writer_requires_every_parameter_and_persistent_buffer():
    module = nn.Linear(2, 2)
    module.register_buffer("filter", torch.zeros(2))
    module.register_buffer("derived", torch.zeros(1), persistent=False)
    with pytest.raises(ValueError, match="missing.*filter"):
        write_native_vae(module, [("weight", torch.ones(2, 2)), ("bias", torch.ones(2))])
    stream = [(name, torch.ones_like(value)) for name, value in module.state_dict().items()]
    assert write_native_vae(module, stream) == {"weight", "bias", "filter"}
    assert module.derived.item() == 0
    with pytest.raises(ValueError, match="duplicate"):
        write_native_vae(module, [stream[0], stream[0]])


def test_vae_writer_preserves_each_tensor_load_dtype_before_final_storage():
    module = nn.Linear(1, 1, bias=False)
    module.register_buffer("filter", torch.zeros(1))
    source = torch.tensor([1.003], dtype=torch.float32)
    parameter = module.weight
    write_native_vae(
        module,
        [("weight", source.reshape(1, 1)), ("filter", source)],
        load_dtypes={"weight": torch.bfloat16, "filter": torch.float32},
    )
    assert module.weight is parameter and parameter.dtype == torch.float32
    assert parameter.item() == source.bfloat16().float().item() != source.item()
    torch.testing.assert_close(module.filter, source, rtol=0, atol=0)


def _weight_norm_codec():
    """Build the released decoder's actual convolution parametrization."""
    model = nn.Module()
    model.decoder = nn.Module()
    model.decoder.conv_post = torch.nn.utils.parametrizations.weight_norm(nn.Conv1d(8, 1, 7, bias=False))
    return model


@pytest.mark.parametrize("old_keys", [False, True])
def test_vae_writer_loads_released_weight_norm_keys_with_native_rounding(old_keys):
    model = _weight_norm_codec()
    reference = _weight_norm_codec().bfloat16()
    canonical = tuple(model.state_dict())
    values = [torch.full_like(tensor, 1.003) for tensor in model.state_dict().values()]
    names = ("decoder.conv_post.weight_g", "decoder.conv_post.weight_v") if old_keys else canonical
    weights = list(zip(names, values, strict=True))
    reference.load_state_dict(dict(weights), strict=True)
    reference.float()
    identities = {name: id(parameter) for name, parameter in model.named_parameters()}
    written = write_native_vae(model, weights, load_dtypes=dict.fromkeys(canonical, torch.bfloat16))
    assert written == set(canonical)
    assert identities == {name: id(parameter) for name, parameter in model.named_parameters()}
    for name, actual in model.state_dict().items():
        torch.testing.assert_close(actual, reference.state_dict()[name], rtol=0, atol=0)


@pytest.mark.parametrize("old_first", [False, True])
def test_vae_writer_rejects_old_and_new_weight_norm_duplicates(old_first):
    model = _weight_norm_codec()
    canonical, value = next(iter(model.state_dict().items()))
    old = "decoder.conv_post.weight_g"
    names = (old, canonical) if old_first else (canonical, old)
    with pytest.raises(ValueError, match="duplicate.*parametrizations.weight.original0"):
        write_native_vae(model, [(name, value) for name in names])


def test_vae_writer_requires_both_released_weight_norm_originals():
    model = _weight_norm_codec()
    value = next(iter(model.state_dict().values()))
    with pytest.raises(ValueError, match="missing.*parametrizations.weight.original1"):
        write_native_vae(model, [("decoder.conv_post.weight_g", value)])


def test_fast_audio_writer_validates_released_pairs_before_folding(monkeypatch):
    from vllm_omni.diffusion.models.minimax_h3.ops.vae import audio_fast

    monkeypatch.setattr(audio_fast, "_supports_cuda_capability", lambda *_: True)
    model = _weight_norm_codec().to("meta")
    writer = _vae_writer(model)
    assert audio_fast.install_audio_vae_fast_ops(model, device=torch.device("cuda"), live_weights=True) == (1, 0)
    g = ("decoder.conv_post.weight_g", torch.ones(1, 1, 1))
    v = ("decoder.conv_post.weight_v", torch.ones(1, 8, 7))
    with monkeypatch.context() as peer:
        peer.setattr(torch, "_weight_norm", Mock(side_effect=AssertionError("nonproducer folded weights")))
        assert writer(model, [g, v]) == {"decoder.conv_post.weight"}
    model.to_empty(device="cpu")
    with pytest.raises(ValueError, match="missing.*original1"):
        writer(model, [g])
    with pytest.raises(ValueError, match="duplicate.*original0"):
        writer(model, [g, v, ("decoder.conv_post.parametrizations.weight.original0", g[1])])
    with pytest.raises(ValueError, match="shape"):
        writer(model, [(g[0], torch.ones(2)), v])
    weight = model.decoder.conv_post.weight
    assert writer(model, [g, v]) == {"decoder.conv_post.weight"}
    assert model.decoder.conv_post.weight is weight
    torch.testing.assert_close(weight, torch.full_like(weight, 56**-0.5))


def test_vae_writer_keeps_literal_weight_g_parameter_names():
    model = nn.Module()
    model.weight_g = nn.Parameter(torch.zeros(1))
    assert write_native_vae(model, [("weight_g", torch.ones(1))]) == {"weight_g"}
    assert model.weight_g.item() == 1
    with pytest.raises(ValueError, match="unexpected.*weight_v"):
        write_native_vae(model, [("weight_v", torch.ones(1))])


@pytest.fixture
def single_rank_tp():
    """Use the real one-rank Gloo group required by vLLM weight parameters."""
    from vllm.distributed.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
        get_tp_group,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.utils.network_utils import get_file_store_init_method

    try:
        init_distributed_environment(
            world_size=1,
            rank=0,
            local_rank=0,
            distributed_init_method=get_file_store_init_method(),
            backend="gloo",
        )
        initialize_model_parallel()
        yield get_tp_group()
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()


def test_native_qwen_builds_50_custom_layers_without_weight_reads(unified, tmp_path, single_rank_tp):
    from transformers import Qwen3VLConfig, Qwen3VLTextConfig, Qwen3VLVisionConfig

    from vllm_omni.diffusion.models.minimax_h3.encoder import MiniMaxH3Qwen3VLEncoder

    text = Qwen3VLTextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=52,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
    )
    vision = Qwen3VLVisionConfig(
        depth=1,
        hidden_size=32,
        intermediate_size=64,
        num_heads=4,
        num_position_embeddings=16,
        out_hidden_size=32,
    )
    Qwen3VLConfig(text_config=text.to_dict(), vision_config=vision.to_dict()).save_pretrained(tmp_path)
    with StructureContext() as context:
        encoder = MiniMaxH3Qwen3VLEncoder(
            str(tmp_path),
            device=torch.device("cpu"),
            load_model=True,
            encoder_group=single_rank_tp,
        )
        assert len(encoder.text_model.layers) == 50
        assert not hasattr(encoder.text_model, "norm")
        assert all(parameter.is_meta and parameter.dtype == torch.bfloat16 for parameter in encoder.parameters())
        assert encoder.vision.rotary_pos_emb._inv_freq.device.type == "cpu"
        assert encoder.vision.rotary_pos_emb._inv_freq.dtype == torch.float32
        context.check_violations()


@pytest.mark.parametrize("backend,tp_size", [("unified", 1), ("legacy", 1), ("unified", 2)])
@pytest.mark.parametrize("enforce_eager", [True, False])
@pytest.mark.parametrize(
    "additional_config,expected_cudnn_sdp",
    [
        ({}, True),
        ({"text_encoder_cudnn_sdp": False}, False),
        ({"text_encoder_cudnn_sdp": None}, None),
        ({"text_encoder_cudnn_sdp": 0}, None),
        ({"text_encoder_cudnn_sdp": "false"}, None),
    ],
    ids=["default", "disabled", "none", "integer", "string"],
)
def test_encoder_weight_structure_preserves_execution_ownership(
    monkeypatch, tmp_path, backend, tp_size, additional_config, expected_cudnn_sdp, enforce_eager
):
    from tests.diffusion.weight_management.fakes import make_startup_context
    from tests.diffusion.weight_management.offload.conftest import topology
    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as h3
    from vllm_omni.diffusion.weight_management.host.layout import build_layout
    from vllm_omni.diffusion.weight_management.loader.manifest import expected_manifest
    from vllm_omni.diffusion.weight_management.loader.reader import NativeReader
    from vllm_omni.diffusion.weight_management.offload.planner import UnifiedOffloader
    from vllm_omni.diffusion.weight_management.policy import HostPolicy, parse_policy_choice

    class DiT(nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()
            self.blocks = nn.ModuleList([nn.Linear(2, 2, bias=False)])

    class Encoder(nn.Module):
        cudnn_sdp = True

        def __init__(self, *args, load_model, encoder_group, **kwargs):
            super().__init__()
            self.encoder_group = encoder_group
            self.is_loaded = load_model
            if load_model:
                self.vision = nn.Module()
                self.vision.blocks = nn.ModuleList([nn.Linear(2, 2, bias=False)])
                self.text_model = nn.Module()
                self.text_model.layers = nn.ModuleList([nn.Linear(2, 2, bias=False)])

    root = tmp_path / "FL2VA"
    root.mkdir()
    (root / "model_index.json").write_text(json.dumps({"_minimax_h3": {"partition": "fl2va"}}))
    for name in ("transformer", "text_encoder"):
        folder = root / name
        folder.mkdir()
        save_file({"weight": torch.ones(2, 2)}, folder / "model.safetensors")
    monkeypatch.setattr(h3, "MiniMaxH3DiTModel", DiT)
    monkeypatch.setattr(h3, "MiniMaxH3Qwen3VLEncoder", Encoder)
    video_vae = Mock(return_value=None)
    monkeypatch.setattr(h3, "MiniMaxH3VideoVAE", video_vae)
    compile_allowed = Mock(return_value=not enforce_eager)
    monkeypatch.setattr(h3, "vae_compile_allowed", compile_allowed)
    monkeypatch.setattr(h3, "MiniMaxH3AudioVAE", lambda *a, **k: None)
    monkeypatch.setattr(h3, "get_local_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(h3.Qwen2TokenizerFast, "from_pretrained", Mock())
    monkeypatch.setattr(
        h3.Qwen3VLProcessor,
        "from_pretrained",
        Mock(return_value=SimpleNamespace(image_processor=SimpleNamespace(merge_size=1))),
    )

    monkeypatch.setattr(h3, "_broadcast_rank0_result", lambda result, error: result)
    monkeypatch.setattr(h3, "_publish_any_rank_exception", lambda error: None)
    monkeypatch.setattr(h3, "_broadcast_tensor", lambda value, **k: value)
    ids, tags = torch.tensor([1]), torch.tensor([0])
    monkeypatch.setattr(h3, "build_minimax_h3_presentation", lambda *a, **k: (ids, tags))
    monkeypatch.setattr(NativeReader, "_read", Mock(side_effect=AssertionError("payload read")))
    config = OmniDiffusionConfig(
        model=str(root),
        task_type="fl2va",
        enforce_eager=enforce_eager,
        cache_config={},
        weight_backend=backend,
        additional_config=additional_config,
        parallel_config={"text_encoder_tp_size": tp_size},
    )
    owner = object()
    set_process_weight_backend(WeightBackend(backend), owner=owner)
    signatures = []
    try:
        for rank in (0, 1) if tp_size == 1 else (0, 1, 2):
            monkeypatch.setattr(h3, "_dit_rank_world", lambda: (None, rank, 4))
            monkeypatch.setattr(h3, "_dit_cpu_rank_world", lambda: (None, rank, 4))
            execution_group = h3._SingleRankEncoderGroup(rank)
            if tp_size > 1:
                execution_group = SimpleNamespace(world_size=tp_size, rank_in_group=rank if rank < tp_size else -1)
            monkeypatch.setattr(h3.MiniMaxH3Pipeline, "_build_text_encoder_group", lambda *a: execution_group)
            if backend == "unified":
                execution_group = SimpleNamespace(world_size=tp_size, rank_in_group=rank % tp_size)
                monkeypatch.setattr(h3.dist, "is_initialized", lambda: True)
                monkeypatch.setattr(h3, "get_text_encoder_tp_group", lambda *args: execution_group)
            with StructureContext() if backend == "unified" else nullcontext() as context:
                if expected_cudnn_sdp is None:
                    with pytest.raises(ValueError, match="text_encoder_cudnn_sdp must be a bool"):
                        h3.MiniMaxH3Pipeline(od_config=config)
                    return
                pipeline = h3.MiniMaxH3Pipeline(od_config=config)
                assert video_vae.call_args.kwargs["allow_decoder_compile"] is (
                    backend == "legacy" and not enforce_eager
                )
                assert bool(compile_allowed.call_count) is (backend == "legacy")
                assert pipeline.text_encoder.cudnn_sdp is expected_cudnn_sdp
                assert pipeline.text_encoder_group is execution_group
                assert pipeline.text_encoder.is_loaded == (backend == "unified" or rank < tp_size)
                assert (
                    any(s.prefix == "text_encoder." for s in pipeline.weights_sources)
                    == pipeline.text_encoder.is_loaded
                )
                encode = Mock(return_value=torch.ones(1, 2))
                monkeypatch.setattr(pipeline, "_distribute_encode_inputs", lambda *a: ids)
                monkeypatch.setattr(pipeline, "_encode_text_hidden", encode)
                prepared: PreparedEncoderInputs = PreparedEncoderInputs(
                    images=[],
                    qwen_videos=[],
                    prompt="test",
                    media=MiniMaxH3EncoderMediaInput(
                        task="fl2va", height=16, width=16, num_frames=1, latent_t=1, audio_t=1
                    ),
                    condition_labels=[],
                    video_timestamps=[],
                )
                pipeline.encode_prompt(prepared if rank == 0 else None)
                assert encode.call_count == int((backend == "unified" and tp_size > 1) or rank < tp_size)
                if context is None:
                    continue
                modules = _modules(pipeline)
                sources, _ = _sources(modules, context.declarations)
                catalog = build_catalog(pipeline, sources=sources)
                catalog.require_complete()
                if not pipeline.text_encoder.is_loaded:
                    assert "text_encoder" not in catalog.entries
                    context.check_violations()
                    continue
                group = catalog.entries["text_encoder"].decl.shard_group
                assert (group.size, group.rank) == (tp_size, rank % tp_size)
                manifest = expected_manifest(catalog)
                ctx = replace(make_startup_context(), od_config=config)
                reader = NativeReader(ctx, context.trap)
                identities = reader.prepare(pipeline, catalog, context.declarations, modules, manifest)
                policy = parse_policy_choice("module", None, host=HostPolicy(False, 0))
                plan = UnifiedOffloader(ctx).plan(catalog, topology(), policy)
                layout = build_layout(plan.host_request(), manifest)
                signatures.append((catalog.entries, identities, manifest.digest(), layout.plan_fingerprint))
                assert layout.local_files
                context.check_violations()
                reader.close()
        if backend == "unified" and tp_size == 1:
            assert signatures[0] == signatures[1]
            monkeypatch.setattr(
                h3, "get_text_encoder_tp_group", Mock(side_effect=AssertionError("absent encoder group"))
            )
            without_encoder = replace(config, model_loaded={"text_encoder": False})
            with StructureContext() as absent_context:
                pipeline = h3.MiniMaxH3Pipeline(od_config=without_encoder)
                assert pipeline.text_encoder is None and pipeline.text_encoder_group is None
                assert not any(source.prefix == "text_encoder." for source in pipeline.weights_sources)
                absent_context.check_violations()
    finally:
        clear_process_weight_backend(owner=owner)


def _native_metadata_checkpoint(tmp_path):
    """Copy and shrink the pinned native metadata without creating weight payloads.

    MINIMAX_H3_NATIVE_FIXTURE names a local metadata/source-only snapshot's root;
    no network, checkpoint payload or substitute model is used by this test.
    """
    fixture = os.environ.get("MINIMAX_H3_NATIVE_FIXTURE", "")
    if not fixture:
        pytest.skip("set MINIMAX_H3_NATIVE_FIXTURE to the pinned native metadata/source snapshot")
    root = tmp_path / "FL2VA"
    for part in ("video_vae", "audio_vae"):
        path = root / part
        shutil.copytree(Path(fixture) / "FL2VA" / part, path)
        config = json.loads((path / "config.json").read_text())
        if part == "video_vae":
            source = json.loads((path / "source/config.json").read_text())
            source.update(
                ch=32,
                ch_mult=[1, 1],
                space_down=[2, 1],
                space_up=[1, 2],
                time_down=[1, 1],
                embed_dim=4,
                z_channels=4,
                num_res_blocks=1,
            )
            source["vit_decoder_kwargs"].update(heads=2, dim_head=16, num_layers=1)
            (path / "source/config.json").write_text(json.dumps(source))
            config.update(
                latent_channels=4, latents_mean=[0.0] * 4, latents_std=[1.0] * 4, vae_clip_length=1, vae_token_drop=0
            )
        else:
            (path / "config.yaml").write_text("model_config:\n  decoder_dim: 128\n  vae_latent_channels: 32\n")
            metadata = json.loads((path / config["source_metadata_path"]).read_text())
            metadata["metadata"]["kwargs"]["encoder_rates"] = [2]
            (path / config["source_metadata_path"]).write_text(json.dumps(metadata))
        (path / "config.json").write_text(json.dumps(config))
    return root


@pytest.fixture
def native_metadata_checkpoint(tmp_path):
    return _native_metadata_checkpoint(tmp_path)


@pytest.fixture
def native_checkpoint(tmp_path):
    """Generate tiny native weights from the reusable metadata-only bundle."""
    root = _native_metadata_checkpoint(tmp_path)
    for part in ("video_vae", "audio_vae"):
        path = root / part
        config = json.loads((path / "config.json").read_text())
        if part == "video_vae":
            source = json.loads((path / "source/config.json").read_text())
        wrapper = get_class_from_dynamic_module(config["auto_map"]["AutoModel"], str(path))
        namespace = importlib.import_module(wrapper.__module__)
        if part == "video_vae":
            model, _unused = namespace.AutoencoderKLLegacy.from_config(source, return_unused_kwargs=True)
            weights_path = path / "source" / config["source_safetensors_path"]
        else:
            model = namespace.DacAudioVAE(
                encoder_rates=[2],
                decoder_rates=[5, 5, 2, 2, 2, 2, 2],
                attn_proj=True,
                decoder_type="bigvgan",
                decoder_dim=128,
                vae_latent_channels=32,
                sample_rate=32000,
            )
            weights_path = path / config["source_safetensors_path"]
        tensors = model.state_dict()
        if part == "audio_vae":
            tensors = {
                name.replace(".parametrizations.weight.original0", ".weight_g").replace(
                    ".parametrizations.weight.original1", ".weight_v"
                ): tensor
                for name, tensor in tensors.items()
            }
            assert any(name.endswith(".weight_g") for name in tensors)
            assert not any(".parametrizations.weight." in name for name in tensors)
        save_file(tensors, str(weights_path))
    return root


@pytest.mark.parametrize("mode", ["full", "decode", "encode"])
@pytest.mark.parametrize("stage_dtype", [torch.float32, torch.bfloat16])
def test_native_vae_structure_sources_and_written_bytes_match_legacy(native_checkpoint, mode, stage_dtype):
    options = dict(
        device=torch.device("cpu"), trust_remote_code=True, decode_only=mode == "decode", encode_only=mode == "encode"
    )
    with set_default_torch_dtype(stage_dtype):
        legacy_video = MiniMaxH3VideoVAE(str(native_checkpoint / "video_vae"), **options)
        legacy_audio = MiniMaxH3AudioVAE(str(native_checkpoint / "audio_vae"), **options)
    owner = object()
    set_process_weight_backend(WeightBackend.UNIFIED, owner=owner)
    try:
        with StructureContext() as context:
            pipeline = nn.Module()
            with set_default_torch_dtype(stage_dtype):
                pipeline.video_vae = MiniMaxH3VideoVAE(str(native_checkpoint / "video_vae"), **options)
                pipeline.audio_vae = MiniMaxH3AudioVAE(str(native_checkpoint / "audio_vae"), **options)
            pipeline.vae = pipeline.video_vae
            declare_native_components(pipeline)
            modules = _modules(pipeline)
            sources, data_ids = _sources(modules, context.declarations)
            _postcheck(modules, data_ids, StructureFacts())
            catalog = build_catalog(pipeline, sources=sources)
            catalog.require_complete()
            assert all(parameter.is_meta for parameter in pipeline.parameters())
            assert all(tensor.source is not None for entry in catalog.entries.values() for tensor in entry.tensors)
            assert pipeline.video_vae.remote.model is pipeline.video_vae.model is pipeline.vae.model
            assert pipeline.audio_vae.remote.model is pipeline.audio_vae.model
            assert pipeline.video_vae._stager is pipeline.audio_vae._stager is None
            declarations = tuple(context.declarations.values())
            context.check_violations()
            context.seal()
            for declaration in declarations:
                module = declaration.module
                derived = [
                    (child, name, value.clone())
                    for child in module.modules()
                    for name, value in child._buffers.items()
                    if name in child._non_persistent_buffers_set
                ]
                module.to_empty(device="cpu")
                for child, name, value in derived:
                    child._buffers[name].copy_(value)
                source = declaration.sources[0]
                with (
                    context.trap.trusted(),
                    safe_open(str(Path(source.location) / source.files[0]), framework="pt") as sf,
                ):
                    keys = sorted(name for name in sf.keys() if name.startswith(tuple(p[:-1] for p in source.include)))
                    stream = ((name.removeprefix(source.strip_prefix), sf.get_tensor(name)) for name in keys)
                    declaration.writer(module, stream)
            context.check_violations()
            for actual, expected in ((pipeline.video_vae, legacy_video), (pipeline.audio_vae, legacy_audio)):
                assert [
                    (name, type(child).__module__, type(child).__qualname__) for name, child in actual.named_modules()
                ] == [
                    (name, type(child).__module__, type(child).__qualname__) for name, child in expected.named_modules()
                ]
                assert actual.state_dict().keys() == expected.state_dict().keys()
                for name, tensor in actual.state_dict().items():
                    reference = expected.state_dict()[name]
                    assert tensor.dtype == reference.dtype
                    torch.testing.assert_close(tensor, reference, rtol=0, atol=0)
            if mode != "encode":
                audio = torch.linspace(-0.1, 0.1, 64).reshape(2, 32, 1)
                torch.testing.assert_close(
                    pipeline.audio_vae.decode_latent(audio), legacy_audio.decode_latent(audio), rtol=0, atol=0
                )
    finally:
        clear_process_weight_backend(owner=owner)


@pytest.mark.parametrize("fast_audio", [False, True])
def test_native_decoder_pipeline_constructs_from_sources_without_eager_reads(
    native_checkpoint, unified, monkeypatch, fast_audio
):
    from vllm_omni.diffusion.models.minimax_h3.ops.vae import audio_fast
    from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3_decoder import MiniMaxH3DecoderPipeline

    monkeypatch.setattr(audio_fast, "_supports_cuda_capability", lambda *_: fast_audio)
    config = _config(
        model=str(native_checkpoint.parent),
        revision=None,
        parallel_config=SimpleNamespace(),
        quantization_config=None,
        diffusion_offload_config=None,
        trust_remote_code=True,
        vae_stack_tiles=True,
        pin_cpu_memory=True,
        enable_diffusion_pipeline_profiler=False,
    )
    with StructureContext() as context:
        pipeline = MiniMaxH3DecoderPipeline(od_config=config)
        modules = _modules(pipeline)
        sources, data_ids = _sources(modules, context.declarations)
        _postcheck(modules, data_ids, StructureFacts())
        catalog = build_catalog(pipeline, sources=sources)
        catalog.require_complete()
        assert set(catalog.entries) == {"video_vae_decoder", "audio_vae"}
        assert any(name.endswith("_omni_sn_alpha") for name, _ in pipeline.audio_vae.named_parameters()) == fast_audio
        assert pipeline.weights_sources == []
        assert pipeline.load_weights(iter(())) == set()
        assert not hasattr(pipeline.video_vae.model, "encoder")
        assert not hasattr(pipeline.audio_vae.model, "encoder")
        context.check_violations()


def test_encoder_sdpa_falls_back_when_cudnn_graph_is_unsupported(monkeypatch):
    import gc
    import sys
    from contextlib import nullcontext

    from vllm_omni.diffusion.models.minimax_h3.ops import encoder_sdpa as mod

    class UnsupportedGraphError(Exception):
        pass

    destroyed: list[object] = []

    class FakeTensor:
        def set_output(self, flag):
            return self

        def set_dim(self, dim):
            return self

        def set_stride(self, stride):
            return self

    class FakeGraph:
        def __init__(self, **kwargs):
            pass

        def tensor(self, **kwargs):
            return FakeTensor()

        def sdpa(self, **kwargs):
            return FakeTensor(), None

        def validate(self):
            pass

        def build_operation_graph(self):
            pass

        def create_execution_plans(self, modes):
            pass

        def check_support(self):
            raise UnsupportedGraphError("layout unsupported")

    fake_cudnn = SimpleNamespace(
        cudnnGraphNotSupportedError=UnsupportedGraphError,
        data_type=SimpleNamespace(BFLOAT16="bf16", FLOAT="fp32"),
        heur_mode=SimpleNamespace(A="A"),
        create_handle=lambda: "handle",
        set_stream=lambda handle, stream: None,
        destroy_handle=destroyed.append,
        pygraph=FakeGraph,
    )
    monkeypatch.setitem(sys.modules, "cudnn", fake_cudnn)
    monkeypatch.setattr(torch.accelerator, "device_index", lambda idx: nullcontext())
    mod._plan.cache_clear()
    try:
        layouts = (((1, 2, 4, 8), (64, 32, 8, 1)),) * 3
        assert mod._plan(torch.device("cpu"), 0, layouts, True) is None
        gc.collect()
        assert destroyed == ["handle"]
    finally:
        mod._plan.cache_clear()
