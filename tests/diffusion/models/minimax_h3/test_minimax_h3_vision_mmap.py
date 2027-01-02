# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
import logging
import mmap
import sys
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import safetensors
import torch
from PIL import Image
from safetensors.torch import save_file
from torch import nn

from vllm_omni.diffusion.models.minimax_h3.npu import memory_npu

pytestmark = [
    pytest.mark.core_model,
    pytest.mark.diffusion,
    pytest.mark.cpu,
    pytest.mark.skipif(sys.platform != "linux", reason="Linux vision mmap backing"),
]


def _write_checkpoint(root, weights, *, stem="model", index=True):
    shard = root / f"{stem}.safetensors"
    save_file(weights, shard)
    if index:
        (root / f"{stem}.safetensors.index.json").write_text(
            json.dumps({"weight_map": dict.fromkeys(weights, shard.name)}), encoding="utf-8"
        )
    return shard


def test_release_advises_merged_interior_pages_and_preserves_mapped_bytes(tmp_path, monkeypatch):
    page = mmap.PAGESIZE
    width = page // 4
    block = nn.Module()
    for name in ("a", "b", "c", "d", "e", "f"):
        block.register_parameter(name, nn.Parameter(torch.empty(width, device="meta", dtype=torch.bfloat16)))
    weights = {
        f"model.visual.blocks.0.{name}": torch.ones(width, dtype=torch.bfloat16) for name, _ in block.named_parameters()
    }
    size = len(weights) * width * 2
    weights["zzz.ordinary"] = torch.ones(page * 2, dtype=torch.bfloat16)
    shard = _write_checkpoint(tmp_path, weights)
    with shard.open("rb") as handle:
        start = 8 + int.from_bytes(handle.read(8), "little")
    end = start + size
    aligned_start = (start + page - 1) // page * page
    aligned_end = end // page * page
    advised = Mock()
    monkeypatch.setattr(memory_npu.os, "posix_fadvise", advised)
    backed = memory_npu.DormantVisionBlocks(dict.fromkeys(weights, str(shard)), nn.ModuleList([block]))
    mapping, fd, _ = backed._shards[0]
    assert isinstance(mapping, mmap.mmap)
    shard.unlink()

    expected = torch.ones(width, dtype=torch.bfloat16).view(torch.uint8).numpy().tobytes()
    for _ in range(2):
        advised.assert_called_once_with(
            fd, aligned_start, aligned_end - aligned_start, memory_npu.os.POSIX_FADV_DONTNEED
        )
        assert mapping[aligned_start : aligned_start + len(expected)] == expected
        advised.reset_mock()
        backed.release()
    advised.assert_called_once_with(fd, aligned_start, aligned_end - aligned_start, memory_npu.os.POSIX_FADV_DONTNEED)


def test_madvise_failure_is_observable(caplog):
    mapping = Mock(closed=False)
    mapping.madvise.side_effect = OSError("advice failed")
    with caplog.at_level("DEBUG", logger=memory_npu.__name__):
        memory_npu._release_pages(mapping, -1, [(mmap.PAGESIZE, 2 * mmap.PAGESIZE)])
    mapping.madvise.assert_called_once_with(mmap.MADV_DONTNEED, mmap.PAGESIZE, mmap.PAGESIZE)
    assert "advice failed" in caplog.text


def test_split_entry_points_reject_mmap_before_loading():
    from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3_decoder import MiniMaxH3DecoderPipeline
    from vllm_omni.model_executor.models.minimax_h3.encoder import MiniMaxH3Encoder

    config = SimpleNamespace(additional_config={"minimax_h3_dormant_vision_mmap": True})
    with pytest.raises(ValueError, match="single-stage"):
        MiniMaxH3Encoder(vllm_config=config)
    with pytest.raises(ValueError, match="single-stage"):
        MiniMaxH3DecoderPipeline(od_config=config)


@pytest.fixture
def startup(tmp_path, monkeypatch):
    from transformers import Qwen3VLConfig
    from vllm.config.load import LoadConfig

    from vllm_omni.diffusion import registry
    from vllm_omni.diffusion.data import TransformerConfig
    from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
    from vllm_omni.diffusion.models.minimax_h3 import encoder
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as pipeline

    monkeypatch.setattr(logging.getLogger("vllm"), "propagate", True)

    vision_config = SimpleNamespace(
        depth=2,
        hidden_size=8,
        num_heads=2,
        intermediate_size=16,
        out_hidden_size=8,
        num_position_embeddings=4,
        deepstack_visual_indexes=[0],
        spatial_merge_size=1,
        patch_size=1,
        temporal_patch_size=1,
        in_channels=3,
    )

    class TinyTextModel(nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()
            self.embed_tokens = nn.Embedding(4, 8)

    config = SimpleNamespace(vision_config=vision_config, text_config=None, image_token_id=10, video_token_id=11)
    monkeypatch.setattr(Qwen3VLConfig, "from_pretrained", lambda *args, **kwargs: config)
    monkeypatch.setattr(encoder, "MiniMaxH3Qwen3VLTextModel", TinyTextModel)
    original = encoder.MiniMaxH3Qwen3VLEncoder(str(tmp_path), device=torch.device("cpu"), load_model=True)
    state = original.state_dict()
    weights = {
        "model." + name.replace("text_model.", "language_model.", 1).replace("vision.", "visual.", 1): tensor
        for name, tensor in state.items()
    }
    root = tmp_path / "FL2VA"
    root.mkdir()
    component = root / "text_encoder"
    component.mkdir()

    prepared_files = []

    def load(
        *,
        tasks=("t2va", "fl2va"),
        enabled=True,
        task_type="t2va",
        file_backed=False,
        model_loaded=None,
        stage_id=0,
        world=1,
        default_loader=True,
        selected=True,
        hsdp=False,
        allgather=False,
        offload=True,
        device_type="npu",
        multithread=False,
        strategy=None,
    ):
        partition = "Ref2VA" if task_type == "ref2va" else "FL2VA"
        path = tmp_path / partition
        path.mkdir(exist_ok=True)
        release = {"partition": partition}
        if tasks is not None:
            release["tasks"] = tasks
        (path / "model_index.json").write_text(json.dumps({"_minimax_h3": release}))
        additional_config = {"minimax_h3_file_backed_offload": file_backed}
        if enabled is not ...:
            additional_config["minimax_h3_dormant_vision_mmap"] = enabled
        od_config = SimpleNamespace(
            additional_config=additional_config,
            model=str(tmp_path),
            model_loaded=model_loaded or {},
            stage_id=stage_id,
            cache_config={},
            diffusion_attention_schedule=None,
            controlnet_model_path=None,
            diffusion_offload_config={
                "mode": "layer",
                "components": ["dit", "text_encoder"] if selected else ["dit"],
                "layer_options": {"text_encoder": {"weight_transfer": "allgather"}} if allgather else {},
            }
            if offload
            else None,
            trust_remote_code=False,
            vae_stack_tiles=False,
            enforce_eager=True,
            enable_diffusion_pipeline_profiler=False,
            model_class_name="MiniMaxH3Pipeline",
            revision=None,
            task_type=task_type,
            tf_model_config=TransformerConfig(),
            lora_path=None,
            quantization_config=None,
            weight_transfer_config=None,
            enable_multithread_weight_load=multithread,
            num_weight_load_threads=2,
            parallel_config=SimpleNamespace(
                cfg_parallel_size=1,
                text_encoder_tp_size=1,
                use_hsdp=hsdp,
                vae_patch_parallel_size=1,
                vae_parallel_mode="tile",
                sequence_parallel_size=1,
            ),
        )
        monkeypatch.setattr(pipeline, "get_local_device", lambda: SimpleNamespace(type=device_type))
        monkeypatch.setattr(pipeline, "_dit_rank_world", lambda: (None, 0, world))
        monkeypatch.setattr(pipeline, "MiniMaxH3DiTModel", Mock(return_value=nn.Identity()))
        for name in (
            "MiniMaxH3VideoVAE",
            "MiniMaxH3AudioVAE",
            "resolve_minimax_h3_latent_upscaler",
            "resolve_regenerate_adapter",
            "resolve_fasth3_fusion",
            "MiniMaxH3QualityPolicy",
            "RequestScopedCacheDiTRuntime",
        ):
            monkeypatch.setattr(pipeline, name, Mock(return_value=None))
        monkeypatch.setattr(pipeline.VDNCheckpoint, "from_od_config", Mock(return_value=None))
        for cls in (pipeline.Qwen2TokenizerFast, pipeline.Qwen3VLProcessor):
            monkeypatch.setattr(cls, "from_pretrained", Mock())
        monkeypatch.setattr(registry, "_apply_mixfusion_if_enabled", Mock())
        monkeypatch.setattr(registry, "_apply_vae_fast_paths_if_enabled", Mock())
        monkeypatch.setattr(registry.current_omni_platform, "apply_diffusion_model_patches", Mock())
        if not default_loader:
            return registry.initialize_model(od_config)
        config = LoadConfig() if strategy is None else LoadConfig(safetensors_load_strategy=strategy)
        loader = DiffusersPipelineLoader(config, od_config)
        prepare = Mock(wraps=loader._prepare_weights)
        monkeypatch.setattr(loader, "_prepare_weights", prepare)
        model = loader._init_from_load_format("default", torch.device("cpu"))
        model.weights_sources = [model.weights_sources[-1]]
        source = model.weights_sources[0]
        prepared_files[:] = source._prepared_weights[1] if source._prepared_weights is not None else []
        streamed = list(loader.get_all_weights(model))
        assert source._prepared_weights is None
        assert prepare.call_count == 1
        model.load_weights(streamed)
        return model, {key.removeprefix("text_encoder.") for key, _ in streamed}

    return SimpleNamespace(
        component=component,
        weights=weights,
        original=original,
        load=load,
        pipeline=pipeline,
        prepared_files=prepared_files,
    )


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"enabled": "true"}, "must be a boolean"),
        ({"enabled": 1}, "must be a boolean"),
        ({"enabled": None}, "must be a boolean"),
        ({"task_type": "combined"}, "FL2VA partition"),
        ({"task_type": "ref2va"}, "FL2VA partition"),
        ({"tasks": None}, "t2va support"),
        ({"tasks": []}, "t2va support"),
        ({"tasks": ["fl2va"]}, "t2va support"),
        ({"stage_id": 1}, "single-stage"),
        ({"model_loaded": {"vae_encoder": False}}, "single-stage"),
        ({"model_loaded": {"text_encoder": False}}, "local text encoder"),
        ({"world": 2}, "every DiT rank"),
        ({"offload": False}, "CPU offload"),
        ({"selected": False}, "CPU offload"),
        ({"hsdp": True}, "HSDP"),
        ({"allgather": True}, "AllGather"),
        ({"file_backed": True}, "file-backed"),
        ({"device_type": "cpu"}, "Linux NPU"),
        ({"default_loader": False}, "default MiniMaxH3Pipeline loader"),
        ({"multithread": True}, "disable-multithread"),
        *[({"strategy": strategy}, "safetensors load strategy") for strategy in ("eager", "prefetch", "torchao")],
    ],
)
def test_incompatible_startup(startup, options, message):
    _write_checkpoint(startup.component, startup.weights)
    with pytest.raises(ValueError, match=message):
        startup.load(**options)


@pytest.mark.parametrize("tasks", [None, []], ids=["missing", "empty"])
def test_ordinary_startup_preserves_task_fallback(startup, tasks):
    _write_checkpoint(startup.component, startup.weights)
    model, _ = startup.load(enabled=False, tasks=tasks)
    assert model.supported_tasks == {"t2va", "fl2va"}


@pytest.mark.parametrize("component", ["transformer", "video_vae", "audio_vae"])
def test_offline_component_rejected_before_encoder_only_with_mmap(startup, monkeypatch, component):
    _write_checkpoint(startup.component, startup.weights)
    checkpoint = Mock(execution_mode="dequantize", path=startup.component, diffusers_weights=False)
    monkeypatch.setattr(startup.pipeline, "resolve_offline_components", Mock(return_value={component: checkpoint}))
    encoder = Mock(wraps=startup.pipeline.MiniMaxH3Qwen3VLEncoder)
    monkeypatch.setattr(startup.pipeline, "MiniMaxH3Qwen3VLEncoder", encoder)

    with pytest.raises(ValueError, match="offline H3 component overrides"):
        startup.load()
    encoder.assert_not_called()

    model, _ = startup.load(enabled=False)
    encoder.assert_called_once()
    assert model._offline_checkpoints[component] is checkpoint


@pytest.mark.parametrize(
    ("options", "expected", "message"),
    [
        ({}, True, "dormant vision mmap activated"),
        ({"strategy": "lazy", "task_type": "fl2va"}, True, "dormant vision mmap activated"),
        ({"enabled": False}, False, None),
        ({"enabled": ...}, False, None),
    ],
)
def test_pipeline_loader_selection_and_stream_coverage(startup, caplog, options, expected, message):
    _write_checkpoint(startup.component, startup.weights)
    with caplog.at_level("INFO"):
        model, keys = startup.load(**options)
    assert model._resolve_task("t2va") == "t2va"
    if expected:
        for task in ("fl2va", "ref2va"):
            with pytest.raises(startup.pipeline.OmniClientError, match="only t2va"):
                model._resolve_task(task)
    else:
        assert model._resolve_task(None, {"image": object()}) == "fl2va"
    mmap_logs = [record.message for record in caplog.records if "vision mmap" in record.message]
    if message:
        assert len(mmap_logs) == 1
        assert message in mmap_logs[0]
    else:
        assert not mmap_logs
    owned = (
        frozenset(key for key in startup.weights if key.startswith("model.visual.blocks.")) if expected else frozenset()
    )
    assert model.text_encoder.uses_vision_mmap is expected
    assert model.weights_sources[0].excluded_weight_names == owned
    assert keys == startup.weights.keys() - owned
    assert model._offload_plan.encoder_block_attrs["text_encoder"] == (
        ("text_model.layers",) if expected else ("vision.blocks", "text_model.layers")
    )
    for name, tensor in model.text_encoder.state_dict().items():
        torch.testing.assert_close(tensor, startup.original.state_dict()[name])


@pytest.mark.parametrize("strategy", [None, "eager"])
def test_ordinary_stream_preserves_upstream_reader_policy(startup, monkeypatch, strategy):
    from vllm_omni.diffusion.model_loader import diffusers_loader

    shard = _write_checkpoint(startup.component, startup.weights)
    iterator = Mock(wraps=diffusers_loader.safetensors_weights_iterator)
    monkeypatch.setattr(diffusers_loader, "safetensors_weights_iterator", iterator)

    model, keys = startup.load(enabled=False, strategy=strategy)

    iterator.assert_called_once_with([str(shard)], True, strategy)
    assert not model.text_encoder.uses_vision_mmap
    assert not model.text_encoder.vision_mmap_owned_keys
    assert not model.weights_sources[0].excluded_weight_names
    assert keys == startup.weights.keys()


def test_lazy_stream_materializes_only_unclaimed_keys(startup, monkeypatch):
    _write_checkpoint(startup.component, startup.weights)
    safe_open = safetensors.safe_open
    materialized = []

    @contextmanager
    def track_safe_open(*args, **kwargs):
        with safe_open(*args, **kwargs) as handle:
            reader = Mock(wraps=handle)

            def get_tensor(name):
                materialized.append(name)
                return handle.get_tensor(name)

            reader.get_tensor.side_effect = get_tensor
            yield reader

    monkeypatch.setattr(safetensors, "safe_open", track_safe_open)
    model, keys = startup.load()
    owned = model.text_encoder.vision_mmap_owned_keys
    assert owned
    assert set(materialized) == keys == startup.weights.keys() - owned
    assert len(materialized) == len(keys)


def test_canonical_index_wins_and_state_dict_is_partial(startup):
    decoy = {key: torch.full_like(value, 2) for key, value in startup.weights.items()}
    _write_checkpoint(startup.component, decoy, stem="backup")
    _write_checkpoint(startup.component, startup.weights)
    model, _ = startup.load()
    assert model.text_encoder.uses_vision_mmap
    files = startup.prepared_files
    assert [Path(file).name for file in files] == ["model.safetensors"]
    ordinary = startup.original.state_dict()
    partial = model.text_encoder.state_dict()
    omitted = {name for name in ordinary if name.startswith("vision.blocks.")}
    assert omitted
    assert partial.keys() == ordinary.keys() - omitted
    for name, tensor in partial.items():
        torch.testing.assert_close(tensor, ordinary[name])
    with pytest.raises(RuntimeError, match="Missing key"):
        startup.original.load_state_dict(partial, strict=True)
    with pytest.raises(RuntimeError, match="Unexpected key"):
        model.text_encoder.load_state_dict(ordinary, strict=True)


@pytest.mark.parametrize("has_vision", [False, True])
def test_ordinary_encoder_loads_weights_without_mmap_attributes(has_vision, monkeypatch):
    from vllm_omni.diffusion.models.minimax_h3.encoder import MiniMaxH3Qwen3VLEncoder

    encoder = MiniMaxH3Qwen3VLEncoder("unused", device=torch.device("cpu"), load_model=False)
    encoder.text_model = nn.Module()
    encoder.text_model.embed_tokens = nn.Embedding(2, 3)
    if has_vision:
        encoder.vision = nn.Module()
    weight = torch.ones_like(encoder.text_model.embed_tokens.weight)
    assert not encoder.uses_vision_mmap
    assert not encoder.vision_mmap_owned_keys
    assert encoder.load_weights([("model.language_model.embed_tokens.weight", weight)]) == {
        "text_model.embed_tokens.weight"
    }
    torch.testing.assert_close(encoder.text_model.embed_tokens.weight, weight)
    monkeypatch.setattr(encoder, "_encode", Mock(return_value=weight))
    torch.testing.assert_close(encoder.encode_ids(torch.tensor([1])), weight)


@pytest.mark.parametrize("weight_map", [[], {"model.visual.blocks.0.norm1.weight": "missing.safetensors"}])
def test_noncanonical_sidecars_fail_startup(startup, caplog, weight_map):
    _write_checkpoint(startup.component, startup.weights, index=False)
    (startup.component / "backup.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="canonical safetensors index missing"):
        startup.load()


def test_shard_unavailable_to_mmap_probe_fails_startup(startup, monkeypatch):
    shard = _write_checkpoint(startup.component, startup.weights)
    original_open = Path.open

    def open_path(path, *args, **kwargs):
        if path == shard:
            raise FileNotFoundError(path)
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_path)
    with pytest.raises(FileNotFoundError):
        startup.load()


def test_incomplete_index_coverage(startup):
    _write_checkpoint(startup.component, startup.weights)
    index = startup.component / "model.safetensors.index.json"
    manifest = json.loads(index.read_text())
    del manifest["weight_map"]["model.visual.blocks.0.norm1.weight"]
    index.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="complete vision block coverage"):
        startup.load()


def test_incomplete_coverage(startup):
    weights = dict(startup.weights)
    del weights["model.visual.blocks.0.norm1.weight"]
    _write_checkpoint(startup.component, weights)
    with pytest.raises(ValueError, match="complete vision block"):
        startup.load()


@pytest.mark.parametrize("layout", ["dtype", "shape"])
def test_unsupported_block_layout_fails_startup(startup, layout):
    weights = dict(startup.weights)
    key = "model.visual.blocks.0.norm1.weight"
    original = weights[key]
    weights[key] = original.float() if layout == "dtype" else original[:1]
    _write_checkpoint(startup.component, weights)
    with pytest.raises(ValueError, match="Unsupported vision mmap layout"):
        startup.load()


def test_pipeline_text_media_text_cycles_and_text_only_guard(startup, monkeypatch):
    _write_checkpoint(startup.component, startup.weights)
    pipeline = startup.pipeline
    monkeypatch.setattr(pipeline, "_dit_cpu_rank_world", lambda: (None, 0, 1))
    monkeypatch.setattr(
        pipeline, "build_minimax_h3_presentation", lambda *args, **kwargs: (torch.ones(1), torch.ones(1))
    )
    model, _ = startup.load(enabled=False)
    assert not model.text_encoder.uses_vision_mmap
    model.device = torch.device("cpu")
    media = {"image": object()}
    pixels = torch.randn(4, 3, dtype=torch.bfloat16)
    grid = torch.tensor([[1, 2, 2]])

    def image_processor(**kwargs):
        return {"pixel_values": pixels, "image_grid_thw": grid}

    image_processor.merge_size = 1
    model.processor = SimpleNamespace(image_processor=image_processor)
    model.tokenizer = None
    model._distribute_encode_inputs = lambda ids, _: ids
    text_hidden = torch.zeros((1, 8), dtype=torch.bfloat16)
    model._encode_text_hidden = lambda ids, kwargs: (
        model.text_encoder.vision(kwargs["pixel_values"], kwargs["image_grid_thw"])[0] if kwargs else text_hidden
    )
    block_calls = Mock()
    model.text_encoder.vision.blocks[0].register_forward_pre_hook(block_calls)
    block_calls.return_value = None

    def prepared(task, images):
        return SimpleNamespace(
            prompt="test",
            media=SimpleNamespace(task=task),
            images=images,
            qwen_videos=[],
            video_timestamps=[],
            condition_labels=[],
        )

    text = prepared(model._resolve_task(None), [])
    image = prepared(model._resolve_task(None, media), [media["image"]])
    assert image.media.task == "fl2va"
    with torch.inference_mode():
        expected, _ = startup.original.vision(pixels, grid)
        for _ in range(2):
            torch.testing.assert_close(model.encode_prompt(text)[0], text_hidden)
            torch.testing.assert_close(model.encode_prompt(image)[0], expected)
            torch.testing.assert_close(model.encode_prompt(text)[0], text_hidden)
    assert block_calls.call_count == 2

    text_only, _ = startup.load()
    assert text_only.text_encoder.uses_vision_mmap
    with pytest.raises(pipeline.OmniClientError, match="text-only.*cannot encode media"):
        text_only.encode_prompt(image)
    with pytest.raises(RuntimeError, match="dormant vision mmap backing does not support vision forward"):
        text_only.text_encoder.vision(pixels, grid)
    text_only.text_encoder.device_target = torch.device("cpu")
    monkeypatch.setattr(text_only.text_encoder, "_encode", Mock(return_value=text_hidden))
    torch.testing.assert_close(text_only.text_encoder.encode_ids(torch.tensor([1])), text_hidden)
    with pytest.raises(ValueError, match="text-only.*cannot encode media"):
        text_only.text_encoder.encode_ids(torch.tensor([1]), pixel_values=pixels, image_grid_thw=grid)


@pytest.mark.parametrize("kind", ["image", "video"])
def test_mmap_distinguishes_empty_and_present_visual_references(startup, kind):
    _write_checkpoint(startup.component, startup.weights)
    model, _ = startup.load()
    assert model.text_encoder.uses_vision_mmap
    for task in (None, "t2va"):
        assert model._resolve_task(task, {kind: []}) == "t2va"
        with pytest.raises(startup.pipeline.OmniClientError, match="cannot serve reference images or videos"):
            model._resolve_task(task, {kind: object()})


@pytest.mark.parametrize("kind", ["audio", "source_video", "timeline_guides"])
def test_mmap_t2va_accepts_codec_only_media(startup, monkeypatch, kind):
    from vllm_omni.model_executor.models.minimax_h3 import encoder_processing

    _write_checkpoint(startup.component, startup.weights)
    model, _ = startup.load()
    assert model.text_encoder.uses_vision_mmap
    extra_args = {"long_video_mode": "full", "duration_seconds": 4, "aspect_ratio": "1:1"}
    sampling = SimpleNamespace(extra_args=extra_args, height=32, width=32)
    if kind == "audio":
        waveform = torch.ones(4 * 16000)
        media = {"audio": [(waveform, 16000)]}
        extra_args["audio_mode"] = "lock_source"
    elif kind == "source_video":
        media = {"source_video": "source.mp4", "video_noise_mask": 0.5}
        monkeypatch.setattr(
            encoder_processing, "prepare_edit_video", lambda *args, **kwargs: {"prepared_path": "prepared.mp4"}
        )
        monkeypatch.setattr(encoder_processing, "load_video_frames", lambda _: np.zeros((1, 32, 32, 3), dtype=np.uint8))
    else:
        media = {"timeline_guides": [{"frame_index": 0, "image": Image.new("RGB", (32, 32))}]}

    task = model._resolve_task(None, media, audio_mode=extra_args.get("audio_mode", "native"))
    assert task == "t2va"
    prepared = encoder_processing.prepare_encoder_inputs(
        {"prompt": "test", "multi_modal_data": media}, sampling, task=task
    )
    assert prepared.images == []
    assert prepared.qwen_videos == []
    if kind == "audio":
        [(audio, sample_rate)] = prepared.media.audios
        assert prepared.media.audio_mode == "lock_source"
        assert sample_rate == 16000
        torch.testing.assert_close(audio, waveform)
    elif kind == "source_video":
        assert prepared.media.video_edit is not None
    else:
        assert prepared.media.timeline_guides[0].frames is not None


@pytest.mark.parametrize(
    "additional", [SimpleNamespace(compile_factors=lambda: {}), {"minimax_h3_dormant_vision_mmap": False}]
)
def test_split_encoder_passes_unrelated_config(monkeypatch, additional):
    from vllm_omni.model_executor.models.minimax_h3.encoder import MiniMaxH3Encoder, MiniMaxH3TextEncoderBackbone

    init = Mock(side_effect=RuntimeError("backbone reached"))
    monkeypatch.setattr(MiniMaxH3TextEncoderBackbone, "__init__", init)
    with pytest.raises(RuntimeError, match="backbone reached"):
        MiniMaxH3Encoder(vllm_config=SimpleNamespace(additional_config=additional))


@pytest.mark.parametrize("failure", [None, "swap", "layout"])
def test_shard_assignments_and_descriptor_lifetime(startup, monkeypatch, failure):
    from vllm_omni.diffusion.worker import diffusion_worker

    groups = [{}, {}, {}, {}]
    for key, tensor in startup.weights.items():
        if key.startswith("model.visual.blocks."):
            group = int(key.split(".")[3])
        else:
            group = 2 if not groups[2] else 3
        groups[group][key] = tensor
    if failure == "layout":
        key = next(iter(groups[1]))
        groups[1][key] = groups[1][key].float()
    paths = [_write_checkpoint(startup.component, group, stem=str(i), index=False) for i, group in enumerate(groups)]
    manifest = {key: path.name for path, group in zip(paths, groups) for key in group}
    if failure == "swap":
        a, b = (next(iter(group)) for group in groups[:2])
        manifest[a], manifest[b] = manifest[b], manifest[a]
    (startup.component / "model.safetensors.index.json").write_text(json.dumps({"weight_map": manifest}))

    def counts():
        targets = [fd.resolve() for fd in Path("/proc/self/fd").iterdir()]
        return [targets.count(path) for path in paths]

    assert counts() == [0] * 4
    if failure:
        with pytest.raises(
            ValueError, match="shard assignments" if failure == "swap" else "Unsupported vision mmap layout"
        ):
            startup.load()
    else:
        model, _ = startup.load()
        first, second, *irrelevant = counts()
        assert first and second and irrelevant == [0, 0]
        monkeypatch.setattr(diffusion_worker, "shutdown_kv_connector", Mock())
        monkeypatch.setattr(diffusion_worker, "destroy_distributed_env", Mock())
        worker = object.__new__(diffusion_worker.DiffusionWorker)
        worker.model_runner = SimpleNamespace(pipeline=model)
        worker.shutdown()
        assert counts() == [0] * 4
        model.close_checkpoint_mappings()
    assert counts() == [0] * 4


@pytest.mark.parametrize("strategy", [None, "lazy", "eager", "prefetch", "torchao"])
def test_worker_strategy(startup, monkeypatch, strategy):
    from vllm_omni.config.omni_config import VllmOmniConfig, extract_diffusion_stage_config_kwargs
    from vllm_omni.config.stage_config import (
        DeployConfig,
        PipelineConfig,
        StageDeployConfig,
        StageExecutionType,
        StagePipelineConfig,
    )
    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.worker import diffusion_model_runner as runner
    from vllm_omni.engine.stage_init_utils import build_engine_args_dict_from_omni_stage_config

    topology = StagePipelineConfig(0, "diffusion", StageExecutionType.DIFFUSION, final_output=True)
    stage = VllmOmniConfig.from_pipeline_config(
        PipelineConfig(model_type="minimax_h3", stages=(topology,)),
        user_deploy_config=DeployConfig(stages=[StageDeployConfig(stage_id=0, enable_multithread_weight_load=False)]),
        cli_overrides={"safetensors_load_strategy": strategy} if strategy else {},
    ).stage_by_id(0)
    args = build_engine_args_dict_from_omni_stage_config(stage, str(startup.component))
    monkeypatch.setattr(OmniDiffusionConfig, "_resolve_master_port", lambda self: 29500)
    config = OmniDiffusionConfig(
        **extract_diffusion_stage_config_kwargs(args, stage_id=0, include_engine_adapter_metadata=True)
    )
    _write_checkpoint(startup.component, startup.weights)
    instance = object.__new__(runner.DiffusionModelRunner)
    instance.od_config = config
    instance.device = torch.device("cpu")
    instance.vllm_config = None
    monkeypatch.setattr(runner.current_omni_platform, "init_diffusion_model_runner_runtime", Mock())
    monkeypatch.setattr(runner, "DeviceMemoryProfiler", nullcontext)

    class PreparedError(Exception):
        pass

    def probe(loader, **kwargs):
        assert loader.load_config.safetensors_load_strategy == strategy
        assert loader.od_config.safetensors_load_strategy == strategy
        source = loader.ComponentSource(model_or_path=str(startup.component), subfolder=None, revision=None, prefix="")
        assert loader.prepare_mmap_source(source)
        raise PreparedError

    monkeypatch.setattr(runner.DiffusersPipelineLoader, "load_model", probe)
    with (
        pytest.raises(PreparedError)
        if strategy in (None, "lazy")
        else pytest.raises(ValueError, match="safetensors load strategy")
    ):
        instance.load_model()


@pytest.mark.parametrize("strategy", [None, "lazy", "eager", "prefetch", "torchao"])
def test_multithread_iterator_selection(monkeypatch, tmp_path, strategy):
    from vllm.config import LoadConfig

    from vllm_omni.diffusion.model_loader import diffusers_loader

    parallel, serial = Mock(return_value=iter(())), Mock(return_value=iter(()))
    monkeypatch.setattr(diffusers_loader, "multi_thread_safetensors_weights_iterator", parallel)
    monkeypatch.setattr(diffusers_loader, "safetensors_weights_iterator", serial)
    config = SimpleNamespace(
        enable_multithread_weight_load=True, num_weight_load_threads=4, quantization_config=None, parallel_config=None
    )
    loader = diffusers_loader.DiffusersPipelineLoader(LoadConfig(safetensors_load_strategy=strategy), config)
    files = ["model.safetensors"]
    source = loader.ComponentSource(".", None, None)
    source._prepared_weights = (".", files, True)
    list(loader._get_weights_iterator(source))
    if strategy != "torchao":
        parallel.assert_called_once_with(files, True, max_workers=4)
        serial.assert_not_called()
    else:
        parallel.assert_not_called()
        serial.assert_called_once_with(files, True, strategy)

    shard = tmp_path / "model.safetensors"
    save_file({"vision.a": torch.ones(1), "audio.a": torch.ones(1)}, str(shard))
    prepared = (str(tmp_path), [str(shard)], True)
    source._prepared_weights = prepared
    source.weight_name_patterns = ("vision.*",)
    if strategy == "torchao":
        with pytest.raises(ValueError, match="Tensor-name filtered"):
            list(loader._get_weights_iterator(source))
    else:
        assert [name for name, _ in loader._get_weights_iterator(source)] == ["vision.a"]

    source._prepared_weights = prepared
    source.weight_name_patterns = None
    source.excluded_weight_names = frozenset({"vision.a"})
    if strategy in (None, "lazy"):
        assert [name for name, _ in loader._get_weights_iterator(source)] == ["audio.a"]
    else:
        with pytest.raises(ValueError, match="Tensor-name filtered"):
            list(loader._get_weights_iterator(source))


@pytest.mark.parametrize(
    ("load_format", "enabled"),
    [("dummy", False), ("dummy", True), ("custom_pipeline", True), (None, True), ("unknown", True)],
)
def test_load_format_before_device_init(monkeypatch, load_format, enabled):
    from vllm_omni.diffusion.worker import diffusion_model_runner as runner

    instance = object.__new__(runner.DiffusionModelRunner)
    instance.od_config = SimpleNamespace(additional_config={"minimax_h3_dormant_vision_mmap": enabled})
    init = Mock()
    monkeypatch.setattr(runner.current_omni_platform, "init_diffusion_model_runner_runtime", init)
    with (
        pytest.raises(ValueError, match="vision mmap requires the default pipeline loader")
        if enabled
        else nullcontext()
    ):
        assert instance.load_model(load_format=load_format) is None
    init.assert_not_called()
