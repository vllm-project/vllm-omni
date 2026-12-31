# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU-only tests for the Vidu S3 pipeline.

Covers the request payloads, post-processing, construction and parallel
layouts, rank-zero conditioning, checkpoint resolution, and the media shapes
the Encoding stage hands to the VAE. The tests build their own media and model
indexes, so they need no checkpoint files.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import threading
import wave
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from PIL import Image

from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
from vllm_omni.diffusion.models.interface import prefers_request_streaming, supports_step_execution
from vllm_omni.diffusion.models.vidu_s3 import pipeline_vidu_s3
from vllm_omni.diffusion.models.vidu_s3.pipeline_vidu_s3 import (
    ViduS3Pipeline,
    build_payload,
    resolve_model_root,
    run_on_rank_zero,
    text_encoder_path,
    validate_configuration,
    validate_parallelism,
    vidu_s3_post_process,
)
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.errors import OmniClientError
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _batch(tmp_path, *, task, extra_overrides=None, num_frames=None, prompt="A test prompt.", size=(640, 360)):
    """Build a request whose media paths point at real files.

    ``build_payload`` probes the source aspect ratio, so the placeholder
    files must be decodable: a 640x360 PNG for Avatar and a 640x360 MP4 for
    Editing unless *size* says otherwise.
    """
    width, height = size
    extra: dict = {}
    if task == "avatar":
        image = tmp_path / "image.png"
        Image.new("RGB", (width, height)).save(image)
        audio = tmp_path / "audio.wav"
        audio.write_bytes(b"RIFF")
        extra = {"image_path": str(image), "audio_path": str(audio)}
    else:
        video = tmp_path / "video.mp4"
        if shutil.which("ffmpeg") is not None:
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-loglevel",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    f"color=c=black:s={width}x{height}:r=24:d=1",
                    "-frames:v",
                    "10",
                    str(video),
                ],
                check=True,
                stdin=subprocess.DEVNULL,
            )
        else:
            from vllm_omni.diffusion.utils.media_utils import mux_video_audio_bytes

            frames = np.zeros((10, height, width, 3), dtype=np.uint8)
            video.write_bytes(mux_video_audio_bytes(frames, None, fps=24.0))
        refs = [tmp_path / "ref1.png", tmp_path / "ref2.png"]
        for r in refs:
            Image.new("RGB", (width, height)).save(r)
        extra = {"video_path": str(video), "reference_image_paths": [str(r) for r in refs]}
    if extra_overrides:
        extra.update(extra_overrides)
    sampling = OmniDiffusionSamplingParams(
        num_frames=num_frames or (25 if task == "avatar" else 8),
        extra_args=extra,
    )
    return DiffusionRequestBatch(
        requests=[OmniDiffusionRequest(prompt=prompt, sampling_params=sampling, request_id="t")]
    )


def _make_model_index(tmp_path, variants=("avatar-pro", "avatar-mini")) -> Path:
    root = tmp_path / "vidu_s3_model"
    root.mkdir()
    index = {
        "_class_name": "ViduS3Pipeline",
        "models": {
            variant: {
                "task": variant.split("-")[0],
                "variant": variant.split("-")[1],
                "subfolder": variant,
            }
            for variant in variants
        },
    }
    (root / "model_index.json").write_text(json.dumps(index))
    return root


def _config_for(
    tmp_path,
    variant: str,
    parallel: DiffusionParallelConfig | None = None,
) -> OmniDiffusionConfig:
    root = _make_model_index(tmp_path, variants=(variant,))
    return OmniDiffusionConfig(
        model=str(root),
        model_class_name="ViduS3Pipeline",
        task_type=variant.rsplit("-", 1)[0],
        dtype=torch.bfloat16,
        enforce_eager=True,
        # Resolved in __post_init__ from parallel_config.world_size, which is
        # what the pipeline's layout check reads.
        parallel_config=parallel or DiffusionParallelConfig(tensor_parallel_size=1),
        model_config={"model_variant": variant},
    )


@pytest.fixture
def od_config(tmp_path):
    return _config_for(tmp_path, "avatar-mini")


def test_online_backbone_selects_bf16_snapshot(od_config, monkeypatch):
    from vllm_omni.quantization import build_quant_config

    monkeypatch.setattr("vllm_omni.platforms.npu.is_a5", lambda device: True)
    od_config.quantization_config = build_quant_config({"transformer": {"method": "mxfp8"}})
    pipeline = ViduS3Pipeline(od_config=od_config)
    assert pipeline.backbone_quant_config.get_name() == "mxfp8"
    assert pipeline.checkpoint.backbone.parts[-2:] == ("backbone", "bf16")
    assert pipeline.checkpoint.refiner.name == "quantized"

    od_config.model_config["backbone_precision"] = "int8"
    with pytest.raises(ValueError, match="backbone_precision"):
        ViduS3Pipeline(od_config=od_config)


@pytest.mark.parametrize("variant", ["avatar-mini", "editing-pro"])
@pytest.mark.parametrize("backbone", [False, True])
def test_online_refiner_is_independent(tmp_path, monkeypatch, variant, backbone):
    from vllm_omni.diffusion.models.vidu_s3 import dense_refiner
    from vllm_omni.quantization import build_quant_config

    tp = 4 if variant.endswith("-pro") else 1
    cfg = _config_for(tmp_path, variant, DiffusionParallelConfig(tensor_parallel_size=tp))
    monkeypatch.setattr("vllm_omni.platforms.npu.is_a5", lambda device: True)
    spec = {"refiner": {"method": "mxfp8"}}
    if backbone:
        spec["transformer"] = {"method": "mxfp8"}
    cfg.quantization_config = build_quant_config(spec)
    pipe = ViduS3Pipeline(od_config=cfg)
    assert (pipe.backbone_quant_config is not None) == backbone
    assert pipe.checkpoint.backbone.name == ("bf16" if backbone else "quantized")
    assert pipe.checkpoint.refiner.name == "quantized"
    monkeypatch.setattr(pipeline_vidu_s3, "get_world_group", lambda: SimpleNamespace(device_group=None))
    monkeypatch.setattr(pipeline_vidu_s3, "current_omni_platform", _FakePlatform(npu=True))
    monkeypatch.setattr(dense_refiner, "ViduS3DenseRefiner", lambda **kwargs: kwargs)
    kwargs = pipe.load_refiner()
    assert kwargs["gemm_backend"] == "int8"
    assert kwargs["quant_config"].get_name() == "mxfp8"


@pytest.mark.parametrize(
    ("component", "attr"), [("transformer", "backbone_quant_config"), ("refiner", "refiner_quant_config")]
)
def test_online_projection_overrides(od_config, monkeypatch, component, attr):
    from vllm_omni.diffusion.models.vidu_s3 import layers
    from vllm_omni.quantization import build_quant_config

    monkeypatch.setattr("vllm_omni.platforms.npu.is_a5", lambda device: True)
    monkeypatch.setattr(layers, "ViduOnlineLinear", lambda *args, **kwargs: SimpleNamespace(**kwargs))
    prefix = f"{component}.vidu_blocks.0.self_attention"
    od_config.quantization_config = build_quant_config(
        {component: {"method": "mxfp8"}, f"{prefix}.x_qkv": None, f"{component}.vidu_blocks.1": None}
    )
    pipeline = ViduS3Pipeline(od_config=od_config)
    projections = layers.ViduProjections(getattr(pipeline, attr), prefix=component)

    def config_for(index, name):
        attention = projections.child(f"vidu_blocks.{index}.self_attention")
        return attention.linear(name, torch.nn.Linear, 128, 128, dtype=torch.bfloat16).quant_config

    assert config_for(0, "x_qkv") is None
    assert config_for(0, "x_proj").get_name() == "mxfp8"
    assert config_for(1, "x_qkv") is None
    assert config_for(10, "x_qkv").get_name() == "mxfp8"
    projections.check_overrides()


def test_online_refiner_child_does_not_inherit_global_default(od_config, monkeypatch):
    from vllm_omni.quantization import build_quant_config, resolve_component_quant_config

    monkeypatch.setattr("vllm_omni.platforms.npu.is_a5", lambda device: True)
    prefix = "refiner.vidu_blocks.0.x_mlp"
    od_config.quantization_config = build_quant_config(
        {"default": {"method": "mxfp8"}, f"{prefix}.linear_fc1": "mxfp8"}
    )
    refiner = ViduS3Pipeline(od_config=od_config).refiner_quant_config
    assert resolve_component_quant_config(refiner, f"{prefix}.linear_fc1").get_name() == "mxfp8"
    assert resolve_component_quant_config(refiner, f"{prefix}.linear_fc2") is None


@pytest.mark.parametrize("key", ["backbone", "vae", "trans"])
def test_online_rejects_unknown_component(od_config, key):
    from vllm_omni.quantization import build_quant_config

    od_config.quantization_config = build_quant_config({key: {"method": "mxfp8"}})
    with pytest.raises(ValueError, match=key):
        ViduS3Pipeline(od_config=od_config)


def test_online_rejects_unmatched_refiner_prefix():
    from vllm_omni.diffusion.models.vidu_s3.layers import ViduProjections
    from vllm_omni.quantization import build_quant_config

    config = build_quant_config({"refiner.vidu_blocks.1": {"method": "mxfp8"}})
    with pytest.raises(ValueError, match="refiner.vidu_blocks.1"):
        ViduProjections(config, prefix="refiner").check_overrides(["vidu_blocks.10.x_mlp.linear_fc1"])


@pytest.mark.parametrize(
    "a5,spec,error",
    [
        (False, "mxfp8", "Ascend A5"),
        (True, "fp8", "online MXFP8"),
        (True, {"method": "mxfp8", "is_checkpoint_mxfp8_serialized": True}, "online MXFP8"),
    ],
)
def test_online_direct_construction_guards(monkeypatch, a5, spec, error):
    from vllm_omni.diffusion.models.vidu_s3.layers import ViduProjections
    from vllm_omni.diffusion.models.vidu_s3.moe_backbone import GroupedBF16Linear, ViduS3MoEBackbone
    from vllm_omni.quantization import build_quant_config

    monkeypatch.setattr("vllm_omni.platforms.npu.is_a5", lambda device: a5)
    config = build_quant_config(spec)
    with pytest.raises(ValueError, match=error):
        ViduS3MoEBackbone(quant_config=config, device="cpu")
    with pytest.raises(ValueError, match=error):
        ViduProjections(config).grouped("linear_fc1", GroupedBF16Linear, 2, 64, 64)


def test_online_rejects_serialized_child(od_config, monkeypatch):
    from vllm_omni.quantization import build_quant_config

    monkeypatch.setattr("vllm_omni.platforms.npu.is_a5", lambda device: True)
    child = "transformer.vidu_blocks.0.self_attention.x_qkv"
    od_config.quantization_config = build_quant_config(
        {"transformer": "mxfp8", child: {"method": "mxfp8", "is_checkpoint_mxfp8_serialized": True}}
    )
    with pytest.raises(ValueError, match="x_qkv"):
        ViduS3Pipeline(od_config=od_config)


def test_online_refiner_requires_explicit_config(od_config, monkeypatch):
    from vllm_omni.quantization import build_quant_config

    monkeypatch.setattr("vllm_omni.platforms.npu.is_a5", lambda device: True)
    for spec in (
        {"method": "mxfp8"},
        {"default": {"method": "mxfp8"}},
        {"transformer": {"method": "mxfp8"}},
        {"refiner": None, "transformer": {"method": "mxfp8"}},
    ):
        od_config.quantization_config = build_quant_config(spec)
        assert ViduS3Pipeline(od_config=od_config).refiner_quant_config is None


@pytest.mark.parametrize(
    "a5,serialized,precision,message",
    [
        (False, False, "int8", "Ascend A5"),
        (True, True, "int8", "online MXFP8"),
        (True, False, "bf16", "refiner_precision"),
    ],
)
def test_online_refiner_requires_int8_source(od_config, monkeypatch, a5, serialized, precision, message):
    from vllm_omni.quantization import build_quant_config

    monkeypatch.setattr("vllm_omni.platforms.npu.is_a5", lambda device: a5)
    od_config.model_config["refiner_precision"] = precision
    od_config.quantization_config = build_quant_config(
        {"refiner": {"method": "mxfp8", "is_checkpoint_mxfp8_serialized": serialized}}
    )
    with pytest.raises(ValueError, match=message):
        ViduS3Pipeline(od_config=od_config)


class _Group:
    """Two-rank stand-in for a GroupCoordinator, sharing one broadcast slot."""

    world_size = 2
    cpu_group = None

    def __init__(self, rank: int, shared: dict):
        self.rank_in_group = self.rank = rank
        self._shared = shared

    def broadcast_object(self, obj, src=0):
        if self.rank_in_group == src:
            self._shared["object"] = obj
            return obj
        return self._shared["object"]


# ---------------------------------------------------------------------------
# Request payloads
# ---------------------------------------------------------------------------


def test_avatar_payload_valid(tmp_path):
    payload = build_payload(_batch(tmp_path, task="avatar"), "avatar")
    assert payload["task"] == "avatar"
    assert payload["num_frames"] == 25
    assert payload["resolution"] == "512"
    assert isinstance(payload["seed"], int)
    assert Path(payload["image_path"]).exists()
    assert Path(payload["audio_path"]).exists()

    batch = _batch(tmp_path, task="avatar", extra_overrides={"backbone_resolution": "480p"})
    assert build_payload(batch, "avatar")["resolution"] == "480p"


def test_avatar_framework_default_frames_becomes_25(tmp_path):
    batch = _batch(tmp_path, task="avatar")
    batch.sampling_params.num_frames = OmniDiffusionSamplingParams().num_frames
    assert batch.sampling_params.num_frames == 1  # the framework default, not a pinned value
    assert build_payload(batch, "avatar")["num_frames"] == 25


def test_avatar_payload_seed(tmp_path):
    batch = _batch(tmp_path, task="avatar")
    batch.sampling_params.seed = 7
    assert build_payload(batch, "avatar")["seed"] == 7


@pytest.mark.parametrize(("num_frames", "message"), [(13, "25..1441"), (30, "1 \\+ 12\\*N")])
def test_avatar_rejects_invalid_frame_counts(tmp_path, num_frames, message):
    with pytest.raises(OmniClientError, match=message):
        build_payload(_batch(tmp_path, task="avatar", num_frames=num_frames), "avatar")


def test_editing_payload_valid(tmp_path):
    payload = build_payload(_batch(tmp_path, task="editing"), "editing")
    assert payload["task"] == "editing"
    assert payload["num_frames"] == 8
    assert payload["resolution"] == "512"
    assert payload["source_size"] == (640, 360)
    assert len(payload["reference_image_paths"]) == 2
    # The pipeline sizes each reference canvas from these, so they must survive
    # the payload as the reference images' own aspect ratios.
    assert payload["reference_sizes"] == [(640, 360), (640, 360)]


def test_editing_default_frames_cover_the_whole_source(tmp_path):
    batch = _batch(tmp_path, task="editing")
    batch.sampling_params.num_frames = OmniDiffusionSamplingParams().num_frames
    assert batch.sampling_params.num_frames == 1  # the framework default, not a pinned value
    payload = build_payload(batch, "editing")
    assert payload["num_frames"] == 10


def test_editing_rejects_a_source_shorter_than_num_frames(tmp_path):
    with pytest.raises(ValueError, match="at least 12"):
        build_payload(_batch(tmp_path, task="editing", num_frames=12), "editing")


@pytest.mark.parametrize(
    ("task", "overrides", "message"),
    [
        ("avatar", {"image_path": None}, "image_path"),
        ("avatar", {"audio_path": ""}, "audio_path"),
        ("editing", {"video_path": None}, "video_path"),
        ("editing", {"reference_image_paths": []}, "1 or 2"),
    ],
)
def test_rejects_missing_media(tmp_path, task, overrides, message):
    with pytest.raises(OmniClientError, match=message):
        build_payload(_batch(tmp_path, task=task, extra_overrides=overrides), task)


def test_rejects_bad_request(tmp_path):
    with pytest.raises(OmniClientError, match="non-empty"):
        build_payload(_batch(tmp_path, task="avatar", prompt="   "), "avatar")
    double = DiffusionRequestBatch(requests=_batch(tmp_path, task="avatar").requests * 2)
    with pytest.raises(OmniClientError, match="one request"):
        build_payload(double, "avatar")


# ---------------------------------------------------------------------------
# Post-process
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("sample_rate", "has_audio"), [(None, False), (48000, True)])
def test_post_process(sample_rate, has_audio):
    result = vidu_s3_post_process((b"\x00\x01\x02", sample_rate))
    assert result["fps"] == 24
    assert result["video"] == [b"\x00\x01\x02"]
    assert ("audio" in result) is has_audio
    if has_audio:
        assert result["audio"] == [None]
        assert result["audio_sample_rate"] == 48000


def test_post_process_streamed_window_returns_contiguous_uint8_ndarray():
    video = torch.arange(2 * 4 * 4 * 3, dtype=torch.uint8).reshape(2, 4, 4, 3)
    audio = torch.zeros((4000, 2), dtype=torch.float32)
    result = vidu_s3_post_process((video, audio, 48000))
    out_video = result["payload"]["video"]
    assert isinstance(out_video, np.ndarray)
    assert out_video.dtype == np.uint8 and out_video.shape == (2, 4, 4, 3) and out_video.flags.c_contiguous
    np.testing.assert_array_equal(out_video, video.numpy())
    assert result["payload"]["audio"] is audio
    assert result["metadata"] == {"video": {"fps": 24.0}, "audio": {"sample_rate": 48000}}


# ---------------------------------------------------------------------------
# Construction and configuration
# ---------------------------------------------------------------------------


def test_pipeline_lazy_construction(od_config):
    """The pipeline must construct without checkpoint files on disk."""
    pipeline = ViduS3Pipeline(od_config=od_config)
    assert pipeline.task == "avatar"
    # The fixture asks for avatar-mini, the non-default variant, so this also
    # covers model_config.model_variant reaching the pipeline.
    assert pipeline.variant == "mini"
    assert not pipeline.loaded
    # Heavy components are not built yet.
    assert pipeline.backbone is None
    assert pipeline.refiner is None
    assert pipeline.vae is None
    # Idempotent metadata is available without loading, and every weight is
    # loaded lazily, so the loader's strict check stays empty.
    assert pipeline.checkpoint.backbone.name == "quantized"
    assert "avatar" in str(pipeline.checkpoint.backbone)
    assert list(pipeline.weights_sources) == []


@pytest.mark.parametrize("size", ["mini", "pro"])
def test_bf16_backbone_checkpoint_selection(tmp_path, size):
    from vllm_omni.diffusion.models.vidu_s3.weights import ViduS3Checkpoint

    checkpoint = ViduS3Checkpoint.from_snapshot(tmp_path, f"editing-{size}", backbone_precision="bf16", validate=False)
    assert checkpoint.backbone == tmp_path / f"editing-{size}" / "backbone" / "bf16"
    assert checkpoint.refiner == tmp_path / "refiner" / "editing" / "quantized"
    with pytest.raises(ValueError, match="backbone_precision"):
        ViduS3Checkpoint.from_snapshot(tmp_path, f"editing-{size}", backbone_precision="fp8", validate=False)


@pytest.mark.parametrize(
    ("attribute", "value", "message"),
    [
        ("dtype", torch.float16, "BF16"),
        ("max_num_seqs", 2, "does not support"),
        ("lora_path", "/tmp/lora", "does not support"),
    ],
)
def test_pipeline_rejects_unsupported_options(od_config, attribute, value, message):
    setattr(od_config, attribute, value)
    with pytest.raises(ValueError, match=message):
        ViduS3Pipeline(od_config=od_config)


@pytest.mark.parametrize(
    "offload",
    [
        {"enable_cpu_offload": True},
        {"enable_layerwise_offload": True},
        {"diffusion_offload_config": {"mode": "module", "components": ["text_encoder"]}},
        {"diffusion_offload_config": {"mode": "layer", "components": ["dit"]}},
    ],
)
def test_pipeline_rejects_generic_offloading(od_config, offload):
    config = replace(od_config, model_config={**od_config.model_config, "dac_device": "cpu"}, **offload)
    with pytest.raises(ValueError, match="generic offloading"):
        ViduS3Pipeline(od_config=config)


def test_pipeline_rejects_text_encoder_device_with_tensor_parallelism(tmp_path):
    # Every TP rank keeps its T5Gemma shard on its own device.
    config = _config_for(tmp_path, "avatar-pro", DiffusionParallelConfig(tensor_parallel_size=4))
    config.model_config["text_encoder_device"] = "cuda:1"
    with pytest.raises(ValueError, match="tensor_parallel_size=1"):
        ViduS3Pipeline(od_config=config)


def test_pipeline_rejects_a_task_type_that_does_not_match_the_variant(tmp_path):
    config = _config_for(tmp_path, "editing-mini")
    config.task_type = "avatar"
    with pytest.raises(ValueError, match="does not match model_variant"):
        ViduS3Pipeline(od_config=config)


@pytest.mark.parametrize(
    ("variant", "parallel", "message"),
    [
        ("editing-pro", DiffusionParallelConfig(tensor_parallel_size=1, ulysses_degree=4), "tensor_parallel_size=4"),
        ("editing-pro", DiffusionParallelConfig(tensor_parallel_size=4, ulysses_degree=2), "tensor_parallel_size=4"),
        # Mini shards over the Ulysses group, so no other axis may take ranks.
        ("editing-mini", DiffusionParallelConfig(ulysses_degree=2, tensor_parallel_size=2), "sequence group"),
        ("editing-mini", DiffusionParallelConfig(ulysses_degree=2, cfg_parallel_size=2), "sequence group"),
        ("editing-mini", DiffusionParallelConfig(ulysses_degree=2, ring_degree=2), "ulysses_degree only"),
        ("editing-mini", DiffusionParallelConfig(ulysses_degree=3), "1, 2, 4 or 8"),
        ("editing-mini", DiffusionParallelConfig(ulysses_degree=16), "1, 2, 4 or 8"),
        (
            "editing-mini",
            DiffusionParallelConfig(ulysses_degree=1, vae_patch_parallel_size=2),
            "vae_patch_parallel_size",
        ),
        (
            "editing-mini",
            DiffusionParallelConfig(ulysses_degree=4, vae_patch_parallel_size=2),
            "vae_patch_parallel_size",
        ),
        (
            "avatar-mini",
            DiffusionParallelConfig(ulysses_degree=8, vae_patch_parallel_size=4),
            "vae_patch_parallel_size",
        ),
        # Pro always shards its VAE over the four TP ranks; the knob is Mini only.
        (
            "editing-pro",
            DiffusionParallelConfig(tensor_parallel_size=4, vae_patch_parallel_size=2),
            "leave vae_patch_parallel_size at 1",
        ),
        (
            "avatar-pro",
            DiffusionParallelConfig(tensor_parallel_size=4, vae_patch_parallel_size=4),
            "leave vae_patch_parallel_size at 1",
        ),
    ],
)
def test_pipeline_rejects_parallel_layouts(tmp_path, variant, parallel, message):
    with pytest.raises(ValueError, match=message):
        ViduS3Pipeline(od_config=_config_for(tmp_path, variant, parallel))


@pytest.mark.parametrize(
    ("variant", "parallel"),
    [
        ("editing-mini", DiffusionParallelConfig(ulysses_degree=1)),
        ("editing-mini", DiffusionParallelConfig(ulysses_degree=2)),
        ("editing-mini", DiffusionParallelConfig(ulysses_degree=4)),
        ("editing-mini", DiffusionParallelConfig(ulysses_degree=8)),
        ("editing-mini", DiffusionParallelConfig(ulysses_degree=2, vae_patch_parallel_size=2)),
        ("editing-mini", DiffusionParallelConfig(ulysses_degree=8, vae_patch_parallel_size=8)),
        ("editing-pro", DiffusionParallelConfig(tensor_parallel_size=4)),
        ("avatar-mini", DiffusionParallelConfig(ulysses_degree=2)),
        ("avatar-mini", DiffusionParallelConfig(ulysses_degree=4)),
        ("avatar-mini", DiffusionParallelConfig(ulysses_degree=8)),
        ("avatar-mini", DiffusionParallelConfig(ulysses_degree=4, vae_patch_parallel_size=4)),
        ("avatar-mini", DiffusionParallelConfig(ulysses_degree=8, vae_patch_parallel_size=8)),
        ("avatar-pro", DiffusionParallelConfig(tensor_parallel_size=4)),
    ],
)
def test_pipeline_accepts_supported_parallel_layouts(tmp_path, variant, parallel):
    ViduS3Pipeline(od_config=_config_for(tmp_path, variant, parallel))


@pytest.mark.parametrize(
    "backend,installed,error,message",
    [
        ("vllm_ascend", False, ValueError, "pre-routed local weights"),
        ("mindiesd", False, ImportError, "GELU"),
        ("mindiesd", True, RuntimeError, "GELU"),
    ],
)
def test_pro_fused_moe_fails_before_checkpoint_access(tmp_path, monkeypatch, backend, installed, error, message):
    config = _config_for(tmp_path, "avatar-pro", DiffusionParallelConfig(tensor_parallel_size=4))
    config.model_config["moe_backend"] = "fused"
    with patch.dict(sys.modules, {"vllm_ascend.platform": SimpleNamespace(NPUPlatform=object)}):
        from vllm_omni.platforms.npu.platform import NPUOmniPlatform

    runtime = SimpleNamespace(additional_config={"fused_moe": {"backend": backend}})
    monkeypatch.setattr("vllm.config.get_current_vllm_config", lambda: runtime)
    legacy = SimpleNamespace(fused_moe=lambda hidden_states: None)
    monkeypatch.setitem(sys.modules, "mindiesd", legacy if installed else None)
    monkeypatch.setattr(pipeline_vidu_s3, "current_omni_platform", NPUOmniPlatform)
    resolve = Mock(side_effect=AssertionError("unexpected checkpoint access"))
    monkeypatch.setattr(pipeline_vidu_s3, "resolve_model_root", resolve)
    with pytest.raises(error, match=message):
        ViduS3Pipeline(od_config=config)
    resolve.assert_not_called()


@pytest.mark.parametrize("variant", ["avatar-pro", "editing-pro"])
@pytest.mark.parametrize(
    "mode,backend,expected",
    [("tp", None, False), ("tp", "fused", True), ("ep", None, True), ("ep", "fused", True)],
)
def test_pro_moe_keeps_tp4_attention(tmp_path, monkeypatch, variant, mode, backend, expected):
    from vllm_omni.diffusion.models.vidu_s3 import moe_backbone

    config = _config_for(tmp_path, variant, DiffusionParallelConfig(tensor_parallel_size=4))
    config.model_config["moe_parallel_mode"] = mode
    validate = Mock()
    monkeypatch.setattr(type(pipeline_vidu_s3.current_omni_platform), "validate_diffusion_moe_local_weights", validate)
    if not expected:
        monkeypatch.setitem(sys.modules, "mindiesd", None)
    if backend is not None:
        config.model_config["moe_backend"] = backend
    pipeline = ViduS3Pipeline(od_config=config)
    group = object()
    monkeypatch.setattr(pipeline_vidu_s3, "get_world_group", lambda: SimpleNamespace(device_group=group))
    monkeypatch.setattr(moe_backbone, "ViduS3MoEBackbone", lambda **kwargs: kwargs)
    kwargs = pipeline.load_backbone()
    assert kwargs["tp_group"] is group
    assert kwargs["moe_parallel_mode"] == mode
    assert kwargs["moe_backend"] == ("fused" if expected else "native")
    assert "attention_ulysses" not in kwargs
    assert pipeline.text_encoder_sharded
    if expected:
        validate.assert_called_once_with(activation="gelu_no_mul")
        assert pipeline.checkpoint.backbone_precision == "bf16"
    else:
        validate.assert_not_called()


@pytest.mark.parametrize("mode", ["tp", "ep"])
@pytest.mark.parametrize("a5", [False, True], ids=["a2", "a5"])
@pytest.mark.parametrize("mxfp8", [False, True], ids=["bf16", "mxfp8"])
def test_pro_moe_precision_by_device(tmp_path, monkeypatch, mode, a5, mxfp8):
    from vllm_omni.quantization import build_quant_config, resolve_component_quant_config

    config = _config_for(tmp_path, "editing-pro", DiffusionParallelConfig(tensor_parallel_size=4))
    config.model_config.update(moe_backend="fused", moe_parallel_mode=mode)
    monkeypatch.setattr(type(pipeline_vidu_s3.current_omni_platform), "validate_diffusion_moe_local_weights", Mock())
    monkeypatch.setattr("vllm_omni.platforms.npu.is_a5", lambda device: a5)
    if mxfp8:
        excluded = "transformer.vidu_blocks.1.x_mlp.experts"
        config.quantization_config = build_quant_config({"transformer": {"method": "mxfp8"}, excluded: None})
        if not a5:
            with pytest.raises(ValueError, match="Ascend A5"):
                ViduS3Pipeline(od_config=config)
            return

    pipe = ViduS3Pipeline(od_config=config)
    assert pipe.checkpoint.backbone_precision == "bf16"
    assert (pipe.backbone_quant_config is not None) == mxfp8
    if mxfp8:
        assert resolve_component_quant_config(pipe.backbone_quant_config, f"{excluded}.linear_fc1") is None
        enabled = resolve_component_quant_config(
            pipe.backbone_quant_config, "transformer.vidu_blocks.1.c_mlp.linear_fc1"
        )
        assert enabled.get_name() == "mxfp8"
    assert pipe.moe_backend == "fused"
    assert pipe.moe_parallel_mode == mode


@pytest.mark.parametrize(
    "variant,settings,error",
    [
        ("avatar-mini", {}, "only supported by Pro"),
        ("avatar-pro", {"moe_backend": "unknown"}, "moe_backend"),
        ("avatar-pro", {"moe_parallel_mode": "ep", "moe_backend": "native"}, "EP requires"),
        ("editing-pro", {"backbone_precision": "w4a8"}, "requires backbone_precision"),
    ],
)
def test_pro_moe_rejects_incompatible_backend(tmp_path, variant, settings, error):
    config = _config_for(tmp_path, variant, DiffusionParallelConfig(tensor_parallel_size=4))
    config.model_config.update({"moe_backend": "fused", **settings})
    with pytest.raises(ValueError, match=error):
        ViduS3Pipeline(od_config=config)


@pytest.mark.parametrize(
    ("variant", "mode", "precision", "error"),
    [
        ("avatar-mini", "ep", "bf16", "only supported by Pro"),
        ("editing-pro", "ep", "w4a8", "requires backbone_precision"),
        ("avatar-pro", "invalid", "bf16", "moe_parallel_mode"),
    ],
)
def test_pro_ep_rejects_incompatible_config(tmp_path, variant, mode, precision, error):
    config = _config_for(tmp_path, variant, DiffusionParallelConfig(tensor_parallel_size=4))
    config.model_config.update(moe_parallel_mode=mode, backbone_precision=precision)
    with pytest.raises(ValueError, match=error):
        ViduS3Pipeline(od_config=config)


def test_ascend_avatar_rejects_world_vae_sharding(tmp_path):
    config = _config_for(tmp_path, "avatar-mini", DiffusionParallelConfig(ulysses_degree=8, vae_patch_parallel_size=8))
    validate_parallelism(config, "mini")
    with pytest.raises(ValueError, match="own the VAE decode group"):
        validate_parallelism(config, "mini", stage_parallel=True)


@pytest.mark.parametrize("rank", [0, 3, 4, 7])
def test_ascend_avatar_decode_group_is_local_to_refiner(monkeypatch, rank):
    group = object()
    monkeypatch.setattr(pipeline_vidu_s3, "get_world_group", lambda: SimpleNamespace(rank_in_group=rank))
    monkeypatch.setattr(
        pipeline_vidu_s3,
        "ViduS3VideoCodec",
        lambda *args, **kwargs: SimpleNamespace(stage_decode_group=None, group=kwargs.get("group")),
    )
    pipe = ViduS3Pipeline.__new__(ViduS3Pipeline)
    torch.nn.Module.__init__(pipe)
    pipe.variant = "mini"
    pipe.od_config = SimpleNamespace(parallel_config=SimpleNamespace(vae_patch_parallel_size=1))
    pipe.wan_vae_path = lambda: Path("vae.pth")
    pipe.model_root = Path(".")
    pipe.device = torch.device("cpu")
    pipe.enable_vae_fast_path = False
    pipe.ascend_avatar_stage_parallel = True
    pipe.avatar_refiner_group = group
    codec = pipe.load_vae()
    assert codec.group is None
    assert codec.stage_decode_group is (group if rank < 4 else None)
    if rank < 4:
        pipe.avatar_refiner_group = None
        with pytest.raises(RuntimeError, match="Avatar decode requires the Refiner group"):
            pipe.load_vae()


def test_ascend_avatar_checks_device_type_only(tmp_path, monkeypatch):
    config = _config_for(tmp_path, "avatar-mini", DiffusionParallelConfig(ulysses_degree=8))
    config.model_config.update(stage_parallel=True, keep_models_resident=True, text_encoder_device="cpu")
    config.step_execution = False
    config.streaming_output = True

    monkeypatch.setattr(pipeline_vidu_s3, "get_local_device", lambda: torch.device("cpu"))
    with pytest.raises(ValueError, match="requires an Ascend NPU"):
        ViduS3Pipeline(od_config=config)

    monkeypatch.setattr(pipeline_vidu_s3, "get_local_device", lambda: SimpleNamespace(type="npu"))
    pipeline = ViduS3Pipeline(od_config=config)
    assert pipeline.ascend_avatar_stage_parallel
    assert pipeline.dac_device is None

    bad_flag = replace(config, model_config={**config.model_config, "stage_parallel": "true"})
    with pytest.raises(ValueError, match="stage_parallel must be a boolean"):
        ViduS3Pipeline(od_config=bad_flag)


def test_avatar_rgb_rounding_before_encoding():
    frames = torch.tensor([-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0]).expand(3, 2, 1, -1)
    rgb = pipeline_vidu_s3.frames_to_rgb(frames)
    assert rgb.device == frames.device and rgb.is_contiguous()
    assert rgb.shape == (2, 1, 7, 3)
    assert rgb[0, 0, :, 0].tolist() == [0, 0, 64, 128, 191, 255, 255]
    np.testing.assert_array_equal(rgb.numpy(), pipeline_vidu_s3.frames_to_host_rgb(frames))


def test_ascend_avatar_single_rank_decode_returns_float(monkeypatch):
    from vllm_omni.diffusion.models.vidu_s3.vae import ViduS3VideoCodec

    codec = ViduS3VideoCodec.__new__(ViduS3VideoCodec)
    torch.nn.Module.__init__(codec)
    codec.stage_decode_group = object()
    codec.causal_decode_started = False
    codec.vae = SimpleNamespace(_decode_temporal=lambda value, **kwargs: (value,))
    monkeypatch.setattr(codec, "from_latent", lambda x: x)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 1)
    values = torch.ones(1, 3, 1, 2, 2, dtype=torch.bfloat16)
    torch.testing.assert_close(codec.decode_chunk(values), values.float())


def test_ascend_avatar_uses_request_streaming(tmp_path, monkeypatch):
    from tests.helpers.stage_config import get_deploy_config_path
    from vllm_omni.config.resolver import resolve_omni_config
    from vllm_omni.engine.stage_init_utils import build_diffusion_config, extract_stage_metadata_from_omni_stage_config
    from vllm_omni.platforms import current_omni_platform

    model = str(_make_model_index(tmp_path, variants=("avatar-mini",)))
    if current_omni_platform.device_control_env_var:
        monkeypatch.delenv(current_omni_platform.device_control_env_var, raising=False)
    monkeypatch.setattr(current_omni_platform, "get_device_count", lambda: 8)
    deploy_path = str(get_deploy_config_path("vidu_s3_mini_realtime.yaml"))
    default_resolution = resolve_omni_config(
        model,
        trust_remote_code=False,
        deploy_config_path=deploy_path,
        cli_overrides=None,
        stage_overrides=None,
        strategy_config_path=None,
    )
    [default_stage] = default_resolution.stage_configs
    default_metadata = extract_stage_metadata_from_omni_stage_config(default_stage)
    default_config = build_diffusion_config(model, default_stage, default_metadata)
    assert default_stage.runtime_config.devices == "0"
    assert default_config.step_execution and default_config.streaming_output
    assert default_config.engine_backend == pipeline_vidu_s3.AR_ENGINE
    assert default_config.parallel_config.ulysses_degree == 1
    assert not prefers_request_streaming(ViduS3Pipeline, default_config)

    resolution = resolve_omni_config(
        model,
        trust_remote_code=False,
        deploy_config_path=deploy_path,
        cli_overrides={"default_sampling_params": '{"0": {"streaming_max_output_bytes": 268435456}}'},
        stage_overrides={
            "0": {
                "devices": "0,1,2,3,4,5,6,7",
                "ulysses_degree": 8,
                "engine_backend": "default",
                "step_execution": False,
                "model_config": {
                    "stage_parallel": True,
                    "text_encoder_device": "npu:0",
                    "dac_device": "npu:0",
                    "keep_models_resident": True,
                },
            }
        },
        strategy_config_path=None,
    )
    [stage] = resolution.stage_configs
    metadata = extract_stage_metadata_from_omni_stage_config(stage)
    config = build_diffusion_config(model, stage, metadata)
    assert stage.runtime_config.devices == "0,1,2,3,4,5,6,7"
    assert metadata.default_sampling_params.streaming_max_output_bytes == 256 * 1024**2
    assert config.model_class_name == "ViduS3Pipeline"
    assert config.model_config["model_variant"] == "avatar-mini"
    assert config.model_config["stage_parallel"] is True
    assert config.model_config["dac_device"] == "npu:0"
    assert config.parallel_config.world_size == config.parallel_config.ulysses_degree == 8
    assert config.streaming_output and not config.step_execution
    assert config.engine_backend == "default"
    validate_configuration(config, stage_parallel=True)
    validate_parallelism(config, "mini", stage_parallel=True)
    assert supports_step_execution(ViduS3Pipeline)
    assert ViduS3Pipeline.supports_request_cancellation is True
    assert prefers_request_streaming(ViduS3Pipeline, config)
    assert not prefers_request_streaming(ViduS3Pipeline, replace(config, model_config={"model_variant": "avatar-mini"}))


@pytest.mark.parametrize("exception_type", [RuntimeError, ValueError])
def test_ascend_avatar_retires_workers_after_rank_local_stage_failure(exception_type):
    from vllm_omni.diffusion.distributed.errors import DistributedExecutionError

    stage_error = exception_type("NPU stage failed before the next collective")
    with pytest.raises(DistributedExecutionError, match="Vidu S3 stage communication failed") as stopped:
        with pipeline_vidu_s3.avatar_stage_transport():
            raise stage_error
    assert stopped.value.__cause__ is stage_error
    assert not isinstance(stopped.value, Exception)


@pytest.mark.parametrize("failure_stage", ["feedback_encode", "watermark"])
def test_ascend_avatar_refine_window_post_collective_failure_stays_recoverable(monkeypatch, failure_stage):
    pipe = ViduS3Pipeline.__new__(ViduS3Pipeline)
    pipe.task = "avatar"
    pipe.device = torch.device("cpu")
    local_error = RuntimeError(f"local {failure_stage} OOM")
    decoded = torch.zeros(1, 3, 2, 16, 16)

    def fake_encode(_frame, image=True):
        if failure_stage == "feedback_encode":
            raise local_error
        return torch.zeros(1, 16, 1, 2, 2)

    pipe.refiner = SimpleNamespace(infer=lambda _req: torch.zeros(1, 16, 2, 2, 2))
    pipe.vae = SimpleNamespace(decode_chunk=lambda _lat, transport_guard=None: decoded, encode=fake_encode)
    if failure_stage == "watermark":
        monkeypatch.setattr(pipeline_vidu_s3, "watermark_frames", lambda _frames: (_ for _ in ()).throw(local_error))
    else:
        monkeypatch.setattr(pipeline_vidu_s3, "watermark_frames", lambda frames: frames)

    rollout = SimpleNamespace(
        audio_ref=torch.zeros(1, 1, 100),
        reference=torch.zeros(1, 16, 1, 2, 2),
        latent_start=0,
        seed=42,
        num_frames=16,
        emitted_frames=0,
        output_rank=True,
    )
    with pytest.raises(RuntimeError) as caught:
        pipe._refine_window(rollout, torch.zeros(1, 16, 3, 1, 1), 0, last=False, transport_guard=True)
    assert caught.value is local_error


@pytest.mark.parametrize("failure_stage", ["refiner", "decode"])
def test_ascend_avatar_refine_window_collective_failure_raises_distributed_error(failure_stage):
    from contextlib import nullcontext

    from vllm_omni.diffusion.distributed.errors import DistributedExecutionError

    pipe = ViduS3Pipeline.__new__(ViduS3Pipeline)
    pipe.task = "avatar"
    pipe.device = torch.device("cpu")
    collective_error = RuntimeError(f"{failure_stage} collective failed")
    pipe.refiner = SimpleNamespace(
        infer=lambda _req: (_ for _ in ()).throw(collective_error)
        if failure_stage == "refiner"
        else torch.zeros(1, 16, 2, 2, 2)
    )

    def fake_decode(_lat, *, transport_guard=None):
        if failure_stage == "decode":
            guard = transport_guard() if transport_guard is not None else nullcontext()
            with guard:
                raise collective_error
        return torch.zeros(1, 3, 2, 16, 16)

    pipe.vae = SimpleNamespace(
        decode_chunk=fake_decode,
        encode=lambda _frame, image=True: torch.zeros(1, 16, 1, 2, 2),
    )
    rollout = SimpleNamespace(
        audio_ref=torch.zeros(1, 1, 100),
        reference=torch.zeros(1, 16, 1, 2, 2),
        latent_start=0,
        seed=42,
        num_frames=16,
        emitted_frames=0,
        output_rank=True,
    )
    with pytest.raises(DistributedExecutionError, match="Vidu S3 stage communication failed") as stopped:
        pipe._refine_window(rollout, torch.zeros(1, 16, 3, 1, 1), 0, last=False, transport_guard=True)
    assert stopped.value.__cause__ is collective_error


def test_ascend_avatar_decode_chunk_post_gather_cat_oom_stays_recoverable(monkeypatch):
    from vllm_omni.diffusion.models.vidu_s3 import vae as vae_mod

    codec = vae_mod.ViduS3VideoCodec.__new__(vae_mod.ViduS3VideoCodec)
    torch.nn.Module.__init__(codec)
    codec.group = None
    codec.stage_decode_group = object()
    codec.from_latent = lambda z: z
    codec.decode_local = lambda z, *, cast_float=True: torch.zeros(1, 3, 1, z.size(-2) * 16, z.size(-1) * 16)

    monkeypatch.setattr(vae_mod.dist, "get_world_size", lambda group: 2)
    monkeypatch.setattr(vae_mod.dist, "get_rank", lambda group: 1)
    monkeypatch.setattr(vae_mod.dist, "all_gather_into_tensor", lambda out, inp, group=None: None)
    post_gather_oom = torch.OutOfMemoryError("post-gather cat OOM on rank 1")
    monkeypatch.setattr(vae_mod.torch, "cat", lambda *args, **kwargs: (_ for _ in ()).throw(post_gather_oom))

    with pytest.raises(torch.OutOfMemoryError) as caught:
        codec.decode_chunk(torch.zeros(1, 16, 1, 4, 4), transport_guard=pipeline_vidu_s3.avatar_stage_transport)
    assert caught.value is post_gather_oom


def test_ascend_avatar_decode_chunk_pre_gather_from_latent_oom_is_fatal(monkeypatch):
    from vllm_omni.diffusion.distributed.errors import DistributedExecutionError
    from vllm_omni.diffusion.models.vidu_s3 import vae as vae_mod

    codec = vae_mod.ViduS3VideoCodec.__new__(vae_mod.ViduS3VideoCodec)
    torch.nn.Module.__init__(codec)
    codec.group = None
    codec.stage_decode_group = object()
    pre_gather_oom = torch.OutOfMemoryError("from_latent OOM before gather")
    codec.from_latent = lambda z: (_ for _ in ()).throw(pre_gather_oom)
    monkeypatch.setattr(vae_mod.dist, "get_world_size", lambda group: 2)

    with pytest.raises(DistributedExecutionError, match="Vidu S3 stage communication failed") as stopped:
        codec.decode_chunk(torch.zeros(1, 16, 1, 4, 4), transport_guard=pipeline_vidu_s3.avatar_stage_transport)
    assert stopped.value.__cause__ is pre_gather_oom


@pytest.mark.parametrize("mode", ["collective_error", "oom_vote", "runtime_beats_oom"])
def test_ascend_avatar_sync_stage_errors_collective_failure_vs_oom_vote(monkeypatch, mode):
    from vllm_omni.diffusion.distributed import utils as dist_utils
    from vllm_omni.diffusion.distributed.errors import DistributedExecutionError

    status = torch.zeros((), dtype=torch.int32, device="cpu")
    if mode == "collective_error":
        broken = RuntimeError("gloo all_reduce broken")
        monkeypatch.setattr(dist_utils.dist, "all_reduce", lambda *a, **kw: (_ for _ in ()).throw(broken))
        with pytest.raises(DistributedExecutionError, match="error synchronization failed") as stopped:
            with dist_utils.sync_stage_errors("test", None, status, fatal_collective_error=DistributedExecutionError):
                pass
        assert stopped.value.__cause__ is broken
    elif mode == "oom_vote":

        def fake_reduce(tensor, op=None, group=None):
            tensor.fill_(1)

        monkeypatch.setattr(dist_utils.dist, "all_reduce", fake_reduce)
        with pytest.raises(torch.OutOfMemoryError, match="another rank ran out of memory"):
            with dist_utils.sync_stage_errors("test", None, status, fatal_collective_error=DistributedExecutionError):
                pass
    else:

        def peer_runtime_error(tensor, op=None, group=None):
            assert int(tensor.item()) == 1
            tensor.fill_(2)

        monkeypatch.setattr(dist_utils.dist, "all_reduce", peer_runtime_error)
        with pytest.raises(RuntimeError, match="another rank failed"):
            with dist_utils.sync_stage_errors("test", None, status, fatal_collective_error=DistributedExecutionError):
                raise torch.OutOfMemoryError("local OOM")


@pytest.mark.parametrize("fail_source", ["vae_checkpoint", "portrait"])
def test_ascend_avatar_stage_portrait_distinguishes_vae_checkpoint_oserror(monkeypatch, fail_source):
    pipe = ViduS3Pipeline.__new__(ViduS3Pipeline)
    pipe.device = torch.device("cpu")
    pipe.stage_reached = False
    pipe.conditioning = SimpleNamespace(get=lambda *a, **kw: a[2]())

    def fake_stage_model(name):
        assert name == "vae"
        if fail_source == "vae_checkpoint":
            raise OSError("missing Wan2.2_VAE.pth")
        return object()

    pipe.stage_model = fake_stage_model
    monkeypatch.setattr(
        pipeline_vidu_s3,
        "encode_portrait",
        lambda *a, **kw: (_ for _ in ()).throw(OSError("unreadable portrait")),
    )

    def run_on_zero(group, callback, *, client_error=None, tensor_payload=False, transport_guard=False):
        assert transport_guard is True
        return callback()

    monkeypatch.setattr(pipeline_vidu_s3, "run_on_rank_zero", run_on_zero)
    group = SimpleNamespace(rank_in_group=0, ranks=[0, 1, 2, 3, 4, 5, 6, 7])
    expected_exc = RuntimeError if fail_source == "vae_checkpoint" else OmniClientError
    match = "VAE checkpoint" if fail_source == "vae_checkpoint" else "portrait"
    with pytest.raises(expected_exc, match=match):
        pipe._stage_portrait({"image_path": "p.png", "digests": {"portrait": "x"}}, group, 16, 16)
    assert pipe.stage_reached is True


def test_ascend_avatar_ensure_loaded_skips_sync_when_loaded_and_separates_validate_from_groups(monkeypatch):
    from vllm_omni.diffusion.distributed import utils as dist_utils
    from vllm_omni.diffusion.distributed.errors import DistributedExecutionError

    pipe = ViduS3Pipeline.__new__(ViduS3Pipeline)
    pipe.ascend_avatar_stage_parallel = True
    pipe.loaded = True
    monkeypatch.setattr(pipeline_vidu_s3, "get_world_group", lambda: pytest.fail("warm request must not query group"))
    monkeypatch.setattr(dist_utils.dist, "all_reduce", lambda *a, **kw: pytest.fail("warm request must not sync"))
    pipe.ensure_loaded()

    events: list[str] = []
    group = SimpleNamespace(cpu_group=object(), rank_in_group=0, ranks=list(range(8)))
    monkeypatch.setattr(pipeline_vidu_s3, "get_world_group", lambda: group)
    pipe.checkpoint = SimpleNamespace(validate=lambda: events.append("validate"))
    monkeypatch.setattr(pipe, "_init_avatar_groups", lambda g: events.append("init_groups"))
    monkeypatch.setattr(pipe, "_load_conditioning_models", lambda g: events.append("load_cond"))

    def peer_validate_fail(tensor, op=None, group=None):
        events.append("sync")
        tensor.fill_(2)

    monkeypatch.setattr(dist_utils.dist, "all_reduce", peer_validate_fail)
    pipe.loaded = False
    with pytest.raises(RuntimeError, match="checkpoint validation failed"):
        pipe.ensure_loaded()
    assert events == ["validate", "sync"]
    assert not pipe.loaded

    def fail_reduce(*args, **kwargs):
        raise RuntimeError("gloo down")

    events.clear()
    monkeypatch.setattr(dist_utils.dist, "all_reduce", fail_reduce)
    with pytest.raises(DistributedExecutionError, match="checkpoint validation error synchronization failed"):
        pipe.ensure_loaded()
    assert events == ["validate"]

    def fail_groups(g):
        raise RuntimeError("new_group timeout")

    events.clear()
    monkeypatch.setattr(dist_utils.dist, "all_reduce", lambda tensor, op=None, group=None: events.append("sync"))
    monkeypatch.setattr(pipe, "_init_avatar_groups", fail_groups)
    with pytest.raises(DistributedExecutionError, match="Vidu S3 stage communication failed"):
        pipe.ensure_loaded()
    assert events == ["validate", "sync"]
    assert not pipe.loaded

    events.clear()
    monkeypatch.setattr(pipe, "_init_avatar_groups", lambda g: events.append("init_groups"))
    pipe.ensure_loaded()
    assert pipe.loaded
    assert events == ["validate", "sync", "init_groups", "load_cond", "sync"]
    pipe.ensure_loaded()
    assert events == ["validate", "sync", "init_groups", "load_cond", "sync"]


@pytest.mark.parametrize("fail_source", ["vae_checkpoint", "portrait"])
def test_ascend_avatar_stage_portrait_clears_resident_models_symmetrically(od_config, monkeypatch, fail_source):
    class StageBroadcastGroup(_Group):
        ranks = list(range(8))
        cpu_group = None

        def broadcast_tensor_dict(self, obj, src=0):
            if self.rank_in_group == src:
                self._shared["tensor"] = obj
                return obj
            return self._shared["tensor"]

    shared: dict = {}
    pipes = []
    sentinels = []
    for rank in (0, 1):
        pipe, _ = _pipeline_with_stage_doubles(od_config, monkeypatch, resident=True)
        pipe.ascend_avatar_stage_parallel = True
        sentinel = object()
        pipe.resident_models["backbone"] = sentinel
        sentinels.append(sentinel)
        monkeypatch.setattr(pipe, "ensure_loaded", lambda: None)
        monkeypatch.setattr(
            pipe,
            "_prepare_rollout",
            lambda payload, group, p=pipe: p._stage_portrait(payload, group, 16, 16),
        )
        if rank == 0:

            def rank0_stage_model(name):
                assert name == "vae"
                if fail_source == "vae_checkpoint":
                    raise OSError("missing Wan2.2_VAE.pth")
                return object()

            monkeypatch.setattr(pipe, "stage_model", rank0_stage_model)
        else:
            monkeypatch.setattr(pipe, "stage_model", lambda name: pytest.fail("rank 1 must not stage VAE"))
        pipes.append(pipe)

    monkeypatch.setattr(
        pipeline_vidu_s3,
        "build_payload",
        lambda *a, **kw: {"image_path": "p.png", "digests": {"portrait": "x"}},
    )
    monkeypatch.setattr(
        pipeline_vidu_s3,
        "encode_portrait",
        lambda *a, **kw: (_ for _ in ()).throw(OSError("unreadable portrait")),
    )
    request = SimpleNamespace(is_dummy_run=lambda: False)
    expected_exc = RuntimeError if fail_source == "vae_checkpoint" else OmniClientError
    match = "VAE checkpoint" if fail_source == "vae_checkpoint" else "portrait"

    for rank, pipe in enumerate(pipes):
        group = StageBroadcastGroup(rank, shared)
        monkeypatch.setattr(pipeline_vidu_s3, "get_world_group", lambda g=group: g)
        with pytest.raises(expected_exc, match=match):
            pipe.forward(request)

    if fail_source == "vae_checkpoint":
        assert all(pipe.resident_models == {} for pipe in pipes)
    else:
        assert all(pipe.resident_models == {"backbone": s} for pipe, s in zip(pipes, sentinels, strict=True))


def test_run_on_rank_zero_transport_guard_wraps_object_broadcast():
    from vllm_omni.diffusion.distributed.errors import DistributedExecutionError

    broken = RuntimeError("gloo object broadcast failed")

    class BrokenObjectGroup(_Group):
        def broadcast_object(self, obj, src=0):
            raise broken

    with pytest.raises(RuntimeError, match="gloo object broadcast failed") as raw:
        run_on_rank_zero(BrokenObjectGroup(0, {}), lambda: {"ok": True})
    assert raw.value is broken

    for rank in (0, 1):
        with pytest.raises(DistributedExecutionError, match="Vidu S3 stage communication failed") as wrapped:
            run_on_rank_zero(BrokenObjectGroup(rank, {}), lambda: {"ok": True}, transport_guard=True)
        assert wrapped.value.__cause__ is broken

    def fail_callback():
        raise ValueError("bad request")

    with pytest.raises(DistributedExecutionError, match="Vidu S3 stage communication failed") as wrapped_err:
        run_on_rank_zero(BrokenObjectGroup(0, {}), fail_callback, client_error=OmniClientError, transport_guard=True)
    assert wrapped_err.value.__cause__ is broken


def test_ascend_avatar_checks_in_flight_window_budget(tmp_path):
    from vllm_omni.diffusion.request_streaming import RequestStreamState

    request = _batch(tmp_path, task="avatar", size=(576, 1024), num_frames=721)
    assert build_payload(request, "avatar")["resolution"] == "512"
    sp = request.sampling_params
    with pytest.raises(OmniClientError, match="in-flight windows"):
        build_payload(request, "avatar", stage_parallel=True)

    sp.streaming_max_output_bytes = 256 * 1024**2
    assert build_payload(request, "avatar", stage_parallel=True)["resolution"] == "512"
    stream = RequestStreamState(max_output_bytes=sp.streaming_max_output_bytes, output_ack=False)
    for index, frames in enumerate((13, 12, 12)):
        rgb = torch.empty(frames, 1376, 768, 3, device="meta", dtype=torch.uint8)
        audio = torch.empty(frames * pipeline_vidu_s3.SAMPLES_PER_FRAME, 2, device="meta", dtype=torch.float32)
        output = pipeline_vidu_s3.DiffusionOutput(output=(rgb, audio, 48000), total_chunks=60)
        action, _ = stream.accept_chunk("req", index, output, None, str(index))
        assert action == "emit"
    assert 64 * 1024**2 < stream.in_flight_bytes <= sp.streaming_max_output_bytes
    for index in range(3):
        stream.release_chunk(index)
    assert stream.in_flight_bytes == 0
    sp.streaming_max_output_bytes = 64 * 1024**2
    with pytest.raises(OmniClientError, match="in-flight windows"):
        build_payload(request, "avatar", stage_parallel=True)


def test_ascend_avatar_request_stream_slow_consumer_and_cancellation(od_config, monkeypatch):
    from vllm_omni.diffusion.cancellation import RequestCancellationRegistry, request_cancellation_scope
    from vllm_omni.diffusion.request_streaming import RequestStreamState
    from vllm_omni.platforms import current_omni_platform

    pipeline, stages = _pipeline_with_stage_doubles(od_config, monkeypatch, resident=True)
    pipeline.device = torch.device("cpu")
    pipeline.avatar_transfer_group = object()
    pipeline.avatar_refiner_group = object()
    samples = pipeline_vidu_s3.SAMPLES_PER_FRAME
    track = torch.zeros((2, 37 * samples), dtype=torch.float32)
    rollout = SimpleNamespace(num_frames=37, emitted_frames=0, cond=torch.zeros(1, 2, 1, 2, 2), soundtrack=track)
    single_window_bytes = 13 * 4 * 4 * 3 + 13 * samples * 2 * 4
    stream = RequestStreamState(max_output_bytes=single_window_bytes + 1, output_ack=False)
    signals = RequestCancellationRegistry()
    observed_bytes: list[int] = []
    buffered: list[int] = []

    def slow_emit(output):
        action, _ = stream.accept_chunk("slow-req", output.chunk_index, output, None, f"out-{output.chunk_index}")
        observed_bytes.append(stream.in_flight_bytes)
        if action == "emit":
            buffered.append(output.chunk_index)
        else:
            assert action == "fail"
            signals.cancel(["slow-req"])

    def refine(state, latent, index, *, last, upscaled_latent, transport_guard=False):
        del latent, last, upscaled_latent, transport_guard
        count = 13 if index == 0 else 12
        state.emitted_frames += count
        return torch.zeros(1, 3, count, 4, 4)

    monkeypatch.setattr(current_omni_platform, "synchronize", lambda: None)
    monkeypatch.setattr(pipeline, "_prepare_rollout", lambda payload, group: rollout)
    monkeypatch.setattr(pipeline, "_refine_window", refine)
    monkeypatch.setattr(pipeline_vidu_s3, "get_emit_chunk", lambda: slow_emit)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.distributed, "recv", lambda tensor, **kwargs: tensor.zero_())
    monkeypatch.setattr(torch.distributed, "broadcast", lambda *args, **kwargs: None)
    try:
        token = signals.create("slow-req")
        with request_cancellation_scope([token]):
            with pytest.raises(pipeline_vidu_s3.DiffusionRequestAbortedError):
                pipeline.stream_avatar_stages({}, _StageGroup())
    finally:
        signals.close()

    assert buffered == [0]
    assert observed_bytes[0] == single_window_bytes
    assert stream.cancelled and stream.terminal_emitted
    for chunk_index in buffered:
        stream.release_chunk(chunk_index)
    assert stream.in_flight_bytes == 0
    assert pipeline.backbone is pipeline.refiner is pipeline.vae is None
    assert len(stages) == 2 and all(stage.resets == 1 for stage in stages)


def test_stage_parallel_layout_derives_roles_and_rejects_invalid_splits():
    from dataclasses import FrozenInstanceError

    from vllm_omni.diffusion.models.vidu_s3.stage_parallel import (
        StageParallelLayout,
        group_rank,
        init_stage_groups,
    )

    eight = StageParallelLayout.from_world_ranks(range(8))
    assert eight.refiner_ranks == (0, 1, 2, 3)
    assert eight.backbone_ranks == (4, 5, 6, 7)
    assert (eight.world_size, eight.refiner_size, eight.backbone_size) == (8, 4, 4)
    assert (eight.output_rank, eight.source_rank, eight.transfer_ranks) == (0, 4, (0, 4))
    assert eight.is_refiner(3) and not eight.is_backbone(3)
    assert eight.is_backbone(4) and not eight.is_refiner(4)

    four = StageParallelLayout.from_world_ranks([10, 11, 12, 13])
    assert four.refiner_ranks == (10, 11) and four.backbone_ranks == (12, 13)
    assert four.transfer_ranks == (10, 12)
    assert group_rank(SimpleNamespace(rank_in_group=2, ranks=[10, 11, 12, 13])) == 12

    with pytest.raises(FrozenInstanceError):
        setattr(eight, "refiner_ranks", (0,))
    with pytest.raises(ValueError, match="at least 2 ranks"):
        StageParallelLayout.from_world_ranks([0])
    with pytest.raises(ValueError, match="Invalid stage-parallel split"):
        StageParallelLayout.from_world_ranks(range(4), refiner_size=4)
    with pytest.raises(ValueError, match="unique and disjoint"):
        StageParallelLayout(refiner_ranks=(0, 1), backbone_ranks=(1, 2))
    with pytest.raises(ValueError, match="unique and disjoint"):
        StageParallelLayout(refiner_ranks=(0, 0), backbone_ranks=(1, 2))

    stub = SimpleNamespace(avatar_transfer_group=None, stage_layout=None)
    world = SimpleNamespace(ranks=[0, 1, 2, 3])
    with pytest.raises(ValueError, match="partition the world group ranks"):
        init_stage_groups(stub, world, layout=four)
    with pytest.raises(ValueError, match="output_rank must match rank 0"):
        init_stage_groups(stub, world, layout=StageParallelLayout(refiner_ranks=(1, 0), backbone_ranks=(2, 3)))


@pytest.mark.parametrize("degree, step_execution, resident", [(4, False, True), (8, True, True), (8, False, False)])
def test_ascend_avatar_rejects_incompatible_layout(tmp_path, degree, step_execution, resident):
    config = _config_for(tmp_path, "avatar-mini", DiffusionParallelConfig(ulysses_degree=degree))
    config.model_config["keep_models_resident"] = resident
    config.step_execution = step_execution
    config.streaming_output = True
    with pytest.raises(ValueError, match="stage-parallel streaming requires avatar-mini"):
        validate_configuration(config, stage_parallel=True)


def test_ascend_avatar_rejects_cpu_offload_stage_residency(tmp_path):
    config = _config_for(tmp_path, "avatar-mini", DiffusionParallelConfig(ulysses_degree=8))
    config.model_config.update(
        stage_parallel=True,
        keep_models_resident=True,
        stage_residency="cpu_offload",
    )
    config.step_execution = False
    config.streaming_output = True
    with pytest.raises(ValueError, match="stage_residency='cpu_offload'"):
        validate_configuration(config, stage_parallel=True)


# ---------------------------------------------------------------------------
# Rank-zero conditioning
# ---------------------------------------------------------------------------


def test_missing_editing_input_is_a_client_error(tmp_path, monkeypatch):
    # An unreadable source must fail the request, not escape build_payload:
    # forward builds the payload through run_on_rank_zero, so rank 0 has to catch it.
    pipeline = ViduS3Pipeline(od_config=_config_for(tmp_path, "editing-mini"))
    monkeypatch.setattr(pipeline, "ensure_loaded", lambda: None)
    monkeypatch.setattr(pipeline_vidu_s3, "get_world_group", lambda: _Group(0, {}))
    batch = _batch(tmp_path, task="editing", extra_overrides={"video_path": str(tmp_path / "missing.mp4")})
    with pytest.raises(OmniClientError, match="missing.mp4"):
        pipeline.forward(batch)


@pytest.mark.parametrize("corrupt", [False, True])
def test_ascend_avatar_invalid_portrait_rejected_on_all_ranks(tmp_path, corrupt):
    portrait = tmp_path / "portrait.png"
    if corrupt:
        portrait.write_bytes(b"invalid image")
    batch = _batch(tmp_path, task="avatar", extra_overrides={"image_path": str(portrait)})
    shared: dict = {}
    for rank in (0, 1):
        with pytest.raises(OmniClientError, match="readable local image"):
            run_on_rank_zero(
                _Group(rank, shared),
                lambda: build_payload(batch, "avatar", stage_parallel=True),
                client_error=OmniClientError,
            )


def test_rank_zero_conditioning_runs_once():
    shared: dict = {}
    assert run_on_rank_zero(_Group(0, shared), lambda: "embeddings") == "embeddings"
    assert run_on_rank_zero(_Group(1, shared), lambda: pytest.fail("rank 1 must not encode")) == "embeddings"


def test_rank_zero_failure_reaches_the_other_ranks_as_a_client_error():
    def missing():
        raise FileNotFoundError("missing.mp4")

    shared: dict = {}
    with pytest.raises(FileNotFoundError, match="missing.mp4"):
        run_on_rank_zero(_Group(0, shared), missing, client_error=OmniClientError)
    with pytest.raises(OmniClientError, match="FileNotFoundError: missing.mp4"):
        run_on_rank_zero(_Group(1, shared), missing, client_error=OmniClientError)


def test_rank_zero_failure_without_a_client_error_is_a_runtime_error():
    def fail():
        raise ValueError("bad prompt")

    shared: dict = {}
    with pytest.raises(ValueError, match="bad prompt"):
        run_on_rank_zero(_Group(0, shared), fail)
    with pytest.raises(RuntimeError, match="ValueError: bad prompt"):
        run_on_rank_zero(_Group(1, shared), fail)


def test_rank_zero_tensor_payload_uses_tensor_broadcast_and_propagates_failure():
    class TensorGroup(_Group):
        def broadcast_object(self, obj, src=0):
            pytest.fail("Conditioning tensors must not be sent as objects")

        def broadcast_tensor_dict(self, obj, src=0):
            return super().broadcast_object(obj, src)

    shared: dict = {}
    leader, peer = TensorGroup(0, shared), TensorGroup(1, shared)
    expected = {"embedding": torch.arange(4, dtype=torch.bfloat16), "mask": torch.ones(4, dtype=torch.long)}
    run_on_rank_zero(leader, lambda: expected, tensor_payload=True)
    received = run_on_rank_zero(peer, lambda: pytest.fail("rank 1 must not encode"), tensor_payload=True)
    torch.testing.assert_close(received, expected)

    def fail():
        raise FileNotFoundError("missing.wav")

    with pytest.raises(FileNotFoundError, match="missing.wav"):
        run_on_rank_zero(leader, fail, tensor_payload=True, client_error=OmniClientError)
    with pytest.raises(OmniClientError, match="FileNotFoundError: missing.wav"):
        run_on_rank_zero(peer, fail, tensor_payload=True, client_error=OmniClientError)


@pytest.mark.parametrize("sharded", [False, True])
@torch.inference_mode()
def test_precomputed_avatar_upscaler_matches_two_refiner_windows(tmp_path, monkeypatch, sharded):
    from safetensors.torch import save_file

    from vllm_omni.diffusion.models.vidu_s3.dense_refiner import LatentUpscaler, ViduS3DenseRefiner
    from vllm_omni.diffusion.models.vidu_s3.utils import ViduS3AvatarRefinerRequest

    (tmp_path / "config.json").write_text(
        json.dumps({"video_channels": 2, "upscaler_channels": 32, "upscaler_blocks": 1})
    )
    refiner = ViduS3DenseRefiner.__new__(ViduS3DenseRefiner)
    torch.nn.Module.__init__(refiner)
    refiner.device = torch.device("cpu")
    refiner.dtype = torch.bfloat16
    refiner.task = "avatar"
    refiner.patch_embed = torch.nn.Sequential(torch.nn.Linear(2, 1))
    refiner.a_embed = torch.nn.Sequential(torch.nn.Linear(8, 1))
    refiner.upscaler = LatentUpscaler(2, 32, 1)
    monkeypatch.setattr(refiner, "prepare_positions", lambda state, audio: None)
    monkeypatch.setattr(refiner, "forward_with_positions", lambda state, audio, positions: torch.zeros_like(state))
    tensors = {f"upscaler.{key}": value for key, value in refiner.upscaler.state_dict().items()}
    unrelated = "final_layer.weight"
    if sharded:
        save_file(tensors, tmp_path / "upscaler.safetensors")
        save_file({unrelated: torch.zeros(1)}, tmp_path / "refiner.safetensors")
        weight_map = dict.fromkeys(tensors, "upscaler.safetensors") | {unrelated: "refiner.safetensors"}
        (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    else:
        save_file(tensors | {unrelated: torch.zeros(1)}, tmp_path / "model.safetensors")
    upscaler = LatentUpscaler.from_checkpoint(tmp_path, refiner.device)
    assert not upscaler.training
    assert all(
        param.dtype == torch.float32 and param.device == refiner.device and not param.requires_grad
        for param in upscaler.parameters()
    )
    generator = torch.Generator().manual_seed(42)
    head = torch.randn(1, 2, 4, 2, 2, generator=generator)
    body = torch.randn(1, 2, 3, 2, 2, generator=generator)
    ref = torch.randn(1, 2, 1, 4, 4, generator=generator)
    audio = torch.randn(1, 8, 25, generator=generator)
    first = ViduS3AvatarRefinerRequest(head, audio, ref)
    second = ViduS3AvatarRefinerRequest(body, audio, ref, latent_start=4)

    refiner.reset()
    expected = [refiner.infer(first), refiner.infer(second)]
    refiner.reset()
    refiner.upscaler = None
    with pytest.raises(ValueError, match="requires an upscaled latent"):
        refiner.infer(first)
    with pytest.raises(ValueError, match="video_latent may be omitted only"):
        refiner.infer(replace(first, video_latent=None))
    for omit_lr in (False, True):
        refiner.reset()
        windows = [
            replace(first, video_latent=None if omit_lr else head, upscaled_latent=upscaler(head)),
            replace(
                second,
                video_latent=None if omit_lr else body,
                upscaled_latent=upscaler(torch.cat((head[:, :, -1:], body), dim=2)),
            ),
        ]
        for request, output in zip(windows, expected, strict=True):
            torch.testing.assert_close(refiner.infer(request), output, atol=0, rtol=0)
        assert refiner.previous_lr is None


# ---------------------------------------------------------------------------
# Checkpoint resolution
# ---------------------------------------------------------------------------


def test_model_root_uses_a_local_snapshot_without_downloading(tmp_path, monkeypatch):
    monkeypatch.setattr(
        pipeline_vidu_s3, "download_weights_from_hf_specific", lambda *a, **k: pytest.fail("downloaded")
    )
    assert resolve_model_root(str(tmp_path), None, "editing-mini") == tmp_path


@pytest.mark.parametrize(
    ("variant", "expected", "absent"),
    [
        ("editing-mini", {"model_index.json", "lightvae/*", "editing-mini/*", "refiner/editing/*"}, "audio_vae/*"),
        ("avatar-pro", {"avatar-pro/*", "refiner/avatar/*", "audio_vae/*"}, "editing-pro/*"),
    ],
)
def test_model_root_downloads_only_the_requested_partition(tmp_path, monkeypatch, variant, expected, absent):
    calls = []

    def download(repo, **kwargs):
        calls.append((repo, kwargs))
        return str(tmp_path / "hub" / variant)

    monkeypatch.setattr(pipeline_vidu_s3, "download_weights_from_hf_specific", download)
    assert resolve_model_root("GensPI/Vidu-S3", "abc123", variant) == tmp_path / "hub" / variant
    ((repo, kwargs),) = calls
    assert repo == "GensPI/Vidu-S3"
    assert kwargs["revision"] == "abc123" and kwargs["require_all"]
    patterns = set(kwargs["allow_patterns"])
    # A request must not pull the other task's partitions or the other variant.
    assert expected <= patterns, patterns
    assert absent not in patterns
    assert not any(p.startswith("transformer/") for p in patterns)


def test_pipeline_builds_from_a_hub_repository(tmp_path, monkeypatch):
    # Omni(model="GensPI/Vidu-S3") must work like every other native pipeline,
    # so construction resolves the snapshot before reading model_index.json.
    config = _config_for(tmp_path, "editing-mini")
    snapshot = Path(config.model).resolve()

    def download(repo, **kwargs):
        assert repo == "GensPI/Vidu-S3"
        return str(snapshot)

    monkeypatch.setattr(pipeline_vidu_s3, "download_weights_from_hf_specific", download)
    config.model = "GensPI/Vidu-S3"
    pipeline = ViduS3Pipeline(od_config=config)
    assert pipeline.model_root == snapshot
    assert pipeline.checkpoint.backbone == snapshot / "editing-mini" / "backbone" / "quantized"


def test_invalid_model_variant_fails_before_hub_download(tmp_path, monkeypatch):
    config = _config_for(tmp_path, "editing-mini")
    config.model = "GensPI/Vidu-S3"
    config.model_config["model_variant"] = "editing-unknown"
    monkeypatch.setattr(
        pipeline_vidu_s3,
        "download_weights_from_hf_specific",
        lambda *args, **kwargs: pytest.fail("downloaded before validating model_variant"),
    )
    with pytest.raises(ValueError, match="model_variant must be one of"):
        ViduS3Pipeline(od_config=config)


def test_wan_vae_falls_back_to_the_upstream_repository(tmp_path, monkeypatch):
    pipeline = ViduS3Pipeline(od_config=_config_for(tmp_path, "editing-mini"))
    downloaded = tmp_path / "hub" / "wan"
    downloaded.mkdir(parents=True)
    (downloaded / "Wan2.2_VAE.pth").write_bytes(b"vae")
    calls = []

    def download(repo, **kwargs):
        calls.append((repo, kwargs))
        return str(downloaded)

    monkeypatch.setattr(pipeline_vidu_s3, "download_weights_from_hf_specific", download)
    assert pipeline.wan_vae_path() == downloaded / "Wan2.2_VAE.pth"
    assert calls[0][0] == "Wan-AI/Wan2.2-TI2V-5B"
    assert calls[0][1]["allow_patterns"] == ["Wan2.2_VAE.pth"]
    assert "revision" not in calls[0][1]


def test_wan_vae_prefers_the_snapshot_copy(tmp_path, monkeypatch):
    config = _config_for(tmp_path, "editing-mini")
    local = Path(config.model) / "local" / "video_vae" / "Wan2.2_VAE.pth"
    local.parent.mkdir(parents=True)
    local.write_bytes(b"vae")
    pipeline = ViduS3Pipeline(od_config=config)
    monkeypatch.setattr(
        pipeline_vidu_s3, "download_weights_from_hf_specific", lambda *a, **k: pytest.fail("downloaded")
    )
    assert pipeline.wan_vae_path() == local


def test_text_encoder_prefers_the_snapshot_copy(tmp_path, monkeypatch):
    local = tmp_path / "local" / "text_encoder"
    local.mkdir(parents=True)
    monkeypatch.setattr(
        pipeline_vidu_s3, "download_weights_from_hf_specific", lambda *a, **k: pytest.fail("downloaded")
    )
    assert text_encoder_path(tmp_path) == str(local)


def test_text_encoder_falls_back_to_the_hugging_face_snapshot(tmp_path, monkeypatch):
    calls = []

    def download(repo, **kwargs):
        calls.append((repo, kwargs))
        return str(tmp_path / "hub" / "snapshot")

    monkeypatch.setattr(pipeline_vidu_s3, "download_weights_from_hf_specific", download)
    assert text_encoder_path(tmp_path) == str(tmp_path / "hub" / "snapshot")
    ((repo, kwargs),) = calls
    assert repo == "google/t5gemma-9b-9b-prefixlm-it"
    assert "*.safetensors" in kwargs["allow_patterns"] and kwargs["require_all"]


# ---------------------------------------------------------------------------
# Encoding stage media shapes
# ---------------------------------------------------------------------------


def test_editing_encodes_media_at_backbone_area(tmp_path, monkeypatch):
    """Editing hands the VAE one video window and one image per reference.

    Each covers the backbone area at its own aspect ratio; the refiner's
    doubled canvas belongs to Avatar's HR portrait only.
    """
    pipeline = ViduS3Pipeline(od_config=_config_for(tmp_path, "editing-mini"))
    pipeline.device = torch.device("cpu")
    monkeypatch.setattr(pipeline_vidu_s3, "encode_prompts", lambda *args: (None, None))
    encoded: dict[str, list[tuple[int, ...]]] = {"source": [], "reference": []}

    class _VAE:
        def encode(self, pixels, image=False):
            encoded["reference" if image else "source"].append(tuple(pixels.shape))
            if image:
                assert pixels.eq(1).all()
            return torch.zeros(1, 4, 1, 2, 2)

    monkeypatch.setattr(pipeline, "load_vae", _VAE)
    monkeypatch.setattr(pipeline, "load_backbone", lambda: None)
    monkeypatch.setattr(pipeline, "run_backbone", lambda **kwargs: [])
    monkeypatch.setattr(
        pipeline,
        "refine_and_decode",
        lambda **kwargs: kwargs["encoder"].push(np.zeros((1, 64, 64, 3), dtype=np.uint8)),
    )

    portrait = tmp_path / "portrait.png"
    Image.new("RGBA", (480, 640), (0, 0, 0, 0)).save(portrait)
    batch = _batch(
        tmp_path,
        task="editing",
        extra_overrides={"reference_image_paths": [str(portrait)], "backbone_resolution": "384"},
    )
    pipeline.run(build_payload(batch, "editing", cache=pipeline.conditioning), _Group(0, {}))

    assert encoded["source"] == [(1, 3, 9, 288, 512)]
    assert encoded["reference"] == [(1, 3, 1, 432, 320)]

    pipeline.run(build_payload(batch, "editing", cache=pipeline.conditioning), _Group(0, {}))
    assert len(encoded["source"]) == 1 and len(encoded["reference"]) == 1

    probes = []
    probe = pipeline_vidu_s3.probe_editing_source

    def counted_probe(*args):
        probes.append(args)
        return probe(*args)

    monkeypatch.setattr(pipeline_vidu_s3, "probe_editing_source", counted_probe)
    build_payload(batch, "editing", cache=pipeline.conditioning)
    assert probes == []


def test_a_repeated_avatar_request_encodes_its_prompt_portrait_and_soundtrack_once(tmp_path, monkeypatch):
    pipeline = ViduS3Pipeline(od_config=_config_for(tmp_path, "avatar-mini"))
    pipeline.device = torch.device("cpu")
    encoded = {"text": 0, "audio": 0, "portrait": 0}

    def count(kind: str, result):
        def encode(*args, **kwargs):
            encoded[kind] += 1
            return result

        return encode

    monkeypatch.setattr(pipeline_vidu_s3, "encode_portrait", count("portrait", (None, None)))
    monkeypatch.setattr(pipeline_vidu_s3, "encode_prompts", count("text", (None, None)))
    monkeypatch.setattr(pipeline_vidu_s3, "build_avatar_audio", count("audio", torch.zeros(1, 128, 25)))
    monkeypatch.setattr(pipeline, "load_vae", object)
    monkeypatch.setattr(pipeline, "load_backbone", lambda: None)
    monkeypatch.setattr(pipeline, "run_backbone", lambda **kwargs: [])
    monkeypatch.setattr(pipeline, "refine_to_mp4", lambda **kwargs: b"mp4")

    speech = tmp_path / "speech.wav"
    with wave.open(str(speech), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(48_000)
        file.writeframes(bytes(2 * 72_000))
    batch = _batch(tmp_path, task="avatar", extra_overrides={"audio_path": str(speech)})
    for _ in range(2):
        pipeline.run(build_payload(batch, "avatar", cache=pipeline.conditioning), _Group(0, {}))
    assert encoded == {"text": 1, "audio": 1, "portrait": 1}


@dataclass(frozen=True)
class _DeviceDouble:
    type: str
    index: int | None = None


@dataclass(frozen=True)
class _TensorDouble:
    device: _DeviceDouble
    is_cuda: bool = False


def test_gpu_device_and_collective_helpers_support_cuda_and_musa(monkeypatch):
    from vllm_omni.diffusion.models.vidu_s3.utils import (
        is_gpu_collective_backend,
        is_gpu_device,
        is_gpu_tensor,
        resolve_gpu_device,
    )

    assert is_gpu_device(_DeviceDouble("cuda"))
    assert is_gpu_device(_DeviceDouble("musa"))
    assert not is_gpu_device(torch.device("cpu"))
    assert is_gpu_tensor(_TensorDouble(_DeviceDouble("musa", 0)))
    assert not is_gpu_tensor(torch.zeros(2, 2, device="cpu"))

    assert is_gpu_collective_backend("nccl")
    assert is_gpu_collective_backend("mccl")
    assert not is_gpu_collective_backend("gloo")

    class _FakeMusaPlatform:
        @staticmethod
        def get_torch_device(index: int | None = None) -> _DeviceDouble:
            return _DeviceDouble("musa", index)

    monkeypatch.setattr("vllm_omni.diffusion.models.vidu_s3.utils.current_omni_platform", _FakeMusaPlatform())
    assert resolve_gpu_device(2) == _DeviceDouble("musa", 2)
    assert resolve_gpu_device(None) == _DeviceDouble("musa")
    assert resolve_gpu_device(None, default="cpu") == torch.device("cpu")
    assert resolve_gpu_device(torch.device("cuda", 1)) == torch.device("cuda", 1)


def test_rope_accepts_musa_device_and_rejects_cpu():
    from vllm_omni.diffusion.models.vidu_s3.kernels.rope import temporal_rotary, video_rotary
    from vllm_omni.diffusion.models.vidu_s3.utils import is_gpu_device

    with pytest.raises(ValueError, match="GPU device"):
        video_rotary([(1, 2, 2)], 0, 64, torch.device("cpu"), mode="exp2")
    with pytest.raises(ValueError, match="GPU device"):
        temporal_rotary(0, 4, 16, torch.device("cpu"), mode="exp2")
    assert is_gpu_device(_DeviceDouble("musa", 0))


@pytest.mark.parametrize(
    ("is_cuda", "capability", "m", "n", "group_size", "expected", "expected_musa"),
    [
        (True, (8, 0), 8192, 4096, 64, (128, 128, 64, 8, 2), (128, 256, 32, 16, 1)),
        (True, (8, 9), 64, 4096, 64, (16, 64, 64, 4, 3), (16, 128, 64, 4, 1)),
        (True, (8, 9), 511, 4096, 64, (64, 128, 64, 4, 3), (16, 128, 64, 4, 1)),
        (True, (8, 9), 512, 4096, 64, (64, 128, 64, 4, 3), (128, 256, 32, 16, 1)),
        (True, (8, 9), 1728, 4095, 64, (64, 128, 64, 4, 3), (64, 256, 32, 8, 1)),
        (True, (8, 9), 1728, 12288, 64, (64, 128, 64, 4, 3), (128, 256, 32, 16, 1)),
        (True, (8, 9), 4096, 512, 64, (128, 64, 64, 4, 3), (128, 256, 32, 16, 1)),
        (True, (8, 9), 2048, 4096, 64, (64, 128, 64, 4, 3), (128, 256, 32, 16, 1)),
        (True, (8, 9), 8192, 4096, 64, (128, 64, 64, 4, 3), (128, 256, 32, 16, 1)),
        (True, (8, 9), 2048, 21760, 128, (128, 64, 128, 4, 3), (128, 256, 32, 16, 1)),
        (True, (8, 9), 2048, 4096, 32, (64, 128, 32, 4, 2), (128, 256, 32, 16, 1)),
        (True, (9, 0), 64, 4096, 64, (16, 64, 64, 4, 3), (16, 128, 64, 4, 1)),
        (True, (9, 0), 1728, 12288, 64, (64, 128, 64, 4, 3), (128, 256, 32, 16, 1)),
        (True, (9, 0), 8192, 4096, 64, (64, 128, 64, 4, 3), (128, 256, 32, 16, 1)),
        (False, (9, 4), 8192, 4096, 64, (128, 128, 64, 8, 2), (128, 256, 32, 16, 1)),
        (False, (9, 4), 9216, 21760, 64, (128, 128, 64, 8, 2), (128, 256, 32, 16, 1)),
    ],
)
def test_int8_tile_follows_the_product_size_and_the_card(
    monkeypatch, is_cuda, capability, m, n, group_size, expected, expected_musa
):
    from vllm_omni.diffusion.models.vidu_s3 import utils as vidu_utils
    from vllm_omni.diffusion.models.vidu_s3.kernels import gemm

    monkeypatch.setattr(
        vidu_utils,
        "current_omni_platform",
        SimpleNamespace(is_cuda=lambda: is_cuda, get_device_capability=lambda device_id=0: capability),
    )
    assert gemm._int8_tile(m, n, group_size, _DeviceDouble("cuda", 0)) == expected
    assert gemm._int8_tile(m, n, group_size, _DeviceDouble("musa", 0)) == expected_musa


def test_vidu_int8_tile_keeps_small_groups_on_musa_fallback():
    from vllm_omni.diffusion.models.vidu_s3.kernels import gemm

    assert gemm._int8_tile(1728, 4096, 16, _DeviceDouble("musa", 0)) == (16, 128, 64, 4, 1)


def test_editing_probe_and_load_video_fallback_to_pyav_without_ffmpeg(tmp_path, monkeypatch):
    pytest.importorskip("av")
    from vllm_omni.diffusion.models.vidu_s3 import conditioning
    from vllm_omni.diffusion.models.vidu_s3.conditioning import load_video, probe_editing_source
    from vllm_omni.diffusion.utils.media_utils import mux_video_audio_bytes

    monkeypatch.setattr(conditioning, "VIDEO_BATCH", 4)

    video_path = tmp_path / "synthetic_24fps.mp4"
    raw_frames = np.zeros((10, 360, 640, 3), dtype=np.uint8)
    for idx in range(10):
        raw_frames[idx, :, :, 0] = idx * 20
        raw_frames[idx, :, :, 1] = 100
    video_path.write_bytes(mux_video_audio_bytes(raw_frames, None, fps=24.0))

    has_ffmpeg = shutil.which("ffmpeg") is not None
    if has_ffmpeg:
        ref_w, ref_h, ref_n = probe_editing_source(video_path, None)
        ref_tensor = load_video(video_path, (320, 180), ref_n, (ref_w, ref_h))

    real_which = shutil.which
    monkeypatch.setattr(shutil, "which", lambda cmd: None if cmd == "ffmpeg" else real_which(cmd))

    av_w, av_h, av_n = probe_editing_source(video_path, None)
    av_tensor = load_video(video_path, (320, 180), av_n, (av_w, av_h))

    assert (av_w, av_h, av_n) == (640, 360, 10)
    assert av_tensor.shape == (1, 3, 10, 180, 320)
    if has_ffmpeg:
        assert (ref_w, ref_h, ref_n) == (640, 360, 10)
        assert torch.allclose(av_tensor, ref_tensor, atol=2e-2)

    corrupt_path = tmp_path / "corrupt.mp4"
    corrupt_path.write_bytes(b"not-a-valid-mp4")
    with pytest.raises(OSError, match="Could not open Editing source video"):
        probe_editing_source(corrupt_path, None)

    audio_only = tmp_path / "audio_only.wav"
    with wave.open(str(audio_only), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(48_000)
        wf.writeframes(b"\x00\x00" * 4800)
    with pytest.raises(OSError, match="no video stream"):
        probe_editing_source(audio_only, None)


def test_t5_gemma_attention_cpu_falls_back_to_forward_native(monkeypatch):
    from vllm_omni.diffusion.models.t5_encoder import t5_gemma_encoder

    called = {"native": 0, "oot": 0}

    class _FakeRotary(torch.nn.Module):
        def forward_native(self, positions, q, k):
            called["native"] += 1
            return q, k

        def forward(self, positions, q, k):
            called["oot"] += 1
            raise NotImplementedError("PrivateUse1 rotary custom op does not accept CPU tensors")

    monkeypatch.setattr(t5_gemma_encoder, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(t5_gemma_encoder, "get_rope", lambda *args, **kwargs: _FakeRotary())

    class _PlainQKV(torch.nn.Module):
        def __init__(self, hidden_size, head_size, total_num_heads, total_num_kv_heads, bias=False):
            super().__init__()
            out = (total_num_heads + 2 * total_num_kv_heads) * head_size
            self.proj = torch.nn.Linear(hidden_size, out, bias=bias)

        def forward(self, x):
            return self.proj(x), None

    class _PlainRow(torch.nn.Module):
        def __init__(self, input_size, output_size, bias=False, input_is_parallel=True):
            del input_is_parallel
            super().__init__()
            self.proj = torch.nn.Linear(input_size, output_size, bias=bias)

        def forward(self, x):
            return self.proj(x), None

    monkeypatch.setattr(t5_gemma_encoder, "QKVParallelLinear", _PlainQKV)
    monkeypatch.setattr(t5_gemma_encoder, "RowParallelLinear", _PlainRow)

    attn = t5_gemma_encoder.T5GemmaAttention(
        hidden_size=32,
        num_heads=2,
        num_kv_heads=1,
        head_dim=16,
        max_position_embeddings=64,
        rope_theta=10000.0,
    )
    x = torch.randn(1, 5, 32)
    pos = torch.arange(5).unsqueeze(0)
    out = attn(pos, x)
    assert out.shape == (1, 5, 32)
    assert called == {"native": 1, "oot": 0}


def test_validate_export_accepts_gemm_backend_metadata(tmp_path):
    from vllm_omni.diffusion.models.vidu_s3.weights import validate_export

    directory = tmp_path / "editing-mini" / "backbone" / "quantized"
    directory.mkdir(parents=True)
    (directory / "model.safetensors").write_bytes(b"weights")
    (directory / "config.json").write_text('{"task": "editing", "gemm_backend": "int8"}')
    (directory / "export_manifest.json").write_text(
        '{"task": "editing", "kind": "mini", "gemm_backend": "int8", "shards": ["model.safetensors"]}'
    )
    validate_export(directory, "editing", "mini")

    (directory / "config.json").write_text('{"task": "editing", "gemm_backend": "w4a8"}')
    with pytest.raises(ValueError, match="expected editing mini int8 weights"):
        validate_export(directory, "editing", "mini")


@pytest.mark.parametrize(
    ("variant", "parallel", "resident"),
    [
        ("avatar-mini", None, None),
        ("avatar-pro", DiffusionParallelConfig(tensor_parallel_size=4), False),
    ],
)
def test_residency_default_follows_the_variant(tmp_path, variant, parallel, resident):
    pipeline = ViduS3Pipeline(od_config=_config_for(tmp_path, variant, parallel))
    assert pipeline.keep_models_resident is resident


def test_pipeline_rejects_a_non_boolean_residency_option(od_config):
    od_config.model_config["keep_models_resident"] = "yes"
    with pytest.raises(ValueError, match="keep_models_resident must be a boolean"):
        ViduS3Pipeline(od_config=od_config)


class _Stage:
    def __init__(self) -> None:
        self.resets = 0

    def reset(self) -> None:
        self.resets += 1

    reset_causal_state = reset


def _pipeline_with_stage_doubles(od_config, monkeypatch, *, resident: bool, by_default: bool = False):
    od_config.model_config["keep_models_resident"] = resident
    pipeline = ViduS3Pipeline(od_config=od_config)
    pipeline.resident_by_default = by_default
    built: list[_Stage] = []

    def load() -> _Stage:
        built.append(_Stage())
        return built[-1]

    for loader in ("load_vae", "load_backbone", "load_refiner"):
        monkeypatch.setattr(pipeline, loader, load)
    return pipeline, built


@pytest.mark.parametrize(("name", "other"), [("vae", "backbone"), ("backbone", "refiner"), ("refiner", "vae")])
def test_a_resident_stage_model_is_built_once_and_reset_for_each_use(od_config, monkeypatch, name, other):
    pipeline, built = _pipeline_with_stage_doubles(od_config, monkeypatch, resident=True)
    first = pipeline.stage_model(name)
    assert pipeline.stage_model(name) is first
    assert pipeline.stage_model(other) is not first
    assert len(built) == 2
    assert first.resets == 1


def test_stage_models_are_rebuilt_without_residency(od_config, monkeypatch):
    pipeline, built = _pipeline_with_stage_doubles(od_config, monkeypatch, resident=False)
    assert pipeline.stage_model("backbone") is not pipeline.stage_model("backbone")
    assert len(built) == 2
    assert pipeline.resident_models == {}


@pytest.mark.parametrize(
    ("error", "by_default", "resident_after"),
    [
        (torch.OutOfMemoryError("CUDA out of memory"), True, False),
        (RuntimeError("cuDNN error: out of memory"), True, False),
        (torch.OutOfMemoryError("CUDA out of memory"), False, True),
        (ValueError("bad window"), True, True),
    ],
)
def test_a_failed_request_drops_resident_models_and_out_of_memory_ends_default_residency(
    od_config, monkeypatch, error, by_default, resident_after
):
    pipeline, _ = _pipeline_with_stage_doubles(od_config, monkeypatch, resident=True, by_default=by_default)
    pipeline.stage_model("backbone")

    def fail(payload, group):
        pipeline.stage_model("refiner")
        raise error

    monkeypatch.setattr(pipeline, "ensure_loaded", lambda: None)
    monkeypatch.setattr(pipeline, "run", fail)
    monkeypatch.setattr(pipeline_vidu_s3, "get_world_group", lambda: None)
    monkeypatch.setattr(pipeline_vidu_s3, "run_on_rank_zero", lambda group, compute, client_error: {})
    with pytest.raises(RuntimeError, match="Vidu S3 inference failed"):
        pipeline.forward(SimpleNamespace(is_dummy_run=lambda: False))
    assert pipeline.resident_models == {}
    assert pipeline.keep_models_resident is resident_after


@pytest.mark.parametrize(
    ("error", "kept"),
    [(ValueError("Editing accepts one static prompt segment"), True), (torch.OutOfMemoryError("out of memory"), False)],
)
def test_a_failure_before_any_stage_keeps_resident_models_unless_memory_ran_out(od_config, monkeypatch, error, kept):
    pipeline, _ = _pipeline_with_stage_doubles(od_config, monkeypatch, resident=True, by_default=True)
    backbone = pipeline.stage_model("backbone")

    def reject(payload, group):
        raise error

    monkeypatch.setattr(pipeline, "ensure_loaded", lambda: None)
    monkeypatch.setattr(pipeline, "run", reject)
    monkeypatch.setattr(pipeline_vidu_s3, "get_world_group", lambda: None)
    monkeypatch.setattr(pipeline_vidu_s3, "run_on_rank_zero", lambda group, compute, client_error: {})
    with pytest.raises(RuntimeError, match="Vidu S3 inference failed"):
        pipeline.forward(SimpleNamespace(is_dummy_run=lambda: False))
    assert pipeline.resident_models == ({"backbone": backbone} if kept else {})
    assert pipeline.keep_models_resident is kept


def test_stage_model_syncs_single_rank_oom_across_ranks(od_config, tmp_path, monkeypatch):
    from vllm_omni.diffusion.distributed import utils as dist_utils

    pipeline, _ = _pipeline_with_stage_doubles(od_config, monkeypatch, resident=True, by_default=True)
    pipeline.stage_model("backbone")
    batch = _batch(tmp_path, task="avatar")
    group = SimpleNamespace(world_size=2, cpu_group=object())
    seen_statuses: list[int] = []

    def _fake_all_reduce(tensor, op, group):
        seen_statuses.append(int(tensor.item()))
        tensor.fill_(1)

    monkeypatch.setattr(dist_utils.dist, "all_reduce", _fake_all_reduce)
    monkeypatch.setattr(pipeline, "ensure_loaded", lambda: None)
    monkeypatch.setattr(pipeline_vidu_s3, "get_world_group", lambda: group)
    monkeypatch.setattr(pipeline_vidu_s3, "run_on_rank_zero", lambda g, compute, client_error: {})

    monkeypatch.setattr(pipeline, "run", lambda payload, g: pipeline.stage_model("refiner", group=g))
    with pytest.raises(RuntimeError, match="another rank ran out of memory"):
        pipeline.forward(batch)
    assert seen_statuses == [0]
    assert pipeline.resident_models == {}
    assert pipeline.keep_models_resident is False

    seen_statuses.clear()
    pipeline.keep_models_resident = True
    monkeypatch.setattr(pipeline, "load_refiner", lambda: (_ for _ in ()).throw(RuntimeError("NPU out of memory")))
    with pytest.raises(RuntimeError, match="NPU out of memory"):
        pipeline.forward(batch)
    assert seen_statuses == [1]
    assert pipeline.resident_models == {}
    assert pipeline.keep_models_resident is False


class _StageGroup:
    """Rank 0 of the eight-rank Ascend stage-parallel world group.

    ``world_size`` is 1 so rank-zero conditioning runs its callback in place.
    """

    world_size = 1
    ranks = list(range(8))
    cpu_group = None
    rank_in_group = rank = 0


@pytest.mark.parametrize(
    ("prompt", "message"),
    [("[not json", "not valid timeline JSON"), ("A test prompt.", "Invalid Vidu S3 driving audio")],
)
def test_ascend_stream_rejects_a_request_before_staging_and_keeps_resident_models(
    tmp_path, od_config, monkeypatch, prompt, message
):
    pipeline, built = _pipeline_with_stage_doubles(od_config, monkeypatch, resident=True)
    pipeline.ascend_avatar_stage_parallel = True
    pipeline.avatar_transfer_group = object()
    group = _StageGroup()
    monkeypatch.setattr(pipeline, "ensure_loaded", lambda: None)
    monkeypatch.setattr(pipeline_vidu_s3, "get_world_group", lambda: group)
    monkeypatch.setattr(pipeline_vidu_s3, "encode_prompts", lambda *args: ([torch.zeros(4)], [torch.ones(4)]))
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda tensor, op=None, group=None: None)

    resident = {name: pipeline.stage_model(name) for name in ("vae", "backbone", "refiner")}
    batch = _batch(tmp_path, task="avatar", prompt=prompt, size=(256, 256))
    batch.sampling_params.streaming_max_output_bytes = 256 * 1024**2
    payload = build_payload(batch, "avatar", cache=pipeline.conditioning, stage_parallel=True)

    pipeline.stage_reached = False
    with pytest.raises(OmniClientError, match=message):
        pipeline.stream_avatar_stages(payload, group)
    assert not pipeline.stage_reached
    assert pipeline.backbone is None and pipeline.refiner is None

    with pytest.raises(OmniClientError, match=message):
        pipeline.forward(batch)
    assert pipeline.resident_models == resident
    assert len(built) == 3

    assert all(pipeline.stage_model(name) is model for name, model in resident.items())
    assert len(built) == 3


@pytest.mark.parametrize("cancel", [False, True])
def test_ascend_stream_two_windows_and_cleanup(od_config, monkeypatch, cancel):
    pipeline, stages = _pipeline_with_stage_doubles(od_config, monkeypatch, resident=True)
    pipeline.device = torch.device("cpu")
    pipeline.avatar_transfer_group = object()
    pipeline.avatar_refiner_group = object()
    samples = pipeline_vidu_s3.SAMPLES_PER_FRAME
    track = torch.arange(2 * 25 * samples, dtype=torch.float32).reshape(2, -1)
    rollout = SimpleNamespace(num_frames=25, emitted_frames=0, cond=torch.zeros(1, 2, 1, 2, 2), soundtrack=track)
    chunks: list[pipeline_vidu_s3.DiffusionOutput] = []

    def refine(state, latent, index, *, last, upscaled_latent, transport_guard=False):
        assert transport_guard is True
        assert latent is None
        assert upscaled_latent.shape == (1, 2, 4, 4, 4)
        assert last == (index == 1)
        count = 12 if index else 13
        state.emitted_frames += count
        return torch.zeros(1, 3, count, 4, 4)

    def check_cancel():
        if cancel and chunks:
            raise pipeline_vidu_s3.DiffusionRequestAbortedError("cancelled")

    reduces: list[int] = []
    recv_sizes: list[int] = []

    def fake_recv(tensor, **kwargs):
        recv_sizes.append(tensor.numel())
        tensor.zero_()

    monkeypatch.setattr(pipeline, "_prepare_rollout", lambda payload, group: rollout)
    monkeypatch.setattr(pipeline, "_refine_window", refine)
    monkeypatch.setattr(pipeline_vidu_s3, "get_emit_chunk", lambda: chunks.append)
    monkeypatch.setattr(pipeline_vidu_s3, "check_request_cancellation", check_cancel)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda tensor, *a, **kw: reduces.append(int(tensor.item())))
    monkeypatch.setattr(torch.distributed, "recv", fake_recv)
    monkeypatch.setattr(torch.distributed, "broadcast", lambda *args, **kwargs: None)
    if cancel:
        with pytest.raises(pipeline_vidu_s3.DiffusionRequestAbortedError, match="cancelled"):
            pipeline.stream_avatar_stages({}, _StageGroup())
    else:
        terminal = pipeline.stream_avatar_stages({}, _StageGroup())
        assert terminal.finished and terminal.chunk_index == 1 and terminal.total_chunks == 2

    assert recv_sizes == [128, 128]
    assert len(reduces) == (4 if cancel else 5)

    counts = [13] if cancel else [13, 12]
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(counts)))
    assert all(not chunk.finished and chunk.total_chunks == 2 for chunk in chunks)
    assert [len(chunk.output[0]) for chunk in chunks] == counts
    for chunk in chunks:
        rgb = chunk.output[0]
        assert isinstance(rgb, torch.Tensor) and rgb.dtype == torch.uint8 and rgb.is_contiguous()
        assert torch.all(rgb == 128)
    assert [len(chunk.output[1]) for chunk in chunks] == [count * samples for count in counts]
    audio = torch.cat([chunk.output[1] for chunk in chunks])
    torch.testing.assert_close(audio, track[:, : sum(counts) * samples].T)
    assert pipeline.backbone is pipeline.refiner is pipeline.vae is None
    assert len(stages) == 2 and all(stage.resets == 1 for stage in stages)


def _run_ascend_avatar_ranks(rank, init_method):
    from datetime import timedelta

    import torch.distributed as dist

    from vllm_omni.diffusion.cancellation import RequestCancellationRegistry, request_cancellation_scope
    from vllm_omni.diffusion.data import DiffusionRequestAbortedError
    from vllm_omni.diffusion.distributed import parallel_state
    from vllm_omni.platforms import current_omni_platform

    torch.set_num_threads(1)
    timeout = timedelta(seconds=60)
    dist.init_process_group("gloo", init_method=init_method, world_size=4, rank=rank, timeout=timeout)
    signals = RequestCancellationRegistry()
    try:
        group = pipeline_vidu_s3.GroupCoordinator.__new__(pipeline_vidu_s3.GroupCoordinator)
        group.rank = group.rank_in_group = rank
        group.ranks = list(range(4))
        group.world_size = 4
        group.cpu_group = group.device_group = dist.group.WORLD
        group.shm_broadcaster = None
        pipe = ViduS3Pipeline.__new__(ViduS3Pipeline)
        torch.nn.Module.__init__(pipe)
        pipe.ascend_avatar_stage_parallel = True
        pipe.device = torch.device("cpu")
        pipe.task = "avatar"
        pipe.avatar_transfer_group = None
        pipe.stage_layout = None
        pipe.vae = pipe.refiner = pipe.backbone = None
        pipe.keep_models_resident = True
        pipe.conditioning = pipeline_vidu_s3.ConditioningCache(0)
        pipe.resident_models = {}
        new_group = dist.new_group
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(dist, "new_group", lambda ranks, backend: new_group(ranks, backend="gloo", timeout=timeout))
            patch.setattr(parallel_state, "get_world_group", lambda: group)
            patch.setattr(current_omni_platform, "synchronize", lambda: None)
            pipe._init_avatar_groups(group)
            transfer = pipe.avatar_transfer_group
            pipe._init_avatar_groups(group)
            assert pipe.avatar_transfer_group is transfer
            low = torch.arange(6, dtype=torch.float32).view(1, 1, 1, 1, 6).expand(1, 3, 1, 2, 6).contiguous()

            def upscale(x):
                return x.repeat_interleave(2, -1).repeat_interleave(2, -2)

            def portrait(codec, image, size, device):
                assert rank == 0
                if image == "bad":
                    raise OSError("unreadable")
                return low, upscale(low)

            def decode(x, *, first_chunk, **kwargs):
                frames = 13 if first_chunk else 12
                pixels = x[:, :, -1:].repeat_interleave(16, -2).repeat_interleave(16, -1)
                return (pixels.expand(-1, -1, frames, -1, -1).bfloat16(),)

            def load_codec():
                assert rank < 2
                codec = pipeline_vidu_s3.ViduS3VideoCodec.__new__(pipeline_vidu_s3.ViduS3VideoCodec)
                torch.nn.Module.__init__(codec)
                codec.stage_decode_group = pipe.avatar_refiner_group
                codec.vae = SimpleNamespace(_decode_temporal=decode, clear_cache=lambda: None)
                codec.causal_decode_started = False
                codec.from_latent = lambda value: value
                codec.encode = lambda frames, image: upscale(low)
                return codec

            def infer(request):
                first = request.latent_start == 0
                expected = (low + int(not first)).repeat(1, 1, 4 if first else 3, 1, 1)
                assert request.video_latent is None
                window = expected if first else torch.cat((low, expected), dim=2)
                torch.testing.assert_close(request.upscaled_latent, upscale(window))
                return request.upscaled_latent

            def denoise(rollout, index):
                assert rank >= 2 and rollout.reference is None
                return (rollout.cond + index).repeat(1, 1, 4 if index == 0 else 3, 1, 1)

            def prepare(payload, world):
                cond, reference = pipe._stage_portrait(payload, world, 96, 32)
                torch.testing.assert_close(cond, low)
                if rank < 2:
                    torch.testing.assert_close(reference, upscale(low))
                return SimpleNamespace(
                    num_frames=25,
                    cond=cond,
                    reference=reference,
                    latent_start=0,
                    emitted_frames=0,
                    output_rank=rank == 0,
                    seed=42,
                    audio_ref=torch.zeros(1, 64, 100),
                    soundtrack=torch.zeros(2, 25 * pipeline_vidu_s3.SAMPLES_PER_FRAME),
                )

            def watermark(frames):
                assert frames.dtype == torch.float32
                expected = (low + len(chunks)).repeat_interleave(32, -1).repeat_interleave(32, -2)
                torch.testing.assert_close(frames[:, :, :1], expected)
                return frames

            def emit(chunk):
                chunks.append(chunk)
                if cancel:
                    signals.cancel(["avatar"])

            patch.setattr(pipeline_vidu_s3, "encode_portrait", portrait)
            patch.setattr(pipeline_vidu_s3, "watermark_frames", watermark)
            patch.setattr(pipeline_vidu_s3, "get_emit_chunk", lambda: emit if rank == 0 else None)
            pipe.load_vae = load_codec
            pipe.load_backbone = lambda: SimpleNamespace(reset=lambda: None)
            pipe.load_refiner = lambda: SimpleNamespace(infer=infer, reset=lambda: None)
            pipe._prepare_rollout = prepare
            pipe._denoise_window = denoise
            if rank == 2:
                pipe.resident_models["upscaler"] = upscale
            if rank == 0:
                pipe.stage_model("vae")
            before = pipe.resident_models.copy()
            with pytest.raises(OmniClientError, match="portrait"):
                pipe.stream_avatar_stages({"image": "bad"}, group)
            assert pipe.resident_models == before
            names = group.broadcast_object([signals.create("avatar")] if rank == 0 else None)
            for cancel in (False, True):
                chunks: list[pipeline_vidu_s3.DiffusionOutput] = []
                with request_cancellation_scope(names):
                    if cancel:
                        with pytest.raises(DiffusionRequestAbortedError):
                            pipe.stream_avatar_stages({"image": "ok"}, group)
                    else:
                        assert pipe.stream_avatar_stages({"image": "ok"}, group).finished
                assert pipe.vae is pipe.backbone is pipe.refiner is None
                assert ("vae" in pipe.resident_models) == (rank < 2)
                if rank == 0:
                    assert [len(c.output[0]) for c in chunks] == ([13] if cancel else [13, 12])
            dist.barrier()
    finally:
        signals.close()
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="Requires Gloo")
def test_ascend_stream_two_plus_two_gloo(tmp_path):
    torch.multiprocessing.spawn(_run_ascend_avatar_ranks, args=((tmp_path / "world").as_uri(),), nprocs=4)


def _vote(
    od_config, monkeypatch, world_size, peers_fit, fits, wan_vae_path=lambda: Path("vae.pth"), device_type="cuda"
):
    pipeline = ViduS3Pipeline(od_config=od_config)
    pipeline.device = SimpleNamespace(type=device_type)
    monkeypatch.setattr(pipeline, "wan_vae_path", wan_vae_path)
    make_tensor = torch.tensor
    monkeypatch.setattr(pipeline_vidu_s3.torch, "tensor", lambda values, device=None: make_tensor(values))
    monkeypatch.setattr(pipeline_vidu_s3, "models_fit_resident", fits)
    votes = []

    def all_reduce(local, op):
        votes.append((int(local.item()), op))
        return torch.minimum(local, torch.tensor([peers_fit]))

    group = SimpleNamespace(world_size=world_size, all_reduce=all_reduce)
    return pipeline.agree_on_residency(group), votes


@pytest.mark.parametrize("device_type", ["cuda", "musa", "npu"])
@pytest.mark.parametrize(("world_size", "peers_fit", "resident"), [(1, 0, True), (4, 1, True), (4, 0, False)])
def test_residency_default_needs_room_on_every_rank(
    od_config, monkeypatch, world_size, peers_fit, resident, device_type
):
    agreed, votes = _vote(
        od_config, monkeypatch, world_size, peers_fit, lambda checkpoint, device, vae: True, device_type=device_type
    )
    assert agreed is resident
    assert votes == ([] if world_size == 1 else [(1, torch.distributed.ReduceOp.MIN)])


def _raise(error: Exception):
    def fail(*args):
        raise error

    return fail


@pytest.mark.parametrize(
    ("fits", "wan_vae_path"),
    [
        (_raise(OSError("export manifest missing")), lambda: Path("vae.pth")),
        (lambda checkpoint, device, vae: True, _raise(RuntimeError("Hub download of Wan2.2_VAE.pth failed"))),
    ],
    ids=["measurement", "hub-download"],
)
def test_a_rank_that_cannot_measure_its_room_still_votes(od_config, monkeypatch, fits, wan_vae_path):
    agreed, votes = _vote(od_config, monkeypatch, 4, 1, fits, wan_vae_path)
    assert agreed is False
    assert votes == [(0, torch.distributed.ReduceOp.MIN)]


def test_residency_default_skips_the_collective_off_accelerators(od_config, monkeypatch):
    pipeline = ViduS3Pipeline(od_config=od_config)
    pipeline.device = torch.device("cpu")

    def unexpected(*args, **kwargs):
        raise AssertionError("no collective off accelerators")

    monkeypatch.setattr(pipeline_vidu_s3, "models_fit_resident", unexpected)
    assert pipeline.agree_on_residency(SimpleNamespace(world_size=4, all_reduce=unexpected)) is False


def test_default_residency_is_agreed_on_the_first_request(od_config, monkeypatch):
    pipeline = ViduS3Pipeline(od_config=od_config)
    agreed = []

    def agree(group) -> bool:
        agreed.append(group)
        return True

    monkeypatch.setattr(pipeline, "ensure_loaded", lambda: None)
    monkeypatch.setattr(pipeline, "agree_on_residency", agree)
    monkeypatch.setattr(pipeline, "run", lambda payload, group: (b"mp4", None))
    monkeypatch.setattr(pipeline_vidu_s3, "get_world_group", lambda: "world")
    monkeypatch.setattr(pipeline_vidu_s3, "run_on_rank_zero", lambda group, compute, client_error: {})
    assert pipeline.keep_models_resident is None
    for _ in range(2):
        pipeline.forward(SimpleNamespace(is_dummy_run=lambda: False))
    assert pipeline.keep_models_resident is True
    assert agreed == ["world"]


@pytest.mark.parametrize(
    ("device", "free", "fits"),
    [
        ("cuda", 25, True),
        ("cuda", 24, False),
        ("musa", 25, True),
        ("musa", 24, False),
        ("npu", 25, True),
        ("npu", 24, False),
        ("cpu", 25, False),
    ],
)
def test_models_fit_resident_compares_free_memory_with_the_weights(tmp_path, monkeypatch, device, free, fits):
    sizes = {"backbone": 5, "refiner": 7}
    for name, size in sizes.items():
        (tmp_path / name).mkdir()
        (tmp_path / name / "model.safetensors").write_bytes(bytes(size))
        (tmp_path / name / "export_manifest.json").write_text('{"shards": ["model.safetensors"]}')
    (tmp_path / "vae.pth").write_bytes(bytes(3))
    checkpoint = SimpleNamespace(backbone=tmp_path / "backbone", refiner=tmp_path / "refiner")
    monkeypatch.setattr(pipeline_vidu_s3, "RESIDENT_WORKING_BYTES", 10)
    monkeypatch.setattr(pipeline_vidu_s3, "current_omni_platform", SimpleNamespace(get_free_memory=lambda device: free))
    assert pipeline_vidu_s3.models_fit_resident(checkpoint, SimpleNamespace(type=device), tmp_path / "vae.pth") is fits


class _RefinerDouble:
    def reset(self) -> None:
        pass

    def infer(self, request):
        return request.video_latent


class _CollectiveVAE:
    """VAE double whose calls are collectives: every rank must make each one."""

    def __init__(self, barrier: threading.Barrier) -> None:
        self.barrier = barrier

    def reset(self) -> None:
        pass

    def decode_chunk(self, latent):
        self.barrier.wait()
        return torch.zeros(1, 3, 4, 16, 16)

    def encode(self, pixels, image=False):
        self.barrier.wait()
        return torch.zeros(1, 4, 1, 2, 2)


class _EncoderDouble:
    """Records the calls the pipeline makes; the real encoder's abort after finish is a no-op."""

    def __init__(self, fail_on: int | None = None, **settings) -> None:
        self.fail_on = fail_on
        self.pushed = 0
        self.calls: list[str] = []

    def push(self, frames) -> None:
        self.calls.append("push")
        self.pushed += 1
        if self.pushed - 1 == self.fail_on:
            raise RuntimeError("encoder worker failed")

    def finish(self) -> bytes:
        self.calls.append("finish")
        return b"mp4"

    def abort(self) -> None:
        self.calls.append("abort")


def _two_ranks(tmp_path, monkeypatch, barrier):
    pipelines = []
    for rank in range(2):
        (tmp_path / str(rank)).mkdir()
        pipeline = ViduS3Pipeline(od_config=_config_for(tmp_path / str(rank), "editing-mini"))
        pipeline.device = torch.device("cpu")
        monkeypatch.setattr(pipeline, "load_refiner", _RefinerDouble)
        monkeypatch.setattr(pipeline, "load_vae", lambda: _CollectiveVAE(barrier))
        pipelines.append(pipeline)
    return pipelines


def _on_two_ranks(run):
    """Run ``run(rank)`` on two threads; return each rank's result and error."""
    results: list[object] = [None, None]
    errors: list[BaseException | None] = [None, None]

    def call(rank: int) -> None:
        try:
            results[rank] = run(rank)
        except BaseException as error:
            errors[rank] = error

    threads = [threading.Thread(target=call, args=(rank,)) for rank in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert not any(thread.is_alive() for thread in threads)
    return results, errors


def _rollout(output_rank: bool):
    return pipeline_vidu_s3._ViduS3Rollout(
        seed=0,
        num_frames=12,
        duration=0.5,
        cond=torch.zeros(1, 4, 1, 1, 1),
        prompt_embeds=[],
        prompt_masks=[],
        prompt_starts=[],
        output_rank=output_rank,
    )


def test_an_encoder_failure_on_the_output_rank_waits_for_the_last_collective(tmp_path, monkeypatch):
    barrier = threading.Barrier(2, timeout=5)
    pipelines = _two_ranks(tmp_path, monkeypatch, barrier)

    def refine(encoder):
        return lambda rank: pipelines[rank].refine_and_decode(
            windows=[torch.zeros(1, 4, 1, 2, 2) for _ in range(3)],
            rollout=_rollout(rank == 0),
            encoder=encoder if rank == 0 else None,
        )

    failing = _EncoderDouble(fail_on=0)
    _, errors = _on_two_ranks(refine(failing))
    assert str(errors[0]) == "encoder worker failed"
    assert errors[1] is None
    assert failing.pushed == 1
    assert not barrier.broken

    working = _EncoderDouble()
    assert _on_two_ranks(refine(working))[1] == [None, None]
    assert working.pushed == 3


@pytest.mark.parametrize("starts", [True, False])
def test_an_encoder_that_fails_to_start_waits_for_the_last_collective(tmp_path, monkeypatch, starts):
    barrier = threading.Barrier(2, timeout=5)
    pipelines = _two_ranks(tmp_path, monkeypatch, barrier)
    encoders: list[_EncoderDouble] = []

    def start_encoder(**settings):
        if not starts:
            raise RuntimeError("can't start new thread")
        encoders.append(_EncoderDouble(**settings))
        return encoders[-1]

    monkeypatch.setattr(pipeline_vidu_s3, "ChunkedMP4Encoder", start_encoder)
    results, errors = _on_two_ranks(
        lambda rank: pipelines[rank].refine_to_mp4(
            windows=[torch.zeros(1, 4, 1, 2, 2) for _ in range(3)],
            rollout=_rollout(rank == 0),
        )
    )
    assert not barrier.broken
    assert errors[1] is None and results[1] is None
    if starts:
        assert results[0] == b"mp4" and errors[0] is None
        assert encoders[0].calls == ["push", "push", "push", "finish", "abort"]
    else:
        assert str(errors[0]) == "can't start new thread"


def test_conditioning_cache_keeps_recent_results_per_kind():
    cache = pipeline_vidu_s3.ConditioningCache(capacity=2)
    calls: list[tuple] = []

    def build(key):
        calls.append(key)
        return "/".join(key)

    def get(*key):
        return cache.get(key[0], lambda: key[1:], lambda: build(key))

    assert get("text", "a") == "text/a"
    assert get("text", "b") == "text/b"
    assert get("audio", "a") == "audio/a"
    assert get("audio", "b") == "audio/b"
    assert get("text", "a") == "text/a"
    assert get("text", "c") == "text/c"
    assert get("text", "b") == "text/b"
    assert calls == [("text", "a"), ("text", "b"), ("audio", "a"), ("audio", "b"), ("text", "c"), ("text", "b")]


def test_conditioning_cache_of_size_zero_keeps_nothing():
    cache = pipeline_vidu_s3.ConditioningCache(capacity=0)
    calls: list[str] = []

    def key():
        calls.append("key")
        return ("a",)

    def build():
        calls.append("build")
        return "a"

    assert cache.get("text", key, build) == "a"
    assert cache.get("text", key, build) == "a"
    assert calls == ["build", "build"]
    assert cache.entries == {}


@pytest.mark.parametrize(
    ("variant", "parallel", "capacity"),
    [
        ("avatar-mini", None, 4),
        ("avatar-pro", DiffusionParallelConfig(tensor_parallel_size=4), 0),
    ],
)
def test_conditioning_cache_size_default_follows_the_variant(tmp_path, variant, parallel, capacity):
    pipeline = ViduS3Pipeline(od_config=_config_for(tmp_path, variant, parallel))
    assert pipeline.conditioning.capacity == capacity


@pytest.mark.parametrize("value", [-1, True, "4"])
def test_pipeline_rejects_an_invalid_conditioning_cache_size(od_config, value):
    od_config.model_config["conditioning_cache_size"] = value
    with pytest.raises(ValueError, match="conditioning_cache_size must be a non-negative integer"):
        ViduS3Pipeline(od_config=od_config)


def test_payload_carries_one_digest_per_media_input(tmp_path, monkeypatch):
    hashed: list[str] = []
    probed: list[tuple] = []

    def digest(media) -> str:
        name = f"{media.size}" if isinstance(media, Image.Image) else Path(media).name
        hashed.append(name)
        return f"sha-{name}"

    def probe(path, frame_limit, *, max_frames=None):
        probed.append((Path(path).name, frame_limit))
        return 640, 360, 8

    monkeypatch.setattr(pipeline_vidu_s3, "media_digest", digest)
    monkeypatch.setattr(pipeline_vidu_s3, "probe_editing_source", probe)
    cache = pipeline_vidu_s3.ConditioningCache(4)

    avatar = build_payload(_batch(tmp_path, task="avatar"), "avatar", cache=cache)
    assert avatar["digests"] == {"portrait": f"sha-{Path(avatar['image_path']).name}"}

    batch = _batch(tmp_path, task="editing")
    hashed.clear()
    editing = build_payload(batch, "editing", cache=cache)
    names = [Path(path).name for path in (editing["video_path"], *editing["reference_image_paths"])]
    assert hashed == names
    assert editing["digests"] == {"source": f"sha-{names[0]}", "references": [f"sha-{name}" for name in names[1:]]}
    assert build_payload(batch, "editing", cache=cache)["num_frames"] == 8
    assert len(probed) == 1

    hashed.clear()
    assert build_payload(batch, "editing")["digests"] == {}
    assert hashed == [] and len(probed) == 2

    inline = _batch(
        tmp_path, task="editing", prompt={"prompt": "edit", "multi_modal_data": {"image": [Image.new("RGB", (8, 6))]}}
    )
    inline.sampling_params.extra_args.pop("reference_image_paths")
    assert build_payload(inline, "editing", cache=cache)["digests"]["references"] == ["sha-(8, 6)"]


def test_an_inline_image_digest_follows_its_pixels():
    image = Image.new("RGB", (4, 2), "white")
    same = pipeline_vidu_s3.media_digest(image.copy())
    assert pipeline_vidu_s3.media_digest(image) == same
    image.putpixel((0, 0), (0, 0, 0))
    assert pipeline_vidu_s3.media_digest(image) != same
    assert pipeline_vidu_s3.media_digest(Image.new("RGB", (2, 4), "white")) != same


@pytest.mark.parametrize(
    ("device_type", "variant"), [("cuda", "avatar-mini"), ("npu", "editing-mini"), ("npu", "avatar-pro")]
)
def test_offline_mp4_uses_chunked_encoder(tmp_path, monkeypatch, device_type, variant):
    parallel = DiffusionParallelConfig(tensor_parallel_size=4) if variant.endswith("-pro") else None
    pipeline = ViduS3Pipeline(od_config=_config_for(tmp_path, variant, parallel=parallel))
    pipeline.device = _DeviceDouble(device_type, 0)
    built: list[tuple[int | None, int | None]] = []

    def _build_encoder(**settings):
        built.append((settings.get("width"), settings.get("height")))
        return _EncoderDouble()

    monkeypatch.setattr(pipeline_vidu_s3, "ChunkedMP4Encoder", _build_encoder)
    monkeypatch.setattr(pipeline, "refine_and_decode", lambda **kwargs: None)
    rollout = _rollout(True)
    rollout.cond = torch.zeros(1, 4, 1, 2, 3)
    assert pipeline.refine_to_mp4(windows=[], rollout=rollout) == b"mp4"
    assert built == [(96, 64)]


def test_vidu_s3_default_attention_backend_metadata():
    from vllm_omni.diffusion.model_metadata import get_diffusion_model_metadata

    meta = get_diffusion_model_metadata("ViduS3Pipeline")
    assert meta is not None
    assert meta.default_attention_backends == (("npu", "FLASH_ATTN"), (None, "TORCH_SDPA"))
    assert meta.default_attention_backend("npu") == "FLASH_ATTN"
    for major in (None, 8, 9, 10, 11, 12):
        assert meta.default_attention_backend(major) == "TORCH_SDPA"


def test_vidu_s3_attention_layers_use_unified_attention(tmp_path, monkeypatch):
    from vllm.platforms.interface import DeviceCapability

    from vllm_omni.diffusion.attention.layer import Attention
    from vllm_omni.diffusion.attention.selector import _cached_get_backend_cls
    from vllm_omni.diffusion.config import set_current_diffusion_config
    from vllm_omni.diffusion.models.vidu_s3.dense_backbone import DenseAttention
    from vllm_omni.diffusion.models.vidu_s3.dense_refiner import RefinerAttention
    from vllm_omni.diffusion.models.vidu_s3.moe_backbone import MoEAttention
    from vllm_omni.platforms import current_omni_platform

    monkeypatch.setattr(type(current_omni_platform), "is_cuda", classmethod(lambda cls: True))
    monkeypatch.setattr(type(current_omni_platform), "is_npu", classmethod(lambda cls: False))
    monkeypatch.setattr(
        type(current_omni_platform),
        "get_device_capability",
        classmethod(lambda cls, device_id=0: DeviceCapability(major=9, minor=0)),
    )
    _cached_get_backend_cls.cache_clear()
    od_config = OmniDiffusionConfig(
        model=str(tmp_path),
        model_class_name="ViduS3Pipeline",
    )
    try:
        with set_current_diffusion_config(od_config):
            dense = DenseAttention(64, 4, avatar=True, last=False, quantized=False, dtype=torch.float32)
            refiner = RefinerAttention(64, 4, avatar=True, quantized=False)
            moe = MoEAttention(64, 4, reference_embeddings=4, avatar=True, last=False)
    finally:
        _cached_get_backend_cls.cache_clear()

    for layer, expected_role in (
        (dense, "vidu_s3.backbone"),
        (refiner, "vidu_s3.refiner"),
        (moe, "vidu_s3.backbone"),
    ):
        assert isinstance(layer._attention, Attention)
        assert layer._attention.skip_sequence_parallel is True
        assert layer._attention.qkv_layout == "BSND"
        assert layer._attention.role == expected_role
        assert layer._attention.role_category == "self"
        assert layer._attention.attn_backend.get_name() == "SDPA"
        layer._attention.parallel_strategy = object()
        assert layer._attention._get_active_parallel_strategy() is layer._attention._no_parallel_strategy

    q = torch.randn(1, 5, 4, 16)
    k = torch.randn(1, 7, 4, 16)
    v = torch.randn(1, 7, 4, 16)
    expected = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    ).transpose(1, 2)
    assert torch.allclose(dense._attention(q, k, v), expected, atol=1e-5)
    assert torch.allclose(moe._attention(q, k, v), expected, atol=1e-5)

    q_bhtd = q.transpose(1, 2)
    k_bhtd = k.transpose(1, 2)
    v_bhtd = v.transpose(1, 2)
    expected_refiner = torch.nn.functional.scaled_dot_product_attention(q_bhtd, k_bhtd, v_bhtd).permute(2, 1, 0, 3)
    refiner_out = refiner.attend(q_bhtd, k_bhtd, v_bhtd)
    assert refiner_out.shape == expected_refiner.shape
    assert torch.allclose(refiner_out, expected_refiner, atol=1e-5)


def test_vidu_s3_npu_uses_shared_attention_and_accepts_attention_config(tmp_path, monkeypatch):
    import sys

    import vllm_omni.platforms as platforms_mod
    from vllm_omni.diffusion.attention import layer as attn_layer
    from vllm_omni.diffusion.attention.backends import abstract as attn_abstract
    from vllm_omni.diffusion.attention.backends import flash_attn as fa_mod
    from vllm_omni.diffusion.attention.backends.registry import DiffusionAttentionBackendEnum
    from vllm_omni.diffusion.attention.capabilities import ExecutionContext
    from vllm_omni.diffusion.attention.layer import Attention
    from vllm_omni.diffusion.attention.selector import _cached_get_backend_cls
    from vllm_omni.diffusion.config import set_current_diffusion_config
    from vllm_omni.diffusion.data import AttentionConfig, AttentionSpec
    from vllm_omni.diffusion.models.vidu_s3.dense_backbone import DenseAttention
    from vllm_omni.diffusion.models.vidu_s3.dense_refiner import RefinerAttention
    from vllm_omni.diffusion.models.vidu_s3.moe_backbone import MoEAttention
    from vllm_omni.platforms.interface import OmniPlatform, OmniPlatformEnum

    class _FakeNpuPlatform(OmniPlatform):
        _omni_enum = OmniPlatformEnum.NPU
        device_type = "npu"

        @classmethod
        def get_diffusion_attn_backend_cls(
            cls,
            selected_backend: str | None,
            head_size: int,
            allow_trtllm_default: bool = False,
        ) -> str:
            del head_size, allow_trtllm_default
            name = (selected_backend or "TORCH_SDPA").upper()
            return DiffusionAttentionBackendEnum[name].get_path()

    fake_platform = _FakeNpuPlatform()
    monkeypatch.setattr(platforms_mod, "current_omni_platform", fake_platform)
    monkeypatch.setattr(attn_layer, "current_omni_platform", fake_platform)
    monkeypatch.setattr(attn_abstract, "current_omni_platform", fake_platform)
    monkeypatch.setattr(fa_mod, "current_omni_platform", fake_platform)
    monkeypatch.delitem(sys.modules, "mindiesd", raising=False)
    monkeypatch.setattr(fa_mod, "_mindiesd_spec_available", lambda: False)

    _cached_get_backend_cls.cache_clear()
    od_config = OmniDiffusionConfig(model=str(tmp_path), model_class_name="ViduS3Pipeline")
    try:
        with set_current_diffusion_config(od_config):
            dense = DenseAttention(64, 4, avatar=True, last=False, quantized=False, dtype=torch.bfloat16)
            refiner = RefinerAttention(64, 4, avatar=True, quantized=False)
            moe = MoEAttention(64, 4, reference_embeddings=4, avatar=True, last=False)
    finally:
        _cached_get_backend_cls.cache_clear()

    for layer in (dense, refiner, moe):
        assert isinstance(layer._attention, Attention)
        assert layer._attention.attn_backend.get_name() == "FLASH_ATTN"
        assert layer._attention.qkv_layout == "BSND"

    fa_calls: list[dict] = []

    def _fake_fusion_attention(q, k, v, **kw):
        fa_calls.append({"shapes": (tuple(q.shape), tuple(k.shape), tuple(v.shape)), **kw})
        return (torch.ones_like(q),)

    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_fusion_attention=_fake_fusion_attention))
    q = torch.zeros(1, 2, 4, 16, dtype=torch.bfloat16)
    kv = torch.zeros(1, 5, 4, 16, dtype=torch.bfloat16)
    assert dense._attention(q, kv, kv).shape == (1, 2, 4, 16)
    assert moe._attention(q, kv, kv).shape == (1, 2, 4, 16)
    assert refiner.attend(q.transpose(1, 2), kv.transpose(1, 2), kv.transpose(1, 2)).shape == (2, 4, 1, 16)
    assert len(fa_calls) == 3
    for call in fa_calls:
        assert call["shapes"] == ((1, 2, 4, 16), (1, 5, 4, 16), (1, 5, 4, 16))
        assert call["input_layout"] == "BSND"
        assert call["atten_mask"] is None
        assert call["sparse_mode"] == 0
        assert call["scale"] == pytest.approx(16**-0.5)

    monkeypatch.setitem(sys.modules, "mindiesd", None)
    assert dense._attention(q, kv, kv).shape == (1, 2, 4, 16)
    assert len(fa_calls) == 4
    resolved = dense._attention.attention.resolve_execution_path(ExecutionContext(platform="npu"), q, kv, kv, None)
    assert resolved.kernel_variant == "torch_npu" and resolved.path == "npu_dense"
    dense._attention.attention.qkv_layout = "BNSD"
    assert dense._attention.attention._uses_native_npu_dense(q, None, {}) is False

    root = _make_model_index(tmp_path, variants=("avatar-mini",))
    monkeypatch.setattr(pipeline_vidu_s3, "current_omni_platform", fake_platform)
    pipe = ViduS3Pipeline(
        od_config=OmniDiffusionConfig(
            model=str(root),
            model_class_name="ViduS3Pipeline",
            task_type="avatar",
            dtype=torch.bfloat16,
            enforce_eager=True,
            parallel_config=DiffusionParallelConfig(tensor_parallel_size=1),
            model_config={"model_variant": "avatar-mini"},
            diffusion_attention_config=AttentionConfig(default=AttentionSpec(backend="TORCH_SDPA")),
        )
    )
    assert pipe.od_config.diffusion_attention_config is not None


def test_vidu_s3_lazy_loaders_propagate_diffusion_config(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from vllm_omni.diffusion.config import get_current_diffusion_config
    from vllm_omni.diffusion.data import AttentionConfig, AttentionSpec
    from vllm_omni.diffusion.models.vidu_s3 import dense_backbone, dense_refiner, moe_backbone
    from vllm_omni.diffusion.models.vidu_s3.pipeline_vidu_s3 import ViduS3Pipeline
    from vllm_omni.diffusion.models.vidu_s3.weights import ViduS3Checkpoint

    od_config = OmniDiffusionConfig(
        model=str(tmp_path),
        diffusion_attention_config=AttentionConfig(default=AttentionSpec(backend="TORCH_SDPA")),
    )
    pipe = object.__new__(ViduS3Pipeline)
    pipe.od_config = od_config
    pipe.variant = "mini"
    pipe.task = "avatar"
    pipe.device = torch.device("cpu")
    pipe.backbone_quant_config = None
    pipe.refiner_quant_config = None
    pipe.stage_residency = "auto"
    pipe.expert_int8_weights = False
    pipe.fp8_linear = "off"
    pipe.sm90_int8_kernel = False
    pipe.avatar_cuda_graph = False
    pipe.refiner_cuda_graph = False
    pipe.checkpoint = ViduS3Checkpoint.from_snapshot(tmp_path, "avatar-mini", backbone_precision="bf16", validate=False)

    seen: list[object] = []

    class _FakeBackbone:
        def __init__(self, *, gemm_backend, **_kwargs):
            assert gemm_backend == "bf16"
            seen.append(get_current_diffusion_config())

    class _FakeRefiner:
        def __init__(self, *, gemm_backend, **_kwargs):
            assert gemm_backend == "int8"
            seen.append(get_current_diffusion_config())

    class _FakeMoEBackbone:
        def __init__(self, **_kwargs):
            seen.append(get_current_diffusion_config())

    fake_group = SimpleNamespace(world_size=1, device_group=None)
    monkeypatch.setattr(
        "vllm_omni.diffusion.models.vidu_s3.pipeline_vidu_s3.get_sp_group",
        lambda: fake_group,
    )
    monkeypatch.setattr(
        "vllm_omni.diffusion.models.vidu_s3.pipeline_vidu_s3.get_world_group",
        lambda: fake_group,
    )
    monkeypatch.setattr(dense_backbone, "ViduS3DenseBackbone", _FakeBackbone)
    monkeypatch.setattr(dense_refiner, "ViduS3DenseRefiner", _FakeRefiner)
    monkeypatch.setattr(moe_backbone, "ViduS3MoEBackbone", _FakeMoEBackbone)

    pipe.load_backbone()
    pipe.load_refiner()
    pipe.variant = "pro"
    pipe.moe_parallel_mode = "tp"
    pipe.moe_backend = "native"
    pipe.load_backbone()
    assert seen == [od_config, od_config, od_config]


def test_cuda_graph_clone_preserves_namedtuple_and_accepts_callable():
    from vllm_omni.diffusion.cuda_graph import GraphedForward, _clone_outputs, clone_static, copy_into
    from vllm_omni.diffusion.models.vidu_s3.kernels.rope import RotaryPhases

    phases = RotaryPhases(torch.ones(4, 8), torch.zeros(4, 8), (16,))
    static = clone_static({"rope": phases})
    cloned = _clone_outputs(phases)
    assert isinstance(static["rope"], RotaryPhases)
    assert isinstance(cloned, RotaryPhases)
    assert static["rope"].widths == (16,)
    assert cloned.widths == (16,)
    assert static["rope"].cos.data_ptr() != phases.cos.data_ptr()
    assert cloned.cos.data_ptr() != phases.cos.data_ptr()

    updated = RotaryPhases(torch.full((4, 8), 2.0), torch.full((4, 8), 3.0), (16,))
    copied = copy_into(static, {"rope": updated})
    assert copied == 2
    assert torch.equal(static["rope"].cos, updated.cos)
    assert torch.equal(static["rope"].sin, updated.sin)

    graphed = GraphedForward(lambda *, x: x + 1, device=torch.device("cpu"))
    assert graphed.enabled is False


def test_avatar_attention_replicated_audio_and_static_kv_match_dynamic(tmp_path, monkeypatch):
    from vllm.platforms.interface import DeviceCapability

    from vllm_omni.diffusion.attention.selector import _cached_get_backend_cls
    from vllm_omni.diffusion.config import set_current_diffusion_config
    from vllm_omni.diffusion.data import AttentionConfig, AttentionSpec
    from vllm_omni.diffusion.models.vidu_s3.dense_backbone import KV, DenseAttention
    from vllm_omni.diffusion.models.vidu_s3.kernels.rope import RotaryPhases
    from vllm_omni.platforms import current_omni_platform

    def _cpu_apply_rotary(
        x,
        phases,
        *,
        norm_weight=None,
        apply_norm=False,
        intermediate_cast=True,
        norm_bf16_gain=False,
        add_bias=None,
        out=None,
        output_dtype=None,
        **_kwargs,
    ):
        from vllm_omni.diffusion.models.vidu_s3.kernels.rope import _apply_rms_norm_torch

        if apply_norm or norm_weight is not None:
            x = _apply_rms_norm_torch(
                x,
                x.shape[-1],
                norm_weight,
                intermediate_cast=intermediate_cast,
                norm_bf16_gain=norm_bf16_gain,
            )
        res = x.to(output_dtype or x.dtype)
        if add_bias is not None:
            res = res + add_bias.to(res.dtype)
        if out is not None:
            out.copy_(res)
            return out
        return res

    monkeypatch.setenv("DIFFUSION_ATTENTION_BACKEND", "TORCH_SDPA")
    monkeypatch.setattr(
        type(current_omni_platform),
        "get_device_capability",
        classmethod(lambda cls, device_id=0: DeviceCapability(major=9, minor=0)),
    )
    monkeypatch.setattr(
        "vllm_omni.diffusion.models.vidu_s3.dense_backbone.apply_rotary",
        _cpu_apply_rotary,
    )
    _cached_get_backend_cls.cache_clear()
    od_config = OmniDiffusionConfig(
        model=str(tmp_path),
        diffusion_attention_config=AttentionConfig(default=AttentionSpec(backend="TORCH_SDPA")),
    )
    try:
        with set_current_diffusion_config(od_config):
            attn = DenseAttention(
                64,
                4,
                avatar=True,
                last=False,
                quantized=False,
                dtype=torch.bfloat16,
                reference_embeddings=4,
            )
    finally:
        _cached_get_backend_cls.cache_clear()

    gen = torch.Generator().manual_seed(11)
    caption = torch.randn((5, 64), generator=gen, dtype=torch.bfloat16)
    audio = torch.randn((6, 64), generator=gen, dtype=torch.bfloat16)
    video = torch.randn((8, 64), generator=gen, dtype=torch.bfloat16)
    hist_kv = [
        KV(
            torch.randn((4, 4, 16), generator=gen, dtype=torch.bfloat16),
            torch.randn((4, 4, 16), generator=gen, dtype=torch.bfloat16),
        )
    ]
    audio_rope = RotaryPhases(torch.ones(6, 2), torch.zeros(6, 2), (4,))
    video_rope = RotaryPhases(torch.ones(8, 8), torch.zeros(8, 8), (4, 6, 6))
    hist_rope = RotaryPhases(torch.ones(4, 8), torch.zeros(4, 8), (4, 6, 6))

    _, ref_a, _, cond, _ = attn.prepare_conditions(caption, audio, None, [], audio_rope, None, None, None, (5,))
    dyn_out, dyn_kv = attn(video, cond, hist_kv, video_rope, hist_rope)

    total = 4 + 8 + 6 + 5
    key_buf = torch.empty((total, 4, 16), dtype=torch.bfloat16)
    val_buf = torch.empty((total, 4, 16), dtype=torch.bfloat16)
    prepared = attn.prepare_static_kv_from_raw(cond, hist_kv, hist_rope, 8, buffers=(key_buf, val_buf))
    static_out, static_kv = attn(video, None, None, video_rope, None, prepared_kv=prepared, write=True)
    static_out_nowrite, none_kv = attn(video, None, None, video_rope, None, prepared_kv=prepared, write=False)

    assert torch.allclose(static_out, dyn_out, atol=1e-2, rtol=1e-2)
    assert torch.allclose(static_out_nowrite, dyn_out, atol=1e-2, rtol=1e-2)
    assert static_kv is not None and none_kv is None
    assert torch.equal(static_kv.key, dyn_kv.key)
    assert torch.equal(static_kv.value, dyn_kv.value)
    assert ref_a.shape == audio.shape

    audio_cond_out, ak, av, _ = attn.prepare_audio_conditions(
        audio,
        cond.caption.key,
        cond.caption.value,
        torch.empty((0, 4, 16), dtype=torch.bfloat16),
        torch.empty((0, 4, 16), dtype=torch.bfloat16),
        audio_rope,
        audio_rope,
    )
    assert torch.allclose(audio_cond_out, ref_a, atol=1e-2, rtol=1e-2)
    assert torch.equal(ak, cond.audio.key)
    assert torch.equal(av, cond.audio.value)

    monkeypatch.setattr("torch.distributed.get_world_size", lambda g: 4)
    short_audio = torch.randn((2, 64), generator=gen, dtype=torch.bfloat16)
    short_audio_rope = RotaryPhases(torch.ones(2, 2), torch.zeros(2, 2), (4,))
    gathered_calls: list[torch.Size] = []

    def _fake_gather(tensor, group):
        gathered_calls.append(tensor.shape)
        return tensor.repeat(1, 4, 1)

    monkeypatch.setattr(
        "vllm_omni.diffusion.models.vidu_s3.dense_backbone.gather_heads",
        _fake_gather,
    )
    attn.cp_group = "fake_cp4"
    attn.local_heads = 1
    attn.head_start = 0
    _, short_out, _, short_cond, _ = attn.prepare_conditions(
        None,
        short_audio,
        None,
        [],
        short_audio_rope,
        None,
        None,
        None,
        (5,),
        caption_kv=KV(cond.caption.key[:, :1], cond.caption.value[:, :1]),
    )
    assert gathered_calls == [(2, 1, 16)]
    assert short_out.shape == short_audio.shape
    assert short_cond.audio.key.shape == (2, 1, 16)


def test_avatar_cuda_graph_pipeline_flags(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from vllm_omni.diffusion.models.vidu_s3 import dense_backbone

    root = _make_model_index(tmp_path, variants=("avatar-mini", "editing-mini"))
    with pytest.raises(ValueError, match="avatar_cuda_graph"):
        ViduS3Pipeline(
            od_config=OmniDiffusionConfig(
                model=str(root),
                model_class_name="ViduS3Pipeline",
                task_type="avatar",
                dtype=torch.bfloat16,
                enforce_eager=True,
                parallel_config=DiffusionParallelConfig(tensor_parallel_size=1),
                model_config={"model_variant": "avatar-mini", "avatar_cuda_graph": "yes"},
            )
        )

    with pytest.raises(ValueError, match="avatar-mini"):
        ViduS3Pipeline(
            od_config=OmniDiffusionConfig(
                model=str(root),
                model_class_name="ViduS3Pipeline",
                task_type="editing",
                dtype=torch.bfloat16,
                enforce_eager=True,
                parallel_config=DiffusionParallelConfig(tensor_parallel_size=1),
                model_config={"model_variant": "editing-mini", "avatar_cuda_graph": True},
            )
        )

    with pytest.raises(ValueError, match="cpu_offload"):
        ViduS3Pipeline(
            od_config=OmniDiffusionConfig(
                model=str(root),
                model_class_name="ViduS3Pipeline",
                task_type="avatar",
                dtype=torch.bfloat16,
                enforce_eager=True,
                parallel_config=DiffusionParallelConfig(tensor_parallel_size=1),
                model_config={
                    "model_variant": "avatar-mini",
                    "stage_residency": "cpu_offload",
                    "avatar_cuda_graph": True,
                },
            )
        )

    pipe = ViduS3Pipeline(
        od_config=OmniDiffusionConfig(
            model=str(root),
            model_class_name="ViduS3Pipeline",
            task_type="avatar",
            dtype=torch.bfloat16,
            enforce_eager=True,
            parallel_config=DiffusionParallelConfig(tensor_parallel_size=1),
            model_config={
                "model_variant": "avatar-mini",
                "stage_residency": "resident",
                "avatar_cuda_graph": True,
            },
        )
    )
    events: list[str] = []

    class _FakeBackbone:
        def __init__(self, **_kwargs):
            events.append("init")

        def enable_avatar_graph(self):
            events.append("avatar_graph")

    fake_group = SimpleNamespace(world_size=1, device_group=None)
    monkeypatch.setattr(
        "vllm_omni.diffusion.models.vidu_s3.pipeline_vidu_s3.get_sp_group",
        lambda: fake_group,
    )
    monkeypatch.setattr(dense_backbone, "ViduS3DenseBackbone", _FakeBackbone)
    pipe.load_backbone()
    assert events == ["init", "avatar_graph"]

    auto_pipe = ViduS3Pipeline(
        od_config=OmniDiffusionConfig(
            model=str(root),
            model_class_name="ViduS3Pipeline",
            task_type="avatar",
            dtype=torch.bfloat16,
            enforce_eager=True,
            step_execution=True,
            streaming_output=True,
            engine_backend=pipeline_vidu_s3.AR_ENGINE,
            parallel_config=DiffusionParallelConfig(tensor_parallel_size=1),
            model_config={
                "model_variant": "avatar-mini",
                "stage_residency": "auto",
                "avatar_cuda_graph": True,
            },
        )
    )
    monkeypatch.setattr(auto_pipe, "ensure_loaded", lambda: None)
    monkeypatch.setattr(
        "vllm_omni.diffusion.models.vidu_s3.pipeline_vidu_s3.current_omni_platform.get_device_memory",
        lambda device: (0, 32 * 1024**3),
    )
    loaded_any = []
    monkeypatch.setattr(auto_pipe, "load_vae", lambda: loaded_any.append("vae"))
    with pytest.raises(ValueError, match="cpu_offload"):
        auto_pipe.load_weights([])
    assert loaded_any == []

    monkeypatch.setattr(
        "vllm_omni.diffusion.models.vidu_s3.pipeline_vidu_s3.resolve_checkpoint",
        lambda path, sub: (
            {"num_attention_heads": 24, "hidden_size": 3072, "num_layers": 30, "caption_length": 256},
            path,
        ),
    )
    pipe_off = ViduS3Pipeline(
        od_config=OmniDiffusionConfig(
            model=str(root),
            model_class_name="ViduS3Pipeline",
            task_type="avatar",
            dtype=torch.bfloat16,
            enforce_eager=True,
            parallel_config=DiffusionParallelConfig(tensor_parallel_size=1),
            model_config={"model_variant": "avatar-mini", "avatar_cuda_graph": False},
        )
    )
    spec_off = pipe_off.ar_diffusion_kv_cache_spec()
    spec_on = pipe.ar_diffusion_kv_cache_spec()
    assert spec_on.model_owned_state_bytes_per_session > spec_off.model_owned_state_bytes_per_session
    delta = spec_on.model_owned_state_bytes_per_session - spec_off.model_owned_state_bytes_per_session
    assert delta > pipeline_vidu_s3.AVATAR_GRAPH_POOL_BYTES

    sizes = {"backbone": 5, "refiner": 7}
    res_root = tmp_path / "res_check"
    res_root.mkdir()
    for name, size in sizes.items():
        (res_root / name).mkdir()
        (res_root / name / "model.safetensors").write_bytes(bytes(size))
        (res_root / name / "export_manifest.json").write_text('{"shards": ["model.safetensors"]}')
    (res_root / "vae.pth").write_bytes(bytes(3))
    checkpoint = SimpleNamespace(backbone=res_root / "backbone", refiner=res_root / "refiner")
    monkeypatch.setattr(pipeline_vidu_s3, "RESIDENT_WORKING_BYTES", 10)
    monkeypatch.setattr(pipeline_vidu_s3, "current_omni_platform", SimpleNamespace(get_free_memory=lambda device: 30))
    assert (
        pipeline_vidu_s3.models_fit_resident(
            checkpoint, SimpleNamespace(type="cuda"), res_root / "vae.pth", extra_working_bytes=6
        )
        is False
    )
    monkeypatch.setattr(pipeline_vidu_s3, "current_omni_platform", SimpleNamespace(get_free_memory=lambda device: 31))
    assert (
        pipeline_vidu_s3.models_fit_resident(
            checkpoint, SimpleNamespace(type="cuda"), res_root / "vae.pth", extra_working_bytes=6
        )
        is True
    )


def test_refiner_attention_replicated_audio_matches_single_rank(tmp_path, monkeypatch):
    from vllm.platforms.interface import DeviceCapability

    from vllm_omni.diffusion.attention.selector import _cached_get_backend_cls
    from vllm_omni.diffusion.config import set_current_diffusion_config
    from vllm_omni.diffusion.data import AttentionConfig, AttentionSpec
    from vllm_omni.diffusion.models.vidu_s3.dense_refiner import RefinerAttention
    from vllm_omni.diffusion.models.vidu_s3.kernels.rope import RotaryPhases
    from vllm_omni.platforms import current_omni_platform

    monkeypatch.setattr(
        type(current_omni_platform),
        "get_device_capability",
        classmethod(lambda cls, device_id=0: DeviceCapability(major=9, minor=0)),
    )

    def _cpu_refiner_rotary(
        x,
        phases,
        *,
        norm_weight=None,
        apply_norm=False,
        intermediate_cast=True,
        norm_bf16_gain=False,
        output_dtype=None,
        **_kwargs,
    ):
        from vllm_omni.diffusion.models.vidu_s3.kernels.rope import _apply_rms_norm_torch

        if apply_norm or norm_weight is not None:
            x = _apply_rms_norm_torch(
                x,
                x.shape[-1],
                norm_weight,
                intermediate_cast=intermediate_cast,
                norm_bf16_gain=norm_bf16_gain,
            )
        return x.to(output_dtype or x.dtype)

    monkeypatch.setattr(
        "vllm_omni.diffusion.models.vidu_s3.dense_refiner.apply_rotary",
        _cpu_refiner_rotary,
    )
    _cached_get_backend_cls.cache_clear()
    od_config = OmniDiffusionConfig(
        model=str(tmp_path),
        diffusion_attention_config=AttentionConfig(default=AttentionSpec(backend="TORCH_SDPA")),
    )
    try:
        with set_current_diffusion_config(od_config):
            attn = RefinerAttention(64, 4, avatar=True, quantized=False)
    finally:
        _cached_get_backend_cls.cache_clear()

    gen = torch.Generator().manual_seed(7)
    video = torch.randn((1, 8, 64), generator=gen, dtype=torch.bfloat16)
    audio = torch.randn((1, 6, 64), generator=gen, dtype=torch.bfloat16)
    video_rope = RotaryPhases(torch.ones(8, 8), torch.zeros(8, 8), (4, 6, 6))
    audio_rope = RotaryPhases(torch.ones(6, 2), torch.zeros(6, 2), (4,))

    ref_v, ref_a = attn(video, audio, video_rope, audio_rope)

    calls: list[str] = []

    def _seq_to_heads(tensor, counts, group):
        calls.append("seq2head")
        return tensor[:, 0:2] if group == "rank0" else tensor[:, 2:4]

    monkeypatch.setattr("torch.distributed.get_world_size", lambda g: 2)
    monkeypatch.setattr(
        "vllm_omni.diffusion.models.vidu_s3.dense_refiner.sequence_to_heads",
        _seq_to_heads,
    )
    monkeypatch.setattr(
        "vllm_omni.diffusion.models.vidu_s3.dense_refiner.heads_to_sequence",
        lambda tensor, counts, group: tensor,
    )

    a_proj_orig = attn.a_proj
    outputs = []
    for rank, group in ((0, "rank0"), (1, "rank1")):
        attn.cp_group = group
        attn.local_heads = 2
        attn.head_start = rank * 2
        full_a_heads: dict[str, torch.Tensor] = {}

        def _gather_heads(val, g, store=full_a_heads):
            store.setdefault("val", val)
            return val

        monkeypatch.setattr(
            "vllm_omni.diffusion.models.vidu_s3.dense_refiner.gather_heads",
            _gather_heads,
        )
        attn.x_proj = torch.nn.Identity()
        attn.a_proj = torch.nn.Identity()
        _, _ = attn(video, audio, video_rope, audio_rope)
        outputs.append(full_a_heads["val"])

    assert len(calls) == 2
    gathered = torch.cat(outputs, dim=1).permute(2, 0, 1, 3).flatten(2)
    assert torch.allclose(a_proj_orig(gathered), ref_a, atol=1e-2, rtol=1e-2)
    assert ref_v.shape == video.shape
    assert ref_a.shape == audio.shape


def test_refiner_graph_pipeline_flags_and_residency(tmp_path, monkeypatch):
    from vllm_omni.diffusion.models.vidu_s3 import dense_refiner
    from vllm_omni.diffusion.models.vidu_s3.dense_refiner import ViduS3DenseRefiner

    refiner = object.__new__(ViduS3DenseRefiner)
    torch.nn.Module.__init__(refiner)
    refiner.device = torch.device("cpu")
    refiner.cp_group = None
    refiner.enable_refiner_graph()
    assert refiner.refiner_graph is not None
    assert refiner.refiner_graph.max_entries == 8
    graph_obj = refiner.refiner_graph
    refiner.reset()
    assert refiner.refiner_graph is graph_obj

    root = _make_model_index(tmp_path, variants=("avatar-mini",))
    with pytest.raises(ValueError, match="refiner_cuda_graph"):
        ViduS3Pipeline(
            od_config=OmniDiffusionConfig(
                model=str(root),
                model_class_name="ViduS3Pipeline",
                task_type="avatar",
                dtype=torch.bfloat16,
                enforce_eager=True,
                parallel_config=DiffusionParallelConfig(tensor_parallel_size=1),
                model_config={"model_variant": "avatar-mini", "refiner_cuda_graph": "yes"},
            )
        )

    with pytest.raises(ValueError, match="refiner_cuda_graph"):
        ViduS3Pipeline(
            od_config=OmniDiffusionConfig(
                model=str(root),
                model_class_name="ViduS3Pipeline",
                task_type="avatar",
                dtype=torch.bfloat16,
                enforce_eager=True,
                parallel_config=DiffusionParallelConfig(tensor_parallel_size=1),
                model_config={
                    "model_variant": "avatar-mini",
                    "stage_residency": "cpu_offload",
                    "refiner_cuda_graph": True,
                },
            )
        )

    auto_pipe = ViduS3Pipeline(
        od_config=OmniDiffusionConfig(
            model=str(root),
            model_class_name="ViduS3Pipeline",
            task_type="avatar",
            dtype=torch.bfloat16,
            enforce_eager=True,
            step_execution=True,
            streaming_output=True,
            engine_backend=pipeline_vidu_s3.AR_ENGINE,
            parallel_config=DiffusionParallelConfig(tensor_parallel_size=1),
            model_config={
                "model_variant": "avatar-mini",
                "stage_residency": "auto",
                "refiner_cuda_graph": True,
            },
        )
    )
    monkeypatch.setattr(auto_pipe, "ensure_loaded", lambda: None)
    monkeypatch.setattr(
        "vllm_omni.diffusion.models.vidu_s3.pipeline_vidu_s3.current_omni_platform.get_device_memory",
        lambda device: (0, 32 * 1024**3),
    )
    loaded_any = []
    monkeypatch.setattr(auto_pipe, "load_vae", lambda: loaded_any.append("vae"))
    with pytest.raises(ValueError, match="cpu_offload"):
        auto_pipe.load_weights([])
    assert loaded_any == []

    pipe = ViduS3Pipeline(
        od_config=OmniDiffusionConfig(
            model=str(root),
            model_class_name="ViduS3Pipeline",
            task_type="avatar",
            dtype=torch.bfloat16,
            enforce_eager=True,
            parallel_config=DiffusionParallelConfig(tensor_parallel_size=1),
            model_config={
                "model_variant": "avatar-mini",
                "stage_residency": "resident",
                "refiner_cuda_graph": True,
            },
        )
    )
    events: list[str] = []

    class _FakeRefiner:
        def __init__(self, **_kwargs):
            events.append("init")

        def enable_refiner_graph(self):
            events.append("refiner_graph")

    fake_group = SimpleNamespace(world_size=1, device_group=None)
    monkeypatch.setattr(
        "vllm_omni.diffusion.models.vidu_s3.pipeline_vidu_s3.get_world_group",
        lambda: fake_group,
    )
    monkeypatch.setattr(dense_refiner, "ViduS3DenseRefiner", _FakeRefiner)
    pipe.load_refiner()
    assert events == ["init", "refiner_graph"]

    sizes = {"backbone": 5, "refiner": 7}
    res_root = tmp_path / "res_check"
    res_root.mkdir()
    for name, size in sizes.items():
        (res_root / name).mkdir()
        (res_root / name / "model.safetensors").write_bytes(bytes(size))
        (res_root / name / "export_manifest.json").write_text('{"shards": ["model.safetensors"]}')
    (res_root / "vae.pth").write_bytes(bytes(3))
    checkpoint = SimpleNamespace(backbone=res_root / "backbone", refiner=res_root / "refiner")
    monkeypatch.setattr(pipeline_vidu_s3, "RESIDENT_WORKING_BYTES", 10)
    monkeypatch.setattr(pipeline_vidu_s3, "REFINER_GRAPH_POOL_BYTES", 6)
    monkeypatch.setattr(pipeline_vidu_s3, "current_omni_platform", SimpleNamespace(get_free_memory=lambda device: 30))
    assert (
        pipeline_vidu_s3.models_fit_resident(
            checkpoint, SimpleNamespace(type="cuda"), res_root / "vae.pth", extra_working_bytes=6
        )
        is False
    )
    monkeypatch.setattr(pipeline_vidu_s3, "current_omni_platform", SimpleNamespace(get_free_memory=lambda device: 31))
    assert (
        pipeline_vidu_s3.models_fit_resident(
            checkpoint, SimpleNamespace(type="cuda"), res_root / "vae.pth", extra_working_bytes=6
        )
        is True
    )


@pytest.mark.parametrize(
    ("variant", "precision", "cuda", "gib", "residency", "expand", "expected_residency", "expected_events"),
    [
        ("pro", "w4a8", True, 64, "auto", True, "resident", ["expand", "warm"]),
        ("pro", "w4a8", True, 63, "auto", True, "cpu_offload", ["warm"]),
        ("pro", "w4a8", True, 80, "cpu_offload", True, "cpu_offload", ["warm"]),
        ("pro", "w4a8", True, 80, "resident", False, "resident", ["warm"]),
        ("pro", "w4a8", False, 80, "resident", True, "resident", []),
        ("pro", "bf16", True, 80, "resident", True, "resident", []),
        ("mini", "int8", True, 80, "resident", True, "resident", []),
    ],
)
def test_realtime_backbone_gemm_policy(
    tmp_path, monkeypatch, variant, precision, cuda, gib, residency, expand, expected_residency, expected_events
):
    """Resolve residency before constructing the backbone and warm only W4A8 CUDA Pro."""
    from vllm_omni.diffusion.models.vidu_s3 import dense_backbone, moe_backbone

    parallel = DiffusionParallelConfig(tensor_parallel_size=4 if variant == "pro" else 1)
    config = _config_for(tmp_path, f"avatar-{variant}", parallel)
    config.step_execution = config.streaming_output = True
    config.engine_backend = pipeline_vidu_s3.AR_ENGINE
    config.model_config.update(
        stage_residency=residency, backbone_precision=precision, ar_diffusion_max_grid_tokens=768
    )
    if not expand:
        config.model_config["expert_int8_weights"] = False
    monkeypatch.setattr(pipeline_vidu_s3, "get_local_device", lambda: torch.device("cuda"))
    pipe = ViduS3Pipeline(od_config=config)
    events: list[str] = []

    class Backbone(torch.nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            assert pipe.stage_residency == expected_residency

        def use_int8_expert_weights(self):
            events.append("expand")

        def warm_up_gemm_tiles(self, *, dense_rows, expert_tokens):
            assert (dense_rows, expert_tokens) == (4096, 3072)
            events.append("warm")

    platform = SimpleNamespace(
        is_cuda=lambda: cuda, get_device_memory=lambda device: (0, gib << 30), empty_cache=lambda: None
    )
    group = SimpleNamespace(device_group=None, world_size=1)
    monkeypatch.setattr(pipeline_vidu_s3, "current_omni_platform", platform)
    monkeypatch.setattr(pipeline_vidu_s3, "get_world_group", lambda: group)
    monkeypatch.setattr(pipeline_vidu_s3, "get_sp_group", lambda: group)
    monkeypatch.setattr(moe_backbone, "ViduS3MoEBackbone", Backbone)
    monkeypatch.setattr(dense_backbone, "ViduS3DenseBackbone", Backbone)
    monkeypatch.setattr(pipe, "ensure_loaded", lambda: None)
    monkeypatch.setattr(pipe, "load_vae", torch.nn.Identity)
    monkeypatch.setattr(pipe, "load_refiner", torch.nn.Identity)
    monkeypatch.setattr(pipe, "release", lambda: None)
    pipe.load_weights([])
    assert isinstance(pipe.backbone, Backbone)
    assert events == expected_events


@pytest.mark.parametrize("residency", ["auto", "resident"])
def test_offline_expert_expansion_requires_explicit_residency(tmp_path, monkeypatch, residency):
    from vllm_omni.diffusion.models.vidu_s3 import moe_backbone

    config = _config_for(tmp_path, "avatar-pro", DiffusionParallelConfig(tensor_parallel_size=4))
    config.model_config.update(stage_residency=residency, keep_models_resident=True)
    pipe = ViduS3Pipeline(od_config=config)
    platform = SimpleNamespace(is_cuda=lambda: True, empty_cache=lambda: None)
    monkeypatch.setattr(pipeline_vidu_s3, "current_omni_platform", platform)
    monkeypatch.setattr(pipeline_vidu_s3, "get_world_group", lambda: SimpleNamespace(device_group=None))
    monkeypatch.setattr(pipe, "ensure_loaded", lambda: None)
    backbone = moe_backbone.ViduS3MoEBackbone.__new__(moe_backbone.ViduS3MoEBackbone)
    torch.nn.Module.__init__(backbone)
    moe = moe_backbone.MoE(hidden=128, experts=2, expert_hidden=128, top_k=1)
    backbone.add_module("moe", moe)
    monkeypatch.setattr(moe_backbone, "ViduS3MoEBackbone", lambda **kwargs: backbone)
    pipe.load_weights([])
    assert pipe.stage_model("backbone") is backbone
    assert pipe.stage_residency == residency
    for linear in (moe.experts.linear_fc1, moe.experts.linear_fc2):
        assert linear.weight.dtype == (torch.int8 if residency == "resident" else torch.uint8)
        assert (linear.group_scale is None) == (residency == "resident")


@pytest.mark.parametrize(("variant", "cuda"), [("mini", True), ("pro", False), ("mini", False), ("pro", True)])
def test_refiner_autotune_is_local_to_cuda_pro(tmp_path, monkeypatch, variant, cuda):
    """ROCm also reports device.type == 'cuda'. Select by platform and pipeline variant."""
    from vllm_omni.diffusion.models.vidu_s3 import dense_refiner, layers
    from vllm_omni.diffusion.models.vidu_s3.kernels import gemm

    refiner = dense_refiner.ViduS3DenseRefiner.__new__(dense_refiner.ViduS3DenseRefiner)
    torch.nn.Module.__init__(refiner)
    refiner.mlp = layers.GatedMLP(128, 128, quantized=True)
    monkeypatch.setattr(dense_refiner, "ViduS3DenseRefiner", lambda **kwargs: refiner)
    monkeypatch.setattr(pipeline_vidu_s3, "current_omni_platform", SimpleNamespace(is_cuda=lambda: cuda))
    monkeypatch.setattr(pipeline_vidu_s3, "get_world_group", lambda: SimpleNamespace(device_group=None))
    pipe = object.__new__(ViduS3Pipeline)
    pipe.od_config = OmniDiffusionConfig(model=str(tmp_path))
    pipe.variant = variant
    pipe.task = "avatar"
    pipe.device = torch.device("cuda")
    pipe.refiner_quant_config = None
    pipe.fp8_linear = "off"
    pipe.sm90_int8_kernel = False
    pipe.refiner_cuda_graph = False
    pipe.checkpoint = SimpleNamespace(refiner="ref", refiner_precision="int8")
    calls = []

    def record(kind):
        def _record(x, weight, scale, *, autotune, **kwargs):
            calls.append((kind, autotune))
            return x.new_empty((len(x), weight.shape[0]))

        return _record

    monkeypatch.setattr(layers, "swiglu_int8_supported", lambda x: True)
    monkeypatch.setattr(gemm, "int8_linear", record("int8"))
    monkeypatch.setattr(gemm, "swiglu_int8_linear", record("swiglu_int8"))
    x = torch.empty(128, 128)
    pipe.load_refiner().mlp(x)
    # A separate Mini MLP in the same process must still use fixed tiles.
    layers.GatedMLP(128, 128, quantized=True)(x)
    enabled = variant == "pro" and cuda
    assert calls == [("int8", enabled), ("swiglu_int8", enabled), ("int8", False), ("swiglu_int8", False)]


def test_int8_linear_enable_fp8_linear_and_validation():
    from vllm_omni.diffusion.models.vidu_s3.layers import Int8Linear

    layer = Int8Linear(256, 64, group_size=64)
    gen = torch.Generator().manual_seed(0)
    layer.weight.copy_(torch.randint(-127, 128, layer.weight.shape, generator=gen, dtype=torch.int8))
    layer.weight_scale.copy_(torch.rand(layer.weight_scale.shape, generator=gen, dtype=torch.float32) * 0.02 + 1e-4)
    expected = (layer.weight.float().view(64, 4, 64) * layer.weight_scale.unsqueeze(-1)).view(64, 256)

    with pytest.raises(ValueError, match="enable_fp8_linear"):
        layer(torch.zeros(2, 512, dtype=torch.bfloat16), swiglu=True)

    layer.enable_fp8_linear()
    assert layer.weight is None
    assert layer.weight_scale is None
    assert layer._fp8_weight_t is not None
    assert layer._fp8_weight_t.shape == (256, 64)
    assert layer._fp8_weight_t.dtype == torch.float8_e4m3fn
    assert layer._fp8_weight_scale_t is not None
    assert layer._fp8_weight_scale_t.shape == (1, 64)

    reconstructed = layer._fp8_weight_t.float().t() * layer._fp8_weight_scale_t.t()
    rel_err = (reconstructed - expected).norm() / expected.norm()
    assert rel_err < 0.05

    weight_ptr = layer._fp8_weight_t.data_ptr()
    layer.enable_fp8_linear()
    assert layer._fp8_weight_t.data_ptr() == weight_ptr


def test_sm90_int8_dispatch_guards_and_scale_cache(tmp_path, monkeypatch):
    import os

    from vllm_omni.diffusion.models.vidu_s3.kernels import gemm, int8_sm90

    monkeypatch.setattr(int8_sm90, "_find_cutlass_include", lambda: (None, "none"))
    monkeypatch.setattr(int8_sm90, "_SM90_MODULE", None)
    assert int8_sm90._load_sm90_module() is None
    assert int8_sm90.get_sm90_module(torch.device("cpu")) is None
    assert int8_sm90.prepare_sm90_module(torch.device("cpu")) is None
    assert int8_sm90.fp8_linear_supported(torch.device("cpu")) is False

    w = torch.zeros(16, 128, dtype=torch.int8)
    s = torch.ones(16, 2, dtype=torch.float32)
    out = torch.empty(4, 16, dtype=torch.float32)
    assert gemm._int8_linear_sm90(torch.zeros(4, 128), w, s, out) is False

    cached1 = int8_sm90.transposed_weight_scale(s)
    cached2 = int8_sm90.transposed_weight_scale(s)
    assert cached1.shape == (2, 16)
    assert cached1.is_contiguous()
    assert cached1.data_ptr() == cached2.data_ptr()

    s.fill_(2.0)
    cached3 = int8_sm90.transposed_weight_scale(s)
    assert torch.all(cached3 == 2.0)

    src = tmp_path / "int8_sm90.cu"
    src.write_text("// stub\n")
    tag_a = int8_sm90._cache_tag(src, "/opt/cutlass_a/include", "flashinfer-0.2.0")
    tag_b = int8_sm90._cache_tag(src, "/opt/cutlass_a/include", "flashinfer-0.3.0")
    tag_c = int8_sm90._cache_tag(src, "/opt/cutlass_b/include", "flashinfer-0.2.0")
    assert len({tag_a, tag_b, tag_c}) == 3

    monkeypatch.setattr(int8_sm90, "_find_cutlass_include", lambda: ("/fake/cutlass", "flashinfer-0.2"))
    monkeypatch.setattr(int8_sm90, "_ensure_cuda_home", lambda: True)

    writable_cache = tmp_path / "world_writable"
    writable_cache.mkdir()
    os.chmod(writable_cache, 0o777)
    monkeypatch.setattr(int8_sm90, "_default_cache_root", lambda: writable_cache)
    monkeypatch.setattr(int8_sm90, "_SM90_MODULE", None)
    assert int8_sm90._load_sm90_module() is None

    trusted_cache = tmp_path / "trusted_cache"
    trusted_cache.mkdir(mode=0o700)
    os.chmod(trusted_cache, 0o700)
    real_src = Path(int8_sm90.__file__).resolve().parent / "int8_sm90.cu"
    build_dir = trusted_cache / int8_sm90._cache_tag(real_src, "/fake/cutlass", "flashinfer-0.2")
    build_dir.mkdir(mode=0o700)
    os.chmod(build_dir, 0o700)
    so_path = build_dir / "vidu_s3_int8_sm90_ext.so"
    so_path.write_bytes(b"not-a-real-so")
    os.chmod(so_path, 0o666)
    imported = []
    monkeypatch.setattr(int8_sm90, "_import_so", lambda path: imported.append(path))
    monkeypatch.setattr(int8_sm90, "_default_cache_root", lambda: trusted_cache)
    monkeypatch.setattr(int8_sm90, "_SM90_MODULE", None)
    assert int8_sm90._load_sm90_module() is None
    assert imported == []


@pytest.mark.parametrize(
    ("size", "backbone", "refiner", "mode", "error"),
    [
        ("mini", "bf16", "int8", "all", "backbone_precision"),
        ("mini", "int8", "bf16", "all", "refiner_precision"),
        ("mini", "int8", "bf16", "refiner", "refiner_precision"),
        ("pro", "w4a8", "int8", "all", "backbone_precision"),
        ("pro", "bf16", "int8", "all", "backbone_precision"),
        ("mini", "int8", "int8", "all", None),
        ("mini", "bf16", "int8", "refiner", None),
        ("pro", "w4a8", "int8", "refiner", None),
        ("mini", "bf16", "bf16", "off", None),
    ],
)
def test_fp8_linear_checkpoint_precision(tmp_path, monkeypatch, size, backbone, refiner, mode, error):
    from vllm_omni.diffusion.models.vidu_s3.kernels import int8_sm90

    monkeypatch.setattr(int8_sm90, "fp8_linear_supported", lambda device: True)
    parallel = DiffusionParallelConfig(tensor_parallel_size=4 if size == "pro" else 1)
    config = _config_for(tmp_path, f"avatar-{size}", parallel)
    config.model_config.update(backbone_precision=backbone, refiner_precision=refiner, fp8_linear=mode)

    if error is not None:
        with pytest.raises(ValueError, match=error):
            ViduS3Pipeline(od_config=config)
    else:
        pipe = ViduS3Pipeline(od_config=config)
        assert pipe.fp8_linear == mode
        assert pipe.checkpoint.backbone_precision == backbone
        assert pipe.checkpoint.refiner_precision == refiner


def test_vidu_s3_fp8_linear_and_sm90_int8_config_validation(tmp_path, monkeypatch):
    root = _make_model_index(tmp_path, variants=("avatar-mini",))
    monkeypatch.setattr(pipeline_vidu_s3, "get_local_device", lambda: torch.device("cpu"))

    od_config = OmniDiffusionConfig(
        model=str(root),
        dtype=torch.bfloat16,
        enforce_eager=True,
        model_config={"model_variant": "avatar-mini", "fp8_linear": "invalid"},
    )
    with pytest.raises(ValueError, match="fp8_linear"):
        ViduS3Pipeline(od_config=od_config)

    unsupported_config = OmniDiffusionConfig(
        model=str(root),
        dtype=torch.bfloat16,
        enforce_eager=True,
        model_config={"model_variant": "avatar-mini", "fp8_linear": "refiner"},
    )
    with pytest.raises(ValueError, match="SM89"):
        ViduS3Pipeline(od_config=unsupported_config)

    bad_sm90_config = OmniDiffusionConfig(
        model=str(root),
        dtype=torch.bfloat16,
        enforce_eager=True,
        model_config={"model_variant": "avatar-mini", "sm90_int8_kernel": "yes"},
    )
    with pytest.raises(ValueError, match="sm90_int8_kernel must be a boolean"):
        ViduS3Pipeline(od_config=bad_sm90_config)

    from vllm_omni.diffusion.models.vidu_s3 import utils as vidu_utils
    from vllm_omni.diffusion.models.vidu_s3.kernels import int8_sm90

    def _build(**mc):
        return ViduS3Pipeline(
            od_config=OmniDiffusionConfig(
                model=str(root),
                dtype=torch.bfloat16,
                enforce_eager=True,
                model_config={"model_variant": "avatar-mini", **mc},
            )
        )

    devices = (_DeviceDouble("cuda", 0), _DeviceDouble("musa", 0), _DeviceDouble("npu", 0), torch.device("cpu"))
    assert [vidu_utils.is_accelerator_device(d) for d in devices] == [True, True, True, False]
    monkeypatch.setattr(vidu_utils, "current_omni_platform", _FakePlatform(cuda=True))
    assert vidu_utils.is_nvidia_cuda_device(_DeviceDouble("cuda", 0)) is True
    assert not vidu_utils.is_nvidia_cuda_device(torch.device("cpu"))
    assert not vidu_utils.is_nvidia_cuda_device(_DeviceDouble("npu", 0))
    monkeypatch.setattr(vidu_utils, "current_omni_platform", _FakePlatform(rocm=True))
    assert not vidu_utils.is_nvidia_cuda_device(_DeviceDouble("cuda", 0))

    for cap, want_fp8, want_sm90 in (((8, 0), False, False), ((8, 9), True, False), ((9, 0), True, True)):
        monkeypatch.setattr(
            vidu_utils,
            "current_omni_platform",
            SimpleNamespace(is_cuda=lambda: True, get_device_capability=lambda i=0, c=cap: c),
        )
        assert int8_sm90.fp8_linear_supported(_DeviceDouble("cuda", 0)) is want_fp8
        assert int8_sm90.sm90_int8_supported(_DeviceDouble("cuda", 0)) is want_sm90

    with pytest.raises(ValueError, match="SM90"):
        _build(sm90_int8_kernel=True)
    monkeypatch.setattr(int8_sm90, "sm90_int8_supported", lambda device: True)
    monkeypatch.setattr(int8_sm90, "fp8_linear_supported", lambda device: True)
    with pytest.raises(ValueError, match="INT8 stage"):
        _build(backbone_precision="bf16", refiner_precision="bf16", sm90_int8_kernel=True)
    with pytest.raises(ValueError, match="INT8 stage"):
        _build(fp8_linear="all", sm90_int8_kernel=True)
    assert _build(fp8_linear="refiner", sm90_int8_kernel=True).sm90_int8_kernel is True
    with pytest.raises(ValueError, match="stage_residency"):
        _build(stage_residency="typo")

    default_pipe = ViduS3Pipeline(
        od_config=OmniDiffusionConfig(
            model=str(root),
            dtype=torch.bfloat16,
            enforce_eager=True,
            model_config={"model_variant": "avatar-mini"},
        )
    )
    assert default_pipe.sm90_int8_kernel is False


def test_dac_dilated_cpu_conv_matches_reference():
    from vllm_omni.diffusion.models.vidu_s3.conditioning import ResidualUnit

    layer = ResidualUnit(128, dilation=9).block[1].eval()
    x = torch.randn(1, 128, 8000, generator=torch.Generator().manual_seed(42))
    with torch.inference_mode():
        actual = layer(x)
        with torch.backends.mkldnn.flags(enabled=False):
            expected = torch.nn.functional.conv1d(x, layer.weight, layer.bias, padding=27, dilation=9)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


class _AudioVAEDouble(torch.nn.Module):
    def __init__(self, device=torch.device("cpu")) -> None:
        super().__init__()
        self.device = device
        self.moves: list[object] = []
        self.weight = torch.nn.Parameter(torch.zeros(2, dtype=torch.float32))
        self.register_buffer("scale", torch.ones(1, dtype=torch.float32), persistent=False)

    def to(self, device):
        self.moves.append(device)
        return self


@pytest.fixture
def avatar_audio_pipeline(tmp_path, monkeypatch):
    pipeline = ViduS3Pipeline(od_config=_config_for(tmp_path, "avatar-mini"))
    target_device = _DeviceDouble("musa", 1)
    pipeline.device = target_device
    pipeline.text_encoder_device = _DeviceDouble("npu", 1)
    recorded: dict[str, object] = {}

    class _StubCheckpoint:
        @staticmethod
        def validate():
            return None

    pipeline.checkpoint = _StubCheckpoint()
    monkeypatch.setattr(pipeline_vidu_s3.current_omni_platform, "get_free_memory", lambda device: 8 << 30)
    monkeypatch.setattr(pipeline_vidu_s3, "get_world_group", lambda: _Group(0, {}))
    monkeypatch.setattr(pipeline_vidu_s3, "text_encoder_path", lambda *args: str(tmp_path))
    monkeypatch.setattr(pipeline_vidu_s3.AutoTokenizer, "from_pretrained", lambda *args, **kwargs: object())

    class _FakeEncoderConfig:
        encoder = object()

    class _FakeT5(torch.nn.Module):
        def __init__(self, config):
            del config
            super().__init__()

        def to(self, *args, **kwargs):
            del args, kwargs
            return self

    monkeypatch.setattr(pipeline_vidu_s3.AutoConfig, "from_pretrained", lambda *args, **kwargs: _FakeEncoderConfig())
    monkeypatch.setattr(
        "vllm_omni.diffusion.models.t5_encoder.t5_gemma_encoder.T5GemmaEncoderModelTP",
        _FakeT5,
    )
    monkeypatch.setattr(pipeline_vidu_s3, "load_t5gemma_weights", lambda *args, **kwargs: None)

    def _fake_dac(path, device="cpu", dtype="fp32"):
        recorded["dac_path"] = path
        recorded["dac_device"] = device
        recorded["dac_dtype"] = dtype
        return _AudioVAEDouble(device)

    def _fake_w2v(path, device="cpu", dtype="bf16"):
        recorded["w2v_path"] = path
        recorded["w2v_device"] = device
        recorded["w2v_dtype"] = dtype
        return object()

    monkeypatch.setattr(pipeline_vidu_s3, "DacAudioVAE", _fake_dac)
    monkeypatch.setattr(pipeline_vidu_s3, "Wav2Vec2Encoder", _fake_w2v)
    return pipeline, recorded


def test_avatar_audio_vae_stays_off_gpu_until_audio_encoding(avatar_audio_pipeline, monkeypatch):
    pipeline, recorded = avatar_audio_pipeline
    target_device = pipeline.device
    pipeline.ensure_loaded()
    assert pipeline.loaded
    assert recorded["dac_device"] == torch.device("cpu")
    assert recorded["w2v_device"] == target_device

    def _fake_build_avatar_audio(wave, duration, audio_vae, speech_encoder, device):
        del wave, duration, speech_encoder
        recorded["encode_vae_device"] = audio_vae.device
        recorded["encode_target_device"] = device
        return torch.zeros((1, 832, 33), dtype=torch.float32)

    monkeypatch.setattr(pipeline_vidu_s3, "build_avatar_audio", _fake_build_avatar_audio)
    encoded = pipeline._encode_avatar_audio(torch.zeros((1, 2, 48_000)), 1.0)
    assert encoded.shape == (1, 832, 33)
    assert recorded["encode_vae_device"] == target_device
    assert recorded["encode_target_device"] == target_device
    assert pipeline.audio_vae.moves == [target_device, torch.device("cpu")]
    assert pipeline.audio_vae.device == torch.device("cpu")

    pipeline.loaded = False
    pipeline.device = _DeviceDouble("musa", 0)
    pipeline.text_encoder_device = _DeviceDouble("musa", None)
    pipeline.ensure_loaded()
    assert recorded["dac_device"] == torch.device("cpu")
    pipeline._encode_avatar_audio(torch.zeros((1, 2, 48_000)), 1.0)
    assert pipeline.audio_vae.moves == [pipeline.device, torch.device("cpu")]

    pipeline.loaded = False
    pipeline.device = _DeviceDouble("musa", 0)
    pipeline.text_encoder_device = _DeviceDouble("musa", 1)
    pipeline.ensure_loaded()
    assert recorded["dac_device"] == pipeline.text_encoder_device
    pipeline._encode_avatar_audio(torch.zeros((1, 2, 48_000)), 1.0)
    assert pipeline.audio_vae.moves == []

    pipeline.loaded = False
    pipeline.device = _DeviceDouble("npu", 0)
    pipeline.text_encoder_device = _DeviceDouble("npu", 1)
    monkeypatch.setattr("vllm_omni.platforms.npu.is_a5", lambda device: True)
    pipeline.ensure_loaded()
    assert recorded["dac_device"] == pipeline.text_encoder_device
    assert recorded["dac_dtype"] == "fp32"
    pipeline._encode_avatar_audio(torch.zeros((1, 2, 48_000)), 1.0)
    assert recorded["encode_vae_device"] == pipeline.text_encoder_device
    assert pipeline.audio_vae.moves == []


@pytest.fixture
def avatar_npu_pipeline(avatar_audio_pipeline):
    pipeline, recorded = avatar_audio_pipeline
    pipeline.device = pipeline.text_encoder_device = _DeviceDouble("npu", 0)
    pipeline.dac_device = pipeline.device
    return pipeline, recorded


@pytest.mark.parametrize(
    ("dac_index", "budget", "expected"),
    [
        (0, 4, ["speech", "dac", "cpu"]),
        (0, 5, ["speech", "dac"]),
        (0, 1, ["speech"]),
        (1, 4, ["dac", "speech"]),
        (1, 2, ["dac", "cpu", "speech"]),
    ],
)
def test_avatar_dac_startup_budget(avatar_npu_pipeline, monkeypatch, dac_index, budget, expected):
    pipeline, _ = avatar_npu_pipeline
    pipeline.text_encoder_device = _DeviceDouble("npu", dac_index)
    pipeline.dac_device = pipeline.text_encoder_device
    free = [budget, budget]
    attempts = []

    def reserve(name, device, cost):
        attempts.append(name)
        if free[device.index] < cost:
            raise torch.OutOfMemoryError(name)
        free[device.index] -= cost

    def load_dac(path, device):
        if device.type == "cpu":
            attempts.append("cpu")
        else:
            reserve("dac", device, 3)
        return _AudioVAEDouble(device)

    def load_speech(path, device):
        assert device == pipeline.device
        reserve("speech", device, 2)
        return object()

    monkeypatch.setattr(pipeline_vidu_s3, "DacAudioVAE", load_dac)
    monkeypatch.setattr(pipeline_vidu_s3, "Wav2Vec2Encoder", load_speech)
    if budget < 2:
        with pytest.raises(torch.OutOfMemoryError, match="speech"):
            pipeline.ensure_loaded()
        assert not pipeline.loaded
    else:
        pipeline.ensure_loaded()
        assert pipeline.loaded and pipeline.speech_encoder is not None
        assert pipeline.audio_vae.device == (torch.device("cpu") if "cpu" in expected else pipeline.text_encoder_device)
    assert attempts == expected


@pytest.mark.parametrize("failure", ["oom", "other", "retry"])
def test_avatar_dac_load_retries_only_accelerator_oom(avatar_npu_pipeline, monkeypatch, failure):
    pipeline, recorded = avatar_npu_pipeline
    attempts = []

    def load(path, device):
        attempts.append(device)
        if failure == "other":
            raise RuntimeError("invalid weights")
        if device.type != "cpu":
            raise torch.OutOfMemoryError("DAC weights")
        if failure == "retry":
            raise torch.OutOfMemoryError("CPU retry")
        return _AudioVAEDouble(device)

    monkeypatch.setattr(pipeline_vidu_s3, "DacAudioVAE", load)
    if failure == "other":
        with pytest.raises(RuntimeError, match="invalid weights"):
            pipeline.ensure_loaded()
        assert attempts == [pipeline.device]
        return
    if failure == "retry":
        with pytest.raises(torch.OutOfMemoryError, match="CPU retry"):
            pipeline.ensure_loaded()
        assert not pipeline.loaded
        assert attempts == [pipeline.device, torch.device("cpu")]
        return
    pipeline.ensure_loaded()
    assert attempts == [pipeline.device, torch.device("cpu")]
    assert pipeline.loaded and pipeline.audio_vae.device.type == "cpu"
    assert recorded["w2v_device"] == pipeline.device


@pytest.mark.parametrize("failure", ["head", "chunk", "speech", "mismatch", "other", "retry"])
@pytest.mark.parametrize("staged", [False, True])
def test_avatar_dac_encode_retries_only_accelerator_oom(avatar_npu_pipeline, monkeypatch, caplog, failure, staged):
    pipeline, _ = avatar_npu_pipeline
    pipeline.ascend_avatar_stage_parallel = staged
    monkeypatch.setattr(pipeline, "_init_avatar_groups", lambda group: None)
    if staged:
        monkeypatch.setattr(torch.distributed, "all_reduce", lambda *args, **kwargs: None)
    pipeline.ensure_loaded()
    cpu = torch.device("cpu")
    npu = pipeline.device
    pipeline.device = cpu
    dac = pipeline.audio_vae
    assert dac.device == npu
    dac.downsampling_ratio = 960
    attempts = []
    speech_calls = []

    def encode(wave):
        attempts.append(dac.device)
        if failure == "other":
            raise RuntimeError("invalid audio")
        if (
            dac.device == npu
            and failure not in ("speech", "mismatch")
            and (failure != "chunk" or wave.shape[-1] == 24000)
        ):
            raise RuntimeError("out of memory")
        if failure == "retry":
            raise torch.OutOfMemoryError("CPU retry")
        return torch.zeros(1, 64, wave.shape[-1] // 960)

    def speech(wave):
        speech_calls.append(dac.device)
        if failure == "speech":
            raise torch.OutOfMemoryError("Wav2Vec2")
        if failure == "mismatch":
            return torch.zeros(1, 17, 768)
        return torch.zeros(1, 33, 768)

    dac.encode = encode
    pipeline.speech_encoder = speech
    wave = torch.zeros(1, 2, 24_000)
    if failure == "speech":
        with pytest.raises(torch.OutOfMemoryError, match="Wav2Vec2"):
            pipeline._encode_avatar_audio(wave, 0.5)
        assert speech_calls == [npu]
        assert attempts == [npu, npu]
        assert dac.device == npu and not dac.moves
        return
    if failure == "mismatch":
        with pytest.raises(ValueError, match="length mismatch"):
            pipeline._encode_avatar_audio(wave, 0.5)
        assert speech_calls == [npu]
        assert attempts == [npu, npu]
        assert dac.device == npu and not dac.moves
        return
    if failure == "other":
        with pytest.raises(RuntimeError, match="invalid audio"):
            pipeline._encode_avatar_audio(wave, 0.5)
        assert attempts == [npu]
        assert dac.device == npu and not dac.moves and not speech_calls
        return
    if failure == "retry":
        with pytest.raises(torch.OutOfMemoryError, match="CPU retry"):
            pipeline._encode_avatar_audio(wave, 0.5)
        assert attempts == [npu, cpu] and not speech_calls
        assert dac.moves == [cpu] and dac.device == cpu
        return

    with caplog.at_level("WARNING"):
        assert pipeline._encode_avatar_audio(wave, 0.5).shape == (1, 832, 33)
    assert attempts == [npu] * (2 if failure == "chunk" else 1) + [cpu, cpu]
    assert speech_calls == [cpu]
    assert dac.moves == [cpu] and dac.device == cpu
    assert getattr(dac, "_cpu_fallback", False) is True
    assert any("phase=encode" in rec.message and "final_device=cpu" in rec.message for rec in caplog.records)

    new_wave = torch.ones(1, 2, 24_000)
    cached = pipeline.conditioning.get(
        "audio",
        lambda: (0.5, "new-uncached-audio"),
        lambda: pipeline._encode_avatar_audio(new_wave, 0.5),
    )
    assert cached.shape == (1, 832, 33)
    assert attempts[-2:] == [cpu, cpu] and speech_calls == [cpu, cpu]
    assert dac.moves == [cpu]


def test_avatar_dac_cpu_oom_propagates(avatar_audio_pipeline, monkeypatch):
    pipeline, _ = avatar_audio_pipeline
    cpu = torch.device("cpu")
    pipeline.device = torch.device("cuda:0")
    pipeline.text_encoder_device = cpu
    attempts = []

    def load(path, device):
        attempts.append(device)
        raise torch.OutOfMemoryError("DAC weights")

    monkeypatch.setattr(pipeline_vidu_s3, "DacAudioVAE", load)
    with pytest.raises(torch.OutOfMemoryError, match="DAC weights"):
        pipeline.ensure_loaded()
    assert attempts == [cpu]

    dac = _AudioVAEDouble(cpu)
    dac.downsampling_ratio = 960

    def encode(wave):
        raise torch.OutOfMemoryError("DAC encoder")

    dac.encode = encode
    with pytest.raises(torch.OutOfMemoryError, match="DAC encoder"):
        pipeline_vidu_s3.build_avatar_audio(torch.zeros(1, 2, 24000), 0.5, dac, None, pipeline.device)
    assert not dac.moves


@pytest.mark.parametrize("variant,tp", [("avatar-mini", 1), ("avatar-pro", 4)])
@pytest.mark.parametrize("dac_device", [None, "cpu"])
def test_avatar_a5_dac_config(avatar_audio_pipeline, tmp_path, monkeypatch, variant, tp, dac_device):
    _, recorded = avatar_audio_pipeline
    (tmp_path / "config").mkdir()
    config = _config_for(tmp_path / "config", variant, DiffusionParallelConfig(tensor_parallel_size=tp))
    if dac_device is not None:
        config.model_config["dac_device"] = dac_device
    pipeline = ViduS3Pipeline(od_config=config)
    pipeline.device = pipeline.text_encoder_device = _DeviceDouble("npu", 0)
    monkeypatch.setattr("vllm_omni.platforms.npu.is_a5", lambda device: True)
    pipeline._load_avatar_audio()
    assert recorded["dac_device"] == (pipeline.device if dac_device is None else torch.device("cpu"))
    assert recorded["w2v_device"] == pipeline.device
    monkeypatch.setattr(pipeline_vidu_s3, "build_avatar_audio", lambda wave, *a, **kw: wave)
    pipeline._encode_avatar_audio(torch.zeros(1, 2, 24_000), 0.5)
    assert not pipeline.audio_vae.moves


def test_avatar_explicit_dac_device_overrides_a5_default(avatar_npu_pipeline, monkeypatch):
    pipeline, recorded = avatar_npu_pipeline
    monkeypatch.setattr("vllm_omni.platforms.npu.is_a5", lambda device: True)
    pipeline.dac_device = _DeviceDouble("npu", 1)
    pipeline._load_avatar_audio()
    assert recorded["dac_device"] == pipeline.dac_device
    monkeypatch.setattr(pipeline_vidu_s3, "build_avatar_audio", lambda wave, *a, **kw: wave)
    pipeline._encode_avatar_audio(torch.zeros(1, 2, 24_000), 0.5)
    assert pipeline.audio_vae.device == pipeline.dac_device
    assert not pipeline.audio_vae.moves


@pytest.mark.parametrize(
    ("legacy", "dac_device"), [(False, None), (True, None), ("false", None), (None, None), (False, "cpu")]
)
def test_avatar_rejects_removed_enable_a5_dac(od_config, legacy, dac_device):
    od_config.model_config["enable_a5_dac"] = legacy
    if dac_device is not None:
        od_config.model_config["dac_device"] = dac_device
    with pytest.raises(ValueError, match=r'enable_a5_dac.*dac_device="cpu"'):
        ViduS3Pipeline(od_config=od_config)


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("device_name", ["Ascend910B4", "Ascend910B2"])
def test_avatar_910b_dac_default(avatar_audio_pipeline, monkeypatch, streaming, split, device_name):
    import sys

    pipeline, recorded = avatar_audio_pipeline
    pipeline.device = _DeviceDouble("npu", 0)
    pipeline.text_encoder_device = _DeviceDouble("npu", int(split))
    pipeline.od_config.step_execution = streaming
    monkeypatch.setattr("vllm_omni.platforms.npu.is_a5", lambda device: False)
    torch_npu = SimpleNamespace(npu=SimpleNamespace(get_device_name=lambda device: device_name))
    monkeypatch.setitem(sys.modules, "torch_npu", torch_npu)
    pipeline._load_avatar_audio()
    use_npu = device_name == "Ascend910B4" and not streaming
    assert recorded["dac_device"] == (pipeline.text_encoder_device if use_npu else torch.device("cpu"))
    monkeypatch.setattr(pipeline_vidu_s3, "build_avatar_audio", lambda wave, *a, **kw: wave)
    pipeline._encode_avatar_audio(torch.zeros(1, 2, 24_000), 0.5)
    assert not pipeline.audio_vae.moves


def test_avatar_staged_dac_does_not_retry_speech_oom(avatar_audio_pipeline):
    pipeline, _ = avatar_audio_pipeline
    pipeline.ensure_loaded()
    pipeline.audio_vae.downsampling_ratio = 960
    pipeline.audio_vae.encode = lambda wave: torch.zeros(1, 64, wave.shape[-1] // 960)
    calls = []

    def speech(wave):
        calls.append(pipeline.audio_vae.device)
        raise torch.OutOfMemoryError("Wav2Vec2")

    pipeline.speech_encoder = speech
    with pytest.raises(torch.OutOfMemoryError, match="Wav2Vec2"):
        pipeline._encode_avatar_audio(torch.zeros(1, 2, 24_000), 0.5)
    assert calls == [pipeline.device]
    assert pipeline.audio_vae.device.type == "cpu"


def test_avatar_dac_device_config(avatar_audio_pipeline, tmp_path, monkeypatch):
    _, recorded = avatar_audio_pipeline
    mini_dir = tmp_path / "mini-cfg"
    mini_dir.mkdir()
    mini_cfg = _config_for(mini_dir, "avatar-mini")
    for bad_dac in (False, "meta", "invalid"):
        mini_cfg.model_config["dac_device"] = bad_dac
        with pytest.raises(ValueError, match="dac_device"):
            ViduS3Pipeline(od_config=mini_cfg)

    mini_cfg.model_config["dac_device"] = "cpu"
    pipeline = ViduS3Pipeline(od_config=mini_cfg)
    pipeline.device = pipeline.text_encoder_device = _DeviceDouble("npu", 0)
    pipeline._load_avatar_audio()
    assert recorded["dac_device"] == torch.device("cpu")
    assert recorded["w2v_device"] == pipeline.device

    pipeline.audio_vae = _AudioVAEDouble()
    monkeypatch.setattr(pipeline_vidu_s3.current_omni_platform, "get_free_memory", lambda d: 8 << 30)
    monkeypatch.setattr(pipeline_vidu_s3, "build_avatar_audio", lambda wave, *a, **kw: wave)
    pipeline._encode_avatar_audio(torch.zeros(1, 2, 24_000), 0.5)
    assert pipeline.audio_vae.moves == []

    pipeline.dac_device = None
    pipeline.device = torch.device("cuda:0")
    pipeline._encode_avatar_audio(torch.zeros(1, 2, 24_000), 0.5)
    assert pipeline.audio_vae.moves == [pipeline.device, torch.device("cpu")]

    pipeline.audio_vae.moves.clear()
    pipeline.audio_vae._cpu_fallback = True
    pipeline._encode_avatar_audio(torch.zeros(1, 2, 24_000), 0.5)
    assert pipeline.audio_vae.moves == []

    from vllm_omni.diffusion.models.vidu_s3.conditioning import build_avatar_audio as real_build_avatar_audio

    dyn_dir = tmp_path / "dyn-oom"
    dyn_dir.mkdir()
    staged_pipe = ViduS3Pipeline(od_config=_config_for(dyn_dir, "avatar-mini"))
    staged_pipe.device = torch.device("cuda:0")
    staged_pipe.audio_vae = _AudioVAEDouble()
    staged_pipe.audio_vae.downsampling_ratio = 960
    dyn_attempts = []

    def _fail_twice(wave):
        dyn_attempts.append(staged_pipe.audio_vae.device)
        raise torch.OutOfMemoryError("always OOM")

    staged_pipe.audio_vae.encode = _fail_twice
    monkeypatch.setattr(pipeline_vidu_s3, "build_avatar_audio", real_build_avatar_audio)
    with pytest.raises(torch.OutOfMemoryError, match="always OOM"):
        staged_pipe._encode_avatar_audio(torch.zeros(1, 2, 24_000), 0.5)
    assert dyn_attempts == [torch.device("cuda:0"), torch.device("cpu")]
    assert staged_pipe.audio_vae.device == torch.device("cpu")
    assert getattr(staged_pipe.audio_vae, "_cpu_fallback", False) is False

    pro_dir = tmp_path / "pro-cfg"
    pro_dir.mkdir()
    pro_cfg = _config_for(pro_dir, "avatar-pro", DiffusionParallelConfig(tensor_parallel_size=4))
    pro_cfg.model_config["dac_device"] = "cuda:0"
    pro_pipe = ViduS3Pipeline(od_config=pro_cfg)
    pro_pipe.device = pro_pipe.text_encoder_device = _DeviceDouble("npu", 0)
    pro_pipe._load_avatar_audio()
    assert recorded["dac_device"] == torch.device("cuda:0")


@pytest.mark.parametrize(
    ("gen_type", "gen_idx", "te_type", "te_idx", "dac_override", "expected"),
    [
        ("npu", 0, "npu", 0, None, "te"),
        ("npu", 0, "npu", 1, None, "te"),
        ("npu", 0, "cpu", None, None, "cpu"),
        ("npu", 0, "npu", 0, ("npu", 0), "override"),
        ("npu", 0, "npu", 1, ("cpu", None), "cpu"),
        ("cuda", 0, "cuda", 0, None, "cpu"),
        ("cuda", 0, "cuda", 1, None, "te"),
        ("cuda", 0, "cuda", 0, ("cuda", 0), "override"),
        ("cuda", 0, "cuda", 1, ("cpu", None), "cpu"),
        ("musa", 0, "musa", 1, None, "te"),
        ("musa", 1, "npu", 1, None, "cpu"),
        ("npu", 0, "cuda", 0, None, "cpu"),
    ],
)
def test_resolve_avatar_dac_device(monkeypatch, gen_type, gen_idx, te_type, te_idx, dac_override, expected):
    monkeypatch.setattr("vllm_omni.platforms.npu.is_a5", lambda device: True)

    def _dev(dev_type: str, idx: int | None):
        return torch.device(dev_type) if idx is None else _DeviceDouble(dev_type, idx)

    gen, te = _dev(gen_type, gen_idx), _dev(te_type, te_idx)
    override = None if dac_override is None else _dev(*dac_override)
    resolved = pipeline_vidu_s3.resolve_avatar_dac_device(device=gen, text_encoder_device=te, dac_device=override)
    want = override if expected == "override" else (te if expected == "te" else torch.device("cpu"))
    assert resolved == want


@pytest.mark.parametrize(
    ("device_name", "expects_native"),
    [("Ascend910B4", True), ("Ascend910B2", True), ("Ascend950DT", False), ("Ascend910_9391", False)],
)
def test_npu_int8_dispatch(tmp_path, monkeypatch, device_name, expects_native):
    import sys

    from vllm_omni.diffusion.models.vidu_s3.kernels import gemm
    from vllm_omni.diffusion.models.vidu_s3.layers import Int8Linear
    from vllm_omni.platforms.npu.models import vidu_s3 as npu_vidu_s3

    called: list[str] = []

    def _native(flat, w, s, *, antiquant_group_size):
        called.append("native")
        assert w.is_contiguous() and s.is_contiguous() and s.dtype == torch.bfloat16
        return torch.zeros(flat.shape[0], w.shape[-1], dtype=torch.bfloat16)

    def _fallback(x, w, ws, **_kwargs):
        called.append("gemm")
        return torch.zeros((*x.shape[:-1], w.shape[0]), dtype=x.dtype)

    fake_torch_npu = SimpleNamespace(
        npu=SimpleNamespace(get_device_name=lambda d: device_name),
        npu_weight_quant_batchmatmul=_native,
    )
    monkeypatch.setitem(sys.modules, "torch_npu", fake_torch_npu)
    monkeypatch.setattr(gemm, "int8_linear", _fallback)

    container = torch.nn.Module()
    layer = Int8Linear(128, 64, group_size=64, bias=False)
    ineligible = Int8Linear(128, 16, group_size=64, bias=False)
    container.add_module("eligible", layer)
    container.add_module("ineligible", ineligible)

    before_bytes = sum(t.nbytes for t in layer.buffers())
    npu_vidu_s3.prepare_native_int8_weights(container, _DeviceDouble("npu", 0))
    if expects_native:
        assert layer._native_weight_t is not None and layer._native_weight_t.shape == (128, 64)
        assert layer._native_weight_scale is not None and layer._native_weight_scale.shape == (2, 64)
        assert layer.weight is None and layer.weight_scale is None
        assert sum(t.nbytes for t in layer.buffers()) < before_bytes
        layer.to("cpu")
        assert layer._native_weight_t.is_contiguous()
        assert layer(torch.zeros((0, 128), dtype=torch.bfloat16)).shape == (0, 64)
    else:
        assert layer._native_weight_t is None and layer._native_weight_scale is None
    assert ineligible._native_weight_scale is None

    layer(torch.zeros((2, 128), dtype=torch.bfloat16))
    assert called == ["native" if expects_native else "gemm"]

    ckpt = tmp_path / "model.safetensors.index.json"
    ckpt.write_text("{}")
    cache_dir = tmp_path / "ascend_g16"
    cache_dir.mkdir()
    (cache_dir / "manifest.json").write_text('{"schema": 0, "source_index_sha256": ""}')
    if expects_native:
        with pytest.raises(ValueError, match="Vidu G16 cache"):
            npu_vidu_s3.load_native_w4_cache(layer, ckpt, tp_rank=0, tp_size=1, device=_DeviceDouble("npu", 0))
    else:
        npu_vidu_s3.load_native_w4_cache(layer, ckpt, tp_rank=0, tp_size=1, device=_DeviceDouble("npu", 0))


@pytest.mark.parametrize(("free", "stage"), [(0, False), (None, False), (100 + 8 + 3, False), (100 + 8 + 4, True)])
def test_avatar_audio_vae_checks_headroom(od_config, monkeypatch, free, stage):
    pipeline = ViduS3Pipeline(od_config=od_config)
    pipeline.device = torch.device("cuda:1")
    pipeline.audio_vae = _AudioVAEDouble()
    cpu = torch.device("cpu")

    def get_free_memory(device):
        assert device == pipeline.device
        if free is None:
            raise RuntimeError("memory query failed")
        return free

    def build(wave, duration, audio_vae, speech_encoder, device):
        assert audio_vae.device == (pipeline.device if stage else cpu)
        assert device == pipeline.device
        return wave

    monkeypatch.setattr(pipeline_vidu_s3, "DAC_WORKING_BYTES", 100, raising=False)
    monkeypatch.setattr(pipeline_vidu_s3.current_omni_platform, "get_free_memory", get_free_memory)
    monkeypatch.setattr(pipeline_vidu_s3, "build_avatar_audio", build)
    wave = torch.zeros(1, 2, 24_000)
    assert pipeline._encode_avatar_audio(wave, 0.5) is wave
    assert pipeline.audio_vae.moves == ([pipeline.device, cpu] if stage else [])
    assert pipeline.audio_vae.device == cpu


@pytest.mark.parametrize("failure", ["transfer", "retry", "other"])
def test_avatar_audio_vae_retries_only_staged_oom(od_config, monkeypatch, failure):
    pipeline = ViduS3Pipeline(od_config=od_config)
    pipeline.device = torch.device("cuda:0")
    pipeline.audio_vae = _AudioVAEDouble()
    cpu = torch.device("cpu")
    encodes = []
    move = pipeline.audio_vae.to

    def transfer(device):
        move(device)
        if device == pipeline.device and failure in ("transfer", "retry"):
            raise torch.OutOfMemoryError("partial transfer")

    def build(wave, duration, audio_vae, speech_encoder, device):
        encodes.append(audio_vae.device)
        if failure == "other":
            raise RuntimeError("invalid audio")
        if failure == "retry":
            raise torch.OutOfMemoryError("speech encoder")
        assert device == pipeline.device
        return wave

    monkeypatch.setattr(pipeline_vidu_s3.current_omni_platform, "get_free_memory", lambda device: 8 << 30)
    monkeypatch.setattr(pipeline.audio_vae, "to", transfer)
    monkeypatch.setattr(pipeline_vidu_s3, "build_avatar_audio", build)
    wave = torch.zeros(1, 2, 24_000)
    if failure == "other":
        with pytest.raises(RuntimeError, match="invalid audio"):
            pipeline._encode_avatar_audio(wave, 0.5)
        assert encodes == [pipeline.device]
    elif failure == "retry":
        with pytest.raises(torch.OutOfMemoryError, match="speech encoder"):
            pipeline._encode_avatar_audio(wave, 0.5)
        assert encodes == [cpu]
    else:
        assert pipeline._encode_avatar_audio(wave, 0.5) is wave
        assert encodes == [cpu]
    assert pipeline.audio_vae.moves == [pipeline.device, cpu]
    assert pipeline.audio_vae.device == cpu


def test_avatar_audio_vae_staging_serializes_concurrent_calls(tmp_path, monkeypatch):
    import threading
    import time

    pipeline = ViduS3Pipeline(od_config=_config_for(tmp_path, "avatar-mini"))
    target_device = _DeviceDouble("musa", 0)
    pipeline.device = target_device
    pipeline.speech_encoder = object()
    active_calls = 0
    max_overlap = 0
    observed_devices: list[object] = []

    pipeline.audio_vae = _AudioVAEDouble()
    monkeypatch.setattr(pipeline_vidu_s3.current_omni_platform, "get_free_memory", lambda device: 8 << 30)

    def _fake_build(wave, duration, audio_vae, speech_encoder, device):
        nonlocal active_calls, max_overlap
        del wave, duration, speech_encoder, device
        active_calls += 1
        max_overlap = max(max_overlap, active_calls)
        time.sleep(0.01)
        observed_devices.append(audio_vae.device)
        active_calls -= 1
        return torch.zeros((1, 832, 33), dtype=torch.float32)

    monkeypatch.setattr(pipeline_vidu_s3, "build_avatar_audio", _fake_build)
    barrier = threading.Barrier(2)
    errors: list[BaseException] = []

    def _worker() -> None:
        try:
            barrier.wait()
            pipeline._encode_avatar_audio(torch.zeros((1, 2, 48_000)), 1.0)
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    assert max_overlap == 1
    assert observed_devices == [target_device, target_device]
    assert pipeline.audio_vae.device == torch.device("cpu")


def test_watermark_frames_matches_reference_and_accepts_inference_tensors():
    from PIL import ImageDraw, ImageFont

    from vllm_omni.diffusion.models.vidu_s3.utils import _WATERMARK_TEXT, watermark_frames

    def _reference_watermark(frames: torch.Tensor) -> torch.Tensor:
        if frames.ndim == 4:
            frames = frames.unsqueeze(0)
        width, height = frames.size(-1), frames.size(-2)
        size = max(18, width // 32)
        try:
            font = ImageFont.truetype("DejaVuSans.ttf", size=size)
        except OSError:
            font = ImageFont.load_default(size=size)
        left, top, right, bottom = font.getbbox(_WATERMARK_TEXT)
        mask = Image.new("L", (right - left + 1, bottom - top + 1))
        draw = ImageDraw.Draw(mask)
        draw.text((-left, -top), _WATERMARK_TEXT, font=font, fill=255)
        alpha = torch.from_numpy(np.array(mask)).to(device=frames.device, dtype=torch.float32).div_(255)
        pixels = frames.mul(0.5).add(0.5).clamp(0, 1)
        h, w = min(alpha.shape[0], height - 1), min(alpha.shape[1], width - 1)
        alpha = alpha[:h, :w]
        y, x = max(0, height - h - 10), max(0, width - w - 10)
        region = pixels[..., y : y + h, x : x + w]
        shadow = pixels[..., y + 1 : y + h + 1, x + 1 : x + w + 1]
        blend = alpha.to(pixels.dtype)
        shadow.mul_(1 - blend * 0.10)
        region.lerp_(torch.ones_like(alpha, dtype=pixels.dtype), blend * 0.15)
        return pixels.mul_(2.0).sub_(1.0)

    torch.manual_seed(0)
    with torch.inference_mode():
        src = torch.randn(1, 3, 2, 128, 192, dtype=torch.float32).mul_(1.2)
    out = watermark_frames(src)
    ref = _reference_watermark(src.clone())
    torch.testing.assert_close(out, ref, rtol=1e-6, atol=1e-6)


def test_cpu_refiner_affine_fallback_matches_formula():
    from vllm_omni.diffusion.models.vidu_s3.dense_refiner import refiner_affine

    torch.manual_seed(1)
    x = torch.randn(6, 1, 32, dtype=torch.bfloat16)
    res = torch.randn_like(x)
    scale = torch.randn(2, 1, 32, dtype=torch.float32)
    selector = torch.tensor([0, 0, 1, 1, 1, 0], dtype=torch.long)
    out = refiner_affine(x, scale, res, selector=selector)
    vals = x.float()
    expected = res + (vals * torch.rsqrt(vals.square().mean(-1, keepdim=True) + 1e-6) * scale[selector]).to(x.dtype)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.parametrize(("rocm", "expected"), [(True, False), (False, True)], ids=["rocm", "non_rocm"])
def test_dac_audio_vae_encode_disables_miopen_on_rocm(tmp_path, monkeypatch, rocm: bool, expected: bool) -> None:
    import json

    from safetensors.torch import save_file

    import vllm_omni.diffusion.models.vidu_s3.conditioning as conditioning
    from vllm_omni.diffusion.models.vidu_s3.conditioning import DacAudioVAE, DACEncoderWrapper

    enc_cfg = {"in_channels": 2, "latent_dim": 128, "d_model": 16, "strides": [4, 5, 6, 8]}
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "sample_rate": 48000,
                "downsampling_ratio": 960,
                "io_channels": 2,
                "latent_dim": 64,
                "norm_latents": False,
                "encoder": enc_cfg,
            }
        )
    )
    wrapper = DACEncoderWrapper(**enc_cfg)
    save_file(
        {f"encoder.{k}": v.contiguous() for k, v in wrapper.state_dict().items()},
        str(tmp_path / "model.safetensors"),
    )
    vae = DacAudioVAE(str(tmp_path), device="cpu")
    monkeypatch.setattr(conditioning, "current_omni_platform", SimpleNamespace(is_rocm=lambda: rocm))

    seen: list[bool] = []
    orig_forward = vae.encoder.forward

    def _spy_forward(x: torch.Tensor) -> torch.Tensor:
        seen.append(torch.backends.cudnn.enabled)
        return orig_forward(x)

    monkeypatch.setattr(vae.encoder, "forward", _spy_forward)
    before = torch.backends.cudnn.enabled
    out = vae.encode(torch.zeros((1, 2, 960), dtype=torch.float32))
    assert out.shape[1] == 64
    assert seen == [expected and before]
    assert torch.backends.cudnn.enabled == before


@pytest.mark.parametrize(
    ("variant", "parallel", "world_size", "expect_group"),
    [
        ("avatar-mini", DiffusionParallelConfig(ulysses_degree=1), 1, False),
        ("avatar-mini", DiffusionParallelConfig(ulysses_degree=2), 2, False),
        ("avatar-mini", DiffusionParallelConfig(ulysses_degree=2, vae_patch_parallel_size=2), 2, True),
        ("editing-mini", DiffusionParallelConfig(ulysses_degree=4, vae_patch_parallel_size=4), 4, True),
        ("avatar-mini", DiffusionParallelConfig(ulysses_degree=8, vae_patch_parallel_size=8), 8, True),
        # Pro shards its VAE over the TP group with vae_patch_parallel_size left at 1.
        ("avatar-pro", DiffusionParallelConfig(tensor_parallel_size=4), 4, True),
        ("editing-pro", DiffusionParallelConfig(tensor_parallel_size=4), 4, True),
    ],
)
def test_load_vae_selects_parallel_group_for_mini_and_pro(
    tmp_path, monkeypatch, variant: str, parallel: DiffusionParallelConfig, world_size: int, expect_group: bool
) -> None:
    pipe = ViduS3Pipeline(od_config=_config_for(tmp_path, variant, parallel))
    sentinel_group = object()
    fake_world = SimpleNamespace(world_size=world_size, device_group=sentinel_group)
    seen_groups: list[object] = []

    def _fake_codec(teacher, student, group=None, device=None):
        seen_groups.append(group)
        return SimpleNamespace(teacher=teacher, student=student, group=group, device=device)

    monkeypatch.setattr(pipe, "wan_vae_path", lambda: tmp_path / "Wan2.2_VAE.pth")
    monkeypatch.setattr(pipeline_vidu_s3, "get_world_group", lambda: fake_world)
    monkeypatch.setattr(pipeline_vidu_s3, "ViduS3VideoCodec", _fake_codec)

    pipe.load_vae()
    assert seen_groups == [sentinel_group if expect_group else None]


def test_pipeline_opts_out_of_the_registry_vae_patch_parallel_warning() -> None:
    # load_vae wires vae_patch_parallel_size into the codec, so the registry must not
    # warn on every multi-GPU Mini launch that the knob is ignored.
    assert ViduS3Pipeline.handles_vae_patch_parallel is True


@pytest.mark.parametrize("size", [2, 4, 8])
@pytest.mark.parametrize("pixel_hw", [(384, 688), (512, 512), (768, 1376)])
def test_vidu_s3_vae_spatial_sharding_matches_single_rank(monkeypatch, size: int, pixel_hw: tuple[int, int]) -> None:
    from vllm_omni.diffusion.models.vidu_s3 import vae as vae_mod

    h, w = pixel_hw
    codec = object.__new__(vae_mod.ViduS3VideoCodec)
    torch.nn.Module.__init__(codec)
    codec.group = None
    codec.vae = SimpleNamespace(_feat_map=None)
    codec.register_buffer("mean", torch.zeros(1, 48, 1, 1, 1, dtype=torch.float32), persistent=False)
    codec.register_buffer("inv_std", torch.ones(1, 48, 1, 1, 1, dtype=torch.float32), persistent=False)

    def _stub_encode_tile(pixels: torch.Tensor) -> torch.Tensor:
        return pixels[:, :1, :, ::16, ::16].expand(-1, 48, -1, -1, -1).contiguous()

    def _stub_decode_local(z_scaled: torch.Tensor) -> torch.Tensor:
        return z_scaled[:, :3].repeat_interleave(16, dim=-2).repeat_interleave(16, dim=-1).contiguous()

    monkeypatch.setattr(codec, "encode_tile", _stub_encode_tile)
    monkeypatch.setattr(codec, "decode_local", _stub_decode_local)

    gen = torch.Generator().manual_seed(17)
    pixels = torch.randn((1, 3, 1, h, w), generator=gen, dtype=torch.float32)
    latent = torch.randn((1, 48, 1, h // 16, w // 16), generator=gen, dtype=torch.float32)

    ref_latent = codec.encode(pixels, image=True)
    ref_pixels = codec.decode_chunk(latent)

    captured_shards: list[torch.Tensor] = []

    def _collect_encode_all_gather(parts, tensor, group=None):
        captured_shards.append(tensor.clone())
        for dst in parts:
            dst.copy_(tensor)

    monkeypatch.setattr(vae_mod.dist, "get_world_size", lambda g: size)
    codec.group = "fake_group"

    monkeypatch.setattr(vae_mod.dist, "all_gather", _collect_encode_all_gather)
    for rank in range(size):
        monkeypatch.setattr(vae_mod.dist, "get_rank", lambda g, r=rank: r)
        codec.encode(pixels, image=True)
    assert len(captured_shards) == size

    def _replay_all_gather(shards):
        def _fn(parts, tensor, group=None):
            for dst, src in zip(parts, shards, strict=True):
                dst.copy_(src)

        return _fn

    monkeypatch.setattr(vae_mod.dist, "all_gather", _replay_all_gather(captured_shards))
    monkeypatch.setattr(vae_mod.dist, "get_rank", lambda g: 0)
    sharded_latent = codec.encode(pixels, image=True)
    assert torch.equal(sharded_latent, ref_latent)

    decode_shards: list[torch.Tensor] = []
    monkeypatch.setattr(
        vae_mod.dist, "all_gather", lambda parts, tensor, group=None: decode_shards.append(tensor.clone())
    )
    for rank in range(size):
        monkeypatch.setattr(vae_mod.dist, "get_rank", lambda g, r=rank: r)
        codec.decode_chunk(latent)
    assert len(decode_shards) == size

    monkeypatch.setattr(vae_mod.dist, "all_gather", _replay_all_gather(decode_shards))
    monkeypatch.setattr(vae_mod.dist, "get_rank", lambda g: 0)
    sharded_pixels = codec.decode_chunk(latent)
    assert torch.equal(sharded_pixels, ref_pixels)


@pytest.mark.parametrize(
    ("size", "expected_path"),
    [(1, "encode_tiles"), (2, "encode_tiles"), (4, "encode_tile"), (8, "encode_tile")],
)
def test_vidu_s3_video_encode_tile_path_per_rank_count(monkeypatch, size: int, expected_path: str) -> None:
    # A 768x768 Editing source video crosses the seam-blended tiling threshold
    # (1376 * 224 pixels) on one rank and on a 2-way shard (416-pixel-wide halo
    # shards), but 4- and 8-way shards (224 and 128 pixels wide) fall below it
    # and encode each shard in one untiled call. Output seams therefore differ
    # between 1/2 ranks and 4/8 ranks; this pins which path each count takes.
    from vllm_omni.diffusion.models.vidu_s3 import vae as vae_mod

    codec = object.__new__(vae_mod.ViduS3VideoCodec)
    torch.nn.Module.__init__(codec)
    codec.vae = SimpleNamespace(_feat_map=None)
    codec.register_buffer("mean", torch.zeros(1, 48, 1, 1, 1, dtype=torch.float32), persistent=False)
    codec.register_buffer("inv_std", torch.ones(1, 48, 1, 1, 1, dtype=torch.float32), persistent=False)
    calls: list[str] = []

    def _stub(name: str):
        def _encode(pixels: torch.Tensor) -> torch.Tensor:
            calls.append(name)
            return pixels[:, :1, :, ::16, ::16].expand(-1, 48, -1, -1, -1).contiguous()

        return _encode

    monkeypatch.setattr(codec, "encode_tile", _stub("encode_tile"))
    monkeypatch.setattr(codec, "encode_tiles", _stub("encode_tiles"))
    pixels = torch.zeros((1, 3, 1, 768, 768), dtype=torch.float32)

    if size == 1:
        codec.group = None
        assert codec.encode(pixels).shape == (1, 48, 1, 48, 48)
    else:
        codec.group = "fake_group"
        monkeypatch.setattr(vae_mod.dist, "get_world_size", lambda g: size)

        def _all_gather(parts, tensor, group=None):
            for dst in parts:
                dst.copy_(tensor)

        monkeypatch.setattr(vae_mod.dist, "all_gather", _all_gather)
        for rank in range(size):
            monkeypatch.setattr(vae_mod.dist, "get_rank", lambda g, r=rank: r)
            assert codec.encode(pixels).shape == (1, 48, 1, 48, 48)
    assert calls == [expected_path] * size


def test_vidu_s3_mini_ulysses8_short_caption_and_kv_spec(tmp_path, monkeypatch) -> None:
    from vllm.platforms.interface import DeviceCapability

    from vllm_omni.diffusion.attention.selector import _cached_get_backend_cls
    from vllm_omni.diffusion.config import set_current_diffusion_config
    from vllm_omni.diffusion.data import AttentionConfig, AttentionSpec
    from vllm_omni.diffusion.models.vidu_s3 import dense_backbone
    from vllm_omni.diffusion.models.vidu_s3 import utils as vidu_utils
    from vllm_omni.diffusion.models.vidu_s3.dense_backbone import DenseBlock
    from vllm_omni.diffusion.models.vidu_s3.kernels.rope import RotaryPhases
    from vllm_omni.platforms import current_omni_platform

    pipe = ViduS3Pipeline(od_config=_config_for(tmp_path, "avatar-mini", DiffusionParallelConfig(ulysses_degree=8)))
    monkeypatch.setattr(
        pipeline_vidu_s3,
        "resolve_checkpoint",
        lambda path, sub: (
            {"num_attention_heads": 32, "hidden_size": 4096, "num_layers": 24, "caption_length": 256},
            path,
        ),
    )
    spec = pipe.ar_diffusion_kv_cache_spec()
    assert spec.num_kv_heads == 4

    monkeypatch.setattr(
        pipeline_vidu_s3,
        "resolve_checkpoint",
        lambda path, sub: (
            {"num_attention_heads": 20, "hidden_size": 2560, "num_layers": 24, "caption_length": 256},
            path,
        ),
    )
    with pytest.raises(ValueError, match="divisible"):
        pipe.ar_diffusion_kv_cache_spec()

    def _cpu_apply_rotary(x, phases, *, norm_weight=None, apply_norm=False, output_dtype=None, **_kwargs):
        res = x.to(output_dtype or x.dtype)
        if apply_norm:
            res = torch.nn.functional.rms_norm(res.float(), (res.shape[-1],), norm_weight.float(), eps=1e-6).to(
                res.dtype
            )
        return res

    monkeypatch.setenv("DIFFUSION_ATTENTION_BACKEND", "TORCH_SDPA")
    monkeypatch.setattr(
        type(current_omni_platform),
        "get_device_capability",
        classmethod(lambda cls, device_id=0: DeviceCapability(major=9, minor=0)),
    )
    monkeypatch.setattr(dense_backbone, "apply_rotary", _cpu_apply_rotary)
    _cached_get_backend_cls.cache_clear()
    od_config = OmniDiffusionConfig(
        model=str(tmp_path),
        diffusion_attention_config=AttentionConfig(default=AttentionSpec(backend="TORCH_SDPA")),
    )
    try:
        with set_current_diffusion_config(od_config):
            block = DenseBlock(
                64,
                8,
                128,
                avatar=True,
                last=False,
                quantized=False,
                dtype=torch.bfloat16,
                reference_embeddings=4,
            )
    finally:
        _cached_get_backend_cls.cache_clear()

    block.register_buffer("x_modulation", torch.ones(4, 4, 64, dtype=torch.bfloat16), persistent=False)
    block.register_buffer("a_modulation", torch.ones(4, 64, dtype=torch.bfloat16), persistent=False)
    block.register_buffer("c_modulation", torch.ones(4, 64, dtype=torch.bfloat16), persistent=False)

    gen = torch.Generator().manual_seed(23)
    caption = torch.randn((3, 64), generator=gen, dtype=torch.bfloat16)
    audio = torch.randn((4, 64), generator=gen, dtype=torch.bfloat16)
    audio_rope = RotaryPhases(torch.ones(4, 2), torch.zeros(4, 2), (2,))
    ref_cap, ref_audio, _, ref_cond, _ = block.prepare_conditions(
        caption, audio, None, [], audio_rope, None, None, None, (3,)
    )

    counts = (1, 1, 1, 0, 0, 0, 0, 0)
    monkeypatch.setattr("torch.distributed.get_world_size", lambda g: 8)
    monkeypatch.setattr(
        dense_backbone,
        "sequence_to_heads",
        lambda val, c, g: block.self_attention.c_qkv(block.norm(caption) * block.c_modulation[0])
        .unflatten(-1, (8, 3, 8))[:, block.self_attention.head_start : block.self_attention.head_start + 1]
        .contiguous(),
    )

    def _fake_heads_to_seq(out, c, g):
        rank = block.self_attention.head_start
        local = c[rank]
        return out.new_zeros((local, 8, out.shape[-1]))

    monkeypatch.setattr(dense_backbone, "heads_to_sequence", _fake_heads_to_seq)
    monkeypatch.setattr(dense_backbone, "gather_heads", lambda val, g: val.repeat(1, 8, 1))
    block.self_attention.cp_group = "fake_cp8"
    block.self_attention.local_heads = 1

    for rank in range(8):
        monkeypatch.setattr("torch.distributed.get_rank", lambda g, r=rank: r)
        block.self_attention.head_start = rank
        local_cap = vidu_utils.split_sequence(caption, "fake_cp8")
        assert local_cap.shape == (counts[rank], 64)
        out_cap, out_audio, _, cond, _ = block.prepare_conditions(
            local_cap, audio, None, [], audio_rope, None, None, None, counts
        )
        assert out_cap.shape == (counts[rank], 64)
        assert out_audio.shape == audio.shape
        assert torch.equal(cond.caption.key, ref_cond.caption.key[:, rank : rank + 1])
        assert torch.equal(cond.caption.value, ref_cond.caption.value[:, rank : rank + 1])
        assert ref_cap.shape == caption.shape
        assert ref_audio.shape == audio.shape


@pytest.mark.parametrize(("rank", "parts", "expected"), [(0, 4, 0), (1, 4, 1), (0, 3, [0, 0, 0, 1]), (2, 3, 1)])
def test_avatar_selector_preserves_audio_and_handles_split_boundary(monkeypatch, rank, parts, expected):
    from vllm_omni.diffusion.models.vidu_s3 import dense_refiner as ref

    monkeypatch.setattr(ref.dist, "get_world_size", lambda group: parts)
    monkeypatch.setattr(ref.dist, "get_rank", lambda group: rank)
    monkeypatch.setattr(ref, "video_rotary", lambda *a, **kw: "video")
    monkeypatch.setattr(ref, "temporal_rotary", lambda *a, **kw: "audio")
    model = SimpleNamespace(
        task="avatar",
        patch_embed=[SimpleNamespace(out_features=128)],
        num_heads=1,
        cp_group=object(),
        rope_interpolate_factor=1,
    )
    selector, video, audio = ref.ViduS3DenseRefiner.prepare_positions(
        model, torch.empty(1, 1, 4, 1, 3), torch.empty(1, 2, 3)
    )
    assert (selector.tolist() if isinstance(selector, torch.Tensor) else selector) == expected
    assert (video, audio) == ("video", "audio")


@pytest.mark.parametrize("scalar", [0, 1])
def test_avatar_selector_block_output_bytes(scalar):
    from vllm_omni.diffusion.models.vidu_s3 import dense_refiner as ref

    block = ref.RefinerBlock.__new__(ref.RefinerBlock)
    torch.nn.Module.__init__(block)
    block.x_modulation = torch.linspace(-0.75, 1.25, 2 * 4 * 128).view(2, 4, 128)
    block.self_attention = lambda video, audio, *_: (video, audio)
    block.x_mlp = torch.nn.Identity()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(17)
        final = ref.FinalLayer(128, 16)
    final.scale = torch.linspace(0.25, 1.25, 2 * 128).view(2, 128)
    model = SimpleNamespace(vidu_blocks=[block], final_layer=final)
    video = torch.linspace(-2, 2, 7 * 128, dtype=torch.bfloat16).view(1, 7, 128)
    indices = torch.full((video.size(1),), scalar, dtype=torch.long)
    reference = ref.ViduS3DenseRefiner._forward_blocks(model, video, None, indices, None, None)
    actual = ref.ViduS3DenseRefiner._forward_blocks(model, video, None, scalar, None, None)
    assert torch.equal(actual.view(torch.uint8), reference.view(torch.uint8))


def _load_avatar_npu_vae(monkeypatch, tmp_path, opt_in, decode, encode, vae):
    codec = torch.nn.Module()
    codec.vae = vae
    monkeypatch.setattr(pipeline_vidu_s3, "ViduS3VideoCodec", lambda *args, **kwargs: codec)
    monkeypatch.setattr(pipeline_vidu_s3, "current_omni_platform", _FakePlatform(npu=True))
    pipe = SimpleNamespace(
        device=SimpleNamespace(type="npu"),
        variant="mini",
        task="avatar",
        model_root=tmp_path,
        wan_vae_path=lambda: tmp_path,
        enable_vae_fast_path=opt_in is not False,
        od_config=SimpleNamespace(
            vae_fast_path=decode,
            vae_encode_fast_path=encode,
            model_config={} if opt_in is None else {"enable_vae_fast_path": opt_in},
            parallel_config=SimpleNamespace(vae_patch_parallel_size=1),
        ),
    )
    assert ViduS3Pipeline.load_vae(pipe) is codec


@pytest.mark.parametrize(
    ("opt_in", "decode", "encode"),
    [
        (None, "channels_last", "channels_last"),
        (False, "channels_last", "channels_last"),
        (True, "off", "off"),
        (True, "off", "channels_last"),
        (True, "channels_last", "off"),
        (True, "channels_last", "lossless"),
        (True, "lossless", "channels_last"),
        (True, "channels_last", "channels_last"),
    ],
)
def test_avatar_npu_vae_explicit_opt_in_and_component_switches(monkeypatch, tmp_path, opt_in, decode, encode):
    from vllm_omni.diffusion.distributed.autoencoders.wan_vae_fastpath import forwards, install

    vae = _tiny_vidu_wan_vae()
    _load_avatar_npu_vae(monkeypatch, tmp_path, opt_in, decode, encode, vae)
    for component, attr, level in (
        (vae.encoder, install.ENCODER_REPORT_ATTR, encode),
        (vae.decoder, install.REPORT_ATTR, decode),
    ):
        report = getattr(vae, attr, None)
        if opt_in is not True or level == "off":
            assert report is None and "forward" not in vars(component.conv_in)
            continue
        assert report is not None
        assert report.installed and report.level == level and not report.channels_last
        assert component.conv_in.weight.is_contiguous()
        cfg = getattr(component.conv_in, forwards.CFG_ATTR)
        assert cfg.single_frame_conv2d == (component is vae.encoder and level == "channels_last")
        assert cfg.implicit_spatial_padding == (component is vae.decoder and level == "channels_last")


@pytest.mark.parametrize("cached", [False, True])
def test_avatar_vae_convolutions_preserve_temporal_context(monkeypatch, tmp_path, cached):
    from unittest.mock import Mock

    vae = _tiny_vidu_wan_vae(dtype=torch.float32)
    _load_avatar_npu_vae(monkeypatch, tmp_path, True, "channels_last", "channels_last", vae)
    conv2d = Mock(wraps=torch.nn.functional.conv2d)
    monkeypatch.setattr(torch.nn.functional, "conv2d", conv2d)
    for conv in (vae.encoder.conv_in, vae.decoder.conv_in):
        for frames in (1, 3):
            x = torch.randn(1, conv.in_channels, frames, 6, 7)
            cache = torch.randn(1, conv.in_channels, 2, 6, 7) if cached else None
            expected = type(conv).forward(conv, x, cache)
            conv2d.reset_mock()
            actual = conv(x, cache)
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
            assert conv2d.call_count == int(conv is vae.encoder.conv_in and not cached and frames == 1)


@pytest.mark.parametrize("cached", [False, True])
def test_avatar_npu_vae_conv_out_preserves_verified_padding(monkeypatch, tmp_path, cached):
    from vllm_omni.diffusion.distributed.autoencoders.wan_vae_fastpath import forwards

    vae = _tiny_vidu_wan_vae(dtype=torch.float32)
    _load_avatar_npu_vae(monkeypatch, tmp_path, True, "channels_last", "off", vae)
    conv = vae.decoder.conv_out
    cfg = getattr(conv, forwards.CFG_ATTR)
    assert cfg.verify_spatial_padding and not cfg.implicit_spatial_padding
    assert getattr(vae.decoder.conv_in, forwards.CFG_ATTR).implicit_spatial_padding
    x = torch.randn(1, conv.in_channels, 1, 6, 7)
    cache = torch.randn(1, conv.in_channels, 2, 6, 7) if cached else None
    expected = type(conv).forward(conv, x, cache)
    torch.testing.assert_close(conv(x, cache), expected, atol=0, rtol=0)


@pytest.mark.parametrize("component", ["encoder", "decoder"])
def test_avatar_npu_vae_rollback_is_component_local(tmp_path, monkeypatch, component):
    from collections.abc import Callable

    from vllm_omni.diffusion.distributed.autoencoders.wan_vae_fastpath import forwards, install

    vae = _tiny_vidu_wan_vae()
    target = getattr(vae, component)
    conv = target.conv_in
    set_attr: Callable[..., None] = type(conv).__setattr__
    attempts = []

    def fail_binding(module, name, value):
        if module is conv and name == forwards.CFG_ATTR:
            attempts.append(name)
            raise RuntimeError("failed to install convolution")
        set_attr(module, name, value)

    monkeypatch.setattr(type(conv), "__setattr__", fail_binding)
    _load_avatar_npu_vae(monkeypatch, tmp_path, True, "channels_last", "channels_last", vae)
    assert attempts == [forwards.CFG_ATTR]
    assert install.is_installed(vae) == (component == "encoder")
    assert install.is_encoder_installed(vae) == (component == "decoder")
    for module in (target, conv):
        assert "forward" not in vars(module) and forwards.CFG_ATTR not in vars(module)


def test_avatar_npu_vae_default_disabled_and_warns_for_unsupported_variant(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(pipeline_vidu_s3, "current_omni_platform", _FakePlatform(npu=True))
    mini_dir = tmp_path / "mini"
    mini_dir.mkdir()
    mini_cfg = _config_for(mini_dir, "avatar-mini")
    mini_cfg.vae_fast_path = "channels_last"
    mini_cfg.vae_encode_fast_path = "channels_last"
    with caplog.at_level("WARNING"):
        mini_pipe = ViduS3Pipeline(od_config=mini_cfg)
    assert mini_pipe.enable_vae_fast_path is False
    assert "enable_vae_fast_path is False" in caplog.text

    caplog.clear()
    edit_dir = tmp_path / "edit"
    edit_dir.mkdir()
    edit_cfg = _config_for(edit_dir, "editing-mini")
    edit_cfg.model_config["enable_vae_fast_path"] = True
    edit_pipe = ViduS3Pipeline(od_config=edit_cfg)
    edit_pipe.device = _DeviceDouble("npu", 0)
    codec = torch.nn.Module()
    codec.vae = _tiny_vidu_wan_vae()
    monkeypatch.setattr(edit_pipe, "wan_vae_path", lambda: edit_dir)
    monkeypatch.setattr(pipeline_vidu_s3, "ViduS3VideoCodec", lambda *args, **kwargs: codec)
    with caplog.at_level("WARNING"):
        ViduS3Pipeline.load_vae(edit_pipe)
    assert "only supported for avatar-mini" in caplog.text
    assert not getattr(codec.vae, "_vllm_omni_wan_npu_fast_path", False)


def test_avatar_npu_vae_registered_provider_takes_precedence(tmp_path, monkeypatch):
    from unittest.mock import Mock

    from vllm_omni.diffusion import vae_fast_path as registry
    from vllm_omni.diffusion.distributed.autoencoders.wan_vae_fastpath import is_encoder_installed, is_installed

    config = _config_for(tmp_path, "avatar-mini")
    config.model_config["enable_vae_fast_path"] = True
    config.vae_fast_path = "channels_last"
    config.vae_encode_fast_path = "lossless"
    pipe = ViduS3Pipeline(od_config=config)
    pipe.device = _DeviceDouble("npu", 0)
    codec = torch.nn.Module()
    codec.vae = _tiny_vidu_wan_vae()
    monkeypatch.setattr(pipe, "wan_vae_path", lambda: tmp_path)
    monkeypatch.setattr(pipeline_vidu_s3, "ViduS3VideoCodec", lambda *args, **kwargs: codec)
    monkeypatch.setattr(pipeline_vidu_s3, "current_omni_platform", _FakePlatform(npu=True))
    install = Mock(return_value=SimpleNamespace(installed=True, reason=None))
    provider = SimpleNamespace(
        name="vidu_test_npu",
        matches=lambda vae: vae is codec.vae,
        supported=lambda ctx: ctx.platform.is_npu(),
        install=install,
    )
    registry.register_vae_fast_path(provider)
    try:
        assert pipe.load_vae() is codec
    finally:
        registry.unregister_vae_fast_path(provider.name)
    assert [call.args[1:3] for call in install.call_args_list] == [
        ("decoder", "channels_last"),
        ("encoder", "lossless"),
    ]
    assert not is_installed(codec.vae) and not is_encoder_installed(codec.vae)


def _tiny_vidu_wan_vae(*, dtype: torch.dtype = torch.bfloat16):
    from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_wan import OmniAutoencoderKLWan

    torch.manual_seed(0)
    return (
        OmniAutoencoderKLWan(
            base_dim=4,
            decoder_base_dim=4,
            z_dim=48,
            dim_mult=[1, 2, 4, 4],
            num_res_blocks=1,
            temperal_downsample=[False, True, True],
            is_residual=True,
            patch_size=2,
            in_channels=12,
            out_channels=12,
            scale_factor_temporal=4,
            scale_factor_spatial=16,
        )
        .to(dtype=dtype)
        .eval()
        .requires_grad_(False)
    )


class _FakePlatform:
    def __init__(
        self,
        *,
        cuda: bool = False,
        xpu: bool = False,
        musa: bool = False,
        npu: bool = False,
        rocm: bool = False,
    ):
        self._cuda = cuda
        self._xpu = xpu
        self._musa = musa
        self._npu = npu
        self._rocm = rocm

    def is_cuda(self) -> bool:
        return self._cuda

    def is_xpu(self) -> bool:
        return self._xpu

    def is_musa(self) -> bool:
        return self._musa

    def is_npu(self) -> bool:
        return self._npu

    def is_rocm(self) -> bool:
        return self._rocm


@pytest.mark.parametrize(
    ("decode_level", "encode_level"),
    [
        ("lossless", "lossless"),
        ("channels_last", "off"),
        ("off", "channels_last"),
        ("off", "off"),
    ],
)
def test_load_vae_applies_configured_vae_fast_paths(tmp_path, monkeypatch, decode_level: str, encode_level: str):
    from vllm_omni.diffusion.distributed.autoencoders.wan_vae_fastpath import (
        ENCODER_REPORT_ATTR,
        REPORT_ATTR,
        is_encoder_installed,
        is_installed,
    )
    from vllm_omni.diffusion.models.vidu_s3.vae import ViduS3VideoCodec

    root = _make_model_index(tmp_path, variants=("editing-mini",))
    monkeypatch.setattr(pipeline_vidu_s3, "get_local_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(pipeline_vidu_s3, "current_omni_platform", _FakePlatform(cuda=True))
    monkeypatch.setattr(ViduS3VideoCodec, "load_vae", lambda self, teacher, student: _tiny_vidu_wan_vae())

    pipe = ViduS3Pipeline(
        od_config=OmniDiffusionConfig(
            model=str(root),
            dtype=torch.bfloat16,
            enforce_eager=True,
            vae_fast_path=decode_level,
            vae_encode_fast_path=encode_level,
            model_config={"model_variant": "editing-mini"},
        )
    )
    monkeypatch.setattr(pipe, "wan_vae_path", lambda: tmp_path / "Wan2.2_VAE.pth")

    codec = pipe.load_vae()

    if decode_level == "off":
        assert not is_installed(codec.vae)
    else:
        assert is_installed(codec.vae)
        assert getattr(codec.vae, REPORT_ATTR).level == decode_level

    if encode_level == "off":
        assert not is_encoder_installed(codec.vae)
    else:
        assert is_encoder_installed(codec.vae)
        assert getattr(codec.vae, ENCODER_REPORT_ATTR).level == encode_level


@pytest.mark.parametrize(
    "platform",
    [_FakePlatform(npu=True), _FakePlatform(rocm=True)],
    ids=["npu", "rocm"],
)
def test_load_vae_skips_fast_path_on_unsupported_platform(tmp_path, monkeypatch, platform: _FakePlatform):
    from vllm_omni.diffusion.distributed.autoencoders.wan_vae_fastpath import (
        is_encoder_installed,
        is_installed,
    )
    from vllm_omni.diffusion.models.vidu_s3.vae import ViduS3VideoCodec

    root = _make_model_index(tmp_path, variants=("avatar-mini",))
    monkeypatch.setattr(pipeline_vidu_s3, "get_local_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(pipeline_vidu_s3, "current_omni_platform", platform)
    monkeypatch.setattr(ViduS3VideoCodec, "load_vae", lambda self, teacher, student: _tiny_vidu_wan_vae())

    pipe = ViduS3Pipeline(
        od_config=OmniDiffusionConfig(
            model=str(root),
            dtype=torch.bfloat16,
            enforce_eager=True,
            vae_fast_path="lossless",
            vae_encode_fast_path="lossless",
            model_config={"model_variant": "avatar-mini"},
        )
    )
    monkeypatch.setattr(pipe, "wan_vae_path", lambda: tmp_path / "Wan2.2_VAE.pth")

    codec = pipe.load_vae()
    assert not is_installed(codec.vae)
    assert not is_encoder_installed(codec.vae)


class _DummyWorldGroup:
    world_size = 1
    device_group = None


@pytest.mark.parametrize(
    ("model_variant", "step_execution", "ulysses_degree", "override", "expected_installed"),
    [
        ("editing-pro", False, 1, None, False),
        ("editing-mini", True, 1, None, False),
        ("editing-mini", False, 4, None, False),
        ("editing-mini", False, 4, True, True),
        ("editing-pro", True, 1, None, False),
        ("editing-pro", True, 1, True, True),
        ("editing-mini", False, 1, False, False),
    ],
)
def test_load_vae_keeps_fast_path_opt_in_for_pro_and_realtime(
    tmp_path,
    monkeypatch,
    model_variant: str,
    step_execution: bool,
    ulysses_degree: int,
    override: bool | None,
    expected_installed: bool,
):
    from vllm_omni.diffusion.distributed.autoencoders.wan_vae_fastpath import (
        is_encoder_installed,
        is_installed,
    )
    from vllm_omni.diffusion.models.vidu_s3.vae import ViduS3VideoCodec

    _, variant = model_variant.split("-", 1)
    root = _make_model_index(tmp_path, variants=(model_variant,))
    monkeypatch.setattr(pipeline_vidu_s3, "get_local_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(pipeline_vidu_s3, "current_omni_platform", _FakePlatform(cuda=True))
    monkeypatch.setattr(pipeline_vidu_s3, "get_world_group", lambda: _DummyWorldGroup())
    monkeypatch.setattr(ViduS3VideoCodec, "load_vae", lambda self, teacher, student: _tiny_vidu_wan_vae())

    model_cfg: dict = {"model_variant": model_variant}
    if override is not None:
        model_cfg["enable_vae_fast_path"] = override
    od_kwargs: dict = {
        "model": str(root),
        "dtype": torch.bfloat16,
        "enforce_eager": True,
        "vae_fast_path": "lossless",
        "vae_encode_fast_path": "lossless",
        "model_config": model_cfg,
    }
    if variant == "pro":
        od_kwargs["parallel_config"] = DiffusionParallelConfig(tensor_parallel_size=4)
    elif ulysses_degree > 1:
        od_kwargs["parallel_config"] = DiffusionParallelConfig(ulysses_degree=ulysses_degree)
    if step_execution:
        od_kwargs["step_execution"] = True
        od_kwargs["streaming_output"] = True
        od_kwargs["engine_backend"] = pipeline_vidu_s3.AR_ENGINE

    pipe = ViduS3Pipeline(od_config=OmniDiffusionConfig(**od_kwargs))
    assert pipe.enable_vae_fast_path is expected_installed
    monkeypatch.setattr(pipe, "wan_vae_path", lambda: tmp_path / "Wan2.2_VAE.pth")

    if step_execution and variant == "pro" and override is None:

        class StubBackbone(torch.nn.Module):
            def warm_up_gemm_tiles(self, *, dense_rows: int, expert_tokens: int) -> None:
                pass

        monkeypatch.setattr(pipe, "ensure_loaded", lambda: None)
        monkeypatch.setattr(pipe, "load_backbone", StubBackbone)
        monkeypatch.setattr(pipe, "load_refiner", lambda: torch.nn.Identity())
        monkeypatch.setattr(
            pipeline_vidu_s3.current_omni_platform,
            "get_device_memory",
            lambda device: (0, 80 * 1024**3),
            raising=False,
        )
        pipe.load_weights(())
        codec = pipe.vae
        assert codec is not None
    else:
        codec = pipe.load_vae()

    assert is_installed(codec.vae) is expected_installed
    assert is_encoder_installed(codec.vae) is expected_installed


@pytest.mark.parametrize("bad_value", ["true", 1, None])
def test_enable_vae_fast_path_rejects_non_bool(tmp_path, monkeypatch, bad_value):
    root = _make_model_index(tmp_path, variants=("editing-mini",))
    monkeypatch.setattr(pipeline_vidu_s3, "get_local_device", lambda: torch.device("cpu"))

    with pytest.raises(ValueError, match="model_config.enable_vae_fast_path must be a boolean"):
        ViduS3Pipeline(
            od_config=OmniDiffusionConfig(
                model=str(root),
                dtype=torch.bfloat16,
                enforce_eager=True,
                model_config={"model_variant": "editing-mini", "enable_vae_fast_path": bad_value},
            )
        )


@pytest.mark.parametrize(
    ("initial_internal_format", "initial_jit_compile", "fail"),
    [(True, True, False), (True, False, True), (False, False, False)],
)
@pytest.mark.parametrize(
    "entrypoint",
    ["load_weights", "forward", "prepare_encode", "encode_prompt", "denoise_step", "post_decode"],
)
def test_vidu_s3_npu_runtime_patches_scope_and_restore_settings(
    avatar_audio_pipeline,
    monkeypatch,
    initial_internal_format,
    initial_jit_compile,
    fail,
    entrypoint,
):
    import sys

    from vllm_omni.platforms.npu.models import vidu_s3 as npu_vidu_s3

    internal_writes: list[bool] = []
    jit_calls: list[bool] = []
    state = {"internal": initial_internal_format, "jit": initial_jit_compile}

    class _FakeConfig:
        @property
        def allow_internal_format(self) -> bool:
            return state["internal"]

        @allow_internal_format.setter
        def allow_internal_format(self, value: bool) -> None:
            internal_writes.append(value)
            state["internal"] = value

    def _set_compile_mode(*, jit_compile: bool) -> None:
        jit_calls.append(jit_compile)
        state["jit"] = jit_compile

    fake_npu = SimpleNamespace(
        config=_FakeConfig(),
        is_jit_compile_false=lambda: not state["jit"],
        set_compile_mode=_set_compile_mode,
    )
    fake_native = SimpleNamespace(_npu_getOption=lambda name: b"enable" if state["internal"] else b"disable")
    monkeypatch.setattr(torch, "npu", fake_npu, raising=False)
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(_C=fake_native))

    other = torch.nn.Linear(2, 2)
    other_forward = other.forward
    npu_vidu_s3.apply_vidu_s3_patches(other)
    assert other.forward == other_forward

    pipeline, _ = avatar_audio_pipeline
    observed: list[tuple[bool, bool]] = []

    def _stub(*args, **kwargs):
        observed.append((state["internal"], state["jit"]))
        if fail:
            raise RuntimeError("boom")
        return "ok"

    setattr(pipeline, entrypoint, _stub)
    npu_vidu_s3.apply_vidu_s3_patches(pipeline)
    wrapped = getattr(pipeline, entrypoint)
    npu_vidu_s3.apply_vidu_s3_patches(pipeline)
    assert getattr(pipeline, entrypoint) is wrapped
    assert state == {"internal": initial_internal_format, "jit": initial_jit_compile}
    assert internal_writes == [] and jit_calls == []

    target = pipeline if entrypoint == "forward" else getattr(pipeline, entrypoint)
    if fail:
        with pytest.raises(RuntimeError, match="boom"):
            target()
    else:
        assert target() == "ok"

    assert observed == [(False, False)]
    assert state == {"internal": initial_internal_format, "jit": initial_jit_compile}
    if not initial_internal_format:
        assert internal_writes == []
    if not initial_jit_compile:
        assert jit_calls == []


def test_dac_audio_vae_loads_legacy_and_parametrized_weight_norm(tmp_path):
    import warnings

    from safetensors.torch import save_file

    from vllm_omni.diffusion.models.vidu_s3.conditioning import DacAudioVAE, DACEncoderWrapper

    enc_cfg = {"in_channels": 2, "latent_dim": 8, "d_model": 4, "strides": [2]}
    raw = {f"encoder.{k}": v.detach().clone() for k, v in DACEncoderWrapper(**enc_cfg).state_dict().items()}
    legacy = {
        (
            k
            if k.startswith("encoder.encoder.block.0.")
            else k.replace(".parametrizations.weight.original0", ".weight_g").replace(
                ".parametrizations.weight.original1", ".weight_v"
            )
        ): v
        for k, v in raw.items()
    }
    cfg = {"sample_rate": 48000, "downsampling_ratio": 2, "io_channels": 2, "latent_dim": 4, "encoder": enc_cfg}
    audio = torch.randn(1, 2, 32)
    outputs = []
    for name, weights in (("parametrized", raw), ("legacy", legacy)):
        ckpt = tmp_path / name
        ckpt.mkdir()
        (ckpt / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        save_file(weights, str(ckpt / "model.safetensors"))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", FutureWarning)
            dac = DacAudioVAE(str(ckpt), device="cpu")
        assert not [w for w in caught if "weight_norm" in str(w.message)]
        outputs.append(dac.encode(audio))
    torch.testing.assert_close(outputs[0], outputs[1], atol=0.0, rtol=0.0)


def test_frames_to_host_rgb_rounds_to_nearest_uint8():
    frames = torch.tensor([-1.5, -1.0, 0.0, 1.0, 1.5], dtype=torch.float32).view(1, 5, 1, 1).expand(3, 5, 1, 1)
    rgb = pipeline_vidu_s3.frames_to_host_rgb(frames)
    assert rgb.shape == (5, 1, 1, 3) and rgb.dtype == np.uint8
    assert rgb[:, 0, 0, 0].tolist() == [0, 0, 128, 255, 255]


@pytest.mark.parametrize("avatar", [True, False])
def test_backbone_blocks_precompute_adaln(monkeypatch, avatar):
    from vllm_omni.diffusion.models.vidu_s3 import dense_backbone, moe_backbone
    from vllm_omni.diffusion.models.vidu_s3.layers import TimestepEmbedding, precompute_adaln

    monkeypatch.setattr(dense_backbone, "build_vidu_attention", lambda *a, **kw: torch.nn.Identity())
    monkeypatch.setattr(moe_backbone, "build_vidu_attention", lambda *a, **kw: torch.nn.Identity())
    dense_block = dense_backbone.DenseBlock(
        64, 4, 128, avatar=avatar, last=False, quantized=False, dtype=torch.bfloat16
    )
    moe_block = moe_backbone.MoEBlock(
        64,
        4,
        ffn=128,
        condition_ffn=128,
        num_experts=2,
        expert_hidden_size=64,
        top_k=1,
        reference_embeddings=4,
        avatar=avatar,
        first=False,
        last=False,
        quantized=False,
    )
    precompute_adaln(
        torch.device("cpu"),
        TimestepEmbedding(64, dtype=torch.bfloat16),
        (dense_block, moe_block),
        (0.0, 0.5),
    )
    for block in (dense_block, moe_block):
        assert block.x_modulation.shape == (2, 4, 64)
        assert block.c_modulation.shape == (4, 64)
        assert block.x_adamod is None and block.c_adamod is None and block.a_adamod is None
        if avatar:
            assert block.a_modulation.shape == (4, 64)
        else:
            assert not hasattr(block, "a_modulation")
