# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Request handling, sampling and registration of the released MAGI-2 pipeline (no weights needed)."""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MethodType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image

import vllm_omni.diffusion.models.magi2.references as references_module
from vllm_omni.diffusion.data import AttentionConfig, resolve_model_class_name
from vllm_omni.diffusion.model_metadata import get_diffusion_model_metadata
from vllm_omni.diffusion.models.magi2.configuration import (
    MAGI2_GENERATION_CONFIG,
    MAGI2_SIZES,
)
from vllm_omni.diffusion.models.magi2.data_proxy import Magi2References, Magi2Sequence
from vllm_omni.diffusion.models.magi2.modeling import AUDIO, TEXT, VIDEO
from vllm_omni.diffusion.models.magi2.pipeline import (
    _DENSE_WEIGHT_PATTERNS,
    _REQUIRED_CHECKPOINT_PATHS,
    MAGI2_AUDIO_SAMPLE_RATE,
    MAGI2_MODEL_ID,
    Magi2VideoPipeline,
    _base_transformer_config,
    _npu_sparse_attention_config,
    _RequestMedia,
    _resolve_checkpoint_root,
    _resolve_media,
    _resolve_seconds,
    _resolve_size,
    _use_reference_latent_scale,
    _validate_base_topology,
)
from vllm_omni.diffusion.models.magi2.prompt import prepare_prompt, render_markdown
from vllm_omni.diffusion.models.magi2.references import (
    MAX_REFERENCE_IMAGES,
    build_reference_groups,
    prepare_first_frame,
    prepare_reference_image,
    split_groups,
)
from vllm_omni.diffusion.models.magi2.sampler import (
    denoise,
    latent_lengths,
    output_frames,
    sample_noise,
    shifted_schedule,
)
from vllm_omni.diffusion.models.magi2.text_encoder import _reference_sdpa_backend
from vllm_omni.diffusion.registry import DiffusionModelRegistry
from vllm_omni.errors import OmniClientError
from vllm_omni.model_extras import get_video_generation_defaults
from vllm_omni.model_extras.registry import (
    get_extra_body_params,
    should_preserve_reference_image_size,
)

pytestmark = [pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.core_model]


@dataclass
class _SamplingStub:
    width: int | None = None
    height: int | None = None
    width_not_provided: bool = False
    height_not_provided: bool = False
    fps: float | None = None
    frame_rate: float | None = None
    resolved_frame_rate: float | None = None
    num_frames: int = 1
    num_inference_steps: int | None = None
    num_outputs_per_prompt: int = 1
    seed: int | None = 42
    generator: torch.Generator | list[torch.Generator] | None = None
    extra_args: dict[str, Any] = field(default_factory=dict)


@dataclass
class _RequestStub:
    prompts: list[Any]
    sampling_params: _SamplingStub
    num_reqs: int = 1


@dataclass
class _ParallelStub:
    pipeline_parallel_size: int = 1
    data_parallel_size: int = 1
    tensor_parallel_size: int = 1
    sequence_parallel_size: int = 8
    ulysses_degree: int = 8
    ring_degree: int = 1
    allgather_degree: int = 1
    cfg_parallel_size: int = 1
    vae_patch_parallel_size: int = 1
    text_encoder_tp_size: int = 1
    enable_expert_parallel: bool = False
    use_hsdp: bool = False


@dataclass
class _TopologyStub:
    parallel_config: _ParallelStub = field(default_factory=_ParallelStub)
    diffusion_attention_config: AttentionConfig = field(default_factory=AttentionConfig)
    diffusion_attention_schedule: object | None = None
    diffusion_kv_cache_dtype: str | None = None
    diffusion_offload_config: object = None
    enable_cpu_offload: bool = False
    enable_layerwise_offload: bool = False
    enable_distributed_layerwise_offload: bool = False
    dlo_use_allgather: bool = True
    dlo_resident_layers: int = 0
    dlo_host_registration_limit_gib: float = 0.0
    host_weight_runtime_mode: str = "disabled"
    pin_cpu_memory: bool = True
    quantization_config: object = None
    cache_backend: str = "none"
    enforce_eager: bool = True
    custom_pipeline_args: dict[str, object] = field(default_factory=dict)
    additional_config: dict[str, object] = field(default_factory=dict)


def _pipeline(monkeypatch) -> tuple[Magi2VideoPipeline, list[dict]]:
    pipe = Magi2VideoPipeline.__new__(Magi2VideoPipeline)
    nn.Module.__init__(pipe)
    pipe.deterministic = False
    pipe.enable_diffusion_pipeline_profiler = False
    pipe.max_seconds = 30.0
    calls: list[dict] = []

    def generate(_self, **kwargs):
        calls.append(kwargs)
        return np.zeros((2, 8, 12, 3), dtype=np.uint8), np.zeros((32, 2), dtype=np.float32)

    pipe._generate = MethodType(generate, pipe)
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda *_args, **_kwargs: None)
    return pipe, calls


def _request(prompt, **sampling_overrides):
    sampling = _SamplingStub()
    for key, value in sampling_overrides.items():
        setattr(sampling, key, value)
    return _RequestStub(prompts=[prompt], sampling_params=sampling)


def _checkpoint_tree(root, *, skip: tuple[str, ...] = ()) -> None:
    for relative in _REQUIRED_CHECKPOINT_PATHS:
        if relative in skip:
            continue
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()


# -- registration ---------------------------------------------------------------


def test_hub_id_and_local_layout_resolve_to_the_released_pipeline(tmp_path):
    assert resolve_model_class_name(MAGI2_MODEL_ID) == "Magi2VideoPipeline"
    assert resolve_model_class_name("https://huggingface.co/sand-ai/MAGI-2/tree/main") == "Magi2VideoPipeline"
    # The Preview keeps its own pipeline.
    assert resolve_model_class_name("sand-ai/MAGI-2-preview") == "Magi2Pipeline"

    _checkpoint_tree(tmp_path)
    assert resolve_model_class_name(str(tmp_path)) == "Magi2VideoPipeline"
    assert DiffusionModelRegistry._try_load_model_cls("Magi2VideoPipeline") is Magi2VideoPipeline

    metadata = get_diffusion_model_metadata("Magi2VideoPipeline")
    assert metadata.final_output_type == "video"
    assert metadata.supports_multimodal_inputs
    assert metadata.supports_mixed_reference_inputs
    assert metadata.max_multimodal_image_inputs == MAX_REFERENCE_IMAGES + 1


def test_serving_defaults_follow_the_generation_config():
    cfg = MAGI2_GENERATION_CONFIG
    defaults = get_video_generation_defaults("Magi2VideoPipeline", None)
    assert (defaults.width, defaults.height) == MAGI2_SIZES["16:9"]
    assert (defaults.fps, defaults.num_frames, defaults.num_inference_steps) == (25.0, 250, cfg.num_inference_steps)
    # The clip length is the request's.
    assert defaults.duration_seconds is None
    portrait = get_video_generation_defaults("Magi2VideoPipeline", {"aspect_ratio": "9:16"})
    assert (portrait.width, portrait.height) == (720, 1280)
    half = get_video_generation_defaults("Magi2VideoPipeline", {"resolution": "540p", "fps": 12.5})
    assert (half.width, half.height, half.fps, half.num_frames) == (896, 512, 12.5, 125)
    assert half.duration_seconds is None
    with pytest.raises(ValueError, match="aspect_ratio"):
        get_video_generation_defaults("Magi2VideoPipeline", {"aspect_ratio": "2:1"})

    assert get_extra_body_params("Magi2VideoPipeline") == frozenset(
        {"seconds", "duration", "resolution", "aspect_ratio", "fps", "reference_groups", "first_frame", "deterministic"}
    )
    assert should_preserve_reference_image_size("Magi2VideoPipeline", model=None) is True


@pytest.mark.parametrize(
    ("subdir", "repo"),
    [("base", "sand-ai/MAGI-2"), ("turbo_vae", "sand-ai/MAGI-2-TurboVAED")],
)
def test_checkpoint_download_hint_for_missing_component(tmp_path, subdir, repo):
    missing = tuple(path for path in _REQUIRED_CHECKPOINT_PATHS if path.startswith(f"{subdir}/"))
    _checkpoint_tree(tmp_path, skip=missing)
    with pytest.raises(ValueError) as error:
        _resolve_checkpoint_root(str(tmp_path))
    commands = [line.strip() for line in str(error.value).splitlines() if line.strip().startswith("hf download ")]
    assert commands == [f"hf download {repo} --local-dir {tmp_path.resolve() / subdir}"]


def test_checkpoint_root_reports_what_is_missing_and_where_it_comes_from(tmp_path):
    with pytest.raises(ValueError, match="local checkpoint directory"):
        _resolve_checkpoint_root(MAGI2_MODEL_ID)

    _checkpoint_tree(tmp_path, skip=("ear_vae/pretrained_weight/ear_vae_44k.pyt",))
    with pytest.raises(ValueError, match=r"ear_vae_44k\.pyt[\s\S]*earlab/EAR_VAE"):
        _resolve_checkpoint_root(str(tmp_path))

    _checkpoint_tree(tmp_path)
    assert _resolve_checkpoint_root(str(tmp_path)) == str(tmp_path.resolve())


def test_dense_weight_patterns_leave_the_expert_banks_on_disk():
    from fnmatch import fnmatchcase

    def framework_loads(name: str) -> bool:
        return any(fnmatchcase(name, pattern) for pattern in _DENSE_WEIGHT_PATTERNS)

    for name in (
        "pre_adapter.video_embedder.bias",
        "post_adapter.final_linear_audio.weight",
        "block.layers.0.attention.sinks",
        "block.layers.3.mhc_attn.bias",
        "block.layers.3.mlp.moe_mlp.router.weight",
        "block.layers.3.mlp.moe_mlp.router.expert_bias",
    ):
        assert framework_loads(name), name
    for name in ("block.layers.3.mlp.moe_mlp.W_gate_up", "block.layers.3.mlp.moe_mlp.W_down"):
        assert not framework_loads(name), name


# -- topology -------------------------------------------------------------------


@pytest.mark.parametrize("degree", [1, 2, 4, 8])
def test_topology_accepts_sequence_parallel_degrees_that_divide_the_heads(degree):
    config = _TopologyStub(parallel_config=_ParallelStub(sequence_parallel_size=degree, ulysses_degree=degree))
    assert _validate_base_topology(config)[0] == degree


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"tensor_parallel_size": 3}, "key / value heads"),
        ({"cfg_parallel_size": 2}, "cfg_parallel_size=2"),
        ({"data_parallel_size": 2}, "data_parallel_size=2"),
        ({"enable_expert_parallel": True}, "enable_expert_parallel"),
        ({"text_encoder_tp_size": 3}, "text_encoder_tp_size=3"),
        ({"sequence_parallel_size": 8, "ulysses_degree": 4}, "sequence_parallel_size == ulysses_degree"),
        ({"sequence_parallel_size": 3, "ulysses_degree": 3}, "key / value heads"),
    ],
)
def test_topology_rejects_layouts_the_model_does_not_run_on(overrides, message):
    config = _TopologyStub(parallel_config=_ParallelStub(**overrides))
    with pytest.raises(ValueError, match=message):
        _validate_base_topology(config)


def _rainfusion(**options):
    return {"backend": "RAINFUSION_ATTN", "block_sparse": options}


@pytest.mark.parametrize(
    "options",
    [
        {"precision": "fp8"},
        {"bsa_backend": "cann"},
        {"sparse_type": "rf_v2", "precision": "mix"},
        {"sparsity": 1},
        {"start_step": 1},
        {"end_step": 1},
        {"skip_layers": "0-3"},
        {"image_sparsity": 0.5, "sparsity": 0},
    ],
)
def test_rf_rejects_unsupported_options(options):
    cfg = _TopologyStub(diffusion_attention_config=AttentionConfig(default=_rainfusion(**options)))
    with pytest.raises(ValueError, match="MAGI-2"):
        _npu_sparse_attention_config(cfg)


def test_rf_role_priority_and_defaults(monkeypatch):
    monkeypatch.setitem(sys.modules, "mindiesd", None)
    assert _npu_sparse_attention_config(_TopologyStub()) is None
    cfg = _TopologyStub(diffusion_attention_config=AttentionConfig(default="FLASH_ATTN"))
    assert _npu_sparse_attention_config(cfg) is None
    cfg.diffusion_attention_config = AttentionConfig(
        default=_rainfusion(precision="bf16", sparse_type="rf_v2", image_sparsity=0.5)
    )
    policy = _npu_sparse_attention_config(cfg)
    assert (policy.sparse_type, policy.inner_precise, policy.image_sparsity) == ("rf_v2", 0, 0.5)
    default = _rainfusion(precision="mix")
    cfg.diffusion_attention_config = AttentionConfig(default=default)
    policy = _npu_sparse_attention_config(cfg)
    assert (policy.precision, policy.sparsity, policy.inner_precise) == ("mix", 0.8, 6)
    cfg.diffusion_kv_cache_dtype = "fp8"
    with pytest.raises(ValueError, match="diffusion_kv_cache_dtype"):
        _npu_sparse_attention_config(cfg)
    cfg.diffusion_kv_cache_dtype = "auto"
    roles = {"self": _rainfusion(precision="bf16", sparsity=0)}
    cfg.diffusion_attention_config = AttentionConfig(default=default, per_role=roles)
    policy = _npu_sparse_attention_config(cfg)
    assert (policy.precision, policy.sparsity, policy.inner_precise) == ("bf16", 0, 0)
    assert policy.sparse_type == "rf_v2"
    cfg.diffusion_attention_config = AttentionConfig(default=default, per_role={"self": "FLASH_ATTN"})
    assert _npu_sparse_attention_config(cfg) is None


def test_rf_custom_attention_uses_default_role():
    from vllm_omni.diffusion.models.magi2 import modeling as model

    group = model.Magi2ParallelGroup(None, 1, 0)
    with torch.device("meta"):
        layer = model.Magi2Attention(model.Magi2Config(), 1, model.BaseParallel(group, group))
    attention = layer.packed_attention
    assert (attention.role, attention.role_category) == ("self", None)
    assert isinstance(attention.attention, model.Magi2AttentionKernel)
    assert attention.attn_backend is None


@pytest.mark.parametrize(
    "env,global_mode,compiling,expected",
    [("0", False, False, True), ("1", False, False, False), ("0", True, False, False), ("0", False, True, False)],
)
def test_rf_model_kernel_policy(monkeypatch, env, global_mode, compiling, expected):
    from vllm_omni.diffusion.models.magi2 import modeling as model

    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: compiling)
    monkeypatch.setenv("MAGI2_DETERMINISTIC", env)
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: global_mode)
    x = SimpleNamespace(device=SimpleNamespace(type="npu"), dtype=torch.bfloat16)
    assert model._npu_kernels_enabled() is expected
    assert model._use_npu_kernels(x) is expected


@pytest.mark.parametrize("precision,a5", [("bf16", False), ("mix", True)])
def test_rf_requires_compatible_backend_and_topology(monkeypatch, precision, a5):
    from vllm_omni.diffusion.models.magi2 import pipeline
    from vllm_omni.platforms import npu

    cfg = _TopologyStub(diffusion_attention_config=AttentionConfig(default=_rainfusion(precision=precision)))
    cfg.custom_pipeline_args.update(magi2_sparse_window=128)
    with pytest.raises(ValueError, match="pure Ulysses"):
        _validate_base_topology(cfg)
    del cfg.custom_pipeline_args["magi2_sparse_window"]
    monkeypatch.setattr(pipeline, "current_omni_platform", SimpleNamespace(is_npu=lambda: True))
    monkeypatch.setattr(npu, "is_a5", lambda: not a5)
    with pytest.raises(ValueError, match="Ascend 950"):
        _validate_base_topology(cfg)
    monkeypatch.setattr(npu, "is_a5", lambda: a5)
    cfg.enforce_eager = False
    with pytest.raises(ValueError, match="eager"):
        _validate_base_topology(cfg)
    cfg.enforce_eager = True
    assert _validate_base_topology(cfg)[0] == 8


@pytest.mark.parametrize("rp,ve", [(1, 1), (1, 8), (8, 1), (4, 2), (3, 2)])
def test_reference_sizes_share_the_existing_denoising_ranks(rp, ve):
    cfg = _TopologyStub(_ParallelStub(vae_patch_parallel_size=8, text_encoder_tp_size=2))
    cfg.custom_pipeline_args.update(magi2_reference_parallel_size=rp, magi2_vae_encoder_parallel_size=ve)
    assert _validate_base_topology(cfg)[0] == 8


@pytest.mark.parametrize("rp,ve", [(1, 3), (5, 2), (0, 1), (True, 1), (1, "2"), (1, 2.0), (-2, -2)])
def test_reference_sizes_reject_bad_types_and_impossible_groups(rp, ve):
    cfg = _TopologyStub()
    cfg.custom_pipeline_args.update(magi2_reference_parallel_size=rp, magi2_vae_encoder_parallel_size=ve)
    with pytest.raises(ValueError, match="reference"):
        _validate_base_topology(cfg)


def test_topology_rejects_ordinary_multirank_offload_and_unknown_quantization():
    with pytest.raises(ValueError, match="offload"):
        _validate_base_topology(_TopologyStub(enable_layerwise_offload=True))
    with pytest.raises(ValueError, match="quantization"):
        _validate_base_topology(_TopologyStub(quantization_config=object()))


# -- geometry, noise and sampling -------------------------------------------------


@pytest.mark.parametrize(
    ("seconds", "video", "audio", "frames"),
    [
        (10.0, 63, 431, 250),
        (5.0, 32, 218, 126),
        (30.0, 188, 1292, 750),
        (0.04, 1, 4, 2),
    ],
)
def test_latent_lengths_cover_the_requested_duration(seconds, video, audio, frames):
    assert latent_lengths(seconds) == (video, audio)
    assert output_frames(video) == frames
    assert frames / MAGI2_GENERATION_CONFIG.fps >= seconds
    with pytest.raises(ValueError):
        latent_lengths(0.0)


@pytest.mark.parametrize(
    ("seconds", "video", "audio", "frames"),
    [
        (0.08, 1, 4, 1),
        (0.08001, 2, 18, 5),
        (5.0, 17, 224, 65),
        (10.0, 32, 431, 125),
        (10.0 + 1e-9, 32, 431, 125),
        (10.0 + 1e-4, 33, 445, 129),
        (30.0, 95, 1299, 377),
    ],
)
def test_half_rate_latents_cover_the_decoded_clip_without_a_tail(seconds, video, audio, frames):
    cfg = replace(MAGI2_GENERATION_CONFIG, fps=12.5)
    assert latent_lengths(seconds, cfg) == (video, audio)
    assert output_frames(video, cfg) == cfg.decoded_frames(video) == frames


def test_noise_is_seeded_per_stream_on_the_host():
    video = sample_noise((1, 4, 2, 3), seed=42, stream="base_video")
    assert video.dtype == torch.float32 and video.device.type == "cpu"
    assert torch.equal(video, sample_noise((1, 4, 2, 3), seed=42, stream="base_video"))
    assert not torch.equal(video, sample_noise((1, 4, 2, 3), seed=42, stream="base_audio"))
    assert not torch.equal(video, sample_noise((1, 4, 2, 3), seed=43, stream="base_video"))

    digest = hashlib.sha256(b"42:base_video").digest()
    generator = torch.Generator("cpu").manual_seed(int.from_bytes(digest[:8], "little") & ((1 << 63) - 1))
    assert torch.equal(video, torch.randn((1, 4, 2, 3), generator=generator))


def test_denoise_is_euler_on_the_shifted_schedules_and_holds_the_first_frame():
    schedule = shifted_schedule(4, 7.0)
    assert schedule[0] == 1 and schedule[-1] == 0
    assert torch.allclose(schedule[2], torch.tensor(7.0 * 0.5 / (1 + 6 * 0.5)))

    video = torch.arange(2 * 3 * 2 * 2, dtype=torch.float32).reshape(2, 3, 2, 2)
    audio = torch.ones(5, 64)
    first_frame = torch.full((2, 1, 2, 2), -3.0)
    seen: list[tuple[torch.Tensor, float]] = []

    def velocity(video_x, video_t, audio_x, audio_t):
        seen.append((video_t.clone(), audio_t))
        assert torch.equal(video_x[:, :1], first_frame)
        return torch.ones_like(video_x), 2 * torch.ones_like(audio_x)

    steps: list[int] = []
    out_video, out_audio = denoise(
        velocity,
        video=video,
        audio=audio,
        first_frame=first_frame,
        steps=4,
        video_shift=7.0,
        audio_shift=3.0,
        on_step=steps.append,
    )
    assert steps == [0, 1, 2, 3]
    # The velocities are constant, so the Euler steps telescope to t_0 - t_N = 1.
    assert torch.equal(out_video[:, :1], first_frame)
    assert torch.allclose(out_video[:, 1:], video[:, 1:] - 1.0, atol=1e-5)
    assert torch.allclose(out_audio, audio - 2.0, atol=1e-5)
    video_schedule, audio_schedule = shifted_schedule(4, 7.0), shifted_schedule(4, 3.0)
    for index, (video_t, audio_t) in enumerate(seen):
        assert video_t[0] == 0
        assert torch.equal(video_t[1:], video_schedule[index].repeat(2))
        assert audio_t == pytest.approx(float(audio_schedule[index]))


def test_sequence_pads_with_text_rows_to_the_sequence_parallel_degree():
    cfg = MAGI2_GENERATION_CONFIG
    generator = torch.Generator().manual_seed(0)
    refs = Magi2References(
        audios=[torch.randn(7, 64, generator=generator), torch.randn(5, 64, generator=generator)],
        images=[torch.randn(48, 1, 2, 3, generator=generator)],
        videos=[torch.randn(48, 2, 2, 2, generator=generator)],
        audio_parents=[0, -1],
    )
    text = torch.randn(9, 5120, generator=generator).bfloat16()
    grid, audio_len = (3, 2, 4), 11
    sequence = Magi2Sequence(cfg, grid=grid, audio_len=audio_len, text=text, refs=refs, device="cpu", world_size=8)

    video_rows = 3 * 2 * 4
    valid = video_rows + audio_len + 9 + 7 + 5 + 6 + 8
    assert sequence.image_spans == [{"start": 56, "latent_shape": (2, 3)}]
    assert sequence.ref_video_spans == [{"start": 62, "latent_shape": (2, 2, 2)}]
    assert sequence.valid == valid
    assert sequence.total % 8 == 0 and 0 <= sequence.total - valid < 8
    padding = sequence.total - valid
    assert sequence.modality.shape == (sequence.total,)
    assert sequence.coords.shape[0] == sequence.total
    assert int((sequence.modality == VIDEO).sum()) == video_rows + 6 + 8
    assert int((sequence.modality == AUDIO).sum()) == audio_len + 7 + 5
    assert int((sequence.modality == TEXT).sum()) == 9 + padding
    # The text features follow the TEXT rows in order: the prompt, then zero rows for the padding.
    assert sequence.text.shape == (9 + padding, 5120)
    assert torch.equal(sequence.text[:9], text) and not sequence.text[9:].any()

    captured: dict[str, Any] = {}

    def model(x, text_rows, coords, modality, time_features, valid_rows):
        captured.update(x=x, time=time_features, valid=valid_rows)
        return torch.arange(x.shape[0], dtype=torch.float32)[:, None].expand(-1, 64).clone()

    video = torch.randn(48, *grid, generator=generator)
    audio = torch.randn(audio_len, 64, generator=generator)
    video_v, audio_v = sequence.forward(model, video, torch.tensor([0.0, 0.5, 0.5]), audio, 0.25)
    assert captured["valid"] == valid
    assert video_v.shape == video.shape and audio_v.shape == audio.shape
    assert torch.equal(audio_v[:, 0], torch.arange(video_rows, video_rows + audio_len, dtype=torch.float32))
    # Padding rows carry neither latents nor time features.
    assert not captured["x"][valid:].any() and not captured["time"][valid:].any()
    assert captured["time"].shape == (sequence.total, cfg.time_channel_dim)


@pytest.mark.parametrize("fps", [25.0, 12.5])
def test_generated_clock_and_reference_video_clock_are_independent(fps):
    cfg = replace(MAGI2_GENERATION_CONFIG, fps=fps)
    refs = Magi2References(videos=[torch.zeros(48, 3, 1, 1)])
    sequence = Magi2Sequence(cfg, grid=(3, 1, 1), audio_len=32, text=torch.zeros(2, 5120), refs=refs, device="cpu")
    span = 32 / 43.066
    step = (span - 1 / fps) / 2
    times = sequence.coords[:, 1]
    assert times[:3].tolist() == pytest.approx([0, 5 * (1 / fps + step * 0.5), 5 * (1 / fps + step * 1.5)])
    assert times[3].item() == pytest.approx(5 * span / 64)
    assert times[-3:].tolist() == pytest.approx([(span + 1) * 5 + delta for delta in (0, 1.2, 2.8)])


# -- prompt and media -------------------------------------------------------------


def test_render_sample_t2v_caption():
    sample = Path(__file__).resolve().parents[3] / "e2e/accuracy/magi2/inputs/sample_enhanced_t2v.json"
    rendered = prepare_prompt(sample.read_text(encoding="utf-8"))
    assert rendered.startswith("# global_layer\n")
    assert "Careful, it's still very hot." in rendered


def test_json_captions_are_rendered_to_markdown_and_text_is_kept():
    caption = {"global_caption": {"core_caption": "A fox.", "tags": ["snow", "wind"]}, "empty": "", "shots": [{"t": 1}]}
    rendered = render_markdown(caption)
    assert rendered == "# global_caption\n\ncore_caption:A fox.\n\ntags:snow | wind\n\n# shots\n\n## shots1\n\nt:1\n"
    assert prepare_prompt(json.dumps(caption)) == rendered
    assert prepare_prompt("A fox walks {slowly}.") == "A fox walks {slowly}."
    assert prepare_prompt('{"not json"') == '{"not json"'
    assert prepare_prompt("[1, 2]") == "[1, 2]"


def test_a_lone_image_is_the_first_frame_unless_groups_are_given():
    image = Image.new("RGB", (64, 48))
    assert _resolve_media({}, {}) == _RequestMedia()
    assert _resolve_media({"image": image}, {}).first_frame == 0
    assert _resolve_media({"image": [image]}, {"first_frame": False}).first_frame is None
    assert _resolve_media({"image": image}, {"reference_groups": [{"image": 0}]}).first_frame is None
    # Several images are references unless one is named as the first frame.
    assert _resolve_media({"image": [image, image]}, {}).first_frame is None
    assert _resolve_media({"image": [image, image]}, {"first_frame": 1}).first_frame == 1
    assert _resolve_media({"image": [image, image]}, {"first_frame": True}).first_frame == 0
    with pytest.raises(OmniClientError, match="first_frame"):
        _resolve_media({"image": [image]}, {"first_frame": 2})
    with pytest.raises(OmniClientError, match="first_frame"):
        _resolve_media({}, {"first_frame": 0})
    with pytest.raises(OmniClientError, match="timeline_guides"):
        _resolve_media({"timeline_guides": []}, {})


def test_reference_groups_order_the_request_media(tmp_path, monkeypatch):
    images = [Image.new("RGB", (64, 48), color) for color in ("red", "green", "blue")]
    videos = [str(tmp_path / "a.mp4"), str(tmp_path / "b.mp4")]
    audios = [str(tmp_path / "voice.wav")]
    for path in (*videos, *audios):
        open(path, "wb").close()
    monkeypatch.setattr(references_module, "media_seconds", lambda _path: 5.0)
    monkeypatch.setattr(references_module, "video_has_audio", lambda path: path.endswith("a.mp4"))

    # Default order: images, then videos with their own soundtrack (when they have one), then audios.
    groups = build_reference_groups(images, videos, audios, first_frame=1)
    assert [sorted(group) for group in groups] == [
        ["image"],
        ["image"],
        ["audio", "own_track", "video"],
        ["video"],
        ["audio"],
    ]
    assert groups[0]["image"] is images[0] and groups[1]["image"] is images[2]
    ref_images, ref_videos, ref_audios, parents, own_track = split_groups(groups)
    assert (len(ref_images), ref_videos, ref_audios) == (2, videos, [videos[0], audios[0]])
    assert (parents, own_track) == ([0, -1], [True, False])

    spec = [{"video": 1, "audio": 0}, {"image": 2}, {"video": 0}, {"image": 0}, {"image": 1}]
    groups = build_reference_groups(images, videos, audios, json.dumps(spec))
    assert groups[0] == {"video": videos[1], "audio": audios[0], "own_track": False}
    assert groups[1]["image"] is images[2] and groups[2] == {"video": videos[0]}

    with pytest.raises(OmniClientError, match="unused"):
        build_reference_groups(images, videos, audios, [{"image": 0}])
    with pytest.raises(OmniClientError, match="more than once"):
        build_reference_groups(images, [], [], [{"image": 0}, {"image": 0}, {"image": 1}, {"image": 2}])
    with pytest.raises(OmniClientError, match="first frame"):
        build_reference_groups(images, [], [], [{"image": 0}, {"image": 1}, {"image": 2}], first_frame=0)
    with pytest.raises(OmniClientError, match="carries 3 image"):
        build_reference_groups(images, [], [], [{"image": 3}])
    with pytest.raises(OmniClientError, match="image, a video"):
        build_reference_groups(images, videos, audios, [{"image": 0, "audio": 0}])
    with pytest.raises(OmniClientError, match="media files"):
        build_reference_groups([], [images], [])
    with pytest.raises(OmniClientError, match="does not exist"):
        build_reference_groups([], [str(tmp_path / "missing.mp4")], [])


def test_reference_limits_are_enforced(tmp_path, monkeypatch):
    clip = str(tmp_path / "clip.mp4")
    open(clip, "wb").close()
    monkeypatch.setattr(references_module, "video_has_audio", lambda _path: False)
    monkeypatch.setattr(references_module, "media_seconds", lambda _path: 31.0)
    with pytest.raises(OmniClientError, match=r"2-30 s each"):
        build_reference_groups([], [clip], [])
    images = [Image.new("RGB", (16, 16))] * (MAX_REFERENCE_IMAGES + 1)
    with pytest.raises(OmniClientError, match="at most 50 reference images"):
        build_reference_groups(images, [], [])


def test_image_preparation_matches_the_latent_grid():
    wide = Image.new("RGB", (1000, 300), "white")
    first = prepare_first_frame(wide, 1280, 720)
    assert first.shape == (720, 1280, 3) and first.dtype == np.uint8

    reference = prepare_reference_image(wide)
    assert reference.ndim == 4 and reference.shape[0] == 1 and reference.dtype == np.uint8
    height, width = reference.shape[1:3]
    assert height % 16 == 0 and width % 16 == 0
    # Letterbox bars end on 16 px VAE cells.
    rows = np.flatnonzero(reference[0].any(axis=(1, 2)))
    assert rows[0] % 16 == 0 and (rows[-1] + 1) % 16 == 0


def test_wan_vae_scale_is_the_reference_fp32_reciprocal():
    from vllm_omni.diffusion.models.lance.wan_vae import _WAN22_LATENT_STD

    vae = nn.Module()
    rounded_from_fp64 = torch.tensor([1.0 / std for std in _WAN22_LATENT_STD], dtype=torch.float32)
    vae.register_buffer("_latent_inv_std", rounded_from_fp64.clone())

    _use_reference_latent_scale(vae)

    reference = 1.0 / torch.tensor(_WAN22_LATENT_STD, dtype=torch.float32)
    assert torch.equal(vae._latent_inv_std, reference)
    # The two reciprocals differ on some channels: the reason for the override.
    assert not torch.equal(reference, rounded_from_fp64)


def test_text_encoder_restores_the_attention_backend():
    with _reference_sdpa_backend(torch.device("cpu")):
        pass
    before = torch.backends.cuda.cudnn_sdp_enabled()
    try:
        torch.backends.cuda.enable_cudnn_sdp(False)
        with _reference_sdpa_backend(torch.device("cuda")):
            assert torch.backends.cuda.cudnn_sdp_enabled()
        assert not torch.backends.cuda.cudnn_sdp_enabled()
    finally:
        torch.backends.cuda.enable_cudnn_sdp(before)


# -- request resolution -----------------------------------------------------------


def test_size_follows_the_aspect_ratio():
    assert _resolve_size(_SamplingStub(), {}) == ("16:9", 1280, 720)
    assert _resolve_size(_SamplingStub(width=832, height=1120), {}) == ("3:4", 832, 1120)
    assert _resolve_size(_SamplingStub(), {"aspect_ratio": "21:9"}) == ("21:9", 1472, 640)
    auto = _SamplingStub(width=1280, height=720, width_not_provided=True, height_not_provided=True)
    assert _resolve_size(auto, {"aspect_ratio": "9:16"}) == ("9:16", 720, 1280)
    assert _resolve_size(auto, {"resolution": "540p"}) == ("16:9", 896, 512)
    with pytest.raises(OmniClientError, match="generates 720x1280"):
        _resolve_size(_SamplingStub(width=960, height=960), {"aspect_ratio": "9:16"})
    with pytest.raises(OmniClientError, match="Unsupported MAGI-2 size 960x540"):
        _resolve_size(_SamplingStub(width=960, height=540), {})
    with pytest.raises(OmniClientError, match="generates 896x512"):
        _resolve_size(_SamplingStub(width=1280, height=720), {"resolution": "540p"})
    with pytest.raises(OmniClientError, match="resolution"):
        _resolve_size(_SamplingStub(), {"resolution": "272p"})
    with pytest.raises(OmniClientError, match="Unsupported MAGI-2 aspect ratio"):
        _resolve_size(_SamplingStub(), {"aspect_ratio": "2:1"})
    with pytest.raises(OmniClientError, match="together"):
        _resolve_size(_SamplingStub(width=1280), {})


@pytest.mark.parametrize(
    ("aspect", "width", "height"),
    [
        ("16:9", 896, 512),
        ("9:16", 512, 896),
        ("4:3", 832, 624),
        ("3:4", 624, 832),
        ("1:1", 720, 720),
        ("21:9", 1120, 480),
    ],
)
def test_540p_size_can_be_selected_or_inferred(aspect, width, height):
    size = _SamplingStub(width=width, height=height)
    expected = (aspect, width, height)
    assert _resolve_size(_SamplingStub(), {"resolution": "540p", "aspect_ratio": aspect}) == expected
    assert _resolve_size(size, {}) == expected
    assert _resolve_size(size, {"resolution": "540p"}) == expected
    assert _resolve_size(size, {"aspect_ratio": aspect}) == expected


def test_duration_comes_from_seconds_or_the_frame_count():
    assert _resolve_seconds(_SamplingStub(), {}, 30.0) == 10.0
    assert _resolve_seconds(_SamplingStub(num_frames=125), {}, 30.0) == 5.0
    assert _resolve_seconds(_SamplingStub(num_frames=125, fps=12.5), {}, 30.0) == 10.0
    assert _resolve_seconds(_SamplingStub(num_frames=377, fps=12.5), {}, 30.0) == 30.0
    with pytest.raises(OmniClientError, match="at most 30 s"):
        _resolve_seconds(_SamplingStub(num_frames=378, fps=12.5), {}, 30.0)
    assert _resolve_seconds(_SamplingStub(num_frames=250), {"duration": 6}, 30.0) == 6.0
    assert _resolve_seconds(_SamplingStub(), {"seconds": "7.5", "duration": 6}, 30.0) == 7.5
    for value in (0, -1, float("nan"), "long"):
        with pytest.raises(OmniClientError, match="duration"):
            _resolve_seconds(_SamplingStub(), {"seconds": value}, 30.0)
    with pytest.raises(OmniClientError, match="at most 30 s"):
        _resolve_seconds(_SamplingStub(), {"seconds": 31}, 30.0)


def test_forward_uses_the_released_defaults(monkeypatch):
    pipe, calls = _pipeline(monkeypatch)
    result = pipe(_request("A fox walks through snow"))

    call = calls[0]
    assert call["prompt"] == "A fox walks through snow"
    assert call["media"] == _RequestMedia()
    assert (call["width"], call["height"], call["seconds"]) == (1280, 720, 10.0)
    assert (call["steps"], call["seed"]) == (16, 42)
    assert result.output["payload"]["video"].shape == (2, 8, 12, 3)
    assert result.output["metadata"]["video"]["fps"] == 25.0
    assert result.output["metadata"]["audio"]["sample_rate"] == MAGI2_AUDIO_SAMPLE_RATE == 44_100
    assert result.stage_durations["magi2_e2e"] >= 0
    assert result.peak_memory_mb == 0.0


@pytest.mark.parametrize("field", ["fps", "frame_rate", "resolved_frame_rate", "extra_args"])
def test_forward_keeps_fractional_fps_local_to_the_request(monkeypatch, field):
    pipe, calls = _pipeline(monkeypatch)
    rate: dict[str, object] = {field: 12.5} if field != "extra_args" else {"extra_args": {"fps": 12.5}}
    result = pipe(_request("snow", width=896, height=512, num_frames=125, **rate))
    assert result.output["metadata"]["video"] == {"fps": 12.5, "frame_counts": [2]}
    assert calls[0]["seconds"] == 10 and calls[0]["fps"] == 12.5
    assert pipe(_request("sun")).output["metadata"]["video"]["fps"] == 25


def test_fractional_single_frame_uses_duration_alias_with_null_seconds(monkeypatch):
    pipe, calls = _pipeline(monkeypatch)
    extra = {"duration": 0.05, "seconds": None, "resolution": "540p", "aspect_ratio": "16X9"}
    pipe(_request("snow", frame_rate=12.5, num_frames=1, extra_args=extra))
    assert (calls[0]["width"], calls[0]["height"], calls[0]["seconds"]) == (896, 512, 0.05)


def test_execution_metrics_count_actual_video_and_stereo_frames():
    from vllm_omni.diffusion.output_formatter import format_diffusion_outputs, normalize_diffusion_postprocess_output
    from vllm_omni.diffusion.request import OmniDiffusionRequest
    from vllm_omni.engine.stage_pool import StagePool
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams
    from vllm_omni.metrics.execution import diffusion_facts

    audio = np.zeros((46_080, 2), dtype=np.float32)
    result = Magi2VideoPipeline._output(np.zeros((26, 8, 12, 3), dtype=np.uint8), audio)
    request = OmniDiffusionRequest(
        prompt="snow", request_id="clip", sampling_params=OmniDiffusionSamplingParams(num_frames=250)
    )
    outputs = format_diffusion_outputs(
        request=request,
        od_config=SimpleNamespace(model_class_name="Magi2VideoPipeline"),
        diffusion_output=result,
        output_data=result.output,
        postprocess_output=normalize_diffusion_postprocess_output(result.output),
    )
    pool = StagePool(0, SimpleNamespace(final_output_type="video"))
    pool.record_output_timestamps(outputs, output_ts=10.0)
    metrics = pool.build_stage_metrics(outputs, submit_ts=9.0, request_timestamp=8.0, replica_id=0)

    assert diffusion_facts(request, result, outputs)["num_frames"] == 26
    assert metrics.audio_generated_frames == 46_080
    assert metrics.audio_sample_rate == 44_100
    assert metrics.audio_duration_s == pytest.approx(46_080 / 44_100)


def test_forward_maps_an_image_to_video_request(monkeypatch):
    pipe, calls = _pipeline(monkeypatch)
    image = Image.new("RGB", (64, 48))
    caption = {"global_caption": {"core_caption": "A fox."}}
    pipe(
        _request(
            {"prompt": json.dumps(caption), "multi_modal_data": {"image": image}},
            width=1280,
            height=720,
            width_not_provided=True,
            height_not_provided=True,
            fps=25.0,
            num_frames=250,
            num_inference_steps=8,
            seed=7,
            extra_args={"aspect_ratio": "1:1", "duration": 4},
        )
    )
    call = calls[0]
    assert call["prompt"] == render_markdown(caption)
    assert call["media"].images == [image] and call["media"].first_frame == 0
    assert (call["width"], call["height"], call["seconds"], call["steps"], call["seed"]) == (960, 960, 4.0, 8, 7)


@pytest.mark.parametrize(
    ("prompt", "overrides", "message"),
    [
        ("", {}, "non-empty prompt"),
        ("a", {"fps": 24.0}, "fps must be 25 or 12.5"),
        ("a", {"fps": float("nan")}, "fps"),
        ("a", {"fps": 25, "frame_rate": 12.5}, "must agree"),
        ("a", {"fps": 25, "extra_args": {"fps": 12.5}}, "must agree"),
        ("a", {"num_inference_steps": 0}, "steps must be positive"),
        ("a", {"num_outputs_per_prompt": 2}, "exactly one output"),
        ("a", {"extra_args": {"seconds": 45}}, "at most 30 s"),
        ("a", {"extra_args": {"deterministic": True}}, "fixed at worker startup"),
        (["a"], {}, "Unsupported MAGI-2 prompt type"),
    ],
)
def test_forward_rejects_invalid_requests_before_generation(monkeypatch, prompt, overrides, message):
    pipe, calls = _pipeline(monkeypatch)
    with pytest.raises(OmniClientError, match=message):
        pipe(_request(prompt, **overrides))
    assert not calls


def test_forward_rejects_batches(monkeypatch):
    pipe, calls = _pipeline(monkeypatch)
    request = _request("a")
    request.num_reqs = 2
    with pytest.raises(OmniClientError, match="one request at a time"):
        pipe(request)
    assert not calls


def test_a_request_rank_zero_cannot_encode_fails_with_its_own_error():
    pipe = Magi2VideoPipeline.__new__(Magi2VideoPipeline)
    nn.Module.__init__(pipe)
    pipe._is_output_rank = True
    pipe._broadcast_object = lambda value: value

    def encode(_self, *_args):
        raise OmniClientError("MAGI-2 reference video file does not exist: clip.mp4")

    pipe._encode_conditions = MethodType(encode, pipe)
    with pytest.raises(OmniClientError, match="clip.mp4"):
        pipe._shared_conditions("a", _RequestMedia(), 1280, 720)

    # A rank that only receives the failure raises the same kind of error.
    pipe._is_output_rank = False
    pipe._broadcast_object = lambda _value: {"error": "bad reference", "client_error": True}
    with pytest.raises(OmniClientError, match="bad reference"):
        pipe._shared_conditions("a", _RequestMedia(), 1280, 720)
    pipe._broadcast_object = lambda _value: {"error": "encoder failed", "client_error": False}
    with pytest.raises(RuntimeError, match="encoder failed"):
        pipe._shared_conditions("a", _RequestMedia(), 1280, 720)


def test_pipeline_rejects_unknown_initialization_arguments():
    with pytest.raises(TypeError, match="Unexpected MAGI-2 pipeline initialization"):
        Magi2VideoPipeline(object(), unexpected=True)


def test_turbo_vae_parallel_and_text_tp_cover_their_groups():
    config = _TopologyStub(_ParallelStub(vae_patch_parallel_size=4, text_encoder_tp_size=8))
    assert _validate_base_topology(config)[0] == 8
    config.custom_pipeline_args = {"magi2_video_decoder": "wan"}
    with pytest.raises(ValueError, match="turbo"):
        _validate_base_topology(config)
    config.custom_pipeline_args = {}
    config.parallel_config.text_encoder_tp_size = 3
    with pytest.raises(ValueError, match="text_encoder_tp_size"):
        _validate_base_topology(config)
    config.parallel_config = _ParallelStub(ulysses_degree=4, ring_degree=2)
    config.custom_pipeline_args = {"magi2_sparse_window": 1024}
    with pytest.raises(ValueError, match="block-local"):
        _validate_base_topology(config)


def test_base_moe_chunk_rows_are_per_pipeline():
    cfg = _TopologyStub(custom_pipeline_args={"magi2_dlo_cache_gib": 16, "magi2_moe_chunk_rows": 128})
    assert _base_transformer_config(cfg).moe.chunk_rows == 128
    cfg.custom_pipeline_args["magi2_moe_chunk_rows"] = 0
    assert _base_transformer_config(cfg).moe.chunk_rows == 0
    assert _base_transformer_config(_TopologyStub()).moe.chunk_rows == 250_000


@pytest.mark.parametrize("rows", [-1, True, 1.5, "128", None])
def test_base_rejects_invalid_moe_chunk_rows(rows):
    with pytest.raises(ValueError, match="magi2_moe_chunk_rows"):
        _base_transformer_config(_TopologyStub(custom_pipeline_args={"magi2_moe_chunk_rows": rows}))


@pytest.mark.parametrize("template", [None, "processor template"])
def test_base_encoder_prefers_processor_template_and_falls_back_to_tokenizer(monkeypatch, template):
    from transformers import AutoProcessor, Qwen3_5Model

    from vllm_omni.diffusion.models.magi2.text_encoder import Magi2TextEncoder

    processor = SimpleNamespace(chat_template=template, tokenizer=SimpleNamespace(chat_template="tokenizer template"))
    qwen = nn.Module()
    qwen.config = SimpleNamespace(text_config=SimpleNamespace(num_hidden_layers=64, hidden_size=5120))
    qwen.language_model = SimpleNamespace(layers=list(range(64)))
    monkeypatch.setattr(AutoProcessor, "from_pretrained", lambda *args, **kwargs: processor)
    monkeypatch.setattr(Qwen3_5Model, "from_pretrained", lambda *args, **kwargs: qwen)
    encoder = Magi2TextEncoder("unused")
    assert encoder.processor.chat_template == (template or "tokenizer template")


def test_text_features_without_visual_tokens_start_at_zero_after_visual_request(monkeypatch):
    from vllm_omni.diffusion.models.magi2.text_encoder import Magi2TextEncoder

    encoder = Magi2TextEncoder.__new__(Magi2TextEncoder)
    nn.Module.__init__(encoder)
    encoder.model = nn.Linear(4, 4)
    inputs = {"attention_mask": torch.ones(1, 4, dtype=torch.long)}
    embeds = torch.randn(1, 4, 4)
    monkeypatch.setattr(encoder, "build_inputs", lambda prompt, groups: (inputs, 2))
    encoder.model.rope_deltas = torch.tensor([[-94]])
    monkeypatch.setattr(encoder, "_embed", lambda batch: (embeds, None))
    features = encoder.prepare_features("snow")
    torch.testing.assert_close(features["position_ids"], torch.arange(4).unsqueeze(0))
    assert features["prompt_start"] == 2
    assert features["inputs_embeds"] is embeds


@pytest.mark.parametrize(("frames", "tail"), [(1, 1), (16, 0), (17, 0), (33, 1)])
def test_video_to_host_keeps_reference_truncation_and_tail(frames, tail):
    from vllm_omni.diffusion.models.magi2.pipeline import _video_to_host

    video = torch.linspace(-1.2, 1.2, frames * 3 * 4 * 8).reshape(3, frames, 4, 8).bfloat16()
    expected = video.float().mul(0.5).add(0.5).clamp(0, 1).mul(255).permute(1, 2, 3, 0).byte().numpy()
    result = _video_to_host(video, pin_memory=False, tail=tail)
    np.testing.assert_array_equal(result[:frames], expected)
    assert result.shape[0] == frames + tail
    assert result.flags.c_contiguous
    if tail:
        np.testing.assert_array_equal(result[-1], result[-2])


@pytest.mark.parametrize("bits", [4, 8])
def test_quantized_checkpoint_root_and_component_policy(tmp_path, bits, monkeypatch):
    from vllm_omni.diffusion.models.magi2 import weight_loading
    from vllm_omni.diffusion.models.magi2.weight_loading import resolve_mxfp_bits, resolve_mxfp_config

    monkeypatch.setattr(weight_loading.current_omni_platform, "is_npu", lambda: True)
    _checkpoint_tree(tmp_path, skip=("base/model.safetensors.index.json",))
    base = tmp_path / "base"
    description = {"group_size": 32, "model_quant_type": f"W{bits}A{bits}_MXFP{bits}"}
    (base / "quant_model_description.json").write_text(json.dumps(description))
    with pytest.raises(ValueError, match="quant_model_weights"):
        _resolve_checkpoint_root(str(tmp_path))
    (base / "quant_model_weights.safetensors.index.json").touch()
    assert _resolve_checkpoint_root(str(tmp_path)) == str(tmp_path.resolve())
    assert resolve_mxfp_bits(base, None) == bits
    requested = resolve_mxfp_config(None, bits)
    assert resolve_mxfp_bits(base, requested) == bits
    assert Magi2VideoPipeline.supports_cpu_load_with_online_quantization(requested, torch.device("cpu"))
    with pytest.raises(ValueError, match="quant_method"):
        resolve_mxfp_bits(base, resolve_mxfp_config(None, 12 - bits))
    description["group_size"] = 64
    (base / "quant_model_description.json").write_text(json.dumps(description))
    with pytest.raises(ValueError, match="group_size"):
        resolve_mxfp_bits(base, None)


def test_offline_mx_rejects_nested_opt_out(tmp_path):
    from vllm_omni.diffusion.models.magi2 import weight_loading
    from vllm_omni.quantization.component_config import ComponentQuantizationConfig
    from vllm_omni.quantization.mxfp8_config import DiffusionMXFP8Config

    description = {"group_size": 32, "model_quant_type": "W8A8_MXFP8"}
    (tmp_path / weight_loading.MX_DESCRIPTION).write_text(json.dumps(description))
    prefix = "transformer.block.layers.0.attention.linear_qkv"
    config = ComponentQuantizationConfig({"transformer": DiffusionMXFP8Config(), prefix: None})
    assert config.resolve(prefix) is None
    with pytest.raises(ValueError, match="linear_qkv"):
        weight_loading.resolve_mxfp_bits(tmp_path, config)


def test_offline_mx_requires_default_mxfp4_policy(tmp_path):
    from vllm_omni.diffusion.models.magi2 import weight_loading
    from vllm_omni.quantization.component_config import ComponentQuantizationConfig
    from vllm_omni.quantization.mxfp4_config import DiffusionMXFP4Config
    from vllm_omni.quantization.mxfp8_config import DiffusionMXFP8Config

    description = {"group_size": 32, "model_quant_type": "W4A4_MXFP4"}
    (tmp_path / weight_loading.MX_DESCRIPTION).write_text(json.dumps(description))

    def mixed(alg):
        routed = DiffusionMXFP4Config(is_checkpoint_mxfp4_serialized=True, mxfp4_scale_alg=alg)
        return ComponentQuantizationConfig(
            {"transformer": routed, "transformer.shared_experts": DiffusionMXFP8Config()}
        )

    assert weight_loading.resolve_mxfp_bits(tmp_path, mixed(0)) == 4
    with pytest.raises(ValueError, match="mxfp4_scale_alg"):
        weight_loading.resolve_mxfp_bits(tmp_path, mixed(2))
    with pytest.raises(ValueError, match="mxfp4_recipe"):
        weight_loading.resolve_mxfp_bits(tmp_path, DiffusionMXFP4Config(mxfp4_recipe="mxfp4_c7"))
