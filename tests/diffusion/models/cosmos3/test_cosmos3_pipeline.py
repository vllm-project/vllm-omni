# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import json
import sys
import types
import weakref
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn
from vllm.model_executor.layers.fusion.mm_input_norm import FusedMMInputNorm

from tests.diffusion.models.cosmos3.multiview_fixtures import multiview_contract, multiview_lidar_contract
from vllm_omni.diffusion.attention.contracts import AttentionExecutionEnvironment
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.experimental.world_models.session_state import SessionStateManager
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.mark.parametrize(
    ("alias", "canonical_name"),
    [
        ("galbot", "embodiment_b"),
        ("agibot_gear_gripper", "embodiment_c_gripper"),
        ("agibot_gear_gripper_ext", "embodiment_c_gripper_ext"),
    ],
)
def test_action_domain_table_preserves_legacy_aliases(alias: str, canonical_name: str) -> None:
    from vllm_omni.diffusion.models.cosmos3.action import resolve_domain_id

    assert resolve_domain_id(domain_name=alias) == resolve_domain_id(domain_name=canonical_name)


def test_pipeline_declares_layerwise_offload_components() -> None:
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3 import Cosmos3OmniDiffusersPipeline

    assert Cosmos3OmniDiffusersPipeline._dit_modules == ["transformer.language_model", "transformer"]
    assert Cosmos3OmniDiffusersPipeline._encoder_modules == []
    assert Cosmos3OmniDiffusersPipeline._vae_modules == ["vae"]
    assert Cosmos3OmniDiffusersPipeline._resident_modules == ["_action_input_norm"]
    assert hasattr(Cosmos3OmniDiffusersPipeline, "enable_omni_model_cpu_offload")

    from vllm_omni.diffusion.models.cosmos3.transformer_cosmos3 import (
        Cosmos3LanguageModel,
        Cosmos3VFMTransformer,
    )

    assert Cosmos3LanguageModel._layerwise_offload_blocks_attrs == ["layers"]
    assert Cosmos3VFMTransformer._layerwise_offload_blocks_attrs == ["gen_layers"]


def test_model_cpu_offload_restores_input_norm_after_quantization(make_cosmos3_pipeline) -> None:
    pipeline = make_cosmos3_pipeline()
    pipeline.vae = nn.Linear(1, 1, bias=False)
    pipeline.transformer.enable_model_cpu_offload = Mock()
    # Reproduce the loader's whole-model CPU move after online quantization.
    pipeline.to("cpu")
    assert all(buffer.device.type == "cpu" for buffer in pipeline._action_input_norm.buffers())
    # Meta stands in for the execution device so this residency test needs no GPU.
    device = torch.device("meta")

    for _ in range(2):
        pipeline.enable_omni_model_cpu_offload(device=device, pin_memory=False, use_hsdp=True)
        assert pipeline.vae.weight.device == device
        buffers = dict(pipeline._action_input_norm.named_buffers())
        assert set(buffers) == {"weight", "bias"}
        assert all(buffer.device == device and buffer.dtype == torch.float32 for buffer in buffers.values())

    assert pipeline.transformer.enable_model_cpu_offload.call_count == 2
    pipeline.transformer.enable_model_cpu_offload.assert_called_with(device=device, pin_memory=False, use_hsdp=True)


@pytest.mark.parametrize("strategy", ["layerwise", "distributed_layerwise"])
def test_layerwise_offload_restores_resident_input_norm(make_cosmos3_pipeline, strategy) -> None:
    from vllm_omni.diffusion.offloader.base import OffloadConfig
    from vllm_omni.diffusion.offloader.component_utils import prepare_pipeline_components
    from vllm_omni.diffusion.offloader.config import OffloadStrategy
    from vllm_omni.diffusion.offloader.plan_resolver import resolve_offload_plan

    pipeline = make_cosmos3_pipeline()
    pipeline.vae = nn.Linear(1, 1, bias=False)
    pipeline.to("cpu")
    strategy = OffloadStrategy.LAYER_WISE if strategy == "layerwise" else OffloadStrategy.DISTRIBUTED_LAYER_WISE
    resolved = resolve_offload_plan(pipeline, OffloadConfig(strategy=strategy))
    assert [component.path for component in resolved.residents] == ["_action_input_norm"]
    assert resolved.residents[0].module is pipeline._action_input_norm
    device = torch.device("meta")

    prepare_pipeline_components(resolved, device=device, staged_components=[], enable_encoder_blocks=lambda _: False)

    assert all(buffer.device == device for buffer in pipeline._action_input_norm.buffers())


@torch.no_grad()
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cosmos3_conditioning_with_encoder_fastpath(dtype):
    from types import MethodType

    from tests.diffusion.distributed.test_wan_vae_encoder_fastpath import CONFIG, bits_equal
    from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_wan import OmniAutoencoderKLWan
    from vllm_omni.diffusion.distributed.autoencoders.wan_vae_fastpath import install_wan_vae_encoder_fastpath
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3 import Cosmos3OmniDiffusersPipeline

    torch.manual_seed(7)
    vae = OmniAutoencoderKLWan(**CONFIG).eval().to(dtype)
    vae.register_to_config(latents_mean=[0.1, -0.2, 0.3, -0.4], latents_std=[0.5, 0.6, 0.7, 0.8])
    pipeline = SimpleNamespace(
        vae=vae,
        dtype=dtype,
        device=torch.device("cpu"),
        vae_scale_factor_spatial=16,
        sampling_dtype=Cosmos3OmniDiffusersPipeline.sampling_dtype,
    )
    for name in (
        "_to_vae_device",
        "_get_latents_mean_std",
        "_normalize_vae_latent",
        "_latent_hw_from_image_size",
        "_crop_latent_to_image_size",
    ):
        setattr(pipeline, name, MethodType(getattr(Cosmos3OmniDiffusersPipeline, name), pipeline))
    image = torch.rand(1, 3, 32, 32) * 2 - 1
    video = torch.rand(1, 3, 5, 32, 32) * 2 - 1
    encode_image = Cosmos3OmniDiffusersPipeline._encode_conditioning_image_latent
    encode_video = Cosmos3OmniDiffusersPipeline._encode_video_tensor
    expected_image = encode_image(pipeline, image)
    expected_video = encode_video(pipeline, video, image_size=[32, 32, 16, 32])
    assert install_wan_vae_encoder_fastpath(vae).installed
    bits_equal(encode_image(pipeline, image), expected_image)
    bits_equal(encode_video(pipeline, video, image_size=[32, 32, 16, 32]), expected_video)
    assert expected_image.shape == (1, 4, 1, 2, 2)
    assert expected_video.shape == (1, 4, 2, 1, 2)


def test_component_selective_model_offload_fails_before_component_loading(monkeypatch) -> None:
    from vllm_omni.diffusion.models.cosmos3 import pipeline_cosmos3 as pipeline_module

    monkeypatch.setattr(
        pipeline_module,
        "get_local_device",
        lambda: pytest.fail("component loading must not start for an unsupported selector"),
    )
    config = SimpleNamespace(
        diffusion_offload_config={"mode": "module", "components": ["dit"]},
        enable_cpu_offload=False,
        enable_layerwise_offload=False,
        enable_distributed_layerwise_offload=False,
        dlo_use_allgather=True,
        dlo_resident_layers=0,
        pin_cpu_memory=True,
    )

    with pytest.raises(ValueError, match="does not support the dit/text_encoder component selector"):
        pipeline_module.Cosmos3OmniDiffusersPipeline(od_config=config)


def test_sampling_dtype_defaults_to_float32() -> None:
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3 import Cosmos3OmniDiffusersPipeline

    assert Cosmos3OmniDiffusersPipeline.sampling_dtype == torch.float32


class StubScheduler:
    def __init__(
        self,
        timesteps: list[int] | None = None,
        *,
        flow_shift: float = 1.0,
    ) -> None:
        self.timesteps = torch.tensor(timesteps or [9, 3], dtype=torch.int64)
        self.sigmas = self.timesteps.float() / 10
        self.config = SimpleNamespace(
            num_train_timesteps=1000,
            flow_shift=flow_shift,
        )
        self.set_timesteps_calls: list[dict[str, Any]] = []
        self.step_calls: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    def set_timesteps(
        self,
        num_inference_steps: int | None = None,
        device: str | torch.device | None = None,
        *,
        shift: float | None = None,
        sigmas: list[float] | None = None,
    ) -> None:
        self.set_timesteps_calls.append(
            {
                "num_inference_steps": num_inference_steps,
                "device": device,
                "shift": shift,
                "sigmas": sigmas,
            }
        )
        if sigmas is not None:
            self.timesteps = torch.tensor(sigmas, device=device)
        else:
            assert num_inference_steps is not None
            self.timesteps = torch.arange(num_inference_steps, 0, -1, dtype=torch.int64, device=device)
        self.sigmas = self.timesteps.float()

    def step(self, noise_pred: torch.Tensor, timestep: torch.Tensor, latents: torch.Tensor, **kwargs):
        del kwargs
        self.step_calls.append((noise_pred.clone(), timestep.clone(), latents.clone()))
        return (latents + noise_pred,)


class _ModeLatentDist:
    def __init__(self, latents: torch.Tensor) -> None:
        self._latents = latents

    def mode(self) -> torch.Tensor:
        return self._latents


class StubCosmos3VAE:
    dtype = torch.float32

    def __init__(self, z_dim: int = 2, *, temporal: int = 4, spatial: int = 8) -> None:
        self.config = SimpleNamespace(
            z_dim=z_dim,
            scale_factor_temporal=temporal,
            scale_factor_spatial=spatial,
            latents_mean=[0.0] * z_dim,
            latents_std=[1.0] * z_dim,
        )
        self.encode_input_shapes: list[tuple[int, ...]] = []

    def encode(self, video: torch.Tensor):
        self.encode_input_shapes.append(tuple(video.shape))
        latent_frames = (video.shape[2] - 1) // self.config.scale_factor_temporal + 1
        latent_height = video.shape[-2] // self.config.scale_factor_spatial
        latent_width = video.shape[-1] // self.config.scale_factor_spatial
        latents = torch.ones(
            video.shape[0],
            self.config.z_dim,
            latent_frames,
            latent_height,
            latent_width,
            dtype=video.dtype,
            device=video.device,
        )
        return SimpleNamespace(latent_dist=_ModeLatentDist(latents))

    def decode(self, latents: torch.Tensor, return_dict: bool = False):
        del return_dict
        return (latents,)


class StubCosmos3AVAE:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.sample_rate = int(kwargs["sample_rate"])
        self.audio_channels = int(kwargs["audio_channels"])
        self.latent_ch = int(kwargs["io_channels"])
        self.temporal_compression_factor = int(kwargs["hop_size"])

    def get_latent_num_samples(self, num_audio_samples: int) -> int:
        return int(num_audio_samples) // self.temporal_compression_factor

    def get_audio_num_samples(self, num_latent_samples: int) -> int:
        return int(num_latent_samples) * self.temporal_compression_factor

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        return torch.zeros(latents.shape[0], self.audio_channels, 8)


class StubCosmos3Transformer(nn.Module):
    def __init__(
        self,
        *,
        latent_channel_size: int = 2,
        sound_gen: bool = False,
        sound_dim: int = 3,
        sound_latent_fps: float = 25.0,
        action_gen: bool = False,
        action_dim: int = 4,
    ) -> None:
        super().__init__()
        self.latent_channel_size = latent_channel_size
        self.sound_gen = sound_gen
        self.sound_dim = sound_dim
        self.sound_latent_fps = sound_latent_fps
        self.action_gen = action_gen
        self.action_dim = action_dim
        self.cached_kv: Any | None = None
        self.cached_freqs_gen: Any | None = None
        self.calls: list[dict[str, Any]] = []
        self.reset_calls = 0
        self.pp_reset_calls = 0

    def reset_cache(self) -> None:
        self.reset_calls += 1
        self.cached_kv = None
        self.cached_freqs_gen = None

    def reset_pp_step(self) -> None:
        self.pp_reset_calls += 1

    def forward(
        self,
        *,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        text_ids: torch.Tensor,
        text_mask: torch.Tensor,
        **kwargs: Any,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        token = int(text_ids.reshape(-1)[0].item()) if text_ids.numel() else 0
        sound_latents = kwargs.get("sound_latents")
        control_latents = kwargs.get("control_latents")
        control_bonus = 100 if control_latents is not None else 0
        self.calls.append(
            {
                "token": token,
                "has_control": control_latents is not None,
                "hidden_states_dtype": hidden_states.dtype,
                "timestep": timestep.clone(),
                "text_mask": text_mask.clone(),
                "cache_before": self.cached_kv,
                "kwargs": dict(kwargs),
            }
        )
        if self.cached_kv is None:
            marker = torch.tensor([token], dtype=torch.float32)
            self.cached_kv = [(marker, marker + 100)]
            self.cached_freqs_gen = (marker + 200, marker + 300)
        action_latents = kwargs.get("action_latents")
        outputs: list[torch.Tensor] = [torch.full_like(hidden_states, float(token + control_bonus))]
        if action_latents is not None:
            outputs.append(torch.full_like(action_latents, float(token + 20)))
        if sound_latents is not None:
            outputs.append(torch.full_like(sound_latents, float(token + 10)))
        return outputs[0] if len(outputs) == 1 else tuple(outputs)


def passthrough_progress_bar(iterable):
    return iterable


@pytest.fixture(autouse=True)
def fake_cosmos3_guardrails(monkeypatch: pytest.MonkeyPatch):
    module: Any = types.ModuleType("vllm_omni.diffusion.models.cosmos3.guardrails")
    module.is_guardrails_enabled = lambda od_config, sampling_params=None: False
    module.ensure_initialized = lambda od_config: None
    module.check_text_safety = lambda text: None
    module.check_video_safety = lambda video: video
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return module


@pytest.fixture
def make_cosmos3_pipeline():
    return _make_cosmos3_pipeline


def _make_cosmos3_pipeline():
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3 import (
        COSMOS3_VIDEO_DEFAULT_FLOW_SHIFT,
        Cosmos3OmniDiffusersPipeline,
    )

    pipeline = object.__new__(Cosmos3OmniDiffusersPipeline)
    nn.Module.__init__(pipeline)
    pipeline.od_config = SimpleNamespace()
    pipeline.device = torch.device("cpu")
    pipeline.dtype = torch.float32
    pipeline.transformer = StubCosmos3Transformer(latent_channel_size=2)
    pipeline.vae = StubCosmos3VAE(z_dim=2)
    pipeline._action_input_norm = FusedMMInputNorm(
        image_mean=[1.0] * 3, image_std=[1.0] * 3, rescale_factor=1.0 / 127.5
    )
    # These fixtures run on CPU even when the process uses the CUDA platform.
    pipeline._action_input_norm.forward = pipeline._action_input_norm.forward_native
    pipeline.vae_scale_factor_temporal = 4
    pipeline.vae_scale_factor_spatial = 8
    pipeline.scheduler = StubScheduler([9, 3], flow_shift=1.0)
    pipeline._engine_init_flow_shift = COSMOS3_VIDEO_DEFAULT_FLOW_SHIFT
    pipeline._current_flow_shift = COSMOS3_VIDEO_DEFAULT_FLOW_SHIFT
    pipeline.is_distilled_model = False
    pipeline.is_edge_model = False
    pipeline._guidance_scale = None
    pipeline._num_timesteps = None
    pipeline._current_step_index = None
    pipeline._current_sigma = None
    pipeline._cosmos3_branch_caches = None
    pipeline._cache_dit_requires_paired_cfg = False
    pipeline._sound_tokenizer = None
    pipeline.progress_bar = passthrough_progress_bar
    return pipeline


@pytest.fixture
def sequential_cfg_parallel(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_omni.diffusion.distributed import cfg_parallel

    monkeypatch.setattr(cfg_parallel, "get_classifier_free_guidance_world_size", lambda: 1)


def make_sampling_params(**overrides: Any) -> SimpleNamespace:
    values: dict[str, Any] = {
        "height": None,
        "width": None,
        "num_frames": None,
        "num_inference_steps": None,
        "guidance_scale": None,
        "guidance_scale_provided": False,
        "generator": None,
        "latents": None,
        "audio_latents": None,
        "action_latents": None,
        "return_trajectory_latents": False,
        "seed": 123,
        "num_outputs_per_prompt": 1,
        "frame_rate": None,
        "resolved_frame_rate": None,
        "max_sequence_length": None,
        "output_type": None,
        "extra_args": {},
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def make_request_batch(prompt: Any, sampling_params: SimpleNamespace) -> DiffusionRequestBatch:
    if isinstance(prompt, list):
        return DiffusionRequestBatch(
            requests=[
                SimpleNamespace(
                    prompt=item,
                    request_id=f"cosmos3-test-{idx}",
                    sampling_params=sampling_params,
                    kv_sender_info=None,
                )
                for idx, item in enumerate(prompt)
            ]
        )
    return DiffusionRequestBatch(
        requests=[
            SimpleNamespace(
                prompt=prompt,
                request_id="cosmos3-test",
                sampling_params=sampling_params,
                kv_sender_info=None,
            )
        ]
    )


def _ids(value: int) -> torch.Tensor:
    return torch.tensor([[value]], dtype=torch.long)


def _mask() -> torch.Tensor:
    return torch.ones(1, 1, dtype=torch.long)


def _capture_tokenize_calls(pipeline: Any) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    def _tokenize(
        text: str,
        max_sequence_length: int,
        use_system_prompt: bool = False,
        system_prompt: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        index = len(calls) + 1
        calls.append(
            {
                "text": text,
                "max_sequence_length": max_sequence_length,
                "use_system_prompt": use_system_prompt,
                "system_prompt": system_prompt,
            }
        )
        return _ids(index), torch.full((1, 1), index, dtype=torch.long)

    pipeline._tokenize_prompt = _tokenize
    return calls


@pytest.mark.parametrize(
    ("provided", "value", "default", "is_distilled", "expected", "expected_warning"),
    [
        (False, 1.0, 7.0, False, 7.0, False),
        (True, 1.0, 7.0, False, 1.0, False),
        (True, 4.5, 7.0, False, 4.5, False),
        (False, 1.0, 7.0, True, 1.0, False),
        (True, 1.0, 7.0, True, 1.0, False),
        (True, 4.5, 7.0, True, 1.0, True),
        (True, 0.0, 7.0, True, 1.0, True),
    ],
)
def test_resolve_guidance_scale(
    make_cosmos3_pipeline,
    monkeypatch: pytest.MonkeyPatch,
    provided: bool,
    value: float,
    default: float,
    is_distilled: bool,
    expected: float,
    expected_warning: bool,
) -> None:
    from vllm_omni.diffusion.models.cosmos3 import pipeline_cosmos3

    warning_once = Mock()
    monkeypatch.setattr(pipeline_cosmos3.logger, "warning_once", warning_once)
    pipeline = make_cosmos3_pipeline()
    pipeline.is_distilled_model = is_distilled
    sp = make_sampling_params(
        guidance_scale=value,
        guidance_scale_provided=provided,
    )

    assert pipeline._resolve_guidance_scale(sp, default) == expected
    if expected_warning:
        warning_once.assert_called_once()
        assert "overridden to 1.0" in warning_once.call_args.args[0]
        assert "negative_prompt does not affect generation" in warning_once.call_args.args[0]
    else:
        warning_once.assert_not_called()


def test_distilled_generation_accepts_t2i_and_i2v(make_cosmos3_pipeline) -> None:
    pipeline = make_cosmos3_pipeline()
    pipeline.is_distilled_model = True
    common = {
        "action_enabled": False,
        "transfer_config": None,
        "is_v2v": False,
        "sound_enabled": False,
    }

    pipeline._validate_distilled_generation_mode(
        is_t2i=True,
        image_tensor=None,
        **common,
    )
    pipeline._validate_distilled_generation_mode(
        is_t2i=False,
        image_tensor=torch.zeros(1),
        **common,
    )


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"action_enabled": True}, "action requests are unsupported"),
        ({"transfer_config": SimpleNamespace()}, "transfer requests are unsupported"),
        ({"is_v2v": True}, "video-to-video requests are unsupported"),
        ({"sound_enabled": True}, "sound generation is unsupported"),
        (
            {"is_t2i": False, "image_tensor": None},
            "text-to-video requests are unsupported",
        ),
        (
            {"is_t2i": True, "image_tensor": torch.zeros(1)},
            "image-conditioned image generation is unsupported",
        ),
    ],
)
def test_distilled_generation_rejects_unsupported_modes(
    make_cosmos3_pipeline,
    overrides: dict[str, Any],
    message: str,
) -> None:
    pipeline = make_cosmos3_pipeline()
    pipeline.is_distilled_model = True
    kwargs = {
        "is_t2i": True,
        "image_tensor": None,
        "action_enabled": False,
        "transfer_config": None,
        "is_v2v": False,
        "sound_enabled": False,
    }
    kwargs.update(overrides)

    with pytest.raises(ValueError, match=message):
        pipeline._validate_distilled_generation_mode(**kwargs)


def test_distilled_generation_rejects_robolab_policy(make_cosmos3_pipeline) -> None:
    pipeline = make_cosmos3_pipeline()
    pipeline.is_distilled_model = True

    with pytest.raises(ValueError, match="RoboLab/action policy requests are unsupported"):
        pipeline._forward_robolab_policy(make_sampling_params(), None, 0.0)


def test_forward_threads_request_id_to_robolab(make_cosmos3_pipeline) -> None:
    pipeline = make_cosmos3_pipeline()
    robolab_inputs = object()
    captured: dict[str, Any] = {}
    expected = object()
    pipeline._build_robolab_policy_inputs = lambda sp, prompt, request_id: robolab_inputs

    def fake_forward_robolab(sp, inputs, pipeline_start, session_id=None):
        del sp, inputs, pipeline_start
        captured["session_id"] = session_id
        return expected

    pipeline._forward_robolab_policy = fake_forward_robolab
    request = SimpleNamespace(
        prompts=["policy"],
        sampling_params=make_sampling_params(),
        request_id="robolab-request-7",
    )

    assert pipeline.forward(request) is expected
    assert captured["session_id"] == "robolab-request-7"


@pytest.mark.parametrize("format_prompt_as_json", [False, True])
@pytest.mark.parametrize("consumes_frame_count", [False, True])
def test_robolab_input_builder_threads_prompt_format_and_uses_wam(
    make_cosmos3_pipeline,
    monkeypatch: pytest.MonkeyPatch,
    format_prompt_as_json: bool,
    consumes_frame_count: bool,
) -> None:
    from vllm_omni.diffusion.models.cosmos3 import pipeline_cosmos3

    pipeline = make_cosmos3_pipeline()
    pipeline.transformer = StubCosmos3Transformer(action_gen=True, action_dim=64)
    captured: dict[str, Any] = {}

    def fake_transform(sample, resolution):
        captured["sample_mode"] = sample["mode"]
        captured["resolution"] = resolution
        captured["video_shape"] = tuple(sample["video"].shape)
        captured["video_num_frames"] = sample["video_num_frames"]
        if consumes_frame_count:
            sample.pop("video_num_frames")
        sample["sequence_plan"] = SimpleNamespace(
            condition_frame_indexes_action=[0],
            action_start_frame_offset=1,
        )
        sample["raw_action_dim"] = torch.tensor(8)
        sample["image_size"] = torch.tensor([16, 16, 16, 16])
        if format_prompt_as_json:
            sample["ai_caption"] = {"actions": {"instruction": sample["ai_caption"]}}
        return sample

    def fake_get_transform(*, format_prompt_as_json: bool):
        captured["format_prompt_as_json"] = format_prompt_as_json
        return fake_transform

    pipeline._get_robolab_transform = fake_get_transform
    monkeypatch.setattr(pipeline_cosmos3, "get_robolab_domain_id", lambda name: 8)
    obs = {
        "prompt": "Pick up the cube.",
        "observation/image": np.zeros((16, 16, 3), dtype=np.uint8),
        "observation/joint_position": np.zeros(7, dtype=np.float32),
        "observation/gripper_position": np.zeros(1, dtype=np.float32),
    }
    sampling_params = make_sampling_params(
        extra_args={
            "robot_obs": obs,
            "action_chunk_size": 2,
            "image_height": 16,
            "image_width": 16,
            "format_prompt_as_json": format_prompt_as_json,
        }
    )

    if not consumes_frame_count:
        with pytest.raises(ValueError, match="did not consume video_num_frames"):
            pipeline._build_robolab_policy_inputs(sampling_params, request_id="request-1")
        return

    inputs = pipeline._build_robolab_policy_inputs(sampling_params, request_id="request-1")

    assert inputs is not None
    assert captured == {
        "sample_mode": "wam",
        "resolution": "480",
        "format_prompt_as_json": format_prompt_as_json,
        "video_shape": (3, 1, 16, 16),
        "video_num_frames": 3,
    }
    assert inputs.domain_id == 8
    assert inputs.raw_action_dim == 8
    assert inputs.video_tensor.dtype == torch.uint8
    assert inputs.num_frames == 3
    if format_prompt_as_json:
        assert json.loads(inputs.prompt) == {"actions": {"instruction": "Pick up the cube."}}
    else:
        assert inputs.prompt == "Pick up the cube."


@pytest.mark.parametrize(
    ("prompt", "sampling_params", "message"),
    [
        (
            {"prompt": "x", "modalities": ["video"], "generate_sound": True},
            make_sampling_params(),
            "do not support sound generation",
        ),
        (
            {"prompt": "x", "modalities": ["video"]},
            make_sampling_params(extra_args={"edge": {"control_path": "/tmp/control.mp4"}}),
            "do not support transfer inference",
        ),
        (
            {
                "prompt": "x",
                "modalities": ["video"],
                "additional_information": {
                    "preprocessed_video": torch.zeros(1, 3, 5, 16, 16),
                },
            },
            make_sampling_params(height=16, width=16, num_frames=5),
            "do not support video-to-video generation",
        ),
    ],
)
def test_edge_forward_rejects_unsupported_modes(
    make_cosmos3_pipeline,
    prompt: dict[str, Any],
    sampling_params: SimpleNamespace,
    message: str,
) -> None:
    pipeline = make_cosmos3_pipeline()
    pipeline.is_edge_model = True

    with pytest.raises(ValueError, match=message):
        pipeline.forward(SimpleNamespace(prompts=[prompt], sampling_params=sampling_params))


def test_pipeline_registered_and_exported() -> None:
    from vllm_omni.diffusion.cache.cachedit import CUSTOM_DIT_ENABLERS
    from vllm_omni.diffusion.models import cosmos3
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3 import Cosmos3OmniDiffusersPipeline
    from vllm_omni.diffusion.models.progress_bar import ProgressBarMixin
    from vllm_omni.diffusion.registry import (
        _DIFFUSION_IR_OP_PRIORITY_FUNCS,
        _DIFFUSION_MODELS,
        _DIFFUSION_POST_PROCESS_FUNCS,
        _DIFFUSION_PRE_PROCESS_FUNCS,
    )

    assert issubclass(Cosmos3OmniDiffusersPipeline, nn.Module)
    assert issubclass(Cosmos3OmniDiffusersPipeline, ProgressBarMixin)
    assert Cosmos3OmniDiffusersPipeline.support_image_input is True
    assert "Cosmos3OmniDiffusersPipeline" in cosmos3.__all__

    for pipeline_name in ("Cosmos3OmniDiffusersPipeline", "Cosmos3OmniPipeline"):
        assert _DIFFUSION_MODELS[pipeline_name] == (
            "cosmos3",
            "pipeline_cosmos3",
            "Cosmos3OmniDiffusersPipeline",
        )
        assert _DIFFUSION_PRE_PROCESS_FUNCS[pipeline_name] == "get_cosmos3_pre_process_func"
        assert _DIFFUSION_POST_PROCESS_FUNCS[pipeline_name] == "get_cosmos3_post_process_func"
        assert _DIFFUSION_IR_OP_PRIORITY_FUNCS[pipeline_name] == "get_cosmos3_ir_op_priority_func"
        assert pipeline_name in CUSTOM_DIT_ENABLERS


@pytest.mark.parametrize("granularity", ["regional", "full"])
@pytest.mark.parametrize("configured_dynamic", [True, False])
def test_multiview_setup_compile_keeps_gen_regions_static(monkeypatch, granularity, configured_dynamic) -> None:
    from vllm_omni.diffusion.models.cosmos3 import pipeline_cosmos3_multiview as pipeline_module
    from vllm_omni.diffusion.models.cosmos3.transformer_cosmos3_multiview import Cosmos3MultiviewVFMTransformer

    pipeline = object.__new__(pipeline_module.Cosmos3MultiviewPipeline)
    nn.Module.__init__(pipeline)
    pipeline.od_config = SimpleNamespace(
        diffusion_compile_granularity=granularity,
        diffusion_compile_dynamic=configured_dynamic,
    )
    # Exercise the regional compiler's container matching with small blocks,
    # using the actual transformer's declarations. Other components stay eager.
    transformer = nn.Module()
    transformer._repeated_blocks = Cosmos3MultiviewVFMTransformer._repeated_blocks
    transformer._layerwise_offload_blocks_attrs = Cosmos3MultiviewVFMTransformer._layerwise_offload_blocks_attrs
    transformer.gen_layers = nn.ModuleList([nn.Linear(2, 2), nn.Linear(2, 2)])
    transformer.language_model = nn.Linear(2, 2)
    transformer.proj_out = nn.Linear(2, 2)
    pipeline.transformer = transformer

    compile_calls = []

    def compile_forward(forward, **kwargs):
        compile_calls.append((forward, kwargs))
        return forward

    monkeypatch.setattr(torch, "compile", compile_forward)
    warning = Mock()
    monkeypatch.setattr(pipeline_module.logger, "warning", warning)

    pipeline.setup_compile()

    assert compile_calls == [(layer.forward, {"dynamic": False}) for layer in transformer.gen_layers]
    if granularity == "full":
        warning.assert_called_once_with(
            "Cosmos3 multiview uses regional compilation; diffusion_compile_granularity=%r is ignored.",
            "full",
        )
    else:
        warning.assert_not_called()


def test_multiview_pipeline_registers_guardrail_hooks() -> None:
    from vllm_omni.diffusion.models.cosmos3 import pipeline_cosmos3_multiview
    from vllm_omni.diffusion.registry import (
        _DIFFUSION_POST_PROCESS_FUNCS,
        _DIFFUSION_PRE_PROCESS_FUNCS,
        _load_process_func,
    )
    from vllm_omni.model_extras.cosmos3 import COSMOS3_MULTIVIEW_EXTRA_BODY_PARAMS

    assert _DIFFUSION_PRE_PROCESS_FUNCS["Cosmos3MultiviewPipeline"] == "get_cosmos3_multiview_pre_process_func"
    postprocess_name = _DIFFUSION_POST_PROCESS_FUNCS["Cosmos3MultiviewPipeline"]
    assert postprocess_name == "get_cosmos3_multiview_post_process_func"
    assert postprocess_name in pipeline_cosmos3_multiview.__all__
    postprocess = _load_process_func(SimpleNamespace(model_class_name="Cosmos3MultiviewPipeline"), postprocess_name)
    latent_output = {"payload": {"video": torch.zeros(1, 3, 6, 4, 4)}}
    assert postprocess(latent_output, output_type="latent") is latent_output
    assert "guardrails" in COSMOS3_MULTIVIEW_EXTRA_BODY_PARAMS


def _server_and_request_guardrail_gate(od_config: Any, sampling_params: Any = None) -> bool:
    """Same server/per-request resolution as ``guardrails.is_guardrails_enabled``."""
    if not od_config.model_config.get("guardrails", True):
        return False
    per_request = (sampling_params.extra_args or {}).get("guardrails") if sampling_params is not None else None
    return True if per_request is None else bool(per_request)


def _multiview_guardrail_request(extra_args: dict[str, Any]) -> SimpleNamespace:
    return SimpleNamespace(
        prompt={"prompt": "Drive through the intersection."},
        sampling_params=make_sampling_params(
            extra_args={
                "multiview": {
                    "views": [
                        {"camera_key": "front", "control_path": "front.mp4", "prompt": "The front camera view."},
                        {"camera_key": "rear", "control_path": "rear.mp4"},
                        {"camera_key": "left", "control_path": "left.mp4", "prompt": " "},
                    ]
                },
                **extra_args,
            }
        ),
    )


def test_multiview_preprocess_checks_shared_prompt_and_camera_captions(fake_cosmos3_guardrails) -> None:
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3_multiview import (
        get_cosmos3_multiview_pre_process_func,
    )

    initialized: list[SimpleNamespace] = []
    checked: list[str] = []
    fake_cosmos3_guardrails.is_guardrails_enabled = _server_and_request_guardrail_gate
    fake_cosmos3_guardrails.ensure_initialized = initialized.append
    fake_cosmos3_guardrails.check_text_safety = checked.append
    od_config = SimpleNamespace(model_config={}, tf_model_config=None)

    preprocess = get_cosmos3_multiview_pre_process_func(od_config)
    assert initialized == [od_config]

    request = _multiview_guardrail_request({})
    assert preprocess(request) is request
    assert checked == ["Drive through the intersection.", "The front camera view."]

    checked.clear()
    preprocess(_multiview_guardrail_request({"guardrails": False}))
    assert checked == []


def test_multiview_preprocess_skips_guardrail_load_when_disabled(fake_cosmos3_guardrails) -> None:
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3_multiview import (
        get_cosmos3_multiview_pre_process_func,
    )

    fake_cosmos3_guardrails.is_guardrails_enabled = _server_and_request_guardrail_gate
    fake_cosmos3_guardrails.ensure_initialized = Mock()
    fake_cosmos3_guardrails.check_text_safety = Mock()

    preprocess = get_cosmos3_multiview_pre_process_func(SimpleNamespace(model_config={"guardrails": False}))
    # Per-request opt-in cannot enable checks the server never loaded.
    preprocess(_multiview_guardrail_request({"guardrails": True}))

    fake_cosmos3_guardrails.ensure_initialized.assert_not_called()
    fake_cosmos3_guardrails.check_text_safety.assert_not_called()


def test_multiview_postprocess_applies_video_guardrail_per_camera(fake_cosmos3_guardrails) -> None:
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3_multiview import (
        get_cosmos3_multiview_post_process_func,
    )

    checked_shapes = []

    def check_video_safety(video: torch.Tensor) -> torch.Tensor:
        checked_shapes.append(tuple(video.shape))
        return torch.zeros_like(video)

    fake_cosmos3_guardrails.is_guardrails_enabled = lambda od_config, sampling_params=None: True
    fake_cosmos3_guardrails.check_video_safety = check_video_safety
    postprocess = get_cosmos3_multiview_post_process_func(SimpleNamespace(model_config={}))

    video = torch.ones(1, 3, 2 * 3, 4, 4)
    result = postprocess(
        {
            "payload": {"video": video},
            "metadata": {"multiview": {"cameras": ["front", "rear"], "frames_per_view": 3}},
        },
        output_type="np",
    )

    assert checked_shapes == [(1, 3, 3, 4, 4), (1, 3, 3, 4, 4)]
    # The guardrail output, not the raw decode, reaches the response.
    assert np.allclose(result["payload"]["video"], 0.5)


@pytest.mark.parametrize("output_type", ["np", "pt", "pil"])
def test_multiview_postprocess_preserves_camera_order_lidar_and_metadata(output_type: str) -> None:
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3_multiview import (
        get_cosmos3_multiview_post_process_func,
    )

    postprocess = get_cosmos3_multiview_post_process_func(SimpleNamespace(model_config={"guardrails": False}))
    video = torch.cat((torch.full((1, 3, 3, 4, 4), -1.0), torch.ones(1, 3, 3, 4, 4)), dim=2)
    # Sensor values must retain their numeric range and layout, rather than
    # being normalized, clamped or converted to RGB by VideoProcessor.
    lidar = torch.arange(36, dtype=torch.float64).reshape(1, 3, 2, 3, 2).transpose(-1, -2).requires_grad_()
    metadata = {
        "multiview": {"cameras": ["front", "rear"], "frames_per_view": 3, "fps": 30},
        "lidar": {"fps": 10, "units": ["metres", "unit", "probability"]},
        "internal": {"private": True},
    }
    output = {"payload": {"video": video, "lidar": lidar}, "metadata": metadata}
    assert postprocess(output, output_type="latent") is output
    result = postprocess(output, output_type=output_type)

    processed = result["payload"]["video"]
    if output_type == "pil":
        assert len(processed) == 1 and len(processed[0]) == 6
        assert all(np.all(np.asarray(frame) == 0) for frame in processed[0][:3])
        assert all(np.all(np.asarray(frame) == 255) for frame in processed[0][3:])
    elif output_type == "np":
        assert processed.shape == (1, 6, 4, 4, 3)
        assert np.all(processed[:, :3] == 0) and np.all(processed[:, 3:] == 1)
    else:
        assert processed.shape == (1, 6, 3, 4, 4)
        assert processed.device.type == "cpu"
        assert torch.all(processed[:, :3] == 0) and torch.all(processed[:, 3:] == 1)
    processed_lidar = result["payload"]["lidar"]
    torch.testing.assert_close(processed_lidar, lidar.detach().float())
    assert processed_lidar.device.type == "cpu"
    assert processed_lidar.is_contiguous() and not processed_lidar.requires_grad
    assert result["metadata"] == {key: value for key, value in metadata.items() if key != "internal"}
    assert output["payload"]["lidar"] is lidar
    assert "internal" in output["metadata"]


@pytest.mark.parametrize("output_type", ["np", "pt"])
def test_multiview_postprocess_releases_converted_view_before_next_camera(monkeypatch, output_type: str) -> None:
    from vllm_omni.diffusion.models.cosmos3 import pipeline_cosmos3_multiview as pipeline_module

    converted_views: list[weakref.ReferenceType[np.ndarray | torch.Tensor]] = []

    class TrackingVideoProcessor(pipeline_module.VideoProcessor):
        def postprocess_video(self, video, output_type="np"):
            assert video.device.type == "cpu" and video.shape == (1, 3, 3, 4, 4)
            assert all(reference() is None for reference in converted_views)
            result = super().postprocess_video(video, output_type=output_type)
            converted_views.append(weakref.ref(result))
            return result

    monkeypatch.setattr(pipeline_module, "VideoProcessor", TrackingVideoProcessor)
    postprocess = pipeline_module.get_cosmos3_multiview_post_process_func(SimpleNamespace())
    postprocess(
        {
            "payload": {"video": torch.zeros(1, 3, 9, 4, 4)},
            "metadata": {"multiview": {"cameras": ["front", "rear", "left"], "frames_per_view": 3}},
        },
        output_type=output_type,
    )
    assert len(converted_views) == 3
    assert all(reference() is None for reference in converted_views)


@pytest.mark.parametrize(
    ("multiview", "video", "message"),
    [
        (None, torch.zeros(1, 3, 6, 4, 4), "requires multiview metadata"),
        ({"cameras": [], "frames_per_view": 3}, torch.zeros(1, 3, 6, 4, 4), "positive integer"),
        ({"cameras": ["front"], "frames_per_view": True}, torch.zeros(1, 3, 6, 4, 4), "positive integer"),
        ({"cameras": ["front", "rear"], "frames_per_view": 2}, torch.zeros(1, 3, 6, 4, 4), "matching its metadata"),
    ],
)
def test_multiview_postprocess_rejects_invalid_camera_layout(multiview, video, message: str) -> None:
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3_multiview import (
        get_cosmos3_multiview_post_process_func,
    )

    postprocess = get_cosmos3_multiview_post_process_func(SimpleNamespace(model_config={"guardrails": False}))
    with pytest.raises(ValueError, match=message):
        postprocess({"payload": {"video": video}, "metadata": {"multiview": multiview}})


@pytest.mark.parametrize(
    "pipeline_name",
    ["Cosmos3OmniDiffusersPipeline", "Cosmos3OmniPipeline"],
)
def test_cosmos3_model_index_resolves_pipeline(
    tmp_path,
    pipeline_name: str,
) -> None:
    import json

    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3 import (
        Cosmos3OmniDiffusersPipeline,
    )
    from vllm_omni.diffusion.registry import DiffusionModelRegistry

    (tmp_path / "model_index.json").write_text(json.dumps({"_class_name": pipeline_name}))

    config = OmniDiffusionConfig(model=str(tmp_path))
    config.enrich_config()

    assert config.model_class_name == pipeline_name
    resolved_pipeline_cls = DiffusionModelRegistry._try_load_model_cls(config.model_class_name)
    assert resolved_pipeline_cls is Cosmos3OmniDiffusersPipeline


@pytest.fixture
def stub_real_pipeline_init(monkeypatch: pytest.MonkeyPatch):
    from vllm_omni.diffusion.models.cosmos3 import pipeline_cosmos3

    class _StubAutoTokenizer:
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            return SimpleNamespace(revision=kwargs.get("revision"))

    class _StubDiffusersVAE:
        revision: str | None
        config = SimpleNamespace(scale_factor_temporal=4, scale_factor_spatial=8)

        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            vae = cls()
            vae.revision = kwargs.get("revision")
            return vae

        def to(self, _device):
            return self

    class _StubDiffusersScheduler:
        load_config_calls: list[dict[str, Any]] = []
        from_config_calls: list[dict[str, Any]] = []

        def __init__(self, *, flow_shift: float = 1.0) -> None:
            self.config = SimpleNamespace(flow_shift=flow_shift)

        @classmethod
        def load_config(cls, *args, **kwargs):
            cls.load_config_calls.append({"args": args, "kwargs": dict(kwargs)})
            return {
                "_class_name": "UniPCMultistepScheduler",
                "flow_shift": 1.0,
            }

        @classmethod
        def from_config(cls, config, **kwargs):
            cls.from_config_calls.append({"config": config, "kwargs": dict(kwargs)})
            return cls(flow_shift=kwargs.get("shift", config.get("flow_shift", 1.0)))

    class _StubVideoProcessor:
        def __init__(self, *args, **kwargs) -> None:
            pass

    monkeypatch.setattr(pipeline_cosmos3, "AutoTokenizer", _StubAutoTokenizer)
    monkeypatch.setattr(pipeline_cosmos3, "DistributedAutoencoderKLWan", _StubDiffusersVAE)
    monkeypatch.setattr(pipeline_cosmos3, "FlowUniPCMultistepScheduler", _StubDiffusersScheduler)
    monkeypatch.setattr(pipeline_cosmos3, "VideoProcessor", _StubVideoProcessor)
    monkeypatch.setattr(pipeline_cosmos3, "get_local_device", lambda: torch.device("cpu"))
    return _StubDiffusersScheduler


def _make_od_config(
    *,
    sound_gen: bool,
    tf_model_config_overrides: dict[str, Any] | None = None,
    model_config: dict[str, Any] | None = None,
) -> SimpleNamespace:
    tf_model_config = {
        "hidden_size": 8,
        "num_hidden_layers": 0,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 4,
        "intermediate_size": 16,
        "vocab_size": 32,
        "latent_patch_size": 1,
        "latent_channel": 2,
        "rope_scaling": {"mrope_section": [1, 1, 0]},
    }
    if sound_gen:
        tf_model_config["sound_gen"] = True
    if tf_model_config_overrides:
        tf_model_config.update(tf_model_config_overrides)
    return SimpleNamespace(
        enable_cpu_offload=False,
        enable_diffusion_pipeline_profiler=False,
        enable_session_state_manager=False,
        model="/nonexistent/model/path",
        dtype=torch.float32,
        flow_shift=None,
        quantization_config=None,
        custom_pipeline_args={},
        model_config=model_config or {},
        tf_model_config=tf_model_config,
        parallel_config=SimpleNamespace(cfg_parallel_size=1, ulysses_degree=1),
    )


def test_pipeline_init_skips_tokenizer_when_sound_disabled(stub_real_pipeline_init) -> None:
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3 import Cosmos3OmniDiffusersPipeline

    pipeline = Cosmos3OmniDiffusersPipeline(od_config=_make_od_config(sound_gen=False))

    assert pipeline._sound_tokenizer is None
    assert pipeline.transformer.sound_gen is False
    assert not hasattr(pipeline.transformer, "audio_proj_in")
    assert not hasattr(pipeline.transformer, "audio_proj_out")


def test_pipeline_init_uses_same_revision_for_components(stub_real_pipeline_init) -> None:
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3 import Cosmos3OmniDiffusersPipeline

    od_config = _make_od_config(sound_gen=False)
    od_config.revision = "video-checkpoint"
    pipeline = Cosmos3OmniDiffusersPipeline(od_config=od_config)

    assert stub_real_pipeline_init.load_config_calls[0]["kwargs"]["revision"] == od_config.revision
    assert pipeline.tokenizer.revision == od_config.revision
    assert pipeline.vae.revision == od_config.revision
    assert pipeline.weights_sources[0].revision == od_config.revision


def test_pipeline_init_uses_flow_unipc_with_cosmos3_defaults(stub_real_pipeline_init) -> None:
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3 import Cosmos3OmniDiffusersPipeline

    od_config = _make_od_config(sound_gen=False)
    od_config.flow_shift = 2.5

    pipeline = Cosmos3OmniDiffusersPipeline(od_config=od_config)

    assert len(stub_real_pipeline_init.load_config_calls) == 1
    assert len(stub_real_pipeline_init.from_config_calls) == 1
    call = stub_real_pipeline_init.from_config_calls[0]
    assert call["config"]["_class_name"] == "UniPCMultistepScheduler"
    assert call["kwargs"] == {
        "shift": 1.0,
        "use_dynamic_shifting": False,
        "prediction_type": "flow_prediction",
    }
    assert pipeline.is_distilled_model is False
    assert pipeline._engine_init_flow_shift == 2.5


@pytest.mark.parametrize("cfg_parallel_size,ulysses_degree", [(1, 1), (1, 2), (2, 1), (2, 2)])
@pytest.mark.parametrize(
    ("scheduler_class_name", "expected_distilled"),
    [
        ("FlowMatchEulerDiscreteScheduler", True),
        ("UniPCMultistepScheduler", False),
    ],
)
def test_pipeline_resolves_scheduler_class_from_checkpoint_file(
    tmp_path,
    stub_real_pipeline_init,
    monkeypatch: pytest.MonkeyPatch,
    scheduler_class_name: str,
    expected_distilled: bool,
    cfg_parallel_size: int,
    ulysses_degree: int,
) -> None:
    import json

    from vllm_omni.diffusion.models.cosmos3 import pipeline_cosmos3
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3 import Cosmos3OmniDiffusersPipeline
    from vllm_omni.diffusion.models.schedulers.scheduling_flow_unipc_multistep import (
        FlowUniPCMultistepScheduler as RealFlowUniPCMultistepScheduler,
    )

    t_list = [1.0, 0.75, 0.5, 0.25]
    scheduler_dir = tmp_path / "scheduler"
    scheduler_dir.mkdir()
    scheduler_config: dict[str, Any] = {"_class_name": scheduler_class_name}
    if expected_distilled:
        scheduler_config["fixed_step_sampler_config"] = {"sample_type": "sde", "t_list": t_list}
    (scheduler_dir / "scheduler_config.json").write_text(json.dumps(scheduler_config))

    class StubFlowUniPCScheduler(StubScheduler):
        from_config_calls: list[tuple[Any, dict[str, Any]]] = []

        @classmethod
        def load_config(cls, *args, **kwargs):
            return RealFlowUniPCMultistepScheduler.load_config(*args, **kwargs)

        @classmethod
        def from_config(cls, config, **kwargs):
            cls.from_config_calls.append((config, dict(kwargs)))
            return cls()

    class StubFlowMatchScheduler(StubScheduler):
        from_config_calls: list[tuple[Any, dict[str, Any]]] = []

        @classmethod
        def from_config(cls, config, **kwargs):
            cls.from_config_calls.append((config, dict(kwargs)))
            scheduler = cls()
            scheduler.config.fixed_step_sampler_config = config["fixed_step_sampler_config"]
            return scheduler

    monkeypatch.setattr(pipeline_cosmos3, "FlowUniPCMultistepScheduler", StubFlowUniPCScheduler)
    monkeypatch.setattr(
        pipeline_cosmos3,
        "FlowMatchEulerDiscreteScheduler",
        StubFlowMatchScheduler,
    )

    od_config = _make_od_config(sound_gen=False)
    od_config.model = str(tmp_path)
    od_config.parallel_config.cfg_parallel_size = cfg_parallel_size
    od_config.parallel_config.ulysses_degree = ulysses_degree
    if expected_distilled and cfg_parallel_size > 1:
        monkeypatch.setattr(
            pipeline_cosmos3.AutoTokenizer,
            "from_pretrained",
            lambda *args, **kwargs: pytest.fail("component loading must not start for distilled CFG parallelism"),
        )
        with pytest.raises(ValueError, match="Set --cfg-parallel-size 1 and use --ulysses-degree"):
            Cosmos3OmniDiffusersPipeline(od_config=od_config)
        assert StubFlowMatchScheduler.from_config_calls == []
        assert StubFlowUniPCScheduler.from_config_calls == []
        return

    pipeline = Cosmos3OmniDiffusersPipeline(od_config=od_config)

    assert pipeline.is_distilled_model is expected_distilled
    if expected_distilled:
        assert len(StubFlowMatchScheduler.from_config_calls) == 1
        assert StubFlowMatchScheduler.from_config_calls[0][1] == {"stochastic_sampling": True}
        assert StubFlowUniPCScheduler.from_config_calls == []
        assert pipeline._scheduler_init_t_list == t_list
    else:
        assert len(StubFlowUniPCScheduler.from_config_calls) == 1
        assert StubFlowMatchScheduler.from_config_calls == []
        assert not hasattr(pipeline, "_scheduler_init_t_list")


def test_distilled_pipeline_initializes_sde_scheduler(
    stub_real_pipeline_init,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3 import (
        Cosmos3OmniDiffusersPipeline,
        FlowMatchEulerDiscreteScheduler,
    )

    t_list = [1.0, 0.9375, 0.8333333333333334, 0.625]
    scheduler_config = {
        "_class_name": "FlowMatchEulerDiscreteScheduler",
        "shift": 1.0,
        "stochastic_sampling": False,
        "fixed_step_sampler_config": {
            "sample_type": "sde",
            "t_list": t_list,
        },
    }
    monkeypatch.setattr(
        stub_real_pipeline_init,
        "load_config",
        classmethod(lambda cls, *args, **kwargs: scheduler_config),
    )

    pipeline = Cosmos3OmniDiffusersPipeline(od_config=_make_od_config(sound_gen=False))
    assert pipeline.is_distilled_model is True
    assert isinstance(pipeline.scheduler, FlowMatchEulerDiscreteScheduler)
    assert pipeline.scheduler.config.stochastic_sampling is True
    assert pipeline._scheduler_init_t_list == t_list


@pytest.mark.parametrize(
    ("fixed_step_config", "error_pattern"),
    [
        pytest.param(
            {"t_list": [1.0, 0.5]},
            r"fixed_step_sampler_config\.sample_type=sde",
            id="missing-sample-type",
        ),
        pytest.param(
            {"sample_type": "ode", "t_list": [1.0, 0.5]},
            r"fixed_step_sampler_config\.sample_type=sde",
            id="unsupported-sample-type",
        ),
        pytest.param(
            {"sample_type": "sde"},
            r"non-empty fixed_step_sampler_config\.t_list",
            id="missing-t-list",
        ),
        pytest.param(
            {"sample_type": "sde", "t_list": []},
            r"non-empty fixed_step_sampler_config\.t_list",
            id="empty-t-list",
        ),
    ],
)
def test_distilled_scheduler_validates_fixed_step_config(
    stub_real_pipeline_init,
    monkeypatch: pytest.MonkeyPatch,
    fixed_step_config: dict[str, Any],
    error_pattern: str,
) -> None:
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3 import (
        Cosmos3OmniDiffusersPipeline,
    )

    scheduler_config = {
        "_class_name": "FlowMatchEulerDiscreteScheduler",
        "fixed_step_sampler_config": fixed_step_config,
    }
    monkeypatch.setattr(
        stub_real_pipeline_init,
        "load_config",
        classmethod(lambda cls, *args, **kwargs: scheduler_config),
    )

    with pytest.raises(ValueError, match=error_pattern):
        Cosmos3OmniDiffusersPipeline(od_config=_make_od_config(sound_gen=False))


def test_pipeline_init_selects_edge_transformer_from_backbone_type(stub_real_pipeline_init) -> None:
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3 import (
        COSMOS3_EDGE_VIDEO_DEFAULT_FLOW_SHIFT,
        Cosmos3OmniDiffusersPipeline,
    )
    from vllm_omni.diffusion.models.cosmos3.transformer_cosmos3_edge import (
        COSMOS3_EDGE_BACKBONE_TYPE,
        Cosmos3EdgeVFMTransformer,
    )

    pipeline = Cosmos3OmniDiffusersPipeline(
        od_config=_make_od_config(
            sound_gen=False,
            tf_model_config_overrides={
                "backbone_type": COSMOS3_EDGE_BACKBONE_TYPE,
                "qk_norm_for_text": False,
                "latent_channel": 48,
                "latent_patch_size": 2,
                "temporal_compression_factor": 4,
                "layer_norm_epsilon": 1e-5,
            },
        )
    )

    assert isinstance(pipeline.transformer, Cosmos3EdgeVFMTransformer)
    assert pipeline.is_edge_model is True
    assert pipeline._engine_init_flow_shift == COSMOS3_EDGE_VIDEO_DEFAULT_FLOW_SHIFT


def test_pipeline_init_does_not_select_edge_from_model_index_class_name(stub_real_pipeline_init) -> None:
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3 import Cosmos3OmniDiffusersPipeline
    from vllm_omni.diffusion.models.cosmos3.transformer_cosmos3 import Cosmos3VFMTransformer
    from vllm_omni.diffusion.models.cosmos3.transformer_cosmos3_edge import Cosmos3EdgeVFMTransformer

    pipeline = Cosmos3OmniDiffusersPipeline(
        od_config=_make_od_config(
            sound_gen=False,
            model_config={"_class_name": "Cosmos3EdgeOmniDiffusersPipeline"},
        )
    )

    assert isinstance(pipeline.transformer, Cosmos3VFMTransformer)
    assert not isinstance(pipeline.transformer, Cosmos3EdgeVFMTransformer)


def test_flow_unipc_reuses_scheduler_and_forwards_each_request_shift(make_cosmos3_pipeline) -> None:
    pipeline = make_cosmos3_pipeline()
    scheduler = pipeline.scheduler

    assert pipeline._engine_init_flow_shift == 10.0
    assert pipeline._current_flow_shift == 10.0
    assert scheduler.config.flow_shift == 1.0

    for shift in (3.0, 10.0):
        pipeline._set_flow_shift(shift)
        pipeline._set_timesteps(4, torch.device("cpu"), shift=pipeline._current_flow_shift)

    assert pipeline.scheduler is scheduler
    assert pipeline._current_flow_shift == 10.0
    assert [call["shift"] for call in scheduler.set_timesteps_calls] == [3.0, 10.0]
    assert all(call["num_inference_steps"] == 4 for call in scheduler.set_timesteps_calls)
    assert all(call["sigmas"] is None for call in scheduler.set_timesteps_calls)


def test_flow_unipc_reproducible_with_same_seed(make_cosmos3_pipeline) -> None:
    from vllm_omni.diffusion.models.schedulers.scheduling_flow_unipc_multistep import (
        FlowUniPCMultistepScheduler,
    )

    pipeline = make_cosmos3_pipeline()
    pipeline.scheduler = FlowUniPCMultistepScheduler(
        shift=1.0,
        use_dynamic_shifting=False,
        prediction_type="flow_prediction",
    )
    pipeline._format_and_tokenize_prompts = lambda *args, **kwargs: (
        _ids(1),
        _mask(),
        _ids(0),
        _mask(),
    )

    def run(seed: int) -> torch.Tensor:
        request = make_request_batch(
            {"prompt": "A test video.", "modalities": ["video"]},
            make_sampling_params(
                seed=seed,
                guidance_scale=1.0,
                guidance_scale_provided=True,
                num_inference_steps=4,
                num_frames=5,
                height=16,
                width=16,
                extra_args={"flow_shift": 3.0},
            ),
        )
        output = pipeline.forward(request)
        return output.media.video.tensor

    first = run(123)
    second = run(123)
    different_seed = run(456)

    torch.testing.assert_close(first, second)
    assert not torch.equal(first, different_seed)


def _run_trajectory_video(pipeline, **sampling_overrides):
    from vllm_omni.diffusion.models.schedulers.scheduling_flow_unipc_multistep import (
        FlowUniPCMultistepScheduler,
    )

    pipeline.scheduler = FlowUniPCMultistepScheduler(
        shift=1.0,
        use_dynamic_shifting=False,
        prediction_type="flow_prediction",
    )
    pipeline._format_and_tokenize_prompts = lambda *args, **kwargs: (_ids(1), _mask(), _ids(0), _mask())
    params = dict(
        seed=123,
        guidance_scale=1.0,
        guidance_scale_provided=True,
        num_inference_steps=4,
        num_frames=5,
        height=16,
        width=16,
        extra_args={"flow_shift": 3.0},
    )
    params.update(sampling_overrides)
    request = make_request_batch({"prompt": "A test video.", "modalities": ["video"]}, make_sampling_params(**params))
    return pipeline.forward(request)


def test_trajectory_latents_are_returned_per_step(make_cosmos3_pipeline) -> None:
    from diffusers.utils.torch_utils import randn_tensor

    pipeline = make_cosmos3_pipeline()
    output = _run_trajectory_video(pipeline, return_trajectory_latents=True)

    # The trajectory travels as a structured payload, not in the legacy fields.
    assert output.trajectory_latents is None and output.trajectory_timesteps is None
    trajectory = output.output["payload"]["trajectory"]
    # Initial latent plus one latent per step, each [1, C, T_lat, H_lat, W_lat].
    assert tuple(trajectory["latents"].shape) == (5, 1, 2, 2, 2, 2)
    assert tuple(trajectory["timesteps"].shape) == (4,)
    torch.testing.assert_close(trajectory["timesteps"], pipeline.scheduler.timesteps.float().cpu())
    # Entry 0 is the initial noise for this seed; the entries differ step to step.
    noise = randn_tensor((1, 2, 2, 2, 2), generator=torch.Generator().manual_seed(123), dtype=torch.float32)
    torch.testing.assert_close(trajectory["latents"][0], noise)
    assert not torch.equal(trajectory["latents"][-1], trajectory["latents"][0])


def test_trajectory_latents_do_not_change_the_result(make_cosmos3_pipeline) -> None:
    pipeline = make_cosmos3_pipeline()
    plain = _run_trajectory_video(pipeline)
    traced = _run_trajectory_video(pipeline, return_trajectory_latents=True)

    assert plain.media is not None and plain.output is None
    torch.testing.assert_close(traced.output["payload"]["video"], plain.media.video.tensor)


def test_trajectory_payload_reaches_the_request_output(make_cosmos3_pipeline) -> None:
    """Postprocessor and output formatter carry the payload to ``OmniRequestOutput``."""
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3 import get_cosmos3_post_process_func
    from vllm_omni.diffusion.output_formatter import _trajectory_payload, normalize_diffusion_postprocess_output

    pipeline = make_cosmos3_pipeline()
    output = _run_trajectory_video(pipeline, return_trajectory_latents=True)
    postprocess = get_cosmos3_post_process_func(SimpleNamespace(model_config={"guardrails": False}))
    processed = postprocess(output.output, sampling_params=make_sampling_params(extra_args={"guardrails": False}))

    assert set(processed["payload"]) == {"video", "trajectory"}
    normalized = normalize_diffusion_postprocess_output(processed)
    assert normalized.primary_key == "video"
    trajectory = _trajectory_payload(normalized, output)
    assert tuple(trajectory["latents"].shape) == (5, 1, 2, 2, 2, 2)
    assert tuple(trajectory["timesteps"].shape) == (4,)


def test_trajectory_payload_stacks_streams_and_denoising_loops() -> None:
    """Every stream is ``[steps + 1, N, ...]``; loops run one after the other are joined along ``N``."""
    from vllm_omni.diffusion.models.cosmos3 import pipeline_cosmos3 as module

    assert module._begin_trajectory_run(None) is None
    assert module._trajectory_payload(None) is None
    assert module._with_trajectory({"video": 1}, None) == {"video": 1}

    trajectory: dict[str, list] = {"runs": []}
    for offset in (0.0, 10.0):  # two loops, e.g. two transfer chunks
        run = module._begin_trajectory_run(trajectory)
        module._record_trajectory_step(
            run, None, torch.full((1, 2, 1, 1, 1), offset), sound_latents=torch.zeros(1, 3, 4)
        )
        for step, timestep in enumerate((900.0, 500.0), start=1):
            module._record_trajectory_step(
                run,
                torch.tensor(timestep),
                torch.full((1, 2, 1, 1, 1), offset + step),
                sound_latents=torch.full((1, 3, 4), float(step)),
            )

    payload = module._trajectory_payload(trajectory)
    assert set(payload) == {"latents", "audio_latents", "timesteps"}
    assert tuple(payload["latents"].shape) == (3, 2, 2, 1, 1, 1)
    assert tuple(payload["audio_latents"].shape) == (3, 2, 3, 4)
    assert payload["timesteps"].tolist() == [900.0, 500.0]
    # Step index first, then the loop: loop 1 holds 10, 11, 12.
    assert payload["latents"][:, 1, 0, 0, 0, 0].tolist() == [10.0, 11.0, 12.0]

    flat = module._with_trajectory({"video": "v", "audio": "a"}, trajectory)
    assert set(flat["payload"]) == {"video", "audio", "trajectory"}
    envelope = module._with_trajectory({"payload": {"actions": "x"}, "metadata": {"k": 1}}, trajectory)
    assert set(envelope["payload"]) == {"actions", "trajectory"} and envelope["metadata"] == {"k": 1}


def test_trajectory_survives_postprocessing_for_audio_and_action_outputs() -> None:
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3 import get_cosmos3_post_process_func

    postprocess = get_cosmos3_post_process_func(SimpleNamespace(model_config={"guardrails": False}))
    params = make_sampling_params(extra_args={"guardrails": False})
    trajectory = {"latents": torch.zeros(2, 1, 2, 1, 1, 1), "timesteps": torch.zeros(1)}
    video = torch.zeros(1, 3, 5, 16, 16)

    with_audio = postprocess(
        {"payload": {"video": video, "audio": torch.zeros(1, 2, 8), "audio_sample_rate": 10, "trajectory": trajectory}},
        sampling_params=params,
    )
    assert with_audio["trajectory"] is trajectory and with_audio["audio_sample_rate"] == 10

    action_only = postprocess(
        {"payload": {"actions": torch.zeros(1, 2, 2), "trajectory": trajectory}, "metadata": {"actions": {}}},
        sampling_params=params,
    )
    assert action_only["payload"]["trajectory"] is trajectory and "actions" in action_only["payload"]


def test_trajectory_latents_cover_every_image_of_a_request(make_cosmos3_pipeline) -> None:
    from vllm_omni.diffusion.models.schedulers.scheduling_flow_unipc_multistep import (
        FlowUniPCMultistepScheduler,
    )

    pipeline = make_cosmos3_pipeline()
    pipeline.scheduler = FlowUniPCMultistepScheduler(
        shift=1.0, use_dynamic_shifting=False, prediction_type="flow_prediction"
    )
    pipeline._format_and_tokenize_prompts = lambda *args, **kwargs: (_ids(1), _mask(), _ids(0), _mask())
    request = make_request_batch(
        {"prompt": "A test image.", "modalities": ["image"]},
        make_sampling_params(
            seed=123,
            guidance_scale=1.0,
            guidance_scale_provided=True,
            num_inference_steps=4,
            height=16,
            width=16,
            num_outputs_per_prompt=2,
            return_trajectory_latents=True,
            extra_args={"flow_shift": 3.0},
        ),
    )
    trajectory = pipeline.forward(request).output["payload"]["trajectory"]

    # [steps + 1, images, C, 1, H_lat, W_lat]; the two images start from different noise.
    assert tuple(trajectory["latents"].shape) == (5, 2, 2, 1, 2, 2)
    assert tuple(trajectory["timesteps"].shape) == (4,)
    assert not torch.equal(trajectory["latents"][0, 0], trajectory["latents"][0, 1])


def _run_request_latents_video(pipeline, *, seed: int = 123, latents: Any = None, **sampling_overrides):
    output = _run_trajectory_video(pipeline, seed=seed, latents=latents, **sampling_overrides)
    return output.media.video.tensor


def test_request_latents_replace_the_random_draw(make_cosmos3_pipeline) -> None:
    """``sampling_params.latents`` is the initial noise: with a deterministic sampler the seed stops mattering."""
    from diffusers.utils.torch_utils import randn_tensor

    pipeline = make_cosmos3_pipeline()
    shape = (1, 2, 2, 2, 2)  # [1, C, (5 - 1) // 4 + 1, 16 // 8, 16 // 8]
    noise = randn_tensor(shape, generator=torch.Generator().manual_seed(123), dtype=torch.float32)
    supplied = noise.clone()

    seeded = _run_request_latents_video(pipeline, seed=123)
    from_latents = _run_request_latents_video(pipeline, seed=456, latents=supplied)
    without_batch_dim = _run_request_latents_video(pipeline, seed=789, latents=supplied[0])
    other_noise = _run_request_latents_video(pipeline, seed=123, latents=torch.zeros(shape))

    # Supplying the noise the seed would have drawn reproduces the seeded run.
    torch.testing.assert_close(from_latents, seeded)
    torch.testing.assert_close(without_batch_dim, seeded)
    assert not torch.equal(other_noise, seeded)
    # The caller's tensor is not modified.
    torch.testing.assert_close(supplied, noise)


def test_request_latents_advance_the_generator_like_a_draw(make_cosmos3_pipeline) -> None:
    """Supplied noise still consumes the draw it replaces, so later draws keep their seeded values."""
    from diffusers.utils.torch_utils import randn_tensor

    pipeline = make_cosmos3_pipeline()
    shape = (1, 2, 2, 2, 2)
    seeded = torch.Generator().manual_seed(123)
    supplied = torch.Generator().manual_seed(123)

    drawn = pipeline._initial_noise(shape, seeded)
    replaced = pipeline._initial_noise(shape, supplied, latents=torch.zeros(shape))

    assert torch.equal(replaced, torch.zeros(shape))
    assert not torch.equal(drawn, replaced)
    # Both generators are at the same position: the next draw is identical.
    torch.testing.assert_close(
        randn_tensor((4,), generator=seeded, dtype=torch.float32),
        randn_tensor((4,), generator=supplied, dtype=torch.float32),
    )


def test_request_latents_reproduce_a_seeded_stochastic_sampler_step(make_cosmos3_pipeline) -> None:
    """Distilled checkpoints sample stochastically from the request generator at every step.

    Supplying the noise the seed would have drawn must leave that generator where the
    seeded run has it, so the step's own noise and therefore the result are reproduced.
    """
    # The scheduler class the pipeline itself uses for distilled checkpoints.
    from diffusers import FlowMatchEulerDiscreteScheduler

    pipeline = make_cosmos3_pipeline()
    shape = (1, 2, 2, 2, 2)
    model_output = torch.linspace(-1.0, 1.0, steps=16).reshape(shape)

    def first_step(latents: torch.Tensor | None, seed: int = 123) -> torch.Tensor:
        scheduler = FlowMatchEulerDiscreteScheduler(stochastic_sampling=True)
        scheduler.set_timesteps(4, device="cpu")
        generator = torch.Generator().manual_seed(seed)
        sample = pipeline._initial_noise(shape, generator, latents=latents)
        return scheduler.step(model_output, scheduler.timesteps[0], sample, generator=generator, return_dict=False)[0]

    seeded_noise = pipeline._initial_noise(shape, torch.Generator().manual_seed(123))
    seeded = first_step(None)
    # Same seed: the supplied noise replaces the draw and the step's own noise is unchanged.
    torch.testing.assert_close(first_step(seeded_noise.clone()), seeded)
    # Another seed: the initial noise is the same, the step's own noise is not.
    assert not torch.equal(first_step(seeded_noise.clone(), seed=456), seeded)


def test_request_video_noise_leaves_the_sound_draw_seeded(make_cosmos3_pipeline) -> None:
    """Supplying only the video noise does not shift the sound noise drawn after it."""
    pipeline = make_cosmos3_pipeline()
    calls = _capture_diffuse_inputs(pipeline)
    pipeline.transformer = pipeline.transformer.__class__(latent_channel_size=2, sound_gen=True, sound_dim=3)
    pipeline.transformer.sound_latent_frames_for_sequence_parallel = lambda **kwargs: kwargs["sound_frames"]
    pipeline._sound_tokenizer = SimpleNamespace(sample_rate=10, latent_ch=3, hop_size=4)
    pipeline._resolve_sound_target_samples = lambda *args: (20, 2.0, 10)
    pipeline._decode_sound_latents = lambda *args: torch.ones(1, 2, 20)

    seeded = _run_sound_request(pipeline, calls, seed=123)
    video_only = _run_sound_request(pipeline, calls, seed=123, latents=torch.zeros_like(seeded["latents"]))

    torch.testing.assert_close(video_only["sound_latents"], seeded["sound_latents"])


def test_request_latents_reject_wrong_shape(make_cosmos3_pipeline) -> None:
    pipeline = make_cosmos3_pipeline()

    with pytest.raises(ValueError, match="initial video noise shape mismatch"):
        _run_request_latents_video(pipeline, latents=torch.zeros(1, 2, 3, 2, 2))


def _capture_diffuse_inputs(pipeline) -> list[dict[str, Any]]:
    """Stub everything around latent preparation and record what reaches the denoising loop."""
    calls: list[dict[str, Any]] = []

    def fake_diffuse(**kwargs):
        calls.append(kwargs)
        outputs = [kwargs["latents"]]
        if kwargs.get("action_latents") is not None:
            outputs.append(kwargs["action_latents"])
        if kwargs.get("sound_latents") is not None:
            outputs.append(kwargs["sound_latents"])
        return outputs[0] if len(outputs) == 1 else tuple(outputs)

    pipeline.diffuse = fake_diffuse
    pipeline._format_and_tokenize_prompts = lambda *args, **kwargs: (_ids(2), _mask(), _ids(1), _mask())
    pipeline._set_flow_shift = lambda target: setattr(pipeline, "_current_flow_shift", float(target))
    pipeline._decode_latents = lambda latents: latents
    return calls


def _run_sound_request(pipeline, calls, **sampling_overrides):
    pipeline.forward(
        make_request_batch(
            {"prompt": "A robot", "modalities": ["video"], "generate_sound": True},
            make_sampling_params(num_frames=9, frame_rate=3.0, height=16, width=16, **sampling_overrides),
        )
    )
    return calls[-1]


def test_request_noise_for_sound_uses_audio_latents(make_cosmos3_pipeline) -> None:
    """``sampling_params.audio_latents`` is the initial sound noise; video noise stays seeded."""
    pipeline = make_cosmos3_pipeline()
    calls = _capture_diffuse_inputs(pipeline)
    pipeline.transformer = pipeline.transformer.__class__(latent_channel_size=2, sound_gen=True, sound_dim=3)
    # The stub transformer has no sequence-parallel layout; keep the frame count as is.
    pipeline.transformer.sound_latent_frames_for_sequence_parallel = lambda **kwargs: kwargs["sound_frames"]
    pipeline._sound_tokenizer = SimpleNamespace(sample_rate=10, latent_ch=3, hop_size=4)
    pipeline._resolve_sound_target_samples = lambda *args: (20, 2.0, 10)
    pipeline._decode_sound_latents = lambda *args: torch.ones(1, 2, 20)

    seeded = _run_sound_request(pipeline, calls, seed=123)
    sound_noise = seeded["sound_latents"].clone()
    assert tuple(sound_noise.shape) == (1, 3, 5)

    # Same sound noise under another seed: sound is reproduced, video is not.
    supplied = _run_sound_request(pipeline, calls, seed=456, audio_latents=sound_noise)
    torch.testing.assert_close(supplied["sound_latents"], sound_noise)
    assert not torch.equal(supplied["latents"], seeded["latents"])

    # Video and sound noise together reproduce the seeded request exactly.
    both = _run_sound_request(
        pipeline, calls, seed=789, latents=seeded["latents"].clone(), audio_latents=sound_noise[0]
    )
    torch.testing.assert_close(both["latents"], seeded["latents"])
    torch.testing.assert_close(both["sound_latents"], sound_noise)

    with pytest.raises(ValueError, match="initial sound noise shape mismatch"):
        _run_sound_request(pipeline, calls, audio_latents=torch.zeros(1, 3, 7))


def test_request_noise_for_action_uses_action_latents(make_cosmos3_pipeline) -> None:
    """``sampling_params.action_latents`` is the initial action noise."""
    from diffusers.utils.torch_utils import randn_tensor

    pipeline = make_cosmos3_pipeline()
    calls = _capture_diffuse_inputs(pipeline)
    pipeline.transformer = pipeline.transformer.__class__(latent_channel_size=2, action_gen=True, action_dim=4)
    pipeline._prepare_latents_i2v = lambda *args, **kwargs: (
        torch.zeros(1, 2, 1, 1, 1),
        torch.ones(1, 1, 1, 1, 1),
        torch.zeros(1, 2, 1, 1, 1),
    )

    def run(seed: int, action_latents: torch.Tensor | None = None):
        pipeline.forward(
            make_request_batch(
                {
                    "prompt": "Pick the block.",
                    "modalities": ["video"],
                    "additional_information": {"preprocessed_image": torch.zeros(1, 3, 16, 16)},
                },
                make_sampling_params(
                    seed=seed,
                    height=16,
                    width=16,
                    action_latents=action_latents,
                    extra_args={
                        "action_mode": "policy",
                        "action_chunk_size": 2,
                        "raw_action_dim": 2,
                        "domain_name": "bridge_orig_lerobot",
                    },
                ),
            )
        )
        return calls[-1]["action_latents"]

    seeded = run(123)
    # The action noise is the first draw of the request generator.
    noise = randn_tensor((1, 2, 4), generator=torch.Generator().manual_seed(123), dtype=torch.float32)
    supplied_noise = noise.clone()
    supplied = run(456, action_latents=supplied_noise)

    torch.testing.assert_close(supplied, seeded)
    assert not torch.equal(run(456), seeded)
    # Dimensions beyond raw_action_dim are zeroed as for drawn noise; the caller's tensor is untouched.
    assert torch.count_nonzero(supplied[:, :, 2:]) == 0
    torch.testing.assert_close(supplied_noise, noise)

    with pytest.raises(ValueError, match="initial action noise shape mismatch"):
        run(123, action_latents=torch.zeros(1, 3, 4))


def test_request_noise_rejects_streams_the_request_does_not_generate(make_cosmos3_pipeline) -> None:
    pipeline = make_cosmos3_pipeline()

    with pytest.raises(ValueError, match="audio_latents was supplied, but this request does not generate sound"):
        _run_request_latents_video(pipeline, audio_latents=torch.zeros(1, 3, 5))
    with pytest.raises(ValueError, match="action_latents was supplied, but this request does not generate actions"):
        _run_request_latents_video(pipeline, action_latents=torch.zeros(1, 2, 4))
    with pytest.raises(ValueError, match="initial video noise must be a torch.Tensor"):
        _run_request_latents_video(pipeline, latents=[[0.0]])


def test_distilled_set_timesteps_uses_fixed_sigma_schedule(make_cosmos3_pipeline) -> None:
    pipeline = make_cosmos3_pipeline()
    pipeline.is_distilled_model = True
    pipeline._scheduler_init_t_list = [1.0, 0.75, 0.5, 0.25]

    pipeline._set_timesteps(
        num_inference_steps=99,
        device=torch.device("cpu"),
        shift=7.0,
    )

    assert pipeline.scheduler.set_timesteps_calls == [
        {
            "num_inference_steps": None,
            "device": torch.device("cpu"),
            "shift": None,
            "sigmas": pipeline._scheduler_init_t_list,
        }
    ]


def test_pipeline_init_passes_tokenizer_attrs_into_transformer(
    stub_real_pipeline_init,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_omni.diffusion.models.cosmos3 import sound_tokenizer
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3 import Cosmos3OmniDiffusersPipeline

    stub_tokenizer = sound_tokenizer.Cosmos3SoundTokenizer(
        StubCosmos3AVAE(sample_rate=32000, audio_channels=2, io_channels=5, hop_size=800)
    )
    monkeypatch.setattr(
        sound_tokenizer.Cosmos3SoundTokenizer,
        "from_config",
        classmethod(lambda cls, od_config: stub_tokenizer),
    )

    pipeline = Cosmos3OmniDiffusersPipeline(od_config=_make_od_config(sound_gen=True))

    assert pipeline._sound_tokenizer is stub_tokenizer
    assert pipeline.transformer.sound_gen is True
    assert pipeline.transformer.sound_dim == pipeline._sound_tokenizer.latent_ch == 5
    assert pipeline.transformer.sound_latent_fps == pipeline._sound_tokenizer.latent_fps == 40.0
    assert pipeline.transformer.audio_proj_in.in_features == 5
    assert pipeline.transformer.audio_proj_out.out_features == 5


@pytest.mark.parametrize(
    ("prompt", "mode"),
    [
        ("A mountain lake.", "video"),
        ({"prompt": "A mountain lake."}, "video"),
        ({"prompt": "A mountain lake.", "modalities": None}, "video"),
        ({"prompt": "A mountain lake.", "modalities": []}, "video"),
        ({"prompt": "A mountain lake.", "modalities": ["video"]}, "video"),
        ({"prompt": "A mountain lake.", "modalities": ["text", "audio"]}, "video"),
        ({"prompt": "A mountain lake.", "modalities": "image"}, "image"),
        ({"prompt": "A mountain lake.", "modalities": ["image"]}, "image"),
        ({"prompt": "A mountain lake.", "modalities": ["text", "image"]}, "image"),
    ],
)
def test_preprocess_output_mode_matches_forward(make_cosmos3_pipeline, prompt, mode) -> None:
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3 import get_cosmos3_pre_process_func

    pipeline = make_cosmos3_pipeline()
    request = OmniDiffusionRequest(
        request_id="mode",
        prompt=prompt,
        sampling_params=OmniDiffusionSamplingParams(
            height=720, width=1280, num_frames=193, num_inference_steps=None, guidance_scale=1.0
        ),
    )

    assert get_cosmos3_pre_process_func(pipeline.od_config)(request) is request
    assert request.batch_compatibility_key == ("cosmos3", mode, None, False, None)
    assert request.sampling_params.num_inference_steps is None
    assert request.sampling_params.num_frames == 193
    assert pipeline._is_t2i_request(DiffusionRequestBatch(requests=[request])) == (mode == "image")


@pytest.mark.parametrize(
    "prompt_fields",
    [
        {"action_mode": "policy"},
        {"additional_information": {"action_mode": "policy"}},
        {"generate_sound": True},
        {"sound_gen": "true"},
        {"edge": True},
        {"blur": {"preset_blur_strength": "low"}},
    ],
)
def test_preprocess_key_separates_prompt_level_schedule_modes(make_cosmos3_pipeline, prompt_fields) -> None:
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3 import get_cosmos3_pre_process_func

    preprocess = get_cosmos3_pre_process_func(make_cosmos3_pipeline().od_config)

    def key(request_id, **fields):
        request = OmniDiffusionRequest(
            request_id=request_id,
            prompt={"prompt": "A mountain lake.", **fields},
            sampling_params=OmniDiffusionSamplingParams(num_inference_steps=None),
        )
        return preprocess(request).batch_compatibility_key

    plain = key("plain")
    assert key("same-plain") == plain
    assert key("variant", **prompt_fields) != plain
    # Transfer chunking depends on input length, so transfer requests never share a key.
    if "edge" in prompt_fields or "blur" in prompt_fields:
        assert key("variant-a", **prompt_fields) != key("variant-b", **prompt_fields)
    else:
        assert key("variant-a", **prompt_fields) == key("variant-b", **prompt_fields)


@pytest.mark.parametrize("modalities", [["image", "video"], ["invalid"]])
def test_preprocess_rejects_invalid_output_mode(make_cosmos3_pipeline, modalities) -> None:
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3 import get_cosmos3_pre_process_func

    request = OmniDiffusionRequest(
        request_id="invalid-mode",
        prompt={"prompt": "A mountain lake.", "modalities": modalities},
        sampling_params=OmniDiffusionSamplingParams(),
    )
    with pytest.raises(ValueError, match="both image and video|Incorrect modality"):
        get_cosmos3_pre_process_func(make_cosmos3_pipeline().od_config)(request)


def test_preprocess_i2v_image_and_action_video_inputs() -> None:
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3 import get_cosmos3_pre_process_func

    preprocess = get_cosmos3_pre_process_func(SimpleNamespace(model_config={"guardrails": False}, tf_model_config=None))
    i2v = SimpleNamespace(
        prompt={"prompt": "A slow camera push.", "multi_modal_data": {"image": Image.new("RGB", (320, 160))}},
        sampling_params=make_sampling_params(height=None, width=None, extra_args={}),
    )

    result = preprocess(i2v)
    assert result.batch_compatibility_key == ("cosmos3", "video", None, False, None)
    assert (result.sampling_params.height, result.sampling_params.width) == (672, 1344)
    assert tuple(result.prompt["additional_information"]["preprocessed_image"].shape[-2:]) == (672, 1344)

    frames = [Image.new("RGB", (8, 4), color) for color in ("red", "green", "blue")]
    action = SimpleNamespace(
        prompt={"prompt": "Move.", "multi_modal_data": {"video": frames}},
        sampling_params=make_sampling_params(height=16, width=32, extra_args={"action_mode": "forward_dynamics"}),
    )

    additional = preprocess(action).prompt["additional_information"]
    assert tuple(additional["preprocessed_image"].shape) == (1, 3, 16, 32)
    assert tuple(additional["preprocessed_video"].shape) == (1, 3, 3, 16, 32)

    frames = [Image.new("RGB", (8, 4), color) for color in ("red", "green", "blue", "yellow", "purple", "black")]
    v2v = SimpleNamespace(
        prompt={"prompt": "Continue.", "multi_modal_data": {"video": frames}},
        sampling_params=make_sampling_params(
            height=16,
            width=32,
            extra_args={"condition_frame_indexes_vision": [0, 1], "condition_video_keep": "last"},
        ),
    )
    additional = preprocess(v2v).prompt["additional_information"]
    assert tuple(additional["preprocessed_video"].shape) == (1, 3, 5, 16, 32)
    assert additional["condition_frame_indexes_vision"] == [0, 1]


def test_preprocess_i2v_center_crops_mismatched_aspect_ratio() -> None:
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3 import get_cosmos3_pre_process_func

    # Portrait 480x800: red top band, green middle, blue bottom band.
    image = Image.new("RGB", (480, 800), (0, 255, 0))
    image.paste((255, 0, 0), (0, 0, 480, 200))
    image.paste((0, 0, 255), (0, 600, 480, 800))
    preprocess = get_cosmos3_pre_process_func(SimpleNamespace(model_config={"guardrails": False}, tf_model_config=None))
    request = SimpleNamespace(
        prompt={"prompt": "A slow camera push.", "multi_modal_data": {"image": image}},
        sampling_params=make_sampling_params(height=192, width=320, extra_args={}),
    )

    preprocessed = preprocess(request).prompt["additional_information"]["preprocessed_image"]

    # Scaled to cover 320x192 and center cropped: only the green middle is
    # kept, so the red and blue bands do not appear.
    assert tuple(preprocessed.shape[-2:]) == (192, 320)
    red, green, blue = preprocessed[0].float().mean(dim=(1, 2)).tolist()
    assert green > 0.9
    assert red < -0.9
    assert blue < -0.9


def test_preprocess_action_image_with_explicit_size_is_stretched() -> None:
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3 import get_cosmos3_pre_process_func

    # 16:9 frame with a red bottom band, requested at 4:3.
    image = Image.new("RGB", (640, 360), (0, 255, 0))
    image.paste((255, 0, 0), (0, 300, 640, 360))
    preprocess = get_cosmos3_pre_process_func(SimpleNamespace(model_config={"guardrails": False}, tf_model_config=None))
    request = SimpleNamespace(
        prompt={"prompt": "Move the arm.", "multi_modal_data": {"image": image}},
        sampling_params=make_sampling_params(
            height=480, width=640, extra_args={"action_mode": "forward_dynamics", "domain_name": "umi"}
        ),
    )

    preprocessed = preprocess(request).prompt["additional_information"]["preprocessed_image"]

    # Stretched to 640x480, so the red band stays at the bottom and no
    # mirrored padding is added below it.
    assert tuple(preprocessed.shape[-2:]) == (480, 640)
    bottom_red = preprocessed[0, 0, -40:].float().mean().item()
    assert bottom_red > 0.9


def _action_frame_with_red_bottom_band() -> Image.Image:
    # 16:10 frame, so the 480p action bucket (832x480) does not match it.
    image = Image.new("RGB", (640, 400), (0, 255, 0))
    image.paste((255, 0, 0), (0, 360, 640, 400))
    return image


def test_preprocess_action_image_without_size_is_padded() -> None:
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3 import get_cosmos3_pre_process_func

    preprocess = get_cosmos3_pre_process_func(SimpleNamespace(model_config={"guardrails": False}, tf_model_config=None))
    request = SimpleNamespace(
        prompt={"prompt": "Move the arm.", "multi_modal_data": {"image": _action_frame_with_red_bottom_band()}},
        sampling_params=make_sampling_params(
            height=None, width=None, extra_args={"action_mode": "forward_dynamics", "domain_name": "umi"}
        ),
    )

    result = preprocess(request)
    preprocessed = result.prompt["additional_information"]["preprocessed_image"]

    # The size comes from the bucket and the frame is padded, not stretched:
    # the bottom rows mirror the green content above the red band.
    assert (result.sampling_params.height, result.sampling_params.width) == (480, 832)
    assert tuple(preprocessed.shape[-2:]) == (480, 832)
    bottom_red = preprocessed[0, 0, -20:].float().mean().item()
    assert bottom_red < -0.9


def test_preprocess_action_video_with_explicit_size_is_padded() -> None:
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3 import get_cosmos3_pre_process_func

    preprocess = get_cosmos3_pre_process_func(SimpleNamespace(model_config={"guardrails": False}, tf_model_config=None))
    frames = [_action_frame_with_red_bottom_band() for _ in range(3)]
    request = SimpleNamespace(
        prompt={"prompt": "Move the arm.", "multi_modal_data": {"video": frames}},
        sampling_params=make_sampling_params(
            height=480, width=832, extra_args={"action_mode": "forward_dynamics", "domain_name": "umi"}
        ),
    )

    preprocessed = preprocess(request).prompt["additional_information"]["preprocessed_image"]

    # The serving layer never resized video frames, so the first frame is
    # padded like before.
    bottom_red = preprocessed[0, 0, -20:].float().mean().item()
    assert bottom_red < -0.9


def test_preprocess_v2v_decodes_uploaded_video_path(tmp_path) -> None:
    """Serving may pass multipart uploads as /tmp/...mp4 path lists (#8073)."""
    imageio = pytest.importorskip("imageio.v3")

    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3 import get_cosmos3_pre_process_func

    frames = [np.full((16, 32, 3), i * 40, dtype=np.uint8) for i in range(6)]
    video_path = tmp_path / "vllm_omni_video_reference_test.mp4"
    imageio.imwrite(video_path, frames, fps=4, codec="libx264")

    preprocess = get_cosmos3_pre_process_func(SimpleNamespace(model_config={"guardrails": False}, tf_model_config=None))
    request = SimpleNamespace(
        prompt={"prompt": "Continue.", "multi_modal_data": {"video": [str(video_path)]}},
        sampling_params=make_sampling_params(
            height=16,
            width=32,
            extra_args={"condition_frame_indexes_vision": [0, 1], "condition_video_keep": "first"},
        ),
    )

    additional = preprocess(request).prompt["additional_information"]
    # condition_frame_indexes_vision=[0,1] => 5 pixel frames after VAE indexing.
    assert tuple(additional["preprocessed_video"].shape) == (1, 3, 5, 16, 32)
    assert additional["condition_frame_indexes_vision"] == [0, 1]


def test_decode_path_video_frames_honors_max_frames_and_keep(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("imageio.v3")
    import imageio.v3 as iio

    from vllm_omni.diffusion.utils.video_decode import decode_path_video_frames

    source = tmp_path / "clip.mp4"
    source.write_bytes(b"placeholder")
    seen = {"n": 0}

    def fake_imiter(_path):
        for idx in range(20):
            seen["n"] += 1
            yield np.full((4, 4, 3), idx, dtype=np.uint8)

    monkeypatch.setattr(iio, "imiter", fake_imiter)

    first = decode_path_video_frames(source, max_frames=5, keep="first")
    assert len(first) == 5
    assert seen["n"] == 5
    assert first[0][0, 0, 0] == 0
    assert first[-1][0, 0, 0] == 4

    seen["n"] = 0
    last = decode_path_video_frames(source, max_frames=5, keep="last")
    assert len(last) == 5
    assert seen["n"] == 20
    assert last[0][0, 0, 0] == 15
    assert last[-1][0, 0, 0] == 19


def test_preprocess_v2v_video_path_honors_prompt_level_keep_and_indexes(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("imageio.v3")
    import imageio.v3 as iio

    from vllm_omni.diffusion.models.cosmos3 import pipeline_cosmos3 as cosmos_pipeline
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3 import get_cosmos3_pre_process_func
    from vllm_omni.diffusion.utils.video_decode import decode_path_video_frames

    source = tmp_path / "vllm_omni_video_reference_prompt.mp4"
    source.write_bytes(b"placeholder")
    captured: dict[str, Any] = {}

    def fake_imiter(_path):
        for idx in range(20):
            yield np.full((16, 32, 3), idx, dtype=np.uint8)

    def spy_decode(*args, **kwargs):
        frames = decode_path_video_frames(*args, **kwargs)
        captured["keep"] = kwargs.get("keep")
        captured["max_frames"] = kwargs.get("max_frames")
        captured["n"] = len(frames)
        captured["first"] = int(frames[0][0, 0, 0])
        captured["last"] = int(frames[-1][0, 0, 0])
        return frames

    monkeypatch.setattr(iio, "imiter", fake_imiter)
    monkeypatch.setattr(cosmos_pipeline, "decode_path_video_frames", spy_decode)

    preprocess = get_cosmos3_pre_process_func(SimpleNamespace(model_config={"guardrails": False}, tf_model_config=None))
    last_keep = SimpleNamespace(
        prompt={
            "prompt": "Continue.",
            "condition_video_keep": "last",
            "condition_frame_indexes_vision": [0, 1],
            "multi_modal_data": {"video": [str(source)]},
        },
        sampling_params=make_sampling_params(height=16, width=32, extra_args={}),
    )
    additional = preprocess(last_keep).prompt["additional_information"]
    assert captured["keep"] == "last"
    assert captured["max_frames"] == 5
    assert captured["n"] == 5
    assert captured["first"] == 15
    assert captured["last"] == 19
    assert tuple(additional["preprocessed_video"].shape) == (1, 3, 5, 16, 32)
    assert additional["condition_frame_indexes_vision"] == [0, 1]

    wider_indexes = SimpleNamespace(
        prompt={
            "prompt": "Continue.",
            "condition_frame_indexes_vision": [0, 1, 2],
            "multi_modal_data": {"video": [str(source)]},
        },
        sampling_params=make_sampling_params(height=16, width=32, extra_args={}),
    )
    additional = preprocess(wider_indexes).prompt["additional_information"]
    assert captured["keep"] == "first"
    assert captured["max_frames"] == 9
    assert captured["n"] == 9
    assert captured["first"] == 0
    assert captured["last"] == 8
    assert tuple(additional["preprocessed_video"].shape) == (1, 3, 9, 16, 32)
    assert additional["condition_frame_indexes_vision"] == [0, 1, 2]


def test_transfer_config_media_helpers_and_preprocess_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_omni.diffusion.models.cosmos3 import transfer
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3 import (
        Cosmos3OmniDiffusersPipeline,
        get_cosmos3_pre_process_func,
    )

    cfg = transfer.resolve_transfer_config(make_sampling_params(extra_args={"edge": True}))
    assert cfg is not None
    assert list(cfg.hints) == ["edge"]
    assert cfg.hints["edge"].control_weight == 1.0
    assert cfg.normalized_control_weights == [1.0]
    assert cfg.guidance_scale == 3.0
    assert cfg.control_guidance == 1.5
    assert cfg.flow_shift == 10.0
    assert cfg.num_video_frames_per_chunk == 93
    assert cfg.share_vision_temporal_positions is True
    assert cfg.emphasize_control_in_prompt is True
    prompt_ablation_cfg = transfer.resolve_transfer_config(
        make_sampling_params(extra_args={"edge": True, "emphasize_control_in_prompt": False})
    )
    assert prompt_ablation_cfg is not None
    assert prompt_ablation_cfg.emphasize_control_in_prompt is False
    # fps omitted (no fps/frame_rate on the sampling params) -> wsm preset default (10) applies.
    defaulted_fps_cfg = transfer.resolve_transfer_config(make_sampling_params(extra_args={"wsm": True}))
    assert defaulted_fps_cfg is not None
    assert defaulted_fps_cfg.fps == 10
    # fps provided (frame_rate set) -> the user value wins over the preset default.
    explicit_fps_cfg = transfer.resolve_transfer_config(make_sampling_params(frame_rate=24.0, extra_args={"wsm": True}))
    assert explicit_fps_cfg is not None
    assert explicit_fps_cfg.fps == 24.0
    assert (
        Cosmos3OmniDiffusersPipeline.reference_video_decode_spec(extra_args={"edge": True, "max_frames": 4}).max_frames
        == 4
    )
    frames_for_pad = torch.arange(3 * 3, dtype=torch.uint8).reshape(1, 3, 1, 3)
    assert transfer.pad_temporal_frames(frames_for_pad, 5)[0, :, 0, 0].tolist() == [0, 3, 6, 6, 3]

    real_import_module = transfer.importlib.import_module

    def raise_missing_cv2(name: str, *args: Any, **kwargs: Any):
        if name == "cv2":
            raise ImportError("missing cv2")
        return real_import_module(name, *args, **kwargs)

    monkeypatch.setattr(transfer.importlib, "import_module", raise_missing_cv2)
    with pytest.raises(ImportError, match="opencv-python"):
        transfer.load_or_compute_control_frames(
            cfg.hints["edge"],
            height=8,
            width=8,
            max_frames=1,
            input_frames=torch.zeros(3, 1, 8, 8, dtype=torch.uint8),
        )

    precomputed = torch.zeros(3, 2, 8, 8, dtype=torch.uint8)
    precomputed_cfg = transfer.resolve_transfer_config(
        make_sampling_params(extra_args={"edge": {"control": precomputed}})
    )
    assert precomputed_cfg is not None
    loaded = transfer.load_or_compute_control_frames(
        precomputed_cfg.hints["edge"],
        height=8,
        width=8,
        max_frames=2,
        input_frames=None,
    )
    assert tuple(loaded.shape) == (3, 2, 8, 8)

    preprocess = get_cosmos3_pre_process_func(SimpleNamespace(model_config={"guardrails": False}, tf_model_config=None))

    class FramesWithFps(list):
        fps = 12.5

    frames = FramesWithFps(Image.new("RGB", (8, 4), color) for color in ("red", "green", "blue", "yellow", "black"))
    prompt = {"prompt": "transfer", "multi_modal_data": {"video": frames}}
    request = OmniDiffusionRequest(
        request_id="transfer-preprocess-budget",
        prompt=prompt,
        sampling_params=OmniDiffusionSamplingParams(
            height=16,
            width=32,
            extra_args={"edge": True, "max_frames": 4, "resolution": "256"},
        ),
    )
    additional = preprocess(request).prompt["additional_information"]
    assert (request.sampling_params.height, request.sampling_params.width) == (192, 320)
    assert request.sampling_params.extra_args["_cosmos3_transfer_requested_size"] == {"width": 32, "height": 16}
    assert tuple(additional["preprocessed_transfer_video"].shape) == (1, 3, 4, 192, 320)
    assert additional["transfer_input_fps"] == 12.5
    assert "preprocessed_video" not in additional


def test_transfer_resize_antialiases_downscales_like_reference() -> None:
    from vllm_omni.diffusion.models.cosmos3 import transfer

    # One-pixel stripes shrunk 3x. The reference's torchvision resize (and the
    # training loader) averages them; plain bilinear samples single columns,
    # which would return the stripes as alternating 0 and 255.
    stripes = torch.zeros(3, 2, 6, 18, dtype=torch.uint8)
    stripes[..., 1::2] = 255
    resized = transfer.resize_center_crop_uint8_cthw(stripes, 2, 6)
    assert tuple(resized.shape) == (3, 2, 2, 6)
    assert resized.min() >= 100 and resized.max() <= 155


def test_transfer_center_crop_rounds_offsets_like_torchvision() -> None:
    from vllm_omni.diffusion.models.cosmos3 import transfer

    # Cropping 7 rows to 4 leaves 3. torchvision rounds the 1.5-row offset to 2,
    # as for 1720x1080 fisheye inputs at 480p (43 spare rows, offset 22).
    rows = torch.arange(0, 70, 10, dtype=torch.uint8).reshape(1, 1, 7, 1).expand(3, 1, 7, 4).contiguous()
    cropped = transfer.resize_center_crop_uint8_cthw(rows, 4, 4)
    assert cropped[0, 0, :, 0].tolist() == [20, 30, 40, 50]


def test_transfer_control_weight_validation_and_normalization() -> None:
    from vllm_omni.diffusion.models.cosmos3 import transfer

    single = transfer.resolve_transfer_config(make_sampling_params(extra_args={"edge": {"control_weight": 0.4}}))
    assert single is not None
    assert single.hints["edge"].control_weight == 0.4
    assert single.normalized_control_weights == [1.0]

    multiple = transfer.resolve_transfer_config(
        make_sampling_params(
            extra_args={
                "edge": {"control_weight": 1.0},
                "depth": {"control_weight": 3.0, "control": torch.zeros(3, 1, 8, 8, dtype=torch.uint8)},
            }
        )
    )
    assert multiple is not None
    assert multiple.normalized_control_weights == [0.25, 0.75]

    with pytest.raises(ValueError, match="Unsupported.*weight"):
        transfer.resolve_transfer_config(make_sampling_params(extra_args={"edge": {"weight": 0.5}}))
    with pytest.raises(ValueError, match="finite and non-negative"):
        transfer.resolve_transfer_config(make_sampling_params(extra_args={"edge": {"control_weight": -0.5}}))
    with pytest.raises(ValueError, match="positive sum"):
        transfer.resolve_transfer_config(
            make_sampling_params(
                extra_args={
                    "edge": {"control_weight": 0.0},
                    "depth": {"control_weight": 0.0, "control": torch.zeros(3, 1, 8, 8, dtype=torch.uint8)},
                }
            )
        )


def test_transfer_fps_matches_resolved_frame_rate_precedence() -> None:
    """When fps and frame_rate differ, transfer must pick frame_rate -- the same
    precedence as OmniDiffusionSamplingParams.resolved_frame_rate. Uses the real
    sampling-params dataclass so the resolved_frame_rate property is exercised."""
    from vllm_omni.diffusion.models.cosmos3 import transfer
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    sp = OmniDiffusionSamplingParams(fps=24, frame_rate=12.0, extra_args={"edge": True})
    assert sp.resolved_frame_rate == 12.0
    cfg = transfer.resolve_transfer_config(sp)
    assert cfg is not None
    # edge has no preset fps default, so cfg.fps comes straight from fps resolution.
    assert cfg.fps == sp.resolved_frame_rate == 12.0


@pytest.mark.parametrize("use_path", [False, True], ids=["image", "path"])
def test_transfer_pil_conversion_returns_writable_array(tmp_path, use_path: bool) -> None:
    from vllm_omni.diffusion.models.cosmos3 import transfer

    image = Image.new("RGB", (5, 4), "red")
    value = image
    if use_path:
        value = tmp_path / "control.png"
        image.save(value)

    array = transfer._pil_to_uint8_rgb(value)

    assert array.flags.writeable


def test_transfer_vae_executor_requires_distributed_vae() -> None:
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3 import Cosmos3OmniDiffusersPipeline

    pipeline = object.__new__(Cosmos3OmniDiffusersPipeline)
    executor = object()
    pipeline.vae = SimpleNamespace(distributed_executor=executor, is_distributed_enabled=lambda: True)
    assert pipeline._transfer_vae_executor() is executor

    pipeline.vae = SimpleNamespace(distributed_executor=executor, is_distributed_enabled=lambda: False)
    assert pipeline._transfer_vae_executor() is None


def test_sync_transfer_overlap_slices_output_rank_and_broadcasts() -> None:
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3 import Cosmos3OmniDiffusersPipeline

    class RecordingExecutor:
        rank = 0

        def __init__(self) -> None:
            self.value = None

        def broadcast_tensor(self, value):
            self.value = value
            return value

    pipeline = object.__new__(Cosmos3OmniDiffusersPipeline)
    output = torch.arange(1 * 3 * 5 * 2 * 2).reshape(1, 3, 5, 2, 2)
    executor = RecordingExecutor()

    overlap = pipeline._sync_transfer_overlap(
        output,
        overlap_frames=2,
        reference_video=output,
        vae_executor=executor,
    )

    assert overlap is not None
    torch.testing.assert_close(overlap, output[:, :, -2:])
    assert executor.value is overlap


def test_sync_transfer_overlap_allocates_receive_buffer_on_non_output_rank() -> None:
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3 import Cosmos3OmniDiffusersPipeline

    class ReceivingExecutor:
        rank = 1

        def broadcast_tensor(self, value):
            assert value.shape == (1, 3, 2, 4, 5)
            return torch.ones_like(value)

    pipeline = SimpleNamespace(device=torch.device("cpu"), vae=SimpleNamespace(dtype=torch.float32))
    reference = torch.zeros(1, 3, 6, 4, 5)

    overlap = Cosmos3OmniDiffusersPipeline._sync_transfer_overlap(
        pipeline,
        torch.empty(0),
        overlap_frames=2,
        reference_video=reference,
        vae_executor=ReceivingExecutor(),
    )

    assert overlap is not None
    assert torch.equal(overlap, torch.ones_like(overlap))


@pytest.mark.parametrize("mode", ["bicubic", "bilinear", "nearest"])
def test_transfer_direct_resize_preserves_border_and_matching_geometry(mode: str) -> None:
    from vllm_omni.diffusion.models.cosmos3 import transfer

    frames = torch.zeros(3, 2, 4, 8, dtype=torch.uint8)
    frames[..., :2] = 255
    resized = transfer.media_to_uint8_cthw(frames, height=4, width=4, max_frames=1, direct_resize_mode=mode)
    cropped = transfer.media_to_uint8_cthw(frames, height=4, width=4, max_frames=1)

    assert resized.shape == (3, 1, 4, 4)
    assert resized[..., 0].min() > 200
    assert cropped.count_nonzero() == 0
    unchanged = transfer.media_to_uint8_cthw(frames, height=4, width=8, direct_resize_mode=mode)
    assert torch.equal(unchanged, frames)


def test_transfer_direct_segmentation_resize_preserves_labels(tmp_path: Path) -> None:
    from vllm_omni.diffusion.models.cosmos3 import transfer

    frame = np.zeros((4, 8, 3), dtype=np.uint8)
    frame[:, :3] = [31, 127, 241]
    path = tmp_path / "seg.png"
    Image.fromarray(frame).save(path)
    for hint in (
        transfer.Cosmos3TransferHint(key="seg", control_path=str(path)),
        transfer.Cosmos3TransferHint(key="seg", control=[Image.fromarray(frame)]),
    ):
        resized = transfer.load_or_compute_control_frames(
            hint, height=2, width=4, max_frames=1, input_frames=None, direct_resize=True
        )
        colors = {tuple(pixel) for pixel in resized.permute(1, 2, 3, 0).reshape(-1, 3).tolist()}
        assert colors == {(0, 0, 0), (31, 127, 241)}


def test_transfer_source_direct_resize_precedes_control_generation() -> None:
    from vllm_omni.diffusion.models.cosmos3 import transfer
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3 import get_cosmos3_pre_process_func

    frame = np.zeros((32, 64, 3), dtype=np.uint8)
    frame[:, :16] = 255
    preprocess = get_cosmos3_pre_process_func(
        SimpleNamespace(model_config={"guardrails": False}, tf_model_config=None),
        transfer_target_size=(16, 32),
        transfer_direct_resize=True,
    )
    request = OmniDiffusionRequest(
        request_id="transfer-direct-resize",
        prompt={"prompt": "transfer", "multi_modal_data": {"video": [Image.fromarray(frame)]}},
        sampling_params=OmniDiffusionSamplingParams(height=16, width=32, extra_args={"edge": True, "max_frames": 1}),
    )
    additional = preprocess(request).prompt["additional_information"]
    actual = transfer.normalized_video_to_uint8_cthw(additional["preprocessed_transfer_video"])
    expected = transfer.media_to_uint8_cthw([frame], height=16, width=32, direct_resize_mode="bicubic")
    assert torch.equal(actual, expected)
    assert actual[..., 0].min() == 255


def test_transfer_direct_depth_preserves_fractional_values() -> None:
    from vllm_omni.diffusion.models.cosmos3 import transfer

    frames = torch.arange(64, dtype=torch.uint8).reshape(1, 1, 8, 8).expand(3, -1, -1, -1)
    hint = transfer.Cosmos3TransferHint(key="depth", control=frames)
    resized = transfer.load_or_compute_control_frames(
        hint, height=3, width=3, max_frames=1, input_frames=None, direct_resize=True
    )
    assert resized.dtype == torch.float32
    assert (resized != resized.round()).any()


def test_transfer_control_downsample_suppresses_aliasing() -> None:
    from vllm_omni.diffusion.models.cosmos3 import transfer

    rows, cols = torch.meshgrid(torch.arange(8), torch.arange(8), indexing="ij")
    checkerboard = ((rows + cols) % 2 * 255).to(torch.uint8)
    frames = torch.stack([checkerboard, 255 - checkerboard]).unsqueeze(0).expand(3, -1, -1, -1)
    resized = transfer.resize_center_crop_uint8_cthw(frames, 3, 3)

    assert resized.shape == (3, 2, 3, 3)
    assert resized.dtype == torch.uint8
    # A subpixel checkerboard should average to grey, not produce a new pattern.
    torch.testing.assert_close(resized.float(), torch.full((3, 2, 3, 3), 127.5), rtol=0, atol=4)


def test_transfer_control_center_crop_rounds_odd_margin() -> None:
    from vllm_omni.diffusion.models.cosmos3 import transfer

    frames = torch.arange(7, dtype=torch.uint8).view(1, 1, 7, 1).expand(3, 1, 7, 4)
    cropped = transfer.resize_center_crop_uint8_cthw(frames, 4, 4)

    assert cropped.shape == (3, 1, 4, 4)
    assert cropped[0, 0, :, 0].tolist() == [2, 3, 4, 5]


def test_transfer_edge_uses_rgb_canny(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_omni.diffusion.models.cosmos3 import transfer

    class FakeCv2:
        def __init__(self) -> None:
            self.canny_inputs: list[np.ndarray] = []

        def Canny(self, image, lower, upper):
            assert (lower, upper) == (100, 200)
            self.canny_inputs.append(image.copy())
            return np.zeros(image.shape[:2], dtype=np.uint8)

    fake_cv2 = FakeCv2()
    monkeypatch.setattr(transfer, "_import_cv2", lambda _hint_key: fake_cv2)

    frames = torch.zeros(3, 1, 4, 5, dtype=torch.uint8)
    frames[0] = 255
    edge = transfer.make_edge_control(frames, "medium")

    assert tuple(edge.shape) == (3, 1, 4, 5)
    assert len(fake_cv2.canny_inputs) == 1
    assert fake_cv2.canny_inputs[0].shape == (4, 5, 3)


def test_transfer_blur_uses_scaled_bilateral(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_omni.diffusion.models.cosmos3 import transfer

    class FakeCv2:
        INTER_AREA = 1
        INTER_LINEAR = 2
        INTER_CUBIC = 3

        def __init__(self) -> None:
            self.bilateral_calls: list[tuple[tuple[int, int, int], int, float, float]] = []

        def resize(self, image, size, interpolation):
            del interpolation
            width, height = size
            return np.zeros((height, width, image.shape[2]), dtype=image.dtype)

        def bilateralFilter(self, image, diameter, sigma_color, sigma_space):
            self.bilateral_calls.append((image.shape, diameter, sigma_color, sigma_space))
            return image

        def GaussianBlur(self, *args, **kwargs):
            raise AssertionError("Cosmos3 transfer blur should use bilateralFilter, not GaussianBlur.")

    fake_cv2 = FakeCv2()
    monkeypatch.setattr(transfer, "_import_cv2", lambda _hint_key: fake_cv2)

    frames = torch.zeros(3, 1, 72, 72, dtype=torch.uint8)
    blurred = transfer.make_blur_control(frames, "high")

    assert tuple(blurred.shape) == (3, 1, 72, 72)
    assert fake_cv2.bilateral_calls == [((72, 72, 3), 3, 15.0, 10.0)]


def test_postprocess_handles_image_video_audio_and_validation() -> None:
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3 import get_cosmos3_post_process_func

    func = get_cosmos3_post_process_func(SimpleNamespace())
    video = torch.zeros(1, 3, 1, 4, 4)

    assert func(video, output_type="latent") is video
    assert func({"image": video})[0].size == (4, 4)
    # Video-only postprocess returns the bare processed video (not a dict),
    # matching the image/latent branches and peer audio-capable pipelines.
    assert not isinstance(func({"video": video}), dict)
    assert (
        func(
            {"video": video, "audio": torch.ones(1, 2, 16), "audio_sample_rate": 48000},
            sampling_params=SimpleNamespace(extra_args={"resolved_frame_rate": 12}),
        )["audio_sample_rate"]
        == 48000
    )

    with pytest.raises(ValueError, match="text-to-image postprocess expects"):
        func({"image": torch.zeros(1, 3, 2, 4, 4)})
    with pytest.raises(ValueError, match="both image and video"):
        func({"image": video, "video": video})


def test_action_postprocess_handles_robolab_policy_outputs() -> None:
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3 import (
        RoboLabPolicyInputs,
        get_cosmos3_post_process_func,
        make_robolab_action_postprocess_inputs,
    )

    func = get_cosmos3_post_process_func(SimpleNamespace())
    inputs = RoboLabPolicyInputs(
        prompt="Pick the cube.",
        video_tensor=torch.zeros(1, 3, 1, 16, 16, dtype=torch.uint8),
        action_tensor=torch.zeros(2, 2),
        action_condition_indexes=[0],
        action_start_frame_offset=1,
        raw_action_dim=2,
        domain_id=7,
        fps=15.0,
        height=16,
        width=16,
        image_size=None,
        num_frames=3,
        num_inference_steps=4,
        guidance_scale=3.0,
        flow_shift=5.0,
        seed=11,
        history_length=1,
        action_space="joint_pos",
        observation={},
    )

    action = torch.tensor([[[0.0, 0.25], [1.0, 0.75]]])
    processed = func(
        {
            "payload": {
                "actions": action,
            },
            "metadata": {
                "actions": {
                    "raw_action_dim": 2,
                    "action_mode": "policy",
                    "domain_id": 7,
                },
                "common": {
                    "action_only_output": True,
                },
                "internal": {
                    "robolab_action_postprocess": make_robolab_action_postprocess_inputs(inputs),
                },
            },
        }
    )

    processed_action = processed["payload"]["actions"]
    assert processed_action.shape == (1, 2)
    assert processed_action.dtype == torch.zeros((), dtype=torch.float32).numpy().dtype
    torch.testing.assert_close(torch.from_numpy(processed_action), torch.tensor([[1.0, 0.25]]))
    assert processed["metadata"] == {
        "actions": {
            "raw_action_dim": 2,
            "action_mode": "policy",
            "domain_id": 7,
        },
        "common": {
            "action_only_output": True,
        },
    }


def test_ir_op_priority_hook_preserves_platform_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3 import get_cosmos3_ir_op_priority_func

    @dataclass
    class FakeIrOpPriorityConfig:
        rms_norm: list[str]
        fused_add_rms_norm: list[str]
        custom_op: list[str]

    fake_kernel: Any = types.ModuleType("vllm.config.kernel")
    fake_kernel.IrOpPriorityConfig = FakeIrOpPriorityConfig
    monkeypatch.setitem(sys.modules, fake_kernel.__name__, fake_kernel)

    func = get_cosmos3_ir_op_priority_func(SimpleNamespace())
    default_priority = FakeIrOpPriorityConfig(
        rms_norm=["vllm_c", "native"],
        fused_add_rms_norm=["vllm_c", "native"],
        custom_op=["platform_kernel", "native"],
    )

    merged = func(default_priority, vllm_config=SimpleNamespace())

    assert merged.rms_norm == ["native"]
    assert merged.fused_add_rms_norm == ["native"]
    assert merged.custom_op == ["platform_kernel", "native"]


def test_format_and_tokenize_prompts_leaves_plain_prompts_unchanged_by_default(make_cosmos3_pipeline) -> None:
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3 import COSMOS3_SYSTEM_PROMPT

    pipeline = make_cosmos3_pipeline()
    calls = _capture_tokenize_calls(pipeline)

    result = pipeline._format_and_tokenize_prompts(
        "  A robot.  ",
        "  bad.  ",
        num_frames=48,
        frame_rate=24,
        height=720,
        width=1280,
        max_sequence_length=32,
        sp=SimpleNamespace(extra_args={}),
        use_system_prompt=False,
        is_t2i=False,
    )

    assert [call["text"] for call in calls] == ["A robot.", "bad."]
    assert all(call["max_sequence_length"] == 32 for call in calls)
    assert all(call["use_system_prompt"] is False for call in calls)
    assert all(call["system_prompt"] == COSMOS3_SYSTEM_PROMPT for call in calls)
    assert [tensor.item() for tensor in result] == [1, 1, 2, 2]


def test_format_and_tokenize_prompts_applies_video_templates_and_system_override(make_cosmos3_pipeline) -> None:
    pipeline = make_cosmos3_pipeline()
    calls = _capture_tokenize_calls(pipeline)

    pipeline._format_and_tokenize_prompts(
        "A robot",
        "bad",
        num_frames=48,
        frame_rate=24,
        height=720,
        width=1280,
        max_sequence_length=32,
        sp=SimpleNamespace(
            system_prompt="direct system prompt",
            extra_args={
                "use_duration_template": True,
                "use_resolution_template": True,
                "system_prompt": "API system prompt",
            },
        ),
        use_system_prompt=True,
        is_t2i=False,
    )

    assert calls == [
        {
            "text": ("A robot. The video is 2.0 seconds long and is of 24 FPS. This video is of 720x1280 resolution."),
            "max_sequence_length": 32,
            "use_system_prompt": True,
            "system_prompt": "API system prompt",
        },
        {
            "text": (
                "bad. The video is not 2.0 seconds long and is not of 24 FPS. This video is not of 720x1280 resolution."
            ),
            "max_sequence_length": 32,
            "use_system_prompt": True,
            "system_prompt": "API system prompt",
        },
    ]


def test_format_and_tokenize_prompts_applies_transfer_prompt_contract(make_cosmos3_pipeline) -> None:
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3 import (
        COSMOS3_TRANSFER_CONTROL_DIRECTIVE_TEMPLATE,
        COSMOS3_TRANSFER_SYSTEM_PROMPT,
    )

    pipeline = make_cosmos3_pipeline()
    calls = _capture_tokenize_calls(pipeline)
    directive = COSMOS3_TRANSFER_CONTROL_DIRECTIVE_TEMPLATE.format(hint_names="edge")

    pipeline._format_and_tokenize_prompts(
        "A robot",
        "bad",
        num_frames=48,
        frame_rate=24,
        height=720,
        width=1280,
        max_sequence_length=32,
        sp=SimpleNamespace(
            extra_args={
                "use_resolution_template": True,
                "system_prompt": "request-level system prompt",
            }
        ),
        use_system_prompt=True,
        is_t2i=False,
        system_prompt=COSMOS3_TRANSFER_SYSTEM_PROMPT,
        prompt_suffix=directive,
        use_duration_template=True,
        use_resolution_template=True,
        negative_metadata_mode="same",
    )

    metadata = "The video is 2.0 seconds long and is of 24 FPS. This video is of 720x1280 resolution."
    assert calls[0]["text"] == f"A robot. {metadata} {directive}"
    assert calls[1]["text"] == f"bad. {metadata}"
    assert all(call["use_system_prompt"] is True for call in calls)
    assert all(call["system_prompt"] == COSMOS3_TRANSFER_SYSTEM_PROMPT for call in calls)


def test_format_and_tokenize_prompts_rejects_unknown_negative_metadata_mode(make_cosmos3_pipeline) -> None:
    pipeline = make_cosmos3_pipeline()

    with pytest.raises(ValueError, match="negative_metadata_mode"):
        pipeline._format_and_tokenize_prompts(
            "A robot",
            "bad",
            num_frames=48,
            frame_rate=24,
            height=720,
            width=1280,
            max_sequence_length=32,
            sp=SimpleNamespace(extra_args={}),
            negative_metadata_mode="unexpected",
        )


def test_format_and_tokenize_prompts_uses_image_templates_for_t2i(make_cosmos3_pipeline) -> None:
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3 import COSMOS3_T2I_SYSTEM_PROMPT

    pipeline = make_cosmos3_pipeline()
    calls = _capture_tokenize_calls(pipeline)

    pipeline._format_and_tokenize_prompts(
        "A robot",
        "bad",
        num_frames=1,
        frame_rate=24,
        height=1024,
        width=768,
        max_sequence_length=64,
        sp=SimpleNamespace(
            extra_args={
                "use_duration_template": True,
                "use_resolution_template": True,
            }
        ),
        use_system_prompt=True,
        is_t2i=True,
    )

    assert [call["text"] for call in calls] == [
        "A robot. This image is of 1024x768 resolution.",
        "bad. This image is not of 1024x768 resolution.",
    ]
    assert all("seconds" not in call["text"] and "FPS" not in call["text"] for call in calls)
    assert all(call["system_prompt"] == COSMOS3_T2I_SYSTEM_PROMPT for call in calls)


def test_format_and_tokenize_prompts_rewrites_json_object_metadata(make_cosmos3_pipeline) -> None:
    import json

    pipeline = make_cosmos3_pipeline()
    calls = _capture_tokenize_calls(pipeline)

    pipeline._format_and_tokenize_prompts(
        ('{"caption": "A robot", "duration": "old", "fps": 1, "resolution": {"H": 1, "W": 2}, "aspect_ratio": "1:1"}'),
        "bad",
        num_frames=48,
        frame_rate=24,
        height=720,
        width=1280,
        max_sequence_length=32,
        sp=SimpleNamespace(
            extra_args={
                "aspect_ratio": "16:9",
                "use_duration_template": True,
                "use_resolution_template": True,
            }
        ),
        is_t2i=False,
    )

    assert json.loads(calls[0]["text"]) == {
        "caption": "A robot",
        "duration": "2s",
        "fps": 24.0,
        "resolution": {"H": 720, "W": 1280},
        "aspect_ratio": "16:9",
    }
    assert "The video is 2.0 seconds long" not in calls[0]["text"]
    assert calls[1]["text"] == (
        "bad. The video is not 2.0 seconds long and is not of 24 FPS. This video is not of 720x1280 resolution."
    )


def test_format_and_tokenize_prompts_transfer_aspect_ratio_override(make_cosmos3_pipeline) -> None:
    import json

    pipeline = make_cosmos3_pipeline()
    calls = _capture_tokenize_calls(pipeline)

    pipeline._format_and_tokenize_prompts(
        '{"caption": "A robot", "aspect_ratio": "4,3"}',
        "",
        num_frames=48,
        frame_rate=24,
        height=480,
        width=832,
        max_sequence_length=32,
        sp=SimpleNamespace(extra_args={"aspect_ratio": "4:3"}),
        is_t2i=False,
        aspect_ratio_override="16,9",
    )

    assert json.loads(calls[0]["text"])["aspect_ratio"] == "16,9"


@pytest.mark.parametrize("rank_zero", [True, False])
def test_format_and_tokenize_prompts_corrects_conflicting_aspect_ratio_metadata_on_every_rank(
    make_cosmos3_pipeline,
    monkeypatch: pytest.MonkeyPatch,
    mocker,
    rank_zero: bool,
) -> None:
    import json

    from vllm_omni.diffusion.models.cosmos3 import pipeline_cosmos3

    pipeline = make_cosmos3_pipeline()
    calls = _capture_tokenize_calls(pipeline)
    monkeypatch.setattr(pipeline_cosmos3, "_is_rank_zero", lambda: rank_zero)
    warning = mocker.patch.object(pipeline_cosmos3.logger, "warning")

    pipeline._format_and_tokenize_prompts(
        '{"caption": "A robot", "aspect_ratio": "4,3"}',
        "",
        num_frames=48,
        frame_rate=24,
        height=720,
        width=1280,
        max_sequence_length=32,
        sp=SimpleNamespace(extra_args={}),
        is_t2i=False,
    )

    assert json.loads(calls[0]["text"])["aspect_ratio"] == "16,9"
    if rank_zero:
        rendered_warning = warning.call_args.args[0] % warning.call_args.args[1:]
        assert "JSON prompt aspect_ratio='4,3' conflicts with the generated 1280x720 canvas" in rendered_warning
    else:
        warning.assert_not_called()


@pytest.mark.parametrize(
    ("width", "height", "aspect_ratio"),
    [
        (1104, 816, "4,3"),
        (832, 468, "16,9"),
    ],
)
def test_format_and_tokenize_prompts_keeps_nearest_canonical_aspect_ratio(
    make_cosmos3_pipeline,
    mocker,
    width: int,
    height: int,
    aspect_ratio: str,
) -> None:
    import json

    from vllm_omni.diffusion.models.cosmos3 import pipeline_cosmos3

    pipeline = make_cosmos3_pipeline()
    calls = _capture_tokenize_calls(pipeline)
    warning = mocker.patch.object(pipeline_cosmos3.logger, "warning")

    pipeline._format_and_tokenize_prompts(
        json.dumps({"caption": "A robot", "aspect_ratio": aspect_ratio}),
        "",
        num_frames=48,
        frame_rate=24,
        height=height,
        width=width,
        max_sequence_length=32,
        sp=SimpleNamespace(extra_args={}),
        is_t2i=False,
    )

    assert json.loads(calls[0]["text"])["aspect_ratio"] == aspect_ratio
    warning.assert_not_called()


def test_transfer_bucket_selection_warns_on_size_and_aspect_ratio_conflicts(
    make_cosmos3_pipeline,
    mocker,
) -> None:
    from vllm_omni.diffusion.models.cosmos3 import pipeline_cosmos3

    pipeline = make_cosmos3_pipeline()
    warning = mocker.patch.object(pipeline_cosmos3.logger, "warning")
    sp = make_sampling_params(
        width=832,
        height=480,
        extra_args={
            "resolution": "480",
            "aspect_ratio": "4:3",
            "_cosmos3_transfer_requested_size": {"width": 1280, "height": 720},
        },
    )

    height, width, aspect_ratio = pipeline._transfer_bucket_size(sp, (480, 832))
    assert (height, width, aspect_ratio) == (480, 832, "16,9")

    pipeline._warn_transfer_bucket_conflicts(
        sp,
        "A transfer prompt",
        source_hw=(480, 832),
        height=height,
        width=width,
        aspect_ratio=aspect_ratio,
    )

    rendered_warnings = [call.args[0] % call.args[1:] for call in warning.call_args_list]
    assert any("ignores requested size=1280x720 (WxH)" in message for message in rendered_warnings)
    assert any(
        "requested aspect_ratio='4:3' conflicts with the control-selected 16,9 bucket" in message
        for message in rendered_warnings
    )


def test_format_and_tokenize_prompts_removes_video_metadata_from_t2i_json(make_cosmos3_pipeline) -> None:
    import json

    pipeline = make_cosmos3_pipeline()
    calls = _capture_tokenize_calls(pipeline)

    pipeline._format_and_tokenize_prompts(
        '{"caption": "A robot", "duration": "2s", "fps": 24}',
        "",
        num_frames=1,
        frame_rate=24,
        height=1024,
        width=768,
        max_sequence_length=32,
        sp=SimpleNamespace(extra_args={}),
        is_t2i=True,
    )

    assert json.loads(calls[0]["text"]) == {
        "caption": "A robot",
        "resolution": {"H": 1024, "W": 768},
    }


@pytest.mark.parametrize(
    "prompt",
    [
        "{malformed",
        '["A robot"]',
    ],
)
def test_format_and_tokenize_prompts_falls_back_for_non_object_json(
    make_cosmos3_pipeline,
    prompt: str,
) -> None:
    pipeline = make_cosmos3_pipeline()
    calls = _capture_tokenize_calls(pipeline)

    pipeline._format_and_tokenize_prompts(
        prompt,
        "",
        num_frames=48,
        frame_rate=24,
        height=720,
        width=1280,
        max_sequence_length=32,
        sp=SimpleNamespace(
            extra_args={
                "use_duration_template": True,
                "use_resolution_template": True,
            }
        ),
        is_t2i=False,
    )

    assert calls[0]["text"] == (
        f"{prompt}. The video is 2.0 seconds long and is of 24 FPS. This video is of 720x1280 resolution."
    )


def test_checkpoint_key_remap() -> None:
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3 import Cosmos3OmniDiffusersPipeline

    remaps = {
        "embed_tokens.weight": "transformer.language_model.embed_tokens.weight",
        "model.embed_tokens.weight": "transformer.language_model.embed_tokens.weight",
        "norm.weight": "transformer.language_model.norm.weight",
        "norm_moe_gen.weight": "transformer.norm_moe_gen.weight",
        "proj_in.weight": "transformer.proj_in.weight",
        "proj_out.bias": "transformer.proj_out.bias",
        "layers.3.self_attn.to_q.weight": "transformer.language_model.layers.3.self_attn.to_q.weight",
        "layers.3.self_attn.to_out.weight": "transformer.language_model.layers.3.self_attn.to_out.weight",
        "layers.3.self_attn.norm_q.weight": "transformer.language_model.layers.3.self_attn.norm_q.weight",
        "layers.3.self_attn.k_norm_und_for_gen.weight": (
            "transformer.language_model.layers.3.self_attn.k_norm_und_for_gen.weight"
        ),
        "layers.3.self_attn.add_q_proj.weight": "transformer.gen_layers.3.cross_attention.to_q.weight",
        "layers.3.self_attn.to_add_out.weight": "transformer.gen_layers.3.cross_attention.to_out.weight",
        "layers.3.self_attn.norm_added_q.weight": "transformer.gen_layers.3.cross_attention.norm_q.weight",
        "layers.3.mlp_moe_gen.up_proj.weight": "transformer.gen_layers.3.mlp.up_proj.weight",
        "layers.3.mlp_moe_gen.down_proj.weight": "transformer.gen_layers.3.mlp.down_proj.weight",
        "transformer.model.layers.3.self_attn.add_k_proj.weight": (
            "transformer.gen_layers.3.cross_attention.to_k.weight"
        ),
    }
    assert {key: Cosmos3OmniDiffusersPipeline._remap_ckpt_key(key) for key in remaps} == remaps
    for prefix in ("", "transformer.", "transformer.model."):
        checkpoint_name = f"{prefix}layers.3.self_attn.add_k_proj"
        for suffix in ("input_quantizer._amax", "weight_quantizer._amax", "weight_quantizer._scale"):
            assert Cosmos3OmniDiffusersPipeline.remap_checkpoint_key(f"{checkpoint_name}.{suffix}") is None
        for suffix in ("weight", "input_scale", "weight_scale"):
            assert Cosmos3OmniDiffusersPipeline.remap_checkpoint_key(f"{checkpoint_name}.{suffix}") == (
                f"transformer.gen_layers.3.cross_attention.to_k.{suffix}"
            )


def test_prepare_latents_for_video_image_sound_and_action(make_cosmos3_pipeline) -> None:
    pipeline = make_cosmos3_pipeline()
    latents = pipeline._prepare_latents(16, 24, 5, torch.Generator(device="cpu").manual_seed(0))
    assert latents.shape == (1, 2, 2, 2, 3)

    pipeline._encode_conditioning_image_latent = lambda *args, **kwargs: torch.full((1, 2, 1, 2, 3), 5.0)
    i2v_latents, velocity_mask, image_latent = pipeline._prepare_latents_i2v(
        torch.zeros(1, 3, 16, 24), 16, 24, 5, torch.Generator(device="cpu").manual_seed(0)
    )
    torch.testing.assert_close(i2v_latents[:, :, 0], torch.full((1, 2, 2, 3), 5.0))
    assert velocity_mask.tolist() == [[[[[0.0]], [[1.0]]]]]
    assert image_latent.shape == (1, 2, 1, 2, 3)

    pipeline._encode_video_tensor = lambda *args, **kwargs: torch.full((1, 2, 3, 2, 3), 6.0)
    v2v_latents, v2v_velocity_mask, v2v_condition = pipeline._prepare_latents_v2v(
        torch.zeros(1, 3, 5, 16, 24),
        16,
        24,
        9,
        torch.Generator(device="cpu").manual_seed(0),
        [0, 1],
    )
    torch.testing.assert_close(v2v_latents[:, :, 0:2], torch.full((1, 2, 2, 2, 3), 6.0))
    assert v2v_velocity_mask.tolist() == [[[[[0.0]], [[0.0]], [[1.0]]]]]
    assert v2v_condition.shape == (1, 2, 3, 2, 3)

    pipeline.transformer = pipeline.transformer.__class__(latent_channel_size=2, sound_gen=True, sound_dim=3)
    pipeline._sound_tokenizer = SimpleNamespace(
        sample_rate=10,
        latent_ch=3,
        hop_size=4,
        decode=lambda x: torch.ones(x.shape[0], 2, 24),
    )
    assert pipeline._resolve_sound_target_samples(SimpleNamespace(extra_args={"sound_duration": 2.0}), 9, 3.0) == (
        20,
        2.0,
        10,
    )
    sound_latents, latent_frames = pipeline._prepare_sound_latents(21, torch.Generator(device="cpu").manual_seed(0))
    assert (sound_latents.shape, latent_frames) == (torch.Size([1, 3, 6]), 6)
    assert pipeline._decode_sound_latents(torch.zeros(1, 3, 6), target_audio_samples=21).shape == (1, 2, 21)

    pipeline.transformer = pipeline.transformer.__class__(action_gen=True, action_dim=4)
    action, action_mask, clean, raw_dim = pipeline._prepare_action_latents(
        mode="forward_dynamics",
        action_chunk_size=2,
        raw_action_dim=None,
        generator=torch.Generator(device="cpu").manual_seed(0),
        sp=SimpleNamespace(extra_args={"action": [[1.0, 2.0], [3.0, 4.0]]}),
    )
    assert raw_dim == 2
    assert action_mask.tolist() == [[[0.0], [0.0]]]
    torch.testing.assert_close(action, clean)


def test_sampling_state_casts_transformer_execution_to_model_dtype(make_cosmos3_pipeline) -> None:
    pipeline = make_cosmos3_pipeline()
    pipeline.dtype = torch.bfloat16

    latents = pipeline._prepare_latents(16, 24, 5, torch.Generator(device="cpu").manual_seed(0))
    assert pipeline.sampling_dtype == torch.float32
    assert latents.dtype == torch.float32

    prediction = pipeline.predict_noise(
        hidden_states=latents,
        timestep=torch.tensor([1]),
        text_ids=_ids(2),
        text_mask=_mask(),
    )

    assert pipeline.transformer.calls[-1]["hidden_states_dtype"] == torch.bfloat16
    assert prediction.dtype == torch.float32


def test_sampling_dtype_can_use_model_dtype(make_cosmos3_pipeline) -> None:
    pipeline = make_cosmos3_pipeline()
    pipeline.dtype = torch.bfloat16
    pipeline.sampling_dtype = pipeline.dtype

    latents = pipeline._prepare_latents(16, 24, 5, torch.Generator(device="cpu").manual_seed(0))
    prediction = pipeline.predict_noise(
        hidden_states=latents,
        timestep=torch.tensor([1]),
        text_ids=_ids(2),
        text_mask=_mask(),
    )

    assert latents.dtype == torch.bfloat16
    assert pipeline.transformer.calls[-1]["hidden_states_dtype"] == torch.bfloat16
    assert prediction.dtype == torch.bfloat16


def test_prepare_latents_i2v_encodes_only_conditioning_frame(make_cosmos3_pipeline) -> None:
    pipeline = make_cosmos3_pipeline()
    calls: list[tuple[str, tuple[int, ...]]] = []

    def record_to_vae_device(tensor: torch.Tensor, *, pin_cpu: bool = False) -> torch.Tensor:
        assert pin_cpu is True
        calls.append(("to_vae_device", tuple(tensor.shape)))
        return tensor

    class RecordingVAE(StubCosmos3VAE):
        def encode(self, video: torch.Tensor):
            calls.append(("encode", tuple(video.shape)))
            return super().encode(video)

    pipeline._to_vae_device = record_to_vae_device
    pipeline.vae = RecordingVAE(z_dim=2)
    generator = torch.Generator(device="cpu").manual_seed(0)

    latents, velocity_mask, image_latent = pipeline._prepare_latents_i2v(
        torch.zeros(1, 3, 16, 24),
        16,
        24,
        9,
        generator,
    )

    assert calls == [
        ("to_vae_device", (1, 3, 16, 24)),
        ("encode", (1, 3, 1, 16, 24)),
    ]
    assert pipeline.vae.encode_input_shapes[-1] == (1, 3, 1, 16, 24)
    assert latents.shape == (1, 2, 3, 2, 3)
    assert image_latent.shape == (1, 2, 1, 2, 3)
    torch.testing.assert_close(latents[:, :, 0:1], image_latent)
    assert not torch.allclose(latents[:, :, 1:], image_latent.expand(-1, -1, 2, -1, -1))
    assert velocity_mask.tolist() == [[[[[0.0]], [[1.0]], [[1.0]]]]]


@pytest.mark.parametrize("mode", ["policy", "forward_dynamics"])
def test_prepare_action_video_latents_encodes_only_conditioning_frame(make_cosmos3_pipeline, mode: str) -> None:
    pipeline = make_cosmos3_pipeline()
    video = torch.zeros(1, 3, 9, 24, 32)

    latents, velocity_mask, condition_latents = pipeline._prepare_latents_action_video(
        video,
        mode,
        24,
        32,
        9,
        torch.Generator(device="cpu").manual_seed(0),
        image_size=torch.tensor([1, 3, 16, 24]),
    )

    assert pipeline.vae.encode_input_shapes == [(1, 3, 1, 24, 32)]
    assert latents.shape == (1, 2, 3, 2, 3)
    assert condition_latents.shape == latents.shape
    torch.testing.assert_close(condition_latents[:, :, 0], torch.ones(1, 2, 2, 3))
    assert torch.count_nonzero(condition_latents[:, :, 1:]) == 0
    torch.testing.assert_close(latents[:, :, 0:1], condition_latents[:, :, 0:1])
    assert velocity_mask.tolist() == [[[[[0.0]], [[1.0]], [[1.0]]]]]


@pytest.mark.parametrize("mode", ["policy", "forward_dynamics", "inverse_dynamics"])
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float32, torch.bfloat16])
@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("vae_dtype", [torch.float32, torch.bfloat16])
def test_prepare_action_video_normalizes_only_raw_pixels(
    make_cosmos3_pipeline, mode, dtype, batched, vae_dtype
) -> None:
    pipeline = make_cosmos3_pipeline()
    pipeline.vae.dtype = vae_dtype
    norm = Mock(wraps=pipeline._action_input_norm.forward)
    pipeline._action_input_norm.forward = norm
    raw = torch.arange(3 * 9 * 16 * 24).reshape(1, 3, 9, 16, 24).remainder(256).to(torch.uint8)
    normalized = raw.float() / 127.5 - 1.0
    video = raw if dtype == torch.uint8 else normalized.to(dtype)
    captured = []
    encode = pipeline._encode_video_tensor

    def capture_video(tensor, **kwargs):
        captured.append(tensor)
        return encode(tensor, **kwargs)

    pipeline._encode_video_tensor = capture_video
    pipeline._prepare_latents_action_video(
        video if batched else video[0], mode, 16, 24, 9, torch.Generator(device="cpu").manual_seed(0)
    )

    expected = normalized.to(vae_dtype) if dtype == torch.uint8 else video
    if mode != "inverse_dynamics":
        expected = expected[:, :, :1]
    assert len(captured) == 1
    if dtype == torch.uint8:
        norm.assert_called_once()
        assert norm.call_args.args[0].dtype == torch.uint8
        assert norm.call_args.args[1] == vae_dtype
        assert captured[0].dtype == vae_dtype
        # Reciprocal scaling/FMA can differ from eager division/subtraction.
        torch.testing.assert_close(captured[0], expected, rtol=torch.finfo(vae_dtype).eps, atol=2e-7)
    else:
        norm.assert_not_called()
        torch.testing.assert_close(captured[0], expected, rtol=0, atol=0)


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("empty", [False, True])
def test_prepare_action_video_rejects_empty_or_unsupported_pixels(make_cosmos3_pipeline, batched, empty) -> None:
    pipeline = make_cosmos3_pipeline()
    video = torch.zeros(1, 3, 0 if empty else 1, 16, 24, dtype=torch.int32)
    message = "at least one frame" if empty else "uint8 pixels or floating-point pixels"
    with pytest.raises(ValueError, match=message):
        pipeline._prepare_latents_action_video(
            video if batched else video[0], "policy", 16, 24, 9, torch.Generator(device="cpu").manual_seed(0)
        )
    assert pipeline.vae.encode_input_shapes == []


def test_prepare_inverse_dynamics_latents_encodes_full_video(make_cosmos3_pipeline) -> None:
    pipeline = make_cosmos3_pipeline()
    video = torch.zeros(1, 3, 9, 16, 24)

    latents, velocity_mask, condition_latents = pipeline._prepare_latents_action_video(
        video,
        "inverse_dynamics",
        16,
        24,
        9,
        torch.Generator(device="cpu").manual_seed(0),
    )

    assert pipeline.vae.encode_input_shapes == [(1, 3, 9, 16, 24)]
    assert condition_latents.shape == (1, 2, 3, 2, 3)
    torch.testing.assert_close(latents, condition_latents)
    assert torch.count_nonzero(velocity_mask) == 0


def test_diffuse_covers_cfg_i2v_and_multimodal_steps(make_cosmos3_pipeline) -> None:
    pipeline = make_cosmos3_pipeline()
    pipeline.dtype = torch.bfloat16
    latents = torch.zeros(1, 2, 1, 1, 1)

    result = pipeline.diffuse(
        latents=latents,
        timesteps=torch.tensor([900, 100]),
        cond_ids=_ids(2),
        cond_mask=_mask(),
        uncond_ids=_ids(1),
        uncond_mask=_mask(),
        guidance_scale=3.0,
        shared_kwargs={"video_shape": (1, 1, 1), "fps": 24.0},
        guidance_interval=(500.0, 1000.0),
    )
    assert [call["token"] for call in pipeline.transformer.calls] == [2, 1, 2]
    assert all(call["hidden_states_dtype"] == torch.bfloat16 for call in pipeline.transformer.calls)
    assert result.dtype == torch.float32
    torch.testing.assert_close(result, torch.full_like(latents, 6.0))

    i2v = pipeline.diffuse(
        latents=torch.zeros(1, 2, 2, 1, 1),
        timesteps=torch.tensor([7]),
        cond_ids=_ids(2),
        cond_mask=_mask(),
        uncond_ids=_ids(1),
        uncond_mask=_mask(),
        guidance_scale=1.0,
        shared_kwargs={"video_shape": (2, 1, 1), "fps": 24.0},
        velocity_mask=torch.tensor([[[[[0.0]], [[1.0]]]]]),
        image_latent=torch.full((1, 2, 1, 1, 1), 7.0),
    )
    assert pipeline.transformer.calls[-1]["hidden_states_dtype"] == torch.bfloat16
    assert i2v.dtype == torch.float32
    torch.testing.assert_close(i2v[:, :, 0:1], torch.full((1, 2, 1, 1, 1), 7.0))
    i2v_noise = pipeline.scheduler.step_calls[-1][0]
    torch.testing.assert_close(i2v_noise[:, :, 0:1], torch.zeros(1, 2, 1, 1, 1))
    torch.testing.assert_close(i2v_noise[:, :, 1:2], torch.full((1, 2, 1, 1, 1), 2.0))

    pipeline.transformer = pipeline.transformer.__class__(latent_channel_size=2, action_gen=True, action_dim=4)
    video_result, action_result = pipeline.diffuse(
        latents=latents,
        action_latents=torch.zeros(1, 3, 4),
        action_velocity_mask=torch.ones(1, 3, 1),
        action_condition_latents=torch.zeros(1, 3, 4),
        timesteps=torch.tensor([7, 3]),
        cond_ids=_ids(2),
        cond_mask=_mask(),
        uncond_ids=_ids(1),
        uncond_mask=_mask(),
        guidance_scale=1.0,
        shared_kwargs={"video_shape": (1, 1, 1), "fps": 24.0, "action_domain_ids": torch.tensor([0])},
    )
    assert all(call["hidden_states_dtype"] == torch.bfloat16 for call in pipeline.transformer.calls)
    assert video_result.dtype == torch.float32
    assert action_result.dtype == torch.float32
    torch.testing.assert_close(video_result, torch.full_like(latents, 4.0))
    torch.testing.assert_close(action_result, torch.full((), 44.0).expand_as(action_result))


def test_diffuse_publishes_exact_seacache_metadata_and_cfg_contexts(make_cosmos3_pipeline) -> None:
    pipeline = make_cosmos3_pipeline()
    pipeline.scheduler.sigmas = torch.tensor([0.91, 0.17])
    observations: list[tuple[str, int | None, float | None, int | None]] = []

    class RecordingHook:
        @contextmanager
        def cache_context(self, name: str):
            sigma = pipeline.current_sigma
            observations.append(
                (
                    name,
                    pipeline.current_step_index,
                    None if sigma is None else float(sigma),
                    pipeline.num_timesteps,
                )
            )
            yield

    pipeline._cache_context_factory = RecordingHook().cache_context
    pipeline.diffuse(
        latents=torch.zeros(1, 2, 1, 1, 1),
        timesteps=torch.tensor([900, 100]),
        cond_ids=_ids(2),
        cond_mask=_mask(),
        uncond_ids=_ids(1),
        uncond_mask=_mask(),
        guidance_scale=3.0,
        shared_kwargs={"video_shape": (1, 1, 1), "fps": 24.0},
    )

    assert observations == [
        ("cond", 0, pytest.approx(0.91), 2),
        ("uncond", 0, pytest.approx(0.91), 2),
        ("cond", 1, pytest.approx(0.17), 2),
        ("uncond", 1, pytest.approx(0.17), 2),
    ]
    assert pipeline.current_step_index is None
    assert pipeline.current_sigma is None


@pytest.fixture
def tiny_real_cosmos3_transformer(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> nn.Module:
    """A two-layer fp32 Cosmos3 transformer with random weights, runnable on CPU."""
    from vllm.model_executor import parameter
    from vllm.model_executor.layers import linear

    from tests.diffusion.models.cosmos3.test_cosmos3_transformer import _tiny_cosmos3_config
    from vllm_omni.diffusion.attention import selector
    from vllm_omni.diffusion.attention.backends.registry import DiffusionAttentionBackendEnum
    from vllm_omni.diffusion.data import OmniDiffusionConfig, TransformerConfig
    from vllm_omni.diffusion.models.cosmos3 import transformer_cosmos3
    from vllm_omni.platforms import current_omni_platform

    for module in (linear, parameter):
        monkeypatch.setattr(module, "get_tensor_model_parallel_rank", lambda: 0)
        monkeypatch.setattr(module, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(transformer_cosmos3, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(transformer_cosmos3, "_get_ulysses_state", lambda: (1, 0, None))
    monkeypatch.setattr(
        current_omni_platform,
        "resolve_diffusion_attn_backend",
        lambda **kwargs: DiffusionAttentionBackendEnum.TORCH_SDPA.get_path(),
    )
    selector._cached_get_backend_cls.cache_clear()
    torch.manual_seed(0)
    config = _tiny_cosmos3_config(num_hidden_layers=2, **getattr(request, "param", {}))
    model = transformer_cosmos3.Cosmos3VFMTransformer(
        OmniDiffusionConfig(
            model=None,
            tf_model_config=TransformerConfig.from_dict(config),
            dtype=torch.float32,
        )
    ).eval()
    with torch.no_grad():
        for param in model.parameters():
            param.normal_(0, 0.5)
    yield model
    selector._cached_get_backend_cls.cache_clear()


@pytest.mark.parametrize("tiny_real_cosmos3_transformer", [{"latent_patch_size": 2}], indirect=True)
@pytest.mark.parametrize("mode", ["prepared", "strategy", "offload", "sea_cache"])
@torch.inference_mode()
def test_diffuse_cfg_text_with_padded_masks(make_cosmos3_pipeline, tiny_real_cosmos3_transformer, mocker, mode) -> None:
    from vllm_omni.diffusion.cache.seacache import SeaCacheBackend, SeaCacheRootHook
    from vllm_omni.diffusion.data import DiffusionCacheConfig

    pipeline = make_cosmos3_pipeline()
    model = tiny_real_cosmos3_transformer
    pipeline.transformer = model
    if mode == "sea_cache":
        pipeline.od_config.cache_backend = mode
        SeaCacheBackend(DiffusionCacheConfig(sea_threshold=0.0)).enable(pipeline)
    elif mode == "strategy":
        model.attention_execution = AttentionExecutionEnvironment(strategy_enabled=True)
    elif mode == "offload":
        model._model_cpu_offload_enabled = True
        mocker.patch.object(model, "_activate_model_cpu_offload_component")

    prepare = mocker.spy(model, "prepare_cfg_text")
    request = model._prepare_gen_request

    def check_kv(**kwargs):
        req = request(**kwargs)
        assert req.cached_kv[0][0].shape[1] == int(kwargs["text_mask"].sum())
        return req

    mocker.patch.object(model, "_prepare_gen_request", check_kv)
    for length, video_shape in ((2, (1, 2, 2)), (3, (1, 3, 2))):
        shared = {"video_shape": video_shape, "fps": 24.0}
        inputs = dict(
            latents=torch.randn(1, 2, *video_shape),
            timesteps=pipeline.scheduler.timesteps,
            cond_ids=torch.tensor([[1, 2, 3, 0]]),
            cond_mask=torch.tensor([[1, 1, int(length == 3), 0]]),
            uncond_ids=torch.tensor([[4, 0]]),
            uncond_mask=torch.tensor([[1, 0]]),
            guidance_scale=3.0,
            shared_kwargs=shared,
        )
        expected = pipeline.diffuse(**inputs)
        prepare.assert_not_called()
        actual = pipeline.diffuse(**inputs, prompt_lengths=(length, 1))
        assert prepare.call_count == (2 if mode == "prepared" else 0)
        assert "prepared_text" not in shared
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        prepare.reset_mock()
    if mode == "sea_cache":
        assert model._hook_registry.get_hook(SeaCacheRootHook._HOOK_NAME).full_count == 4 * 2 * 2


@pytest.mark.parametrize(
    ("modality", "frames", "interval", "counts"),
    [
        ("image", 1, (0, 1000), [2, 2, 2, 2]),
        ("video", 5, (0, 1000), [2, 2, 2, 2]),
        ("image", 1, (1.25, 1.75), [1, 1]),
        ("image", 1, (1, 1), [1, 2, 2]),
    ],
)
def test_forward_prepares_cfg_text_only_on_npu(
    make_cosmos3_pipeline, tiny_real_cosmos3_transformer, mocker, monkeypatch, modality, frames, interval, counts
) -> None:
    pipeline = make_cosmos3_pipeline()
    model = tiny_real_cosmos3_transformer
    pipeline.transformer = model
    pos, neg = torch.tensor([[1, 2, 3]]), torch.tensor([[4, 5]])
    prompts = pos, torch.ones_like(pos), neg, torch.ones_like(neg)
    mocker.patch.object(pipeline, "_format_and_tokenize_prompts", return_value=prompts)
    params = make_sampling_params(
        height=16,
        width=16,
        num_frames=frames,
        num_inference_steps=2,
        guidance_scale=3.0,
        guidance_scale_provided=True,
        extra_args={"guidance_interval": interval},
    )
    batch = make_request_batch({"prompt": "A robot", "modalities": [modality]}, params)
    rope = mocker.spy(model, "_compute_rope_freqs")
    decode = mocker.spy(pipeline, "_decode_latents")
    latents = mocker.spy(pipeline, "_prepare_latents")
    pipeline.forward(batch)
    expected = decode.call_args.args[0]
    assert all(call.kwargs.get("prepared_length") is None for call in rope.call_args_list)
    rope.reset_mock()

    observed = []
    request, diffuse = model._prepare_gen_request, pipeline.diffuse
    cpu = latents.spy_return

    def observe(*args, **kwargs):
        observed.append(rope.call_count)
        with monkeypatch.context() as patch:
            patch.setattr(torch.Tensor, "item", lambda self: pytest.fail("unexpected text length sync"))
            return request(*args, **kwargs)

    mocker.patch.object(model, "_prepare_gen_request", observe)
    mocker.patch.object(pipeline, "_prepare_latents", return_value=Mock(shape=cpu.shape, device=Mock(type="npu")))
    mocker.patch.object(pipeline, "diffuse", lambda *, latents, **kw: diffuse(latents=cpu, **kw))
    pipeline.forward(batch)
    actual = decode.call_args.args[0]
    assert decode.call_count == 2
    assert observed == counts
    assert [c.kwargs["prepared_length"] for c in rope.call_args_list] == [3, 2][: max(counts)]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("session_state", [False, True])
@pytest.mark.parametrize(
    ("guidance_scale", "guidance_interval"),
    [(3.0, (500.0, 1000.0)), (4.0, None), (1.0, None)],
    ids=["cfg_interval", "cfg", "no_cfg"],
)
def test_diffuse_batched_outputs_match_serial(
    make_cosmos3_pipeline, tiny_real_cosmos3_transformer, guidance_scale, guidance_interval, session_state
) -> None:
    from vllm_omni.diffusion.models.schedulers.scheduling_flow_unipc_multistep import (
        FlowUniPCMultistepScheduler,
    )

    pipeline = make_cosmos3_pipeline()
    pipeline.transformer = tiny_real_cosmos3_transformer
    pipeline.scheduler = FlowUniPCMultistepScheduler(
        shift=1.0, use_dynamic_shifting=False, prediction_type="flow_prediction"
    )
    if session_state:
        pipeline._memory_manager = SessionStateManager(max_sessions=4)
    latents = torch.randn(3, 2, 1, 2, 2)

    def run(start_latents: torch.Tensor) -> torch.Tensor:
        pipeline.scheduler.set_timesteps(6, device="cpu", shift=3.0)
        return pipeline.diffuse(
            latents=start_latents,
            timesteps=pipeline.scheduler.timesteps,
            cond_ids=torch.tensor([[1, 2, 3]]),
            cond_mask=torch.ones(1, 3, dtype=torch.long),
            uncond_ids=torch.tensor([[4, 5]]),
            uncond_mask=torch.ones(1, 2, dtype=torch.long),
            guidance_scale=guidance_scale,
            shared_kwargs={"video_shape": (1, 2, 2), "fps": 24.0},
            guidance_interval=guidance_interval,
            session_id="cosmos3-test" if session_state else None,
        )

    with torch.inference_mode():
        serial = torch.cat([run(row) for row in latents.split(1)])
        batched = run(latents)

    # The prompt's UND K/V stay batch 1 and are broadcast in the GEN layers.
    # Batch size can select a different CPU GEMM kernel (e.g. MKL on AVX-512),
    # so batched and serial fp32 results may differ in the last bits.
    torch.testing.assert_close(batched, serial, atol=1e-5, rtol=1e-5)


def test_diffuse_drops_session_when_progress_iteration_fails(make_cosmos3_pipeline) -> None:
    pipeline = make_cosmos3_pipeline()
    pipeline._use_session_state = True
    pipeline._memory_manager = SessionStateManager()

    class FailingProgress:
        def __iter__(self):
            raise RuntimeError("progress failed before first step")

    pipeline.progress_bar = lambda timesteps: FailingProgress()
    with pytest.raises(RuntimeError, match="progress failed"):
        pipeline.diffuse(
            latents=torch.zeros(1, 2, 1, 1, 1),
            timesteps=torch.tensor([7]),
            cond_ids=_ids(2),
            cond_mask=_mask(),
            uncond_ids=_ids(1),
            uncond_mask=_mask(),
            guidance_scale=1.0,
            shared_kwargs={"video_shape": (1, 1, 1), "fps": 24.0},
            session_id="request-that-fails",
        )

    assert "request-that-fails" not in pipeline._memory_manager


@pytest.mark.parametrize("guidance_scale", [0.0, 1e-40, 0.5, 1.0, 3.0, 5.0])
@pytest.mark.parametrize("cfg_normalize", [False, True])
def test_transfer_control_increment_is_independent_of_text_guidance(
    make_cosmos3_pipeline, guidance_scale, cfg_normalize
) -> None:
    pipeline = make_cosmos3_pipeline()
    cond_no_control = torch.tensor([2.0, 4.0])
    cond_full = torch.tensor([6.0, 10.0])
    uncond_full = torch.tensor([1.0, 3.0])
    expected = uncond_full + guidance_scale * (cond_full - uncond_full)
    expected += (1.5 - 1.0) * (cond_full - cond_no_control)
    if cfg_normalize:
        expected = pipeline.cfg_normalize_function(cond_full, expected)

    actual = pipeline.combine_multi_branch_cfg_noise(
        [cond_full, cond_no_control, uncond_full],
        {"mode": "cosmos3_transfer", "guidance_scale": guidance_scale, "control_guidance": 1.5},
        cfg_normalize=cfg_normalize,
    )
    torch.testing.assert_close(actual, expected)


def test_recipe_selects_attention_during_transfer_then_generation(make_cosmos3_pipeline, sequential_cfg_parallel):
    from vllm_omni.diffusion.attention.strategy import ForwardStrategyPlan
    from vllm_omni.diffusion.data import parse_attention_config
    from vllm_omni.diffusion.forward_context import ForwardContext, override_forward_context
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3 import _cosmos3_transfer_schedule

    path = Path(__file__).resolve().parents[4] / "recipes/attention/cosmos3-nano-mixed60.json"
    raw = json.loads(path.read_text())
    raw["layouts"]["transfer_only"] = raw["layouts"]["dense"]
    raw["additional_schedules"]["transfer"] = {
        "coordinate": "step_fraction",
        "phases": [{"until": 0.5, "layout": "transfer_only"}, {"until": 1, "layout": "mixed60"}],
    }
    pipeline = make_cosmos3_pipeline()
    recipe = parse_attention_config(raw)
    pipeline.od_config.diffusion_attention_config = recipe
    pipeline._transfer_schedule = _cosmos3_transfer_schedule(pipeline.od_config)
    plan = ForwardStrategyPlan.from_strategy(recipe.strategy)
    pipeline.transformer._attention_strategy_runner = SimpleNamespace(plan=plan)
    pipeline.transformer.latent_patch_size = 1
    observed = []
    pipeline.transformer.register_forward_pre_hook(lambda *_: observed.append(plan.layout_names[plan.current_layout()]))
    latents = torch.zeros(1, 2, 1, 1, 1)
    common = dict(
        latents=latents,
        timesteps=torch.tensor([9, 5, 1]),
        cond_ids=_ids(2),
        cond_mask=_mask(),
        uncond_ids=_ids(1),
        uncond_mask=_mask(),
        guidance_scale=1.0,
        shared_kwargs={"video_shape": (1, 1, 1), "fps": 24.0},
    )
    with override_forward_context(ForwardContext()):
        pipeline.diffuse_transfer(
            **common,
            control_guidance=1.0,
            control_guidance_interval=None,
            control_latents=[torch.zeros_like(latents)],
            velocity_mask=torch.ones_like(latents[:, :1]),
            condition_latents=torch.zeros_like(latents),
        )
        assert observed == ["transfer_only", "transfer_only", "mixed60"]
        observed.clear()
        pipeline.diffuse(**common)
        assert observed == ["dense"] * 3


@pytest.mark.parametrize("guidance_scale", [0.0, 1e-40, 0.5])
@pytest.mark.parametrize("text_cfg_below_one", [False, True])
@pytest.mark.parametrize("delayed_control", [False, True])
def test_diffuse_transfer_supports_zero_and_small_text_guidance(
    make_cosmos3_pipeline, sequential_cfg_parallel, guidance_scale, text_cfg_below_one, delayed_control
) -> None:
    """Preserve control-only dispatch and allow combined CFG at zero or tiny scales."""
    pipeline = make_cosmos3_pipeline()
    latents = torch.zeros(1, 2, 1, 1, 1)
    result = pipeline.diffuse_transfer(
        latents=latents,
        timesteps=torch.tensor([9, 7] if delayed_control else [7]),
        cond_ids=_ids(2),
        cond_mask=_mask(),
        uncond_ids=_ids(1),
        uncond_mask=_mask(),
        guidance_scale=guidance_scale,
        control_guidance=1.5,
        control_guidance_interval=(0.0, 8.0) if delayed_control else None,
        control_latents=[torch.zeros_like(latents)],
        shared_kwargs={},
        velocity_mask=torch.ones(1, 1, 1, 1, 1),
        condition_latents=torch.zeros_like(latents),
        text_cfg_below_one=text_cfg_below_one,
    )

    # The stub predicts 102 with text+control, 2 with text only, and 101
    # with unconditional text+control; its scheduler adds each prediction.
    expected_calls = [(2, True), (2, False)]
    expected = 152.0
    if text_cfg_below_one:
        expected_calls.append((1, True))
        expected = 151.0 + guidance_scale
    if delayed_control:
        initial_calls = [(2, True), (1, True)] if text_cfg_below_one else [(2, True)]
        expected_calls = initial_calls + expected_calls
        expected += 101.0 + guidance_scale if text_cfg_below_one else 102.0
    assert [(call["token"], call["has_control"]) for call in pipeline.transformer.calls] == expected_calls
    torch.testing.assert_close(result, torch.full_like(latents, expected))


def test_diffuse_transfer_applies_control_cfg(make_cosmos3_pipeline, sequential_cfg_parallel) -> None:
    pipeline = make_cosmos3_pipeline()
    latents = torch.zeros(1, 2, 1, 1, 1)
    velocity_mask = torch.ones(1, 1, 1, 1, 1)

    result = pipeline.diffuse_transfer(
        latents=latents,
        timesteps=torch.tensor([7]),
        cond_ids=_ids(2),
        cond_mask=_mask(),
        uncond_ids=_ids(1),
        uncond_mask=_mask(),
        guidance_scale=3.0,
        control_guidance=1.5,
        control_guidance_interval=None,
        control_latents=[torch.zeros_like(latents)],
        control_weights=[1.0],
        shared_kwargs={"video_shape": (1, 1, 1), "fps": 24.0, "noisy_frame_mask": velocity_mask},
        velocity_mask=velocity_mask,
        condition_latents=torch.zeros_like(latents),
    )

    assert [(call["token"], call["has_control"]) for call in pipeline.transformer.calls] == [
        (2, True),
        (2, False),
        (1, True),
    ]
    assert pipeline.transformer.calls[0]["kwargs"]["control_weights"] == [1.0]
    assert "control_weights" not in pipeline.transformer.calls[1]["kwargs"]
    assert pipeline.transformer.calls[2]["kwargs"]["control_weights"] == [1.0]
    torch.testing.assert_close(result, torch.full_like(latents, 154.0))


@pytest.mark.parametrize(
    "guidance,control,expected_names",
    [
        (3.0, 1.5, ["cond", "cond_no_control", "uncond"]),
        (1.0, 1.5, ["cond", "cond_no_control"]),
        (3.0, 1.0, ["cond", "uncond"]),
        (1.0, 1.0, ["cond"]),
    ],
)
def test_transfer_registers_actual_branches_before_any_forward(
    make_cosmos3_pipeline, sequential_cfg_parallel, guidance, control, expected_names
):
    pipeline = make_cosmos3_pipeline()
    latents = torch.zeros(1, 2, 1, 1, 1, dtype=torch.float64)
    hint = torch.ones_like(latents)
    seen = []

    def begin_step(branches):
        assert not pipeline.transformer.calls
        seen.extend(branches)

    pipeline._cache_begin_step = begin_step
    mask = torch.ones(1, 1, 1, 1, 1)
    pipeline.diffuse_transfer(
        latents=latents,
        timesteps=torch.tensor([7]),
        cond_ids=_ids(2),
        cond_mask=_mask(),
        uncond_ids=_ids(1),
        uncond_mask=_mask(),
        guidance_scale=guidance,
        control_guidance=control,
        control_guidance_interval=None,
        control_latents=[hint],
        shared_kwargs={"video_shape": (1, 1, 1), "fps": 24.0, "noisy_frame_mask": mask},
        velocity_mask=mask,
        condition_latents=torch.zeros_like(latents),
    )
    assert seen == expected_names
    assert len(pipeline.transformer.calls) == len(expected_names)


def test_diffuse_transfer_uses_named_seacache_contexts(make_cosmos3_pipeline, sequential_cfg_parallel) -> None:
    pipeline = make_cosmos3_pipeline()
    pipeline.scheduler.sigmas = torch.tensor([0.42])
    contexts: list[tuple[str, int | None, float | None, int | None]] = []

    class RecordingHook:
        @contextmanager
        def cache_context(self, name: str):
            sigma = pipeline.current_sigma
            contexts.append(
                (
                    name,
                    pipeline.current_step_index,
                    None if sigma is None else float(sigma),
                    pipeline.num_timesteps,
                )
            )
            yield

    pipeline._cache_context_factory = RecordingHook().cache_context
    latents = torch.zeros(1, 2, 1, 1, 1)
    velocity_mask = torch.ones(1, 1, 1, 1, 1)
    pipeline.diffuse_transfer(
        latents=latents,
        timesteps=torch.tensor([7]),
        cond_ids=_ids(2),
        cond_mask=_mask(),
        uncond_ids=_ids(1),
        uncond_mask=_mask(),
        guidance_scale=3.0,
        control_guidance=1.5,
        control_guidance_interval=None,
        control_latents=[torch.zeros_like(latents)],
        shared_kwargs={"video_shape": (1, 1, 1), "fps": 24.0, "noisy_frame_mask": velocity_mask},
        velocity_mask=velocity_mask,
        condition_latents=torch.zeros_like(latents),
    )

    assert contexts == [
        ("cond", 0, pytest.approx(0.42), 1),
        ("cond_no_control", 0, pytest.approx(0.42), 1),
        ("uncond", 0, pytest.approx(0.42), 1),
    ]
    assert pipeline.current_step_index is None
    assert pipeline.current_sigma is None


def test_diffuse_transfer_rejects_session_state_manager(make_cosmos3_pipeline) -> None:
    pipeline = make_cosmos3_pipeline()
    pipeline._use_session_state = True

    with pytest.raises(NotImplementedError, match="richer cache keys"):
        pipeline.diffuse_transfer(
            latents=torch.zeros(1, 2, 1, 1, 1),
            timesteps=torch.tensor([7]),
            cond_ids=_ids(2),
            cond_mask=_mask(),
            uncond_ids=_ids(1),
            uncond_mask=_mask(),
            guidance_scale=1.0,
            control_guidance=1.0,
            control_guidance_interval=None,
            control_latents=[],
            shared_kwargs={},
            velocity_mask=torch.ones(1, 1, 1, 1, 1),
            condition_latents=torch.zeros(1, 2, 1, 1, 1),
        )


def test_diffuse_transfer_skips_idle_cfg_branches(make_cosmos3_pipeline, sequential_cfg_parallel) -> None:
    latents = torch.zeros(1, 2, 1, 1, 1)
    velocity_mask = torch.ones(1, 1, 1, 1, 1)

    control_only = make_cosmos3_pipeline()
    control_result = control_only.diffuse_transfer(
        latents=latents,
        timesteps=torch.tensor([7]),
        cond_ids=_ids(2),
        cond_mask=_mask(),
        uncond_ids=_ids(1),
        uncond_mask=_mask(),
        guidance_scale=1.0,
        control_guidance=1.5,
        control_guidance_interval=None,
        control_latents=[torch.zeros_like(latents)],
        shared_kwargs={"video_shape": (1, 1, 1), "fps": 24.0, "noisy_frame_mask": velocity_mask},
        velocity_mask=velocity_mask,
        condition_latents=torch.zeros_like(latents),
    )
    assert [(call["token"], call["has_control"]) for call in control_only.transformer.calls] == [
        (2, True),
        (2, False),
    ]
    torch.testing.assert_close(control_result, torch.full_like(latents, 152.0))

    text_only = make_cosmos3_pipeline()
    text_result = text_only.diffuse_transfer(
        latents=latents,
        timesteps=torch.tensor([7]),
        cond_ids=_ids(2),
        cond_mask=_mask(),
        uncond_ids=_ids(1),
        uncond_mask=_mask(),
        guidance_scale=3.0,
        control_guidance=1.0,
        control_guidance_interval=None,
        control_latents=[torch.zeros_like(latents)],
        shared_kwargs={"video_shape": (1, 1, 1), "fps": 24.0, "noisy_frame_mask": velocity_mask},
        velocity_mask=velocity_mask,
        condition_latents=torch.zeros_like(latents),
    )
    assert [(call["token"], call["has_control"]) for call in text_only.transformer.calls] == [
        (2, True),
        (1, True),
    ]
    torch.testing.assert_close(text_result, torch.full_like(latents, 104.0))


@pytest.mark.parametrize(
    ("text_cfg_below_one", "expected_calls"),
    [
        (False, [(2, True)]),
        (True, [(2, True), (1, True)]),
    ],
)
def test_diffuse_transfer_guidance_below_one_runs_text_cfg_only_when_opted_in(
    make_cosmos3_pipeline, sequential_cfg_parallel, text_cfg_below_one, expected_calls
) -> None:
    pipeline = make_cosmos3_pipeline()
    latents = torch.zeros(1, 2, 1, 1, 1)
    velocity_mask = torch.ones(1, 1, 1, 1, 1)

    pipeline.diffuse_transfer(
        latents=latents,
        timesteps=torch.tensor([7]),
        cond_ids=_ids(2),
        cond_mask=_mask(),
        uncond_ids=_ids(1),
        uncond_mask=_mask(),
        guidance_scale=0.0,
        control_guidance=1.0,
        control_guidance_interval=None,
        control_latents=[torch.zeros_like(latents)],
        shared_kwargs={"video_shape": (1, 1, 1), "fps": 24.0, "noisy_frame_mask": velocity_mask},
        velocity_mask=velocity_mask,
        condition_latents=torch.zeros_like(latents),
        text_cfg_below_one=text_cfg_below_one,
    )

    assert [(call["token"], call["has_control"]) for call in pipeline.transformer.calls] == expected_calls


def test_diffuse_transfer_interval_switches_branch_counts(make_cosmos3_pipeline, sequential_cfg_parallel) -> None:
    pipeline = make_cosmos3_pipeline()
    latents = torch.zeros(1, 2, 1, 1, 1)
    velocity_mask = torch.ones(1, 1, 1, 1, 1)

    result = pipeline.diffuse_transfer(
        latents=latents,
        timesteps=torch.tensor([900, 500, 100]),
        cond_ids=_ids(2),
        cond_mask=_mask(),
        uncond_ids=_ids(1),
        uncond_mask=_mask(),
        guidance_scale=3.0,
        control_guidance=1.5,
        control_guidance_interval=(400.0, 1000.0),
        control_latents=[torch.zeros_like(latents)],
        shared_kwargs={"video_shape": (1, 1, 1), "fps": 24.0, "noisy_frame_mask": velocity_mask},
        velocity_mask=velocity_mask,
        condition_latents=torch.zeros_like(latents),
        guidance_interval=(800.0, 1000.0),
    )

    assert [(call["token"], call["has_control"]) for call in pipeline.transformer.calls] == [
        (2, True),
        (2, False),
        (1, True),
        (2, True),
        (2, False),
        (2, True),
    ]
    torch.testing.assert_close(result, torch.full_like(latents, 408.0))


@pytest.mark.parametrize(
    ("hint_key", "emphasize_control", "expected_fps", "negative_prompt"),
    [
        ("edge", None, 8.0, None),
        ("wsm", None, 10.0, ""),
        ("edge", False, 8.0, "custom negative"),
    ],
)
def test_forward_transfer_uses_transfer_prompt_contract_and_source_fps_except_wsm(
    make_cosmos3_pipeline,
    hint_key: str,
    emphasize_control: bool | None,
    expected_fps: float,
    negative_prompt: str | None,
) -> None:
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3 import (
        COSMOS3_TRANSFER_CONTROL_DIRECTIVE_TEMPLATE,
        COSMOS3_TRANSFER_SYSTEM_PROMPT,
    )

    pipeline = make_cosmos3_pipeline()
    captured: dict[str, Any] = {}

    def fake_format(prompt, negative_prompt, num_frames, frame_rate, height, width, *args, **kwargs):
        del num_frames, height, width, args
        captured["prompt"] = prompt
        captured["negative_prompt"] = negative_prompt
        captured["format_frame_rate"] = frame_rate
        captured["format_kwargs"] = kwargs
        captured["format_aspect_ratio"] = kwargs["aspect_ratio_override"]
        return _ids(2), _mask(), _ids(1), _mask()

    def fake_encode(video: torch.Tensor) -> torch.Tensor:
        latent_frames = (video.shape[2] - 1) // pipeline.vae_scale_factor_temporal + 1
        return torch.ones(
            1,
            2,
            latent_frames,
            max(1, video.shape[-2] // pipeline.vae_scale_factor_spatial),
            max(1, video.shape[-1] // pipeline.vae_scale_factor_spatial),
        )

    def fake_prepare(target_norm, current_conditional_frames, generator, latents=None):
        del current_conditional_frames, generator
        latent = fake_encode(target_norm)
        velocity_mask = torch.ones(1, 1, latent.shape[2], 1, 1)
        return torch.zeros_like(latent), velocity_mask, torch.zeros_like(latent)

    def fake_diffuse_transfer(**kwargs):
        captured["shared_kwargs"] = kwargs["shared_kwargs"]
        return kwargs["latents"]

    pipeline._transfer_bucket_size = lambda sp, source_hw: (16, 16, "1,1")
    pipeline._format_and_tokenize_prompts = fake_format
    pipeline._encode_video_tensor = fake_encode
    pipeline._prepare_transfer_latents = fake_prepare
    pipeline.diffuse_transfer = fake_diffuse_transfer

    def fake_set_flow_shift(target):
        captured.setdefault("flow_shifts", []).append(target)
        pipeline._current_flow_shift = float(target)

    pipeline._set_flow_shift = fake_set_flow_shift
    pipeline._decode_latents = lambda latents: torch.zeros(1, 3, 5, 16, 16, device="meta")

    control = torch.zeros(3, 5, 16, 16, dtype=torch.uint8)
    extra_args = {
        hint_key: {"control": control},
        "max_frames": 5,
        "num_video_frames_per_chunk": 5,
        "show_control_condition": True,
    }
    if emphasize_control is not None:
        extra_args["emphasize_control_in_prompt"] = emphasize_control
    prompt_data = {
        "prompt": "transfer",
        "modalities": ["video"],
        "additional_information": {
            "preprocessed_transfer_video": torch.zeros(1, 3, 5, 16, 16),
            "transfer_input_fps": 8.0,
        },
    }
    if negative_prompt is not None:
        prompt_data["negative_prompt"] = negative_prompt
    request = SimpleNamespace(
        prompts=[prompt_data],
        sampling_params=make_sampling_params(
            height=16,
            width=16,
            # fps omitted (no frame_rate) -> non-wsm uses the source video fps (8), wsm uses its preset (10).
            extra_args=extra_args,
        ),
    )

    output = pipeline.forward(request)

    assert captured["format_frame_rate"] == expected_fps
    assert captured["format_aspect_ratio"] == "1,1"
    expected_negative_prompt = "" if negative_prompt is None else negative_prompt
    assert captured["negative_prompt"] == expected_negative_prompt
    assert captured["format_kwargs"]["use_system_prompt"] is True
    assert captured["format_kwargs"]["system_prompt"] == COSMOS3_TRANSFER_SYSTEM_PROMPT
    assert captured["format_kwargs"]["use_duration_template"] is True
    assert captured["format_kwargs"]["use_resolution_template"] is True
    assert captured["format_kwargs"]["negative_metadata_mode"] == "same"
    expected_suffix = (
        None if emphasize_control is False else COSMOS3_TRANSFER_CONTROL_DIRECTIVE_TEMPLATE.format(hint_names=hint_key)
    )
    assert captured["format_kwargs"]["prompt_suffix"] == expected_suffix
    assert captured["shared_kwargs"]["fps"] == expected_fps
    assert captured["flow_shifts"] == [10.0]
    # Transfer applies the V2V flow shift when building its timestep schedule.
    assert [call["shift"] for call in pipeline.scheduler.set_timesteps_calls] == [10.0]
    assert output.output["metadata"]["video"]["fps"] == expected_fps
    assert output.output["payload"]["video"].device.type == "meta"


def test_forward_transfer_runs_multichunk_overlap_path(
    make_cosmos3_pipeline,
    sequential_cfg_parallel,
) -> None:
    pipeline = make_cosmos3_pipeline()
    captured: dict[str, Any] = {"targets": [], "conditional_frames": []}

    pipeline._transfer_bucket_size = lambda sp, source_hw: (16, 16, "1,1")
    pipeline._format_and_tokenize_prompts = lambda *args, **kwargs: (_ids(2), _mask(), _ids(1), _mask())
    pipeline._set_flow_shift = lambda target, **_kwargs: captured.setdefault("flow_shifts", []).append(target)

    original_prepare = pipeline._prepare_transfer_latents

    def recording_prepare(target_norm, current_conditional_frames, generator, latents=None):
        captured["targets"].append(target_norm.detach().clone())
        captured["conditional_frames"].append(current_conditional_frames)
        prepared = original_prepare(target_norm, current_conditional_frames, generator, latents=latents)
        captured.setdefault("prepared", []).append(tuple(item.detach().clone() for item in prepared))
        return prepared

    pipeline._prepare_transfer_latents = recording_prepare

    decoded_chunks = [
        torch.tensor([-0.6, -0.5, -0.4, -0.3, -0.2], dtype=torch.float32),
        torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5], dtype=torch.float32),
    ]

    def fake_decode(latents):
        chunk_values = decoded_chunks[len(captured.setdefault("decode_calls", []))]
        captured["decode_calls"].append(latents.detach().clone())
        return chunk_values.view(1, 1, 5, 1, 1).expand(1, 3, 5, 16, 16).clone()

    pipeline._decode_latents = fake_decode

    transfer_video = torch.zeros(1, 3, 8, 16, 16)
    transfer_video[:, :, 1] = 1.0
    control = torch.zeros(3, 8, 16, 16, dtype=torch.uint8)
    request = SimpleNamespace(
        prompts=[
            {
                "prompt": "transfer",
                "modalities": ["video"],
                "additional_information": {
                    "preprocessed_transfer_video": transfer_video,
                    "transfer_input_fps": 8.0,
                },
            }
        ],
        sampling_params=make_sampling_params(
            height=16,
            width=16,
            num_inference_steps=1,
            guidance_scale=1.0,
            extra_args={
                "edge": {"control": control},
                "control_guidance": 1.0,
                "max_frames": 8,
                "num_video_frames_per_chunk": 5,
                "num_conditional_frames": 1,
                "num_first_chunk_conditional_frames": 2,
            },
        ),
    )

    output = pipeline.forward(request)

    assert captured["conditional_frames"] == [2, 1]
    assert len(captured["decode_calls"]) == 2

    # With return_trajectory_latents, each chunk's denoising loop is recorded.
    assert "trajectory" not in output.output["payload"]
    request.sampling_params.return_trajectory_latents = True
    captured["decode_calls"].clear()
    traced = pipeline.forward(request)
    request.sampling_params.return_trajectory_latents = False
    trajectory = traced.output["payload"]["trajectory"]
    latent_shape = tuple(captured["decode_calls"][0].shape[1:])
    # [steps + 1, chunks, C, T_lat, H_lat, W_lat] for one step and two chunks.
    assert tuple(trajectory["latents"].shape) == (2, 2, *latent_shape)
    assert tuple(trajectory["timesteps"].shape) == (1,)
    for chunk_id in range(2):
        torch.testing.assert_close(trajectory["latents"][-1, chunk_id], captured["decode_calls"][chunk_id][0])
    torch.testing.assert_close(traced.output["payload"]["video"], output.output["payload"]["video"])

    # Caller-supplied noise: one tensor per chunk, stacked in chunk order.
    chunk_shape = captured["prepared"][0][0].shape  # [1, C, T_lat, H_lat, W_lat]
    noise = torch.randn((2, *chunk_shape[1:]), generator=torch.Generator().manual_seed(7))
    prepared_by_seed = []
    for seed in (1, 2):
        captured["prepared"].clear()
        captured["decode_calls"].clear()
        request.sampling_params.seed = seed
        request.sampling_params.latents = noise
        pipeline.forward(request)
        prepared_by_seed.append([chunk[0] for chunk in captured["prepared"]])
    for chunk_id in range(2):
        # The seed no longer matters, and frames that are not conditioned hold the supplied noise.
        torch.testing.assert_close(prepared_by_seed[0][chunk_id], prepared_by_seed[1][chunk_id])
        torch.testing.assert_close(prepared_by_seed[0][chunk_id][:, :, -1], noise[chunk_id : chunk_id + 1, :, -1])
    request.sampling_params.latents = noise[:1]
    with pytest.raises(ValueError, match=r"must have shape \[2, C, T_lat, H_lat, W_lat\]"):
        pipeline.forward(request)
    request.sampling_params.latents = None
    assert output.output["payload"]["video"].shape == (1, 3, 8, 16, 16)
    torch.testing.assert_close(
        output.output["payload"]["video"][0, 0, :, 0, 0],
        torch.tensor([-0.6, -0.5, -0.4, -0.3, -0.2, 0.2, 0.3, 0.4]),
    )
    assert output.output["metadata"]["transfer"]["controls"]["edge"].shape == (1, 3, 8, 16, 16)
    torch.testing.assert_close(captured["targets"][0][:, :, 0], torch.full((1, 3, 16, 16), -1.0))
    torch.testing.assert_close(captured["targets"][0][:, :, 1], torch.full((1, 3, 16, 16), 1.0))
    torch.testing.assert_close(captured["targets"][0][:, :, 2:], torch.full((1, 3, 3, 16, 16), 1.0))
    torch.testing.assert_close(captured["targets"][1][:, :, 0], torch.full((1, 3, 16, 16), -0.2))


def test_forward_transfer_non_output_rank_uses_canonical_envelope(
    make_cosmos3_pipeline,
    sequential_cfg_parallel,
) -> None:
    pipeline = make_cosmos3_pipeline()
    pipeline.vae.distributed_executor = SimpleNamespace(rank=1)
    pipeline.vae.is_distributed_enabled = lambda: True
    pipeline._transfer_bucket_size = lambda sp, source_hw: (16, 16, "1,1")
    pipeline._format_and_tokenize_prompts = lambda *args, **kwargs: (_ids(2), _mask(), _ids(1), _mask())
    pipeline._set_flow_shift = lambda *_args, **_kwargs: None
    decoded = torch.zeros(1, 3, 1, 16, 16)
    pipeline._decode_latents = lambda latents: decoded

    request = SimpleNamespace(
        prompts=[{"prompt": "transfer", "modalities": ["video"]}],
        sampling_params=make_sampling_params(
            height=16,
            width=16,
            num_inference_steps=1,
            guidance_scale=1.0,
            extra_args={
                "edge": {"control": torch.zeros(3, 1, 16, 16, dtype=torch.uint8)},
                "max_frames": 1,
                "num_video_frames_per_chunk": 1,
            },
        ),
    )

    output = pipeline.forward(request)

    assert set(output.output) == {"payload", "metadata"}
    assert set(output.output["payload"]) == {"video"}
    torch.testing.assert_close(output.output["payload"]["video"], decoded)
    assert output.output["metadata"] == {"video": {"fps": 24.0}}


def test_diffuse_keeps_paired_cfg_when_cache_dit_active(make_cosmos3_pipeline) -> None:
    """With cache-dit active the uncond pass is kept even outside the guidance
    interval (so cache-dit's has_separate_cfg parity stays in phase), and the
    output is numerically identical to the skip path.

    Contrast with ``test_diffuse_covers_cfg_and_i2v_steps`` (no marker), where
    the same inputs skip the out-of-interval uncond pass: calls == [2, 1, 2].
    """
    pipeline = make_cosmos3_pipeline()
    # Marker normally set by ``enable_cache_for_cosmos3`` when cache-dit is on.
    pipeline._cache_dit_requires_paired_cfg = True
    latents = torch.zeros(1, 2, 1, 1, 1)

    result = pipeline.diffuse(
        latents=latents,
        timesteps=torch.tensor([900, 100]),
        cond_ids=_ids(2),
        cond_mask=_mask(),
        uncond_ids=_ids(1),
        uncond_mask=_mask(),
        guidance_scale=3.0,
        shared_kwargs={"video_shape": (1, 1, 1), "fps": 24.0},
        guidance_interval=(500.0, 1000.0),
    )

    # t=900 is inside the interval (cond+uncond); t=100 is outside but the
    # uncond pass is still issued -> paired cond/uncond at every step.
    assert [call["token"] for call in pipeline.transformer.calls] == [2, 1, 2, 1]
    # Identical result to the skip path: out-of-interval combine uses scale=1.0,
    # so combine_cfg_noise(cond=2, uncond=1, 1.0) == 2 == the skipped cond value.
    torch.testing.assert_close(result, torch.full_like(latents, 6.0))


class TestForwardRouting:
    def _install_forward_stubs(self, pipeline):
        captured: dict[str, Any] = {"diffuse_calls": [], "prepare_calls": []}

        def fake_format(
            prompt,
            negative_prompt,
            num_frames,
            frame_rate,
            height,
            width,
            max_sequence_length,
            sp,
            use_system_prompt=False,
            is_t2i=False,
        ):
            captured["format"] = {
                "prompt": prompt,
                "negative_prompt": negative_prompt,
                "num_frames": num_frames,
                "frame_rate": frame_rate,
                "height": height,
                "width": width,
                "use_system_prompt": use_system_prompt,
                "is_t2i": is_t2i,
            }
            return _ids(2), _mask(), _ids(1), _mask()

        def fake_prepare(height, width, num_frames, generator, latents=None):
            assert latents is None
            captured["prepare_calls"].append((height, width, num_frames, generator.initial_seed()))
            return torch.zeros(1, 2, 1, 1, 1)

        def fake_diffuse(**kwargs):
            captured["diffuse_calls"].append(kwargs)
            outputs = [kwargs["latents"] + len(captured["diffuse_calls"])]
            if kwargs.get("action_latents") is not None:
                outputs.append(kwargs["action_latents"] + 3.0)
            if kwargs.get("sound_latents") is not None:
                outputs.append(kwargs["sound_latents"] + 2.0)
            return outputs[0] if len(outputs) == 1 else tuple(outputs)

        pipeline._format_and_tokenize_prompts = fake_format
        pipeline._prepare_latents = fake_prepare

        def fake_set_flow_shift(target):
            captured.setdefault("flow_shifts", []).append(target)
            pipeline._current_flow_shift = float(target)

        pipeline._set_flow_shift = fake_set_flow_shift
        pipeline.diffuse = fake_diffuse
        pipeline._decode_latents = lambda latents: latents
        return captured

    @pytest.mark.parametrize(
        ("prompt", "sampling_params", "expected"),
        [
            (
                {"prompt": "A painted robot", "modalities": ["image"]},
                make_sampling_params(num_outputs_per_prompt=2),
                {
                    "key": "image",
                    "is_t2i": True,
                    "flow": [3.0],
                    # num_outputs_per_prompt=2 runs as one batched diffusion.
                    "steps": [50],
                    "frames": 1,
                },
            ),
            (
                "A warehouse robot",
                make_sampling_params(),
                {
                    "key": "video",
                    "is_t2i": False,
                    "flow": [10.0],
                    "steps": [35],
                    "frames": 189,
                },
            ),
        ],
    )
    def test_forward_defaults_and_mode_selection(
        self,
        make_cosmos3_pipeline,
        prompt,
        sampling_params,
        expected,
    ) -> None:
        pipeline = make_cosmos3_pipeline()
        captured = self._install_forward_stubs(pipeline)

        output = pipeline.forward(make_request_batch(prompt, sampling_params))

        if expected["key"] == "video":
            assert output.media is not None
            assert output.output is None
        else:
            assert expected["key"] in output.output
        assert captured["format"]["is_t2i"] is expected["is_t2i"]
        assert captured["format"]["num_frames"] == expected["frames"]
        assert captured["flow_shifts"] == expected["flow"]
        assert [call["num_inference_steps"] for call in pipeline.scheduler.set_timesteps_calls] == expected["steps"]
        assert all(call["shift"] == expected["flow"][0] for call in pipeline.scheduler.set_timesteps_calls)

    def _record_t2i_events(self, pipeline) -> list[Any]:
        """Use the real latent draw and record draws and diffusions in call order."""
        events: list[Any] = []
        real_prepare = type(pipeline)._prepare_latents.__get__(pipeline)

        def prepare(height, width, num_frames, generator, latents=None):
            events.append("prepare")
            return real_prepare(height, width, num_frames, generator, latents=latents)

        def diffuse(**kwargs):
            latents = kwargs["latents"]
            events.append(("diffuse", latents.clone()))
            # Tag each row so a permuted output would be visible.
            return latents + torch.arange(latents.shape[0], dtype=latents.dtype).view(-1, 1, 1, 1, 1)

        pipeline._prepare_latents = prepare
        pipeline.diffuse = diffuse
        return events

    @staticmethod
    def _serial_t2i_draws(num_outputs: int, seed: int = 123) -> list[torch.Tensor]:
        from diffusers.utils.torch_utils import randn_tensor

        generator = torch.Generator("cpu").manual_seed(seed)
        return [randn_tensor((1, 2, 1, 2, 2), generator=generator, dtype=torch.float32) for _ in range(num_outputs)]

    @staticmethod
    def _t2i_od_config(*, additional_config=None, cache_backend=None, offload=None, **parallel_kwargs):
        from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig

        return OmniDiffusionConfig(
            model=None,
            additional_config=additional_config or {},
            cache_backend=cache_backend,
            parallel_config=DiffusionParallelConfig(**parallel_kwargs),
            **({offload: True} if offload else {}),
        )

    @pytest.mark.parametrize(
        "od_config_kwargs",
        [
            pytest.param({}, id="default"),
            pytest.param({"additional_config": {"cosmos3_batch_t2i_outputs": True}}, id="opt_in"),
            # DP replicas each run the whole GEN forward on one GPU.
            pytest.param({"data_parallel_size": 2}, id="data_parallel"),
            # Offload only changes where GEN weights live, not the batched path.
            pytest.param({"offload": "enable_layerwise_offload"}, id="layerwise_offload"),
            pytest.param(
                {"offload": "enable_distributed_layerwise_offload", "data_parallel_size": 2},
                id="distributed_layerwise_offload",
            ),
        ],
    )
    def test_t2i_outputs_share_one_batched_diffusion(self, make_cosmos3_pipeline, od_config_kwargs) -> None:
        pipeline = make_cosmos3_pipeline()
        pipeline.od_config = self._t2i_od_config(**od_config_kwargs)
        assert pipeline._can_batch_t2i_outputs()
        self._install_forward_stubs(pipeline)
        events = self._record_t2i_events(pipeline)

        output = pipeline.forward(
            make_request_batch(
                {"prompt": "A painted robot", "modalities": ["image"]},
                make_sampling_params(height=16, width=16, num_outputs_per_prompt=3),
            )
        )

        assert [event if isinstance(event, str) else event[0] for event in events] == [
            "prepare",
            "prepare",
            "prepare",
            "diffuse",
        ]
        # The batch holds the serial loop's draws, in draw order.
        expected = torch.cat(self._serial_t2i_draws(3), dim=0)
        assert torch.equal(events[-1][1], expected)
        assert len(pipeline.scheduler.set_timesteps_calls) == 1
        image = output.output["image"]
        assert image.shape[0] == 3
        torch.testing.assert_close(
            image, expected + torch.arange(3, dtype=expected.dtype).view(-1, 1, 1, 1, 1), atol=0, rtol=0
        )

    @pytest.mark.parametrize(
        "additional_config",
        [
            pytest.param({}, id="batched"),
            pytest.param({"cosmos3_batch_t2i_outputs": False}, id="serial"),
        ],
    )
    def test_t2i_outputs_use_request_noise_per_image(self, make_cosmos3_pipeline, additional_config) -> None:
        pipeline = make_cosmos3_pipeline()
        pipeline.od_config = self._t2i_od_config(additional_config=additional_config)
        self._install_forward_stubs(pipeline)
        events = self._record_t2i_events(pipeline)
        # One noise tensor per image, stacked in draw order; the seed is a different one.
        noise = torch.cat(self._serial_t2i_draws(3, seed=123), dim=0)

        def run(latents):
            events.clear()
            pipeline.forward(
                make_request_batch(
                    {"prompt": "A painted robot", "modalities": ["image"]},
                    make_sampling_params(height=16, width=16, num_outputs_per_prompt=3, seed=999, latents=latents),
                )
            )
            return torch.cat([event[1] for event in events if not isinstance(event, str)], dim=0)

        assert torch.equal(run(noise), noise)
        assert not torch.equal(run(None), noise)
        with pytest.raises(ValueError, match=r"must have shape \[3, C, T_lat, H_lat, W_lat\]"):
            run(noise[:2])

    @pytest.mark.parametrize(
        ("fallback", "od_config_kwargs"),
        [
            pytest.param("batch_invariant", {}, id="batch_invariant"),
            pytest.param("distilled", {}, id="distilled"),
            pytest.param("pipeline_parallel", {}, id="pipeline_parallel"),
            pytest.param(None, {"additional_config": {"cosmos3_batch_t2i_outputs": False}}, id="opt_out"),
            pytest.param(None, {"cache_backend": "cache_dit"}, id="cache_dit"),
            pytest.param(None, {"cache_backend": "sea_cache"}, id="sea_cache"),
            pytest.param(None, {"ulysses_degree": 2}, id="sequence_parallel"),
            pytest.param(None, {"tensor_parallel_size": 2}, id="tensor_parallel"),
            pytest.param(None, {"cfg_parallel_size": 2}, id="cfg_parallel"),
            pytest.param(None, {"use_hsdp": True, "hsdp_shard_size": 2}, id="hsdp"),
        ],
    )
    def test_t2i_outputs_fall_back_to_serial(
        self, make_cosmos3_pipeline, monkeypatch, fallback, od_config_kwargs
    ) -> None:
        pipeline = make_cosmos3_pipeline()
        pipeline.od_config = self._t2i_od_config(**od_config_kwargs)
        self._install_forward_stubs(pipeline)
        events = self._record_t2i_events(pipeline)
        if fallback == "batch_invariant":
            monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
        elif fallback == "distilled":
            pipeline.is_distilled_model = True
            pipeline._scheduler_init_t_list = [1.0, 0.5]
        elif fallback == "pipeline_parallel":
            monkeypatch.setattr(pipeline, "_pp_parallel_active", lambda: True)
        assert not pipeline._can_batch_t2i_outputs()

        output = pipeline.forward(
            make_request_batch(
                {"prompt": "A painted robot", "modalities": ["image"]},
                make_sampling_params(height=16, width=16, num_outputs_per_prompt=2),
            )
        )

        # The serial loop interleaves draws and diffusions, so a stochastic
        # scheduler keeps its generator order.
        assert [event if isinstance(event, str) else event[0] for event in events] == [
            "prepare",
            "diffuse",
            "prepare",
            "diffuse",
        ]
        draws = self._serial_t2i_draws(2)
        assert [event[1].shape[0] for event in events if not isinstance(event, str)] == [1, 1]
        assert torch.equal(events[1][1], draws[0])
        assert torch.equal(events[3][1], draws[1])
        assert output.output["image"].shape[0] == 2

    def test_t2i_single_output_unchanged(self, make_cosmos3_pipeline) -> None:
        pipeline = make_cosmos3_pipeline()
        self._install_forward_stubs(pipeline)
        events = self._record_t2i_events(pipeline)

        output = pipeline.forward(
            make_request_batch(
                {"prompt": "A painted robot", "modalities": ["image"]},
                make_sampling_params(height=16, width=16, num_outputs_per_prompt=1),
            )
        )

        assert [event if isinstance(event, str) else event[0] for event in events] == ["prepare", "diffuse"]
        assert torch.equal(events[1][1], self._serial_t2i_draws(1)[0])
        assert output.output["image"].shape[0] == 1

    def test_forward_i2v_sound_and_action_routes(self, make_cosmos3_pipeline) -> None:
        pipeline = make_cosmos3_pipeline()
        captured = self._install_forward_stubs(pipeline)
        image_tensor = torch.zeros(1, 3, 16, 16)
        velocity_mask = torch.ones(1, 1, 1, 1, 1)

        pipeline._prepare_latents_i2v = lambda *args, **kwargs: (
            torch.zeros(1, 2, 1, 1, 1),
            velocity_mask,
            torch.zeros(1, 2, 1, 1, 1),
        )
        pipeline.forward(
            make_request_batch(
                {
                    "prompt": "move",
                    "modalities": ["video"],
                    "additional_information": {"preprocessed_image": image_tensor},
                },
                make_sampling_params(height=16, width=16, num_frames=5),
            )
        )
        assert captured["diffuse_calls"][-1]["shared_kwargs"]["noisy_frame_mask"] is velocity_mask

        video_tensor = torch.zeros(1, 3, 5, 16, 16)
        v2v_condition = torch.full((1, 2, 2, 1, 1), 4.0)
        v2v_mask = torch.tensor([[[[[0.0]], [[1.0]]]]])
        pipeline._prepare_latents_v2v = lambda *args, **kwargs: (
            torch.zeros(1, 2, 2, 1, 1),
            v2v_mask,
            v2v_condition,
        )
        pipeline.forward(
            make_request_batch(
                {
                    "prompt": "continue",
                    "modalities": ["video"],
                    "additional_information": {
                        "preprocessed_video": video_tensor,
                        "condition_frame_indexes_vision": [0],
                    },
                },
                make_sampling_params(height=16, width=16, num_frames=5),
            )
        )
        assert captured["flow_shifts"][-1] == 10.0
        assert captured["format"]["negative_prompt"] == ""
        assert captured["diffuse_calls"][-1]["shared_kwargs"]["noisy_frame_mask"] is v2v_mask
        assert captured["diffuse_calls"][-1]["condition_latents"] is v2v_condition

        pipeline.transformer = pipeline.transformer.__class__(latent_channel_size=2, sound_gen=True, sound_dim=3)
        sound_latents = torch.zeros(1, 3, 4)
        pipeline._resolve_sound_target_samples = lambda *args: (20, 2.0, 10)
        pipeline._prepare_sound_latents = lambda *args, **kwargs: (sound_latents, 4)
        pipeline._decode_sound_latents = lambda *args: torch.ones(1, 2, 20)
        output = pipeline.forward(
            make_request_batch(
                {"prompt": "A robot", "modalities": ["video"], "generate_sound": True},
                make_sampling_params(num_frames=9, frame_rate=3.0),
            )
        )
        assert captured["diffuse_calls"][-1]["sound_latents"] is sound_latents
        assert output.output["audio_sample_rate"] == 10

        pipeline.transformer = pipeline.transformer.__class__(latent_channel_size=2, action_gen=True, action_dim=4)
        output = pipeline.forward(
            make_request_batch(
                {
                    "prompt": "Pick the block.",
                    "modalities": ["video"],
                    "additional_information": {"preprocessed_image": image_tensor},
                },
                make_sampling_params(
                    height=16,
                    width=16,
                    extra_args={
                        "action_mode": "policy",
                        "action_chunk_size": 2,
                        "raw_action_dim": 2,
                        "domain_name": "bridge_orig_lerobot",
                    },
                ),
            )
        )
        assert captured["diffuse_calls"][-1]["shared_kwargs"]["action_domain_ids"].tolist() == [7]
        assert output.output["payload"]["actions"].shape == (1, 2, 2)
        assert output.output["metadata"]["actions"] == {
            "raw_action_dim": 2,
            "action_mode": "policy",
            "domain_id": 7,
        }
        assert "common" not in output.output["metadata"]

    @pytest.mark.parametrize("raw_pixels", [False, True])
    def test_forward_dispatches_robolab_policy_flow(
        self,
        make_cosmos3_pipeline,
        monkeypatch: pytest.MonkeyPatch,
        raw_pixels: bool,
    ) -> None:
        from vllm_omni.diffusion.models.cosmos3 import pipeline_cosmos3

        pipeline = make_cosmos3_pipeline()
        pipeline.transformer = pipeline.transformer.__class__(latent_channel_size=2, action_gen=True, action_dim=4)
        captured = self._install_forward_stubs(pipeline)
        video_latents = torch.zeros(1, 2, 1, 1, 1)
        velocity_mask = torch.ones(1, 1, 1, 1, 1)
        condition_latents = torch.zeros_like(video_latents)

        inputs = pipeline_cosmos3.RoboLabPolicyInputs(
            prompt="Pick the cube.",
            video_tensor=(
                torch.arange(3 * 3 * 16 * 16).reshape(1, 3, 3, 16, 16).to(torch.uint8)
                if raw_pixels
                else torch.zeros(1, 3, 3, 16, 16)
            ),
            action_tensor=torch.zeros(2, 2),
            action_condition_indexes=[0],
            action_start_frame_offset=1,
            raw_action_dim=2,
            domain_id=7,
            fps=15.0,
            height=16,
            width=16,
            image_size=None,
            num_frames=3,
            num_inference_steps=4,
            guidance_scale=3.0,
            flow_shift=5.0,
            seed=11,
            history_length=1,
            action_space="joint_pos",
            observation={},
        )

        def fake_prepare_action_latents(**kwargs):
            captured["prepare_action"] = kwargs
            action_chunk_size = kwargs["action_chunk_size"]
            raw_action_dim = int(kwargs["raw_action_dim"])
            return (
                torch.zeros(1, action_chunk_size, 4),
                torch.ones(1, action_chunk_size, 1),
                torch.zeros(1, action_chunk_size, 4),
                raw_action_dim,
            )

        def fake_prepare_action_video(*args, **kwargs):
            captured["prepare_action_video"] = {"args": args, "kwargs": kwargs}
            return video_latents, velocity_mask, condition_latents

        monkeypatch.setattr(
            pipeline_cosmos3,
            "build_robolab_unipc_scheduler",
            lambda num_steps, shift, device: StubScheduler(list(range(num_steps, 0, -1)), flow_shift=shift),
        )
        pipeline._build_robolab_policy_inputs = lambda sp, prompt_data, request_id=None: inputs
        pipeline._prepare_action_latents = fake_prepare_action_latents
        pipeline._prepare_latents_action_video = fake_prepare_action_video
        pipeline._decode_latents = lambda latents: (_ for _ in ()).throw(
            AssertionError("RoboLab should not decode video")
        )

        output = pipeline.forward(make_request_batch("ignored", make_sampling_params()))

        assert captured["format"] == {
            "prompt": "Pick the cube.",
            "negative_prompt": "",
            "num_frames": 3,
            "frame_rate": 15.0,
            "height": 16,
            "width": 16,
            "use_system_prompt": False,
            "is_t2i": False,
        }
        assert "flow_shifts" not in captured
        assert pipeline.scheduler.set_timesteps_calls == []
        assert captured["prepare_action"]["clean_action"] is inputs.action_tensor
        assert captured["prepare_action"]["condition_indexes"] == [0]
        assert captured["prepare_action_video"]["kwargs"] == {"image_size": None, "latents": None}
        assert captured["prepare_action"]["latents"] is None
        prepared_video = captured["prepare_action_video"]["args"][0]
        assert prepared_video is inputs.video_tensor
        assert captured["prepare_action_video"]["kwargs"] == {"image_size": None, "latents": None}
        assert captured["prepare_action"]["latents"] is None
        assert captured["diffuse_calls"][-1]["shared_kwargs"]["action_domain_ids"].tolist() == [7]
        assert captured["diffuse_calls"][-1]["timesteps"].tolist() == [4, 3, 2, 1]
        assert output.output["payload"]["actions"].shape == (1, 2, 2)
        assert output.output["metadata"]["actions"] == {
            "raw_action_dim": 2,
            "action_mode": "policy",
            "domain_id": 7,
        }
        assert output.output["metadata"]["common"]["action_only_output"] is True
        assert "robolab_action_postprocess" in output.output["metadata"]["internal"]
        assert "robolab_policy_inputs" not in output.output["metadata"]

        # Caller-supplied initial noise reaches both latent preparations.
        video_noise = torch.ones(1, 2, 1, 1, 1)
        action_noise = torch.ones(1, 2, 4)
        pipeline.forward(
            make_request_batch("ignored", make_sampling_params(latents=video_noise, action_latents=action_noise))
        )
        assert captured["prepare_action_video"]["kwargs"]["latents"] is video_noise
        assert captured["prepare_action"]["latents"] is action_noise
        with pytest.raises(ValueError, match="audio_latents was supplied, but this request does not generate sound"):
            pipeline.forward(make_request_batch("ignored", make_sampling_params(audio_latents=torch.zeros(1, 3, 4))))

    @pytest.mark.parametrize(
        ("prompt", "sampling_params", "message"),
        [
            (["one", "two"], make_sampling_params(), "single prompt"),
            ({"prompt": "one", "modalities": ["image", "video"]}, make_sampling_params(), "both image and video"),
            (
                {"prompt": "x", "modalities": ["image"], "generate_sound": True},
                make_sampling_params(),
                "only for video",
            ),
            (
                {"prompt": "x", "modalities": ["image"]},
                make_sampling_params(extra_args={"edge": {"control_path": "/tmp/control.mp4"}}),
                "transfer inference is supported only for video outputs",
            ),
            (
                {"prompt": "x", "modalities": ["video"], "generate_sound": True},
                make_sampling_params(extra_args={"edge": {"control_path": "/tmp/control.mp4"}}),
                "cannot be combined with sound generation",
            ),
            (
                {"prompt": "x", "modalities": ["video"]},
                make_sampling_params(
                    extra_args={
                        "edge": {"control_path": "/tmp/control.mp4"},
                        "action_mode": "policy",
                    }
                ),
                "cannot be combined with action generation",
            ),
            (
                {
                    "prompt": "x",
                    "modalities": ["image"],
                    "additional_information": {"preprocessed_image": torch.zeros(1, 3, 16, 16)},
                },
                make_sampling_params(),
                "image-conditioned image generation is unsupported",
            ),
        ],
    )
    def test_forward_rejects_invalid_public_requests(
        self,
        make_cosmos3_pipeline,
        prompt,
        sampling_params,
        message,
    ) -> None:
        pipeline = make_cosmos3_pipeline()
        pipeline.transformer = pipeline.transformer.__class__(latent_channel_size=2, sound_gen=True, sound_dim=3)
        # Stub generation so a request that passes validation returns instead of failing later.
        self._install_forward_stubs(pipeline)

        with pytest.raises(ValueError, match=message):
            pipeline.forward(make_request_batch(prompt, sampling_params))


def _make_pp_pipeline(make_cosmos3_pipeline, monkeypatch: pytest.MonkeyPatch, *, first: bool, last: bool):
    """Build a stub pipeline that pretends pipeline parallelism is active."""
    from vllm_omni.diffusion.models.cosmos3 import pipeline_cosmos3 as pipeline_module

    pipeline = make_cosmos3_pipeline()
    pipeline.transformer = pipeline.transformer.__class__(
        latent_channel_size=2, action_gen=True, action_dim=4, sound_gen=True, sound_dim=3
    )
    monkeypatch.setattr(pipeline, "_pp_parallel_active", lambda: True)
    monkeypatch.setattr(pipeline_module, "is_pipeline_first_stage", lambda: first)
    monkeypatch.setattr(pipeline_module, "is_pipeline_last_stage", lambda: last)
    monkeypatch.setattr(
        pipeline,
        "predict_noise_maybe_with_cfg",
        lambda *args, **kwargs: None,  # PP driver returns None off the last rank
    )
    return pipeline


@pytest.mark.parametrize("batch", [1, 2])
def test_diffuse_pp_none_branch_unpacks_joint_on_first_rank(
    make_cosmos3_pipeline, monkeypatch: pytest.MonkeyPatch, batch: int
) -> None:
    pipeline = _make_pp_pipeline(make_cosmos3_pipeline, monkeypatch, first=True, last=False)

    # What the last PP rank sends back to rank 0 after its scheduler step:
    # the packed [video | action | sound] joint tensor, flattened per batch row.
    video = torch.full((batch, 2, 1, 1, 1), 11.0)
    action = torch.full((batch, 3, 4), 22.0)
    sound = torch.full((batch, 3, 2), 33.0)
    packed = torch.cat([video.reshape(batch, -1), action.reshape(batch, -1), sound.reshape(batch, -1)], dim=1)

    def fake_recv(noise_pred, t, latents, do_true_cfg, per_request_scheduler=None, generator=None):
        assert noise_pred is None
        return packed.clone()

    monkeypatch.setattr(pipeline, "scheduler_step_maybe_with_cfg", fake_recv)

    video_out, action_out, sound_out = pipeline.diffuse(
        latents=torch.zeros_like(video),
        action_latents=torch.zeros_like(action),
        sound_latents=torch.zeros_like(sound),
        timesteps=torch.tensor([9, 3]),
        cond_ids=_ids(2),
        cond_mask=_mask(),
        uncond_ids=_ids(1),
        uncond_mask=_mask(),
        guidance_scale=1.0,
        shared_kwargs={"video_shape": (1, 1, 1), "fps": 24.0},
    )
    torch.testing.assert_close(video_out, video)
    torch.testing.assert_close(action_out, action)
    torch.testing.assert_close(sound_out, sound)
    assert pipeline.transformer.pp_reset_calls == 1


@pytest.mark.parametrize("first", [False, True])
def test_diffuse_pp_rejects_joint_sizes_not_divisible_by_batch(
    make_cosmos3_pipeline, monkeypatch: pytest.MonkeyPatch, first: bool
) -> None:
    pipeline = _make_pp_pipeline(make_cosmos3_pipeline, monkeypatch, first=first, last=False)
    with pytest.raises(ValueError, match="joint latent sizes must be divisible"):
        pipeline.diffuse(
            latents=torch.zeros(2, 2, 1, 1, 1),
            action_latents=torch.zeros(1, 3, 3),
            timesteps=torch.tensor([9]),
            cond_ids=_ids(2),
            cond_mask=_mask(),
            uncond_ids=_ids(1),
            uncond_mask=_mask(),
            guidance_scale=1.0,
            shared_kwargs={"video_shape": (1, 1, 1), "fps": 24.0},
        )


def test_diffuse_pp_none_branch_keeps_local_latents_on_middle_rank(
    make_cosmos3_pipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    pipeline = _make_pp_pipeline(make_cosmos3_pipeline, monkeypatch, first=False, last=False)

    latents = torch.full((1, 2, 1, 1, 1), 5.0)
    action = torch.full((1, 3, 4), 6.0)
    sound = torch.full((1, 3, 2), 7.0)

    def fake_recv(noise_pred, t, latents, do_true_cfg, per_request_scheduler=None, generator=None):
        # Middle ranks do not receive the packed result; the handshake leaves
        # the local latents untouched.
        return latents

    monkeypatch.setattr(pipeline, "scheduler_step_maybe_with_cfg", fake_recv)

    video_out, action_out, sound_out = pipeline.diffuse(
        latents=latents,
        action_latents=action,
        sound_latents=sound,
        timesteps=torch.tensor([9, 3]),
        cond_ids=_ids(2),
        cond_mask=_mask(),
        uncond_ids=_ids(1),
        uncond_mask=_mask(),
        guidance_scale=1.0,
        shared_kwargs={"video_shape": (1, 1, 1), "fps": 24.0},
    )
    torch.testing.assert_close(video_out, latents)
    torch.testing.assert_close(action_out, action)
    torch.testing.assert_close(sound_out, sound)


def test_diffuse_pp_none_branch_video_only_returns_tensor(
    make_cosmos3_pipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    pipeline = _make_pp_pipeline(make_cosmos3_pipeline, monkeypatch, first=True, last=False)

    received = torch.full((1, 2, 1, 1, 1), 9.0)

    def fake_recv(noise_pred, t, latents, do_true_cfg, per_request_scheduler=None, generator=None):
        assert noise_pred is None
        return received.clone()

    monkeypatch.setattr(pipeline, "scheduler_step_maybe_with_cfg", fake_recv)

    result = pipeline.diffuse(
        latents=torch.zeros(1, 2, 1, 1, 1),
        timesteps=torch.tensor([9, 3]),
        cond_ids=_ids(2),
        cond_mask=_mask(),
        uncond_ids=_ids(1),
        uncond_mask=_mask(),
        guidance_scale=1.0,
        shared_kwargs={"video_shape": (1, 1, 1), "fps": 24.0},
    )
    assert isinstance(result, torch.Tensor)
    torch.testing.assert_close(result, received)


def test_diffuse_pp_sequential_cfg_skips_local_combine_off_last_rank(
    make_cosmos3_pipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    pipeline = _make_pp_pipeline(make_cosmos3_pipeline, monkeypatch, first=True, last=False)
    combines: list[Any] = []
    real_combine = pipeline.combine_cfg_noise

    def recording_combine(*args, **kwargs):
        combines.append(args)
        return real_combine(*args, **kwargs)

    monkeypatch.setattr(pipeline, "combine_cfg_noise", recording_combine)
    # Off the last rank the driver returns None, so _step must take the
    # None-branch instead of combining locally.
    monkeypatch.setattr(pipeline, "predict_noise_maybe_with_cfg", lambda *args, **kwargs: None)

    def fake_recv(noise_pred, t, latents, do_true_cfg, per_request_scheduler=None, generator=None):
        return torch.zeros_like(latents)

    monkeypatch.setattr(pipeline, "scheduler_step_maybe_with_cfg", fake_recv)

    result = pipeline.diffuse(
        latents=torch.zeros(1, 2, 1, 1, 1),
        timesteps=torch.tensor([9]),
        cond_ids=_ids(2),
        cond_mask=_mask(),
        uncond_ids=_ids(1),
        uncond_mask=_mask(),
        guidance_scale=3.0,
        shared_kwargs={"video_shape": (1, 1, 1), "fps": 24.0},
    )
    assert combines == []
    assert isinstance(result, torch.Tensor)


def test_predict_noise_passes_intermediate_tensors_through(make_cosmos3_pipeline) -> None:
    """Non-last PP ranks: the transformer returns IntermediateTensors and
    predict_noise must forward them untouched (no dtype conversion)."""
    from vllm.sequence import IntermediateTensors

    pipeline = make_cosmos3_pipeline()

    class PPStubTransformer(StubCosmos3Transformer):
        def forward(self, **kwargs: Any) -> IntermediateTensors:
            return IntermediateTensors({"hidden_gen": torch.zeros(1, 4, 8)})

    pipeline.transformer = PPStubTransformer(latent_channel_size=2)

    out = pipeline.predict_noise(
        _cache_context="cond",
        hidden_states=torch.zeros(1, 2, 1, 1, 1),
        timestep=torch.tensor([1.0]),
        text_ids=_ids(2),
        text_mask=_mask(),
        intermediate_tensors=None,
    )
    assert isinstance(out, IntermediateTensors)
    assert torch.equal(out["hidden_gen"], torch.zeros(1, 4, 8))


def test_forward_transfer_rejects_pipeline_parallel(make_cosmos3_pipeline, monkeypatch: pytest.MonkeyPatch) -> None:
    pipeline = make_cosmos3_pipeline()
    monkeypatch.setattr(pipeline, "_pp_parallel_active", lambda: True)

    with pytest.raises(NotImplementedError, match="pipeline parallelism"):
        pipeline._forward_transfer(
            prompt="transfer",
            negative_prompt="",
            sp=make_sampling_params(),
            transfer_config=SimpleNamespace(),
            transfer_video_tensor=None,
            transfer_input_fps=None,
        )


# -- Cosmos3-Nano-Transfer-Auto deployment contract ---------------------------------


@pytest.mark.parametrize(
    ("override", "fa_version", "expected"),
    [
        (None, 4, "maskless"),
        (None, 3, "maskless"),
        (None, 2, "maskless"),
        (None, None, "triton"),
        ("triton", 4, "triton"),
        ("maskless", 4, "maskless"),
    ],
)
def test_multiview_backend_defaults_to_maskless_with_vllm_flash_attn(
    monkeypatch: pytest.MonkeyPatch, override: str | None, fa_version: int | None, expected: str
) -> None:
    from vllm_omni.diffusion.attention.backends.utils import fa
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3_multiview import (
        COSMOS3_MULTIVIEW_BACKEND_ENV,
        Cosmos3MultiviewPipeline,
    )

    def resolve_vllm_flash_attn_version() -> int:
        if fa_version is None:
            raise RuntimeError("vLLM-bundled versioned FlashAttention requires CUDA")
        return fa_version

    if override is None:
        monkeypatch.delenv(COSMOS3_MULTIVIEW_BACKEND_ENV, raising=False)
    else:
        monkeypatch.setenv(COSMOS3_MULTIVIEW_BACKEND_ENV, override)
    monkeypatch.setattr(fa, "resolve_vllm_flash_attn_version", resolve_vllm_flash_attn_version)

    assert Cosmos3MultiviewPipeline._resolve_attention_backend() == expected


@pytest.mark.parametrize("error_type", [ImportError, ModuleNotFoundError])
def test_multiview_sparse_backend_keeps_triton_when_flash_attn_import_fails(
    monkeypatch: pytest.MonkeyPatch, error_type: type[ImportError]
) -> None:
    from vllm_omni.diffusion.attention.backends.utils import fa
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3_multiview import (
        COSMOS3_MULTIVIEW_BACKEND_ENV,
        Cosmos3MultiviewPipeline,
    )

    monkeypatch.delenv(COSMOS3_MULTIVIEW_BACKEND_ENV, raising=False)
    monkeypatch.setattr(
        fa,
        "resolve_vllm_flash_attn_version",
        Mock(side_effect=error_type("CUDA FlashAttention extensions unavailable")),
    )

    assert Cosmos3MultiviewPipeline._resolve_attention_backend() == "triton"


@pytest.mark.parametrize("override", ["fa4", "flex", "unknown", ""])
def test_multiview_backend_rejects_invalid_overrides(monkeypatch: pytest.MonkeyPatch, override: str) -> None:
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3_multiview import (
        COSMOS3_MULTIVIEW_BACKEND_ENV,
        Cosmos3MultiviewPipeline,
    )

    monkeypatch.setenv(COSMOS3_MULTIVIEW_BACKEND_ENV, override)
    with pytest.raises(ValueError, match=COSMOS3_MULTIVIEW_BACKEND_ENV):
        Cosmos3MultiviewPipeline._resolve_attention_backend()


@pytest.mark.parametrize("count", [1, 2])
def test_multiview_accepts_single_camera_and_reordered_subsets(count: int) -> None:
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3_multiview import Cosmos3MultiviewPipeline
    from vllm_omni.model_extras.cosmos3 import COSMOS3_MADS_CAMERAS

    pipeline = object.__new__(Cosmos3MultiviewPipeline)
    pipeline.multiview_cameras = COSMOS3_MADS_CAMERAS
    pipeline.multiview_config = multiview_contract()
    views = [
        {"camera_key": "camera_front_tele_30fov", "prompt": "A truck merges."},
        {"camera_key": "camera_front_wide_120fov", "prompt": "A car drives."},
    ][:count]
    _, parsed = pipeline._parse_multiview_request(SimpleNamespace(extra_args={"multiview": {"views": views}}))
    assert parsed == views


# -- Multiview per-camera caption parity with the reference -------------------


def test_multiview_rig_view_caption_matches_reference_single_camera() -> None:
    from vllm_omni.diffusion.models.cosmos3.multiview_prompts import format_rig_view_captions

    assert format_rig_view_captions(["A car drives."], ["camera_front_wide_120fov"]) == [
        "This multiview driving sequence contains time-aligned recordings from 1 vehicle-mounted camera: "
        "front wide-angle camera (forward-facing, 120° FOV).\n\n"
        "The description below is for the front wide-angle camera mounted on the vehicle. "
        "This camera is facing forward and has a 120° field of view:\n\nA car drives."
    ]


def test_multiview_rig_view_captions_list_request_cameras_in_order() -> None:
    from vllm_omni.diffusion.models.cosmos3.multiview_prompts import format_rig_view_captions

    captions = format_rig_view_captions(
        ["A truck passes.", "Rain falls."], ["camera_rear_right_70fov", "camera_front_tele_30fov"]
    )

    rig = (
        "This multiview driving sequence contains time-aligned recordings from 2 vehicle-mounted cameras: "
        "rear-right camera (rear-right-facing, 70° FOV); front telephoto camera (forward-facing, 30° FOV)."
    )
    assert captions == [
        f"{rig}\n\nThe description below is for the rear-right camera mounted on the vehicle. "
        "This camera is facing rear-right and has a 70° field of view:\n\nA truck passes.",
        f"{rig}\n\nThe description below is for the front telephoto camera mounted on the vehicle. "
        "This camera is facing forward and has a 30° field of view:\n\nRain falls.",
    ]
    with pytest.raises(ValueError, match="must match the cameras"):
        format_rig_view_captions(["only one"], ["camera_rear_right_70fov", "camera_front_tele_30fov"])


def test_multiview_control_emphasis_selects_joint_or_single_hint_directive() -> None:
    from vllm_omni.diffusion.models.cosmos3.multiview_prompts import (
        COSMOS3_AV_JOINT_CONTROL_DIRECTIVE,
        control_emphasis,
    )
    from vllm_omni.diffusion.models.cosmos3.utils import COSMOS3_TRANSFER_CONTROL_DIRECTIVE_TEMPLATE

    assert control_emphasis("wsm", joint=True) == COSMOS3_AV_JOINT_CONTROL_DIRECTIVE
    assert control_emphasis("wsm", joint=False) == COSMOS3_TRANSFER_CONTROL_DIRECTIVE_TEMPLATE.format(hint_names="wsm")


@pytest.mark.parametrize(("truncate", "expected"), [(False, "6.7"), (True, "6.0")])
def test_metadata_duration_truncates_to_whole_seconds_for_per_view_captions(truncate: bool, expected: str) -> None:
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3 import (
        COSMOS3_DURATION_TEMPLATE,
        COSMOS3_RESOLUTION_TEMPLATE,
        Cosmos3OmniDiffusersPipeline,
    )

    prompt = Cosmos3OmniDiffusersPipeline._apply_metadata_templates(
        "A car drives.",
        201,
        30.0,
        480,
        832,
        duration_template=COSMOS3_DURATION_TEMPLATE,
        resolution_template=COSMOS3_RESOLUTION_TEMPLATE,
        truncate_duration=truncate,
    )

    assert prompt == (
        f"A car drives. The video is {expected} seconds long and is of 30 FPS. This video is of 480x832 resolution."
    )


@pytest.mark.parametrize(
    ("transfer", "joint", "expected"),
    [
        (True, True, "joint"),
        (True, False, "multiview"),
        (False, False, "transfer"),
    ],
)
def test_multiview_system_prompt_matches_reference_selection(transfer: bool, joint: bool, expected: str) -> None:
    from vllm_omni.diffusion.models.cosmos3.multiview_prompts import (
        COSMOS3_AV_JOINT_CAMERA_LIDAR_TRANSFER_SYSTEM_PROMPT,
        COSMOS3_AV_MULTIVIEW_TRANSFER_SYSTEM_PROMPT,
    )
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3 import COSMOS3_TRANSFER_SYSTEM_PROMPT
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3_multiview import _multiview_system_prompt

    prompts = {
        "joint": COSMOS3_AV_JOINT_CAMERA_LIDAR_TRANSFER_SYSTEM_PROMPT,
        "multiview": COSMOS3_AV_MULTIVIEW_TRANSFER_SYSTEM_PROMPT,
        "transfer": COSMOS3_TRANSFER_SYSTEM_PROMPT,
    }
    actual = _multiview_system_prompt(transfer=transfer, joint=joint)

    assert actual == prompts[expected]


# -- Explicit per-view negative captions --------------------------------------


@pytest.mark.parametrize(
    ("source", "explicit", "expected"),
    [
        ("extra_args", "Textures crawl.", "Textures crawl."),
        ("prompt", "Textures crawl.", "Textures crawl."),
        ("attribute", "Textures crawl.", "Textures crawl."),
        ("prompt", "", ""),
        ("extra_args", "", ""),
        ("extra_args", None, ""),
    ],
)
@pytest.mark.parametrize("joint", [False, True])
def test_multiview_forward_per_view_negative_captions(
    make_cosmos3_pipeline, source, explicit, expected, joint: bool
) -> None:
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3_multiview import Cosmos3MultiviewPipeline
    from vllm_omni.model_extras.cosmos3 import COSMOS3_MADS_CAMERAS

    pipeline = make_cosmos3_pipeline()
    pipeline.__class__ = Cosmos3MultiviewPipeline
    pipeline.multiview_config = multiview_contract()
    pipeline.multiview_cameras = COSMOS3_MADS_CAMERAS
    pipeline.multiview_cross_view_past_window_seconds = 0.4
    pipeline.multiview_backend = "triton"
    pipeline.transformer._pad_to_patch_size = lambda h, w: (1, 1, 0, 0)
    lidar_control = torch.zeros(1, 128, 10, 1, 3) if joint else None
    pipeline._encode_inputs = lambda **kwargs: (None, torch.zeros(1, 2, 150, 1, 1), lidar_control, None)
    pipeline._prepare_multiview_latents = lambda **kwargs: (
        torch.zeros(1, 2, 150, 1, 1),
        torch.ones(1, 1, 150, 1, 1),
        torch.zeros(1, 2, 150, 1, 1),
    )
    diffuse_calls = []

    def diffuse(**kwargs):
        diffuse_calls.append(kwargs)
        return kwargs["latents"]

    pipeline.diffuse_transfer = diffuse
    pipeline._decode_outputs = lambda final_targets, **kwargs: (
        torch.zeros(1),
        torch.zeros(1, 3, final_targets[1].shape[2], 1, 3) if kwargs["return_lidar"] else None,
    )
    tokenizations = _capture_tokenize_calls(pipeline)
    views = [
        {"camera_key": COSMOS3_MADS_CAMERAS[1], "prompt": "A truck passes.", "control_path": "right.mp4"},
        {"camera_key": COSMOS3_MADS_CAMERAS[0], "prompt": "A car drives.", "control_path": "front.mp4"},
    ]
    extra = {"multiview": {"views": views}, "wsm": {}, "aspect_ratio": "16,9"}
    if joint:
        extra["lidar"] = {"control_path": "lidar.safetensors", "return_output": True}
        pipeline.transformer.lidar_patch_hw = (1, 1)
        pipeline.lidar_decoder = SimpleNamespace(config=pipeline.multiview_config["lidar"])
    prompt = {"prompt": "Driving."}
    sp = make_sampling_params(
        num_frames=297,
        num_inference_steps=1,
        latents=None,
        extra_args=extra,
        guidance_scale=9.0,
        guidance_scale_provided=True,
    )
    if explicit is not None:
        if source == "prompt":
            prompt["per_view_negative_prompt"] = explicit
            extra["per_view_negative_prompt"] = "Must lose to the prompt value."
        elif source == "attribute":
            sp.per_view_negative_prompt = explicit
        else:
            extra["per_view_negative_prompt"] = explicit
    output = pipeline.forward(make_request_batch(prompt, sp))

    # Capture the real formatter's input to the tokenizer, and the separate
    # unconditional segments delivered to CFG, rather than just its options.
    negatives = tokenizations[1::2]
    assert len(negatives) == 2
    formatted = (
        f"{expected} The video is 9.0 seconds long and is of 30 FPS. This video is of 480x832 resolution."
        if expected
        else expected
    )
    assert all(call["text"] == formatted for call in negatives)
    assert all(call["system_prompt"] == tokenizations[0]["system_prompt"] for call in negatives)
    uncond_ids = diffuse_calls[0]["uncond_ids"]
    caption_lengths = diffuse_calls[0]["shared_kwargs"]["_multiview_caption_lengths"]
    assert caption_lengths[uncond_ids.data_ptr()] == (1, 1)
    assert diffuse_calls[0]["open_guidance_interval"] is True
    assert diffuse_calls[0]["guidance_scale"] == 9.0
    assert diffuse_calls[0]["shared_kwargs"]["rig_view_ids"].tolist() == [1, 0]
    layout = diffuse_calls[0]["shared_kwargs"]["multiview_layout"]
    assert layout.cross_view_past_window_seconds == 0.4
    assert sum(item.is_lidar for item in layout.items) == (2 if joint else 0)
    assert ("lidar" in output.output["payload"]) is joint


# -- Multiview output rate -----------------------------------------------------

_T2V_MULTIVIEW_FRAMES = 29


def _t2v_multiview_views(num_views: int = 2) -> list[dict[str, str]]:
    from vllm_omni.model_extras.cosmos3 import COSMOS3_MADS_CAMERAS

    return [{"camera_key": camera, "prompt": "A car drives."} for camera in COSMOS3_MADS_CAMERAS[:num_views]]


def _t2v_multiview_pipeline(make_cosmos3_pipeline, num_views: int = 2):
    """A multiview pipeline whose real forward() runs around stubbed denoise and decode."""
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3_multiview import Cosmos3MultiviewPipeline
    from vllm_omni.model_extras.cosmos3 import COSMOS3_MADS_CAMERAS

    latent_t = num_views * ((_T2V_MULTIVIEW_FRAMES - 1) // 4 + 1)
    pipeline = make_cosmos3_pipeline()
    pipeline.__class__ = Cosmos3MultiviewPipeline
    pipeline.multiview_config = multiview_contract()
    pipeline.multiview_cameras = COSMOS3_MADS_CAMERAS
    pipeline.multiview_cross_view_past_window_seconds = 0.4
    pipeline.multiview_backend = "triton"
    pipeline.transformer._pad_to_patch_size = lambda h, w: (1, 1, 0, 0)
    pipeline._prepare_multiview_latents = lambda **kwargs: (
        torch.zeros(1, 2, latent_t, 1, 1),
        torch.ones(1, 1, latent_t, 1, 1),
        torch.zeros(1, 2, latent_t, 1, 1),
    )
    pipeline.diffuse_transfer = lambda **kwargs: kwargs["latents"]
    pipeline._decode_outputs = lambda *args, **kwargs: (
        torch.zeros(1, 3, num_views * _T2V_MULTIVIEW_FRAMES, 4, 4),
        None,
    )
    _capture_tokenize_calls(pipeline)
    return pipeline


def _format_multiview_output(output: Any, sampling_params: Any) -> Any:
    """Apply the registered postprocess and the shared output formatter, as the engine does."""
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3_multiview import get_cosmos3_multiview_post_process_func
    from vllm_omni.diffusion.output_formatter import format_diffusion_outputs, normalize_diffusion_postprocess_output
    from vllm_omni.diffusion.request import OmniDiffusionRequest
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    postprocess = get_cosmos3_multiview_post_process_func(SimpleNamespace(model_config={"guardrails": False}))
    processed = postprocess(output.output, output_type="np", sampling_params=sampling_params)
    (result,) = format_diffusion_outputs(
        request=OmniDiffusionRequest(
            prompt="Driving.",
            request_id="multiview-fps",
            sampling_params=OmniDiffusionSamplingParams(num_inference_steps=1),
        ),
        od_config=SimpleNamespace(model_class_name="Cosmos3MultiviewPipeline"),
        diffusion_output=output,
        output_data=processed,
        postprocess_output=normalize_diffusion_postprocess_output(processed),
    )
    return result


@pytest.mark.parametrize(
    ("rate_args", "expected_fps"),
    [
        ({}, 30.0),
        ({"resolved_frame_rate": 12}, 12.0),
        ({"frame_rate": 12}, 12.0),
        ({"fps": 12}, 12.0),
    ],
)
def test_multiview_output_reports_generated_rate_as_video_fps(
    make_cosmos3_pipeline, rate_args: dict[str, Any], expected_fps: float
) -> None:
    """Serving reads only the canonical video FPS; the multiview group keeps its copy.

    Neither expected rate is the generic 24 FPS serving fallback.
    """
    from vllm_omni.entrypoints.openai.serving_video import OmniOpenAIServingVideo

    pipeline = _t2v_multiview_pipeline(make_cosmos3_pipeline)
    sp = make_sampling_params(
        num_frames=_T2V_MULTIVIEW_FRAMES,
        num_inference_steps=1,
        latents=None,
        extra_args={"multiview": {"views": _t2v_multiview_views()}, **rate_args},
    )

    result = _format_multiview_output(pipeline.forward(make_request_batch({"prompt": "Driving."}, sp)), sp)

    assert result.multimodal_output["metadata"]["video"] == {"fps": expected_fps}
    assert result.multimodal_output["metadata"]["multiview"]["fps"] == expected_fps
    assert OmniOpenAIServingVideo._resolve_fps(result) == expected_fps


@pytest.mark.parametrize(
    ("multiview_args", "vision_views", "expected"),
    [
        ({}, (0, 1), [0, 1, 8, 9]),
        ({"condition_video_as_image": True}, (0, 1), [0, 8]),
        ({"condition_frame_indexes_vision": "2,0,2"}, (0, 1), [0, 2, 8, 10]),
        ({}, (1,), list(range(8, 16))),
    ],
    ids=["default_video_prefix", "video_as_image", "explicit_local_indexes", "view_completion"],
)
def test_multiview_condition_indexes_expand_per_view_local_frames(
    make_cosmos3_pipeline, multiview_args: dict[str, Any], vision_views: tuple[int, ...], expected: list[int]
) -> None:
    """Per-view-local latent indexes select the same frames in every camera's camera-major block."""
    pipeline = _t2v_multiview_pipeline(make_cosmos3_pipeline)
    prepare_latents = pipeline._prepare_multiview_latents
    captured: dict[str, Any] = {}

    def capture(**kwargs):
        captured.update(kwargs)
        return prepare_latents(**kwargs)

    pipeline._prepare_multiview_latents = capture
    pipeline._encode_inputs = lambda *args, **kwargs: (
        torch.zeros(1, 2, 16, 1, 1),
        torch.zeros(1, 2, 16, 1, 1),
        None,
        None,
    )
    views = [
        {**view, "control_path": f"control{index}.mp4"}
        | ({"vision_path": f"vision{index}.mp4"} if index in vision_views else {})
        for index, view in enumerate(_t2v_multiview_views())
    ]
    sp = make_sampling_params(
        num_frames=_T2V_MULTIVIEW_FRAMES,
        num_inference_steps=1,
        latents=None,
        extra_args={"multiview": {"views": views, **multiview_args}, "wsm": {}, "aspect_ratio": "16,9"},
    )

    pipeline.forward(make_request_batch({"prompt": "Driving."}, sp))

    assert captured["num_views"] == 2
    assert captured["condition_indexes"] == expected


@pytest.mark.parametrize("above_ceiling", [False, True], ids=["negative", "above_ceiling"])
def test_multiview_forward_rejects_out_of_range_max_sequence_length(make_cosmos3_pipeline, above_ceiling: bool) -> None:
    """A negative length would otherwise slice tokens off the end of every caption."""
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3_multiview import COSMOS3_MULTIVIEW_MAX_SEQUENCE_LENGTH

    length = COSMOS3_MULTIVIEW_MAX_SEQUENCE_LENGTH + 1 if above_ceiling else -5
    pipeline = _t2v_multiview_pipeline(make_cosmos3_pipeline)
    sp = make_sampling_params(
        num_frames=_T2V_MULTIVIEW_FRAMES,
        num_inference_steps=1,
        latents=None,
        extra_args={"multiview": {"views": _t2v_multiview_views()}, "max_sequence_length": length},
    )

    with pytest.raises(ValueError, match=rf"max_sequence_length must be positive.*requested={length},"):
        pipeline.forward(make_request_batch({"prompt": "Driving."}, sp))


@pytest.mark.parametrize(
    ("field", "message"),
    [
        ("audio_latents", "audio_latents was supplied, but this request does not generate sound"),
        ("action_latents", "action_latents was supplied, but this request does not generate actions"),
    ],
)
def test_multiview_forward_rejects_noise_for_streams_it_does_not_generate(
    make_cosmos3_pipeline, field: str, message: str
) -> None:
    """Multiview generates only cameras; sound or action noise is rejected, not dropped."""
    pipeline = _t2v_multiview_pipeline(make_cosmos3_pipeline)
    sp = make_sampling_params(
        num_frames=_T2V_MULTIVIEW_FRAMES,
        num_inference_steps=1,
        latents=None,
        extra_args={"multiview": {"views": _t2v_multiview_views()}},
        **{field: torch.zeros(1, 3, 5)},
    )

    with pytest.raises(ValueError, match=message):
        pipeline.forward(make_request_batch({"prompt": "Driving."}, sp))


def _generate_multiview_mp4(
    make_cosmos3_pipeline,
    monkeypatch: pytest.MonkeyPatch,
    encoded_fps: list[float],
    *,
    fps: float | None,
    rate_args: dict[str, Any],
) -> Any:
    """Serve one T2V request whose engine runs the real forward() on serving's sampling params."""
    import asyncio

    from vllm_omni.entrypoints.openai import serving_video
    from vllm_omni.entrypoints.openai.protocol.videos import VideoGenerationRequest
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    pipeline = _t2v_multiview_pipeline(make_cosmos3_pipeline)

    class MultiviewEngine:
        stage_configs = [SimpleNamespace(stage_type="diffusion", final_output=True, final_output_type="video")]
        default_sampling_params_list = [OmniDiffusionSamplingParams()]

        @staticmethod
        def get_diffusion_od_config():
            return SimpleNamespace(model_class_name="Cosmos3MultiviewPipeline")

        async def generate(self, prompt, request_id, sampling_params_list):
            (sampling_params,) = sampling_params_list
            output = pipeline.forward(make_request_batch(prompt, sampling_params))
            yield _format_multiview_output(output, sampling_params)

    def encode(video, *, fps, **kwargs):
        encoded_fps.append(fps)
        return b"mp4"

    monkeypatch.setattr(serving_video, "_encode_video_bytes", encode)
    handler = serving_video.OmniOpenAIServingVideo.for_diffusion(MultiviewEngine(), model_name="multiview")
    request = VideoGenerationRequest(
        prompt="Driving.",
        num_frames=_T2V_MULTIVIEW_FRAMES,
        num_inference_steps=1,
        fps=fps,
        extra_params={"multiview": {"views": _t2v_multiview_views()}, **rate_args},
    )
    try:
        return asyncio.run(handler.generate_video_bytes(request, "multiview-fps"))
    finally:
        handler.shutdown()


@pytest.mark.parametrize(
    ("fps", "rate_args", "expected_fps"),
    [
        (None, {}, 30.0),
        (None, {"resolved_frame_rate": 12}, 12.0),
        (12, {"resolved_frame_rate": 12}, 12.0),
    ],
)
def test_multiview_serving_encodes_generated_rate(
    make_cosmos3_pipeline,
    monkeypatch: pytest.MonkeyPatch,
    fps: float | None,
    rate_args: dict[str, Any],
    expected_fps: float,
) -> None:
    """The MP4 and job metadata follow the generated camera rate, with or without a top-level FPS."""
    encoded_fps: list[float] = []

    result = _generate_multiview_mp4(make_cosmos3_pipeline, monkeypatch, encoded_fps, fps=fps, rate_args=rate_args)

    total_frames = len(_t2v_multiview_views()) * _T2V_MULTIVIEW_FRAMES
    assert encoded_fps == [expected_fps]
    assert result.video_metadata["fps"] == expected_fps
    assert result.video_metadata["num_frames"] == total_frames
    assert result.video_metadata["duration_s"] == pytest.approx(total_frames / expected_fps)


def test_multiview_serving_rejects_top_level_fps_conflicting_with_extras(
    make_cosmos3_pipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Serving would encode at the top-level 24 FPS while the pipeline generated at 12."""
    encoded_fps: list[float] = []

    with pytest.raises(ValueError, match=r"frame rates disagree: extra_args\.resolved_frame_rate=12"):
        _generate_multiview_mp4(
            make_cosmos3_pipeline, monkeypatch, encoded_fps, fps=24, rate_args={"resolved_frame_rate": 12}
        )

    assert encoded_fps == []


@pytest.mark.parametrize(
    ("extra", "sampling", "expected"),
    [
        # Aliases agree after numeric parsing, including JSON strings.
        ({"fps": 30, "frame_rate": "30", "resolved_frame_rate": 30.0}, {}, None),
        ({"resolved_frame_rate": 12}, {"fps": 12, "frame_rate": 12.0, "resolved_frame_rate": 12.0}, None),
        ({}, {"fps": 24, "frame_rate": 24.0}, None),
        # Any disagreement, within one location or across both.
        ({"fps": 24, "resolved_frame_rate": 30}, {}, (ValueError, "frame rates disagree")),
        ({"resolved_frame_rate": 30}, {"fps": 24, "frame_rate": 24.0}, (ValueError, "frame rates disagree")),
        ({}, {"fps": 24, "frame_rate": 30}, (ValueError, "frame rates disagree")),
        # Every supplied alias is validated, not only the one the pipeline reads.
        ({"fps": "fast", "resolved_frame_rate": 30}, {}, (TypeError, r"extra_args\.fps must be a number")),
        ({"frame_rate": True}, {}, (TypeError, r"extra_args\.frame_rate must be a number, not a boolean")),
        ({}, {"fps": float("nan")}, (ValueError, r"sampling_params\.fps must be finite and positive")),
    ],
)
def test_multiview_admission_requires_one_frame_rate(
    extra: dict[str, Any], sampling: dict[str, Any], expected: tuple[type[Exception], str] | None
) -> None:
    from vllm_omni.model_extras.cosmos3 import validate_multiview_request

    request = {"multiview": {"views": _t2v_multiview_views()}, **extra}
    if expected is None:
        validate_multiview_request(request, sampling_frame_rates=sampling)
        return
    error, match = expected
    with pytest.raises(error, match=match):
        validate_multiview_request(request, sampling_frame_rates=sampling)


@pytest.mark.parametrize("negative", [[], {}, 42, True])
def test_multiview_admission_rejects_non_string_per_view_negative_prompt(negative) -> None:
    from vllm_omni.model_extras.cosmos3 import validate_multiview_request

    with pytest.raises(ValueError, match="per_view_negative_prompt must be a string"):
        validate_multiview_request({**_joint_multiview_extra(), "per_view_negative_prompt": negative})


@pytest.mark.parametrize("field", ["negative_prompt", "negative_metadata_mode"])
@pytest.mark.parametrize("value", ["", "same"])
def test_multiview_admission_rejects_shared_negative_fields(field: str, value: str) -> None:
    from vllm_omni.model_extras.cosmos3 import COSMOS3_MULTIVIEW_EXTRA_BODY_PARAMS, validate_multiview_request

    # Declared, so request normalization forwards them to this rejection.
    assert field in COSMOS3_MULTIVIEW_EXTRA_BODY_PARAMS
    with pytest.raises(ValueError, match=rf"does not support extra_args\.{field}; set per_view_negative_prompt"):
        validate_multiview_request({**_joint_multiview_extra(), field: value})


@pytest.mark.parametrize(
    ("source", "field"),
    [
        ("prompt", "negative_prompt"),
        ("prompt", "negative_metadata_mode"),
        ("attribute", "negative_prompt"),
        ("attribute", "negative_metadata_mode"),
    ],
)
def test_multiview_forward_rejects_shared_negative_fields(make_cosmos3_pipeline, source: str, field: str) -> None:
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3_multiview import Cosmos3MultiviewPipeline
    from vllm_omni.model_extras.cosmos3 import COSMOS3_MADS_CAMERAS

    pipeline = make_cosmos3_pipeline()
    pipeline.__class__ = Cosmos3MultiviewPipeline
    pipeline.multiview_config = multiview_contract()
    pipeline.multiview_cameras = COSMOS3_MADS_CAMERAS
    views = [{"camera_key": COSMOS3_MADS_CAMERAS[0], "prompt": "A car drives.", "control_path": "front.mp4"}]
    sp = make_sampling_params(num_frames=93, extra_args={"multiview": {"views": views}, "wsm": {}})
    prompt: dict[str, Any] = {"prompt": "Driving."}
    if source == "prompt":
        prompt[field] = "Legacy negative."
    else:
        setattr(sp, field, "Legacy negative.")
    location = "prompt" if source == "prompt" else "sampling_params"

    with pytest.raises(ValueError, match=rf"does not support {location}\.{field}"):
        pipeline.forward(make_request_batch(prompt, sp))


# -- Multiview LiDAR prefix conditioning ---------------------------------------


def _joint_multiview_extra(**lidar) -> dict[str, Any]:
    return {
        "multiview": {
            "views": [
                {"camera_key": "camera_front_wide_120fov", "control_path": "front.mp4", "prompt": "A car drives."}
            ]
        },
        "wsm": True,
        "lidar": {"control_path": "hdmap.safetensors", **lidar},
    }


def test_multiview_admission_accepts_lidar_condition_prefix() -> None:
    from vllm_omni.model_extras.cosmos3 import validate_multiview_request

    for lidar in (
        {"condition_path": "measured.safetensors"},
        {"condition_path": "measured.safetensors", "num_conditional_sweeps": 3, "return_output": True},
    ):
        validate_multiview_request(_joint_multiview_extra(**lidar))


@pytest.mark.parametrize(
    ("lidar", "match"),
    [
        ({"condition_path": "measured.pt"}, "condition_path must be a .safetensors file"),
        ({"num_conditional_sweeps": 1}, "requires lidar.condition_path"),
        ({"condition_path": "measured.safetensors", "num_conditional_sweeps": 0}, "positive integer"),
        ({"condition_path": "measured.safetensors", "num_conditional_sweeps": True}, "positive integer"),
        ({"condition_path": "measured.safetensors", "num_conditional_sweeps": 1.0}, "positive integer"),
        ({"condition_frames": 1}, r"Unsupported Cosmos3 lidar fields: \['condition_frames'\]"),
    ],
)
def test_multiview_admission_rejects_invalid_lidar_condition(lidar: dict[str, Any], match: str) -> None:
    from vllm_omni.model_extras.cosmos3 import validate_multiview_request

    with pytest.raises(ValueError, match=match):
        validate_multiview_request(_joint_multiview_extra(**lidar))


def _multiview_pipeline_with_packed_camera_and_lidar():
    from vllm_omni.diffusion.models.cosmos3.multiview_packing import pack_state
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3_multiview import Cosmos3MultiviewPipeline

    pipeline = object.__new__(Cosmos3MultiviewPipeline)
    camera = torch.full((1, 2, 3, 1, 2), 5.0)
    lidar = torch.full((1, 4, 3, 1, 1), 7.0)
    velocity_mask = torch.tensor([0.0, 1.0, 1.0]).reshape(1, 1, 3, 1, 1)  # camera frame 0 conditioned
    shared_kwargs = {
        "packed_shapes": (tuple(camera.shape[1:]), tuple(lidar.shape[1:])),
        "lidar_condition_frames": 2,
        "lidar_condition_latents": torch.full((1, 4, 2, 1, 1), -1.0),
    }
    return pipeline, pack_state([camera, lidar]), velocity_mask, shared_kwargs


def test_multiview_lidar_condition_prefix_masks_velocity_and_restores_sample() -> None:
    from vllm_omni.diffusion.models.cosmos3.multiview_packing import unpack_state

    pipeline, packed, velocity_mask, shared_kwargs = _multiview_pipeline_with_packed_camera_and_lidar()

    noise = pipeline._mask_transfer_noise(packed.clone(), velocity_mask, shared_kwargs)
    camera, lidar = unpack_state(noise, shared_kwargs["packed_shapes"])
    assert camera[:, :, 0].eq(0).all() and camera[:, :, 1:].eq(5).all()
    assert lidar[:, :, :2].eq(0).all() and lidar[:, :, 2:].eq(7).all()

    condition = torch.full((1, 2, 3, 1, 2), 9.0)
    latents = pipeline._apply_transfer_condition(packed.clone(), velocity_mask, condition, shared_kwargs)
    camera, lidar = unpack_state(latents, shared_kwargs["packed_shapes"])
    assert camera[:, :, 0].eq(9).all() and camera[:, :, 1:].eq(5).all()
    assert lidar[:, :, :2].eq(-1).all() and lidar[:, :, 2:].eq(7).all()

    # Without a LiDAR prefix the LiDAR stream is untouched.
    shared_kwargs["lidar_condition_frames"] = 0
    noise = pipeline._mask_transfer_noise(packed.clone(), velocity_mask, shared_kwargs)
    assert unpack_state(noise, shared_kwargs["packed_shapes"])[1].eq(7).all()


def test_multiview_encode_lidar_condition_bounds_and_shape(tmp_path) -> None:
    from safetensors.torch import save_file

    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3_multiview import Cosmos3MultiviewPipeline

    path = tmp_path / "measured.safetensors"
    frames = torch.zeros(3, 4, 128, 1800)
    frames[0] = 10.0
    save_file({"frames": frames}, str(path))
    encoded: list[tuple[int, ...]] = []

    class FakeEncoder:
        config = {"streaming_chunk_frames": 20}

        def __call__(self, sweeps: torch.Tensor) -> torch.Tensor:
            encoded.append(tuple(sweeps.shape))
            return torch.ones(1, 128, sweeps.shape[1], 8, 113)

    pipeline = object.__new__(Cosmos3MultiviewPipeline)
    pipeline.lidar_encoder = FakeEncoder()
    pipeline.device = torch.device("cpu")
    pipeline.dtype = torch.bfloat16
    target = (1, 128, 5, 8, 113)

    latents = pipeline._encode_lidar_condition({"condition_path": str(path)}, 5, target)
    assert tuple(latents.shape) == (1, 128, 1, 8, 113)  # reference default: one measured sweep
    assert latents.dtype == torch.float32  # part of the float32 denoising state
    latents = pipeline._encode_lidar_condition({"condition_path": str(path), "num_conditional_sweeps": 3}, 5, target)
    assert tuple(latents.shape) == (1, 128, 3, 8, 113)
    # Zero-padded to the chunk boundary, capped at the request's 5 sweeps.
    assert encoded == [(3, 5, 128, 1800), (3, 5, 128, 1800)]

    with pytest.raises(ValueError, match="must leave at least one"):
        pipeline._encode_lidar_condition({"condition_path": str(path), "num_conditional_sweeps": 5}, 5, target)
    with pytest.raises(ValueError, match="requires 5 sweeps, but contains 4"):
        pipeline._encode_lidar_condition({"condition_path": str(path), "num_conditional_sweeps": 5}, 6, target)


def test_multiview_denoising_state_is_float32_with_bf16_model() -> None:
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3_multiview import Cosmos3MultiviewPipeline

    pipeline = object.__new__(Cosmos3MultiviewPipeline)
    pipeline.device = torch.device("cpu")
    pipeline.dtype = torch.bfloat16
    pipeline.transformer = SimpleNamespace(latent_channel_size=2)
    pipeline.vae_scale_factor_temporal = 4
    pipeline.vae_scale_factor_spatial = 8
    # Two cameras with two latent frames each; latent frame 0 of each camera is conditioned.
    encoded = torch.full((1, 2, 4, 2, 2), 0.3, dtype=torch.bfloat16)
    # 1 + 2**-12 rounds to 1 in BF16; injected reference noise must survive unrounded.
    injected = torch.full((1, 2, 4, 2, 2), 1.0 + 2**-12)
    prepare = dict(
        vision_latents=encoded,
        condition_indexes=[0, 2],
        num_views=2,
        num_frames=5,
        height=16,
        width=16,
        generator=torch.Generator().manual_seed(0),
    )

    latents, velocity_mask, condition = pipeline._prepare_multiview_latents(injected_latents=injected, **prepare)
    assert latents.dtype == velocity_mask.dtype == condition.dtype == torch.float32
    assert velocity_mask.flatten().tolist() == [0.0, 1.0, 0.0, 1.0]
    assert latents[:, :, [0, 2]].eq(encoded[:, :, [0, 2]].float()).all()
    assert latents[:, :, [1, 3]].eq(1.0 + 2**-12).all()
    sampled, _, _ = pipeline._prepare_multiview_latents(injected_latents=None, **prepare)
    assert sampled.dtype == torch.float32

    # The transformer's BF16 velocity is masked in place by the float32 mask.
    pipeline, packed, velocity_mask, shared_kwargs = _multiview_pipeline_with_packed_camera_and_lidar()
    noise = pipeline._mask_transfer_noise(packed.to(torch.bfloat16), velocity_mask, shared_kwargs)
    assert noise.dtype == torch.bfloat16


def test_diffuse_transfer_runs_model_dtype_transformer_on_float32_state(make_cosmos3_pipeline) -> None:
    pipeline = make_cosmos3_pipeline()
    pipeline.dtype = torch.bfloat16
    transformer_input_dtypes: list[torch.dtype] = []
    stub_forward = pipeline.transformer.forward

    def recording_forward(*, hidden_states: torch.Tensor, **kwargs: Any):
        transformer_input_dtypes.append(hidden_states.dtype)
        return stub_forward(hidden_states=hidden_states, **kwargs)

    pipeline.transformer.forward = recording_forward
    # 1 + 2**-12 rounds to 1 in BF16; the float32 sampler state must keep it.
    latents = torch.full((1, 2, 1, 1, 1), 1.0 + 2**-12)
    velocity_mask = torch.ones(1, 1, 1, 1, 1)

    result = pipeline.diffuse_transfer(
        latents=latents,
        timesteps=torch.tensor([7]),
        cond_ids=_ids(2),
        cond_mask=_mask(),
        uncond_ids=_ids(1),
        uncond_mask=_mask(),
        guidance_scale=1.0,
        control_guidance=1.0,
        control_guidance_interval=None,
        control_latents=[torch.zeros_like(latents)],
        shared_kwargs={"video_shape": (1, 1, 1), "fps": 24.0, "noisy_frame_mask": velocity_mask},
        velocity_mask=velocity_mask,
        condition_latents=torch.zeros_like(latents),
    )

    assert transformer_input_dtypes == [torch.bfloat16]
    assert result.dtype == torch.float32
    # The stub velocity is its cond token plus the control bonus: 2 + 100.
    assert torch.equal(result, latents + 102.0)


def _chunked_lidar_encoder(chunk: int, context: int):
    """The real streaming loop of Cosmos3LidarEncoder.forward around a toy frame-causal block.

    Each output frame is the mean of every input frame the block can see (the
    kept cache plus the causal part of its chunk), so latents change whenever
    the retained history does.
    """
    from vllm_omni.diffusion.models.cosmos3.lidar_vae import Cosmos3LidarEncoder

    class CausalMean:
        def forward_stream(self, pixels, coords, cache):
            history = pixels if cache is None else torch.cat([cache["x"][0], pixels], dim=2)
            total, new = history.shape[2], pixels.shape[2]
            running = history.mean(dim=(1, 3, 4), keepdim=True).cumsum(2)
            running = running / torch.arange(1, total + 1).view(1, 1, total, 1, 1)
            return running[:, :, total - new :].expand(-1, 6, -1, -1, -1), {"x": (history, history)}

    encoder = object.__new__(Cosmos3LidarEncoder)
    nn.Module.__init__(encoder)
    encoder.config = multiview_lidar_contract(chunk, context)
    encoder.encoder = CausalMean()
    encoder.quant_conv = nn.Identity()
    encoder.coords = torch.zeros(1)
    encoder.latent_mean = torch.zeros(1, 3, 1, 1, 1)
    encoder.latent_std = torch.ones(1, 3, 1, 1, 1)
    return encoder


@pytest.mark.parametrize("count", [3, 4, 5, 9, 10])
def test_multiview_lidar_condition_matches_reference_full_clip_encoding(tmp_path, count: int) -> None:
    """The reference encodes the prefix inside an empty full-length target clip."""
    from safetensors.torch import save_file

    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3_multiview import Cosmos3MultiviewPipeline

    num_sweeps, chunk, context = 11, 4, 5  # the 20/21 streaming geometry, scaled down
    generator = torch.Generator().manual_seed(0)
    measured = torch.rand(3, count, 128, 1800, generator=generator)
    measured[0] *= 50.0
    path = tmp_path / "measured.safetensors"
    save_file({"frames": measured}, str(path))
    encoder = _chunked_lidar_encoder(chunk, context)
    pipeline = object.__new__(Cosmos3MultiviewPipeline)
    nn.Module.__init__(pipeline)
    pipeline.lidar_encoder = encoder
    pipeline.device = torch.device("cpu")
    pipeline.dtype = torch.float32

    actual = pipeline._encode_lidar_condition(
        {"condition_path": str(path), "num_conditional_sweeps": count}, num_sweeps, (1, 3, num_sweeps, 1, 1)
    )

    full_target = torch.zeros(3, num_sweeps, 128, 1800)
    full_target[:, :count] = measured
    torch.testing.assert_close(actual, encoder(full_target)[:, :, :count], rtol=0, atol=0)
    if count > chunk and count % chunk:
        # Encoding the bare prefix keeps a different history for its trailing partial chunk.
        assert not torch.equal(encoder(measured)[:, :, :count], actual)


# -- Multiview LiDAR condition uploads -----------------------------------------


def _uploaded_joint_manifest(**lidar) -> dict[str, Any]:
    return {
        "multiview": {
            "views": [{"camera_key": "camera_front_wide_120fov", "control_reference_index": 0, "prompt": "A car."}]
        },
        "wsm": True,
        "lidar": {"control_reference_index": 1, **lidar},
    }


def test_multiview_uploads_resolve_lidar_condition_reference() -> None:
    from vllm_omni.model_extras.cosmos3 import (
        has_multiview_upload_indexes,
        multiview_lidar_upload_indexes,
        resolve_multiview_uploads,
    )

    extra = _uploaded_joint_manifest(condition_reference_index=2, num_conditional_sweeps=3, return_output=True)
    assert multiview_lidar_upload_indexes(extra) == {1, 2}
    assert has_multiview_upload_indexes({"lidar": {"condition_reference_index": 0}})

    resolved = resolve_multiview_uploads(extra, ["front.mp4", "hdmap.safetensors", "measured.safetensors"])

    assert resolved["lidar"] == {
        "control_path": "hdmap.safetensors",
        "condition_path": "measured.safetensors",
        "num_conditional_sweeps": 3,
        "return_output": True,
    }
    assert resolved["multiview"]["views"][0]["control_path"] == "front.mp4"
    assert "condition_reference_index" in extra["lidar"]  # the caller's manifest is not mutated


@pytest.mark.parametrize(
    ("lidar", "paths", "match"),
    [
        ({"condition_reference_index": 1}, 2, "referenced more than once"),
        ({"condition_reference_index": 2, "condition_path": "x.safetensors"}, 3, "cannot be combined"),
        ({"condition_reference_index": 5}, 3, "condition_reference_index must be an integer index"),
        ({"condition_reference_index": "2"}, 3, "condition_reference_index must be an integer index"),
        ({"condition_reference_index": 2}, 3 + 1, "must be referenced exactly once"),
    ],
)
def test_multiview_uploads_reject_invalid_lidar_condition_reference(lidar, paths: int, match: str) -> None:
    from vllm_omni.model_extras.cosmos3 import multiview_lidar_upload_indexes, resolve_multiview_uploads

    extra = _uploaded_joint_manifest(**lidar)
    multiview_lidar_upload_indexes(extra)  # malformed indexes never raise here
    upload_paths = ["front.mp4", "hdmap.safetensors", "measured.safetensors", "extra.safetensors"][:paths]

    with pytest.raises(ValueError, match=match):
        resolve_multiview_uploads(extra, upload_paths)


def test_admit_multiview_uploads_persists_checks_lidar_and_resolves(tmp_path) -> None:
    import asyncio

    from safetensors.torch import save_file

    from vllm_omni.model_extras.cosmos3 import admit_multiview_uploads

    lidar_path = tmp_path / "hdmap.safetensors"
    save_file({"frames": torch.zeros(3, 2, 128, 1800)}, str(lidar_path))
    paths = {0: str(tmp_path / "front.mp4"), 1: str(lidar_path)}
    calls: list[tuple[int, bool]] = []

    async def persist(index: int, numeric_lidar: bool) -> str:
        calls.append((index, numeric_lidar))
        return paths[index]

    resolved = asyncio.run(
        admit_multiview_uploads(
            _uploaded_joint_manifest(return_output=True), negative_prompt=None, num_uploads=2, persist=persist
        )
    )

    assert calls == [(0, False), (1, True)]
    assert resolved["multiview"]["views"][0]["control_path"] == paths[0]
    assert resolved["lidar"] == {"control_path": paths[1], "return_output": True}


@pytest.mark.parametrize(("fps", "accepted"), [(None, True), (12, True), (24, False)])
def test_admit_multiview_request_checks_request_frame_rate(fps: float | None, accepted: bool) -> None:
    """Admission covers manifests without uploads and the video API's top-level fps."""
    import asyncio

    from vllm_omni.model_extras.cosmos3 import admit_multiview_uploads

    async def persist(index: int, numeric_lidar: bool) -> str:
        raise AssertionError("nothing to persist")

    extra = {"multiview": {"views": _t2v_multiview_views()}, "resolved_frame_rate": 12}
    admit = admit_multiview_uploads(
        extra, negative_prompt=None, num_uploads=0, persist=persist, sampling_frame_rates={"fps": fps}
    )

    if accepted:
        assert asyncio.run(admit)["multiview"]["views"] == _t2v_multiview_views()
    else:
        with pytest.raises(ValueError, match=r"disagree: extra_args\.resolved_frame_rate=12, sampling_params\.fps=24"):
            asyncio.run(admit)


@pytest.mark.parametrize(
    ("view_path", "lidar_path", "allowed", "match"),
    [
        ("media/front.mp4", "media/lidar.safetensors", True, None),
        ("media/front.mp4", None, False, r"require the server's --allowed-local-media-path"),
        ("outside.mp4", None, True, "outside --allowed-local-media-path"),
        ("media/../outside.mp4", None, True, "outside --allowed-local-media-path"),
        ("media-sibling/front.mp4", None, True, "outside --allowed-local-media-path"),
        ("media/escape.mp4", None, True, "outside --allowed-local-media-path"),
        ("media/front.mp4", "outside.safetensors", True, "outside --allowed-local-media-path"),
    ],
    ids=["inside", "no_allowlist", "outside", "dot_dot", "prefix_sibling", "symlink", "lidar_outside"],
)
def test_admit_multiview_contains_client_named_paths(
    tmp_path, view_path: str, lidar_path: str | None, allowed: bool, match: str | None
) -> None:
    import asyncio

    from vllm_omni.model_extras.cosmos3 import admit_multiview_uploads

    media = tmp_path / "media"
    media.mkdir()
    (media / "escape.mp4").symlink_to(tmp_path / "outside.mp4")

    async def persist(index: int, numeric_lidar: bool) -> str:
        raise AssertionError("nothing to persist")

    view = {
        "camera_key": "camera_front_wide_120fov",
        "prompt": "A car drives.",
        "control_path": str(tmp_path / view_path),
    }
    extra: dict[str, Any] = {"multiview": {"views": [view]}, "wsm": {}}
    if lidar_path is not None:
        extra["lidar"] = {"control_path": str(tmp_path / lidar_path)}
    admit = admit_multiview_uploads(
        extra,
        negative_prompt=None,
        num_uploads=0,
        persist=persist,
        allowed_local_media_path=str(media) if allowed else "",
    )

    if match is None:
        assert asyncio.run(admit)["multiview"]["views"] == [view]
    else:
        with pytest.raises(ValueError, match=match):
            asyncio.run(admit)


def test_admit_multiview_uploads_rejects_before_and_after_persisting(tmp_path) -> None:
    import asyncio

    from vllm_omni.model_extras.cosmos3 import admit_multiview_uploads

    persisted: list[int] = []

    async def persist(index: int, numeric_lidar: bool) -> str:
        persisted.append(index)
        path = tmp_path / f"upload{index}{'.safetensors' if numeric_lidar else '.mp4'}"
        path.write_bytes(b"not a safetensors header")
        return str(path)

    with pytest.raises(ValueError, match="does not support request.negative_prompt"):
        asyncio.run(
            admit_multiview_uploads(
                _uploaded_joint_manifest(), negative_prompt="Blurry.", num_uploads=2, persist=persist
            )
        )
    assert persisted == []  # rejected before any upload is written

    with pytest.raises(ValueError, match="Invalid LiDAR safetensors input"):
        asyncio.run(
            admit_multiview_uploads(_uploaded_joint_manifest(), negative_prompt=None, num_uploads=2, persist=persist)
        )
    assert persisted == [0, 1]  # the caller still owns every persisted file


@pytest.mark.parametrize("fail", [False, True])
def test_diffuse_transfer_releases_unipc_history_on_completion_or_failure(make_cosmos3_pipeline, fail) -> None:
    from vllm_omni.diffusion.models.schedulers.scheduling_flow_unipc_multistep import FlowUniPCMultistepScheduler

    pipeline = make_cosmos3_pipeline()
    pipeline.scheduler = FlowUniPCMultistepScheduler()
    pipeline.scheduler.set_timesteps(3, device="cpu")
    latents = torch.zeros(1, 2, 1, 1, 1)
    original_predict = pipeline.predict_noise
    calls = 0

    def predict(**kwargs):
        nonlocal calls
        calls += 1
        if fail and calls == 2:
            assert pipeline.scheduler.last_sample is not None
            raise RuntimeError("prediction failed")
        return original_predict(**kwargs)

    pipeline.predict_noise = predict
    kwargs = dict(
        latents=latents,
        timesteps=pipeline.scheduler.timesteps,
        cond_ids=_ids(2),
        cond_mask=_mask(),
        uncond_ids=_ids(1),
        uncond_mask=_mask(),
        guidance_scale=1.0,
        control_guidance=1.0,
        control_guidance_interval=None,
        control_latents=[],
        shared_kwargs={},
        velocity_mask=torch.ones(1, 1, 1, 1, 1),
        condition_latents=torch.zeros_like(latents),
    )
    if fail:
        with pytest.raises(RuntimeError, match="prediction failed"):
            pipeline.diffuse_transfer(**kwargs)
    else:
        result = pipeline.diffuse_transfer(**kwargs)
        assert torch.isfinite(result).all()

    assert pipeline.scheduler.model_outputs == [None] * pipeline.scheduler.config.solver_order
    assert pipeline.scheduler.timestep_list == [None] * pipeline.scheduler.config.solver_order
    assert pipeline.scheduler.last_sample is None
    assert pipeline._cosmos3_branch_caches is None
    # A completed or abandoned solve can start again with the same scheduler.
    pipeline.scheduler.set_timesteps(3, device="cpu")
    actual = pipeline.scheduler.step(torch.ones_like(latents), pipeline.scheduler.timesteps[0], latents).prev_sample
    fresh = FlowUniPCMultistepScheduler()
    fresh.set_timesteps(3, device="cpu")
    expected = fresh.step(torch.ones_like(latents), fresh.timesteps[0], latents).prev_sample
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("open_interval", [False, True])
@pytest.mark.parametrize("guidance,control_guidance", [(3.0, 1.0), (1.0, 3.0), (3.0, 3.0)])
def test_diffuse_transfer_interval_bounds_and_cfg_normalization(
    make_cosmos3_pipeline, open_interval, guidance, control_guidance
) -> None:
    pipeline = make_cosmos3_pipeline()
    latents = torch.zeros(1, 2, 1, 1, 1)
    cfg_calls = []

    def predict_cfg(**kwargs):
        cfg_calls.append(kwargs["cfg_normalize"])
        return torch.zeros_like(latents)

    pipeline.predict_noise_with_multi_branch_cfg = predict_cfg
    pipeline.diffuse_transfer(
        latents=latents,
        timesteps=torch.tensor([9, 7, 3]),
        cond_ids=_ids(2),
        cond_mask=_mask(),
        uncond_ids=_ids(1),
        uncond_mask=_mask(),
        guidance_scale=guidance,
        control_guidance=control_guidance,
        control_guidance_interval=(3, 9),
        guidance_interval=(3, 9),
        control_latents=[],
        shared_kwargs={},
        velocity_mask=torch.ones(1, 1, 1, 1, 1),
        condition_latents=torch.zeros_like(latents),
        normalize_cfg=True,
        open_guidance_interval=open_interval,
    )
    assert cfg_calls == [True] * (1 if open_interval else 3)


@pytest.mark.parametrize(
    ("pp_size", "cache_backend", "should_raise"),
    [
        (2, "sea_cache", True),
        (2, "tea_cache", True),
        (2, "cache_dit", True),
        (2, "none", False),
        (2, None, False),
        (1, "sea_cache", False),
    ],
)
def test_pipeline_parallel_rejects_cache_backends(pp_size, cache_backend, should_raise) -> None:
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3 import _validate_cosmos3_pp_cache_backend

    od_config = SimpleNamespace(
        cache_backend=cache_backend,
        parallel_config=SimpleNamespace(pipeline_parallel_size=pp_size),
    )
    if should_raise:
        with pytest.raises(ValueError, match="pipeline parallelism"):
            _validate_cosmos3_pp_cache_backend(od_config)
    else:
        _validate_cosmos3_pp_cache_backend(od_config)


@pytest.mark.parametrize("cache_backend", ["cache_dit", "tea_cache", "mag_cache", "step_cache", "Sea_Cache", ""])
def test_multiview_rejects_cache_backends_other_than_seacache(cache_backend) -> None:
    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3_multiview import _validate_multiview_cache_backend

    with pytest.raises(ValueError, match=f"cache_backend='{cache_backend}'"):
        _validate_multiview_cache_backend(OmniDiffusionConfig(cache_backend=cache_backend))


@pytest.mark.parametrize("cache_backend", ["sea_cache", "none", None])
def test_multiview_accepts_seacache_and_no_cache(cache_backend) -> None:
    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3_multiview import _validate_multiview_cache_backend

    _validate_multiview_cache_backend(OmniDiffusionConfig(cache_backend=cache_backend))


@pytest.mark.parametrize(("cache_backend", "loads"), [("cache_dit", False), ("sea_cache", True)])
def test_multiview_pipeline_validates_cache_backend_before_loading(monkeypatch, cache_backend, loads) -> None:
    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.models.cosmos3 import pipeline_cosmos3_multiview as multiview

    class LoadedError(Exception):
        pass

    def load(self, *, od_config, prefix=""):
        raise LoadedError

    monkeypatch.setattr(multiview, "_validated_multiview_deployment_config", lambda config: {})
    monkeypatch.setattr(multiview, "validate_multiview_parallel_config", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        multiview.Cosmos3MultiviewPipeline, "_resolve_attention_backend", staticmethod(lambda: "triton")
    )
    monkeypatch.setattr(multiview.Cosmos3OmniDiffusersPipeline, "__init__", load)

    with pytest.raises(LoadedError if loads else ValueError):
        multiview.Cosmos3MultiviewPipeline(od_config=OmniDiffusionConfig(cache_backend=cache_backend))


@pytest.fixture
def make_tiny_multiview_transformer(monkeypatch: pytest.MonkeyPatch):
    """Build identical two-layer fp32 multiview transformers with random weights, runnable on CPU."""
    from vllm.model_executor import parameter
    from vllm.model_executor.layers import linear

    from tests.diffusion.models.cosmos3.test_cosmos3_transformer import (
        _tiny_cosmos3_config,
        _tiny_multiview_deployment,
    )
    from vllm_omni.diffusion.attention import selector
    from vllm_omni.diffusion.attention.backends.registry import DiffusionAttentionBackendEnum
    from vllm_omni.diffusion.data import OmniDiffusionConfig, TransformerConfig
    from vllm_omni.diffusion.models.cosmos3 import transformer_cosmos3
    from vllm_omni.diffusion.models.cosmos3.transformer_cosmos3_multiview import Cosmos3MultiviewVFMTransformer
    from vllm_omni.platforms import current_omni_platform

    for module in (linear, parameter):
        monkeypatch.setattr(module, "get_tensor_model_parallel_rank", lambda: 0)
        monkeypatch.setattr(module, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(transformer_cosmos3, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(transformer_cosmos3, "_get_ulysses_state", lambda: (1, 0, None))
    monkeypatch.setattr(
        current_omni_platform,
        "resolve_diffusion_attn_backend",
        lambda **kwargs: DiffusionAttentionBackendEnum.TORCH_SDPA.get_path(),
    )
    selector._cached_get_backend_cls.cache_clear()
    config = _tiny_cosmos3_config(
        num_hidden_layers=2,
        latent_patch_size=2,
        backbone_type="cosmos3_multiview",
        multiview=_tiny_multiview_deployment(),
    )

    def make() -> nn.Module:
        torch.manual_seed(0)
        model = Cosmos3MultiviewVFMTransformer(
            OmniDiffusionConfig(model=None, tf_model_config=TransformerConfig.from_dict(config), dtype=torch.float32)
        ).eval()
        with torch.no_grad():
            for param in model.parameters():
                param.normal_(0, 0.5)
        return model

    yield make
    selector._cached_get_backend_cls.cache_clear()


@pytest.mark.usefixtures("sequential_cfg_parallel")
@torch.no_grad()
def test_multiview_transfer_loop_runs_seacache_backend_per_cfg_branch(
    make_cosmos3_pipeline, make_tiny_multiview_transformer
) -> None:
    from vllm_omni.diffusion.cache.seacache import SeaCacheBackend, SeaCacheRootHook
    from vllm_omni.diffusion.data import DiffusionCacheConfig
    from vllm_omni.diffusion.models.cosmos3.multiview_flex_attention import MaskItem, MultiviewLayout
    from vllm_omni.diffusion.models.cosmos3.multiview_packing import pack_state
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3_multiview import Cosmos3MultiviewPipeline

    num_steps = 6
    torch.manual_seed(1)
    camera, lidar = torch.randn(1, 2, 4, 4, 4), torch.randn(1, 4, 2, 1, 4)
    control, lidar_control = torch.randn_like(camera), torch.randn_like(lidar)
    cond_ids, uncond_ids = torch.tensor([[1, 2, 3, 4, 5]]), torch.tensor([[6, 7, 8]])
    velocity_mask = torch.ones(1, 1, 4, 1, 1)
    layout = MultiviewLayout(
        items=(
            MaskItem((4, 2, 2), 2, is_control=True, seconds_per_frame=0.2),
            MaskItem((4, 2, 2), 2, seconds_per_frame=0.2),
            MaskItem((2, 1, 4), 1, view_offset=2, is_control=True, is_lidar=True, seconds_per_frame=0.1),
            MaskItem((2, 1, 4), 1, view_offset=2, is_lidar=True, seconds_per_frame=0.1),
        ),
        cross_view_past_window_seconds=0.4,
        max_und_tokens=64,
    )

    def make_pipeline() -> tuple[Cosmos3MultiviewPipeline, list[int]]:
        pipeline = make_cosmos3_pipeline()
        pipeline.__class__ = Cosmos3MultiviewPipeline
        pipeline.transformer = make_tiny_multiview_transformer()
        pipeline.scheduler.timesteps = torch.linspace(900.0, 100.0, num_steps)
        pipeline.scheduler.sigmas = pipeline.scheduler.timesteps / 1000
        gen_calls: list[int] = []
        pipeline.transformer.gen_layers[0].register_forward_hook(
            lambda module, args, output: gen_calls.append(pipeline.current_step_index)
        )
        return pipeline, gen_calls

    def denoise(pipeline: Cosmos3MultiviewPipeline) -> torch.Tensor:
        return pipeline.diffuse_transfer(
            latents=pack_state([camera.clone(), lidar.clone()]),
            timesteps=pipeline.scheduler.timesteps,
            cond_ids=cond_ids,
            cond_mask=None,
            uncond_ids=uncond_ids,
            uncond_mask=None,
            guidance_scale=3.0,
            control_guidance=1.0,
            control_guidance_interval=None,
            control_latents=[control],
            shared_kwargs={
                "_multiview_caption_lengths": {cond_ids.data_ptr(): (2, 3), uncond_ids.data_ptr(): (1, 2)},
                "noisy_frame_mask": velocity_mask,
                "packed_shapes": (tuple(camera.shape[1:]), tuple(lidar.shape[1:])),
                "lidar_control_latents": lidar_control,
                "multiview_layout": layout,
                "rig_view_ids": torch.tensor([0, 1]),
                "lidar_condition_frames": 0,
                "lidar_condition_latents": None,
            },
            velocity_mask=velocity_mask,
            condition_latents=torch.zeros_like(camera),
            open_guidance_interval=True,
            text_cfg_below_one=True,
        )

    def enable(pipeline: Cosmos3MultiviewPipeline, threshold: float) -> tuple[SeaCacheBackend, SeaCacheRootHook]:
        backend = SeaCacheBackend(DiffusionCacheConfig(sea_threshold=threshold, sea_max_consecutive_cached=2))
        backend.enable(pipeline)
        hook = pipeline.transformer._hook_registry.get_hook(SeaCacheRootHook._HOOK_NAME)
        assert isinstance(hook, SeaCacheRootHook)
        assert pipeline._cache_context_factory == hook.cache_context
        assert pipeline._cache_begin_step == hook.begin_step
        return backend, hook

    uncached_pipeline, uncached_calls = make_pipeline()
    uncached = denoise(uncached_pipeline)
    assert uncached_calls == [step for step in range(num_steps) for _ in range(2)]
    assert torch.isfinite(uncached).all()

    miss_pipeline, miss_calls = make_pipeline()
    miss_backend, miss_hook = enable(miss_pipeline, threshold=0.0)
    miss_backend.refresh(miss_pipeline, num_steps)
    assert torch.equal(denoise(miss_pipeline), uncached)
    assert (miss_hook.full_count, miss_hook.skip_count) == (2 * num_steps, 0)
    assert miss_calls == uncached_calls

    pipeline, gen_calls = make_pipeline()
    backend, hook = enable(pipeline, threshold=1e9)
    backend.refresh(pipeline, num_steps)
    begin_step, enter_context = pipeline._cache_begin_step, pipeline._cache_context_factory
    begun: list[tuple[int, tuple[str, ...]]] = []
    decisions: list[tuple[int, str, bool]] = []

    def record_begin(branches: tuple[str, ...]) -> None:
        begun.append((pipeline.current_step_index, branches))
        begin_step(branches)

    @contextmanager
    def record_context(name: str):
        skipped = hook.skip_count
        with enter_context(name):
            yield
        decisions.append((pipeline.current_step_index, name, hook.skip_count > skipped))

    pipeline._cache_begin_step = record_begin
    pipeline._cache_context_factory = record_context
    cached = denoise(pipeline)

    assert begun == [(step, ("cond", "uncond")) for step in range(num_steps)]
    assert [(step, name) for step, name, _ in decisions] == [
        (step, name) for step in range(num_steps) for name in ("cond", "uncond")
    ]
    skipped_steps = {
        name: [step for step, branch, skipped in decisions if branch == name and skipped] for name in ("cond", "uncond")
    }
    assert skipped_steps["cond"] == skipped_steps["uncond"] == [1, 2, 4]
    assert (hook.full_count, hook.skip_count) == (6, 6)
    assert gen_calls == [step for step in (0, 3, 5) for _ in range(2)]
    assert cached.shape == uncached.shape and torch.isfinite(cached).all()
    assert not torch.equal(cached, uncached)

    backend.refresh(pipeline, num_steps)
    assert (hook.full_count, hook.skip_count) == (0, 0)
    assert pipeline._cache_context_factory == hook.cache_context
    assert pipeline._cache_begin_step == hook.begin_step


@pytest.mark.parametrize(
    ("cache_backend", "active"),
    [(None, False), ("none", False), ("None", False), ("", False), ("cache_dit", True), ("sea_cache", True)],
)
def test_cosmos3_cache_backend_active(cache_backend, active) -> None:
    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3 import _cosmos3_cache_backend_active

    assert _cosmos3_cache_backend_active(OmniDiffusionConfig(model=None, cache_backend=cache_backend)) is active
    assert _cosmos3_cache_backend_active(OmniDiffusionConfig(model=None)) is False


def test_pipeline_init_rejects_cache_backend_under_pp_before_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_omni.diffusion.models.cosmos3 import pipeline_cosmos3

    monkeypatch.setattr(
        pipeline_cosmos3.FlowUniPCMultistepScheduler,
        "load_config",
        lambda *args, **kwargs: pytest.fail("component loading must not start for PP + cache backend"),
    )
    od_config = SimpleNamespace(
        model="/nonexistent/model/path",
        cache_backend="sea_cache",
        parallel_config=SimpleNamespace(pipeline_parallel_size=2, cfg_parallel_size=1, ulysses_degree=1),
    )
    with pytest.raises(ValueError, match="cache_backend='sea_cache'"):
        pipeline_cosmos3.Cosmos3OmniDiffusersPipeline(od_config=od_config)


@pytest.mark.parametrize("value", ["false", 0])
def test_pipeline_init_rejects_non_bool_batch_t2i_outputs_before_loading(
    monkeypatch: pytest.MonkeyPatch, value: object
) -> None:
    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.models.cosmos3 import pipeline_cosmos3

    monkeypatch.setattr(
        pipeline_cosmos3.FlowUniPCMultistepScheduler,
        "load_config",
        lambda *args, **kwargs: pytest.fail("component loading must not start for a non-bool batching switch"),
    )
    od_config = OmniDiffusionConfig(model=None, additional_config={"cosmos3_batch_t2i_outputs": value})
    with pytest.raises(TypeError, match="cosmos3_batch_t2i_outputs"):
        pipeline_cosmos3.Cosmos3OmniDiffusersPipeline(od_config=od_config)


def test_cosmos3_cache_extractor_rejects_pipeline_parallel_inputs() -> None:
    from vllm_omni.diffusion.cache.teacache.extractors import extract_cosmos3_context

    with pytest.raises(NotImplementedError, match="pipeline parallelism"):
        extract_cosmos3_context(
            nn.Module(),
            hidden_states=torch.zeros(1),
            timestep=torch.zeros(1),
            text_ids=torch.zeros(1, dtype=torch.long),
            text_mask=torch.ones(1, dtype=torch.long),
            video_shape=(1, 1, 1),
            intermediate_tensors=None,
        )


@pytest.mark.parametrize(
    ("pp_size", "enable_cpu_offload", "should_raise"),
    [
        (2, True, True),
        (2, False, False),
        (1, True, False),
    ],
)
def test_pipeline_parallel_rejects_model_level_cpu_offload(pp_size, enable_cpu_offload, should_raise) -> None:
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3 import _validate_cosmos3_pp_model_offload
    from vllm_omni.diffusion.offloader.config import resolve_offload

    od_config = _make_od_config(sound_gen=False)
    od_config.enable_cpu_offload = enable_cpu_offload
    od_config.parallel_config.pipeline_parallel_size = pp_size
    strategy = resolve_offload(od_config).strategy
    if should_raise:
        with pytest.raises(ValueError, match="model-level CPU offload"):
            _validate_cosmos3_pp_model_offload(od_config, strategy)
    else:
        _validate_cosmos3_pp_model_offload(od_config, strategy)


def test_pipeline_init_rejects_model_cpu_offload_under_pp_before_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_omni.diffusion.models.cosmos3 import pipeline_cosmos3

    monkeypatch.setattr(
        pipeline_cosmos3.FlowUniPCMultistepScheduler,
        "load_config",
        lambda *args, **kwargs: pytest.fail("component loading must not start for PP + model CPU offload"),
    )
    od_config = _make_od_config(sound_gen=False)
    od_config.enable_cpu_offload = True
    od_config.parallel_config.pipeline_parallel_size = 2
    with pytest.raises(ValueError, match="model-level CPU offload"):
        pipeline_cosmos3.Cosmos3OmniDiffusersPipeline(od_config=od_config)


@pytest.mark.parametrize("use_session", [False, True])
@pytest.mark.parametrize("guidance_scale", [1.0, 3.0])
@pytest.mark.parametrize("fail_after_first_step", [False, True])
def test_diffuse_releases_conditioning_after_completion_or_failure(
    make_cosmos3_pipeline, sequential_cfg_parallel, use_session, guidance_scale, fail_after_first_step
) -> None:
    pipeline = make_cosmos3_pipeline()
    pipeline._use_session_state = use_session
    pipeline._memory_manager = SessionStateManager()

    def progress(timesteps):
        yield timesteps[0]
        assert pipeline.transformer.cached_kv is not None
        assert pipeline.transformer.cached_freqs_gen is not None
        if fail_after_first_step:
            raise RuntimeError("failure after conditioning was cached")
        yield timesteps[1]

    pipeline.progress_bar = progress
    kwargs = dict(
        latents=torch.zeros(1, 2, 1, 1, 1),
        timesteps=torch.tensor([7, 3]),
        cond_ids=_ids(2),
        cond_mask=_mask(),
        uncond_ids=_ids(1),
        uncond_mask=_mask(),
        guidance_scale=guidance_scale,
        shared_kwargs={"video_shape": (1, 1, 1), "fps": 24.0},
        session_id="cache-lifetime",
    )
    if fail_after_first_step:
        with pytest.raises(RuntimeError, match="failure after conditioning"):
            pipeline.diffuse(**kwargs)
    else:
        pipeline.diffuse(**kwargs)
        # Each branch constructs conditioning only once, reusing it on step two.
        cold_calls = sum(call["cache_before"] is None for call in pipeline.transformer.calls)
        assert cold_calls == (2 if guidance_scale > 1 else 1)
    assert pipeline.transformer.cached_kv is None
    assert pipeline.transformer.cached_freqs_gen is None
    assert "cache-lifetime" not in pipeline._memory_manager
