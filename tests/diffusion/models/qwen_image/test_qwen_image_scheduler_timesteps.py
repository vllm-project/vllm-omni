# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""CPU tests for OmniPlatform.supports_device_scheduler_timesteps() across Qwen-Image pipelines."""

from types import ModuleType

import numpy as np
import pytest
import torch
from diffusers.schedulers.scheduling_flow_match_euler_discrete import FlowMatchEulerDiscreteScheduler
from torch import nn

from vllm_omni.diffusion.models.qwen_image import (
    cfg_parallel,
    pipeline_qwen_image,
    pipeline_qwen_image_edit,
    pipeline_qwen_image_edit_plus,
    pipeline_qwen_image_layered,
)
from vllm_omni.diffusion.models.qwen_image.pipeline_qwen_image import (
    QwenImageDMD2Pipeline,
    QwenImagePipeline,
    calculate_shift,
)
from vllm_omni.diffusion.models.qwen_image.pipeline_qwen_image_edit import QwenImageEditPipeline
from vllm_omni.diffusion.models.qwen_image.pipeline_qwen_image_edit_plus import QwenImageEditPlusPipeline
from vllm_omni.diffusion.models.qwen_image.pipeline_qwen_image_layered import QwenImageLayeredPipeline
from vllm_omni.diffusion.models.qwen_image_21 import pipeline_qwen_image_21
from vllm_omni.diffusion.models.qwen_image_21.pipeline_qwen_image_21 import QwenImage21Pipeline
from vllm_omni.diffusion.models.schedulers import DMD2EulerScheduler
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.platforms import current_omni_platform
from vllm_omni.platforms.interface import OmniPlatform, UnspecifiedOmniPlatform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

_QWEN_SCHEDULER_CONFIG = {
    "num_train_timesteps": 1000,
    "shift": 1.0,
    "use_dynamic_shifting": True,
    "base_shift": 0.5,
    "max_shift": 0.9,
    "base_image_seq_len": 256,
    "max_image_seq_len": 8192,
    "shift_terminal": 0.02,
}


class _StubTextEncoder:
    dtype: torch.dtype = torch.float32


class _StubTransformer:
    in_channels: int = 64
    guidance_embeds: bool = False


class _CapturedTimestepsError(Exception):
    def __init__(self, timesteps: torch.Tensor) -> None:
        super().__init__("captured timesteps")
        self.timesteps = timesteps


def _install_recording_retrieve_timesteps(
    monkeypatch: pytest.MonkeyPatch,
    module: ModuleType,
) -> list[str | torch.device | None]:
    recorded_devices: list[str | torch.device | None] = []
    orig_retrieve_timesteps = module.retrieve_timesteps

    def _recording_retrieve_timesteps(
        scheduler: FlowMatchEulerDiscreteScheduler,
        num_inference_steps: int | None = None,
        device: str | torch.device | None = None,
        timesteps: list[int] | None = None,
        sigmas: list[float] | np.ndarray | None = None,
        mu: float | None = None,
    ) -> tuple[torch.Tensor, int]:
        recorded_devices.append(device)
        return orig_retrieve_timesteps(
            scheduler,
            num_inference_steps,
            device,
            timesteps=timesteps,
            sigmas=sigmas,
            mu=mu,
        )

    monkeypatch.setattr(module, "retrieve_timesteps", _recording_retrieve_timesteps)
    return recorded_devices


def test_default_platform_supports_device_scheduler_timesteps() -> None:
    assert OmniPlatform.supports_device_scheduler_timesteps() is True
    assert UnspecifiedOmniPlatform.supports_device_scheduler_timesteps() is True


@pytest.mark.parametrize(
    ("module", "pipeline_cls"),
    [
        (pipeline_qwen_image, QwenImagePipeline),
        (pipeline_qwen_image_edit, QwenImageEditPipeline),
        (pipeline_qwen_image_edit_plus, QwenImageEditPlusPipeline),
        (pipeline_qwen_image_21, QwenImage21Pipeline),
    ],
)
@pytest.mark.parametrize("supports_device", [True, False])
def test_prepare_timesteps_device_follows_platform_capability(
    monkeypatch: pytest.MonkeyPatch,
    module: ModuleType,
    pipeline_cls: type[nn.Module],
    supports_device: bool,
) -> None:
    monkeypatch.setattr(
        type(current_omni_platform),
        "supports_device_scheduler_timesteps",
        classmethod(lambda cls: supports_device),
        raising=False,
    )
    recorded_devices = _install_recording_retrieve_timesteps(monkeypatch, module)

    target_device = torch.device("meta")
    pipeline = object.__new__(pipeline_cls)
    nn.Module.__init__(pipeline)
    pipeline.device = target_device
    pipeline.scheduler = FlowMatchEulerDiscreteScheduler(**_QWEN_SCHEDULER_CONFIG)

    timesteps, steps = pipeline.prepare_timesteps(4, sigmas=None, image_seq_len=1024)

    assert steps == 4
    assert len(timesteps) == 4
    if supports_device:
        assert recorded_devices == [target_device]
        assert timesteps.device == target_device
        assert pipeline.scheduler.sigmas.device == target_device
    else:
        assert recorded_devices == [None]
        assert timesteps.device.type == "cpu"
        assert pipeline.scheduler.sigmas.device.type == "cpu"
        assert torch.isfinite(timesteps).all()
        assert torch.isfinite(pipeline.scheduler.sigmas).all()

        reference = FlowMatchEulerDiscreteScheduler(**_QWEN_SCHEDULER_CONFIG)
        mu = calculate_shift(
            1024,
            _QWEN_SCHEDULER_CONFIG["base_image_seq_len"],
            _QWEN_SCHEDULER_CONFIG["max_image_seq_len"],
            _QWEN_SCHEDULER_CONFIG["base_shift"],
            _QWEN_SCHEDULER_CONFIG["max_shift"],
        )
        reference.set_timesteps(sigmas=np.linspace(1.0, 1 / 4, 4), device=None, mu=mu)
        assert torch.equal(timesteps, reference.timesteps)
        assert torch.equal(pipeline.scheduler.sigmas, reference.sigmas)


@pytest.mark.parametrize("supports_device", [True, False])
def test_layered_pipeline_timesteps_device_follows_platform_capability(
    monkeypatch: pytest.MonkeyPatch,
    supports_device: bool,
) -> None:
    monkeypatch.setattr(
        type(current_omni_platform),
        "supports_device_scheduler_timesteps",
        classmethod(lambda cls: supports_device),
        raising=False,
    )
    monkeypatch.setattr(cfg_parallel, "get_classifier_free_guidance_world_size", lambda: 1)
    recorded_devices = _install_recording_retrieve_timesteps(monkeypatch, pipeline_qwen_image_layered)

    target_device = torch.device("meta")
    pipeline = object.__new__(QwenImageLayeredPipeline)
    nn.Module.__init__(pipeline)
    pipeline.device = target_device
    pipeline.scheduler = FlowMatchEulerDiscreteScheduler(**_QWEN_SCHEDULER_CONFIG)
    pipeline.text_encoder = _StubTextEncoder()
    pipeline.transformer = _StubTransformer()
    pipeline.vae_scale_factor = 8
    pipeline.tokenizer_max_length = 1024
    pipeline._attention_kwargs = None

    latents = torch.zeros(1, 8, 64)
    image_latents = torch.zeros(1, 4, 64)

    def _stub_encode_prompt(
        prompt: str | list[str],
        device: torch.device | None = None,
        num_images_per_prompt: int = 1,
        prompt_embeds: torch.Tensor | None = None,
        prompt_embeds_mask: torch.Tensor | None = None,
        max_sequence_length: int = 1024,
        prompt_name: str = "prompt",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del prompt, device, num_images_per_prompt, prompt_embeds, prompt_embeds_mask, max_sequence_length, prompt_name
        return torch.zeros(1, 4, 8), torch.ones(1, 4, dtype=torch.long)

    def _stub_prepare_latents(
        image: torch.Tensor,
        batch_size: int,
        num_channels_latents: int,
        height: int,
        width: int,
        layers: int,
        dtype: torch.dtype,
        device: torch.device,
        generator: torch.Generator | list[torch.Generator] | None,
        init_latents: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del image, batch_size, num_channels_latents, height, width, layers, dtype, device, generator, init_latents
        return latents, image_latents

    def _stub_diffuse(
        p_embeds: torch.Tensor,
        p_mask: torch.Tensor,
        neg_embeds: torch.Tensor | None,
        neg_mask: torch.Tensor | None,
        cur_latents: torch.Tensor,
        img_shapes: list[list[tuple[int, int, int]]],
        txt_seq_lens: list[int] | None,
        negative_txt_seq_lens: list[int] | None,
        timesteps: torch.Tensor,
        do_true_cfg: bool,
        guidance: torch.Tensor | None,
        true_cfg_scale: float,
        image_latents: torch.Tensor | None = None,
        cfg_normalize: bool = True,
        additional_transformer_kwargs: dict[str, object] | None = None,
    ) -> torch.Tensor:
        del (
            p_embeds,
            p_mask,
            neg_embeds,
            neg_mask,
            cur_latents,
            img_shapes,
            txt_seq_lens,
            negative_txt_seq_lens,
            do_true_cfg,
            guidance,
            true_cfg_scale,
            image_latents,
            cfg_normalize,
            additional_transformer_kwargs,
        )
        raise _CapturedTimestepsError(timesteps)

    monkeypatch.setattr(pipeline, "encode_prompt", _stub_encode_prompt)
    monkeypatch.setattr(pipeline, "prepare_latents", _stub_prepare_latents)
    monkeypatch.setattr(pipeline, "diffuse", _stub_diffuse)

    batch = DiffusionRequestBatch(
        requests=[
            OmniDiffusionRequest(
                request_id="layered-scheduler-timesteps",
                prompt={
                    "prompt": "layered test",
                    "additional_information": {
                        "prompt_image": None,
                        "preprocessed_image": torch.zeros(1, 3, 1, 32, 32),
                        "calculated_height": 32,
                        "calculated_width": 32,
                    },
                },
                sampling_params=OmniDiffusionSamplingParams(
                    height=32,
                    width=32,
                    layers=2,
                    num_inference_steps=4,
                    true_cfg_scale=1.0,
                    output_type="latent",
                ),
            )
        ]
    )

    with pytest.raises(_CapturedTimestepsError) as exc_info:
        pipeline.forward(batch)

    timesteps = exc_info.value.timesteps
    assert len(timesteps) == 4
    if supports_device:
        assert recorded_devices == [target_device]
        assert timesteps.device == target_device
        assert pipeline.scheduler.sigmas.device == target_device
    else:
        assert recorded_devices == [None]
        assert timesteps.device.type == "cpu"
        assert pipeline.scheduler.sigmas.device.type == "cpu"
        assert torch.isfinite(timesteps).all()
        assert torch.isfinite(pipeline.scheduler.sigmas).all()

        reference = FlowMatchEulerDiscreteScheduler(**_QWEN_SCHEDULER_CONFIG)
        base_seqlen = 256 * 256 / 16 / 16
        mu = (image_latents.shape[1] / base_seqlen) ** 0.5
        reference.set_timesteps(sigmas=np.linspace(1.0, 0, 5)[:-1], device=None, mu=mu)
        assert torch.equal(timesteps, reference.timesteps)
        assert torch.equal(pipeline.scheduler.sigmas, reference.sigmas)


@pytest.mark.parametrize("supports_device", [True, False])
def test_dmd2_pipeline_preserves_fixed_schedule_and_follows_platform_capability(
    monkeypatch: pytest.MonkeyPatch,
    supports_device: bool,
) -> None:
    monkeypatch.setattr(
        type(current_omni_platform),
        "supports_device_scheduler_timesteps",
        classmethod(lambda cls: supports_device),
        raising=False,
    )
    recorded_devices = _install_recording_retrieve_timesteps(monkeypatch, pipeline_qwen_image)

    dmd2_timesteps = [999, 749, 499, 249]
    target_device = torch.device("meta")
    pipeline = object.__new__(QwenImageDMD2Pipeline)
    nn.Module.__init__(pipeline)
    pipeline.device = target_device
    pipeline.scheduler = DMD2EulerScheduler(
        num_train_timesteps=1000,
        shift=1.0,
        dmd2_timesteps=dmd2_timesteps,
    )

    timesteps, steps = pipeline.prepare_timesteps(len(dmd2_timesteps), sigmas=None, image_seq_len=1024)

    assert steps == len(dmd2_timesteps), f"expected {len(dmd2_timesteps)} steps, got {steps}"
    if supports_device:
        assert recorded_devices == [target_device], f"expected {[target_device]}, got {recorded_devices}"
        assert timesteps.device == target_device, f"expected timesteps on {target_device}, got {timesteps.device}"
        assert pipeline.scheduler.sigmas.device == target_device, (
            f"expected sigmas on {target_device}, got {pipeline.scheduler.sigmas.device}"
        )
    else:
        assert recorded_devices == [None], f"expected [None], got {recorded_devices}"
        assert timesteps.device.type == "cpu", f"expected CPU timesteps, got {timesteps.device}"
        assert pipeline.scheduler.sigmas.device.type == "cpu", (
            f"expected CPU sigmas, got {pipeline.scheduler.sigmas.device}"
        )
        reference = DMD2EulerScheduler(num_train_timesteps=1000, shift=1.0, dmd2_timesteps=dmd2_timesteps)
        reference.set_timesteps(device=None)
        assert torch.equal(timesteps, reference.timesteps), "DMD2 fixed timestep schedule was altered"
        assert torch.equal(pipeline.scheduler.sigmas, reference.sigmas), "DMD2 fixed sigmas were altered"
