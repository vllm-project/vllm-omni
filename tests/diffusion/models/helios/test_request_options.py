# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.models.helios.pipeline_helios import (
    HeliosPipeline,
    _resolve_helios_request_params,
    get_helios_post_process_func,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def test_request_params_prefer_sampling_then_extra_args():
    sampling = SimpleNamespace(
        height=None,
        width=None,
        num_frames=None,
        num_inference_steps=None,
        guidance_scale_provided=False,
        guidance_scale=None,
        output_type=None,
    )
    extra = {
        "height": 401,
        "width": 723,
        "frame_num": 97,
        "num_inference_steps": 7,
        "guidance_scale": 3.5,
        "output_type": "latent",
        "history_sizes": [2, 8, 1],
        "num_latent_frames_per_chunk": 5,
        "keep_first_frame": False,
    }

    resolved = _resolve_helios_request_params(sampling, extra)

    assert resolved == {
        "height": 400,
        "width": 720,
        "num_frames": 97,
        "num_inference_steps": 7,
        "guidance_scale": 3.5,
        "output_type": "latent",
        "history_sizes": [8, 2, 1],
        "num_latent_frames_per_chunk": 5,
        "keep_first_frame": False,
    }

    explicit_sampling = SimpleNamespace(
        height=256,
        width=320,
        num_frames=33,
        num_inference_steps=2,
        guidance_scale_provided=True,
        guidance_scale=1.0,
        output_type="pil",
    )
    resolved_explicit = _resolve_helios_request_params(explicit_sampling, extra)
    assert resolved_explicit["height"] == 256
    assert resolved_explicit["width"] == 320
    assert resolved_explicit["num_frames"] == 33
    assert resolved_explicit["num_inference_steps"] == 2
    assert resolved_explicit["guidance_scale"] == 1.0
    assert resolved_explicit["output_type"] == "pil"


def test_request_params_defaults_are_shared():
    resolved = _resolve_helios_request_params(SimpleNamespace(), {})

    assert resolved == {
        "height": 384,
        "width": 640,
        "num_frames": 132,
        "num_inference_steps": 50,
        "guidance_scale": 5.0,
        "output_type": "np",
        "history_sizes": [16, 2, 1],
        "num_latent_frames_per_chunk": 9,
        "keep_first_frame": True,
    }


def test_post_decode_latent_output_skips_vae_decode():
    class _NoDecodeVAE:
        def decode(self, *args, **kwargs):
            raise AssertionError("latent output must not decode the VAE")

    pipeline = object.__new__(HeliosPipeline)
    pipeline.vae = _NoDecodeVAE()
    pipeline._current_timestep = None
    pipeline.setup_diffusion_pipeline_profiler(enable_diffusion_pipeline_profiler=False)
    latent = torch.arange(1 * 16 * 2 * 2 * 2, dtype=torch.float32).reshape(1, 16, 2, 2, 2)
    state = SimpleNamespace(
        extra={
            "is_first_chunk": True,
            "is_second_chunk": False,
            "is_skip_first_chunk": False,
            "keep_first_frame": False,
            "image_latents": None,
            "total_generated_latent_frames": 0,
            "history_latents": torch.zeros(1, 16, 4, 2, 2),
            "num_latent_frames_per_chunk": 2,
            "output_type": "latent",
            "history_video": None,
        },
        latents=latent,
        chunk_index=0,
        total_chunks=1,
        request_denoise_completed=False,
    )

    output = pipeline.post_decode(state)

    assert torch.equal(output.output, latent)


def test_postprocess_honors_sampling_output_type():
    postprocess = get_helios_post_process_func(None)
    latent = torch.zeros(1, 3, 2, 2, 2)

    assert postprocess(latent, sampling_params=SimpleNamespace(output_type="latent")) is latent


def test_postprocess_preserves_latent_from_extra_args():
    postprocess = get_helios_post_process_func(None)
    latent = torch.randn(1, 16, 2, 4, 4)
    sampling = SimpleNamespace(output_type=None, extra_args={"output_type": "latent"})

    assert postprocess(latent, sampling_params=sampling) is latent


def test_postprocess_prefers_sampling_over_extra_args():
    postprocess = get_helios_post_process_func(None)
    video = torch.zeros(1, 3, 2, 4, 4)
    sampling = SimpleNamespace(output_type="np", extra_args={"output_type": "latent"})

    assert postprocess(video, sampling_params=sampling).shape == (1, 2, 4, 4, 3)
