# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import pytest
import torch

from vllm_omni.diffusion.models.helios.pipeline_helios import (
    HeliosPipeline,
    _append_decoded_video_chunk,
    _resolve_vae_dtype,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def test_resolve_vae_dtype_defaults_and_validates() -> None:
    assert _resolve_vae_dtype(None) is torch.float32
    assert _resolve_vae_dtype({}) is torch.float32
    assert _resolve_vae_dtype({"vae_dtype": "float32"}) is torch.float32
    assert _resolve_vae_dtype({"vae_dtype": "bfloat16"}) is torch.bfloat16

    for invalid in ("bf16", "float16", None, 16):
        with pytest.raises(ValueError, match="Helios vae_dtype must be one of"):
            _resolve_vae_dtype({"vae_dtype": invalid})


def test_append_decoded_video_chunk_handles_owner_and_placeholder_ranks() -> None:
    chunk0 = torch.randn(1, 3, 4, 8, 8)
    chunk1 = torch.randn(1, 3, 4, 8, 8)
    merged = _append_decoded_video_chunk(None, chunk0)
    merged = _append_decoded_video_chunk(merged, chunk1)
    assert merged is not None
    assert merged.shape == (1, 3, 8, 8, 8)
    assert torch.equal(merged[:, :, :4], chunk0)
    assert torch.equal(merged[:, :, 4:], chunk1)

    # Non-owner rank receives 1-D empty placeholders across multiple chunks.
    placeholder0 = torch.empty(0)
    placeholder1 = torch.empty(0)
    non_owner = _append_decoded_video_chunk(None, placeholder0)
    non_owner = _append_decoded_video_chunk(non_owner, placeholder1)
    assert non_owner is not None
    assert non_owner.dim() == 1 and non_owner.numel() == 0

    assert _append_decoded_video_chunk(None, None) is None


def test_post_decode_multi_chunk_handles_non_owner_placeholder() -> None:
    pipeline = object.__new__(HeliosPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.vae = SimpleNamespace(decode=lambda latents, return_dict=False: (torch.empty(0, device=latents.device),))
    setattr(pipeline, "release_step_request", Mock())

    state: Any = SimpleNamespace(
        latents=torch.zeros(1, 4, 2, 4, 4),
        chunk_index=0,
        total_chunks=2,
        request_denoise_completed=False,
        extra={
            "is_first_chunk": True,
            "is_second_chunk": False,
            "keep_first_frame": False,
            "image_latents": None,
            "is_skip_first_chunk": False,
            "total_generated_latent_frames": 0,
            "history_latents": torch.zeros(1, 4, 2, 4, 4),
            "num_latent_frames_per_chunk": 2,
            "vae_dtype": torch.float32,
            "latents_std": torch.ones(1, 4, 1, 1, 1),
            "latents_mean": torch.zeros(1, 4, 1, 1, 1),
            "history_video": None,
            "output_type": "pil",
        },
    )

    out0 = pipeline.post_decode(cast(Any, state))
    assert isinstance(out0.output, torch.Tensor)
    assert out0.output.dim() == 1 and out0.output.numel() == 0

    state.extra["is_first_chunk"] = False
    state.extra["is_second_chunk"] = True
    state.request_denoise_completed = True
    out1 = pipeline.post_decode(cast(Any, state))
    assert isinstance(out1.output, torch.Tensor)
    assert out1.output.dim() == 1 and out1.output.numel() == 0
    assert isinstance(state.extra["history_video"], torch.Tensor)
    assert state.extra["history_video"].dim() == 1 and state.extra["history_video"].numel() == 0
