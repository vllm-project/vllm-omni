# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Image failure cleanup and lifecycle benchmark output contracts."""

from unittest.mock import Mock

import pytest
import torch
from torch import nn

from benchmarks.diffusion import minimax_h3_vae_lifecycle
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3, pipeline_minimax_h3_image

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.mark.parametrize("offload", ["lo", "dlo"])
@pytest.mark.parametrize("phase", ["load_to_device", "encode_ids", "offload_to_cpu"])
@pytest.mark.parametrize("bounded", [False, True])
@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_image_text_failure_forces_release_and_preserves_error(monkeypatch, offload, phase, bounded, cleanup_fails):
    pipeline = pipeline_minimax_h3_image.MiniMaxH3ImagePipeline.__new__(
        pipeline_minimax_h3_image.MiniMaxH3ImagePipeline
    )
    nn.Module.__init__(pipeline)
    pipeline.od_config = OmniDiffusionConfig(
        enable_layerwise_offload=offload == "lo", enable_distributed_layerwise_offload=offload == "dlo"
    )
    pipeline._dit_rank = 0
    pipeline.text_encoder_tp_size = 1
    pipeline.tokenizer = Mock()
    pipeline.text_encoder = Mock()
    pipeline.text_encoder.encode_ids.return_value = torch.ones(1, 2)
    original_error = RuntimeError(f"image text {phase} failed")
    getattr(pipeline.text_encoder, phase).side_effect = original_error
    monkeypatch.setattr(
        pipeline_minimax_h3_image, "minimax_h3_image_presentation", Mock(return_value=([1], torch.zeros(1), 1))
    )
    release = Mock(side_effect=RuntimeError("cache cleanup failed") if cleanup_fails else None)
    if bounded:
        pipeline._dlo_component_cache = Mock(release_if_needed=release)
    else:
        monkeypatch.setattr(pipeline_minimax_h3.current_omni_platform, "empty_cache", release)

    with pytest.raises(RuntimeError) as caught:
        pipeline._encode_text("image cleanup regression", [])

    assert caught.value is original_error
    pipeline.text_encoder.offload_to_cpu.assert_called_once_with()
    release.assert_called_once_with(**({"force": True} if bounded else {}))


@pytest.mark.parametrize("dtype", [torch.float32, torch.uint8])
def test_lifecycle_plain_rgb_file_has_uint8_pixels_and_channel_last_layout(tmp_path, dtype):
    values = [0.0, 0.5, 1.0] if dtype == torch.float32 else [0, 128, 255]
    decoded = torch.tensor(values, dtype=dtype).reshape(1, 3, 1, 1, 1).repeat(1, 1, 2, 1, 2).transpose(2, 4)
    path = tmp_path / "video-plain-rgb.pt"

    minimax_h3_vae_lifecycle._save_decoded_rgb(decoded, path)

    saved = torch.load(path, weights_only=True)
    expected = torch.tensor([0, 128, 255], dtype=torch.uint8).reshape(1, 1, 1, 1, 3).expand(1, 2, 1, 2, 3)
    assert saved.dtype == torch.uint8
    assert saved.shape == (1, 2, 1, 2, 3)
    assert saved.is_contiguous()
    assert torch.equal(saved, expected)
