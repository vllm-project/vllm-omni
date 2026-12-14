# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch
from torch import nn

from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3_decoder as decoder
from vllm_omni.diffusion.models.minimax_h3.vae_int8 import select_h3_video_vae_quant_config
from vllm_omni.quantization.component_config import ComponentQuantizationConfig
from vllm_omni.quantization.int8_config import DiffusionInt8Config

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.mark.parametrize("parent", [{}, {"video_vae": None}], ids=["missing-parent", "null-parent"])
def test_disabled_video_vae_child_route_preserves_native_decoder(tmp_path, mocker, parent):
    config = ComponentQuantizationConfig({**parent, "video_vae.decoder": None})
    od_config = OmniDiffusionConfig(model=str(tmp_path), task_type="fl2va", quantization_config=config)
    mocker.patch.object(decoder, "get_local_device", return_value=torch.device("cpu"))
    create_video = mocker.patch.object(decoder, "MiniMaxH3VideoVAE", return_value=nn.Module())
    mocker.patch.object(decoder, "MiniMaxH3AudioVAE", return_value=nn.Module())
    mocker.patch.object(decoder.MiniMaxH3DecoderPipeline, "setup_diffusion_pipeline_profiler")

    pipeline = decoder.MiniMaxH3DecoderPipeline(od_config=od_config)

    assert pipeline.vae is pipeline.video_vae
    assert create_video.call_args.kwargs["quant_config"] is None
    assert create_video.call_args.kwargs["quantization_config"] is config


def test_active_video_vae_child_route_is_rejected_before_decoder_construction():
    config = ComponentQuantizationConfig({"video_vae.decoder": DiffusionInt8Config()})

    with pytest.raises(ValueError, match="exact video_vae"):
        select_h3_video_vae_quant_config(config)
