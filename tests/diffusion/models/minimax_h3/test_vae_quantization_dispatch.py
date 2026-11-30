# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch

from vllm_omni.diffusion.models.minimax_h3 import vae, vae_int8
from vllm_omni.quantization import build_quant_config
from vllm_omni.quantization.component_config import ComponentQuantizationConfig
from vllm_omni.quantization.int8_config import DiffusionInt8Config

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def test_int8_constructor_keeps_mxfp8_validation_out_of_its_route(mocker):
    config = DiffusionInt8Config()
    device = mocker.Mock(spec=torch.device, type="npu")
    mocker.patch.object(vae_int8.current_omni_platform, "is_npu", return_value=True)
    read_config = mocker.patch.object(vae, "_load_component_config", side_effect=FileNotFoundError("native checkpoint"))
    mxfp8 = mocker.spy(vae, "resolve_h3_vae_mxfp8")

    with pytest.raises(FileNotFoundError, match="native checkpoint"):
        vae.MiniMaxH3VideoVAE(
            "unused",
            device=device,
            quantization_config=ComponentQuantizationConfig({"video_vae": config}),
            quant_config=config,
        )

    read_config.assert_called_once_with("unused")
    mxfp8.assert_not_called()


def test_mxfp8_configuration_retains_the_upstream_device_gate():
    config = build_quant_config({"video_vae": {"method": "mxfp8"}})
    int8 = vae_int8.resolve_h3_video_vae_quant_config(config)
    assert int8 is None

    with pytest.raises(ValueError, match="requires an Ascend A5"):
        vae.MiniMaxH3VideoVAE("unused", device=torch.device("cpu"), quantization_config=config, quant_config=int8)
