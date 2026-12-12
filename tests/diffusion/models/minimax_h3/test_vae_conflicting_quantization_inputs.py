# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Reject conflicting explicit Video VAE quantization owners at construction."""

import pytest
import torch
from pytest_mock import MockerFixture

from vllm_omni.diffusion.models.minimax_h3 import vae
from vllm_omni.quantization import build_quant_config
from vllm_omni.quantization.int8_config import DiffusionInt8Config

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def test_conflicting_explicit_quantization_modes_fail_before_checkpoint_read(mocker: MockerFixture) -> None:
    """Do not silently prefer legacy INT8 over an explicit MXFP8 component."""
    container = build_quant_config({"video_vae": {"method": "mxfp8"}})
    device = mocker.Mock(spec=torch.device, type="npu")
    mocker.patch.object(vae.current_omni_platform, "is_npu", return_value=True)
    read_checkpoint = mocker.patch.object(vae, "_load_component_config", side_effect=RuntimeError("checkpoint reached"))

    with pytest.raises(ValueError, match="conflicting Video VAE quantization"):
        vae.MiniMaxH3VideoVAE(
            "unused-model", device=device, quant_config=DiffusionInt8Config(), quantization_config=container
        )

    read_checkpoint.assert_not_called()
