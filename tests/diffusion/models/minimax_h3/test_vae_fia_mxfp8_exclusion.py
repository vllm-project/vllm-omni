# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Keep FIA from replacing an explicitly selected MXFP8 attention owner."""

import pytest
import torch
from pytest_mock import MockerFixture

from vllm_omni.diffusion.models.minimax_h3 import vae
from vllm_omni.quantization import build_quant_config

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def test_fia_and_mxfp8_conflict_fails_before_checkpoint_loading(mocker: MockerFixture) -> None:
    """Reject two attention owners before any model parameters are allocated."""
    config = build_quant_config({"video_vae": {"method": "mxfp8"}})
    device = mocker.Mock(spec=torch.device, type="npu")
    mocker.patch.object(vae, "resolve_h3_vae_mxfp8", return_value=config.component_configs["video_vae"])
    read_checkpoint = mocker.patch.object(vae, "_load_component_config", side_effect=RuntimeError("checkpoint reached"))

    with pytest.raises(ValueError, match="FIA.*MXFP8|MXFP8.*FIA"):
        vae.MiniMaxH3VideoVAE("unused-model", device=device, quantization_config=config, use_fused_infer_attention=True)

    read_checkpoint.assert_not_called()


def test_default_off_fia_keeps_mxfp8_initialization(mocker: MockerFixture) -> None:
    """Leave the upstream MXFP8 constructor path available with default-off FIA."""
    config = build_quant_config({"video_vae": {"method": "mxfp8"}})
    device = mocker.Mock(spec=torch.device, type="npu")
    resolver = mocker.patch.object(vae, "resolve_h3_vae_mxfp8", return_value=config.component_configs["video_vae"])
    boundary = RuntimeError("checkpoint boundary")
    read_checkpoint = mocker.patch.object(vae, "_load_component_config", side_effect=boundary)

    with pytest.raises(RuntimeError, match="checkpoint boundary") as caught:
        vae.MiniMaxH3VideoVAE("unused-model", device=device, quantization_config=config)

    assert caught.value is boundary
    resolver.assert_called_once_with(config, device)
    read_checkpoint.assert_called_once()
