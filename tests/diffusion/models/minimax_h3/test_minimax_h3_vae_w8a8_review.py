# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tests.diffusion.models.minimax_h3 import test_minimax_h3_vae_w8a8_swiglu as contracts
from tests.diffusion.models.minimax_h3 import test_minimax_h3_vae_w8a8_swiglu_npu as residency
from vllm_omni.diffusion.models.minimax_h3 import vae, vae_w8a8_swiglu

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]
native = contracts.native


@pytest.mark.parametrize("value", ["false", "true", 0, 1, None])
@pytest.mark.parametrize("device_type", ["cpu", "npu"])
def test_invalid_w8a8_option_is_rejected_before_checkpoint(mocker, value, device_type):
    config = mocker.patch.object(vae, "_load_component_config")
    with pytest.raises(ValueError, match="video_vae_w8a8_swiglu.*boolean"):
        vae.MiniMaxH3VideoVAE("unused", device=mocker.Mock(spec=torch.device, type=device_type), use_w8a8_swiglu=value)
    config.assert_not_called()


@pytest.mark.parametrize("options", [{}, {"use_w8a8_swiglu": False}, {"use_w8a8_swiglu": True}])
def test_valid_w8a8_option_reaches_checkpoint(mocker, options):
    config = mocker.patch.object(vae, "_load_component_config", side_effect=RuntimeError("checkpoint probe"))
    with pytest.raises(RuntimeError, match="checkpoint probe"):
        vae.MiniMaxH3VideoVAE("unused", device=mocker.Mock(spec=torch.device, type="npu"), **options)
    config.assert_called_once_with("unused")


@pytest.mark.parametrize("width", [0, 17])
def test_nz_width_is_rejected_before_any_expansion_changes(native, width):
    decoder = contracts._decoder()
    last = contracts._decoder().transformer_blocks[0]
    last.ff.w1 = nn.Linear(32, 2 * width)
    last.ff.w2 = nn.Linear(width, 32)
    decoder.transformer_blocks.append(last)
    originals = [block.ff.w1 for block in decoder.transformer_blocks]
    with pytest.raises(ValueError, match="aligned to 16"):
        vae_w8a8_swiglu.install_video_vae_w8a8_swiglu(decoder)
    assert [block.ff.w1 for block in decoder.transformer_blocks] == originals


def test_minimum_nz_width_can_install(native):
    decoder = contracts._decoder()
    ff = decoder.transformer_blocks[0].ff
    ff.w1 = nn.Linear(32, 32)
    ff.w2 = nn.Linear(16, 32)
    projection = ff.w2
    vae_w8a8_swiglu.install_video_vae_w8a8_swiglu(decoder)
    assert isinstance(ff.w1, vae_w8a8_swiglu._W8A8SwiGLU)
    assert ff.w1.output_features == 16
    assert ff.w2 is projection


@pytest.mark.parametrize("initial_format", [False, True])
def test_residency_test_restores_format_after_failure(native, monkeypatch, mocker, initial_format):
    config = SimpleNamespace(allow_internal_format=initial_format)
    monkeypatch.setattr(
        residency,
        "torch",
        SimpleNamespace(
            ops=torch.ops,
            device=lambda *_: torch.device("cpu"),
            npu=SimpleNamespace(
                config=config,
                current_device=lambda: 0,
                set_option=lambda options: setattr(
                    config, "allow_internal_format", options["ALLOW_INTERNAL_FORMAT"] == "enable"
                ),
            ),
        ),
    )
    torch_npu = SimpleNamespace(
        _C=SimpleNamespace(_npu_getOption=lambda key: b"enable" if config.allow_internal_format else b"disable")
    )
    monkeypatch.setattr(residency, "current_omni_platform", SimpleNamespace(is_npu=lambda: True))
    monkeypatch.setattr(residency, "pytest", SimpleNamespace(importorskip=lambda name: torch_npu))
    mocker.patch.object(residency, "PinnedModuleStager", side_effect=RuntimeError("stager probe"))
    with pytest.raises(RuntimeError, match="stager probe"):
        residency.test_byte_storage_residency_packs_real_nz_and_preserves_output()
    assert config.allow_internal_format is initial_format
