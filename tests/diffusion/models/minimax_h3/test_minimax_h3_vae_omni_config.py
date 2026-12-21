# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3, pipeline_minimax_h3_decoder
from vllm_omni.diffusion.models.minimax_h3 import vae as vae_module

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]

KEY = "minimax_h3_vae_use_omni_ops"


@pytest.mark.parametrize(
    "additional,expected", [(None, False), ({}, False), ({KEY: False}, False), ({KEY: True}, True)]
)
def test_omni_ops_config_preserves_json_boolean(additional, expected, tmp_path):
    config = OmniDiffusionConfig(model=str(tmp_path), additional_config=json.loads(json.dumps(additional)))
    enabled = vae_module.vae_omni_ops_enabled(config.additional_config)
    assert type(enabled) is bool
    assert enabled is expected


@pytest.mark.parametrize("value", [None, 0, 1, "", "false", "true", [], {}])
def test_omni_ops_config_rejects_non_booleans(value):
    with pytest.raises(ValueError, match=KEY + " must be a boolean"):
        vae_module.vae_omni_ops_enabled({KEY: value})


@pytest.mark.parametrize("module", [pipeline_minimax_h3, pipeline_minimax_h3_decoder])
def test_pipeline_rejects_invalid_omni_ops_before_loading(module, mocker):
    device = mocker.patch.object(module, "get_local_device", side_effect=AssertionError("reached device setup"))
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(cfg_parallel_size=1),
        additional_config={KEY: "false"},
        diffusion_attention_schedule=None,
    )
    pipeline = module.MiniMaxH3Pipeline if module is pipeline_minimax_h3 else module.MiniMaxH3DecoderPipeline
    with pytest.raises(ValueError, match=KEY + " must be a boolean"):
        pipeline(od_config=config)
    device.assert_not_called()


@pytest.mark.parametrize(
    "additional,expected", [(None, False), ({}, False), ({KEY: False}, False), ({KEY: True}, True)]
)
def test_decoder_pipeline_passes_omni_ops_bool_to_vae(additional, expected, mocker, tmp_path):
    module = pipeline_minimax_h3_decoder
    mocker.patch.object(module, "get_local_device", return_value=torch.device("cpu"))
    mocker.patch.object(module, "resolve_minimax_h3_decoder_model_path", return_value="unused")
    video = mocker.patch.object(module, "MiniMaxH3VideoVAE", return_value=nn.Identity())
    mocker.patch.object(module, "MiniMaxH3AudioVAE", return_value=nn.Identity())
    mocker.patch.object(module.MiniMaxH3DecoderPipeline, "setup_diffusion_pipeline_profiler")
    config = OmniDiffusionConfig(model=str(tmp_path), additional_config=json.loads(json.dumps(additional)))
    module.MiniMaxH3DecoderPipeline(od_config=config)
    value = video.call_args.kwargs["use_omni_ops"]
    assert type(value) is bool
    assert value is expected


@pytest.mark.parametrize(
    "additional,expected", [(None, False), ({}, False), ({KEY: False}, False), ({KEY: True}, True)]
)
def test_regular_pipeline_passes_omni_ops_bool_to_vae(additional, expected, mocker, tmp_path):
    module = pipeline_minimax_h3
    partition = tmp_path / "FL2VA"
    partition.mkdir()
    (partition / "model_index.json").write_text(
        json.dumps({"_minimax_h3": {"partition": "fl2va", "tasks": ["t2va", "fl2va"]}})
    )
    for name in ("transformer", "video_vae", "audio_vae"):
        (partition / name).mkdir()
    mocker.patch.object(module, "get_local_device", return_value=torch.device("cpu"))
    mocker.patch.object(module, "MiniMaxH3DiTModel", return_value=nn.Identity())
    video = mocker.patch.object(module, "MiniMaxH3VideoVAE", return_value=nn.Identity())
    mocker.patch.object(module, "MiniMaxH3AudioVAE", return_value=nn.Identity())
    mocker.patch.object(module, "_dit_rank_world", return_value=(None, 0, 1))
    mocker.patch.object(module.MiniMaxH3Pipeline, "setup_diffusion_pipeline_profiler")
    config = OmniDiffusionConfig(
        model=str(tmp_path), task_type="fl2va", additional_config=json.loads(json.dumps(additional))
    )
    config.model_loaded.update(text_encoder=False, vae_encoder=False)
    module.MiniMaxH3Pipeline(od_config=config)
    value = video.call_args.kwargs["use_omni_ops"]
    assert type(value) is bool
    assert value is expected
