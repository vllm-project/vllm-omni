# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json

import pytest

from vllm_omni.diffusion.data import OmniDiffusionConfig, resolve_model_class_name
from vllm_omni.model_executor.models.sensenova_vision.configuration_sensenova_vision import (
    prepare_sensenova_vision_config,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def test_metadata_only_checkpoint(tmp_path):
    (tmp_path / "config.json").write_text('{"model_name": "SenseNova-Vision-7B-MoT"}')
    assert resolve_model_class_name(str(tmp_path)) == "SenseNovaVisionPipeline"
    config = OmniDiffusionConfig(model=str(tmp_path))
    config.enrich_config()
    assert config.model_class_name == "SenseNovaVisionPipeline"


def test_explicit_metadata_fallback_is_sensenova_only(tmp_path):
    (tmp_path / "config.json").write_text('{"description": "metadata only"}')
    config = OmniDiffusionConfig(model=str(tmp_path), model_class_name="SenseNovaVisionPipeline")
    config.enrich_config()
    assert config.model_class_name == "SenseNovaVisionPipeline"

    other = OmniDiffusionConfig(model=str(tmp_path), model_class_name="BagelPipeline")
    with pytest.raises(FileNotFoundError, match="pipeline index"):
        other.enrich_config()


def test_prepare_ar_config_uses_selected_snapshot(tmp_path, mocker):
    download = mocker.patch(
        "vllm_omni.model_executor.model_loader.weight_utils.download_weights_from_hf_specific",
        return_value=str(tmp_path),
    )
    register = mocker.patch(
        "vllm_omni.diffusion.models.sensenova_vision.tokenization_sensenova_vision.register_vllm_sensenova_vision_tokenizer"
    )
    (tmp_path / "llm_config.json").write_text('{"hidden_size": 64}')
    (tmp_path / "vit_config.json").write_text('{"patch_size": 14}')
    patched = tmp_path / "patched"
    patched.mkdir()
    config = patched / "config.json"
    config.write_text('{"model_type": "bagel"}')

    prepare_sensenova_vision_config("org/model", str(patched), revision="v2")

    assert download.call_args.kwargs["revision"] == "v2"
    assert json.loads(config.read_text()) == {
        "model_type": "bagel",
        "llm_config": {"hidden_size": 64},
        "vit_config": {"patch_size": 14},
    }
    assert (tmp_path / "preprocessor_config.json").is_file()
    register.assert_called_once_with()
