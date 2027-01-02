# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
from pathlib import Path

import pytest

from vllm_omni.model_executor.models.zonos3.ar_config import Zonos3Architecture
from vllm_omni.transformers_utils.configs.zonos3 import Zonos3Config
from vllm_omni.transformers_utils.parsers.zonos3 import Zonos3ConfigParser

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _release(tmp_path: Path, params: dict, subdir: str = "lm/zonos3_mini") -> Path:
    directory = tmp_path / subdir
    directory.mkdir(parents=True)
    (directory / "params.json").write_text(json.dumps(params))
    return tmp_path


def test_architecture_ignores_release_keys_the_server_does_not_read(release_params):
    extra = {"condition_units": {"loudness": "db"}, "speaker_embedding_codec": "x", "speaker_reference_max_seconds": 5}
    assert Zonos3Architecture.from_params(release_params | extra) == Zonos3Architecture.from_params(release_params)


def test_parser_reads_params_json_from_release_directory(tmp_path, release_params):
    root = _release(tmp_path, release_params)
    config_dict, config = Zonos3ConfigParser().parse(root, trust_remote_code=False)

    assert isinstance(config, Zonos3Config)
    assert config_dict["zonos3_params"] == release_params
    assert config.zonos3_lm_subdir == "lm/zonos3_mini"
    assert config.architectures == ["Zonos3TalkerForConditionalGeneration"]
    assert config.hidden_size == release_params["dim"]
    assert config.num_hidden_layers == release_params["n_layers"]
    assert config.vocab_size == 4098
    assert config.layer_types.count("full_attention") + config.layer_types.count("linear_attention") == 11


def test_parser_honors_subdirectory_override(tmp_path, release_params):
    root = _release(tmp_path, release_params, "lm/other")
    _, config = Zonos3ConfigParser().parse(root, False, hf_overrides={"zonos3_lm_subdir": "lm/other"})
    assert config.zonos3_lm_subdir == "lm/other"


@pytest.mark.parametrize("subdir", ["/etc", "../escape"])
def test_parser_rejects_unsafe_subdirectory(tmp_path, subdir):
    with pytest.raises(ValueError, match="relative release directory"):
        Zonos3ConfigParser().parse(tmp_path, False, hf_overrides={"zonos3_lm_subdir": subdir})


def test_config_rejects_unknown_decoder_and_mismatched_derived_fields(release_params):
    with pytest.raises(ValueError, match="decoder"):
        Zonos3Config(release_params, zonos3_decoder="other")
    with pytest.raises(ValueError, match="hidden_size"):
        Zonos3Config(release_params, hidden_size=1)
