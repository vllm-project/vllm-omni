# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from pathlib import Path

import pytest

from vllm_omni.config.stage_config import _apply_platform_overrides, load_deploy_config

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_CONFIG = Path(__file__).resolve().parents[3] / "vllm_omni" / "deploy" / "breeze_tts_2.yaml"


def test_breeze_npu_profile_preserves_speech_pipeline():
    config = _apply_platform_overrides(load_deploy_config(_CONFIG), platform="npu")
    talker, codec = config.stages
    assert config.async_chunk
    assert [talker.stage_id, codec.stage_id] == [0, 1]
    assert talker.enforce_eager and codec.enforce_eager
    assert talker.compilation_config is None
    assert talker.max_num_seqs >= 2
    assert talker.output_connectors["to_stage_1"] == "shm"
    assert codec.input_connectors["from_stage_0"] == "shm"
    assert config.connectors["shm"]["extra"]["decode_cudagraph_batch_sizes"] is None


@pytest.mark.parametrize("platform", ["cuda", "xpu"])
def test_breeze_npu_profile_does_not_change_other_platforms(platform):
    config = _apply_platform_overrides(load_deploy_config(_CONFIG), platform=platform)
    assert not config.stages[0].enforce_eager
    assert config.stages[0].compilation_config["cudagraph_mode"] == "FULL_AND_PIECEWISE"
    assert not config.stages[1].enforce_eager
    assert config.connectors["shm"]["extra"]["decode_cudagraph_batch_sizes"] == [1, 2]
