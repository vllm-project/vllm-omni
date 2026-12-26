# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from copy import deepcopy
from pathlib import Path

import pytest

from tests.helpers.stage_config import get_deploy_config_path
from vllm_omni.config.stage_config import resolve_deploy_yaml

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_a10_profile_preserves_base_deploy_settings(tmp_path):
    base_path = Path(get_deploy_config_path("qwen3_tts.yaml"))
    base = resolve_deploy_yaml(base_path)
    inherited = tmp_path / "inherited.yaml"
    inherited.write_text(f'base_config: "{base_path.as_posix()}"\n', encoding="utf-8")
    profile = resolve_deploy_yaml(get_deploy_config_path("qwen3_tts_a10_low_latency.yaml"))

    expected = deepcopy(resolve_deploy_yaml(inherited))
    expected["connectors"]["connector_of_shared_memory"]["extra"].update(
        code_predictor_kv_cache=True,
        code_predictor_fused=True,
    )

    assert profile == expected
    assert resolve_deploy_yaml(get_deploy_config_path("qwen3_tts.yaml")) == base
