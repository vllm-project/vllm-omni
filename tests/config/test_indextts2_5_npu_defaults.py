# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from pathlib import Path

import pytest

from tests.helpers.stage_config import get_deploy_config_path
from vllm_omni.config.stage_config import _apply_platform_overrides, load_deploy_config

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_indextts25_npu_uses_ascend_kv_block_size_for_each_stage():
    deploy_path = Path(get_deploy_config_path("indextts2_5.yaml"))

    deploy = _apply_platform_overrides(load_deploy_config(deploy_path), platform="npu")

    assert {stage.stage_id: stage.engine_extras["block_size"] for stage in deploy.stages} == {0: 128, 1: 128}
