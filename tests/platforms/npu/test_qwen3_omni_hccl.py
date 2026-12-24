# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest

from tests.helpers.stage_config import get_deploy_config_path
from vllm_omni.config.stage_config import _apply_platform_overrides, load_deploy_config

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize("profile", ["qwen3_omni_moe.yaml", "qwen3_omni_duplex.yaml"])
@pytest.mark.parametrize("platform", ["npu", "cuda"])
def test_only_npu_thinker_sets_hccl_aiv(profile, platform):
    deploy = _apply_platform_overrides(load_deploy_config(get_deploy_config_path(profile)), platform)
    key = "HCCL_OP_EXPANSION_MODE"
    modes = {stage.stage_id: stage.env[key] for stage in deploy.stages if stage.env and key in stage.env}
    assert modes == ({0: "AIV"} if platform == "npu" else {})
