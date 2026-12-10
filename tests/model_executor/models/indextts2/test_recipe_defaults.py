# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from pathlib import Path

import pytest

from vllm_omni.config.stage_config import _apply_platform_overrides, load_deploy_config

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_indextts25_default_recipe():
    recipe_path = Path(__file__).parents[4] / "vllm_omni" / "deploy" / "indextts2_5.yaml"
    recipe = load_deploy_config(recipe_path)
    stage1 = next(stage for stage in recipe.stages if stage.stage_id == 1)
    assert stage1.engine_extras["hf_overrides"]["s2mel_cfm_batch_size"] == 4

    npu_recipe = _apply_platform_overrides(recipe, platform="npu")
    assert {stage.stage_id: stage.engine_extras["block_size"] for stage in npu_recipe.stages} == {0: 128, 1: 128}
