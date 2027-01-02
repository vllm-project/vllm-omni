# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from pathlib import Path

import pytest

from vllm_omni.config.stage_config import _apply_platform_overrides, load_deploy_config, merge_pipeline_deploy
from vllm_omni.model_executor.models.indextts2.pipeline import INDEXTTS25_PIPELINE

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_indextts25_default_recipe():
    recipe_path = Path(__file__).parents[4] / "vllm_omni" / "deploy" / "indextts2_5.yaml"
    recipe = load_deploy_config(recipe_path)
    stage1 = next(stage for stage in recipe.stages if stage.stage_id == 1)
    assert stage1.engine_extras["hf_overrides"]["s2mel_cfm_batch_size"] == 4


def test_indextts25_npu_block_size_reaches_engine_args():
    recipe_path = Path(__file__).parents[4] / "vllm_omni" / "deploy" / "indextts2_5.yaml"
    cuda_recipe = _apply_platform_overrides(load_deploy_config(recipe_path), platform="cuda")
    assert all("block_size" not in stage.engine_extras for stage in cuda_recipe.stages)

    npu_recipe = _apply_platform_overrides(load_deploy_config(recipe_path), platform="npu")
    stages = merge_pipeline_deploy(INDEXTTS25_PIPELINE, npu_recipe)
    assert {stage.stage_id: stage.yaml_engine_args["block_size"] for stage in stages} == {0: 128, 1: 128}
