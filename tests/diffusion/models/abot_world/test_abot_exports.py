# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Tests for ABot-World model module structure and type validation."""

from __future__ import annotations

import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def test_module_exports():
    """Verify the abot_world module exports the expected symbols."""
    from vllm_omni.diffusion.models.abot_world import (
        ABotCameraInteractionHandler,
        ABotWorldCausalPipeline,
        get_abot_world_post_process_func,
        get_abot_world_pre_process_func,
    )

    assert ABotCameraInteractionHandler.modality == "camera"
    assert ABotWorldCausalPipeline is not None
    assert callable(get_abot_world_post_process_func)
    assert callable(get_abot_world_pre_process_func)


def test_transformer_exports():
    """Verify the transformer module exports the expected symbols."""
    from vllm_omni.diffusion.models.abot_world.abot_world_transformer import (
        ABotAttentionCache,
        ABotCausalAttentionBlock,
        ABotCausalCrossAttention,
        ABotCausalSelfAttention,
        ABotSimpleAdapter,
        ABotTransformerCache,
        ABotWorldCausalTransformer3DModel,
        allocate_abot_cache,
    )

    assert ABotWorldCausalTransformer3DModel is not None
    assert ABotCausalSelfAttention is not None
    assert ABotCausalCrossAttention is not None
    assert ABotCausalAttentionBlock is not None
    assert ABotSimpleAdapter is not None
    assert callable(allocate_abot_cache)
    assert ABotTransformerCache is not None
    assert ABotAttentionCache is not None


def test_actions_exports():
    """Verify the actions module exports the expected symbols."""
    from vllm_omni.diffusion.models.abot_world.actions import (
        parse_abot_camera_action_script,
        parse_abot_camera_update,
    )

    assert callable(parse_abot_camera_action_script)
    assert callable(parse_abot_camera_update)


def test_registry_entry():
    """Verify ABotWorld is registered in the diffusion model registry."""
    from vllm_omni.diffusion.registry import (
        _DIFFUSION_MODELS,
        _DIFFUSION_POST_PROCESS_FUNCS,
        _DIFFUSION_PRE_PROCESS_FUNCS,
    )

    assert "ABotWorldCausalPipeline" in _DIFFUSION_MODELS
    mod_folder, mod_relname, cls_name = _DIFFUSION_MODELS["ABotWorldCausalPipeline"]
    assert mod_folder == "abot_world"
    assert mod_relname == "pipeline_abot_world"
    assert cls_name == "ABotWorldCausalPipeline"

    assert "ABotWorldCausalPipeline" in _DIFFUSION_POST_PROCESS_FUNCS
    assert _DIFFUSION_POST_PROCESS_FUNCS["ABotWorldCausalPipeline"] == "get_abot_world_post_process_func"

    assert "ABotWorldCausalPipeline" in _DIFFUSION_PRE_PROCESS_FUNCS
    assert _DIFFUSION_PRE_PROCESS_FUNCS["ABotWorldCausalPipeline"] == "get_abot_world_pre_process_func"
