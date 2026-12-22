# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Full-forward capture, compilation and replay with CPU or real CUDA providers."""

import json
from dataclasses import asdict
from pathlib import Path

import pytest
import torch

from vllm_omni.diffusion.attention.strategy import AttentionOperation, ForwardStrategyPlan
from vllm_omni.diffusion.data import AttentionConfig
from vllm_omni.diffusion.forward_context import ForwardContext, override_forward_context

pytestmark = [pytest.mark.diffusion, pytest.mark.core_model, pytest.mark.cpu]


def test_minimax_recipe_schedule_and_dense_refiner():
    config = AttentionConfig(
        **json.loads(
            (Path(__file__).resolve().parents[4] / "recipes/attention/minimax-h3-subblock-strategy.json").read_text()
        )
    )
    strategy = config.strategy
    operations = [
        AttentionOperation(f"{role}.{i}", i, f"minimax_h3.{role}", "self", component="transformer")
        for role, count in (("dit", 50), ("token_refiner", 2))
        for i in range(count)
    ]
    strategy.validate_inventory(operations)
    for total in (4, 20, 21, 35, 50):
        for step in range(total):
            layout = ForwardStrategyPlan.from_strategy(strategy).layout_for_step(step, total)
            for operation in operations:
                selected = strategy.assignments(operation)[layout]
                assert (getattr(selected, "name", None) == "block_sparse") == (
                    step >= 20 and operation.role == "minimax_h3.dit"
                )
                if operation.role == "minimax_h3.token_refiner":
                    assert selected.backend == "FLASH_ATTN"
    restored = AttentionConfig(**asdict(config))
    assert ForwardStrategyPlan.from_strategy(restored.strategy) == ForwardStrategyPlan.from_strategy(strategy)


def test_strategy_attention_disables_reference_kv_compaction(mocker):
    from vllm_omni.diffusion.attention.layer import StrategyAttention
    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import _supports_reference_kv_compaction

    block = torch.nn.Module()
    block.attn = torch.nn.Module()
    block.attn.attention = mocker.Mock(spec=StrategyAttention)
    assert not _supports_reference_kv_compaction(torch.nn.ModuleList([block]))


def test_minimax_exception_clears_strategy_progress():
    from tests.diffusion.models.minimax_h3.test_minimax_h3_step_execution import _make_branch
    from vllm_omni.diffusion.models.minimax_h3.denoise_loop import minimax_h3_denoise_loop

    branch, video, audio = _make_branch(text_len=3, latent_t=2, latent_h=2, latent_w=2, audio_t=3, seed=7)
    context = ForwardContext()

    def interrupted_model(**kwargs):
        assert context.denoise_step_idx == 0 and context.total_denoise_steps == 2
        raise RuntimeError("interrupted")

    with override_forward_context(context), pytest.raises(RuntimeError, match="interrupted"):
        minimax_h3_denoise_loop(
            model=interrupted_model,
            positive=branch,
            initial_video_rows=video,
            initial_audio_rows=audio,
            keyframe_cond_rows=None,
            sigmas_video=[1.0, 0.5, 0.0],
            sigmas_audio=[1.0, 0.5, 0.0],
            device=torch.device("cpu"),
        )
    assert context.denoise_step_idx is None and context.total_denoise_steps is None


def test_taomate_h3_rejects_attention_strategy_at_startup():
    from types import SimpleNamespace

    from vllm_omni.diffusion.attention.strategy import validate_pipeline_attention_strategy
    from vllm_omni.diffusion.models.taomate_h3.pipeline import TaoMateH3Pipeline

    config = AttentionConfig(presets={"dense": "FLASH_ATTN"}, layout={"default": "dense"})
    with pytest.raises(ValueError, match="must declare its attention_strategy_components"):
        validate_pipeline_attention_strategy(TaoMateH3Pipeline, SimpleNamespace(diffusion_attention_config=config))
