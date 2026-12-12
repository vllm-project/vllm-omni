# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Full-forward capture, compilation and replay with CPU or real CUDA providers."""

from types import SimpleNamespace

import pytest
import torch

from tests.helpers.attention_strategy import (
    check_strategy_capture_and_reuse,
    configure_strategy_test,
    move_strategy_inputs,
)
from tests.helpers.mark import hardware_marks, hardware_test
from vllm_omni.diffusion.config import set_current_diffusion_config
from vllm_omni.diffusion.forward_context import ForwardContext, override_forward_context

pytestmark = [pytest.mark.diffusion, pytest.mark.core_model]


@pytest.mark.parametrize("model_name", ["cosmos3", "cosmos3_sound"])
@pytest.mark.parametrize(
    ("device", "compiler_backend"),
    [
        pytest.param("cpu", "eager", marks=pytest.mark.cpu),
        pytest.param("cpu", "inductor", marks=pytest.mark.cpu),
        pytest.param("cuda", "inductor", marks=hardware_marks(res={"cuda": "H100"}, num_cards=1)),
    ],
)
@torch.inference_mode()
def test_cosmos3_forward_capture_and_reuse(monkeypatch, model_name, device, compiler_backend):
    from vllm_omni.diffusion.models.cosmos3 import transformer_cosmos3 as cosmos

    common, steps = configure_strategy_test(monkeypatch, device, "cosmos3.gen")
    monkeypatch.setattr(cosmos, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(cosmos, "_get_ulysses_state", lambda: (1, 0, None))
    with set_current_diffusion_config(SimpleNamespace(**common)):
        from tests.diffusion.models.cosmos3.test_cosmos3_transformer import _tiny_cosmos3_config

        model_config = _tiny_cosmos3_config(num_hidden_layers=2)
        if device == "cuda":
            model_config.update(
                hidden_size=256, head_dim=128, intermediate_size=512, rope_scaling={"mrope_section": [24, 20, 20]}
            )
        cfg = SimpleNamespace(**common, tf_model_config=model_config)
        model = cosmos.Cosmos3VFMTransformer(
            cfg,
            **({"sound_gen": True, "sound_dim": 3, "sound_latent_fps": 24.0} if model_name == "cosmos3_sound" else {}),
        )
        inputs = dict(
            hidden_states=torch.randn(1, 2, 1, 16, 16) if device == "cuda" else torch.randn(1, 2, 1, 2, 2),
            timestep=torch.ones(1),
            text_ids=torch.zeros(1, 3, dtype=torch.long),
            text_mask=torch.ones(1, 3, dtype=torch.long),
            video_shape=(1, 16, 16) if device == "cuda" else (1, 2, 2),
        )
    if model_name == "cosmos3_sound":
        inputs["sound_latents"] = torch.randn(1, 3, 4)
    inputs = move_strategy_inputs(inputs, device, common["dtype"])
    model.to(device=device)
    if device == "cuda":
        model.to(dtype=common["dtype"])
        model.post_load_weights()
    model.eval()
    for p in model.parameters():
        p.fill_(1) if p.ndim == 1 else p.normal_(std=0.02)
    tolerances = {"atol": 0.005, "rtol": 0.005} if device == "cuda" else {}
    if model_name == "cosmos3_sound" and device == "cuda":
        # Two BF16 rounding units between eager and Inductor, also reproduced
        # before the host-packing cleanup at the same elements.
        tolerances["rtol"] = 0.016
    graphs, compiled_count = check_strategy_capture_and_reuse(
        model, inputs, device, compiler_backend, steps, tolerances
    )
    # Cosmos3's conditioning tensors must be inputs, not captured module caches.
    model.reset_cache()
    changed = {**inputs, "text_ids": torch.ones_like(inputs["text_ids"])}
    args, prepared = model.prepare_attention_strategy_inputs((), changed)
    expected = model.forward_with_attention_layout(*args, attention_layout=1, **prepared)
    with override_forward_context(ForwardContext(denoise_step_idx=1, total_denoise_steps=len(steps))):
        torch.testing.assert_close(model(**changed), expected, **tolerances)
    assert len(graphs) == compiled_count
    batched = {
        key: value.expand(2, *value.shape[1:]) if isinstance(value, torch.Tensor) else value
        for key, value in changed.items()
    }
    model.reset_cache()
    model.prepare_attention_strategy_inputs((), batched)
    batched["text_mask"] = batched["text_mask"].clone()
    batched["text_mask"][1, -1] = 0
    with pytest.raises(ValueError, match="identical real text lengths"):
        model.prepare_attention_strategy_inputs((), batched)
    torch._dynamo.reset()


@pytest.mark.cpu
def test_multiview_rejects_attention_strategy_at_startup(monkeypatch):
    from tests.diffusion.models.cosmos3.test_cosmos3_transformer import _tiny_cosmos3_config, _tiny_multiview_deployment
    from vllm_omni.diffusion.models.cosmos3 import transformer_cosmos3 as cosmos
    from vllm_omni.diffusion.models.cosmos3.transformer_cosmos3_multiview import Cosmos3MultiviewVFMTransformer

    common, _ = configure_strategy_test(monkeypatch, "cpu", "cosmos3.gen")
    monkeypatch.setattr(cosmos, "get_tensor_model_parallel_world_size", lambda: 1)
    model_config = _tiny_cosmos3_config(num_hidden_layers=2, multiview=_tiny_multiview_deployment())
    config = SimpleNamespace(**common, tf_model_config=model_config)
    with set_current_diffusion_config(config), pytest.raises(ValueError, match="multiview.*does not support"):
        Cosmos3MultiviewVFMTransformer(config)


@pytest.mark.cpu
def test_layout_unaware_pipelines_decline_attention_strategy(monkeypatch):
    from vllm_omni.diffusion.attention.strategy import validate_pipeline_attention_strategy
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3_multiview import Cosmos3MultiviewPipeline
    from vllm_omni.diffusion.models.cosmos3_nano_sim_bimanual.pipeline_cosmos3_nano_sim_bimanual import (
        Cosmos3NanoSimBimanualPipeline,
    )

    common, _ = configure_strategy_test(monkeypatch, "cpu", "cosmos3.gen")
    for pipeline_cls in (Cosmos3MultiviewPipeline, Cosmos3NanoSimBimanualPipeline):
        pipeline = object.__new__(pipeline_cls)
        with pytest.raises(ValueError, match="attention_strategy_components"):
            validate_pipeline_attention_strategy(pipeline, SimpleNamespace(**common))
        validate_pipeline_attention_strategy(pipeline, SimpleNamespace(diffusion_attention_config=None))


@pytest.mark.cpu
def test_cosmos3_pipeline_selects_layout_by_generation_tokens():
    from vllm_omni.diffusion.attention.strategy import ForwardStrategyPlan
    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3 import Cosmos3OmniDiffusersPipeline

    plan = ForwardStrategyPlan(("dense", "mixed"), "step_index", ((10, 0), (None, 1)), small_request=(1000, 0))
    pipeline = object.__new__(Cosmos3OmniDiffusersPipeline)
    pipeline.transformer = SimpleNamespace(_attention_strategy_runner=SimpleNamespace(plan=plan), latent_patch_size=2)
    timesteps = torch.arange(35)

    def layout_at_step(latents):
        pipeline._set_generation_tokens(latents)
        with override_forward_context(ForwardContext()):
            pipeline._set_denoise_step_metadata(20, timesteps, None)
            layout = plan.layout_names[plan.current_layout()]
            pipeline._clear_denoise_step_metadata()
        assert pipeline._generation_tokens is None
        return layout

    large = torch.empty(1, 16, 24, 60, 104)  # 24 * 30 * 52 = 37440 generation tokens
    small = torch.empty(1, 16, 7, 16, 16)  # 7 * 8 * 8 = 448 generation tokens
    assert layout_at_step(small) == "dense"
    assert layout_at_step(large) == "mixed"


@pytest.mark.nvidia_only
@hardware_test(res={"cuda": "H100"}, num_cards=1)
@torch.inference_mode()
def test_nano_mixed60_recipe():
    import json
    from pathlib import Path

    from tests.helpers.block_sparse import make_attention_inputs, selected_attention_reference
    from vllm_omni.diffusion.attention.layer import build_attention
    from vllm_omni.diffusion.attention.strategy import AttentionOperation, ForwardStrategyPlan
    from vllm_omni.diffusion.data import OmniDiffusionConfig

    recipe = Path(__file__).resolve().parents[4] / "recipes/attention/cosmos3-nano-mixed60.json"
    config = OmniDiffusionConfig(model="unused", diffusion_attention_config=json.loads(recipe.read_text()))
    strategy = config.diffusion_attention_config.strategy
    plan = ForwardStrategyPlan.from_strategy(strategy)
    dense, mixed = (plan.layout_for_step(step, 35) for step in (9, 10))
    operations = [
        AttentionOperation(f"gen.{index}", index, "cosmos3.gen", "self", component="transformer") for index in range(36)
    ]
    for operation in operations:
        methods = strategy.assignments(operation)
        assert methods[dense].backend == "FLASH_ATTN"
        assert (getattr(methods[mixed], "name", None) == "block_sparse") == (
            operation.layer not in {1, 2, 22, 31, 32, 33}
        )

    with set_current_diffusion_config(config):
        attention = build_attention(
            operation=operations[0],
            role="cosmos3.gen",
            role_category="self",
            num_heads=4,
            num_kv_heads=2,
            head_size=128,
            causal=False,
            softmax_scale=128**-0.5,
        )
        q, k, v = make_attention_inputs(q_len=513, kv_len=2049)
        executor = attention.for_layout(mixed)
        impl = executor.attention
        assert tuple(impl.block_size) == (256, 128)
        result = executor(q, k, v)
        assert impl.selector.sparsity == 0.6
        selection = impl.selector.select(q, k, impl.scale, 0)
        assert selection.indices.shape[-1] == 8  # 17 KV blocks, 40% retained and rounded up to eight.
        expected = selected_attention_reference(q, k, v, selection, impl.scale, impl.block_size)
        torch.testing.assert_close(result.float(), expected, atol=0.004, rtol=0.02)
