# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""CPU tests: each Qwen-Image-2.1 block gets its own layer's KV cache, so regional compile does not recompile."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch._dynamo.testing import CompileCounter

from vllm_omni.diffusion.compile import regionally_compile
from vllm_omni.diffusion.config import set_current_diffusion_config
from vllm_omni.diffusion.data import AttentionConfig, OmniDiffusionConfig
from vllm_omni.diffusion.models.qwen_image_21.qwen_image_21_transformer import (
    QwenImage21KVCache,
    QwenImage21Transformer2DModel,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.fixture(autouse=True)
def _stub_tp_group(monkeypatch):
    """CPU tests construct the transformer without distributed initialization."""
    import vllm.distributed as vd
    import vllm.distributed.parallel_state as ps

    stub = SimpleNamespace(world_size=1, rank_in_group=0)
    monkeypatch.setattr(ps, "get_tp_group", lambda: stub, raising=False)
    monkeypatch.setattr(vd, "get_tp_group", lambda: stub, raising=False)
    monkeypatch.setattr(vd, "get_tensor_model_parallel_world_size", lambda: 1, raising=False)
    monkeypatch.setattr(vd, "get_tensor_model_parallel_rank", lambda: 0, raising=False)


@pytest.fixture(autouse=True)
def _torch_sdpa():
    od_config = OmniDiffusionConfig(diffusion_attention_config=AttentionConfig(default="TORCH_SDPA"))
    with set_current_diffusion_config(od_config):
        yield


def _tiny_transformer(num_layers: int) -> QwenImage21Transformer2DModel:
    torch.manual_seed(0)
    transformer = QwenImage21Transformer2DModel(
        od_config=OmniDiffusionConfig(),
        num_layers=num_layers,
        num_attention_heads=2,
        attention_head_dim=8,
        in_channels=4,
        out_channels=4,
        context_in_dim=8,
        axes_dims_rope=(2, 2, 4),
    )
    transformer.eval()
    with torch.no_grad():
        for parameter in transformer.parameters():
            if parameter.is_floating_point():
                parameter.normal_(mean=0.0, std=0.05)
    return transformer


@torch.no_grad()
def _prefill_and_decode(transformer: QwenImage21Transformer2DModel) -> QwenImage21KVCache:
    generator = torch.Generator().manual_seed(1234)
    inputs = {
        "hidden_states": torch.randn(1, 4, 4, generator=generator),
        "encoder_hidden_states": torch.randn(1, 2, 8, generator=generator),
        "img_shapes": [[(1, 2, 2)]],
        "img_mask": torch.tensor([[False, False, True]]),
        "encoder_hidden_states_mask": None,
        "attention_kwargs": {"attn_path": "auto"},
        "cache_branch": "cond",
        "return_dict": False,
    }
    cache = QwenImage21KVCache({} for _ in range(transformer.num_transformer_blocks))
    for step in range(2):  # step 0 writes the prefix cache, step 1 reads it
        transformer(**inputs, timestep=torch.tensor([float(step + 1)]), kv_cache=cache)
    return cache


def test_each_block_gets_its_own_layer_cache():
    transformer = _tiny_transformer(num_layers=3)
    seen: list[object] = []
    for block in transformer.transformer_blocks:
        block.register_forward_pre_hook(lambda _m, _a, kwargs: seen.append(kwargs["kv_cache"]), with_kwargs=True)

    cache = _prefill_and_decode(transformer)

    assert len(seen) == 6
    assert all(got is cache[index % 3] for index, got in enumerate(seen))
    assert all("key" in layer["cond"] for layer in cache)


@pytest.mark.parametrize("use_prefill", [False, True])
@pytest.mark.parametrize("use_decode", [False, True])
def test_monokernel_plans_each_step_and_preserves_cache_dispatch(use_prefill, use_decode):
    transformer = _tiny_transformer(num_layers=3)
    assert transformer._monokernel is None
    seen = []
    for block in transformer.transformer_blocks:
        block.register_forward_pre_hook(lambda _m, _a, kwargs: seen.append(kwargs["kv_cache"]), with_kwargs=True)

    def prefill(blocks, x, freqs, modulation, cache, branch, metadata, *_):
        assert metadata is not None
        for entry in cache:
            # Two text tokens followed by a 2 x 2 target in _prefill_and_decode.
            entry[branch] = {"key": x.new_zeros(1, 2, 2, 8), "value": x.new_zeros(1, 2, 2, 8)}
        return x

    decode = Mock(side_effect=lambda blocks, x, *args: x)
    executor = Mock()
    executor.plan.side_effect = [prefill if use_prefill else None, decode if use_decode else None]
    transformer._monokernel = executor
    cache = _prefill_and_decode(transformer)

    first, following = executor.plan.call_args_list
    assert first.kwargs["prefill"] and not following.kwargs["prefill"]
    assert first.args[3] == following.args[3] == cache[0]["cond"]["key"].shape[1] == 2
    assert first.args[1].shape[1] == 6 and following.args[1].shape[1] == 4
    assert len(seen) == 3 * (2 - use_prefill - use_decode)
    assert all(got is cache[index % 3] for index, got in enumerate(seen))
    if use_decode:
        decode.assert_called_once()
        assert decode.call_args.args[4] is cache
    else:
        decode.assert_not_called()
    transformer.release_captured_graphs()
    executor.invalidate.assert_called_once_with()


def test_regional_compile_does_not_recompile_per_block():
    """The compiled block graphs do not grow with the number of blocks.

    A block that indexes the full per-layer list reads its int `_layer_index`, which Dynamo guards on: every layer
    then compiles its own graphs and, past the recompile limit, the remaining blocks run eagerly.
    """
    frames = []
    for num_layers in (1, 3):
        torch._dynamo.reset()
        counter = CompileCounter()
        transformer = regionally_compile(_tiny_transformer(num_layers), backend=counter)
        _prefill_and_decode(transformer)
        frames.append(counter.frame_count)
    torch._dynamo.reset()

    assert frames[0] > 0
    assert frames[1] == frames[0]
