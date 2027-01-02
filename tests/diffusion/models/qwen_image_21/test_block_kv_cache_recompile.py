# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Qwen-Image-2.1 block inputs across prefix prefill and cached decode."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch._dynamo.testing import CompileCounter

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.compile import regionally_compile
from vllm_omni.diffusion.config import set_current_diffusion_config
from vllm_omni.diffusion.data import AttentionConfig, OmniDiffusionConfig
from vllm_omni.diffusion.models.qwen_image_21.qwen_image_21_transformer import (
    QwenImage21KVCache,
    QwenImage21Transformer2DModel,
    _select_modulation_rows,
)

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


@pytest.fixture(autouse=True)
def _stub_tp_group(monkeypatch):
    """Construct the transformer without distributed initialization."""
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


def _tiny_transformer(
    num_layers: int, *, enforce_eager: bool = False, weight_std: float = 0.05
) -> QwenImage21Transformer2DModel:
    torch.manual_seed(0)
    transformer = QwenImage21Transformer2DModel(
        od_config=OmniDiffusionConfig(enforce_eager=enforce_eager, enable_cuda_graph_decode=False),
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
                parameter.normal_(mean=0.0, std=weight_std)
    return transformer


@torch.no_grad()
def _prefill_and_decode(transformer: QwenImage21Transformer2DModel) -> QwenImage21KVCache:
    generator = torch.Generator().manual_seed(1234)
    weight = transformer.img_in.weight
    inputs = {
        "hidden_states": torch.randn(1, 4, 4, generator=generator).to(weight),
        "encoder_hidden_states": torch.randn(1, 2, 8, generator=generator).to(weight),
        "img_shapes": [[(1, 2, 2)]],
        "img_mask": torch.tensor([[False, False, True]], device=weight.device),
        "encoder_hidden_states_mask": None,
        "attention_kwargs": {"attn_path": "auto"},
        "cache_branch": "cond",
        "return_dict": False,
    }
    cache = QwenImage21KVCache({} for _ in range(transformer.num_transformer_blocks))
    for step in range(2):  # step 0 writes the prefix cache, step 1 reads it
        transformer(**inputs, timestep=torch.tensor([float(step + 1)], device=weight.device), kv_cache=cache)
    return cache


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.parametrize("enforce_eager", [False, True])
def test_cuda_decode_modulation_rows(enforce_eager: bool) -> None:
    model = _tiny_transformer(1, enforce_eager=enforce_eager).bfloat16().to("cuda")
    block = model.transformer_blocks[0]
    with patch.object(block, "forward", wraps=block.forward) as forward:
        _prefill_and_decode(model)

    prefill, decode = forward.call_args_list
    assert prefill.kwargs["prepared_modulation"][0].shape[1] == 6
    prepared = decode.kwargs["prepared_modulation"]
    mask = decode.kwargs["target_token_mask"]
    for index, (row, actual) in enumerate(zip(decode.kwargs["modulation"].chunk(4, dim=-1), prepared, strict=True)):
        assert actual.shape[1] == (4 if enforce_eager else 1)
        selected = _select_modulation_rows(row, mask)
        expected = 1 + selected if index % 2 == 0 else selected.tanh()
        torch.testing.assert_close(actual.expand_as(expected), expected, rtol=0, atol=0)


@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_compiled_cuda_decode_matches_eager() -> None:
    def decode_block(enforce_eager: bool) -> torch.Tensor:
        model = _tiny_transformer(1, enforce_eager=enforce_eager, weight_std=0.2).bfloat16().to("cuda")
        if not enforce_eager:
            regionally_compile(model, dynamic=True)
        block = model.transformer_blocks[0]
        outputs: list[torch.Tensor] = []
        with block.register_forward_hook(lambda _module, _args, output: outputs.append(output)):
            _prefill_and_decode(model)
        _, decode = outputs
        return decode

    expected = decode_block(enforce_eager=True)
    actual = decode_block(enforce_eager=False)
    torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)


@pytest.mark.cpu
def test_each_block_gets_its_own_layer_cache():
    transformer = _tiny_transformer(num_layers=3)
    seen: list[object] = []
    for block in transformer.transformer_blocks:
        block.register_forward_pre_hook(lambda _m, _a, kwargs: seen.append(kwargs["kv_cache"]), with_kwargs=True)

    cache = _prefill_and_decode(transformer)

    assert len(seen) == 6
    assert all(got is cache[index % 3] for index, got in enumerate(seen))
    assert all("key" in layer["cond"] for layer in cache)


@pytest.mark.cpu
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
