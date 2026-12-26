# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Qwen-Image-2.1 DiT block: the attention gate is built after attention returns."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.config import set_current_diffusion_config
from vllm_omni.diffusion.data import AttentionConfig, OmniDiffusionConfig
from vllm_omni.diffusion.models.qwen_image_21.qwen_image_21_transformer import QwenImage21Transformer2DModel

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.fixture(autouse=True)
def _stub_tp_group(monkeypatch):
    """CPU tests construct the layers without distributed initialization."""
    import vllm.distributed as vd
    import vllm.distributed.parallel_state as ps

    stub = SimpleNamespace(world_size=1, rank_in_group=0)
    monkeypatch.setattr(ps, "get_tp_group", lambda: stub, raising=False)
    monkeypatch.setattr(vd, "get_tp_group", lambda: stub, raising=False)
    monkeypatch.setattr(vd, "get_tensor_model_parallel_world_size", lambda: 1, raising=False)
    monkeypatch.setattr(vd, "get_tensor_model_parallel_rank", lambda: 0, raising=False)


@pytest.fixture(autouse=True)
def _torch_sdpa():
    with set_current_diffusion_config(
        OmniDiffusionConfig(diffusion_attention_config=AttentionConfig(default="TORCH_SDPA"), enforce_eager=True)
    ):
        yield


def _tiny_transformer() -> QwenImage21Transformer2DModel:
    torch.manual_seed(0)
    transformer = QwenImage21Transformer2DModel(
        od_config=OmniDiffusionConfig(),
        num_layers=2,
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
                parameter.normal_(mean=0.0, std=0.5)
    return transformer


def _reference_block(block, hidden_states, modulation, freqs, target_token_mask, attn_metadata):
    """The block as it was before the gate moved: select + tanh of both gates before their use."""
    mod1, mod2 = modulation.chunk(2, dim=-1)
    img_modulated, gate1 = block._modulate(block.img_norm1(hidden_states), mod1, target_token_mask)
    attn_output = block.attn(img_modulated, freqs, attn_metadata=attn_metadata)
    hidden_states = hidden_states + gate1.tanh() * attn_output
    img_modulated2, gate2 = block._modulate(block.img_norm2(hidden_states), mod2, target_token_mask)
    return hidden_states + gate2.tanh() * block.img_mlp(img_modulated2)


@torch.no_grad()
def test_block_gate_after_attention_matches_reference():
    transformer = _tiny_transformer()
    calls: list[dict] = []
    for block in transformer.transformer_blocks:
        block.register_forward_pre_hook(lambda _m, _a, kwargs: calls.append(dict(kwargs)), with_kwargs=True)

    generator = torch.Generator().manual_seed(1234)
    transformer(
        hidden_states=torch.randn(1, 4, 4, generator=generator),
        encoder_hidden_states=torch.randn(1, 2, 8, generator=generator),
        timestep=torch.tensor([1.0]),
        img_shapes=[[(1, 2, 2)]],
        img_mask=torch.tensor([[False, False, True]]),
        return_dict=False,
    )

    assert len(calls) == len(transformer.transformer_blocks)
    for block, kwargs in zip(transformer.transformer_blocks, calls):
        expected = _reference_block(
            block,
            kwargs["hidden_states"],
            kwargs["modulation"],
            kwargs["freqs"],
            kwargs["target_token_mask"],
            kwargs["attn_metadata"],
        )
        assert torch.equal(block(**kwargs), expected)


@torch.no_grad()
def test_block_takes_tanh_of_gate1_from_the_model():
    """The fused XPU path hands blocks a modulation whose gate1 quarter already holds tanh(gate1)."""
    transformer = _tiny_transformer()
    calls: list[dict] = []
    transformer.transformer_blocks[0].register_forward_pre_hook(
        lambda _m, _a, kwargs: calls.append(dict(kwargs)), with_kwargs=True
    )
    generator = torch.Generator().manual_seed(7)
    transformer(
        hidden_states=torch.randn(1, 4, 4, generator=generator),
        encoder_hidden_states=torch.randn(1, 2, 8, generator=generator),
        timestep=torch.tensor([1.0]),
        img_shapes=[[(1, 2, 2)]],
        img_mask=torch.tensor([[False, False, True]]),
        return_dict=False,
    )
    (kwargs,) = calls
    assert kwargs["gate1_tanh"] is False  # CPU: no fused path, the block applies tanh itself
    block = transformer.transformer_blocks[0]
    modulation = kwargs["modulation"]
    scale1, gate1, rest = modulation.split([modulation.shape[-1] // 4] * 2 + [modulation.shape[-1] // 2], -1)
    pre_tanh = torch.cat([scale1, gate1.tanh(), rest], dim=-1)
    assert torch.equal(block(**{**kwargs, "modulation": pre_tanh, "gate1_tanh": True}), block(**kwargs))
