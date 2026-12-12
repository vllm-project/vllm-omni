# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.cache.teacache.extractors import extract_qwen_context
from vllm_omni.diffusion.layers.adalayernorm import AdaLayerNorm
from vllm_omni.diffusion.models.qwen_image import qwen_image_transformer
from vllm_omni.diffusion.models.qwen_image.qwen_image_transformer import ModulateIndexPrepare, QwenImageTransformerBlock

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


class _StaticOutput(nn.Module):
    def __init__(self, output: torch.Tensor):
        super().__init__()
        self.output = output

    def forward(self, _: torch.Tensor) -> torch.Tensor:
        return self.output


class _RecordingNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    def forward(self, x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
        self.calls.append((x, scale, shift))
        return x


class _ZeroAttention(nn.Module):
    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        **_: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.zeros_like(hidden_states), torch.zeros_like(encoder_hidden_states)


class _ZeroMLP(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(x)


@pytest.mark.cpu
def test_non_cuda_select01_uses_adalayernorm_dispatch(monkeypatch):
    hidden_size = 4
    block = QwenImageTransformerBlock.__new__(QwenImageTransformerBlock)
    nn.Module.__init__(block)
    block.zero_cond_t = True
    block.img_mod = _StaticOutput(torch.zeros(2, 6 * hidden_size))
    block.txt_mod = _StaticOutput(torch.zeros(1, 6 * hidden_size))
    block.img_norm1 = _RecordingNorm()
    block.img_norm2 = _RecordingNorm()
    block.txt_norm1 = _RecordingNorm()
    block.txt_norm2 = _RecordingNorm()
    block.attn = _ZeroAttention()
    block.img_mlp = _ZeroMLP()
    block.txt_mlp = _ZeroMLP()

    monkeypatch.setattr(qwen_image_transformer, "can_use_qwen_select01_triton", lambda _: False)

    def fail_if_called(*args, **kwargs):
        pytest.fail("non-CUDA select01 must preserve the AdaLayerNorm dispatch")

    monkeypatch.setattr(qwen_image_transformer, "fused_layernorm_select01", fail_if_called)
    monkeypatch.setattr(qwen_image_transformer, "fused_residual_layernorm_select01", fail_if_called)

    hidden_states = torch.randn(1, 3, hidden_size)
    encoder_hidden_states = torch.randn(1, 2, hidden_size)
    modulate_index = torch.tensor([[0, 1, 0]])
    block(
        hidden_states,
        encoder_hidden_states,
        torch.ones(1, 2),
        torch.zeros(2, hidden_size),
        (torch.empty(0), torch.empty(0)),
        modulate_index=modulate_index,
    )

    assert len(block.img_norm1.calls) == 1
    assert len(block.img_norm2.calls) == 1
    for _, scale, shift in (*block.img_norm1.calls, *block.img_norm2.calls):
        assert scale.shape == hidden_states.shape
        assert shift.shape == hidden_states.shape


def _qwen_edit_model(dim):
    block = QwenImageTransformerBlock.__new__(QwenImageTransformerBlock)
    nn.Module.__init__(block)
    block.zero_cond_t = True
    block.img_mod = block.txt_mod = nn.Linear(1, 6 * dim, bias=False)
    block.img_norm1 = block.txt_norm1 = AdaLayerNorm(dim)
    block.img_norm2 = block.txt_norm2 = AdaLayerNorm(dim)
    block.img_mlp = block.txt_mlp = _ZeroMLP()
    block.attn = _ZeroAttention()
    return SimpleNamespace(
        parallel_config=None,
        transformer_blocks=[block],
        image_rope_prepare=lambda x, *_: (x, None, None),
        modulate_index_prepare=ModulateIndexPrepare(zero_cond_t=True),
        txt_norm=nn.Identity(),
        txt_in=nn.Identity(),
        time_text_embed=lambda time, *_: time[:, None],
    )


@pytest.mark.cpu
@pytest.mark.parametrize("batch", [1, 2])
def test_qwen_edit_teacache_uses_per_token_modulation(batch):
    model = _qwen_edit_model(1)
    with torch.no_grad():
        weight = model.transformer_blocks[0].img_mod.weight
        weight.zero_()
        weight[0] = 1
    time = torch.arange(1, batch + 1, dtype=torch.float)
    x = torch.zeros(batch, 3, 1)
    ctx = extract_qwen_context(model, x, x, None, time, [[(1, 1, 2), (1, 1, 1)]], [3] * batch)
    expected = torch.stack((time, time, torch.zeros_like(time)), dim=1).unsqueeze(-1)
    torch.testing.assert_close(ctx.modulated_input, expected)


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("available", "reference", "fused"), [(True, False, True), (True, True, False), (False, False, False)]
)
def test_qwen_edit_teacache_select01_dispatch(mocker, available, reference, fused):
    model = _qwen_edit_model(4)
    block = model.transformer_blocks[0]
    block.reference_precision = reference
    block.img_norm1 = AdaLayerNorm(4, elementwise_affine=True)
    x = torch.randn(2, 3, 4)
    time = torch.tensor([0.75, 0.5])
    mocker.patch.object(qwen_image_transformer, "can_use_qwen_select01_triton", return_value=available)
    norm = mocker.spy(qwen_image_transformer, "fused_layernorm_select01")
    residual = mocker.spy(qwen_image_transformer, "fused_residual_layernorm_select01")
    ctx = extract_qwen_context(model, x, x, None, time, [[(1, 1, 2), (1, 1, 1)]], [3, 3])
    if fused:
        norm.assert_called_once()
        mod1 = block.img_mod(ctx.temb).chunk(2, dim=-1)[0]
        index = torch.tensor([[0, 0, 1]], dtype=torch.int)
        ln = block.img_norm1.layernorm
        torch.testing.assert_close(norm.call_args.args, (x, mod1, index, ln.eps, ln.weight, ln.bias))
    else:
        norm.assert_not_called()
    ctx.run_transformer_blocks()
    assert residual.called is fused


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.parametrize("batch", [1, 2])
@torch.inference_mode()
def test_qwen_edit_teacache_matches_fused_attention_input(mocker, batch):
    model = _qwen_edit_model(3072)
    block = model.transformer_blocks[0].to(device="cuda", dtype=torch.bfloat16)
    x = torch.randn(batch, 3, 3072, device="cuda", dtype=torch.bfloat16)
    time = torch.arange(1, batch + 1, device=x.device, dtype=x.dtype)
    assert qwen_image_transformer.can_use_qwen_select01_triton(x)
    attn = mocker.spy(block.attn, "forward")
    norm = mocker.spy(qwen_image_transformer, "fused_layernorm_select01")
    ctx = extract_qwen_context(model, x, x, None, time, [[(1, 1, 2), (1, 1, 1)]], [3] * batch)
    ctx.run_transformer_blocks()
    assert norm.call_count == 2
    torch.testing.assert_close(ctx.modulated_input, attn.call_args.kwargs["hidden_states"], rtol=0, atol=0)
