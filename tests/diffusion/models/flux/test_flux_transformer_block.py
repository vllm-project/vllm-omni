# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exercise the shared dual-stream math without initializing tensor parallelism."""

import pytest
import torch
from torch import nn

from vllm_omni.diffusion.models.flux_common.transformer_block import (
    Flux2TransformerBlockBase,
    FluxTransformerBlockBase,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def _batch(first, second, tokens=None):
    values = torch.tensor([[first], [second]], dtype=torch.float32).expand(2, 4)
    return values if tokens is None else values[:, None].expand(-1, tokens, -1)


def _modulation(shift, scale, gate):
    return shift[:, None], scale[:, None], gate[:, None]


@pytest.mark.parametrize(
    "block_cls, with_ip",
    [(FluxTransformerBlockBase, False), (FluxTransformerBlockBase, True), (Flux2TransformerBlockBase, False)],
)
def test_flux_dual_stream_residuals(mocker, block_cls, with_ip):
    block = block_cls()
    image = _batch(1, 2, tokens=3)
    text = _batch(3, 4, tokens=5)
    norm_image = _batch(7, 5, tokens=3)
    norm_text = _batch(4, 17, tokens=5)
    img_gate, txt_gate = _batch(2, -1), _batch(-1, 2)
    img_mlp = (_batch(1, -2), _batch(1, 2), _batch(3, -2))
    txt_mlp = (_batch(2, 3), _batch(2, 1), _batch(2, -1))
    if block_cls is FluxTransformerBlockBase:
        block.norm1 = mocker.Mock(return_value=(norm_image, img_gate, *img_mlp))
        block.norm1_context = mocker.Mock(return_value=(norm_text, txt_gate, *txt_mlp))
        temb = _batch(7, 8)
        modulation = {"temb": temb}
    else:
        block.norm1 = block.norm1_context = nn.Identity()
        img_msa = _modulation(_batch(4, -3), _batch(2, 3), img_gate)
        txt_msa = _modulation(_batch(-2, 1), _batch(1, 3), txt_gate)
        modulation = {
            "temb_mod_params_img": (img_msa, _modulation(*img_mlp)),
            "temb_mod_params_txt": (txt_msa, _modulation(*txt_mlp)),
        }

    block.norm2 = block.norm2_context = nn.Identity()
    block.ff = lambda x: x * 2
    block.ff_context = torch.neg
    outputs = (image + 1, text + 1)
    ip = _batch(7, -2, tokens=3)
    block.attn = mocker.Mock(return_value=(*outputs, ip) if with_ip else outputs)
    rope = (image, image, 512) if with_ip else (image, image)

    context, hidden = block(image, text, image_rotary_emb=rope, joint_attention_kwargs={"scale": 0.5}, **modulation)

    if block_cls is FluxTransformerBlockBase:
        block.norm1.assert_called_once_with(image, emb=temb)
        block.norm1_context.assert_called_once_with(text, emb=temb)
    block.attn.assert_called_once()
    inputs = block.attn.call_args.kwargs
    assert inputs["image_rotary_emb"] is rope
    assert inputs["scale"] == 0.5
    assert torch.equal(inputs["hidden_states"], norm_image)
    assert torch.equal(inputs["encoder_hidden_states"], norm_text)
    expected_image = _batch(71, 19, tokens=3)
    assert torch.equal(hidden, expected_image + ip if with_ip else expected_image)
    assert torch.equal(context, _batch(1, 45, tokens=5))


@pytest.mark.parametrize("block_cls", [FluxTransformerBlockBase, Flux2TransformerBlockBase])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_zero_gates_and_fp16_text_clipping(mocker, block_cls, dtype):
    block = block_cls()
    image = torch.tensor([-60000, 60000], dtype=dtype).expand(2, 1, 2)
    text = image.clone()
    zero = torch.zeros_like(image)
    gate = torch.tensor([0, 1], dtype=dtype).view(2, 1, 1).expand_as(image)
    if block_cls is FluxTransformerBlockBase:
        mlp_gate = gate.squeeze(1)
        zeros = zero.squeeze(1)
        block.norm1 = mocker.Mock(return_value=(image, zeros, zeros, zeros, mlp_gate))
        block.norm1_context = mocker.Mock(return_value=(text, zeros, zeros, zeros, mlp_gate))
        modulation = {"temb": zeros}
    else:
        block.norm1 = block.norm1_context = nn.Identity()
        params = ((zero, zero, zero), (zero, zero, gate))
        modulation = {"temb_mod_params_img": params, "temb_mod_params_txt": params}
    block.norm2 = block.norm2_context = nn.Identity()
    block.ff = block.ff_context = nn.Identity()
    block.attn = mocker.Mock(return_value=(image, text))

    context, hidden = block(image, text, **modulation)

    assert torch.equal(hidden[0], image[0])
    assert torch.equal(context[0], text[0])
    assert torch.equal(hidden[1], image[1] * 2)
    limit = 65504 if dtype == torch.float16 else 120000
    assert torch.equal(context[1], torch.tensor([[-limit, limit]], dtype=dtype))
