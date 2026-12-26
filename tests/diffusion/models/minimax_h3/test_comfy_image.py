# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn

from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_blocks as blocks
from vllm_omni.diffusion.models.minimax_h3.comfy_image import Curve, bind, expand_pdd_heads, remaining, unpack
from vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks import MiniMaxH3DiTArchConfig
from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import MiniMaxH3DiTModel
from vllm_omni.quantization.convrot_config import regular_hadamard

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def test_curve_interpolation_including_last_interval() -> None:
    curve = Curve(torch.tensor([[0.0, 1.0], [4.0, 3.0], [6.0, 5.0]]))
    result = curve(torch.tensor([-0.1, 0.25, 0.75, 1.0, 1.5]))
    torch.testing.assert_close(result, torch.tensor([[0.0, 1.0], [2.0, 2.0], [5.0, 4.0], [6.0, 5.0], [6.0, 5.0]]))


def test_adaln_applies_silu_only_to_native_embeddings() -> None:
    arch = MiniMaxH3DiTArchConfig(hidden_size=2, time_embed_dim=4)
    with patch.object(blocks, "ColumnParallelLinear") as linear:
        linear.return_value.side_effect = lambda x: (x, None)
        projection = blocks.MiniMaxH3AdalnProj(
            arch, 4, None, expand_ratio=2, modality_num=1, prefix="final_layer.adaln_proj"
        )
    embedding = torch.tensor([[-1.0, 0.0, 1.0, 2.0]])
    activated = nn.functional.silu(embedding)
    expected = activated.to(torch.bfloat16)
    torch.testing.assert_close(torch.cat(projection(embedding), -1), expected)
    projection.curve_input = True
    torch.testing.assert_close(torch.cat(projection(activated), -1), expected)


@pytest.mark.parametrize("shape", [(6,), (6, 4)])
def test_pdd_offsets_relative_to_first_head(shape: tuple[int, ...]) -> None:
    rows = torch.arange(6.0).reshape(6, *([1] * (len(shape) - 1))).expand(shape)
    heads = expand_pdd_heads(rows, 3)
    torch.testing.assert_close(heads[0], rows[:2])
    torch.testing.assert_close(heads[1], rows[:2] + rows[2:4])
    torch.testing.assert_close(heads[2], rows[:2] + rows[4:])
    assert rows[-1].flatten()[0] == 5


def test_unpack_signed_nibbles_and_relative_scales() -> None:
    packed = torch.tensor([[-16] * 8 + [33] * 8], dtype=torch.int8)
    book = torch.arange(16.0).sub(8)
    result = unpack(packed, torch.tensor([[20.0, 0.5]]), book)
    assert result.tolist() == [[-127, 127] * 8 + [-4, -3] * 8]


def test_convrot_fused_qkv_after_reader_closes(tmp_path: Path) -> None:
    checkpoint = tmp_path / "text_encoder" / "model.safetensors"
    checkpoint.parent.mkdir()
    spec = b'{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256}'
    tensors = {"visual.norm.weight": torch.ones(2), "model.embed_tokens.weight": torch.zeros(2, 256)}
    sources = ["model.layers.0.self_attn." + part for part in ("q_proj", "k_proj", "v_proj")]
    for source, scales, value in zip(sources, ([0.5, 1.0], [2.0], [0.25]), (2, -3, 4), strict=True):
        tensors[source + ".comfy_quant"] = torch.tensor(list(spec), dtype=torch.uint8)
        tensors[source + ".weight"] = torch.full((len(scales), 256), value, dtype=torch.int8)
        tensors[source + ".weight_scale"] = torch.tensor(scales).unsqueeze(1)
    save_file(tensors, checkpoint)
    layer = nn.Linear(256, 4, bias=False)
    with safe_open(checkpoint, framework="pt") as reader:
        bind(layer, reader, sources)
    hidden = regular_hadamard(256)[:2] * torch.tensor([[2.0], [-1.0]])
    output = layer.quant_method.apply(layer, hidden.unsqueeze(0))
    torch.testing.assert_close(output, torch.tensor([[[2.0, 4.0, -12.0, 2.0], [-1.0, -2.0, 6.0, -1.0]]]))
    residual = dict(remaining(tmp_path, "text_encoder", 6))
    assert set(residual) == {"model.visual.norm.weight", "model.language_model.embed_tokens.weight"}


def test_w4a8_projection_checks_packed_width_and_uses_channel_scale(tmp_path: Path) -> None:
    checkpoint = tmp_path / "model.safetensors"
    save_file(
        {
            "fc1.comfy_quant": torch.tensor(list(b'{"format":"asym_w4a8_int8"}'), dtype=torch.uint8),
            "fc1.weight": torch.full((1, 128), 0x21, dtype=torch.int8),
            "fc1.weight_s_channel": torch.tensor([0.25]),
            "fc1.weight_s_rel": torch.full((1, 16), 2.0).to(torch.float8_e4m3fn),
            "fc1.weight_codebook": torch.arange(16.0) - 8,
        },
        checkpoint,
    )
    layer = nn.Linear(256, 1, bias=False)
    with safe_open(checkpoint, framework="pt") as reader:
        with pytest.raises(ValueError, match="fc1"):
            bind(nn.Linear(512, 1, bias=False), reader, ["fc1"], dit=True)
        bind(layer, reader, ["fc1"], dit=True)
    output = layer.quant_method.apply(layer, regular_hadamard(256)[:2])
    torch.testing.assert_close(output, torch.tensor([[-3.5], [-3.0]]))


@pytest.mark.parametrize("comfy", [True, False])
def test_refiner_qkv_layout_depends_on_checkpoint(tmp_path: Path, comfy: bool) -> None:
    checkpoint = tmp_path / "transformer" / "model.safetensors"
    checkpoint.parent.mkdir()
    qkv = torch.arange(24.0).view(12, 2)
    name = "token_refiner.attn.qkv_proj.weight"
    save_file({name: qkv, "adaln_t_table": torch.ones(2, 8)}, checkpoint)

    model = object.__new__(MiniMaxH3DiTModel)
    nn.Module.__init__(model)
    model.arch = MiniMaxH3DiTArchConfig(num_attention_heads=2, attention_head_dim=2)
    model.comfy_qkv = comfy
    model.token_refiner = nn.Module()
    model.token_refiner.attn = nn.Module()
    model.token_refiner.attn.qkv_proj = nn.Linear(2, 12, bias=False)
    weights = remaining(tmp_path, "transformer", 6) if comfy else [(name, qkv)]
    loaded = model.load_weights(weights)
    assert loaded == {name}
    expected = qkv if comfy else qkv.reshape(2, 3, 2, 2).transpose(0, 1).reshape_as(qkv)
    torch.testing.assert_close(model.token_refiner.attn.qkv_proj.weight, expected)
