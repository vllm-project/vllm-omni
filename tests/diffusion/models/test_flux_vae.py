# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import math

import pytest
import torch
from torch import nn

from vllm_omni.diffusion.models import flux_vae
from vllm_omni.diffusion.models.bagel import autoencoder as bagel_vae
from vllm_omni.diffusion.models.nextstep_1_1 import modeling_flux_vae as nextstep_vae

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]

_CONFIG = dict(resolution=16, in_channels=3, ch=32, ch_mult=[1, 2], num_res_blocks=1, z_channels=4)
_ENCODER_SHAPES = {
    "conv_in.weight": (32, 3, 3, 3),
    "conv_in.bias": (32,),
    "down.0.block.0.norm1.weight": (32,),
    "down.0.block.0.norm1.bias": (32,),
    "down.0.block.0.conv1.weight": (32, 32, 3, 3),
    "down.0.block.0.conv1.bias": (32,),
    "down.0.block.0.norm2.weight": (32,),
    "down.0.block.0.norm2.bias": (32,),
    "down.0.block.0.conv2.weight": (32, 32, 3, 3),
    "down.0.block.0.conv2.bias": (32,),
    "down.0.downsample.conv.weight": (32, 32, 3, 3),
    "down.0.downsample.conv.bias": (32,),
    "down.1.block.0.norm1.weight": (32,),
    "down.1.block.0.norm1.bias": (32,),
    "down.1.block.0.conv1.weight": (64, 32, 3, 3),
    "down.1.block.0.conv1.bias": (64,),
    "down.1.block.0.norm2.weight": (64,),
    "down.1.block.0.norm2.bias": (64,),
    "down.1.block.0.conv2.weight": (64, 64, 3, 3),
    "down.1.block.0.conv2.bias": (64,),
    "down.1.block.0.nin_shortcut.weight": (64, 32, 1, 1),
    "down.1.block.0.nin_shortcut.bias": (64,),
    "mid.block_1.norm1.weight": (64,),
    "mid.block_1.norm1.bias": (64,),
    "mid.block_1.conv1.weight": (64, 64, 3, 3),
    "mid.block_1.conv1.bias": (64,),
    "mid.block_1.norm2.weight": (64,),
    "mid.block_1.norm2.bias": (64,),
    "mid.block_1.conv2.weight": (64, 64, 3, 3),
    "mid.block_1.conv2.bias": (64,),
    "mid.attn_1.norm.weight": (64,),
    "mid.attn_1.norm.bias": (64,),
    "mid.attn_1.q.weight": (64, 64, 1, 1),
    "mid.attn_1.q.bias": (64,),
    "mid.attn_1.k.weight": (64, 64, 1, 1),
    "mid.attn_1.k.bias": (64,),
    "mid.attn_1.v.weight": (64, 64, 1, 1),
    "mid.attn_1.v.bias": (64,),
    "mid.attn_1.proj_out.weight": (64, 64, 1, 1),
    "mid.attn_1.proj_out.bias": (64,),
    "mid.block_2.norm1.weight": (64,),
    "mid.block_2.norm1.bias": (64,),
    "mid.block_2.conv1.weight": (64, 64, 3, 3),
    "mid.block_2.conv1.bias": (64,),
    "mid.block_2.norm2.weight": (64,),
    "mid.block_2.norm2.bias": (64,),
    "mid.block_2.conv2.weight": (64, 64, 3, 3),
    "mid.block_2.conv2.bias": (64,),
    "norm_out.weight": (64,),
    "norm_out.bias": (64,),
    "conv_out.weight": (8, 64, 3, 3),
    "conv_out.bias": (8,),
}
_DECODER_SHAPES = {
    "conv_in.weight": (64, 4, 3, 3),
    "conv_in.bias": (64,),
    "mid.block_1.norm1.weight": (64,),
    "mid.block_1.norm1.bias": (64,),
    "mid.block_1.conv1.weight": (64, 64, 3, 3),
    "mid.block_1.conv1.bias": (64,),
    "mid.block_1.norm2.weight": (64,),
    "mid.block_1.norm2.bias": (64,),
    "mid.block_1.conv2.weight": (64, 64, 3, 3),
    "mid.block_1.conv2.bias": (64,),
    "mid.attn_1.norm.weight": (64,),
    "mid.attn_1.norm.bias": (64,),
    "mid.attn_1.q.weight": (64, 64, 1, 1),
    "mid.attn_1.q.bias": (64,),
    "mid.attn_1.k.weight": (64, 64, 1, 1),
    "mid.attn_1.k.bias": (64,),
    "mid.attn_1.v.weight": (64, 64, 1, 1),
    "mid.attn_1.v.bias": (64,),
    "mid.attn_1.proj_out.weight": (64, 64, 1, 1),
    "mid.attn_1.proj_out.bias": (64,),
    "mid.block_2.norm1.weight": (64,),
    "mid.block_2.norm1.bias": (64,),
    "mid.block_2.conv1.weight": (64, 64, 3, 3),
    "mid.block_2.conv1.bias": (64,),
    "mid.block_2.norm2.weight": (64,),
    "mid.block_2.norm2.bias": (64,),
    "mid.block_2.conv2.weight": (64, 64, 3, 3),
    "mid.block_2.conv2.bias": (64,),
    "up.0.block.0.norm1.weight": (64,),
    "up.0.block.0.norm1.bias": (64,),
    "up.0.block.0.conv1.weight": (32, 64, 3, 3),
    "up.0.block.0.conv1.bias": (32,),
    "up.0.block.0.norm2.weight": (32,),
    "up.0.block.0.norm2.bias": (32,),
    "up.0.block.0.conv2.weight": (32, 32, 3, 3),
    "up.0.block.0.conv2.bias": (32,),
    "up.0.block.0.nin_shortcut.weight": (32, 64, 1, 1),
    "up.0.block.0.nin_shortcut.bias": (32,),
    "up.0.block.1.norm1.weight": (32,),
    "up.0.block.1.norm1.bias": (32,),
    "up.0.block.1.conv1.weight": (32, 32, 3, 3),
    "up.0.block.1.conv1.bias": (32,),
    "up.0.block.1.norm2.weight": (32,),
    "up.0.block.1.norm2.bias": (32,),
    "up.0.block.1.conv2.weight": (32, 32, 3, 3),
    "up.0.block.1.conv2.bias": (32,),
    "up.1.block.0.norm1.weight": (64,),
    "up.1.block.0.norm1.bias": (64,),
    "up.1.block.0.conv1.weight": (64, 64, 3, 3),
    "up.1.block.0.conv1.bias": (64,),
    "up.1.block.0.norm2.weight": (64,),
    "up.1.block.0.norm2.bias": (64,),
    "up.1.block.0.conv2.weight": (64, 64, 3, 3),
    "up.1.block.0.conv2.bias": (64,),
    "up.1.block.1.norm1.weight": (64,),
    "up.1.block.1.norm1.bias": (64,),
    "up.1.block.1.conv1.weight": (64, 64, 3, 3),
    "up.1.block.1.conv1.bias": (64,),
    "up.1.block.1.norm2.weight": (64,),
    "up.1.block.1.norm2.bias": (64,),
    "up.1.block.1.conv2.weight": (64, 64, 3, 3),
    "up.1.block.1.conv2.bias": (64,),
    "up.1.upsample.conv.weight": (64, 64, 3, 3),
    "up.1.upsample.conv.bias": (64,),
    "norm_out.weight": (32,),
    "norm_out.bias": (32,),
    "conv_out.weight": (3, 32, 3, 3),
    "conv_out.bias": (3,),
}
_ENCODER_OUTPUT = [
    0.18244590404836256,
    0.1448512440498241,
    0.11904478695757165,
    0.07100328465322732,
    -0.006294150233886727,
    -0.0774054878255326,
    -0.11657190386351973,
    -0.1737189191662442,
    -0.19879502902629229,
]
_ENCODER_SUM = -11.85986569222569
_DECODER_OUTPUT = [
    0.18728858204978788,
    0.24083125721341325,
    0.14579038708678735,
    0.1633914687029478,
    0.20045476065274873,
    0.11709763816431368,
    0.13063848258822053,
    0.07938129147375804,
]
_DECODER_SUM = 114.41650218550876
_FLOAT64 = dict(rel=1e-9)
_FLOAT32 = dict(rel=1e-5, abs=1e-5)


def _fill(module: nn.Module) -> nn.Module:
    with torch.no_grad():
        for index, (_, param) in enumerate(sorted(module.named_parameters())):
            values = torch.sin(torch.arange(param.numel(), dtype=torch.float64) * 0.37 + index) * 0.2
            param.copy_(values.reshape(param.shape))
    return module.eval()


def _ramp(*shape: int) -> torch.Tensor:
    return torch.cos(torch.arange(math.prod(shape), dtype=torch.float64) * 0.11).reshape(shape)


def _shapes(module: nn.Module) -> dict[str, tuple[int, ...]]:
    return {name: tuple(value.shape) for name, value in module.state_dict().items()}


def _decoder(decoder_class: type[flux_vae.Decoder], dtype: torch.dtype) -> flux_vae.Decoder:
    return _fill(decoder_class(out_ch=3, **_CONFIG).to(dtype))


def _assert_decoder_output(output: torch.Tensor, dtype: torch.dtype, tolerance: dict[str, float]) -> None:
    assert output.shape == (1, 3, 16, 16)
    assert output.dtype == dtype
    assert output.flatten()[::97].tolist() == pytest.approx(_DECODER_OUTPUT, **tolerance)
    assert output.sum().item() == pytest.approx(_DECODER_SUM, **tolerance)


def test_encoder_matches_replaced_copies():
    encoder = _fill(flux_vae.Encoder(**_CONFIG).double())
    with torch.no_grad():
        output = encoder(_ramp(1, 3, 16, 16))

    assert _shapes(encoder) == _ENCODER_SHAPES
    assert output.shape == (1, 8, 8, 8)
    assert output.flatten()[::61].tolist() == pytest.approx(_ENCODER_OUTPUT, **_FLOAT64)
    assert output.sum().item() == pytest.approx(_ENCODER_SUM, **_FLOAT64)


@pytest.mark.parametrize("decoder_class", [bagel_vae.Decoder, nextstep_vae.Decoder])
@pytest.mark.parametrize(("dtype", "tolerance"), [(torch.float32, _FLOAT32), (torch.float64, _FLOAT64)])
def test_decoder_matches_replaced_copies(dtype, tolerance, decoder_class):
    decoder = _decoder(decoder_class, dtype)
    with torch.no_grad():
        output = decoder(_ramp(1, 4, 8, 8).to(dtype))

    assert _shapes(decoder) == _DECODER_SHAPES
    _assert_decoder_output(output, dtype, tolerance)


def _bagel_vae() -> nn.Module:
    return bagel_vae.AutoEncoder(
        bagel_vae.AutoEncoderParams(downsample=2, out_ch=3, scale_factor=1.0, shift_factor=0.0, **_CONFIG)
    )


def _nextstep_vae() -> nn.Module:
    return nextstep_vae.AutoencoderKL(nextstep_vae.AutoEncoderParams(**_CONFIG))


@pytest.mark.parametrize(
    ("build_vae", "up_input_dtype"),
    [(_bagel_vae, torch.bfloat16), (_nextstep_vae, torch.float32)],
    ids=["bagel", "nextstep"],
)
def test_only_the_nextstep_vae_casts_to_the_upsampling_dtype(build_vae, up_input_dtype):
    decoder = _fill(build_vae().decoder.float())
    seen = []
    decoder.up[-1].block[0].register_forward_pre_hook(lambda _, args: seen.append(args[0].dtype))
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        output = decoder(_ramp(1, 4, 8, 8).half())

    assert isinstance(decoder, flux_vae.Decoder)
    assert seen == [up_input_dtype]
    assert output.shape == (1, 3, 16, 16)
