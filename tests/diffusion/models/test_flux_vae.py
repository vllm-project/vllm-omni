# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import hashlib
import inspect
import math

import pytest
import torch
from torch import nn

from vllm_omni.diffusion.models import flux_vae
from vllm_omni.diffusion.models.bagel import autoencoder as bagel_vae
from vllm_omni.diffusion.models.nextstep_1_1 import modeling_flux_vae as nextstep_vae

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]

_CONFIG = dict(resolution=16, in_channels=3, ch=32, ch_mult=[1, 2], num_res_blocks=1, z_channels=4)
_ENCODER_LAYOUT = "3d0a3d91832a8c4d2d4f84ca622521ebfb007763b673fe87062094e20fddbbb8"
_DECODER_LAYOUT = "59727b6d5be8e54341f93caf0b4c3c30bccd51f8941acde2e24d4a730cb82bd5"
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


def _layout(module: nn.Module) -> str:
    text = "\n".join(f"{name} {tuple(value.shape)}" for name, value in module.state_dict().items())
    return hashlib.sha256(text.encode()).hexdigest()


def _decoder(decoder_class: type[flux_vae.Decoder], dtype: torch.dtype) -> flux_vae.Decoder:
    return _fill(decoder_class(out_ch=3, **_CONFIG).to(dtype))


def _assert_decoder_output(output: torch.Tensor, dtype: torch.dtype, tolerance: dict[str, float]) -> None:
    assert output.shape == (1, 3, 16, 16)
    assert output.dtype == dtype
    assert output.flatten()[::97].tolist() == pytest.approx(_DECODER_OUTPUT, **tolerance)
    assert output.sum().item() == pytest.approx(_DECODER_SUM, **tolerance)


@pytest.mark.parametrize("module", [bagel_vae, nextstep_vae])
def test_models_use_the_shared_blocks(module):
    assert module.Encoder is flux_vae.Encoder
    assert issubclass(module.Decoder, flux_vae.Decoder)
    assert module.Decoder.__init__ is flux_vae.Decoder.__init__
    assert module.Decoder.forward is flux_vae.Decoder.forward
    assert list(inspect.signature(module.Decoder).parameters) == [
        "ch",
        "out_ch",
        "ch_mult",
        "num_res_blocks",
        "in_channels",
        "resolution",
        "z_channels",
    ]


def test_encoder_matches_replaced_copies():
    encoder = _fill(flux_vae.Encoder(**_CONFIG).double())
    with torch.no_grad():
        output = encoder(_ramp(1, 3, 16, 16))

    assert _layout(encoder) == _ENCODER_LAYOUT
    assert output.shape == (1, 8, 8, 8)
    assert output.flatten()[::61].tolist() == pytest.approx(_ENCODER_OUTPUT, **_FLOAT64)
    assert output.sum().item() == pytest.approx(_ENCODER_SUM, **_FLOAT64)


@pytest.mark.parametrize("decoder_class", [bagel_vae.Decoder, nextstep_vae.Decoder])
@pytest.mark.parametrize(("dtype", "tolerance"), [(torch.float32, _FLOAT32), (torch.float64, _FLOAT64)])
def test_decoder_matches_replaced_copies(dtype, tolerance, decoder_class):
    decoder = _decoder(decoder_class, dtype)
    with torch.no_grad():
        output = decoder(_ramp(1, 4, 8, 8).to(dtype))

    assert _layout(decoder) == _DECODER_LAYOUT
    _assert_decoder_output(output, dtype, tolerance)


@pytest.mark.parametrize(
    ("decoder_class", "up_input_dtype"),
    [(bagel_vae.Decoder, torch.bfloat16), (nextstep_vae.Decoder, torch.float32)],
    ids=["bagel", "nextstep"],
)
def test_only_the_nextstep_decoder_casts_to_the_upsampling_dtype(decoder_class, up_input_dtype):
    decoder = _decoder(decoder_class, torch.float32)
    seen = []
    decoder.up[-1].block[0].register_forward_pre_hook(lambda _, args: seen.append(args[0].dtype))
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        output = decoder(_ramp(1, 4, 8, 8).half())

    assert seen == [up_input_dtype]
    assert output.shape == (1, 3, 16, 16)


def test_wrappers_keep_their_decoder_dtype_policy():
    bagel = bagel_vae.AutoEncoder(
        bagel_vae.AutoEncoderParams(downsample=2, out_ch=3, scale_factor=1.0, shift_factor=0.0, **_CONFIG)
    )
    nextstep = nextstep_vae.AutoencoderKL(nextstep_vae.AutoEncoderParams(**_CONFIG))

    assert type(bagel.decoder) is flux_vae.Decoder
    assert bagel.decoder.cast_to_up_dtype is False
    assert type(nextstep.decoder) is nextstep_vae.Decoder
    assert nextstep.decoder.cast_to_up_dtype is True
