# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import copy

import pytest
import torch

from tests.diffusion.models.minimax_h3.h3_vae_encoder_replica import checkpoint_pad_chain, make_encoder
from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.models.minimax_h3.ops.vae.causal_reflect_pad import try_causal_reflect_pad_exact_torch_silu
from vllm_omni.diffusion.models.minimax_h3.ops.vae.dispatch import resolve_h3_vae_encoder_pad
from vllm_omni.diffusion.models.minimax_h3.ops.vae.encoder import install_h3_vae_encoder_fusion
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


def _pad_operator():
    if not current_omni_platform.is_xpu():
        pytest.skip("needs an XPU")
    device = current_omni_platform.get_torch_device()
    pad_op = resolve_h3_vae_encoder_pad(device)
    assert pad_op is try_causal_reflect_pad_exact_torch_silu
    return device, pad_op


def _assert_same_bits(actual, expected):
    assert actual is not None and actual.shape == expected.shape and actual.is_contiguous()
    assert torch.equal(actual.view(torch.int32), expected.contiguous().view(torch.int32))


@hardware_test(res={"xpu": "B60"})
@pytest.mark.parametrize("shape", [(1, 128, 17, 64, 64), (1, 64, 9, 33, 17), (2, 32, 1, 16, 16), (1, 32, 5, 2, 300)])
@pytest.mark.parametrize("pads", [(2, 1, 1, 1, 1), (2, 0, 1, 0, 1), (2, 0, 0, 0, 0), (0, 1, 1, 1, 1), (3, 1, 0, 0, 1)])
def test_fused_padding_is_bit_exact(shape, pads):
    device, pad_op = _pad_operator()
    batch, channels, frames, height, width = shape
    normalized = 4 * torch.randn(batch, frames, channels, height + 2, width + 2, device=device)
    source = normalized[..., 1:-1, 1:-1].permute(0, 2, 1, 3, 4)
    pads = dict(zip(("front", "top", "bottom", "left", "right"), pads))
    with torch.inference_mode():
        for x in (source, source.contiguous(), source[:, :, :1]):
            for apply_silu in (True, False):
                expected = checkpoint_pad_chain(x, **pads, apply_silu=apply_silu)
                _assert_same_bits(pad_op(x, **pads, apply_silu=apply_silu), expected)


@hardware_test(res={"xpu": "B60"})
@pytest.mark.parametrize("time_isolated", [True, False])
def test_fused_encoder_matches_checkpoint(time_isolated):
    device, pad_op = _pad_operator()
    reference = make_encoder(time_isolated).to(device)
    fused = copy.deepcopy(reference)
    with torch.device(device):
        assert install_h3_vae_encoder_fusion(fused, device=device)
    assert fused.conv_in._omni_causal_reflect_pad is pad_op
    video = torch.randn(1, 3, 40, 80, 72, device=device)
    clip = torch.randn(1, 3, 17, 128, 128, device=device)
    with torch.inference_mode():
        for x in (video[:, :, 3:20, 8:72, 4:68], video[:, :, 7:8, :64, :64], video[:, :, :5, :32, :48], clip):
            assert torch.equal(fused(x), reference(x))
