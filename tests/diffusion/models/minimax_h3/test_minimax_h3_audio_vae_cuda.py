# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Device coverage for the MiniMax-H3 audio VAE Triton activations."""

import pytest
import torch

from tests.diffusion.models.minimax_h3.test_minimax_h3_audio_vae import Activation1d
from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.models.minimax_h3.ops.vae.audio_fast import (
    install_audio_vae_fast_ops,
    resolve_audio_vae_operators,
)
from vllm_omni.diffusion.models.minimax_h3.unified_build import _vae_writer

pytestmark = [
    pytest.mark.core_model,
    pytest.mark.diffusion,
    *hardware_marks(res={"cuda": "H200"}, num_cards=1),
]


def _activation_input(layout: str, length: int) -> torch.Tensor:
    if layout == "contiguous":
        return torch.randn(2, 6, length, device="cuda")
    if layout == "transposed":
        return torch.randn(2, length, 6, device="cuda").transpose(1, 2)
    return torch.randn(2, 8, 2 * length, device="cuda")[:, 1:7, ::2]


@pytest.mark.parametrize("logscale", [False, True])
@pytest.mark.parametrize("layout", ["contiguous", "transposed", "sliced"])
@pytest.mark.parametrize("length", [1, 7, 255, 256, 257, 1000])
@torch.inference_mode()
def test_fused_activation_matches_the_eager_activation1d(logscale: bool, layout: str, length: int):
    torch.manual_seed(0)
    activation = Activation1d(channels=6, logscale=logscale).to("cuda").eval()
    x = _activation_input(layout, length)
    original = x.clone()
    eager = activation(x)

    if resolve_audio_vae_operators(torch.device("cuda")) is None:
        pytest.skip("no audio VAE operator set on this device")
    assert install_audio_vae_fast_ops(activation, device=torch.device("cuda")) == (0, 1)

    fused = activation(x)
    assert fused.shape == eager.shape
    torch.testing.assert_close(fused, eager, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(x, original, atol=0, rtol=0)


@torch.inference_mode()
def test_live_activation_tracks_rebound_weights():
    """Loading new weights after installation must not leave stale coefficients."""
    device = torch.device("cuda")
    if resolve_audio_vae_operators(device) is None:
        pytest.skip("no audio VAE operator set on this device")

    def decoder():
        conv = torch.nn.utils.parametrizations.weight_norm(torch.nn.Conv1d(6, 6, 7))
        return torch.nn.Sequential(conv, Activation1d(channels=6, logscale=True)).eval()

    torch.manual_seed(0)
    state = decoder().state_dict()
    unified = decoder().to("meta").bfloat16()
    writer = _vae_writer(unified)
    unified.float()
    install_audio_vae_fast_ops(unified, device=device, live_weights=True)
    x = _activation_input("contiguous", 257)
    for factor in (1.0, 0.5):
        weights = {k: v * factor for k, v in state.items()}
        legacy = decoder().bfloat16()
        legacy.load_state_dict(weights)
        assert install_audio_vae_fast_ops(legacy.float(), device=device) == (1, 1)
        unified.to_empty(device="cpu")
        writer(unified, reversed(weights.items()))
        torch.testing.assert_close(unified.cuda()(x), legacy.cuda()(x), atol=0, rtol=0)
        activation = unified[1]
        torch.testing.assert_close(activation(x), activation._omni_orig_forward(x), atol=1e-4, rtol=1e-4)
