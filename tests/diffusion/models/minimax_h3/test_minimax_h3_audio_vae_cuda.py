# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Device coverage for the MiniMax-H3 audio VAE Triton activations and CUDA graph cache."""

import pytest
import torch
import torch.nn as nn

from tests.diffusion.models.minimax_h3.test_minimax_h3_audio_vae import Activation1d
from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.models.minimax_h3.ops.vae import audio_fast
from vllm_omni.diffusion.models.minimax_h3.ops.vae.audio_fast import (
    AudioVAECUDAGraphRunner,
    install_audio_vae_fast_ops,
    resolve_audio_vae_operators,
)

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


def _graph_module() -> nn.Module:
    torch.manual_seed(0)
    return nn.Sequential(nn.Conv1d(4, 4, 3, padding=1), nn.Tanh()).to("cuda").eval()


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
def test_cudagraph_replay_matches_eager_and_stops_after_a_weight_move():
    module = _graph_module()
    runner = AudioVAECUDAGraphRunner(module, max_shapes=2)
    latent = torch.randn(1, 4, 64, device="cuda")
    eager = module(latent)

    assert torch.equal(runner.run(latent, module), eager)
    assert runner.cached_shapes == 1
    assert torch.equal(runner.run(latent, module), eager)

    for tensor in (*module.parameters(), *module.buffers()):
        tensor.data = tensor.data.clone()

    assert torch.equal(runner.run(latent, module), module(latent))
    assert runner.cached_shapes == 0
    assert runner.disabled


@torch.inference_mode()
def test_cudagraph_cache_stops_capturing_when_a_full_generation_is_not_replayed():
    module = _graph_module()
    runner = AudioVAECUDAGraphRunner(module, max_shapes=1)

    runner.run(torch.randn(1, 4, 32, device="cuda"), module)
    assert runner.cached_shapes == 1
    assert not runner.disabled

    runner.run(torch.randn(1, 4, 48, device="cuda"), module)
    assert runner.cached_shapes == 1
    assert runner.disabled

    replayed = runner.run(torch.randn(1, 4, 32, device="cuda"), module)
    assert runner.cached_shapes == 1
    assert replayed.shape == (1, 4, 32)


@torch.inference_mode()
def test_cudagraph_cache_retires_a_generation_that_paid_for_its_captures():
    module = _graph_module()
    runner = AudioVAECUDAGraphRunner(module, max_shapes=1)
    latent = torch.randn(1, 4, 32, device="cuda")

    for _ in range(audio_fast._MIN_REPLAYS_PER_CAPTURE + 1):
        runner.run(latent, module)
    assert runner.cached_shapes == 1
    assert not runner.disabled

    runner.run(torch.randn(1, 4, 48, device="cuda"), module)
    assert runner.cached_shapes == 1
    assert not runner.disabled
