# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import math
from types import SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.models.stable_audio_3.pipeline_stable_audio_3 import (
    StableAudio3Pipeline,
    seeded_global_rng,
)
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize(
    "window",
    [
        {"audio_start_in_s": 5.0, "audio_end_in_s": 5.0},  # zero length
        {"audio_start_in_s": 5.0, "audio_end_in_s": 1.0},  # end before start
        {"audio_start_in_s": 0.0, "audio_end_in_s": 1e-6},  # shorter than one sample
        {"audio_start_in_s": 0.0, "audio_end_in_s": math.nan},
        {"audio_start_in_s": 0.0, "audio_end_in_s": math.inf},
        {"audio_start_in_s": 0.0, "audio_end_in_s": 381.0},
        {"audio_start_in_s": -1.0},
        {"audio_start_in_s": math.nan},
    ],
)
def test_forward_rejects_invalid_audio_window(window):
    # Validation runs before any model component is touched, so a bare stub is enough;
    # if it is skipped, forward reaches the stub's missing attributes and raises AttributeError.
    pipeline = SimpleNamespace(max_audio_seconds=StableAudio3Pipeline.max_audio_seconds, sample_rate=44100)
    req = SimpleNamespace(sampling_params=OmniDiffusionSamplingParams(extra_args=window), prompts=["rain"])
    with pytest.raises(ValueError):
        StableAudio3Pipeline.forward(pipeline, req)


def test_decode_noise_follows_the_request_seed_and_leaves_the_global_rng():
    """The SAME decoder draws noise from the global RNG; it must follow the request generator."""
    state = torch.random.get_rng_state()
    draws = []
    for seed in (7, 7, 8):
        with seeded_global_rng(torch.Generator().manual_seed(seed), torch.device("cpu")):
            draws.append(torch.randn(4))
    assert torch.equal(draws[0], draws[1]) and not torch.equal(draws[0], draws[2])
    assert torch.equal(torch.random.get_rng_state(), state)


def test_dit_checkpoints_layers_only_when_gradients_are_enabled(monkeypatch):
    from vllm_omni.diffusion.models.stable_audio_3 import stable_audio_3_transformer as dit

    calls = []
    checkpoint = dit.checkpoint

    def record(layer, *args, **kwargs):
        calls.append(layer)
        return checkpoint(layer, *args, **kwargs)

    monkeypatch.setattr(dit, "checkpoint", record)
    model = dit.ContinuousTransformer(dim=16, depth=2, dim_heads=8, rotary_pos_emb=False)
    x = torch.randn(1, 4, 16, requires_grad=True)
    expected = model(x)
    expected.sum().backward()
    assert calls == list(model.layers)
    assert x.grad is not None

    calls.clear()
    with torch.inference_mode():
        actual = model(x)
    torch.testing.assert_close(actual, expected.detach(), atol=0, rtol=0)
    assert calls == []
