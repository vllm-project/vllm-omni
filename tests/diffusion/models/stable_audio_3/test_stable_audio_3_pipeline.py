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


@pytest.mark.parametrize("differential", [False, True])
def test_self_attention_rope_is_shared_only_within_one_forward(differential):
    from vllm_omni.diffusion.models.stable_audio_3.stable_audio_3_transformer import ContinuousTransformer

    model = ContinuousTransformer(
        dim=64,
        depth=2,
        dim_heads=64,
        num_memory_tokens=1,
        zero_init_branch_outputs=False,
        attn_kwargs={"differential": differential},
    )
    x = torch.randn(2, 7, 64, requires_grad=True)
    tables = []

    def record(module, args, kwargs):
        tables.append(kwargs["self_attn_rope"])

    for layer in model.layers:
        layer.self_attn.register_forward_pre_hook(record, with_kwargs=True)

    previous = None
    for length in (7, 7, 3):
        expected = model(x[:, :length], use_checkpointing=False)
        assert tables == [None, None]
        expected.sum().backward()
        assert torch.isfinite(x.grad).all()
        tables.clear()
        with torch.no_grad():
            actual = model(x[:, :length])
            assert tables[0] is tables[1] and tables[0] is not previous
            assert tables[0][0].shape[0] == length + 1
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            previous = tables[0]
            tables.clear()
            model.rotary_pos_emb.inv_freq.mul_(0.5)


@pytest.mark.parametrize("separate_key_freqs", [False, True])
def test_equal_length_cross_attention_ignores_prepared_self_attention_rope(separate_key_freqs):
    from vllm_omni.diffusion.models.stable_audio_3.stable_audio_3_transformer import Attention

    attention = Attention(64, dim_context=64, zero_init_output=False)
    x, context = torch.randn(2, 1, 5, 64)
    freqs = torch.randn(5, 32)
    key_emb = (freqs * 0.5, 1.0) if separate_key_freqs else None
    unused = torch.full_like(freqs, float("nan"))
    with torch.no_grad():
        kwargs = dict(context=context, rotary_pos_emb=(freqs, 1.0), rotary_pos_emb_k=key_emb)
        expected = attention(x, **kwargs)
        actual = attention(x, self_attn_rope=(unused, unused), **kwargs)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
