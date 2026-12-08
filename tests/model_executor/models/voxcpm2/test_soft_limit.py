# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Tests for the VAE-decoder-output soft limiter (VLLM_OMNI_SPEECH_SOFT_LIMIT)."""

import pytest
import torch

from vllm_omni.model_executor.models.voxcpm2.voxcpm2_talker import (
    _soft_limit_audio,
    _soft_limit_enabled_from_env,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_samples_below_knee_pass_through_unchanged():
    """Normal speech peaks (0.5-0.85) must be untouched, bit for bit."""
    audio = torch.linspace(-0.85, 0.85, 1000)
    limited = _soft_limit_audio(audio)
    assert torch.equal(limited, audio)


def test_samples_above_knee_are_compressed_toward_ceiling():
    audio = torch.tensor([0.95, -0.95, 1.2, -1.2, 2.0, -2.0])
    limited = _soft_limit_audio(audio)
    # The signal never exceeds the 0.89 ceiling (-1 dBTP), so playback-side
    # inter-sample peaks keep their headroom.
    assert limited.abs().max().item() <= 0.89 + 1e-6
    # Compression is monotonic and sign-preserving: larger inputs never map
    # to smaller outputs (values become nearly equal once the ceiling is
    # reached: 0.95 -> ~0.8895, 1.2 -> ~0.8900, 2.0 -> ~0.8900).
    assert torch.equal(torch.sign(limited), torch.sign(audio))
    assert (limited[0] < limited[2]).item()
    assert (limited[2] <= limited[4]).item()
    assert limited[4].item() == pytest.approx(limited[2].item(), abs=1e-3)
    # Extreme values asymptote just under the ceiling rather than to it.
    assert limited[4].item() == pytest.approx(0.89, abs=1e-3)


def test_onset_spikes_near_full_scale_never_hard_clip():
    """The observed failure mode: batched-decode onsets at 0.98-0.996."""
    onsets = torch.tensor([0.98, 0.99, 0.996, -0.98, -0.99, -0.996])
    limited = _soft_limit_audio(onsets)
    # Beyond the knee the raw sample is tamed below the ceiling; the
    # int16 round-trip therefore preserves, not clips, the shape.
    assert limited.abs().max().item() < 0.98


def test_env_gate_accepts_truthy_and_falsy_spellings(monkeypatch):
    for truthy in ("1", "on", "true", "yes", "anything"):
        monkeypatch.setenv("VLLM_OMNI_SPEECH_SOFT_LIMIT", truthy)
        assert _soft_limit_enabled_from_env() is True
    for falsy in ("0", "false", "no", "off", " OFF ", "No"):
        monkeypatch.setenv("VLLM_OMNI_SPEECH_SOFT_LIMIT", falsy)
        assert _soft_limit_enabled_from_env() is False


def test_env_gate_defaults_to_enabled(monkeypatch):
    monkeypatch.delenv("VLLM_OMNI_SPEECH_SOFT_LIMIT", raising=False)
    assert _soft_limit_enabled_from_env() is True


# -------------------- MRv2 output paths --------------------


def _mrv2_fixtures(monkeypatch: pytest.MonkeyPatch, *, soft_limit: bool):
    """A CPU talker + VoxCPM2ModelState whose VAE decode returns hot samples.

    Mirrors the fixture pattern of test_mrv2_model_state.py: the talker is
    built with ``__new__`` and the base model-state init is stubbed, so only
    the attributes the decode paths read are provided.
    """
    from types import SimpleNamespace

    from torch import nn

    from vllm_omni.model_executor.models.voxcpm2.model_state import VoxCPM2ModelState
    from vllm_omni.model_executor.models.voxcpm2.voxcpm2_talker import (
        VoxCPM2TalkerForConditionalGeneration,
    )
    from vllm_omni.worker_v2.model_states.omni_model_state import OmniModelState

    model = VoxCPM2TalkerForConditionalGeneration.__new__(VoxCPM2TalkerForConditionalGeneration)
    nn.Module.__init__(model)
    model._tts = SimpleNamespace(audio_vae=SimpleNamespace(decode_chunk_size=8))
    model._device = torch.device("cpu")
    model._patch_size = 4
    model._feat_dim = 2
    model._side_dtype = torch.float32
    model._vae_dtype = torch.float32
    model._vae_decode_every = 1
    model._audio_emit_every = 1
    model._n_decode_pad_frames = 12
    model._sample_rate = 48000
    model.config = SimpleNamespace(hidden_size=6)
    model._soft_limit_enabled = soft_limit
    # Stub the VAE so every decoded sample sits beyond the knee (0.996 is the
    # observed hot-onset level): the limiter must tame it when on and leave it
    # bit-identical when off.
    hot = 0.996
    model.tts.audio_vae.decode = lambda inputs, sr_cond=None: torch.full((inputs.shape[0], 96), hot)
    model._run_vae_decode = lambda inputs: torch.full((inputs.shape[0], inputs.shape[-1] * 8), hot)
    model._get_vae_decode_sr_cond = lambda device: None

    def init_base(owner, _config, talker, _cache, _device) -> None:
        owner.model = talker
        owner.scheduler_config = SimpleNamespace(max_num_seqs=1)

    monkeypatch.setattr(OmniModelState, "__init__", init_base)
    state = VoxCPM2ModelState(None, model, None, torch.device("cpu"))
    # CPU fixtures run with per_patch_audio=False, so decode_patch's context
    # buffers (normally created only for per-patch CUDA state) are absent.
    state.latent_context = torch.zeros(1, model._n_decode_pad_frames, model._feat_dim)
    state.latent_context_lengths = torch.zeros(1, dtype=torch.long)
    state.active_slots = torch.ones(1, dtype=torch.bool)
    return model, state, hot


@pytest.mark.parametrize("soft_limit", [True, False])
def test_mrv2_decode_patch_respects_the_soft_limit_switch(monkeypatch, soft_limit):
    model, state, hot = _mrv2_fixtures(monkeypatch, soft_limit=soft_limit)
    patch = torch.rand(1, model._patch_size, model._feat_dim)
    slots = torch.zeros(1, dtype=torch.long)
    valid = torch.ones(1, dtype=torch.bool)

    pcm, _valid = state.decode_patch(slots, valid, patch)

    assert pcm.shape == (1, model._patch_size * 8)
    if soft_limit:
        assert pcm.abs().max().item() <= 0.89
    else:
        assert torch.equal(pcm, torch.full_like(pcm, hot))


@pytest.mark.parametrize("soft_limit", [True, False])
def test_mrv2_decode_ready_slots_respects_the_soft_limit_switch(monkeypatch, soft_limit):
    model, state, hot = _mrv2_fixtures(monkeypatch, soft_limit=soft_limit)

    class _Req:
        request_id = "r1"
        slot_index = 0
        decode_pad_len = 0
        pending_vae_count = 0

    group = [(_Req(), 0, model._patch_size)]
    state.decode_ready_slots(group)

    emitted = state.audio_buffer[0, : state.audio_output_lengths[0]]
    assert emitted.numel() == model._patch_size * 8
    if soft_limit:
        assert emitted.abs().max().item() <= 0.89
    else:
        assert torch.equal(emitted, torch.full_like(emitted, hot))
