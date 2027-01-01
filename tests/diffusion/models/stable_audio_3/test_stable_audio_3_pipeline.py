# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
import math
from types import SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.data import resolve_model_class_name
from vllm_omni.diffusion.models.stable_audio_3.pipeline_stable_audio_3 import (
    StableAudio3Pipeline,
    resolve_checkpoint_root,
    seeded_global_rng,
)
from vllm_omni.diffusion.utils.hf_utils import resolve_native_diffusion_model_class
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
    monkeypatch.setattr(dit, "flash_attn_func", None)
    model = dit.ContinuousTransformer(
        dim=16, depth=2, dim_heads=8, rotary_pos_emb=False, zero_init_branch_outputs=False
    )
    x = torch.randn(1, 4, 16, requires_grad=True)
    expected = model(x)
    expected.sum().backward()
    assert calls == list(model.layers)
    assert x.grad is not None

    calls.clear()
    for mode in (torch.no_grad, torch.inference_mode):
        with mode():
            actual = model(x)
        torch.testing.assert_close(actual, expected.detach(), atol=0, rtol=0)
        assert calls == []


@pytest.mark.parametrize("differential", [False, True])
def test_self_attention_rope_is_shared_only_within_one_forward(differential, monkeypatch):
    from collections import Counter

    from torch.utils._python_dispatch import TorchDispatchMode

    from vllm_omni.diffusion.models.stable_audio_3 import stable_audio_3_transformer as dit

    class CountTrig(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func in (torch.ops.aten.sin.default, torch.ops.aten.cos.default):
                calls[func] += 1
            return func(*args, **(kwargs or {}))

    monkeypatch.setattr(dit, "flash_attn_func", None)
    model = dit.ContinuousTransformer(
        dim=64,
        depth=2,
        dim_heads=64,
        num_memory_tokens=1,
        zero_init_branch_outputs=False,
        attn_kwargs={"differential": differential},
    )
    x = torch.randn(2, 7, 64, requires_grad=True)
    for length in (7, 7, 3):
        expected = model(x[:, :length], use_checkpointing=False)
        expected.sum().backward()
        assert torch.isfinite(x.grad).all()
        with torch.no_grad():
            calls: Counter[torch._ops.OpOverload] = Counter()
            with CountTrig():
                actual = model(x[:, :length])
            assert calls == {torch.ops.aten.sin.default: 1, torch.ops.aten.cos.default: 1}
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            model.rotary_pos_emb.inv_freq.mul_(0.5)


@pytest.mark.parametrize("separate_key_freqs", [False, True])
def test_equal_length_cross_attention_ignores_prepared_self_attention_rope(separate_key_freqs, monkeypatch):
    from vllm_omni.diffusion.models.stable_audio_3 import stable_audio_3_transformer as dit

    monkeypatch.setattr(dit, "flash_attn_func", None)
    attention = dit.Attention(64, dim_context=64, zero_init_output=False)
    x, context = torch.randn(2, 1, 5, 64)
    freqs = torch.randn(5, 32)
    key_emb = (freqs * 0.5, 1.0) if separate_key_freqs else None
    unused = torch.full_like(freqs, float("nan"))
    with torch.no_grad():
        kwargs = dict(context=context, rotary_pos_emb=(freqs, 1.0), rotary_pos_emb_k=key_emb)
        expected = attention(x, **kwargs)
        actual = attention(x, self_attn_rope=(unused, unused), **kwargs)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def _write_model_config(directory, conditioner_type, *, native_layout=True):
    model = {"conditioning": {"configs": [{"id": "prompt", "type": conditioner_type, "config": {}}]}}
    if native_layout:
        model.update(diffusion={}, pretransform={})
    (directory / "model_config.json").write_text(json.dumps({"model": model}))


_ACCEPTED_HUB_IDS = [
    "stabilityai/stable-audio-3-medium",
    "stabilityai/stable-audio-3-small-music",
    "stabilityai/stable-audio-3-small-sfx",
    "StabilityAI/Stable-Audio-3-Medium",
]


@pytest.fixture
def snapshot_calls(tmp_path, monkeypatch):
    calls = []

    class _FakeApi:
        def snapshot_download(self, *, repo_id, revision):
            calls.append((repo_id, revision))
            return str(tmp_path / "snapshot")

    monkeypatch.setattr("vllm_omni.transformers_utils.repo_utils.hf_api", lambda: _FakeApi())
    return calls


@pytest.mark.parametrize("model", _ACCEPTED_HUB_IDS)
def test_bare_hub_id_resolves_and_loads_without_index_files(model, snapshot_calls, tmp_path):
    """The Hub repos have no model_index.json / config.json (#11018); each official
    ID must resolve and load under the spelling startup downloaded, at the requested revision."""
    assert resolve_native_diffusion_model_class(model) == "StableAudio3Pipeline"
    assert resolve_model_class_name(model) == "StableAudio3Pipeline"
    assert resolve_checkpoint_root(model, "abc123") == str(tmp_path / "snapshot")
    assert snapshot_calls == [(model, "abc123")]


def test_local_native_checkpoint_is_detected_by_its_t5gemma_conditioner(tmp_path):
    _write_model_config(tmp_path, "t5gemma")
    assert resolve_native_diffusion_model_class(str(tmp_path)) == "StableAudio3Pipeline"


def test_t5gemma_sidecar_without_native_sa3_layout_is_not_claimed(tmp_path):
    _write_model_config(tmp_path, "t5gemma", native_layout=False)
    assert resolve_native_diffusion_model_class(str(tmp_path)) is None


def test_diffusers_index_wins_over_a_local_sa3_signature(tmp_path):
    # A Diffusers manifest is authoritative even next to an SA3-shaped model_config.json.
    _write_model_config(tmp_path, "t5gemma")
    (tmp_path / "model_index.json").write_text(json.dumps({"_class_name": "StableAudioPipeline"}))
    assert resolve_native_diffusion_model_class(str(tmp_path)) is None
    assert resolve_model_class_name(str(tmp_path)) == "StableAudioPipeline"


def test_local_dir_spelled_like_a_hub_id_is_read_as_a_directory(tmp_path, monkeypatch):
    # A relative path that matches an official Hub ID must not bypass the local manifest.
    model_dir = tmp_path / "stabilityai" / "stable-audio-3-medium"
    model_dir.mkdir(parents=True)
    (model_dir / "model_index.json").write_text(json.dumps({"_class_name": "StableAudioPipeline"}))
    monkeypatch.chdir(tmp_path)
    model = "stabilityai/stable-audio-3-medium"
    assert resolve_native_diffusion_model_class(model) is None
    assert resolve_model_class_name(model) == "StableAudioPipeline"


def test_other_native_stability_checkpoints_are_not_claimed(tmp_path):
    # Stable Audio Open also ships model_config.json, but conditions on T5.
    _write_model_config(tmp_path, "t5")
    assert resolve_native_diffusion_model_class(str(tmp_path)) is None
    (tmp_path / "model_config.json").write_text("{not json")
    assert resolve_native_diffusion_model_class(str(tmp_path)) is None
    assert resolve_native_diffusion_model_class("stabilityai/stable-audio-open-1.0") is None


def test_checkpoint_root_keeps_local_dirs_and_other_ids_unchanged(snapshot_calls, tmp_path):
    local = str(tmp_path) + "/"
    assert resolve_checkpoint_root(local) == local
    assert snapshot_calls == []
    # A fork selected with --model-class-name is passed through as given.
    resolve_checkpoint_root("someone/sa3-finetune", None)
    assert snapshot_calls == [("someone/sa3-finetune", None)]
