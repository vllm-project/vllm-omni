# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Exercise native policy forwarding with a deterministic production sampler."""

from types import SimpleNamespace

import pytest
import torch

from tests.diffusion.models.cosmos3.test_cosmos3_pipeline import (
    TestForwardRouting as ForwardRouting,
)
from tests.diffusion.models.cosmos3.test_cosmos3_pipeline import (
    _make_cosmos3_pipeline,
    make_request_batch,
    make_sampling_params,
)
from tests.diffusion.models.cosmos3.test_has_pipeline import Harness
from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3 import Cosmos3OmniDiffusersPipeline
from vllm_omni.entrypoints.openai.protocol.videos import VideoGenerationRequest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def run_policy(
    *,
    return_video=None,
    seed=0,
    constant=False,
    stream=None,
    raw_action_dim=10,
    profiling=False,
    outputs=1,
    image_batch=1,
    latents=None,
    action_latents=None,
):
    pipeline = _make_cosmos3_pipeline()
    pipeline.transformer = pipeline.transformer.__class__(latent_channel_size=2, action_gen=True, action_dim=64)
    ForwardRouting()._install_forward_stubs(pipeline)
    pipeline.enable_diffusion_pipeline_profiler = profiling
    sampler = Harness()
    pipeline.diffuse = lambda **kwargs: Cosmos3OmniDiffusersPipeline.diffuse(sampler, **kwargs)
    decoded = []

    def decode(latents):
        decoded.append(latents.detach().clone())
        return latents

    pipeline._decode_latents = decode
    extras = {
        "policy_profile": "libero10_native_constant_v1" if constant else "libero10_native_nonstream_v1",
        "action_mode": "policy",
        "action_chunk_size": 16,
        "domain_name": "libero",
        "native_frame_size": [16, 16, 16, 16],
    }
    if raw_action_dim is not None:
        extras["raw_action_dim"] = raw_action_dim
    if stream is not None:
        extras["action_stream"] = stream
    if return_video is not None:
        extras["return_video"] = return_video
    params = make_sampling_params(
        height=16,
        width=16,
        num_frames=17,
        num_inference_steps=10,
        guidance_scale=1.0,
        guidance_scale_provided=True,
        frame_rate=20.0,
        seed=seed,
        latents=latents,
        action_latents=action_latents,
        num_outputs_per_prompt=outputs,
        extra_args=extras,
    )
    request = make_request_batch(
        {
            "prompt": "pick",
            "modalities": ["video"],
            "additional_information": {"preprocessed_image": torch.zeros(image_batch, 3, 16, 16)},
        },
        params,
    )
    return pipeline.forward(request), decoded, sampler.calls


def test_native_policy_honors_supplied_noise_without_changing_conditioning():
    _, reference, _ = run_policy()
    video = torch.zeros_like(reference[0])
    actions = torch.ones(1, 16, 64)
    _, first, calls = run_policy(latents=video, action_latents=actions)
    _, second, _ = run_policy(seed=1, latents=video, action_latents=actions)
    torch.testing.assert_close(first[0], second[0], rtol=0, atol=0)
    torch.testing.assert_close(first[0][:, :, :1], reference[0][:, :, :1])
    assert not torch.equal(first[0], reference[0])
    assert (calls[0][1][..., :10] == 1).all() and (calls[0][1][..., 10:] == 0).all()
    assert (actions == 1).all() and (video == 0).all()


@pytest.mark.parametrize("return_video", [None, True, False])
def test_native_policy_always_returns_full_chunk(return_video):
    result, decoded, calls = run_policy(return_video=return_video)
    full, full_decoded, _ = run_policy()
    payload = result.output["payload"]
    torch.testing.assert_close(payload["actions"], full.output["payload"]["actions"], rtol=0, atol=0)
    assert len(calls) == result.output["metadata"]["actions"]["denoise_steps"] == 10
    assert payload["actions"].shape == (1, 16, 10)
    if return_video is False:
        assert not decoded and "video" not in payload
    else:
        assert len(decoded) == 1
        torch.testing.assert_close(decoded[0], full_decoded[0], rtol=0, atol=0)


@pytest.mark.parametrize("constant", [False, True])
@pytest.mark.parametrize("seed", [-(2**63), -1, 0, 2**32 - 1, 2**32, 2**63 - 1])
def test_native_profiles_accept_public_signed_seed_range(seed, constant):
    public_request = VideoGenerationRequest(prompt="pick", seed=seed)
    result, decoded, _ = run_policy(seed=public_request.seed, constant=constant)
    expected, expected_decoded, _ = run_policy(seed=seed % (2**32), constant=constant)
    torch.testing.assert_close(
        result.output["payload"]["actions"], expected.output["payload"]["actions"], rtol=0, atol=0
    )
    torch.testing.assert_close(decoded[0], expected_decoded[0], rtol=0, atol=0)
    assert torch.isfinite(result.output["payload"]["actions"]).all()


@pytest.mark.parametrize("return_video", [None, True, False])
def test_streamed_full_chunk_matches_final_with_optional_video(monkeypatch, return_video):
    from requests import Session

    events = []

    def post(self, url, *, json, timeout, allow_redirects):
        assert allow_redirects is False
        events.append(json)
        return SimpleNamespace(status_code=200, raise_for_status=lambda: None)

    monkeypatch.setattr(Session, "post", post)
    result, decoded, calls = run_policy(return_video=return_video, stream={"version": 1, "token": "a" * 32})
    indices = [index for event in events for index in event["action_indices"]]
    assert indices == list(range(16))
    actions = [action for event in events for action in event["actions"]]
    torch.testing.assert_close(torch.tensor(actions), result.output["payload"]["actions"][0], rtol=0, atol=0)
    assert len(calls) == 10
    assert events[0]["step"] == 1 and events[-1]["step"] == 10
    assert bool(decoded) == (return_video is not False)


def test_native_policy_defaults_action_dimension():
    implicit, _, _ = run_policy(raw_action_dim=None)
    explicit, _, _ = run_policy(raw_action_dim=10)
    torch.testing.assert_close(
        implicit.output["payload"]["actions"], explicit.output["payload"]["actions"], rtol=0, atol=0
    )


@pytest.mark.parametrize("profiling", [False, True])
def test_disabled_sampler_timing_never_synchronizes(monkeypatch, profiling):
    from vllm_omni.diffusion.models.cosmos3 import pipeline_cosmos3

    monkeypatch.delenv("COSMOS3_EXECUTION_TIMING", raising=False)
    monkeypatch.setattr(pipeline_cosmos3, "sampler_timestamp", lambda device: pytest.fail("timing is disabled"))
    result, _, calls = run_policy(profiling=profiling)
    assert len(calls) == 10
    assert result.output["metadata"]["actions"]["policy_timing"] is None


def test_enabled_sampler_timing_measures_both_boundaries(monkeypatch):
    from vllm_omni.diffusion.models.cosmos3 import pipeline_cosmos3

    timestamps = iter([1.0, 1.25])
    calls = []

    def stamp(device):
        calls.append(device)
        return next(timestamps)

    monkeypatch.setenv("COSMOS3_EXECUTION_TIMING", "1")
    monkeypatch.setattr(pipeline_cosmos3, "sampler_timestamp", stamp)
    result, _, _ = run_policy()
    assert calls == ["cpu", "cpu"]
    timing = result.output["metadata"]["actions"]["policy_timing"]
    assert timing["infer_ms"] == 250
    assert "callback_drain_ms" not in timing
    with pytest.raises(ValueError, match="profiling"):
        run_policy(profiling=True)


@pytest.mark.parametrize("drain_ms", [0, 125])
def test_streaming_sampler_excludes_callback_drain(monkeypatch, drain_ms):
    from requests import Session

    from vllm_omni.diffusion.models.cosmos3 import pipeline_cosmos3
    from vllm_omni.diffusion.models.cosmos3.action_ready_stream import ActionReadyPublisher

    clock = 1.0
    verify = ActionReadyPublisher.verify_complete

    def stamp(device):
        nonlocal clock
        clock += 0.25
        return clock

    def delayed_verify(publisher):
        nonlocal clock
        clock += drain_ms / 1000
        verify(publisher)

    monkeypatch.setenv("COSMOS3_EXECUTION_TIMING", "1")
    monkeypatch.setattr(pipeline_cosmos3, "sampler_timestamp", stamp)
    monkeypatch.setattr(
        pipeline_cosmos3, "time", SimpleNamespace(time=pipeline_cosmos3.time.time, monotonic=lambda: clock)
    )
    monkeypatch.setattr(ActionReadyPublisher, "verify_complete", delayed_verify)
    monkeypatch.setattr(
        Session, "post", lambda *a, **kw: SimpleNamespace(status_code=200, raise_for_status=lambda: None)
    )
    result, _, calls = run_policy(stream={"version": 1, "token": "a" * 32})
    assert len(calls) == 10
    timing = result.output["metadata"]["actions"]["policy_timing"]
    assert timing["infer_ms"] == 250
    assert timing["callback_drain_ms"] == drain_ms


@pytest.mark.parametrize("constant", [False, True])
@pytest.mark.parametrize("return_video", [False, True])
@pytest.mark.parametrize("batch_kind", ["outputs", "image"])
def test_native_profile_rejects_batch_before_preparing_latents(monkeypatch, constant, return_video, batch_kind):
    def unexpected_preparation(*args, **kwargs):
        pytest.fail("Unsupported native batch reached latent preparation")

    monkeypatch.setattr(Cosmos3OmniDiffusersPipeline, "_prepare_action_latents", unexpected_preparation)
    with pytest.raises(ValueError, match="native LIBERO profile requires batch size 1"):
        run_policy(
            constant=constant,
            return_video=return_video,
            outputs=2 if batch_kind == "outputs" else 1,
            image_batch=2 if batch_kind == "image" else 1,
        )


@pytest.mark.parametrize("constant", [False, True])
def test_native_profile_rejects_unexpected_batched_latents(monkeypatch, constant):
    def duplicate_batch(function):
        def prepare(*args, **kwargs):
            return tuple(
                value.repeat(2, *([1] * (value.ndim - 1))) if isinstance(value, torch.Tensor) else value
                for value in function(*args, **kwargs)
            )

        return prepare

    for name in ("_prepare_action_latents", "_prepare_latents_action_video"):
        monkeypatch.setattr(
            Cosmos3OmniDiffusersPipeline, name, duplicate_batch(getattr(Cosmos3OmniDiffusersPipeline, name))
        )
    with pytest.raises(ValueError, match="native LIBERO profile requires batch size 1"):
        run_policy(constant=constant, return_video=False)
