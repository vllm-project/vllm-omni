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


def run_policy(*, prefix=None, return_video=None, seed=0, constant=False, stream=None):
    pipeline = _make_cosmos3_pipeline()
    pipeline.transformer = pipeline.transformer.__class__(latent_channel_size=2, action_gen=True, action_dim=64)
    ForwardRouting()._install_forward_stubs(pipeline)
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
        "raw_action_dim": 10,
        "domain_name": "libero",
        "native_frame_size": [16, 16, 16, 16],
    }
    if stream is not None:
        extras["action_stream"] = stream
    if prefix is not None:
        extras["early_stop_actions"] = prefix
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
        extra_args=extras,
    )
    request = make_request_batch(
        {
            "prompt": "pick",
            "modalities": ["video"],
            "additional_information": {"preprocessed_image": torch.zeros(1, 3, 16, 16)},
        },
        params,
    )
    return pipeline.forward(request), decoded, sampler.calls


@pytest.mark.parametrize("prefix", [1, 4, 16])
@pytest.mark.parametrize("return_video", [None, True, False])
def test_completed_prefix_preserves_requested_video(prefix, return_video):
    result, decoded, calls = run_policy(prefix=prefix, return_video=return_video)
    full, full_decoded, _ = run_policy()
    payload = result.output["payload"]
    torch.testing.assert_close(payload["actions"], full.output["payload"]["actions"][:, :prefix], rtol=0, atol=0)
    expected_steps = {1: 1, 4: 5, 16: 10}[prefix] if return_video is False else 10
    assert len(calls) == result.output["metadata"]["actions"]["denoise_steps"] == expected_steps
    assert payload["actions"].shape == (1, prefix, 10)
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


@pytest.mark.parametrize("prefix", [1, 4, 16])
@pytest.mark.parametrize("return_video", [None, True, False])
def test_streamed_prefix_matches_final_with_optional_video(monkeypatch, prefix, return_video):
    from requests import Session

    events = []

    def post(self, url, *, json, timeout, allow_redirects):
        assert allow_redirects is False
        events.append(json)
        return SimpleNamespace(status_code=200, raise_for_status=lambda: None)

    monkeypatch.setattr(Session, "post", post)
    result, decoded, calls = run_policy(
        prefix=prefix, return_video=return_video, stream={"version": 1, "token": "a" * 32}
    )
    indices = [index for event in events for index in event["action_indices"]]
    assert indices == list(range(prefix))
    actions = [action for event in events for action in event["actions"]]
    torch.testing.assert_close(torch.tensor(actions), result.output["payload"]["actions"][0], rtol=0, atol=0)
    assert len(calls) == (10 if return_video is not False else {1: 1, 4: 5, 16: 10}[prefix])
    assert bool(decoded) == (return_video is not False)


def test_full_video_without_stream_skips_unused_readiness_transfer(monkeypatch):
    original = torch.Tensor.cpu
    readiness_transfers = []

    def cpu(tensor, *args, **kwargs):
        if tensor.dtype == torch.bool and tensor.shape == (11, 16):
            readiness_transfers.append(tensor.shape)
        return original(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "cpu", cpu)
    run_policy(prefix=1, return_video=True)
    assert not readiness_transfers
    run_policy(prefix=1, return_video=False)
    assert len(readiness_transfers) == 1
