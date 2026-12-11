# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""GR00T's denoising step replayed as a device graph must match eager.

The action head here is the real one at toy size with random weights, so no checkpoint is needed.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from transformers.feature_extraction_utils import BatchFeature

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.models.gr00t import pipeline_gr00t
from vllm_omni.diffusion.models.gr00t.configs.gr00t_n1d7 import Gr00tN1d7Config
from vllm_omni.diffusion.models.gr00t.modeling.gr00t_n1d7 import Gr00tN1d7ActionHead
from vllm_omni.diffusion.models.gr00t.pipeline_gr00t import Gr00tN1d7Pipeline
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]

_DIM = 32
_STEPS = 4
_HORIZON = 8
_ACTION_DIM = 6
_RTC = {"action_horizon": _HORIZON, "rtc_overlap_steps": 4, "rtc_frozen_steps": 2, "rtc_ramp_rate": 3.0}


def _tiny_head(device: torch.device, dtype: torch.dtype, *, alternate: bool = True) -> Gr00tN1d7ActionHead:
    torch.manual_seed(0)
    config = Gr00tN1d7Config(
        backbone_embedding_dim=_DIM,
        hidden_size=_DIM,
        input_embedding_dim=_DIM,
        max_state_dim=5,
        max_action_dim=_ACTION_DIM,
        action_horizon=_HORIZON,
        max_seq_len=16,
        max_num_embodiments=3,
        num_inference_timesteps=_STEPS,
        use_alternate_vl_dit=alternate,
        diffusion_model_cfg={
            "positional_embeddings": None,
            "num_layers": 4,
            "num_attention_heads": 2,
            "attention_head_dim": _DIM // 2,
            "norm_type": "ada_norm",
            "output_dim": _DIM,
            "interleave_self_attention": True,
        },
    )
    return Gr00tN1d7ActionHead(config).to(device, dtype).eval()


def _predict(
    head: Gr00tN1d7ActionHead,
    *,
    tokens: int,
    seed: int,
    options: dict[str, Any] | None = None,
    rtc: bool = False,
) -> torch.Tensor:
    """One action request; everything a request can change is derived from ``seed``."""
    param = next(head.parameters())
    rng = torch.Generator().manual_seed(seed)

    def rand(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=rng).to(param.device, param.dtype)

    image_mask = torch.zeros(1, tokens, dtype=torch.bool, device=param.device)
    image_mask[:, 1 + seed % 3 : tokens - 2] = True
    attention_mask = torch.ones_like(image_mask)
    attention_mask[:, : seed % 2] = False
    action_input = {
        "state": rand(1, 1, head.config.max_state_dim),
        "embodiment_id": torch.tensor([seed % 3], device=param.device),
    }
    options = {"generator": torch.Generator(param.device).manual_seed(seed), **(options or {})}
    if rtc:
        action_input["action"] = rand(1, _HORIZON, _ACTION_DIM)
        options.update(_RTC)
    return head.get_action(
        BatchFeature(
            data={
                "backbone_features": rand(1, tokens, _DIM),
                "image_mask": image_mask,
                "backbone_attention_mask": attention_mask,
            }
        ),
        BatchFeature(data=action_input),
        options,
    )["action_pred"]


class _HeadPolicy:
    """Stand in for ``Gr00tPolicy``: runs the tiny head on inputs picked by ``robot_obs['state']``."""

    def __init__(self, *, device: torch.device, **_: Any) -> None:
        device = torch.device(device)
        dtype = torch.float32 if device.type == "cpu" else torch.bfloat16
        self.model = SimpleNamespace(action_head=_tiny_head(device, dtype))
        self.language_key = "language"
        self.embodiment_tag = SimpleNamespace(value="tiny")
        self.modality_configs = {
            "video": SimpleNamespace(delta_indices=[0], modality_keys=["cam"]),
            "state": SimpleNamespace(delta_indices=[0], modality_keys=["request"]),
        }
        stats = {"tiny": {"state": {"request": {"dim": 2, "mean": np.array([12.0, 0.0])}}}}
        self.processor = SimpleNamespace(state_action_processor=SimpleNamespace(norm_params=stats))
        self.seen_options: list[dict[str, Any] | None] = []

    def get_action(self, obs: dict[str, Any], options: dict[str, Any] | None = None):
        self.seen_options.append(options)
        tokens, seed = (int(value) for value in np.ravel(obs["state"]["request"]))
        actions = _predict(self.model.action_head, tokens=tokens, seed=seed, options=options)
        return {"arm": actions.float().cpu().numpy()}, {}


def _pipeline(monkeypatch: pytest.MonkeyPatch, **config: Any) -> Gr00tN1d7Pipeline:
    monkeypatch.setattr(pipeline_gr00t, "Gr00tPolicy", _HeadPolicy)
    return Gr00tN1d7Pipeline(
        od_config=OmniDiffusionConfig(
            model="nvidia/GR00T-N1.7-3B", model_config={"embodiment_tag": "LIBERO_PANDA"}, **config
        )
    )


def _serve(pipeline: Gr00tN1d7Pipeline, *, tokens: int, seed: int) -> np.ndarray:
    robot_obs = {"state": {"request": np.array([tokens, seed])}, "prompt": "pick the cube"}
    output = pipeline.forward(
        OmniDiffusionRequest(
            prompt="pick",
            request_id="req",
            sampling_params=OmniDiffusionSamplingParams(extra_args={"robot_obs": robot_obs}, seed=seed),
        )
    )
    assert output.error is None
    return output.output["actions"]["arm"]


@pytest.mark.cpu
@pytest.mark.parametrize("alternate", [True, False])
@torch.inference_mode()
def test_runner_gets_every_step_and_its_result_is_used(alternate):
    head = _tiny_head(torch.device("cpu"), torch.float32, alternate=alternate)
    timesteps: list[int] = []

    def runner(**kwargs: Any) -> torch.Tensor:
        timesteps.append(int(kwargs["timestep"]))
        return head.denoise_step(**kwargs)

    eager = _predict(head, tokens=12, seed=1)
    assert torch.equal(_predict(head, tokens=12, seed=1, options={"denoise_graph_runner": runner}), eager)
    assert timesteps == [0, 250, 500, 750]

    frozen = _predict(head, tokens=12, seed=1, options={"denoise_graph_runner": lambda **kwargs: kwargs["actions"]})
    assert not torch.equal(frozen, eager)


@pytest.mark.cpu
def test_pipeline_hands_the_runner_to_requests_only_when_it_has_one(monkeypatch):
    pipeline = _pipeline(monkeypatch)
    assert pipeline._denoise_graph_runner is None
    eager = _serve(pipeline, tokens=12, seed=1)
    assert "denoise_graph_runner" not in pipeline.policy.seen_options[-1]

    calls: list[dict[str, Any]] = []

    class _Runner:
        num_graphs = 0

        def __call__(self, **kwargs: Any) -> torch.Tensor:
            calls.append(kwargs)
            return pipeline._denoise_graph_forward(**kwargs)

    pipeline._denoise_graph_runner = _Runner()
    np.testing.assert_array_equal(_serve(pipeline, tokens=12, seed=1), eager)
    assert len(calls) == _STEPS

    # The compile warm-up must run every module's Python code, so it never replays.
    pipeline._warmup_compile()
    assert len(calls) == _STEPS


@hardware_test(res={"cuda": "L4"})
@torch.inference_mode()
def test_replay_matches_eager_across_requests(monkeypatch):
    """New noise, state, masks, embodiment and RTC inputs replay one graph; a new token count captures another."""
    pipeline = _pipeline(monkeypatch, diffusion_use_graph=True)
    runner = pipeline._denoise_graph_runner
    assert runner is not None
    head = pipeline.policy.model.action_head
    assert next(head.parameters()).device.type == current_omni_platform.device_type

    requests = [(12, 0, False), (12, 1, False), (12, 2, True), (15, 3, False), (12, 4, True)]
    for tokens, seed, rtc in requests:
        eager = _predict(head, tokens=tokens, seed=seed, rtc=rtc)
        graphed = _predict(head, tokens=tokens, seed=seed, rtc=rtc, options={"denoise_graph_runner": runner})
        torch.testing.assert_close(graphed, eager, rtol=0, atol=0)

    stats = runner.stats()
    assert runner.enabled
    assert (stats["captures"], stats["replays"], stats["eager_calls"]) == (2, len(requests) * _STEPS, 0)


@hardware_test(res={"cuda": "L4"})
@pytest.mark.parametrize("granularity", ["regional", "full"])
def test_graph_replays_the_compiled_action_head(monkeypatch, granularity):
    """Compile at startup, then capture: every target is compiled, and replay equals the compiled step."""
    pipeline = _pipeline(monkeypatch, diffusion_use_graph=True, diffusion_compile_granularity=granularity)
    runner = pipeline._denoise_graph_runner
    assert runner is not None

    pipeline.setup_compile()
    assert runner.stats()["captures"] == 0

    for tokens, seed in [(12, 1), (12, 2), (15, 3)]:
        graphed = _serve(pipeline, tokens=tokens, seed=seed)
        pipeline._denoise_graph_runner = None
        compiled = _serve(pipeline, tokens=tokens, seed=seed)
        pipeline._denoise_graph_runner = runner
        np.testing.assert_array_equal(graphed, compiled)

    stats = runner.stats()
    assert runner.enabled
    assert (stats["captures"], stats["eager_calls"]) == (2, 0)


@hardware_test(res={"cuda": "L4"})
def test_release_after_denoise_drops_the_graphs(monkeypatch):
    pipeline = _pipeline(monkeypatch, diffusion_use_graph=True, diffusion_graph_release_after_denoise=True)
    runner = pipeline._denoise_graph_runner

    first = _serve(pipeline, tokens=12, seed=1)
    assert runner.num_graphs == 0
    np.testing.assert_array_equal(_serve(pipeline, tokens=12, seed=1), first)
    assert runner.stats()["captures"] == 2
