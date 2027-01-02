# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# SPDX-FileCopyrightText: Copyright (c) 2026 Alibaba Group Holding Limited.
"""CPU tests for SparkStreamer-H3 stage resolution and 4-step SGF sampling."""

from __future__ import annotations

import pytest
import torch

from vllm_omni.diffusion.models.sparkstreamer_h3 import pipeline as stage_spec

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


class _Adapter:
    def __init__(self, kind: str, *, rola: bool = False, sgf_plus: bool = False):
        self.kind = kind
        self.rola_contract = {"version": "h3-rola.v2", "config": {}} if rola else None
        self.sgf_plus = {"version": "h3-sgf-plus.v1", "config": {}} if sgf_plus else None


SGF = _Adapter("stage2")
SGF_PLUS = _Adapter("stage2", rola=True, sgf_plus=True)
UNSUPPORTED = _Adapter("stage1r")


def test_auto_follows_the_manifest():
    assert stage_spec.resolve(adapter=SGF).stage == "5"
    assert stage_spec.resolve(adapter=SGF_PLUS).stage == "6"
    assert stage_spec.resolve(adapter=None).stage == "5"
    assert stage_spec.resolve(adapter=None, has_writer=True).stage == "6"
    assert stage_spec.resolve("5", adapter=None).stage == "5"
    assert stage_spec.resolve("6", adapter=None, has_writer=True).stage == "6"
    for stage, adapter in (("5", SGF), ("6", SGF_PLUS)):
        spec = stage_spec.resolve(stage, adapter=adapter)
        assert (spec.sampler, spec.steps, spec.final) == ("sgf", 4, True)


@pytest.mark.parametrize(
    ("stage", "adapter"),
    [
        ("2", SGF),
        ("5", SGF_PLUS),
        ("6", SGF),
        ("6", None),
        ("auto", UNSUPPORTED),
    ],
)
def test_refuses_incompatible_stage_or_adapter(stage, adapter):
    with pytest.raises(ValueError):
        stage_spec.resolve(stage, adapter=adapter)


@pytest.mark.parametrize("steps", [1, 8, True])
def test_refuses_non_four_step_sgf_count(steps):
    with pytest.raises(ValueError):
        stage_spec.resolve("5", steps=steps, adapter=SGF)


def test_four_step_sgf_schedule_and_sample_chunk():
    video_t = stage_spec.stage2_timesteps()
    audio_t = stage_spec.stage2_audio_timesteps()
    assert torch.allclose(1.0 - video_t, torch.tensor([1.0, 0.97297299, 0.92307693, 0.8]), atol=1e-7)
    assert torch.allclose(1.0 - audio_t, torch.tensor([1.0, 0.9, 0.75, 0.5]), atol=1e-7)

    target = torch.randn(1, 24, 5, 2, 2, generator=torch.Generator().manual_seed(5))
    noise = torch.randn(1, 24, 5, 2, 2, generator=torch.Generator().manual_seed(7))
    seen: list[float] = []

    def forward(current: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        seen.append(float(time))
        return (target - current) / (1.0 - time)

    committed: dict[str, object] = {}

    def commit(clean: torch.Tensor, time: torch.Tensor) -> None:
        committed["latent"] = clean
        committed["time"] = float(time)

    out = stage_spec.sample_chunk(
        forward,
        noise,
        commit=commit,
        generator=torch.Generator().manual_seed(11),
        chunk_index=1,
        relay_steps=2,
    )
    assert len(seen) == 4
    assert torch.allclose(out, target, atol=1e-5)
    assert torch.allclose(committed["latent"], target, atol=1e-5)  # type: ignore[arg-type]
    assert committed["time"] == 1.0
