# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import ast
import os
import runpy
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch

from tests.diffusion.models.cosmos3.test_has_pipeline import Harness, denoise


@pytest.fixture(scope="module")
def native_sampler():
    reference = os.environ.get("COSMOS3_FRAMEWORK_ROOT")
    if not reference:
        pytest.skip("Optional native numerical alignment requires explicit COSMOS3_FRAMEWORK_ROOT")
    assert reference is not None
    root = Path(reference)
    path = root / "cosmos_framework/utils/action_euler.py"
    if not path.exists():
        pytest.skip("Set COSMOS3_FRAMEWORK_ROOT to run native numerical alignment")

    namespace = runpy.run_path(str(root / "cosmos_framework/utils/has_schedule.py"))
    namespace.update(
        dataclass=dataclass,
        Callable=Callable,
        ActionTimeSchedule=str,
        progress_bar=lambda iterator, **kwargs: iterator,
    )
    tree = ast.parse(path.read_text())
    nodes: list[ast.stmt] = [node for node in tree.body if isinstance(node, ast.ClassDef | ast.FunctionDef)]
    exec(compile(ast.Module(nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace["ActionEulerSampler"](), namespace["ActionLayout"]


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("schedule", ["has_euler", "constant_euler"])
@pytest.mark.parametrize("count", [1, 4, 16])
def test_native_numerics_and_real_forward_count(native_sampler, device, schedule, count):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    sampler, layout = native_sampler
    calls = []

    def velocity(samples, global_time, action_times):
        times = action_times if action_times is not None else global_time.expand(1, 16)
        actions = samples[0][2:].reshape(16, 64)
        prediction = actions + 1 + times[0, :, None] / 1000
        prediction[:, 10:] = 0
        calls.append(times.clone())
        return [torch.cat([torch.ones(2, device=device), prediction.flatten()])]

    expected = sampler(
        velocity,
        [torch.zeros(2 + 16 * 64, device=device)],
        num_steps=10,
        action_layouts=[layout(offset=2, horizon=16, action_dim=64)],
        schedule=schedule,
        early_stop_actions=count,
    )[0]
    harness = Harness()
    metrics: dict[str, int] = {}
    video, actual = denoise(harness, device=device, schedule=schedule, early_stop=count, metrics=metrics)
    steps = {1: 1, 4: 5, 16: 10}[count] if schedule == "has_euler" else 10
    assert len(harness.calls) == len(calls) == steps
    assert metrics == {"denoise_steps": steps, "requested_denoise_steps": 10}
    torch.testing.assert_close(video.flatten(), expected[:2], rtol=0, atol=0)
    torch.testing.assert_close(actual.flatten(), expected[2:], rtol=0, atol=0)
    _, full = denoise(Harness(), device=device, schedule=schedule)
    torch.testing.assert_close(actual[:, :count], full[:, :count], rtol=0, atol=0)
    assert harness.reset_count == 1


def test_default_scheduler_rejects_early_stop():
    with pytest.raises(ValueError, match="Euler"):
        denoise(Harness(), early_stop=4, schedule="default")


pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize("count", [0, -1, 17, True, 1.5, "4"])
def test_invalid_counts_do_not_run_model(count):
    harness = Harness()
    with pytest.raises(ValueError, match="early_stop_actions"):
        denoise(harness, early_stop=count)
    assert not harness.calls
