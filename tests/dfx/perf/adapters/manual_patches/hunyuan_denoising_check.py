# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exercise the installed Hunyuan sampling expressions without loading accelerator-only model code."""

import ast
from pathlib import Path

import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

sglang = pytest.importorskip("sglang")


@pytest.fixture(scope="module")
def hunyuan_sampling_expressions():
    runtime = Path(sglang.__file__).parent / "multimodal_gen/runtime"
    pipeline = runtime / "pipelines/hunyuan_image3.py"
    stage = runtime / "pipelines_core/stages/model_specific_stages/hunyuan_image3/ar_stage.py"
    # Importing the pipeline also imports the accelerator model. Isolate the two
    # expressions owned by Hunyuan, retaining the installed constructor kwargs
    # and any post-step casts. The scheduler itself runs normally on CPU.
    (constructor,) = (
        node
        for node in ast.walk(ast.parse(pipeline.read_text()))
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "FlowMatchEulerDiscreteScheduler"
    )
    (update,) = (
        node.value
        for node in ast.walk(ast.parse(stage.read_text()))
        if isinstance(node, ast.Assign)
        and any(
            isinstance(child, ast.Call) and ast.unparse(child.func) == "scheduler.step"
            for child in ast.walk(node.value)
        )
    )
    return compile(ast.Expression(constructor), str(pipeline), "eval"), compile(
        ast.Expression(update), str(stage), "eval"
    )


@pytest.mark.parametrize("steps", [1, 2, 8, 50])
def test_instruct_euler_trajectory(hunyuan_sampling_expressions, steps):
    import torch
    from sglang.multimodal_gen.runtime.models.schedulers.scheduling_flow_match_euler_discrete import (
        FlowMatchEulerDiscreteScheduler,
    )

    constructor, update = hunyuan_sampling_expressions
    scheduler = eval(
        constructor, {"FlowMatchEulerDiscreteScheduler": FlowMatchEulerDiscreteScheduler, "flow_shift": 3.0}
    )
    scheduler.set_timesteps(steps, device="cpu")
    # FlowMatchDiscreteScheduler in Instruct checkpoint 2ec2c78, shift=3, reverse Euler.
    grid = torch.linspace(1.0, 0.0, steps + 1)
    sigmas = 3 * grid / (1 + 2 * grid)
    torch.testing.assert_close(scheduler.timesteps, 1000 * sigmas[:-1], rtol=0, atol=1e-4)
    torch.testing.assert_close(scheduler.sigmas, sigmas, rtol=0, atol=1e-7)

    latents = torch.tensor([0.25, -0.5, 1.0], dtype=torch.bfloat16)
    expected = latents.float()
    for index, t in enumerate(scheduler.timesteps):
        pred = 0.27 * latents.float() + torch.sin(t / 1000) + 0.004
        expected_pred = 0.27 * expected + torch.sin(sigmas[index]) + 0.004
        expected = expected + (sigmas[index + 1] - sigmas[index]) * expected_pred
        # The unpatched 0.5.23 stage uses the entering latent dtype for its cast.
        latents = eval(
            update, {"scheduler": scheduler, "pred": pred, "t": t, "latents": latents, "latent_dtype": latents.dtype}
        )
        torch.testing.assert_close(latents, expected, rtol=0, atol=1e-6)
