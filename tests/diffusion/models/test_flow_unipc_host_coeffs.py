# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""FlowUniPCMultistepScheduler keeps its step coefficients on the host.

The UniPC coefficients (sigmas, lambdas, rks, rhos) are scalars. Computing them
on the sample's device and reading them back makes every step wait for the
device. The test runs the scheduler on ``meta`` tensors under a dispatch mode
and checks that no coefficient-sized tensor is created on the sample's device
and that nothing is copied from it to the host.
"""

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

from vllm_omni.diffusion.models.schedulers import FlowUniPCMultistepScheduler

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]

SHAPE = (1, 4, 2, 8, 8)
NUMEL = 4 * 2 * 8 * 8


class _DeviceTraffic(TorchDispatchMode):
    """Record small tensors made on the sample's (meta) device and copies from it to the CPU."""

    def __init__(self) -> None:
        super().__init__()
        self.small_on_device: list[str] = []
        self.device_to_host: list[str] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        ins = [t for t in tree_leaves((args, kwargs)) if isinstance(t, torch.Tensor)]
        outs = [t for t in tree_leaves(out) if isinstance(t, torch.Tensor)]
        if any(t.device.type == "meta" and t.numel() < NUMEL for t in outs):
            self.small_on_device.append(str(func))
        if any(t.device.type == "meta" for t in ins) and any(t.device.type == "cpu" for t in outs):
            self.device_to_host.append(str(func))
        return out


def _run(
    scheduler: FlowUniPCMultistepScheduler,
    steps: int,
    device: str,
    dtype: torch.dtype,
    skip_last: bool = False,
) -> torch.Tensor:
    scheduler.set_timesteps(steps, device="cpu", shift=5.0)
    gen = torch.Generator().manual_seed(0)
    latents = torch.randn(SHAPE, generator=gen).to(device=device, dtype=dtype)
    outputs = [torch.randn(SHAPE, generator=gen).to(device=device, dtype=dtype) for _ in range(steps)]
    timesteps = scheduler.timesteps[:-1] if skip_last else scheduler.timesteps
    for t, model_output in zip(timesteps, outputs):
        latents = scheduler.step(model_output, t, latents, return_dict=False)[0]
    return latents


@pytest.mark.parametrize("solver_order", [1, 2, 3])
@pytest.mark.parametrize("predict_x0", [True, False])
def test_step_coefficients_stay_on_the_host(solver_order: int, predict_x0: bool) -> None:
    # Order 3 exercises the linear solve for rhos; order 2 the fixed rhos_p.
    scheduler = FlowUniPCMultistepScheduler(solver_order=solver_order, predict_x0=predict_x0)
    with _DeviceTraffic() as traffic:
        out = _run(scheduler, steps=6, device="meta", dtype=torch.bfloat16)
    assert (out.device.type, out.shape, out.dtype) == ("meta", SHAPE, torch.bfloat16)
    assert traffic.small_on_device == []
    assert traffic.device_to_host == []


@pytest.mark.parametrize("solver_order", [1, 2, 3])
@pytest.mark.parametrize("predict_x0", [True, False])
def test_step_coefficients_ignore_the_default_device(solver_order: int, predict_x0: bool) -> None:
    # Callers may step the scheduler under an accelerator default-device context; the
    # coefficient factories must still build on the CPU (meta stands in for the accelerator).
    scheduler = FlowUniPCMultistepScheduler(solver_order=solver_order, predict_x0=predict_x0)
    scheduler.set_timesteps(6, device="cpu", shift=5.0)
    gen = torch.Generator().manual_seed(0)
    latents = torch.randn(SHAPE, generator=gen).to(device="meta", dtype=torch.bfloat16)
    outputs = [torch.randn(SHAPE, generator=gen).to(device="meta", dtype=torch.bfloat16) for _ in range(6)]
    with torch.device("meta"), _DeviceTraffic() as traffic:
        for t, model_output in zip(scheduler.timesteps, outputs):
            latents = scheduler.step(model_output, t, latents, return_dict=False)[0]
    assert (latents.device.type, latents.shape, latents.dtype) == ("meta", SHAPE, torch.bfloat16)
    assert traffic.small_on_device == []
    assert traffic.device_to_host == []


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("solver_order", [2, 3])
@pytest.mark.parametrize("predict_x0", [True, False])
def test_cpu_steps_keep_dtype_and_stay_finite(dtype: torch.dtype, solver_order: int, predict_x0: bool) -> None:
    scheduler = FlowUniPCMultistepScheduler(solver_order=solver_order, predict_x0=predict_x0)
    # With predict_x0=False the final step targets sigma=0, where lambda = log(alpha) - log(sigma)
    # is infinite and the update is NaN (same on main); check every step before it instead.
    out = _run(scheduler, steps=12, device="cpu", dtype=dtype, skip_last=not predict_x0)
    assert out.dtype == dtype
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("num_terms", [1, 2, 3])
def test_weighted_sum_matches_einsum(num_terms: int, dtype: torch.dtype) -> None:
    from vllm_omni.diffusion.models.schedulers.scheduling_flow_unipc_multistep import _weighted_sum

    gen = torch.Generator().manual_seed(1)
    terms = torch.randn(2, num_terms, 64, 33, generator=gen).to(dtype)
    # rhos are rounded to the sample dtype before use, as in the scheduler
    weights = torch.randn(num_terms, generator=gen).to(dtype)
    expected = torch.einsum("k,bkc...->bc...", weights, terms)
    out = _weighted_sum(weights.tolist(), terms)
    assert out.dtype == dtype
    if dtype in (torch.bfloat16, torch.float16):
        # one rounding of an fp32 accumulation, like the contraction
        torch.testing.assert_close(out, expected, atol=0, rtol=0)
    else:
        torch.testing.assert_close(out, expected)


@pytest.mark.parametrize("default_device", [None, "meta"])
def test_hidream_o1_timesteps_list_keeps_sigmas_on_the_host(default_device: str | None) -> None:
    from vllm_omni.diffusion.models.hidream_o1_image.pipeline_hidream_o1_image import build_hidream_o1_scheduler

    timesteps_list = [999, 875, 750, 500, 250]
    with torch.device(default_device or "cpu"):
        scheduler = build_hidream_o1_scheduler(num_inference_steps=5, device="meta", timesteps_list=timesteps_list)
    assert scheduler.timesteps.device.type == "meta"
    assert (scheduler.sigmas.device.type, scheduler.sigmas.dtype) == ("cpu", torch.float32)
    expected = torch.tensor([t / 1000.0 for t in timesteps_list] + [0.0], dtype=torch.float32)
    assert torch.equal(scheduler.sigmas, expected)
