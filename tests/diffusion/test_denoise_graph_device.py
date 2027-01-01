# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Denoise-graph runners against real device graphs (CUDA graphs / XPU graphs)."""

import gc
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.data import AttentionConfig
from vllm_omni.diffusion.diffusion_kv.config import DiffusionKVCacheMode
from vllm_omni.diffusion.graph import build_denoise_graph_runner, invalidate_denoise_graphs
from vllm_omni.diffusion.models.flux3.pipeline_flux3 import Flux3Pipeline
from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


def _graph_config() -> SimpleNamespace:
    return SimpleNamespace(
        diffusion_use_graph=True,
        enforce_eager=False,
        diffusion_kv_mode=DiffusionKVCacheMode.DENSE_LEGACY,
        diffusion_attention_schedule=None,
        diffusion_graph_release_after_denoise=False,
        diffusion_kv_cache_dtype=None,
        diffusion_kv_cache_skip_step_indices=None,
        diffusion_attention_config=AttentionConfig(),
        cache_backend="none",
        enable_cpu_offload=False,
        enable_layerwise_offload=False,
        parallel_config=SimpleNamespace(pipeline_parallel_size=1, data_parallel_size=1),
    )


@hardware_test(res={"cuda": "L4", "rocm": "MI325"})
@torch.inference_mode()
def test_flux3_flow_map_replays_changed_inputs_and_reuses_shapes():
    class Transformer(nn.Module):
        def forward(self, **kwargs):
            x = kwargs["x_image"]
            t = kwargs["x_image_timesteps"].unsqueeze(-1)
            ref = kwargs["timesteps_ref"].view(-1, 1, 1)
            ctx = kwargs["ctx"].mean().to(x.dtype)
            return {"x_image": x * 0.5 + t + ref + ctx}

    @contextmanager
    def progress_bar(*, total):
        yield SimpleNamespace(update=lambda: None)

    device = torch.device(current_omni_platform.device_type, 0)
    pipe = object.__new__(Flux3Pipeline)
    nn.Module.__init__(pipe)
    pipe.od_config = _graph_config()
    pipe.od_config.dtype = torch.float32
    pipe.transformer = Transformer().to(device)
    pipe.progress_bar = progress_bar
    runner = build_denoise_graph_runner(pipe.od_config, pipe._denoise_graph_forward, "flux3-test")
    assert runner is not None
    for i, rows in enumerate((4, 4, 6, 4)):
        x = torch.full((1, rows, 8), float(i + 1), device=device)
        ids = torch.zeros(1, rows, 4, device=device)
        text = (torch.full((1, 2, 8), float(i), device=device), None, None, None)
        steps = torch.tensor([1.0, 0.7, 0.3, 0.0], device=device)
        pipe._denoise_graph_runner = None
        expected = pipe._diffuse_flow_map(x, ids, text=text, timesteps=steps)
        pipe._denoise_graph_runner = runner
        actual = pipe._diffuse_flow_map(x, ids, text=text, timesteps=steps)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    stats = runner.stats()
    assert runner.enabled
    assert (stats["captures"], stats["eager_calls"]) == (2, 0)
    assert stats["replays"] >= 10

    model_runner = object.__new__(DiffusionModelRunner)
    model_runner.pipeline = pipe
    model_runner.release_captured_graphs()
    assert runner.num_graphs == 0
    captures_before = runner.stats()["captures"]
    pipe._diffuse_flow_map(x, ids, text=text, timesteps=steps)
    assert runner.num_graphs == 1
    assert runner.stats()["captures"] == captures_before + 1


@hardware_test(res={"cuda": "L4", "xpu": "B60", "rocm": "MI325"})
@torch.inference_mode()
def test_step_replay_matches_eager_across_shapes_and_invalidation(request: pytest.FixtureRequest):
    was_gc_enabled = gc.isenabled()
    request.addfinalizer(gc.enable if was_gc_enabled else gc.disable)
    gc.enable()
    device = torch.device(current_omni_platform.device_type, 0)
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(256, 512), nn.GELU(), nn.Linear(512, 256)).to(device, torch.bfloat16)
    captured_gc_states: list[bool] = []

    def step(*, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        if current_omni_platform.is_graph_capturing():
            captured_gc_states.append(gc.isenabled())
        return model(x) * t

    runner = build_denoise_graph_runner(_graph_config(), step, "device")
    assert runner is not None

    # Three shapes through the two-graph LRU, then back to the first; then the
    # LoRA-style invalidation, after which the next step recaptures.
    for rows in (64, 96, 128, 64, 64):
        x = torch.randn(rows, 256, device=device, dtype=torch.bfloat16)
        t = torch.rand(1, device=device, dtype=torch.bfloat16)
        torch.testing.assert_close(runner(x=x, t=t), step(x=x, t=t), rtol=0, atol=0)
    invalidate_denoise_graphs("test")
    assert runner.num_graphs == 0
    x = torch.randn(64, 256, device=device, dtype=torch.bfloat16)
    t = torch.rand(1, device=device, dtype=torch.bfloat16)
    torch.testing.assert_close(runner(x=x, t=t), step(x=x, t=t), rtol=0, atol=0)

    stats = runner.stats()
    assert runner.enabled
    assert (stats["captures"], stats["eager_calls"]) == (5, 0)
    assert len(captured_gc_states) == stats["captures"]
    assert not any(captured_gc_states)
    assert gc.isenabled()


@hardware_test(res={"cuda": "L4", "xpu": "B60", "rocm": "MI325"})
@torch.inference_mode()
def test_tensor_only_inside_nested_dict_is_captured_and_replayed():
    device = torch.device(current_omni_platform.device_type, 0)
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(256, 512), nn.GELU(), nn.Linear(512, 256)).to(device, torch.bfloat16)

    # The step's only tensor sits two dicts deep; every top-level argument is a container or a primitive.
    def step(*, cond: dict, scale: float) -> torch.Tensor:
        return model(cond["inputs"]["x"]) * scale

    runner = build_denoise_graph_runner(_graph_config(), step, "nested")
    assert runner is not None

    outputs = []
    for rows in (64, 64, 96):
        cond = {"inputs": {"x": torch.randn(rows, 256, device=device, dtype=torch.bfloat16)}}
        out = runner(cond=cond, scale=0.5)
        torch.testing.assert_close(out, step(cond=cond, scale=0.5), rtol=0, atol=0)
        outputs.append(out)
    # The second call replays the first graph, so it must read the new nested values, not the captured ones.
    assert not torch.equal(outputs[0], outputs[1])

    stats = runner.stats()
    assert runner.enabled
    assert (stats["captures"], stats["replays"], stats["eager_calls"]) == (2, 3, 0)
