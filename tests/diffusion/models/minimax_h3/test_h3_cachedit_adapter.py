# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""H3 Image Cache-DiT integration without weights or a device dependency."""

import pytest
import torch

from tests.diffusion.models.minimax_h3.test_minimax_h3_image import _make_stub_denoise_pipeline
from vllm_omni.diffusion.cache.cachedit import CacheDiTBackend
from vllm_omni.diffusion.data import DiffusionCacheConfig, OmniDiffusionConfig
from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3_image import MiniMaxH3ImagePipeline

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]

_CONFIG = {"Fn_compute_blocks": 12, "Bn_compute_blocks": 12, "steps_computation_mask": [1, 1, 1, 1, 1, 0]}
_REQUEST = {"num_steps": 6, "has_references": False, "latent_h": 256, "latent_w": 256}


def test_mask_keeps_other_config_arguments_in_place():
    """The H3 option must preserve positional construction for existing cache policies."""
    from inspect import Parameter, signature

    params = signature(DiffusionCacheConfig).parameters
    assert params["steps_computation_mask"].kind is Parameter.KEYWORD_ONLY
    assert DiffusionCacheConfig().steps_computation_mask is None


def _pipeline():
    """Construct an eligible stub with the real pipeline's request admission code."""
    model = torch.nn.Module()
    model.vdn_config = None
    model.blocks = torch.nn.ModuleList(torch.nn.Identity() for _ in range(50))
    pipe = _make_stub_denoise_pipeline(model).eval()
    pipe.num_steps = 6
    pipe.supports_cache_dit = True
    pipe.od_config.cache_backend = "cache_dit"
    pipe.od_config.cache_config = DiffusionCacheConfig.from_dict(_CONFIG)
    return pipe


@torch.no_grad()
def test_backend_controls_scoped_context():
    """A fresh request cannot consume a peer request's packed residual."""
    pipe = _pipeline()
    backend = CacheDiTBackend(pipe.od_config.cache_config)
    original = tuple(pipe.transformer.blocks)
    assert pipe._new_image_residual(**_REQUEST) is None
    backend.enable(pipe)
    backend.refresh(pipe, 6)
    a = pipe._new_image_residual(**_REQUEST)
    b = pipe._new_image_residual(**_REQUEST)
    assert a is not None and b is not None
    assert a._context is not b._context
    assert (a.front_end, a.middle_end, a.reuse_steps) == (11, 37, (5,))
    rows = torch.ones(3, 8, dtype=torch.bfloat16)
    a.record(4, rows, 3 * rows, used_rows=2)
    delta = a._context.get_buffer("Bn_residual")
    assert torch.equal(delta[:2], 2 * rows[:2])
    assert delta[2:].count_nonzero() == 0
    assert b.consume(5, rows) is None
    assert torch.equal(a.consume(5, rows), rows + delta)
    assert a._context.get_buffer("Bn_residual") is None
    backend.refresh(pipe, 1)
    assert pipe._new_image_residual(**_REQUEST) is None
    backend.refresh(pipe, pipe.default_num_inference_steps)
    assert pipe._new_image_residual(**_REQUEST) is not None
    backend.disable(pipe)
    assert pipe._new_image_residual(**_REQUEST) is None
    assert all(a is b for a, b in zip(original, pipe.transformer.blocks, strict=True))


@pytest.mark.parametrize(
    "change",
    [
        {"Fn_compute_blocks": 1},
        {"Fn_compute_blocks": True, "Bn_compute_blocks": 1},
        {"Fn_compute_blocks": 25, "Bn_compute_blocks": 25},
        {"steps_computation_mask": None},
        {"steps_computation_mask": [0, 1, 1, 1, 1, 1]},
        {"steps_computation_mask": [1, 0, 0, 1, 1, 1]},
        {"steps_computation_mask": [1, 1, 1, 1, 1, False]},
        {"steps_computation_mask": [1, 1, 1, 1, 1, 1]},
        {"steps_computation_mask": [1, 1, 0]},
        {"enable_taylorseer": True},
        {"scm_steps_mask_policy": "uniform"},
    ],
)
def test_invalid_cache_policies_fail_closed(change):
    """Do not silently combine a fixed PDD mask with generic cache heuristics."""
    pipe = _pipeline()
    with pytest.raises(ValueError):
        CacheDiTBackend(_CONFIG | change).enable(pipe)
    assert not pipe._reuse_image_residual


@pytest.mark.parametrize(
    "extra",
    [
        {"npu_h3_image_spatial_keep": 0.95},
        {"npu_h3_image_spatial_schedule": [{"steps": [5], "layers": "1-48", "keep": 0.5}]},
        {"npu_h3_image_spatial_schedule": [{"steps": [4], "keep": 0.9}]},
        {"minimax_h3_image_residual_reuse": True},
    ],
)
def test_reject_unvalidated_combinations(extra):
    """Reject active spatial attention and legacy private switches before model loading."""
    cfg = OmniDiffusionConfig(cache_backend="cache_dit", cache_config=_CONFIG, additional_config=extra)
    with pytest.raises(ValueError, match="spatial BSA|steps_computation_mask"):
        MiniMaxH3ImagePipeline._check_cache_options(cfg)
    cfg.additional_config = {"npu_h3_image_spatial_keep": 1.0}
    MiniMaxH3ImagePipeline._check_cache_options(cfg)


@pytest.mark.parametrize("backend,supported", [("cache_dit", True), ("cache_dit", False), ("tea_cache", True)])
def test_runner_honors_cache_dit_opt_in_only(backend, supported, monkeypatch):
    """Keep the registry's exclusion unless both pipeline capability and backend match."""
    from vllm_omni.diffusion.worker import diffusion_model_runner as runner_module

    pipe = _pipeline()
    pipe.supports_cache_dit = supported
    pipe.od_config.model_class_name = "MiniMaxH3ImagePipeline"
    pipe.od_config.cache_backend = backend
    monkeypatch.setattr(runner_module.InteractionCoordinator, "build", lambda *args, **kwargs: None)
    runner = object.__new__(runner_module.DiffusionModelRunner)
    runner.pipeline = pipe
    runner.od_config = pipe.od_config
    runner._install_runtime_services(enable_pec=False, pec_size=0)
    if backend == "cache_dit" and supported:
        assert isinstance(runner.cache_backend, CacheDiTBackend)
        assert pipe._reuse_image_residual
        assert pipe.od_config.cache_backend == "cache_dit"
    else:
        assert runner.cache_backend is None
        assert pipe.od_config.cache_backend is None
        assert not pipe._reuse_image_residual
