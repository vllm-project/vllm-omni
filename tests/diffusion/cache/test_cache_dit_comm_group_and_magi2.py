# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for Cache-DiT comm_group isolation, extended calibrators, custom SCM, and MAGI-2 presets."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from vllm_omni.diffusion.cache.cachedit import backend as cachedit_backend
from vllm_omni.diffusion.cache.cachedit.config import CacheDiTConfig
from vllm_omni.diffusion.cache.cachedit.model_specific import (
    MAGI2_16STEP_SCM_PRESETS,
    _Magi2ModalitySplitCalibrator,
    enable_cache_for_magi2,
)
from vllm_omni.diffusion.data import DiffusionCacheConfig


def test_calibrator_config_supports_foca_hicache_brace_and_plain():
    for cal_type, expected_cls in (
        ("foca", "FoCaCalibratorConfig"),
        ("hicache", "HiCacheCalibratorConfig"),
        ("brace", "BRACECalibratorConfig"),
        ("taylorseer", "TaylorSeerCalibratorConfig"),
        ("plain", "NoneType"),
    ):
        dcfg = DiffusionCacheConfig(
            calibrator_type=cal_type,
            hicache_order=2,
            hicache_sigma=0.45,
            brace_capacity=3,
            brace_gamma=0.75,
        )
        cc = CacheDiTConfig.from_diffusion_config(dcfg).to_calibrator_config()
        assert type(cc).__name__ == expected_cls
        if cal_type == "hicache":
            assert cc.hicache_order == 2
            assert cc.hicache_sigma == pytest.approx(0.45)
        elif cal_type == "brace":
            assert cc.brace_capacity == 3
            assert cc.brace_gamma == pytest.approx(0.75)

    with pytest.raises(ValueError, match="Unsupported calibrator_type"):
        CacheDiTConfig.from_diffusion_config(DiffusionCacheConfig(calibrator_type="invalid")).to_calibrator_config()


def test_cfg_sp_allowed_with_native_comm_group_and_rejected_without():
    fake_sp_pg = object()
    with (
        patch.object(cachedit_backend, "_cfg_parallel_world_size", return_value=2),
        patch("vllm.distributed.get_tensor_model_parallel_world_size", return_value=1),
        patch("vllm_omni.diffusion.distributed.parallel_state.get_sequence_parallel_world_size", return_value=4),
        patch.object(cachedit_backend, "_supports_native_comm_group", return_value=True),
        patch.object(cachedit_backend, "_resolve_replica_comm_group", return_value=fake_sp_pg),
    ):
        cachedit_backend._raise_if_unsupported_cfg_parallel_cache()

    with (
        patch.object(cachedit_backend, "_cfg_parallel_world_size", return_value=2),
        patch("vllm.distributed.get_tensor_model_parallel_world_size", return_value=1),
        patch("vllm_omni.diffusion.distributed.parallel_state.get_sequence_parallel_world_size", return_value=4),
        patch.object(cachedit_backend, "_supports_native_comm_group", return_value=False),
    ):
        with pytest.raises(ValueError, match="does not support CFG parallelism"):
            cachedit_backend._raise_if_unsupported_cfg_parallel_cache()


def test_isolation_flag_clears_when_comm_group_is_scoped():
    cm = SimpleNamespace(_cfg_parallel_only=None)
    transformer = SimpleNamespace(_context_manager=cm)
    with patch.object(cachedit_backend, "_dp_parallel_world_size", return_value=2):
        cachedit_backend._set_cfg_parallel_cache_isolation(transformer, cfg_world_size=2, has_scoped_comm_group=True)
        assert cm._cfg_parallel_only is False

        cachedit_backend._set_cfg_parallel_cache_isolation(transformer, cfg_world_size=1, has_scoped_comm_group=False)
        assert cm._cfg_parallel_only is True


def test_custom_scm_steps_mask_and_bins_refresh():
    mask = list(MAGI2_16STEP_SCM_PRESETS["magi2_s5"])
    dcfg = DiffusionCacheConfig(scm_steps_mask=mask, scm_steps_policy="static")
    dummy_transformer = nn.Identity()
    pipeline = SimpleNamespace(transformer=dummy_transformer)

    with (
        patch.object(cachedit_backend, "_supports_native_comm_group", return_value=True),
        patch.object(cachedit_backend, "_resolve_replica_comm_group", return_value="sp_pg"),
        patch("cache_dit.refresh_context") as mock_refresh,
    ):
        refresh_fn = cachedit_backend._build_cache_context_refresh(dcfg)
        refresh_fn(pipeline, 16, verbose=False)
        assert mock_refresh.call_count == 1
        rcfg = mock_refresh.call_args.kwargs["cache_config"]
        assert rcfg.steps_computation_mask == mask
        assert rcfg.steps_computation_policy == "static"
        assert rcfg.comm_group == "sp_pg"


def test_magi2_modality_split_calibrator_advances_steps_and_extrapolates():
    """Verify mark_step_begin advances step counters so FoCa/HiCache/BRACE differ from 0th-order hold."""
    torch.manual_seed(0)
    n_v, n_a, n_t = 32, 6, 4
    total = n_v + n_a + n_t
    y0 = torch.randn(total, 16, dtype=torch.bfloat16)
    slope = torch.ones(total, 16, dtype=torch.bfloat16) * 0.5

    def run_cal(vmode: str, amode: str) -> torch.Tensor:
        cal = _Magi2ModalitySplitCalibrator(video_mode=vmode, audio_mode=amode, text_mode="plain")
        cal.set_sizes([n_v, n_a, n_t])
        for step in range(4):
            cal.mark_step_begin()
            y = (y0.float() + slope.float() * step).to(torch.bfloat16)
            if step < 3:
                cal.update(y)
            else:
                return cal.approximate()
        raise AssertionError("unreachable")

    pred_plain = run_cal("plain", "plain")
    pred_foca = run_cal("foca", "brace")
    pred_hicache = run_cal("hicache", "foca")

    assert pred_foca.shape == y0.shape and pred_foca.dtype == y0.dtype
    assert pred_hicache.shape == y0.shape and pred_hicache.dtype == y0.dtype
    # Non-trivial extrapolation must diverge from 0th-order hold on both video and audio slices.
    assert (pred_foca[:n_v].float() - pred_plain[:n_v].float()).abs().max().item() > 0.1
    assert (pred_foca[n_v : n_v + n_a].float() - pred_plain[n_v : n_v + n_a].float()).abs().max().item() > 0.1
    assert (pred_hicache[:n_v].float() - pred_plain[:n_v].float()).abs().max().item() > 0.1
    # Text slice stays 0th-order plain.
    assert torch.equal(pred_foca[n_v + n_a :], pred_plain[n_v + n_a :])


def test_enable_cache_for_magi2_resolves_16step_preset_and_binds_mark_step():
    class _FakeLayer(nn.Module):
        def forward(self, hidden_states: torch.Tensor, rope: torch.Tensor, ctx: object) -> torch.Tensor:
            return hidden_states + 0.1

    class _FakeBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_FakeLayer() for _ in range(6)])

        def forward(self, hidden_states: torch.Tensor, rope: torch.Tensor, ctx: object) -> torch.Tensor:
            for layer in self.layers:
                hidden_states = layer(hidden_states, rope, ctx)
            return hidden_states

    block = _FakeBlock()
    pipeline = SimpleNamespace(transformer=SimpleNamespace(block=block))
    dcfg = DiffusionCacheConfig(
        Fn_compute_blocks=2,
        Bn_compute_blocks=2,
        max_warmup_steps=8,
        calibrator_type="hicache",
        modality_audio_calibrator="foca",
        modality_text_calibrator="plain",
        scm_steps_mask_policy="magi2_s5",
    )
    res = enable_cache_for_magi2(pipeline, dcfg)
    res.refresh(pipeline, 16, verbose=False)

    cm = block._context_manager
    ctx_obj = SimpleNamespace(sizes=[16, 4, 2])
    x = torch.randn(22, 8, dtype=torch.bfloat16)
    rope = torch.zeros(1)
    for _ in range(16):
        out = block(x, rope, ctx_obj)
        assert out.shape == x.shape
    # Verify modality-split calibrator saw all 16 step-begin ticks.
    split_cal, _ = cm.get_calibrator()
    assert isinstance(split_cal, _Magi2ModalitySplitCalibrator)
    assert split_cal._steps_seen == 16
