# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# SPDX-FileCopyrightText: Copyright (c) 2026 Alibaba Group Holding Limited.
"""CPU contract tests for SparkStreamer-H3 configuration and runtime propagation."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest

from vllm_omni.diffusion.models.sparkstreamer_h3 import attention, quantization, rola, runtime
from vllm_omni.diffusion.models.sparkstreamer_h3.checkpoint import trained_rola_model_config
from vllm_omni.diffusion.models.sparkstreamer_h3.config import (
    SparkStreamerConfig,
    apply_runtime_config,
    reject_removed_switches,
)
from vllm_omni.diffusion.models.sparkstreamer_h3.ops import block_sparse

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def test_model_config_defaults_and_immutability():
    env_before = dict(os.environ)
    default_cfg = SparkStreamerConfig.from_model_config({})
    assert default_cfg.rola_lowrank is True
    assert default_cfg.history_chunks == 5
    assert default_cfg.adaln_offload is False
    assert default_cfg.vae_tiling is False
    assert default_cfg.qat_gemm == "auto"

    false_str_cfg = SparkStreamerConfig.from_model_config({"sparkstreamer_rola_enabled": "false"})
    assert false_str_cfg.rola_enabled is False
    assert false_str_cfg.to_model_config_overrides()["sparkstreamer_rola_enabled"] is False
    assert dict(os.environ) == env_before


def test_removed_switches_fail_fast():
    reject_removed_switches({})
    reject_removed_switches({"sparkstreamer_ptq": False})
    with pytest.raises(ValueError, match="sparkstreamer_ptq"):
        reject_removed_switches({"sparkstreamer_ptq": "kernels"})


def test_apply_runtime_config_propagates_to_submodules_and_resets_cleanly():
    custom = SparkStreamerConfig.from_model_config(
        {
            "sparkstreamer_history_chunks": 3,
            "sparkstreamer_bsa_stages": 3,
            "sparkstreamer_bsa_warps": 8,
            "sparkstreamer_qat_gemm": "emulate",
            "sparkstreamer_rola_lowrank": False,
        }
    )
    try:
        apply_runtime_config(custom)
        assert runtime.HISTORY_CHUNKS == 3
        assert attention._cache_mod.HISTORY_CHUNKS == 3
        assert runtime.kv_window_bytes(1, 10) == runtime.kv_window_bytes(1, 10, chunks=3)
        assert block_sparse._STAGES == 3
        assert block_sparse._WARPS_OVERRIDE == 8
        assert quantization._QAT_GEMM_BACKEND == "emulate"
        assert rola._LOWRANK_ENABLED is False
    finally:
        apply_runtime_config(SparkStreamerConfig())
    assert runtime.HISTORY_CHUNKS == 5
    assert attention._cache_mod.HISTORY_CHUNKS == 5
    assert block_sparse._STAGES == 2
    assert block_sparse._WARPS_OVERRIDE is None
    assert quantization._QAT_GEMM_BACKEND == "auto"
    assert rola._LOWRANK_ENABLED is True


def test_to_model_config_overrides_does_not_clobber_trained_rola_contract():
    raw = {"sparkstreamer_rola_provider": "triton"}
    cfg = SparkStreamerConfig.from_model_config(raw)
    merged = {**raw, **cfg.to_model_config_overrides()}
    assert "sparkstreamer_rola_enabled" not in merged
    assert "sparkstreamer_rola_dense_chunks" not in merged

    adapter = SimpleNamespace(
        rola_contract={
            "version": "h3-rola.v2",
            "config": {"topk_ratio": 0.1, "rank": 128, "block_size": 64, "dense_chunks": 2},
        }
    )
    resolved = trained_rola_model_config(merged, adapter)  # type: ignore[arg-type]
    assert resolved["sparkstreamer_rola_enabled"] is True
    assert resolved["sparkstreamer_rola_dense_chunks"] == 2
    assert resolved["sparkstreamer_rola_provider"] == "triton"
