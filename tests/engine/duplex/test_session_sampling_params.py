# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Session top_p / top_k reach the duplex stage-0 sampler. Omitted values keep the plugin defaults."""

from __future__ import annotations

import pytest

from vllm_omni.engine.duplex.config import DuplexConfigError, DuplexSessionConfig
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.plugin import _apply_default_scheduler_policy

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _stage0(config: DuplexSessionConfig) -> dict:
    runtime: dict = {}
    _apply_default_scheduler_policy(runtime, config=config, tokenizer=None)
    return runtime["duplex_stage_sampling_params"]["0"]


def test_omitted_truncation_keeps_the_duplex_defaults() -> None:
    params = _stage0(DuplexSessionConfig())
    assert params["top_p"] == 0.8
    assert params["top_k"] == 20
    assert params["temperature"] == 0.7


def test_session_truncation_overrides_the_duplex_defaults() -> None:
    config = DuplexSessionConfig.from_realtime({"temperature": 1.2, "top_p": 1.0, "top_k": 100})
    params = _stage0(config)
    assert params["temperature"] == 1.2
    assert params["top_p"] == 1.0
    assert params["top_k"] == 100


def test_capture_flush_waits_out_the_last_note() -> None:
    from vllm_omni.engine.duplex.session.runner import capture_flush_status

    assert capture_flush_status(1, 1, elapsed=0.0) == "wait"
    assert capture_flush_status(1, 0, elapsed=0.0) == "ready"
    assert capture_flush_status(1, 1, elapsed=5.0) == "ready"
    assert capture_flush_status(1, 2, elapsed=5.0) == "incomplete"
    assert capture_flush_status(0, 3, elapsed=2.0) == "incomplete"
    assert capture_flush_status(0, 0, elapsed=0.0) == "ready"


def test_top_p_outside_the_unit_interval_is_rejected() -> None:
    with pytest.raises(DuplexConfigError, match="top_p"):
        DuplexSessionConfig.from_realtime({"top_p": 0.0})
    with pytest.raises(DuplexConfigError, match="top_k"):
        DuplexSessionConfig.from_realtime({"top_k": 0})
