# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Shared test fixtures for scheduler tests."""

from dataclasses import dataclass

import pytest
from vllm import SamplingParams
from vllm.v1.engine import EngineCoreRequest


@dataclass(frozen=True)
class _DisabledModelConfig:
    enable_prompt_embeds: bool = False


@dataclass(frozen=True)
class _DisabledParallelConfig:
    distributed_executor_backend: str | None = None


@dataclass(frozen=True)
class _DisabledVllmConfig:
    model_config: _DisabledModelConfig = _DisabledModelConfig()
    parallel_config: _DisabledParallelConfig = _DisabledParallelConfig()


def make_engine_core_request(request_id: str = "req") -> EngineCoreRequest:
    """Minimal EngineCoreRequest for scheduler tests."""
    return EngineCoreRequest(
        request_id=request_id,
        prompt_token_ids=[1],
        mm_features=None,
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        arrival_time=0.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
    )


@pytest.fixture(autouse=True)
def stage_engine_core_proc_disabled_defaults(monkeypatch):
    """Give ``__new__``-built stage engine procs the disabled-feature defaults."""
    from vllm_omni.engine.stage_engine_core_proc import StageEngineCoreProc

    monkeypatch.setattr(StageEngineCoreProc, "vllm_config", _DisabledVllmConfig(), raising=False)
