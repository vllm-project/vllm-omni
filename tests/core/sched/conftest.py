# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Shared test fixtures for scheduler tests."""

from types import SimpleNamespace

import pytest
from vllm import SamplingParams
from vllm.v1.engine import EngineCoreRequest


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
    """Give ``__new__``-built stage engine procs the disabled-feature defaults.

    ``EngineCore.__init__`` assigns ``vllm_config`` on the instance; tests that
    build ``StageEngineCoreProc`` with ``__new__`` skip it. The pinned
    ``process_input_sockets`` reads it to decide whether the in-process worker
    reads prompt embeddings from pinned host memory (upstream 088fc3a33), so a
    missing attribute is an AttributeError rather than the disabled path.

    The class-level default below is what a real engine leaves when prompt
    embeds are off and no distributed executor backend is set; instances built
    through ``__init__`` keep their own attribute.
    """
    from vllm_omni.engine.stage_engine_core_proc import StageEngineCoreProc

    monkeypatch.setattr(
        StageEngineCoreProc,
        "vllm_config",
        SimpleNamespace(
            model_config=SimpleNamespace(enable_prompt_embeds=False),
            parallel_config=SimpleNamespace(distributed_executor_backend=None),
        ),
        raising=False,
    )
