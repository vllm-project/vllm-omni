# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for the LLM stage output processor builder (issue #13203)."""

from types import SimpleNamespace

import pytest

from vllm_omni.engine.stage_init_utils import build_llm_stage_output_processor

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_build_llm_stage_output_processor_passes_stream_interval():
    """--stream-interval (scheduler_config) must reach the stage output processor."""
    plan = SimpleNamespace(metadata=SimpleNamespace(engine_output_type="text"))
    stage_vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(skip_tokenizer_init=True),
        scheduler_config=SimpleNamespace(stream_interval=20),
    )

    processor = build_llm_stage_output_processor(plan, stage_vllm_config)

    assert processor.stream_interval == 20
