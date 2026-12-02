# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""A thinker-only LoRA sync warns once when the frozen towers are absent."""

from __future__ import annotations

import inspect
import logging

import pytest

from vllm_omni.model_executor.models.minicpmo_4_5 import minicpmo_4_5_omni_llm as llm

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_partial_tower_load_warns_once(caplog) -> None:
    llm._PARTIAL_TOWER_WARNED.clear()
    with caplog.at_level(logging.WARNING):
        llm._warn_partial_tower_load("Vision", ["blocks.0.weight"])
        llm._warn_partial_tower_load("Vision", ["blocks.0.weight"])
    warnings = [record for record in caplog.records if record.levelno >= logging.WARNING]
    assert len(warnings) == 1
    assert "Vision missing" in warnings[0].getMessage()
    source = inspect.getsource(llm.MiniCPMO45OmniLLMForConditionalGeneration.load_weights)
    assert source.count("_warn_partial_tower_load") == 4
    assert "unexpected" in source


def test_partial_tower_load_warns_again_for_a_different_missing_set(caplog) -> None:
    llm._PARTIAL_TOWER_WARNED.clear()
    with caplog.at_level(logging.WARNING):
        llm._warn_partial_tower_load("Vision", ["blocks.0.weight"])
        llm._warn_partial_tower_load("Vision", ["blocks.1.weight"])
    warnings = [record for record in caplog.records if record.levelno >= logging.WARNING]
    assert len(warnings) == 2
