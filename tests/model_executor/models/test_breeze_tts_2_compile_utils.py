# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Check that the Breeze-only eager fallback preserves other platforms' compiler options."""

from unittest.mock import Mock

import pytest
import torch

from vllm_omni.model_executor.models.breeze_tts_2 import compile_utils
from vllm_omni.platforms.interface import OmniPlatform

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_breeze_npu_uses_original_callable(monkeypatch):
    platform = Mock(spec=OmniPlatform)
    platform.is_npu.return_value = True
    monkeypatch.setattr(compile_utils, "current_omni_platform", platform)
    compiler = Mock(wraps=torch.compile)
    monkeypatch.setattr(torch, "compile", compiler)

    def fn(x, *, delta):
        return x + delta

    x = torch.arange(3)
    selected = compile_utils.compile_breeze(fn, fullgraph=True, dynamic=True)
    assert selected is fn
    torch.testing.assert_close(selected(x, delta=2), fn(x, delta=2))
    compiler.assert_not_called()


def test_breeze_non_npu_preserves_compiler_options(monkeypatch):
    platform = Mock(spec=OmniPlatform)
    platform.is_npu.return_value = False
    monkeypatch.setattr(compile_utils, "current_omni_platform", platform)

    def fn(x):
        return x + 2

    compiled = object()
    compiler = Mock(return_value=compiled)
    monkeypatch.setattr(torch, "compile", compiler)
    options = {"epilogue_fusion": False}
    assert compile_utils.compile_breeze(fn, fullgraph=True, dynamic=False, options=options) is compiled
    compiler.assert_called_once_with(fn, fullgraph=True, dynamic=False, options=options)
