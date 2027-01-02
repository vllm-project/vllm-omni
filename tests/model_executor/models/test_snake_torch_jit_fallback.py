# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Regression tests for #12633: Snake modules must import without torch.jit.script."""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import torch

from vllm_omni.model_executor.models.fish_speech.dac_modules.layers import Snake1d as FishSnake1d
from vllm_omni.model_executor.models.fish_speech.dac_modules.layers import (
    _script_if_available as fish_script_if_available,
)
from vllm_omni.model_executor.models.higgs_audio_v2.higgs_audio_decoder import (
    _script_if_available as higgs_script_if_available,
)
from vllm_omni.model_executor.models.higgs_audio_v2.higgs_audio_decoder import _Snake1d

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_script_if_available_falls_back_when_torch_jit_script_is_missing(monkeypatch):
    monkeypatch.delattr(torch.jit, "script", raising=False)

    def fn(x):
        return x + 1

    assert higgs_script_if_available(fn) is fn
    assert fish_script_if_available(fn) is fn


def test_snake_modules_run():
    x = torch.randn(2, 4, 5)
    for snake_cls in (_Snake1d, FishSnake1d):
        y = snake_cls(4)(x)
        assert y.shape == x.shape
        assert torch.isfinite(y).all()


def test_snake_modules_import_without_torch_jit_script():
    """Importing both Snake modules must work with no torch.jit.script.

    The module-level imports above run before torch.jit.script is deleted,
    so they cannot catch an unconditional decorator introduced elsewhere in
    either module. Run the import in a fresh subprocess that removes
    torch.jit.script before the first import, then imports both modules and
    calls both Snake layers. This fails on the #12633 base (unconditional
    @torch.jit.script at import time) and passes on this head.
    """
    probe = textwrap.dedent(
        """
        import torch

        if hasattr(torch.jit, "script"):
            del torch.jit.script

        from vllm_omni.model_executor.models.fish_speech.dac_modules.layers import Snake1d
        from vllm_omni.model_executor.models.higgs_audio_v2.higgs_audio_decoder import _Snake1d

        x = torch.randn(2, 4, 5)
        for snake_cls in (_Snake1d, Snake1d):
            y = snake_cls(4)(x)
            assert y.shape == x.shape
            assert torch.isfinite(y).all()
        """
    )
    repo_root = Path(__file__).resolve().parents[3]
    env = {**os.environ, "PYTHONPATH": str(repo_root)}
    result = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        timeout=300,
        env=env,
    )
    assert result.returncode == 0, result.stdout + result.stderr
