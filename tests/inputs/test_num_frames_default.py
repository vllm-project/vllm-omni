# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for the optional diffusion ``num_frames`` request field."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from vllm_omni.inputs.data import OmniDiffusionSamplingParams

_CONDITIONING_PATH = Path(__file__).resolve().parents[2] / "vllm_omni/diffusion/models/wan2_2/conditioning.py"
_SPEC = importlib.util.spec_from_file_location("wan_conditioning_num_frames", _CONDITIONING_PATH)
conditioning = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(conditioning)


def test_omitted_num_frames_is_none() -> None:
    assert OmniDiffusionSamplingParams().num_frames is None


def test_explicit_single_frame_is_preserved() -> None:
    assert OmniDiffusionSamplingParams(num_frames=1).num_frames == 1


def test_wan_omitted_num_frames_uses_pipeline_default() -> None:
    sampling = OmniDiffusionSamplingParams(height=480, width=832)
    assert conditioning.effective_wan_dimensions(sampling, 16, 4, (1, 2, 2)) == (480, 832, 81)


def test_wan_explicit_one_frame_is_not_replaced_by_default() -> None:
    sampling = OmniDiffusionSamplingParams(height=480, width=832, num_frames=1)
    assert conditioning.effective_wan_dimensions(sampling, 16, 2, (1, 2, 2)) == (480, 832, 1)
