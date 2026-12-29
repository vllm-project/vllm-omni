# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Multi-frame decode eligibility for uniform and mixed batches."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from vllm_omni.worker import talker_multiframe

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _mf_model(stage: str = "tts"):
    """Wrapper surface the multi-frame contract check demands.

    ``supports_multi_frame_decode`` is not a bare flag: when it reads True the
    contract check requires the four per-frame hooks to exist, otherwise the
    loop could run against silent defaults.
    """
    return SimpleNamespace(
        supports_multi_frame_decode=(stage == "tts"),
        model_stage=stage,
        batch_stop_logits=None,
        take_batch_stop_logits=lambda: None,
        set_batch_stop_logits=lambda logits: None,
        merge_frame_outputs=lambda outputs, stop_logits: outputs[-1],
    )


def test_applies_returns_frames_for_a_uniform_decode_step():
    """`applies` is the gate the CUDA hook relies on: K uniform spans -> K."""
    model = _mf_model()
    kwargs = {
        "request_token_spans": [(0, 8), (8, 16)],
        "model_intermediate_buffer": [
            {"_omni_is_prefill": False, "audio_state": {"step": 5}},
            {"_omni_is_prefill": False, "audio_state": {"step": 3}},
        ],
    }
    assert talker_multiframe.applies(model, kwargs) == 8


def test_applies_refuses_non_uniform_spans():
    model = _mf_model()
    kwargs = {
        "request_token_spans": [(0, 8), (8, 9)],
        "model_intermediate_buffer": [
            {"_omni_is_prefill": False, "audio_state": {"step": 5}},
            {"_omni_is_prefill": False, "audio_state": {"step": 3}},
        ],
    }
    assert talker_multiframe.applies(model, kwargs) == 0


def test_applies_skips_a_stage_without_multi_frame_support():
    model = _mf_model(stage="thinker")
    assert talker_multiframe.applies(model, {}) == 0
