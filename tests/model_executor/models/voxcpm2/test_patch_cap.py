# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Unit tests for the VoxCPM2 patch-cap bound (upstream retry_badcase clamp).

CPU-only: the cap formula and the env gate are module-level functions; the
decode-loop enforcement sites are covered by the BADCASE_LENGTH_CAP firing
evidence from production logs.
"""

import pytest

from vllm_omni.model_executor.models.voxcpm2.voxcpm2_talker import (
    _max_audio_patches_for,
    _max_audio_patches_for_target,
    _patch_cap_enabled_from_env,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_formula_matches_upstream_retry_badcase_clamp():
    """max_len = text_len * 6 + 10 patches, per upstream retry_badcase."""
    assert _max_audio_patches_for(20, True) == 130
    assert _max_audio_patches_for(3, True) == 28
    assert _max_audio_patches_for(0, True) == 0  # no text tokens: uncapped


def test_cap_disabled_yields_zero(monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_SPEECH_PATCH_CAP", "0")
    assert _patch_cap_enabled_from_env() is False
    assert _max_audio_patches_for(20, False) == 0


@pytest.mark.parametrize("truthy", ["1", "true", "yes", "on", "TRUE", " yes "])
def test_truthy_spellings_enable_the_cap(monkeypatch, truthy):
    monkeypatch.setenv("VLLM_OMNI_SPEECH_PATCH_CAP", truthy)
    assert _patch_cap_enabled_from_env() is True


@pytest.mark.parametrize("falsy", ["0", "false", "no", "off", "FALSE", " No ", "OFF"])
def test_falsy_spellings_disable_the_cap(monkeypatch, falsy):
    monkeypatch.setenv("VLLM_OMNI_SPEECH_PATCH_CAP", falsy)
    assert _patch_cap_enabled_from_env() is False


def test_default_is_enabled(monkeypatch):
    monkeypatch.delenv("VLLM_OMNI_SPEECH_PATCH_CAP", raising=False)
    assert _patch_cap_enabled_from_env() is True


def test_bound_grows_with_text_length_and_stays_under_max_decode_steps():
    """The bound must scale with text length but stay below MAX_DECODE_STEPS
    for realistic text sizes, so the cap — not the generic decode limit —
    is what stops a runaway render."""
    for text_tokens in (3, 20, 100):
        bound = _max_audio_patches_for(text_tokens, True)
        assert bound == text_tokens * 6 + 10
        assert 0 < bound < 2000  # _max_decode_steps default


def test_bound_uses_the_full_target_count_when_the_span_is_split():
    """Chunked prefill: the bound comes from the FULL target count.

    The same 7-token target split across two prefill chunks must produce
    the same bound as an unsplit render (7*6+10 = 52), not the first
    chunk's span (2*6+10 = 22) — a span-derived bound would truncate
    legitimate audio by default.
    """
    full_target_count = 7
    first_chunk_span = 2
    assert _max_audio_patches_for_target(full_target_count, True) == 52
    # The helper takes the full count, not the span:
    assert _max_audio_patches_for_target(first_chunk_span, True) == 22


def test_bound_is_unset_when_the_full_count_is_unavailable():
    """Without text_token_ids the first-chunk span may undercount the
    target (chunked prefill), so the cap stays unset rather than
    truncating legitimate audio by default."""
    assert _max_audio_patches_for_target(None, True) == 0
    assert _max_audio_patches_for_target(None, False) == 0
    assert _max_audio_patches_for_target(0, True) == 0
