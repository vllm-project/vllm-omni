# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU regression coverage for the IndexTTS speech request bounds.

IndexTTS Stage 0 hands Stage 1 its reference conditioning (``S_ref``,
``ref_mel``, ``style``) on the first decode step only: the talker emits those
tensors with ``mel_code_count == 1``, and ``mel_code_count`` only advances in
the decode path. A request that finishes during prefill therefore reaches
Stage 1 without conditioning, and the Stage 0 payload builder raised for that
payload inside the engine loop, which killed the shared engine instead of
failing the request (#12482). The adapter therefore rejects a single-token
request at the API boundary, before it can reach the engine.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from unittest.mock import Mock

import pytest

from vllm_omni.entrypoints.openai.protocol.audio import OpenAICreateSpeechRequest
from vllm_omni.entrypoints.openai.tts_adapters.base import SpeechServingContext
from vllm_omni.entrypoints.openai.tts_adapters.indextts2 import (
    IndexTTS2Adapter,
    IndexTTS25Adapter,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

REF_AUDIO = "file://model/campplus/examples/speaker2_a_cn_16k.wav"


@dataclass
class ServerStub:
    """Minimal serving surface used by ``IndexTTS2Adapter.validate``."""

    uploaded_speakers: dict[str, str] = field(default_factory=dict)
    _validate_ref_audio_format: Mock = field(default_factory=lambda: Mock(return_value=None))


def _adapter(adapter_cls: type[IndexTTS2Adapter] = IndexTTS2Adapter) -> IndexTTS2Adapter:
    return adapter_cls(SpeechServingContext(server=ServerStub(), engine_client=Mock()))


@pytest.mark.xfail(
    strict=True,
    reason=(
        "The production bound (IndexTTS2Adapter.max_new_tokens_min = 2) is carried by "
        "#12486; this PR carries only the docs and the boundary cases, so the bound is "
        "not in main yet and the rejection cannot happen. When #12486 lands this case "
        "starts passing, and the strict xfail turns that into a failure asking for this "
        "marker to be removed."
    ),
)
def test_indextts_rejects_a_single_token_request() -> None:
    adapter = _adapter()
    error = adapter.validate(
        OpenAICreateSpeechRequest(input="你好，今天天气不错。", ref_audio=REF_AUDIO, max_new_tokens=1)
    )
    assert error == "max_new_tokens must be at least 2"


@pytest.mark.xfail(
    strict=True,
    reason=(
        "The production bound (IndexTTS2Adapter.max_new_tokens_min = 2) is carried by "
        "#12486; this PR carries only the docs and the boundary cases, so the bound is "
        "not in main yet and the rejection cannot happen. When #12486 lands this case "
        "starts passing, and the strict xfail turns that into a failure asking for this "
        "marker to be removed."
    ),
)
def test_indextts_25_rejects_a_single_token_request() -> None:
    adapter = _adapter(IndexTTS25Adapter)
    error = adapter.validate(
        OpenAICreateSpeechRequest(input="你好，今天天气不错。", ref_audio=REF_AUDIO, max_new_tokens=1)
    )
    assert error == "max_new_tokens must be at least 2"


@pytest.mark.parametrize("max_new_tokens", [None, 2, 8])
def test_indextts_accepts_the_remaining_token_budgets(max_new_tokens: int | None) -> None:
    adapter = _adapter()
    request = OpenAICreateSpeechRequest(
        input="你好，今天天气不错。",
        ref_audio=REF_AUDIO,
        max_new_tokens=max_new_tokens,
    )
    assert adapter.validate(request) is None
