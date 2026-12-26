# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for Zonos3SmallTTSAdapter."""

from __future__ import annotations

import pytest

from vllm_omni.entrypoints.openai.protocol.audio import OpenAICreateSpeechRequest
from vllm_omni.entrypoints.openai.tts_adapters import resolve_adapter
from vllm_omni.entrypoints.openai.tts_adapters.base import SpeechServingContext
from vllm_omni.entrypoints.openai.tts_adapters.zonos3_small import Zonos3SmallTTSAdapter
from vllm_omni.model_executor.models.zonos3_small.constants import NUM_CODEBOOKS

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _make_adapter() -> Zonos3SmallTTSAdapter:
    ctx = SpeechServingContext(server=object(), engine_client=None)
    return Zonos3SmallTTSAdapter(ctx)


def test_adapter_registered_and_resolved() -> None:
    adapter_cls = resolve_adapter("zonos3_small")
    assert adapter_cls is Zonos3SmallTTSAdapter


def test_adapter_validation() -> None:
    adapter = _make_adapter()

    req_ok = OpenAICreateSpeechRequest(
        input="Hello world.", extra_params={"temperature": 0.8, "top_p": 0.9, "top_k": 50}
    )
    assert adapter.validate(req_ok) is None

    req_empty = OpenAICreateSpeechRequest(input="   ")
    assert adapter.validate(req_empty) is not None

    req_bad_temp = OpenAICreateSpeechRequest.model_construct(input="Hi", extra_params={"temperature": -0.5})
    assert adapter.validate(req_bad_temp) is not None

    req_bad_top_p = OpenAICreateSpeechRequest.model_construct(input="Hi", extra_params={"top_p": 1.5})
    assert adapter.validate(req_bad_top_p) is not None

    req_bad_top_k = OpenAICreateSpeechRequest.model_construct(input="Hi", extra_params={"top_k": 0})
    assert adapter.validate(req_bad_top_k) is not None

    good_codes = [[1, 2, 3] for _ in range(NUM_CODEBOOKS)]
    assert adapter._validate_reference_codes(good_codes) is None

    bad_codes = [[1, 2] for _ in range(NUM_CODEBOOKS - 1)]
    assert adapter._validate_reference_codes(bad_codes) is not None

    oob_codes = [[4096] for _ in range(NUM_CODEBOOKS)]
    assert adapter._validate_reference_codes(oob_codes) is not None

    jagged_codes = [[1, 2] if i == 0 else [1, 2, 3] for i in range(NUM_CODEBOOKS)]
    assert adapter._validate_reference_codes(jagged_codes) is not None

    req_bad_history = OpenAICreateSpeechRequest.model_construct(
        input="Hi", extra_params={"history": [{"text": "Prev", "speaker": 99}]}
    )
    assert adapter.validate(req_bad_history) is not None

    req_bad_task = OpenAICreateSpeechRequest.model_construct(input="Hi", extra_params={"task": "invalid"})
    assert adapter.validate(req_bad_task) is not None

    req_continue_no_audio = OpenAICreateSpeechRequest.model_construct(input="", extra_params={"task": "continue"})
    assert adapter.validate(req_continue_no_audio) is not None

    req_raw_ref = OpenAICreateSpeechRequest.model_construct(input="Hi", ref_audio="data:audio/wav;base64,UklGRg==")
    assert adapter.validate(req_raw_ref) is None

    req_both_refs = OpenAICreateSpeechRequest.model_construct(
        input="Hi", ref_audio="data:audio/wav;base64,UklGRg==", ref_audio_codes=good_codes
    )
    assert adapter.validate(req_both_refs) is not None

    req_generate = OpenAICreateSpeechRequest.model_construct(input="Rain on glass.", extra_params={"task": "generate"})
    assert adapter.validate(req_generate) is None


@pytest.mark.asyncio
async def test_adapter_build_history_and_ref_codes_no_voice_collision() -> None:
    class _FakeHFTok:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            del add_special_tokens
            return [10 + (ord(ch) % 20) for ch in text]

    from vllm_omni.model_executor.models.zonos3_small.processing import (
        Reference,
        Zonos3TextTokenizer,
        build_tts_prompt,
        count_rows,
        parse_history_turns,
    )

    adapter = _make_adapter()
    adapter._tokenizer = Zonos3TextTokenizer(_FakeHFTok())

    ref_codes = [[1, 2, 3, 4] for _ in range(NUM_CODEBOOKS)]
    history = [{"text": "Earlier turn.", "speaker": 1}]
    req = OpenAICreateSpeechRequest.model_construct(
        input="Hello world.",
        voice="alloy",
        ref_audio=None,
        ref_audio_codes=ref_codes,
        ref_text="Ref transcript.",
        instructions=None,
        max_new_tokens=64,
        seed=7,
        extra_params={"history": history},
    )
    prepared = await adapter.build(req, sampling_params_list=[], has_inline_ref_audio=False)
    info = prepared.prompt["additional_information"]
    assert isinstance(info, dict)
    assert "voice_name" not in info
    assert info["history"] == history

    import torch

    expected = build_tts_prompt(
        adapter._tokenizer,
        "Hello world.",
        voices=[Reference(codes=torch.tensor(ref_codes, dtype=torch.long).T, transcript="Ref transcript.")],
        history=parse_history_turns(history),
        max_frames=64,
    )
    assert len(prepared.prompt["prompt_token_ids"]) == count_rows(expected.ops)
