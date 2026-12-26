# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Miso TTS serving adapter tests; these do not need the optional torchtune extra."""

import asyncio
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from vllm_omni.entrypoints.openai.protocol.audio import OpenAICreateSpeechRequest
from vllm_omni.entrypoints.openai.tts_adapters import TTS_ADAPTER_REGISTRY, all_tts_stage_keys
from vllm_omni.entrypoints.openai.tts_adapters.miso_tts import MisoTTSAdapter
from vllm_omni.transformers_utils.configs.miso_tts import (
    MISO_AUDIO_VOCAB_SIZE,
    MISO_DEFAULT_MAX_FRAMES,
    MISO_MAX_SEQ_LEN,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _WordTokenizer:
    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        assert add_special_tokens is False
        return list(range(len(text.split())))


def _adapter() -> MisoTTSAdapter:
    server = SimpleNamespace(_tts_tokenizer=_WordTokenizer())
    return MisoTTSAdapter(SimpleNamespace(server=server, engine_client=None))


def _request(text: str = "hello there", **kwargs) -> OpenAICreateSpeechRequest:
    return OpenAICreateSpeechRequest(input=text, **kwargs)


def test_adapter_registered() -> None:
    assert TTS_ADAPTER_REGISTRY["miso_tts"] is MisoTTSAdapter
    assert "miso_tts" in all_tts_stage_keys()


def test_validate_accepts_prompt_just_inside_budget() -> None:
    # Speaker tag + words + BOS/EOS.
    words = MISO_MAX_SEQ_LEN - MISO_DEFAULT_MAX_FRAMES - 4
    assert _adapter().validate(_request(" ".join(["w"] * words))) is None


def test_validate_rejects_prompt_at_budget() -> None:
    words = MISO_MAX_SEQ_LEN - MISO_DEFAULT_MAX_FRAMES - 3
    assert "too long" in _adapter().validate(_request(" ".join(["w"] * words)))


@pytest.mark.parametrize("max_new_tokens", [MISO_DEFAULT_MAX_FRAMES + 1, MISO_MAX_SEQ_LEN - 1, 4096])
def test_validate_rejects_frames_without_prompt_room(max_new_tokens: int) -> None:
    assert _adapter().validate(_request(max_new_tokens=max_new_tokens)) is not None


@pytest.mark.parametrize(
    "extra_params",
    [
        {"temperature": 0},
        {"top_k": 0},
        {"top_k": 2052},
        {"top_k": 1.5},
        {"top_p": 0.9},
    ],
)
def test_validate_rejects_unusable_sampling(extra_params: dict) -> None:
    assert _adapter().validate(_request(extra_params=extra_params)) is not None


@pytest.mark.parametrize("value", [-1.0, float("inf"), True])
def test_invalid_temperature_is_rejected_by_request_schema(value: object) -> None:
    with pytest.raises(ValidationError, match=r"extra_params\.temperature"):
        _request(extra_params={"temperature": value})


def test_build_forwards_seed_and_sampling() -> None:
    request = _request(voice="3", seed=0, max_new_tokens=50, extra_params={"temperature": 0.7, "top_k": 20})
    adapter = _adapter()
    assert adapter.validate(request) is None

    prepared = asyncio.run(adapter.build(request, [], False))

    assert prepared.prompt["additional_information"] == {
        "text": ["hello there"],
        "speaker": [3],
        "max_generation_frames": [50],
        "seed": [0],
        "temperature": [0.7],
        "topk": [20],
    }


def test_build_inherits_stage_zero_defaults_without_mutating_inputs() -> None:
    stage0 = SimpleNamespace(seed=42, temperature=0.2, top_k=17)
    stage1 = SimpleNamespace(seed=99, temperature=0, top_k=-1)
    request = _request(extra_params={"temperature": None, "top_k": None})
    original = request.model_dump()

    prepared = asyncio.run(_adapter().build(request, [stage0, stage1], False))

    assert prepared.prompt["additional_information"] == {
        "text": ["hello there"],
        "speaker": [0],
        "seed": [42],
        "temperature": [0.2],
        "topk": [17],
    }
    assert request.model_dump() == original
    assert vars(stage0) == {"seed": 42, "temperature": 0.2, "top_k": 17}
    assert vars(stage1) == {"seed": 99, "temperature": 0, "top_k": -1}


@pytest.mark.parametrize(
    "overrides, expected",
    [
        ({"seed": 0}, {"seed": [0], "temperature": [0.2], "topk": [17]}),
        ({"extra_params": {"temperature": 0.7}}, {"seed": [42], "temperature": [0.7], "topk": [17]}),
        ({"extra_params": {"top_k": 9}}, {"seed": [42], "temperature": [0.2], "topk": [9]}),
    ],
)
def test_request_overrides_each_default_independently(overrides: dict, expected: dict) -> None:
    defaults = SimpleNamespace(seed=42, temperature=0.2, top_k=17)
    adapter = _adapter()
    overridden = asyncio.run(adapter.build(_request(**overrides), [defaults], False))
    assert overridden.prompt["additional_information"] == {"text": ["hello there"], "speaker": [0], **expected}


@pytest.mark.parametrize(
    "top_k, expected",
    [(-1, MISO_AUDIO_VOCAB_SIZE), (0, MISO_AUDIO_VOCAB_SIZE), (1, 1), (MISO_AUDIO_VOCAB_SIZE, MISO_AUDIO_VOCAB_SIZE)],
)
def test_deployment_top_k_translation(top_k: int, expected: int) -> None:
    prepared = asyncio.run(_adapter().build(_request(), [SimpleNamespace(top_k=top_k)], False))
    assert prepared.prompt["additional_information"]["topk"] == [expected]


@pytest.mark.parametrize(
    "defaults, error",
    [
        ({"temperature": 0}, "temperature"),
        ({"temperature": float("nan")}, "temperature"),
        ({"temperature": float("inf")}, "temperature"),
        ({"top_k": MISO_AUDIO_VOCAB_SIZE + 1}, "top_k"),
        ({"top_k": -2}, "top_k"),
    ],
)
def test_build_rejects_unsupported_effective_defaults(defaults: dict, error: str) -> None:
    with pytest.raises(ValueError, match=rf"stage 0 default_sampling_params\.{error}"):
        asyncio.run(_adapter().build(_request(), [SimpleNamespace(**defaults)], False))


@pytest.mark.parametrize("options, field", [({"temperature": 0}, "temperature"), ({"top_k": 0}, "top_k")])
def test_invalid_request_override_keeps_request_field_error(options: dict, field: str) -> None:
    request = _request(extra_params=options)
    adapter = _adapter()
    assert adapter.validate(request).startswith(f"extra_params.{field} ")
    with pytest.raises(ValueError, match=rf"extra_params\.{field}"):
        asyncio.run(adapter.build(request, [SimpleNamespace(temperature=0.9, top_k=50)], False))


def test_positive_request_temperature_overrides_zero_default() -> None:
    prepared = asyncio.run(
        _adapter().build(_request(extra_params={"temperature": 0.7}), [SimpleNamespace(temperature=0)], False)
    )
    assert prepared.prompt["additional_information"]["temperature"] == [0.7]


@pytest.mark.parametrize("defaults", [[], [SimpleNamespace()]])
def test_missing_defaults_preserve_model_fallbacks(defaults: list) -> None:
    prepared = asyncio.run(_adapter().build(_request(), defaults, False))
    assert prepared.prompt["additional_information"] == {"text": ["hello there"], "speaker": [0]}
