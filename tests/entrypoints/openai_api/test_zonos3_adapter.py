# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""ZONOS3-Mini serving adapter tests that do not load the checkpoint."""

from types import SimpleNamespace

import pytest
import torch
from vllm import SamplingParams

from vllm_omni.entrypoints.openai.protocol.audio import OpenAICreateSpeechRequest
from vllm_omni.entrypoints.openai.tts_adapters import TTS_ADAPTER_REGISTRY, all_tts_stage_keys
from vllm_omni.entrypoints.openai.tts_adapters.zonos3 import Zonos3TTSAdapter
from vllm_omni.model_executor.models.zonos3.sampling import NUM_CODEBOOKS, STOP_TOKEN

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _Builder:
    languages = frozenset({"en_us", "fr_fr"})

    def canonical_language(self, language: str | None) -> str:
        value = (language or "en_us").casefold()
        if value not in self.languages:
            raise ValueError(f"Unsupported Zonos3 language: {language}")
        return value


def _adapter(max_model_len: int = 100) -> Zonos3TTSAdapter:
    adapter = object.__new__(Zonos3TTSAdapter)
    adapter.ctx = SimpleNamespace(server=SimpleNamespace(model_config=SimpleNamespace(max_model_len=max_model_len)))
    adapter.architecture = SimpleNamespace(speaker_embedding_dim=192)
    adapter.builder = _Builder()
    adapter.voices = {"rupert": "rupert.embedding.npy"}
    return adapter


def _request(text: str = "hello", **kwargs) -> OpenAICreateSpeechRequest:
    return OpenAICreateSpeechRequest(input=text, **kwargs)


def test_adapter_registered() -> None:
    assert TTS_ADAPTER_REGISTRY["zonos3"] is Zonos3TTSAdapter
    assert "zonos3" in all_tts_stage_keys()


def test_adapter_reports_length_truncation() -> None:
    assert Zonos3TTSAdapter.reports_length_truncation is True


def test_validate_accepts_plain_voice_and_speaker_embedding() -> None:
    adapter = _adapter()
    assert adapter.validate(_request()) is None
    assert adapter.validate(_request(voice="Rupert", language="fr_fr")) is None
    assert adapter.validate(_request(speaker_embedding=[0.5] * 192)) is None


def test_validate_rejects_empty_input() -> None:
    assert _adapter().validate(_request("  ")) == "Input text cannot be empty"


@pytest.mark.parametrize(
    "kwargs, fragment",
    [
        ({"ref_audio": "https://example.test/voice.wav"}, "ref_audio"),
        ({"ref_audio_codes": [[1] * 10], "ref_text": "hi"}, "Reference-code"),
        ({"word_timestamps": True}, "Word timestamps"),
        ({"stream": True}, "Streaming"),
        ({"instructions": "whisper"}, "Instructions"),
        ({"task_type": "VoiceDesign"}, "Instructions"),
        ({"extra_params": {"steering": {}}}, "steering"),
        ({"extra_params": {"laci": True}}, "LACI"),
        ({"extra_params": {"cfg_scale": 2}}, "CFG"),
    ],
)
def test_validate_rejects_unsupported_fields(kwargs: dict, fragment: str) -> None:
    message = _adapter().validate(_request(**kwargs))
    assert message is not None
    assert fragment in message
    assert "not supported by ZONOS3-Mini in vLLM-Omni" in message
    assert "phase" not in message.lower()


@pytest.mark.parametrize(
    "kwargs, fragment",
    [
        ({"voice": "rupert", "speaker_embedding": [0.5] * 192}, "Choose one"),
        ({"voice": "nobody"}, "Unknown ZONOS3-Mini preset voice"),
        ({"language": "xx"}, "Unsupported Zonos3 language"),
        ({"extra_params": {"unknown": 1}}, "Unsupported ZONOS3-Mini extra_params"),
        ({"extra_params": {"repetition_window": 2001}}, "repetition_window"),
        ({"extra_params": {"min_p": 2}}, "min_p"),
        ({"max_new_tokens": 2001}, "max_new_tokens"),
    ],
)
def test_validate_rejects_invalid_values(kwargs: dict, fragment: str) -> None:
    message = _adapter().validate(_request(**kwargs))
    assert message is not None
    assert fragment in message


@pytest.mark.parametrize("embedding", [[0.5] * 191, [0.5] * 193])
def test_validate_rejects_wrong_embedding_dimension(embedding: list[float]) -> None:
    assert _adapter().validate(_request(speaker_embedding=embedding)) == (
        "ZONOS3-Mini speaker_embedding must contain 192 finite values"
    )


def test_validate_enforces_minimum_generation_budget() -> None:
    adapter = _adapter()
    assert adapter.validate(_request(max_new_tokens=NUM_CODEBOOKS - 1)) == (
        f"max_new_tokens must be at least {NUM_CODEBOOKS}"
    )
    assert adapter.validate(_request(max_new_tokens=NUM_CODEBOOKS)) is None


def test_apply_sampling_overrides_sets_stop_token_budget_and_extras() -> None:
    adapter = _adapter(max_model_len=100)
    stage0 = SamplingParams(
        max_tokens=500,
        min_p=0.1,
        extra_args={"keep": 1, "repetition_window": 0, "repetition_codebooks": 3, "min_frames": 12},
    )
    request = _request(max_new_tokens=300, extra_params={"min_p": 0.2, "min_frames": 4})
    codec = SamplingParams()

    first, second = adapter.apply_sampling_overrides([stage0, codec], request, prompt={"prompt_token_ids": [0] * 30})

    assert first.stop_token_ids == [STOP_TOKEN]
    assert first.detokenize is False
    assert first.max_tokens == 70
    assert first.min_p == 0.2
    assert first.extra_args == {"keep": 1, "repetition_window": 0, "repetition_codebooks": 3, "min_frames": 4}
    assert stage0.extra_args["min_frames"] == 12
    assert second is codec


def test_apply_sampling_overrides_preserves_deploy_defaults() -> None:
    extras = {"repetition_window": 0, "repetition_codebooks": 3, "min_frames": 12}
    stage0 = SamplingParams(max_tokens=NUM_CODEBOOKS, min_p=0.1, extra_args=extras)
    (first,) = _adapter().apply_sampling_overrides([stage0], _request(), prompt={"prompt_token_ids": [0]})
    assert first.max_tokens == NUM_CODEBOOKS
    assert first.min_p == 0.1
    assert first.extra_args == extras


def test_apply_sampling_overrides_requires_a_prompt() -> None:
    with pytest.raises(ValueError, match="row-counted prompt"):
        _adapter().apply_sampling_overrides([SamplingParams()], _request())


@pytest.mark.parametrize(
    ("prompt_len", "stage_budget"),
    [(100, 100), (100 - NUM_CODEBOOKS + 1, 100), (1, NUM_CODEBOOKS - 1)],
)
def test_apply_sampling_overrides_rejects_short_effective_budget(prompt_len: int, stage_budget: int) -> None:
    with pytest.raises(ValueError, match=f"effective max_new_tokens must be at least {NUM_CODEBOOKS}"):
        _adapter().apply_sampling_overrides(
            [SamplingParams(max_tokens=stage_budget)], _request(), prompt={"prompt_token_ids": [0] * prompt_len}
        )


@pytest.mark.parametrize(
    ("audio_output", "rejected"),
    [
        ({"model_outputs": [torch.empty(0)]}, True),
        ({"audio": torch.empty(0)}, True),
        ({"audio": []}, True),
        ({"model_outputs": [torch.empty(0), torch.ones(1)]}, False),
    ],
)
def test_empty_audio_is_rejected_instead_of_served(audio_output: dict, rejected: bool) -> None:
    collect: dict = {}
    _adapter().collect_response_metadata(audio_output, collect)
    assert bool(collect.get("audio_synthesis_error")) is rejected
