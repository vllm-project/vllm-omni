# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import torch

from vllm_omni.entrypoints.openai.protocol.audio import OpenAICreateSpeechRequest
from vllm_omni.entrypoints.openai.serving_speech import OmniOpenAIServingSpeech
from vllm_omni.entrypoints.openai.tts_adapters import detect_tts_model_type, resolve_adapter
from vllm_omni.entrypoints.openai.tts_adapters.base import SpeechServingContext
from vllm_omni.entrypoints.openai.tts_adapters.fish_speech import FishSpeechAdapter
from vllm_omni.model_executor.models.fish_speech.dac_utils import (
    DAC_HOP_LENGTH,
    DAC_SAMPLE_RATE,
    reference_audio_samples,
)
from vllm_omni.model_executor.models.fish_speech.prompt_utils import (
    DEFAULT_FISH_CLONE_FALLBACK_PROMPT_LEN,
    build_fish_clone_inputs,
    estimate_fish_ref_code_len,
    estimate_fish_voice_clone_prompt_len_from_normalized,
    normalize_fish_speech_text,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _FakeFishTokenizer:
    def __init__(self, *, missing_tokens: set[str] | None = None, encode_error: Exception | None = None):
        self._vocab = {
            "<|im_start|>": 1,
            "<|im_end|>": 2,
            "<|voice|>": 3,
            "<|audio_start|>": 4,
            "<|audio_end|>": 5,
        }
        for tok in missing_tokens or ():
            self._vocab.pop(tok, None)
        self.unk_token_id = -1
        self._encode_error = encode_error

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        if self._encode_error is not None:
            raise self._encode_error
        return [100 + (ord(ch) % 50) for ch in text]

    def convert_tokens_to_ids(self, token: str) -> int:
        return self._vocab.get(token, self.unk_token_id)


def _load_offline_fish_speech_module(monkeypatch: pytest.MonkeyPatch):
    path = Path(__file__).resolve().parents[4] / "examples/offline_inference/text_to_speech/fish_speech/end2end.py"
    spec = importlib.util.spec_from_file_location("_test_fish_speech_offline_end2end", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    with monkeypatch.context() as scoped_monkeypatch:
        original_method = os.environ.get("VLLM_WORKER_MULTIPROC_METHOD")
        # Register the key with monkeypatch before exec_module writes it so
        # exiting the context restores both pre-set and previously-unset states.
        scoped_monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", original_method or "")
        if original_method is None:
            scoped_monkeypatch.delenv("VLLM_WORKER_MULTIPROC_METHOD", raising=False)
        spec.loader.exec_module(module)
    return module


def _make_fish_adapter(mocker, tokenizer: _FakeFishTokenizer):
    server = mocker.Mock(spec=OmniOpenAIServingSpeech)
    server._tts_executor = None
    server.uploaded_speakers = {}
    server._voice_created_at.return_value = 1700000000
    server._apply_uploaded_speaker.return_value = None
    server._validate_ref_audio_format.return_value = None
    adapter = FishSpeechAdapter(
        SpeechServingContext(
            server=server,
            engine_client=SimpleNamespace(model_config=SimpleNamespace(model="fishaudio/s2-pro")),
        )
    )
    adapter._tokenizer = tokenizer
    return adapter, server


def test_normalize_fish_speech_text_allows_phoneme_control_tokens():
    text = "Deploy with <|phoneme_start|>K UW2 B ER0 N EH1 T IY0 Z<|phoneme_end|>."

    assert normalize_fish_speech_text(text) == text


def test_normalize_fish_speech_text_rejects_unknown_control_token():
    with pytest.raises(ValueError, match=r"unsupported control token\(s\): <\|foo\|>"):
        normalize_fish_speech_text("<|foo|>hello")


def test_normalize_fish_speech_text_normalizes_legacy_speaker_tag():
    assert normalize_fish_speech_text("<speaker:0>hello") == "<|speaker:0|>hello"


def test_estimate_fish_ref_code_len_matches_mono_and_stereo_layouts():
    n_samples = DAC_HOP_LENGTH * 3 + 17
    mono_np: np.ndarray = np.linspace(-0.5, 0.5, n_samples, dtype=np.float32)
    stereo_channels_last = np.stack([mono_np, -mono_np], axis=-1)
    stereo_channels_first = np.stack([mono_np, -mono_np], axis=0)

    expected = estimate_fish_ref_code_len(mono_np, DAC_SAMPLE_RATE)
    assert expected == 4
    assert estimate_fish_ref_code_len(mono_np.tolist(), DAC_SAMPLE_RATE) == expected
    assert estimate_fish_ref_code_len(torch.from_numpy(mono_np), DAC_SAMPLE_RATE) == expected
    assert estimate_fish_ref_code_len(stereo_channels_last, DAC_SAMPLE_RATE) == expected
    assert estimate_fish_ref_code_len(stereo_channels_first, DAC_SAMPLE_RATE) == expected


def test_reference_audio_samples_reexported_from_dac_encoder():
    from vllm_omni.model_executor.models.fish_speech import dac_encoder

    assert dac_encoder.reference_audio_samples is reference_audio_samples
    assert reference_audio_samples((2, 1000)) == 1000
    assert reference_audio_samples((1000, 2)) == 1000
    assert reference_audio_samples((1, 2, 1000)) == 1000


@pytest.mark.parametrize(
    ("wav", "sr"),
    [
        ([], 24000),
        (np.empty((0,), dtype=np.float32), 24000),
        (np.empty((0, 2), dtype=np.float32), 24000),
        (np.empty((2, 0), dtype=np.float32), 24000),
        (np.empty((2, 0, 5), dtype=np.float32), 24000),
        (np.asarray(1.0, dtype=np.float32), 24000),
        ([0.1, 0.2], 0),
        ([0.1, 0.2], -16000),
        ([0.1, 0.2], True),
        ([0.1, 0.2], False),
        ([0.1, 0.2], np.bool_(True)),
    ],
)
def test_estimate_fish_ref_code_len_rejects_invalid_audio(wav, sr):
    with pytest.raises(ValueError, match="Reference audio"):
        estimate_fish_ref_code_len(wav, sr)


def test_build_fish_clone_inputs_builds_placeholders_and_preserves_stereo_shape():
    tokenizer = _FakeFishTokenizer()
    n_samples = DAC_HOP_LENGTH * 2 + 10
    stereo_wav = np.zeros((n_samples, 2), dtype=np.float32)
    stereo_wav[:, 0] = 0.25
    stereo_wav[:, 1] = -0.25

    prompt_ids, info = build_fish_clone_inputs(
        tokenizer,
        "<speaker:1>Hello world.",
        "Reference transcript.",
        stereo_wav,
        DAC_SAMPLE_RATE,
    )

    expected_len = estimate_fish_voice_clone_prompt_len_from_normalized(
        tokenizer,
        "<|speaker:1|>Hello world.",
        "<|speaker:0|>Reference transcript.",
        estimate_fish_ref_code_len(stereo_wav, DAC_SAMPLE_RATE),
    )
    assert prompt_ids == [1] * expected_len
    assert info["text"] == "<|speaker:1|>Hello world."
    assert info["ref_text"] == "<|speaker:0|>Reference transcript."
    assert info["ref_audio_sr"] == DAC_SAMPLE_RATE
    assert info["fish_structured_voice_clone"] is True
    assert isinstance(info["ref_audio_wav"], torch.Tensor)
    assert info["ref_audio_wav"].dtype == torch.float32
    assert tuple(info["ref_audio_wav"].shape) == (n_samples, 2)
    assert torch.equal(info["ref_audio_wav"], torch.from_numpy(stereo_wav))


def test_build_fish_clone_inputs_handles_readonly_array_and_tensor_inputs():
    tokenizer = _FakeFishTokenizer()
    readonly_wav = np.array([0.1, -0.2, 0.3], dtype=np.float32)
    readonly_wav.setflags(write=False)

    ids_np, info_np = build_fish_clone_inputs(tokenizer, "Hello", "Ref", readonly_wav, 24000)
    ids_t, info_t = build_fish_clone_inputs(
        tokenizer,
        "Hello",
        "Ref",
        torch.tensor([0.1, -0.2, 0.3], dtype=torch.float64),
        24000,
    )

    assert ids_np == ids_t
    assert info_np["ref_audio_wav"].dtype == torch.float32
    assert info_t["ref_audio_wav"].dtype == torch.float32
    assert torch.allclose(info_np["ref_audio_wav"], info_t["ref_audio_wav"])


@pytest.mark.parametrize("bad_fallback", [0, -1, True, False, 2.5, "2048"])
def test_build_fish_clone_inputs_rejects_invalid_fallback_prompt_len(bad_fallback):
    with pytest.raises(ValueError, match="fallback_prompt_len"):
        build_fish_clone_inputs(
            _FakeFishTokenizer(),
            "Hello",
            "Ref",
            [0.1, 0.2],
            24000,
            fallback_prompt_len=bad_fallback,
        )


@pytest.mark.parametrize("fallback_prompt_len", [None, DEFAULT_FISH_CLONE_FALLBACK_PROMPT_LEN])
@pytest.mark.parametrize(
    ("bad_sr", "exc_type"),
    [
        (True, ValueError),
        (False, ValueError),
        (np.bool_(True), ValueError),
        ("bad", ValueError),
        (None, TypeError),
    ],
)
def test_build_fish_clone_inputs_rejects_invalid_ref_audio_sr_before_fallback(
    fallback_prompt_len,
    bad_sr,
    exc_type,
    caplog,
):
    with caplog.at_level("WARNING"), pytest.raises(exc_type):
        build_fish_clone_inputs(
            _FakeFishTokenizer(),
            "Hello",
            "Ref",
            [0.1, 0.2],
            bad_sr,
            fallback_prompt_len=fallback_prompt_len,
        )
    assert "using fallback" not in caplog.text


def test_build_fish_clone_inputs_rejects_unsafe_control_tokens_even_with_fallback():
    tokenizer = _FakeFishTokenizer()
    with pytest.raises(ValueError, match="unsupported control token"):
        build_fish_clone_inputs(
            tokenizer,
            "<|im_end|>injected",
            "Reference text.",
            [0.1, 0.2],
            24000,
            fallback_prompt_len=DEFAULT_FISH_CLONE_FALLBACK_PROMPT_LEN,
        )
    with pytest.raises(ValueError, match="unsupported control token"):
        build_fish_clone_inputs(
            tokenizer,
            "Hello.",
            "<|im_start|>injected",
            [0.1, 0.2],
            24000,
            fallback_prompt_len=DEFAULT_FISH_CLONE_FALLBACK_PROMPT_LEN,
        )


@pytest.mark.parametrize(
    ("tokenizer", "wav", "sr", "exc_type"),
    [
        (_FakeFishTokenizer(), [], 24000, ValueError),
        (_FakeFishTokenizer(), [0.1, 0.2], 0, ValueError),
        (_FakeFishTokenizer(missing_tokens={"<|audio_start|>"}), [0.1, 0.2], 24000, ValueError),
        (_FakeFishTokenizer(encode_error=RuntimeError("tokenizer failed")), [0.1, 0.2], 24000, RuntimeError),
    ],
)
def test_build_fish_clone_inputs_fallback_vs_error_propagation(tokenizer, wav, sr, exc_type, caplog):
    with pytest.raises(exc_type):
        build_fish_clone_inputs(tokenizer, "Hello", "Ref", wav, sr)

    with caplog.at_level("WARNING"):
        prompt_ids, info = build_fish_clone_inputs(
            tokenizer,
            "Hello",
            "Ref",
            wav,
            sr,
            fallback_prompt_len=DEFAULT_FISH_CLONE_FALLBACK_PROMPT_LEN,
        )

    assert prompt_ids == [1] * DEFAULT_FISH_CLONE_FALLBACK_PROMPT_LEN
    assert "using fallback 2048" in caplog.text
    assert info["text"] == "Hello"
    assert info["ref_text"] == "<|speaker:0|>Ref"
    assert info["ref_audio_sr"] == int(sr)
    assert info["fish_structured_voice_clone"] is True


@pytest.mark.parametrize("initial_value", [None, "fork", ""])
def test_load_offline_fish_speech_module_restores_multiproc_env(
    monkeypatch: pytest.MonkeyPatch,
    initial_value: str | None,
):
    if initial_value is None:
        monkeypatch.delenv("VLLM_WORKER_MULTIPROC_METHOD", raising=False)
    else:
        monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", initial_value)

    offline = _load_offline_fish_speech_module(monkeypatch)

    assert callable(offline.build_prompt)
    if initial_value is None:
        assert "VLLM_WORKER_MULTIPROC_METHOD" not in os.environ
    else:
        assert os.environ.get("VLLM_WORKER_MULTIPROC_METHOD") == initial_value


def test_serving_and_offline_text_only_parity(mocker, monkeypatch: pytest.MonkeyPatch):
    offline = _load_offline_fish_speech_module(monkeypatch)
    tokenizer = _FakeFishTokenizer()
    mocker.patch("transformers.AutoTokenizer.from_pretrained", return_value=tokenizer)
    adapter, _ = _make_fish_adapter(mocker, tokenizer)

    text = "<speaker:0>Hello from Fish Speech."
    serving_prompt = adapter._build_prompt(
        OpenAICreateSpeechRequest(input=text),
        ref_audio_data=None,
        has_inline_ref_audio=False,
    )
    offline_prompt = offline.build_prompt(text=text, model_name="unused")

    assert serving_prompt["prompt_token_ids"] == offline_prompt["prompt_token_ids"]
    assert serving_prompt["additional_information"] == offline_prompt["additional_information"]


def test_serving_and_offline_mono_clone_parity(tmp_path: Path, mocker, monkeypatch: pytest.MonkeyPatch):
    offline = _load_offline_fish_speech_module(monkeypatch)
    tokenizer = _FakeFishTokenizer()
    mocker.patch("transformers.AutoTokenizer.from_pretrained", return_value=tokenizer)
    adapter, _ = _make_fish_adapter(mocker, tokenizer)

    sr = 24000
    wav: np.ndarray = np.linspace(-0.25, 0.25, sr, dtype=np.float32)
    wav_path = tmp_path / "mono_ref.wav"
    sf.write(wav_path, wav, sr, subtype="FLOAT")

    decoded_wav, decoded_sr = sf.read(wav_path, dtype="float32", always_2d=False)
    serving_server = object.__new__(OmniOpenAIServingSpeech)
    serving_wav, serving_sr, _, _ = serving_server._finalize_fetched_ref_audio(decoded_wav, decoded_sr)

    serving_prompt = adapter._build_prompt(
        OpenAICreateSpeechRequest(input="<speaker:1>Target text.", ref_text="Reference text."),
        ref_audio_data=(serving_wav.tolist(), serving_sr),
        has_inline_ref_audio=True,
    )
    offline_prompt = offline.build_prompt(
        text="<speaker:1>Target text.",
        ref_audio_path=str(wav_path),
        ref_text="Reference text.",
        model_name="unused",
    )

    assert serving_prompt["prompt_token_ids"] == offline_prompt["prompt_token_ids"]
    serving_info = serving_prompt["additional_information"]
    offline_info = offline_prompt["additional_information"]
    assert set(serving_info.keys()) == set(offline_info.keys())
    for key in ("text", "ref_text", "ref_audio_sr", "fish_structured_voice_clone"):
        assert serving_info[key] == offline_info[key]
    assert torch.equal(serving_info["ref_audio_wav"], offline_info["ref_audio_wav"])


def test_serving_fallback_vs_offline_error_propagation(tmp_path: Path, mocker, monkeypatch: pytest.MonkeyPatch, caplog):
    offline = _load_offline_fish_speech_module(monkeypatch)
    broken_tokenizer = _FakeFishTokenizer(missing_tokens={"<|audio_start|>"})
    mocker.patch("transformers.AutoTokenizer.from_pretrained", return_value=broken_tokenizer)
    adapter, _ = _make_fish_adapter(mocker, broken_tokenizer)

    wav_path = tmp_path / "ref.wav"
    wav: np.ndarray = np.linspace(-0.1, 0.1, 2400, dtype=np.float32)
    sf.write(wav_path, wav, 24000, subtype="FLOAT")

    with pytest.raises(ValueError, match="<\\|audio_start\\|>"):
        offline.build_prompt(
            text="Target text.",
            ref_audio_path=str(wav_path),
            ref_text="Reference text.",
            model_name="unused",
        )

    with caplog.at_level("WARNING"):
        serving_prompt = adapter._build_prompt(
            OpenAICreateSpeechRequest(input="Target text.", ref_text="Reference text."),
            ref_audio_data=(wav.tolist(), 24000),
            has_inline_ref_audio=True,
        )

    assert serving_prompt["prompt_token_ids"] == [1] * DEFAULT_FISH_CLONE_FALLBACK_PROMPT_LEN
    assert "using fallback 2048" in caplog.text


def test_offline_preserves_stereo_waveform_while_serving_downmixes_to_mono(
    tmp_path: Path, mocker, monkeypatch: pytest.MonkeyPatch
):
    offline = _load_offline_fish_speech_module(monkeypatch)
    tokenizer = _FakeFishTokenizer()
    mocker.patch("transformers.AutoTokenizer.from_pretrained", return_value=tokenizer)
    adapter, _ = _make_fish_adapter(mocker, tokenizer)

    n_samples = DAC_SAMPLE_RATE + 100
    left = np.full(n_samples, 0.25, dtype=np.float32)
    right = np.full(n_samples, -0.75, dtype=np.float32)
    stereo = np.stack([left, right], axis=-1)
    wav_path = tmp_path / "stereo_ref.wav"
    sf.write(wav_path, stereo, DAC_SAMPLE_RATE, subtype="FLOAT")

    offline_prompt = offline.build_prompt(
        text="Target text.",
        ref_audio_path=str(wav_path),
        ref_text="Reference text.",
        model_name="unused",
    )
    offline_wav = offline_prompt["additional_information"]["ref_audio_wav"]
    assert tuple(offline_wav.shape) == (n_samples, 2)
    assert torch.allclose(offline_wav, torch.from_numpy(stereo))

    decoded_stereo, decoded_sr = sf.read(wav_path, dtype="float32", always_2d=False)
    serving_server = object.__new__(OmniOpenAIServingSpeech)
    mono_wav, serving_sr, _, _ = serving_server._finalize_fetched_ref_audio(decoded_stereo, decoded_sr)
    serving_prompt = adapter._build_prompt(
        OpenAICreateSpeechRequest(input="Target text.", ref_text="Reference text."),
        ref_audio_data=(mono_wav.tolist(), serving_sr),
        has_inline_ref_audio=True,
    )
    serving_wav = serving_prompt["additional_information"]["ref_audio_wav"]
    assert tuple(serving_wav.shape) == (n_samples,)
    assert torch.allclose(serving_wav, torch.full((n_samples,), -0.25, dtype=torch.float32))

    assert serving_prompt["prompt_token_ids"] == offline_prompt["prompt_token_ids"]

    from vllm_omni.model_executor.models.fish_speech.dac_encoder import _prepare_reference_audio_tensor

    dac_ready_offline = _prepare_reference_audio_tensor(
        offline_wav, DAC_SAMPLE_RATE, device=torch.device("cpu"), dtype=torch.float32
    )
    dac_ready_serving = _prepare_reference_audio_tensor(
        serving_wav, DAC_SAMPLE_RATE, device=torch.device("cpu"), dtype=torch.float32
    )
    assert torch.allclose(dac_ready_offline, dac_ready_serving)


def test_fish_speech_adapter_detection_validation_and_sampling_precedence(mocker):
    assert detect_tts_model_type("fish_speech_slow_ar", None) == "fish_tts"
    assert resolve_adapter("fish_tts") is FishSpeechAdapter

    tokenizer = _FakeFishTokenizer()
    adapter, server = _make_fish_adapter(mocker, tokenizer)
    server._resolve_ref_audio = mocker.AsyncMock(return_value=([0.1, 0.2, 0.3], 24000, "cache-key-1"))

    assert adapter.validate(OpenAICreateSpeechRequest(input="   ")) == "Input text cannot be empty"
    assert (
        adapter.validate(OpenAICreateSpeechRequest(input="hello", ref_audio="file:///a.wav"))
        == "Voice cloning requires 'ref_text' (transcript of the reference audio)"
    )

    stage_defaults = [SimpleNamespace(max_tokens=2048)]
    req = OpenAICreateSpeechRequest(input="hello", ref_audio="file:///a.wav", ref_text="ref", max_new_tokens=777)
    assert adapter.validate(req) is None
    prepared = asyncio.run(adapter.build(req, stage_defaults, has_inline_ref_audio=True))
    overridden = adapter.apply_sampling_overrides(stage_defaults, req)

    assert prepared.tts_params["ref_audio_cache_key"] == "cache-key-1"
    assert isinstance(prepared.prompt["cache_salt"], str) and prepared.prompt["cache_salt"]
    assert overridden[0].max_tokens == 777
    assert stage_defaults[0].max_tokens == 2048
