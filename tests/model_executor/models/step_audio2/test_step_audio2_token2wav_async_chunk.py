# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

# Token2Wav imports the optional `step-audio2` extras (flashcosyvoice / s3tokenizer
# / hyperpyyaml) at module load. Skip instead of erroring at collection time on CI
# images that do not install them (e.g. the CPU core_model runner); a genuine
# import error (e.g. vLLM API drift) still surfaces. See
# examples/offline_inference/step_audio2/README.md.
try:
    from vllm_omni.model_executor.models.step_audio2.step_audio2_token2wav import (
        StepAudio2Token2WavForConditionalGeneration,
    )
except ModuleNotFoundError as exc:
    pytest.skip(
        f"Step-Audio2 Token2Wav extras not installed ({exc.name})",
        allow_module_level=True,
    )

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _DummyModelConfig:
    def __init__(self) -> None:
        self.hf_config = SimpleNamespace(
            token2wav_path="/tmp/fake-token2wav",
            token2wav_float16=False,
        )
        self.model = "/tmp/fake-model"

    def get_hidden_size(self) -> int:
        return 8


def _build_model(model_config=None) -> StepAudio2Token2WavForConditionalGeneration:
    vllm_config = SimpleNamespace(
        model_config=model_config or _DummyModelConfig(),
        device_config=SimpleNamespace(device="cpu"),
    )
    return StepAudio2Token2WavForConditionalGeneration(vllm_config=vllm_config)


@pytest.mark.parametrize("local_override", [False, True])
def test_step_audio2_token2wav_separate_codec_preserves_model_prompt(tmp_path, monkeypatch, local_override):
    model_root = tmp_path / "r11"
    model_root.mkdir()
    prompt = model_root / "default_female.wav"
    prompt.touch()
    monkeypatch.delenv("STEP_AUDIO2_DEFAULT_PROMPT_WAV", raising=False)
    codec_root = tmp_path / "mini"
    hub = MagicMock()
    hub.snapshot_download.return_value = str(codec_root)
    monkeypatch.setattr("vllm_omni.transformers_utils.repo_utils.hf_api", lambda: hub)

    config = _DummyModelConfig()
    config.model = str(model_root)
    config.hf_config.token2wav_repo = "stepfun-ai/Step-Audio-2-mini"
    config.hf_config.token2wav_revision = "pinned-revision"
    config.hf_config.token2wav_path = str(tmp_path / "offline-codec") if local_override else None

    model = _build_model(config)
    assert model._default_prompt_wav == str(prompt)
    if local_override:
        hub.snapshot_download.assert_not_called()
        assert model.token2wav.model_path == config.hf_config.token2wav_path
    else:
        hub.snapshot_download.assert_called_once_with(
            "stepfun-ai/Step-Audio-2-mini", revision="pinned-revision", allow_patterns=["token2wav/*"]
        )
        assert model.token2wav.model_path == str(codec_root / "token2wav")


@pytest.mark.parametrize("local", [False, True])
def test_step_audio2_token2wav_defaults_to_model_snapshot(tmp_path, monkeypatch, local):
    hub = MagicMock()
    hub.snapshot_download.return_value = str(tmp_path)
    monkeypatch.setattr("vllm_omni.transformers_utils.repo_utils.hf_api", lambda: hub)
    config = _DummyModelConfig()
    config.model = str(tmp_path) if local else "stepfun-ai/Step-Audio-2-mini"
    config.hf_config.token2wav_path = None

    assert _build_model(config).token2wav.model_path == str(tmp_path / "token2wav")
    if local:
        hub.snapshot_download.assert_not_called()
    else:
        hub.snapshot_download.assert_called_once_with(config.model)


def test_step_audio2_token2wav_sync_path_not_misdetected_by_empty_runtime_info(monkeypatch):
    model = _build_model()

    monkeypatch.setattr("os.path.exists", lambda _: True)
    monkeypatch.setattr(
        model.token2wav,
        "forward",
        lambda *args, **kwargs: torch.zeros(1, 16, dtype=torch.float32),
    )

    out = model.forward(
        input_ids=torch.tensor([1, 2, 3]),
        positions=torch.tensor([0, 1, 2]),
        runtime_additional_information=[{}],
    )

    audio = out.multimodal_outputs["model_outputs"]
    # sync path returns the full waveform wrapped in a single-element list,
    # same contract as the async-chunk path (see tests below)
    assert isinstance(audio, list)
    assert len(audio) == 1
    assert isinstance(audio[0], torch.Tensor)
    assert model._stream_state is None


def test_step_audio2_token2wav_async_chunk_batch_guard():
    model = _build_model()

    with pytest.raises(RuntimeError, match="only supports batch=1"):
        model._forward_async_chunk(
            input_ids=torch.tensor([1, 2, 3]),
            runtime_additional_information=[
                {"meta": {"left_context_size": 0}},
                {"meta": {"left_context_size": 1}},
            ],
        )


def test_step_audio2_token2wav_async_chunk_last_chunk_resets_state(monkeypatch):
    model = _build_model()

    monkeypatch.setattr("os.path.exists", lambda _: True)
    calls = {"setup": 0, "stream": 0, "reset": 0}

    def _setup_stream_for(prompt_wav, state):
        calls["setup"] += 1
        state.setup_done = True
        state.stream_cache = {}
        state.hift_cache_dict = {
            "mel": torch.zeros(1, 1, 0),
            "source": torch.zeros(1, 1, 0),
            "speech": torch.zeros(1, 0),
        }

    def _stream_chunk_for(audio_tokens, prompt_wav, last_chunk, state):
        calls["stream"] += 1
        return torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32)

    def _reset_stream_for(state):
        calls["reset"] += 1
        state.setup_done = False
        state.finished = True
        state.stream_cache = None
        state.hift_cache_dict = {}

    monkeypatch.setattr(model.token2wav, "setup_stream_for", _setup_stream_for)
    monkeypatch.setattr(model.token2wav, "stream_chunk_for", _stream_chunk_for)
    monkeypatch.setattr(model.token2wav, "reset_stream_for", _reset_stream_for)

    out = model.forward(
        input_ids=torch.tensor([10, 11, 12]),
        positions=torch.tensor([0, 1, 2]),
        runtime_additional_information=[{"meta": {"left_context_size": 1}}],
    )

    audio_list = out.multimodal_outputs["model_outputs"]
    assert isinstance(audio_list, list)
    assert len(audio_list) == 1
    assert torch.allclose(audio_list[0], torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32))
    assert calls == {"setup": 1, "stream": 1, "reset": 1}


def test_step_audio2_token2wav_routes_non_final_chunk_to_async_forward():
    model = _build_model()
    model._forward_async_chunk = MagicMock()

    model.forward(
        input_ids=torch.tensor([10, 11, 12]),
        positions=torch.tensor([0, 1, 2]),
        runtime_additional_information=[{"meta": {"left_context_size": 0}}],
    )
    model._forward_async_chunk.assert_called_once()


@pytest.mark.parametrize("notify_finished", [False, True])
def test_step_audio2_token2wav_abort_drops_request_cache(monkeypatch, notify_finished):
    model = _build_model()
    monkeypatch.setattr("os.path.exists", lambda _: True)
    setup = MagicMock(side_effect=lambda _, state: setattr(state, "setup_done", True))
    stream = MagicMock(return_value=torch.ones(4))
    monkeypatch.setattr(model.token2wav, "setup_stream_for", setup)
    monkeypatch.setattr(model.token2wav, "stream_chunk_for", stream)
    ids = torch.tensor([10, 11, 12])
    first = [{"req_id": "first", "meta": {"left_context_size": 0}}]

    model._forward_async_chunk(ids, first)
    old_state = model._stream_state
    model.on_requests_finished({"unrelated"})
    model._forward_async_chunk(ids, first)
    assert model._stream_state is old_state
    assert setup.call_count == 1

    if notify_finished:
        model.on_requests_finished({"first"})
        assert model._stream_state is None
    model._forward_async_chunk(ids, [{"req_id": "second", "meta": {"left_context_size": 0}}])
    assert model._stream_state is not old_state
    assert setup.call_count == 2


def test_step_audio2_token2wav_async_chunk_empty_eof_returns_zero_chunk():
    model = _build_model()

    out = model._forward_async_chunk(
        input_ids=torch.tensor([], dtype=torch.int64),
        runtime_additional_information=[{"meta": {"left_context_size": 1}}],
    )

    audio_list = out.multimodal_outputs["model_outputs"]
    assert isinstance(audio_list, list)
    assert len(audio_list) == 1
    assert torch.equal(audio_list[0], torch.zeros(1, dtype=torch.float32))
    assert model._stream_state is not None
    assert model._stream_state.finished is True
