# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_omni.model_executor.models.qwen3_tts import mimi_encoder_graph, speaker_encoder_graph
from vllm_omni.model_executor.models.qwen3_tts import qwen3_tts_talker as talker
from vllm_omni.platforms.npu.layers.mimi_encoder_graph import MimiEncoderGraphRunner

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture
def model(monkeypatch):
    cls = talker.Qwen3TTSTalkerForConditionalGeneration
    model = cls.__new__(cls)
    torch.nn.Module.__init__(model)
    model.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(revision=None, enforce_eager=False),
        device_config=SimpleNamespace(device=torch.device("cuda")),
        load_config=None,
    )
    model.config = SimpleNamespace(tts_model_type="base", speaker_encoder_config=SimpleNamespace(mel_dim=128))
    model.model_path = "test"
    model.encoder = Mock()
    model.encoder.modules.return_value = []
    model.encoder.named_buffers.return_value = []
    model.speaker_encoder = Mock()
    model._encoder_downsample_rate = 1920
    model._encoder_valid_num_quantizers = 16
    model._prompt_builder = SimpleNamespace(
        _ref_audio_artifact_cache={}, _projected_token_cache={}, _embedding_dtype=torch.bfloat16
    )
    model._init_runtime_buffers = Mock()
    model._init_silence_mask = Mock()
    model._build_stacked_codec_embed = Mock()
    model.stream_decode = False

    class Loader:
        Source = SimpleNamespace

        def __init__(self, *args):
            pass

        def load_weights(self, weights, mapper):
            return {k for k, _ in weights}

        def _get_weights_iterator(self, source):
            return iter(())

    monkeypatch.setattr(talker, "current_platform", SimpleNamespace(is_cuda=lambda: True))
    monkeypatch.setattr(talker, "AutoWeightsLoader", Loader)
    monkeypatch.setattr(talker, "DefaultModelLoader", Loader)
    monkeypatch.setattr(talker, "talker_first_audio_enabled", lambda _: False)
    monkeypatch.setattr(mimi_encoder_graph, "MimiEncoderGraphRunner", Mock(side_effect=graph))
    monkeypatch.setattr(speaker_encoder_graph, "ECAPASpeakerGraphRunner", Mock(side_effect=graph))
    return model


def graph(*args, **kwargs):
    return SimpleNamespace(captured={1: object()}, capture=Mock(), close=Mock())


def weights():
    return iter([("speaker_encoder.weight", torch.ones(1))])


def test_reference_graphs_reloaded_and_cleared_on_failure(model):
    builder = model._prompt_builder
    for _ in range(2):
        model.load_weights(weights())
        old = model.mimi_graph_runner
        speaker = builder.speaker_graph_runner
        old.capture.assert_called_once_with()
        speaker.capture.assert_called_once_with()
        builder._ref_audio_artifact_cache["cached"] = {}

        def failing_weights():
            assert not builder._ref_audio_artifact_cache
            assert builder.speaker_graph_runner is model.mimi_graph_runner is None
            old.close.assert_called_once_with()
            yield "speaker_encoder.weight", torch.ones(1)
            raise RuntimeError("incomplete checkpoint")

        with pytest.raises(RuntimeError, match="incomplete checkpoint"):
            model.load_weights(failing_weights())
        assert builder.speaker_graph_runner is model.mimi_graph_runner is None

    model.load_weights(weights())
    model._build_stacked_codec_embed.side_effect = RuntimeError("late failure")
    with pytest.raises(RuntimeError, match="late failure"):
        model.load_weights(weights())
    assert builder.speaker_graph_runner is model.mimi_graph_runner is None


@pytest.mark.parametrize("failure", ["mimi", "speaker"])
def test_capture_failure_keeps_other_graph(model, failure):
    factory = (
        mimi_encoder_graph.MimiEncoderGraphRunner
        if failure == "mimi"
        else speaker_encoder_graph.ECAPASpeakerGraphRunner
    )
    broken = graph()
    broken.capture.side_effect = RuntimeError("capture failed")
    factory.side_effect = [broken]
    model.load_weights(weights())
    broken.capture.assert_called_once_with()
    assert (model.mimi_graph_runner is None) == (failure == "mimi")
    assert (model._prompt_builder.speaker_graph_runner is None) == (failure == "speaker")


def test_reference_graph_guards_after_reload(model):
    model.load_weights(weights())
    model.load_weights(iter(()))
    assert model.mimi_graph_runner is not None
    assert model._prompt_builder.speaker_graph_runner is None
    model.vllm_config.model_config.enforce_eager = True
    model.load_weights(weights())
    assert model.mimi_graph_runner is model._prompt_builder.speaker_graph_runner is None
    model.vllm_config.model_config.enforce_eager = False
    model.vllm_config.device_config.device = torch.device("cpu")
    model.load_weights(weights())
    assert model.mimi_graph_runner is model._prompt_builder.speaker_graph_runner is None
    assert mimi_encoder_graph.MimiEncoderGraphRunner.call_count == 2
    assert speaker_encoder_graph.ECAPASpeakerGraphRunner.call_count == 1


@pytest.mark.parametrize("model_type", ["custom_voice", "voice_design"])
def test_non_clone_models_skip_capture(model, model_type):
    model.config.tts_model_type = model_type
    model.load_weights(weights())
    mimi_encoder_graph.MimiEncoderGraphRunner.assert_not_called()
    speaker_encoder_graph.ECAPASpeakerGraphRunner.assert_not_called()


def test_npu_reference_graph_lifetime(model, monkeypatch):
    model.vllm_config.device_config.device = SimpleNamespace(type="npu")
    capture = Mock()
    monkeypatch.setattr(MimiEncoderGraphRunner, "capture", capture)
    model.load_weights(weights())
    capture.assert_called_once_with(model.encoder)
    assert model.mimi_graph_runner is capture.return_value
    assert model._prompt_builder.speaker_graph_runner is None
    model.validate_weight_reload()
    capture.return_value.close.assert_called_once_with()
    assert model.mimi_graph_runner is None


def test_npu_capture_failure_aborts_loading(model, monkeypatch):
    model.vllm_config.device_config.device = SimpleNamespace(type="npu")
    monkeypatch.setattr(MimiEncoderGraphRunner, "capture", Mock(side_effect=RuntimeError("NPUGraph capture failed")))
    with pytest.raises(RuntimeError, match="NPUGraph capture failed"):
        model.load_weights(weights())
    assert model.mimi_graph_runner is None
    assert model._prompt_builder.speaker_graph_runner is None
