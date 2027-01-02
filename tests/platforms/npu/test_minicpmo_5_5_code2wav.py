# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.helpers.mark import hardware_marks

pytestmark = [
    pytest.mark.core_model,
    pytest.mark.omni,
    *hardware_marks(res={"npu": "A3"}, num_cards=1),
]


class _Flow:
    def __init__(self):
        self.encoder = torch.nn.Identity()
        self.decoder = SimpleNamespace(
            estimator=SimpleNamespace(t_embedder=SimpleNamespace(frequency_embedding_size=8))
        )

    def inference_chunk(self, token, spk, cache, last_chunk=False, n_timesteps=10):
        value = token + spk + cache["history"]
        return value + n_timesteps, {"history": value, "tail": cache["tail"] + int(last_chunk)}


def test_causal_flow_replay_keeps_independent_histories():
    pytest.importorskip("vllm_ascend")
    from vllm_omni.platforms.npu.models.minicpmo_5_5_code2wav import enable_causal_flow_graphs

    hift = torch.nn.Module()
    hift.conv_pre = torch.nn.utils.parametrizations.weight_norm(torch.nn.Conv1d(4, 4, 3)).to("npu")
    hift.stft_window = torch.hann_window(16)
    decoder = SimpleNamespace(
        flow=_Flow(),
        device=torch.device("npu"),
        float16=False,
        hift=hift,
        bounded_vocoder=SimpleNamespace(block_frames=16),
    )
    eager = decoder.flow
    weight = hift.conv_pre.weight.detach().clone()
    runner = enable_causal_flow_graphs(decoder, 1)
    prepared = decoder.bounded_vocoder.model
    assert not torch.nn.utils.parametrize.is_parametrized(prepared.conv_pre, "weight")
    torch.testing.assert_close(prepared.conv_pre.weight, weight, rtol=0, atol=0)
    torch.testing.assert_close(prepared.stft_window, hift.stft_window.to("npu"), rtol=0, atol=0)
    assert decoder.bounded_vocoder.block_frames == 16
    token = torch.ones(4, device=decoder.device)
    initial = {"history": token * 3, "tail": token * 5}
    with torch.inference_mode():
        decoder.flow.inference_chunk(token, token, initial, last_chunk=True)
        assert runner.stats == {"captures": 0, "hits": 0, "failed": 0}
        decoder.flow.inference_chunk(token, token, initial)
        first, saved = decoder.flow.inference_chunk(token, token * 2, initial)
        second, other = decoder.flow.inference_chunk(token * 7, token, initial)
        assert runner.stats == {"captures": 1, "hits": 2, "failed": 0}
        torch.testing.assert_close(first, token * 16)
        torch.testing.assert_close(second, token * 21)
        torch.testing.assert_close(saved["history"], token * 6)
        torch.testing.assert_close(other["history"], token * 11)
        for history, expected_mel in [(saved, 18), (other, 23)]:
            mel, _ = decoder.flow.inference_chunk(token, token, history)
            torch.testing.assert_close(mel, token * expected_mel)
        assert runner.stats == {"captures": 1, "hits": 4, "failed": 0}
        for final, steps in [(True, 10), (False, 8)]:
            actual = decoder.flow.inference_chunk(token, token, saved, final, steps)
            expected = eager.inference_chunk(token, token, saved, final, steps)
            torch.testing.assert_close(actual, expected)
        assert runner.stats["hits"] == 4


def test_stage_installs_graphs_with_configured_budget(monkeypatch, tmp_path):
    pytest.importorskip("vllm_ascend")
    from vllm_omni.model_executor.models.minicpmo_5_5 import code2wav
    from vllm_omni.platforms.npu.models import minicpmo_4_5_code2wav, minicpmo_5_5_code2wav

    stage = code2wav.MiniCPMO55Code2Wav.__new__(code2wav.MiniCPMO55Code2Wav)
    stage.backend = stage._model_revision = stage._prompt_wav_override = None
    stage.model_path = str(tmp_path)
    stage.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(session_mode="duplex"),
        additional_config={"code2wav_enable_npu_graph": True, "code2wav_max_npu_graphs": 3},
    )
    prepare, enable, factory = Mock(), Mock(), Mock()
    monkeypatch.setattr(minicpmo_4_5_code2wav, "prepare_code2wav_graph_runtime", prepare)
    monkeypatch.setattr(minicpmo_5_5_code2wav, "enable_causal_flow_graphs", enable)
    monkeypatch.setattr(code2wav, "CausalVocoder", factory)
    stage._build_backend()
    stage._build_backend()
    prepare.assert_called_once_with()
    enable.assert_called_once_with(factory.return_value.decoder, 3)


def test_causal_flow_zero_budget_preserves_eager_decoder():
    from vllm_omni.platforms.npu.models.minicpmo_5_5_code2wav import enable_causal_flow_graphs

    flow = _Flow()
    decoder = SimpleNamespace(flow=flow, float16=False)
    runner = enable_causal_flow_graphs(decoder, 0)
    assert decoder.flow is flow
    assert runner.stats["captures"] == 0


def test_stage_forwards_explicit_hift_graph_limit_and_validates(monkeypatch, tmp_path):
    pytest.importorskip("vllm_ascend")
    from vllm_omni.model_executor.models.minicpmo_5_5 import code2wav
    from vllm_omni.platforms.npu.models import minicpmo_4_5_code2wav, minicpmo_5_5_code2wav

    stage = code2wav.MiniCPMO55Code2Wav.__new__(code2wav.MiniCPMO55Code2Wav)
    stage.backend = stage._model_revision = stage._prompt_wav_override = None
    stage.model_path = str(tmp_path)
    stage.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(session_mode="duplex"),
        additional_config={
            "code2wav_enable_npu_graph": True,
            "code2wav_max_npu_graphs": 2,
            "code2wav_max_hift_npu_graphs": 16,
            "tts_hift_fp16": True,
        },
    )
    prepare, enable, factory = Mock(), Mock(), Mock()
    monkeypatch.setattr(minicpmo_4_5_code2wav, "prepare_code2wav_graph_runtime", prepare)
    monkeypatch.setattr(minicpmo_5_5_code2wav, "enable_causal_flow_graphs", enable)
    monkeypatch.setattr(code2wav, "CausalVocoder", factory)
    stage._build_backend()
    enable.assert_called_once_with(factory.return_value.decoder, 2, hift_fp16=True, hift_max_graphs=16)

    bad_stage = code2wav.MiniCPMO55Code2Wav.__new__(code2wav.MiniCPMO55Code2Wav)
    bad_stage.backend = bad_stage._model_revision = bad_stage._prompt_wav_override = None
    bad_stage.model_path = str(tmp_path)
    bad_stage.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(session_mode="duplex"),
        additional_config={"code2wav_enable_npu_graph": True, "code2wav_max_hift_npu_graphs": -1},
    )
    with pytest.raises(ValueError, match="code2wav_max_hift_npu_graphs"):
        bad_stage._build_backend()
