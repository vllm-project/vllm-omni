# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
import soundfile as sf
import torch

from vllm_omni.engine.duplex.config import DuplexSessionConfig
from vllm_omni.model_executor.models.minicpmo_4_5.duplex import plugin as shared
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.policy import MiniCPMO45DuplexPolicy
from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_code2wav import default_prompt_wav
from vllm_omni.model_executor.models.minicpmo_5_5 import code2wav
from vllm_omni.model_executor.models.minicpmo_5_5.duplex import plugin as duplex

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_first_flush_holds_partial_second_block():
    vocoder = code2wav.CausalVocoder.__new__(code2wav.CausalVocoder)
    decoder = SimpleNamespace(flow=SimpleNamespace(pre_lookahead_len=3), stream=Mock(return_value=[1.0]))
    pending = list(range(38))
    vocoder._render(decoder, pending, flushed=False, final=False)
    decoder.stream.assert_called_once_with(list(range(28)), last_chunk=False, return_waveform=True)
    assert pending == list(range(25, 38))


def test_empty_initial_chunks_do_not_start_stream():
    model = code2wav.MiniCPMO55Code2Wav.__new__(code2wav.MiniCPMO55Code2Wav)
    model.backend = Mock()
    model.backend.decode.side_effect = AssertionError("unexpected stream")
    item = SimpleNamespace(
        has_payload=True,
        tokens=torch.empty(0),
        last_chunk=False,
        previous=None,
        state_id="s",
        cache_epoch=0,
        chunk_seq=0,
        prompt_cache_id="p",
        prompt_wav="ref",
        output_index=0,
    )
    for seq in (0, 1):
        item.chunk_seq = seq
        item.previous = model._synthesize([item], [torch.empty(0)])["s"]
        assert item.previous.chunk_seq == seq
        assert not item.previous.token2wav.started
    item.chunk_seq = 2
    item.last_chunk = True
    assert model._synthesize([item], [torch.empty(0)]) == {"s": None}

    # A first real payload after an empty boundary must initialize the decoder.
    vocoder = code2wav.CausalVocoder.__new__(code2wav.CausalVocoder)
    vocoder.silence_prefix = False
    vocoder.decoder = Mock(stream_cache={}, hift_cache_dict={})
    vocoder._render = Mock(return_value=torch.ones(4))
    item.tokens = torch.tensor([10, 11])
    audio, state = vocoder.decode(item)
    vocoder.decoder.set_stream_cache.assert_called_once_with("ref")
    assert state.started and audio.numel() == 4


def test_backend_without_additional_config(tmp_path, monkeypatch):
    model = code2wav.MiniCPMO55Code2Wav.__new__(code2wav.MiniCPMO55Code2Wav)
    model.backend = model._model_revision = model._prompt_wav_override = None
    model.model_path = str(tmp_path)
    model.vllm_config = SimpleNamespace(additional_config=None)
    factory = Mock()
    monkeypatch.setattr(code2wav, "CausalVocoder", factory)
    model._build_backend()
    assert factory.call_args.kwargs["silence_prefix"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("english", [True, False])
async def test_bundled_reference_matches_vocoder(tmp_path, monkeypatch, english):
    assets = tmp_path / "assets"
    assets.mkdir()
    sf.write(assets / "ref_audio_zh.wav", np.zeros(800), 16000)
    if english:
        sf.write(assets / "ref_audio_en.wav", np.zeros(1600), 16000)
    plugin = duplex.MiniCPMO55DuplexPlugin(lambda *args: None)
    monkeypatch.setattr(plugin, "_tokenizer_for", AsyncMock(return_value=None))
    runtime = await plugin.prepare_runtime_config(
        DuplexSessionConfig(), model_config=SimpleNamespace(model=str(tmp_path))
    )
    assert len(duplex.pybase64.b64decode(runtime["ref_audio_data"])) == 4 * (1600 if english else 800)
    model = code2wav.MiniCPMO55Code2Wav.__new__(code2wav.MiniCPMO55Code2Wav)
    model.model_path = str(tmp_path)
    model._prompt_wav_override = None
    assert model._default_prompt_wav == str(assets / ("ref_audio_en.wav" if english else "ref_audio_zh.wav"))
    assert default_prompt_wav(str(tmp_path)) == str(assets / "HT_ref_audio.wav")


@pytest.mark.asyncio
async def test_tool_budget_uses_resampled_count_once(monkeypatch):
    plugin = duplex.MiniCPMO55DuplexPlugin(lambda *args: None)
    plugin.protocol = SimpleNamespace(context=Mock(return_value=([1, 2], [3])), stop=4)
    tokenizer = SimpleNamespace(encode=lambda text, **kwargs: [1], convert_tokens_to_ids=lambda token: 1)
    monkeypatch.setattr(plugin, "_tokenizer_for", AsyncMock(return_value=tokenizer))
    monkeypatch.setattr(shared, "resolve_ref_audio", AsyncMock(return_value=(np.zeros(8000), 8000)))
    expected = 3 + MiniCPMO45DuplexPolicy.audio_token_count(16000)
    count = Mock(wraps=MiniCPMO45DuplexPolicy.audio_token_count)
    monkeypatch.setattr(MiniCPMO45DuplexPolicy, "audio_token_count", count)
    decode = Mock(wraps=duplex.pybase64.b64decode)
    monkeypatch.setattr(duplex.pybase64, "b64decode", decode)
    config = DuplexSessionConfig(ref_audio="test", extra_body={"realtime_tools": [{"type": "function", "name": "ask"}]})
    runtime = await plugin.prepare_runtime_config(config)
    assert decode.call_count == 0
    count.assert_called_once_with(16000)
    assert runtime["duplex_first_append_context_tokens"] == expected
