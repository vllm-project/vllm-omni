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
        segment_text_utf8=torch.empty(0, dtype=torch.uint8),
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

    vocoder = code2wav.CausalVocoder.__new__(code2wav.CausalVocoder)
    vocoder.silence_prefix = False
    vocoder.decoder = Mock(stream_cache={}, hift_cache_dict={})
    vocoder._render = Mock(return_value=torch.ones(4))
    item.tokens = torch.tensor([10, 11])
    audio, state = vocoder.decode(item)
    vocoder.decoder.set_stream_cache.assert_called_once_with("ref")
    assert state.started and audio.numel() == 4


def test_batched_vocoder_starts_after_empty_chunk_and_preserves_split(monkeypatch):
    vocoder = code2wav.CausalVocoder.__new__(code2wav.CausalVocoder)
    vocoder.silence_prefix = False
    vocoder._max_graph_batch = 1
    flow = torch.nn.Linear(1, 1)
    flow.pre_lookahead_len = 3
    vocoder.decoder = SimpleNamespace(
        flow=flow, bounded_vocoder=SimpleNamespace(), source_cache_len=0, hop_samples=1, prefix_wave_notch=None
    )
    setup = Mock(return_value=[SimpleNamespace(flow_cache={})])
    vocoder._flow_backend = SimpleNamespace(prepare_prompt=Mock(return_value=None), setup_batch=setup)
    monkeypatch.setattr(code2wav, "_new_bounded_vocoder_cache", lambda bv: {})
    monkeypatch.setattr(code2wav, "_vocode_single", lambda *args, **kwargs: torch.ones(1))
    monkeypatch.setattr(code2wav, "state_shape_signature", lambda state: ())
    vocoder._run_flow_batch = Mock(return_value=(torch.ones(1, 80, 20), [{}]))
    item = SimpleNamespace(
        previous=SimpleNamespace(token2wav=code2wav._TurnState({}, {}, started=False)),
        prompt_cache_id="p",
        prompt_wav="ref",
        tokens=torch.arange(13),
        last_chunk=False,
        tts_is_last_chunk=False,
    )
    ((first, state),) = vocoder.decode_batch([item])
    setup.assert_called_once_with(None, 1)
    assert state.pending == (10, 11, 12)
    item.previous.token2wav = state
    item.tokens = torch.arange(13, 25)
    item.tts_is_last_chunk = True
    ((second, state),) = vocoder.decode_batch([item])
    assert state.pending == (22, 23, 24)
    assert first.numel() + second.numel() == code2wav.SAMPLE_RATE


@pytest.mark.parametrize(
    ("options", "is_npu", "fp16"),
    [
        (None, True, False),
        ({"tts_flow_fp16": True, "tts_causal_cuda_graphs": True}, True, True),
        ({"tts_flow_fp16": True, "tts_causal_cuda_graphs": True}, False, True),
    ],
)
def test_backend_flow_precision(tmp_path, monkeypatch, options, is_npu, fp16):
    model = code2wav.MiniCPMO55Code2Wav.__new__(code2wav.MiniCPMO55Code2Wav)
    model.backend = model._model_revision = model._prompt_wav_override = None
    model.model_path = str(tmp_path)
    model.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(session_mode="duplex"),
        additional_config=options,
    )
    factory = Mock()
    monkeypatch.setattr(code2wav, "CausalVocoder", factory)
    monkeypatch.setattr(code2wav, "current_omni_platform", SimpleNamespace(is_npu=lambda: is_npu))
    model._build_backend()
    assert factory.call_args.kwargs["silence_prefix"] is True
    assert factory.call_args.kwargs["flow_fp16"] is fp16
    assert factory.call_args.kwargs["cuda_graphs"] is (not is_npu)
    assert factory.call_args.kwargs["stream_block_frames"] == 25
    model.backend = None
    model.vllm_config.model_config.stage_connector_config = {"extra": {"codec_first_chunk_frames": 16}}
    model._build_backend()
    assert factory.call_args.kwargs["stream_block_frames"] == 16


@pytest.mark.parametrize(
    ("options", "is_npu", "expected_cuda_graphs"),
    [
        (None, False, None),
        (None, True, False),
        ({"tts_causal_cuda_graphs": "false"}, False, False),
        ({"tts_causal_cuda_graphs": "0"}, False, False),
        ({"tts_causal_cuda_graphs": False}, False, False),
        ({"tts_causal_cuda_graphs": "true"}, False, True),
        ({"tts_causal_cuda_graphs": "1"}, False, True),
        ({"tts_causal_cuda_graphs": "true"}, True, False),
    ],
)
def test_backend_cuda_graphs_quoted_booleans_and_turn_mode_defaults(
    tmp_path, monkeypatch, options, is_npu, expected_cuda_graphs
):
    model = code2wav.MiniCPMO55Code2Wav.__new__(code2wav.MiniCPMO55Code2Wav)
    model.backend = model._model_revision = model._prompt_wav_override = None
    model.model_path = str(tmp_path)
    merged_opts = dict(options or {})
    merged_opts.setdefault("tts_silence_prefix", "false")
    merged_opts.setdefault("tts_cache_setup", "0")
    model.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(session_mode="duplex"),
        additional_config=options if options is None else merged_opts,
    )
    factory = Mock()
    monkeypatch.setattr(code2wav, "CausalVocoder", factory)
    monkeypatch.setattr(code2wav, "current_omni_platform", SimpleNamespace(is_npu=lambda: is_npu))
    model._build_backend()
    assert factory.call_args.kwargs["cuda_graphs"] is expected_cuda_graphs
    if options is not None:
        assert factory.call_args.kwargs["silence_prefix"] is False
        assert factory.call_args.kwargs["cache_setup"] is False

    # Turn mode must not inherit 5.5 duplex-only defaults (TF32 off, prefetch workers).
    turn_model = code2wav.MiniCPMO55Code2Wav.__new__(code2wav.MiniCPMO55Code2Wav)
    turn_model.vllm_config = SimpleNamespace(model_config=SimpleNamespace(session_mode="turn"))
    turn_extra = turn_model._extra_config()
    assert "token2wav_allow_tf32" not in turn_extra
    assert "token2wav_ref_prefetch_setup" not in turn_extra
    assert "token2wav_ref_cpu_prefetch_workers" not in turn_extra

    duplex_model = code2wav.MiniCPMO55Code2Wav.__new__(code2wav.MiniCPMO55Code2Wav)
    duplex_model.vllm_config = SimpleNamespace(model_config=SimpleNamespace(session_mode="duplex"))
    duplex_extra = duplex_model._extra_config()
    assert duplex_extra["token2wav_allow_tf32"] is False
    assert duplex_extra["token2wav_ref_prefetch_setup"] is True
    assert duplex_extra["token2wav_ref_cpu_prefetch_workers"] == 4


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
    model._prompt_wav_override = ""
    assert model._default_prompt_wav == ""
    model._prompt_wav_override = "custom.wav"
    assert model._default_prompt_wav == "custom.wav"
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


def _work_item(previous, seq, text_utf8, tokens, final):
    return code2wav._WorkItem(
        output_index=0,
        state_id="s",
        request_id="r",
        cache_epoch=0,
        chunk_seq=seq,
        prompt_cache_id="p",
        prompt_wav="ref",
        last_chunk=final,
        tokens=tokens,
        previous=previous,
        runtime_prompt_key=None,
        duplex_epoch=0,
        duplex_turn_id=0,
        segment_text_utf8=text_utf8,
        tts_is_last_chunk=final,
        segment_end=final,
        turn_end=final,
    )


def test_buffered_codes_preserve_text_until_audio_is_ready():
    model = code2wav.MiniCPMO55Code2Wav.__new__(code2wav.MiniCPMO55Code2Wav)
    model.backend = Mock()

    def step(previous, seq, text, samples, *, final=False):
        item = _work_item(previous, seq, torch.tensor(list(text.encode()), dtype=torch.uint8), torch.tensor([1]), final)
        model.backend.decode.return_value = torch.ones(samples), code2wav._TurnState({}, {})
        items = [item]
        pending = model._synthesize(items, [torch.empty(0)])
        return pending["s"], bytes(items[0].segment_text_utf8.tolist()).decode()

    state, text = step(None, 0, "The", 0)
    assert text == ""
    state, text = step(state, 1, " sky", 0)
    assert text == ""
    state, text = step(state, 2, " is", 24000)
    assert text == "The sky is"
    state, text = step(state, 3, " blue.", 24000, final=True)
    assert state is None and text == " blue."
    state, text = step(None, 0, "你好", 0)
    state, text = step(state, 1, "", 12000, final=True)
    assert state is None and text == "你好"


def test_final_empty_codec_delivers_text_once():
    from vllm_omni.engine.duplex.plugin import DuplexDataPlaneContext
    from vllm_omni.model_executor.stage_input_processors.minicpmo_5_5 import tts2code2wav

    request = SimpleNamespace(request_id="r", sampled_token_ids=[])
    payload = {
        "codes": {"audio": torch.empty(0, dtype=torch.long)},
        "meta": {
            "native_duplex": True,
            "turn_end": True,
            "llm_output_text_utf8": torch.tensor(list("结束".encode()), dtype=torch.uint8),
        },
    }
    meta = tts2code2wav(SimpleNamespace(), payload, request, is_finished=True).meta
    assert meta.last_chunk and meta.turn_end and meta.tts_is_last_chunk and not meta.text_without_audio
    item = _work_item(None, 0, meta.llm_output_text_utf8, torch.empty(0), meta.last_chunk)
    model = code2wav.MiniCPMO55Code2Wav.__new__(code2wav.MiniCPMO55Code2Wav)
    items = [item]
    audio = [torch.empty(0)]
    assert model._synthesize(items, audio) == {"s": None}
    final = items[0]
    output = SimpleNamespace(
        request_id="r",
        stage_id=2,
        finished=False,
        outputs=[SimpleNamespace(text=bytes(final.segment_text_utf8.tolist()).decode(), token_ids=[])],
        multimodal_output={
            "audio": audio[0],
            "sr": 24000,
            "meta.duplex_turn_id": 0,
            "meta.duplex_epoch": 0,
            "meta.tts_is_last_chunk": final.tts_is_last_chunk,
            "meta.duplex_audio_chunk_seq": 0,
            "meta.duplex_audio_cache_epoch": 0,
            "meta.text_without_audio": final.text_without_audio,
            "meta.turn_end": final.turn_end,
        },
    )
    ctx = DuplexDataPlaneContext(auto_responds=True, active_response_id="resp", active_response_turn_id=0)
    plane = duplex.MiniCPMO55DuplexPlugin(lambda *args: "").data_plane
    (event,) = plane.project_output(output, context=ctx)
    assert event["end_of_turn"] and event["text"] == "结束" and not event["audio_data"]
    assert not list(plane.project_output(output, context=ctx))
