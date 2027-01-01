# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import sys
from types import SimpleNamespace

import pytest
import torch

from vllm_omni.model_executor.models.minicpmo_5_5.code2wav import SILENCE_CODE, CausalVocoder

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _Decoder:
    prefix_mel_floor_frames: int = 0

    def __init__(self):
        self.prefix_wave_notch = None
        self.cache = {}
        self.flow = SimpleNamespace(pre_lookahead_len=3)
        self.bounded_vocoder = SimpleNamespace()

    def set_stream_cache(self, prompt):
        self._stream_prompt = prompt
        self.cache[prompt] = 1
        self.stream_cache = {"offset": torch.tensor(0)}
        self.hift_cache_dict = {"previous": 0}

    def stream(self, tokens, *, last_chunk, return_waveform):
        self.stream_cache["offset"] += len(tokens)
        self.hift_cache_dict["previous"] += sum(tokens)
        return [self.stream_cache["offset"].item(), self.hift_cache_dict["previous"]]


@pytest.mark.parametrize("prefix", [True, False])
def test_flow_cache_only_allocates_active_solver_steps(monkeypatch, tmp_path, prefix):
    class Decoder(_Decoder):
        def __init__(self, path, *, float16, n_timesteps):
            super().__init__()
            self.n_timesteps = n_timesteps
            self.flow.decoder = SimpleNamespace(
                cnn_cache_buffer=torch.zeros(16, 2, 3),
                att_cache_buffer=torch.zeros(16, 2, 4),
            )

    monkeypatch.setitem(sys.modules, "stepaudio2", SimpleNamespace(Token2wav=Decoder))
    decoder = CausalVocoder(tmp_path, silence_prefix=prefix).decoder
    assert decoder.prefix_wave_notch == ((6, 1.5) if prefix else None)
    solver = decoder.flow.decoder
    assert decoder.n_timesteps == 10
    for buffer in (solver.cnn_cache_buffer, solver.att_cache_buffer):
        assert buffer.shape[0] == decoder.n_timesteps
        assert buffer.untyped_storage().nbytes() == buffer.numel() * buffer.element_size()


def test_interleaved_causal_streams():
    backend = CausalVocoder.__new__(CausalVocoder)
    backend.decoder = _Decoder()
    backend.silence_prefix = False

    def decode(tokens, state=None, final=False):
        previous = SimpleNamespace(token2wav=state) if state else None
        return backend.decode(
            SimpleNamespace(previous=previous, tokens=torch.tensor(tokens), last_chunk=final, prompt_wav="shared.wav")
        )

    _, first = decode([1, 2, 3, 4])
    _, second = decode([10, 10, 10, 10])
    marker, first = decode([], first)
    assert not marker.numel()
    assert decode([5], first, final=True)[0].tolist() == [5, 15]
    assert decode([], second, final=True)[0].tolist() == [4, 40]
    backend.evict_prompt("shared", "shared.wav")
    assert not backend.decoder.cache


def test_short_turn_silence_padding():
    backend = CausalVocoder.__new__(CausalVocoder)
    backend.decoder = _Decoder()
    backend.silence_prefix = True
    item = SimpleNamespace(previous=None, tokens=torch.tensor([7]), last_chunk=True, prompt_wav="ref.wav")
    audio, state = backend.decode(item)
    assert audio.tolist() == [8, 7 + 7 * SILENCE_CODE]
    assert not state.pending


def test_interleaved_solver_buffers_are_request_local():
    class SharedBufferDecoder(_Decoder):
        def set_stream_cache(self, prompt):
            super().set_stream_cache(prompt)
            solver = self.flow.decoder
            self.stream_cache["estimator_cnn_cache"] = solver.cnn_cache_buffer.fill_(1)
            self.stream_cache["estimator_att_cache"] = solver.att_cache_buffer[:, 1:3].fill_(2)

        def stream(self, tokens, *, last_chunk, return_waveform):
            cache = self.stream_cache
            solver = self.flow.decoder
            result = [cache["estimator_cnn_cache"].item(), cache["estimator_att_cache"].sum().item()]
            cache["estimator_cnn_cache"] = solver.cnn_cache_buffer.fill_(tokens[0])
            cache["estimator_att_cache"] = solver.att_cache_buffer[:, 1:3].fill_(tokens[0])
            return result

    backend = CausalVocoder.__new__(CausalVocoder)
    backend.decoder = SharedBufferDecoder()
    backend.decoder.flow.decoder = SimpleNamespace(cnn_cache_buffer=torch.zeros(1), att_cache_buffer=torch.zeros(2, 4))
    backend.silence_prefix = False

    def decode(token, count, state=None):
        previous = SimpleNamespace(token2wav=state) if state else None
        return backend.decode(
            SimpleNamespace(
                previous=previous, tokens=torch.full((count,), token), last_chunk=state is not None, prompt_wav="a.wav"
            )
        )

    _, pending = decode(3, 4)
    _, running = decode(7, 25)
    assert decode(4, 1, pending)[0].tolist() == [1, 8]
    assert decode(5, 1, running)[0].tolist() == [7, 28]


def test_prefix_mel_budget_is_request_local():
    class Decoder(_Decoder):
        def stream(self, tokens, *, last_chunk, return_waveform):
            budget = self.prefix_mel_floor_frames
            self.prefix_mel_floor_frames = 0
            return [budget]

    backend = CausalVocoder.__new__(CausalVocoder)
    backend.decoder = Decoder()
    backend.silence_prefix = True
    item = SimpleNamespace(previous=None, tokens=torch.ones(7), last_chunk=False, prompt_wav="ref.wav")
    start, state = backend.decode(item)
    assert start[-1] == 2
    assert backend.decode(item)[0][-1] == 2
    item.previous = SimpleNamespace(token2wav=state)
    item.last_chunk = True
    assert backend.decode(item)[0][-1] == 0


@pytest.mark.parametrize("prefix", [True, False])
def test_causal_first_flush_and_end_of_turn(prefix):
    backend = CausalVocoder.__new__(CausalVocoder)
    backend.decoder = _Decoder()
    backend.silence_prefix = prefix

    def decode(n, state=None, final=False):
        previous = SimpleNamespace(token2wav=state) if state else None
        return backend.decode(
            SimpleNamespace(
                previous=previous, tokens=torch.ones(n, dtype=torch.long), last_chunk=final, prompt_wav="ref.wav"
            )
        )

    first, state = decode(6)
    assert first.numel() == 0
    audio, state = decode(1 if prefix else 4, state)
    assert audio.shape == (24000,)
    assert not audio[:-2].any()
    assert state.pending == (1, 1, 1)
    assert audio[-2] == 10
    assert state.flushed
    full, state = decode(25, state)
    assert full.shape == (24000,)
    assert full[-2] == 38
    tail, state = decode(0, state, final=True)
    assert tail.numel() == 2
    assert tail[0] == 41
    assert not state.pending


def test_unit_aligned_transport_has_no_duplicate_lookahead():
    from vllm_omni.model_executor.stage_input_processors.minicpmo_5_5 import tts2code2wav

    manager = SimpleNamespace()
    request = SimpleNamespace(request_id="r1", sampled_token_ids=[])

    def send(n, finished):
        payload = {"codes": {"audio": torch.arange(n)}, "meta": {"native_duplex": True}}
        return tts2code2wav(manager, payload, request, is_finished=finished)

    first = send(4, True)
    assert first.meta.codec_left_context_frames == 0
    assert first.codes.audio.tolist() == [0, 1, 2, 3]


@pytest.mark.parametrize("length", [120320, 32000])
def test_causal_prompt_preserves_duration(length):
    from vllm_omni.model_executor.models.minicpmo_5_5.code2wav import MiniCPMO55Code2Wav

    model = MiniCPMO55Code2Wav.__new__(MiniCPMO55Code2Wav)
    original = torch.linspace(-1, 1, length)
    wave, rate = model._prepare_reference(original, 16000)
    assert rate == 16000
    torch.testing.assert_close(wave, original)


def test_unit_aligned_empty_boundary_only_queues_transcript_once():
    from vllm_omni.model_executor.stage_input_processors.minicpmo_5_5 import tts2code2wav

    manager = SimpleNamespace()
    request = SimpleNamespace(request_id="r1", sampled_token_ids=[])

    def send(n, text, turn_end=False):
        meta = {
            "turn_end": turn_end,
            "native_duplex": True,
            "llm_output_text_utf8": torch.tensor(list(text.encode()), dtype=torch.uint8),
        }
        payload = {"codes": {"audio": torch.arange(n)}, "meta": meta}
        return tts2code2wav(manager, payload, request, is_finished=True).meta

    empty = send(0, " Two")
    assert empty.code_flat_numel == 0
    assert empty.llm_output_text_utf8 is None
    assert bytes(send(5, " plus").llm_output_text_utf8.tolist()) == b" Two plus"
    assert bytes(send(4, " two").llm_output_text_utf8.tolist()) == b" two"
    assert send(0, " is").llm_output_text_utf8 is None
    final = send(0, " four.", turn_end=True)
    assert final.last_chunk and final.code_flat_numel == 0
    assert bytes(final.llm_output_text_utf8.tolist()) == b" is four."


def test_shared_prompt_setup_is_private_and_evicted():
    backend = CausalVocoder.__new__(CausalVocoder)
    backend.decoder = _Decoder()
    backend._cache_setup = True
    backend.silence_prefix = False
    item = SimpleNamespace(previous=None, tokens=torch.tensor([9, 10]), last_chunk=True, prompt_wav="shared")
    first, state = backend.decode(item)
    state.flow_cache["offset"].fill_(90)
    saved = backend._setup
    second, other = backend.decode(item)
    assert backend._setup is saved
    torch.testing.assert_close(first, second)
    assert other.flow_cache["offset"].item() == 2
    backend.evict_prompt("id", "shared")
    assert backend._setup is None


@pytest.mark.parametrize("frames", [True, 53.9, 0, -1, 54])
def test_npu_hift_block_frames(monkeypatch, tmp_path, frames):
    from vllm_omni.model_executor.models.minicpmo_5_5 import code2wav

    monkeypatch.setattr(code2wav, "current_omni_platform", SimpleNamespace(is_npu=lambda: True))
    backend = SimpleNamespace(decoder=_Decoder())
    monkeypatch.setattr(code2wav, "CausalVocoder", lambda *args, **kwargs: backend)
    stage = code2wav.MiniCPMO55Code2Wav.__new__(code2wav.MiniCPMO55Code2Wav)
    stage.backend = stage._model_revision = stage._prompt_wav_override = None
    stage.model_path = str(tmp_path)
    stage.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(session_mode="duplex"),
        additional_config={"tts_hift_block_frames": frames},
    )

    if frames == 54:
        stage._build_backend()
        assert backend.decoder.bounded_vocoder.block_frames == 54
        assert stage.backend is backend
    else:
        with pytest.raises(ValueError, match="tts_hift_block_frames must be a positive integer"):
            stage._build_backend()


def test_batched_turn_stage_uses_original_hift(monkeypatch):
    from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_code2wav import MiniCPMO45Code2Wav
    from vllm_omni.model_executor.models.minicpmo_5_5.code2wav import MiniCPMO55Code2Wav
    from vllm_omni.model_executor.models.minicpmo_5_5.pipeline import (
        MINICPMO_5_5_AUDIO_PIPELINE,
        MINICPMO_5_5_TURN_PIPELINE,
    )

    model = MiniCPMO55Code2Wav.__new__(MiniCPMO55Code2Wav)
    model.backend = None
    model.vllm_config = SimpleNamespace(model_config=SimpleNamespace(session_mode="turn"))
    calls = []
    monkeypatch.setattr(MiniCPMO45Code2Wav, "_build_backend", lambda m: calls.append(m._token2wav_asset_dir))
    monkeypatch.setattr(MiniCPMO45Code2Wav, "_synthesize", lambda m, items, outputs: {"turn": None})
    model._build_backend()
    assert calls == ["token2wav_causal_vocoder"]
    assert model._original_hift and model._synthesize([], []) == {"turn": None}
    assert MINICPMO_5_5_TURN_PIPELINE.stages[1].async_chunk_process_next_stage_input_func.endswith(
        ".tts2code2wav_async_chunk"
    )
    assert MINICPMO_5_5_AUDIO_PIPELINE.stages[1].async_chunk_process_next_stage_input_func.endswith(".tts2code2wav")
    assert MINICPMO_5_5_AUDIO_PIPELINE.stages[0].sampling_constraints["ignore_eos"]
    assert "ignore_eos" not in MINICPMO_5_5_TURN_PIPELINE.stages[0].sampling_constraints


@pytest.mark.parametrize(
    "variable,block,silence_prefix", [(False, 25, True), (True, 25, True), (False, 13, True), (False, 13, False)]
)
def test_causal_warmup_covers_partial_chunks_and_discards_prompt(variable, block, silence_prefix):
    turns: list[list[tuple[int, bool]]] = []

    class Decoder(_Decoder):
        def set_stream_cache(self, prompt):
            super().set_stream_cache(prompt)
            turns.append([])

        def stream(self, tokens, *, last_chunk, return_waveform):
            turns[-1].append((len(tokens), last_chunk))
            return []

    backend = CausalVocoder.__new__(CausalVocoder)
    backend.decoder = Decoder()
    backend.silence_prefix = silence_prefix
    backend._stream_block_frames = block
    backend._warmup("ref", variable_chunks=variable)
    if block == 13:
        expected_first = 16 if silence_prefix else 13
        assert turns[3:] == [[(expected_first, False), (15, False)]] * 3
        turns = turns[:3]
    assert backend.decoder.cache == {} and backend._setup is None
    assert {t[0][0] for t in turns} == (set(range(10, 29)) if variable else {28})
    assert {t[-1][0] for t in turns} == (set(range(3, 28)) if variable else {3})
    for turn in turns:
        assert turn[1:-1] == [(28, False)] * 3
        assert not turn[0][1] and turn[-1][1]


@pytest.mark.parametrize("warmup_tails", [False, True])
def test_stream_warmup_replays_full_history_and_keeps_clean_prompt(warmup_tails):
    calls = []
    tail_offsets = []

    class Decoder(_Decoder):
        def stream(self, tokens, *, last_chunk, return_waveform):
            assert not self.hift_cache_dict.get("finalized")
            if last_chunk:
                tail_offsets.append(self.stream_cache["offset"].item())
                self.hift_cache_dict["finalized"] = True
            calls.append((len(tokens), last_chunk))
            return super().stream(tokens, last_chunk=last_chunk, return_waveform=return_waveform)

    backend = CausalVocoder.__new__(CausalVocoder)
    backend.decoder = Decoder()
    backend.silence_prefix = backend._cache_setup = True
    backend._stream_block_frames = 13
    backend.warmup_stream("ref", warmup_tails=warmup_tails)
    # The third full unit reuses the 100-frame history of the second.
    assert calls[:5] == [(16, False), (15, False), (28, False), (28, False), (28, False)]
    assert calls[5:] == ([(n, True) for n in range(3, 28)] if warmup_tails else [(3, True)])
    history = sum(n for n, _ in calls[:5])
    assert tail_offsets == [history] * (25 if warmup_tails else 1)
    assert backend._setup is not None
    item = SimpleNamespace(
        previous=None,
        tokens=torch.ones(13, dtype=torch.long),
        last_chunk=False,
        tts_is_last_chunk=False,
        prompt_wav="ref",
    )
    _, state = backend.decode(item)
    assert state.flow_cache["offset"].item() == 16
    assert state.hift_cache["previous"] == 3 * SILENCE_CODE + 13


def test_streaming_codec_block_overlaps_talker_and_preserves_tail():
    from vllm_omni.model_executor.stage_input_processors.minicpmo_5_5 import tts2code2wav

    manager = SimpleNamespace(connector=SimpleNamespace(config={"codec_chunk_frames": 13}))
    request = SimpleNamespace(request_id="s", sampled_token_ids=[], sampling_params=SimpleNamespace(stop_token_ids=[1]))

    def send(codes, stop):
        request.sampled_token_ids = [1] if stop else []
        meta = {
            "native_duplex": True,
            "duplex_epoch": 0,
            "duplex_turn_id": 1,
            "turn_end": True,
            "streaming_condition_seq": 2,
            "llm_output_text_utf8": torch.tensor([98], dtype=torch.uint8),
        }
        return tts2code2wav(manager, {"codes": {"audio": torch.tensor(codes)}, "meta": meta}, request)

    assert send(list(range(12)), False) is None
    block = send([12, 13], False)
    assert block.codes.audio.tolist() == list(range(13))
    assert block.meta.chunk_seq == 0 and not block.meta.last_chunk and not block.meta.turn_end
    assert block.meta.llm_output_text_utf8.tolist() == [98]
    assert send(list(range(14, 25)), False) is None
    tail = send([], True)
    assert tail.meta.chunk_seq == 1 and tail.meta.last_chunk and tail.meta.turn_end
    assert tail.codes.audio.tolist() == list(range(13, 25))
    assert not tail.meta.llm_output_text_utf8.numel()
    assert send([], True) is None


@pytest.mark.parametrize("empty_start", [True, False])
def test_causal_partial_units_keep_lookahead_and_one_second_cadence(empty_start):
    from vllm_omni.model_executor.models.minicpmo_5_5.code2wav import _TurnState

    calls = []

    class Decoder(_Decoder):
        def stream(self, tokens, *, last_chunk, return_waveform):
            calls.append((tokens, last_chunk))
            return super().stream(tokens, last_chunk=last_chunk, return_waveform=return_waveform)

    backend = CausalVocoder.__new__(CausalVocoder)
    backend.decoder = Decoder()
    backend.silence_prefix = True
    backend._stream_block_frames = 13
    state = SimpleNamespace(token2wav=_TurnState({}, {}, started=False)) if empty_start else None

    def decode(codes, boundary, last=False):
        nonlocal state
        item = SimpleNamespace(
            previous=state,
            tokens=torch.tensor(codes),
            last_chunk=last,
            tts_is_last_chunk=boundary,
            prompt_wav="ref.wav",
        )
        wave, cache = backend.decode(item)
        state = SimpleNamespace(token2wav=cache)
        return wave.numel()

    for offset in (0, 25):
        first = decode(list(range(offset, offset + 13)), False)
        second = decode(list(range(offset + 13, offset + 25)), True)
        assert first == 13 * 960 and first + second == 24000
    decode([], True, True)
    assert [len(codes) for codes, _ in calls] == [16, 15, 16, 15, 3]
    assert [code for codes, last in calls for code in (codes if last else codes[:-3])] == [SILENCE_CODE] * 3 + list(
        range(50)
    )
    assert state is not None and not state.token2wav.pending


def test_only_opening_unit_overlaps_talker_with_first_chunk_override():
    from vllm_omni.model_executor.stage_input_processors.minicpmo_5_5 import tts2code2wav

    manager = SimpleNamespace(
        connector=SimpleNamespace(config={"extra": {"codec_first_chunk_frames": 13, "codec_chunk_frames": 25}})
    )
    request = SimpleNamespace(request_id="s", sampled_token_ids=[])

    def send(n, finished):
        data = {"codes": {"audio": torch.arange(n)}, "meta": {"native_duplex": True}}
        return tts2code2wav(manager, data, request, is_finished=finished)

    assert send(13, False).meta.code_flat_numel == 13
    assert send(12, True).meta.code_flat_numel == 12
    assert send(13, False) is None
    assert send(12, True).meta.code_flat_numel == 25


def test_early_first_flush_waits_for_real_vocoder_output():
    backend = CausalVocoder.__new__(CausalVocoder)
    backend.decoder = _Decoder()
    backend.silence_prefix = True
    backend._first_flush_min = 8
    item = SimpleNamespace(previous=None, tokens=torch.arange(4), last_chunk=False, prompt_wav="ref")
    wave, state = backend.decode(item)
    assert not wave.numel() and not state.flushed
    item.previous = SimpleNamespace(token2wav=state)
    item.tokens = torch.tensor([4])
    wave, state = backend.decode(item)
    assert wave.numel() == 24000 and state.flushed
    assert wave[-2] == 8
    assert state.pending == (2, 3, 4)


def test_clone_cache_deep_copies_nested_containers():
    original = {
        "flat": torch.tensor([1.0]),
        "nested": {"list": [torch.tensor([2.0])], "tuple": (torch.tensor([3.0]), 4)},
    }
    cloned = CausalVocoder._clone_cache(original)
    cloned["flat"].fill_(9.0)
    cloned["nested"]["list"][0].fill_(8.0)
    cloned["nested"]["list"].append(torch.tensor([7.0]))
    cloned["nested"]["tuple"][0].fill_(6.0)
    assert original["flat"].item() == 1.0
    assert len(original["nested"]["list"]) == 1 and original["nested"]["list"][0].item() == 2.0
    assert original["nested"]["tuple"][0].item() == 3.0


@pytest.mark.parametrize("tail_count", [0, 5])
def test_partial_opening_keeps_delayed_speech_before_silence(tail_count):
    class Decoder(_Decoder):
        def stream(self, tokens, *, last_chunk, return_waveform):
            delayed = self.hift_cache_dict.get("delayed", [SILENCE_CODE] * 4)
            frames = delayed + (tokens if last_chunk else tokens[:-3])
            if not last_chunk:
                self.hift_cache_dict["delayed"] = frames[-4:]
                frames = frames[:-4]
            return torch.tensor(frames).repeat_interleave(960)

    backend = CausalVocoder.__new__(CausalVocoder)
    backend.decoder = Decoder()
    backend.silence_prefix = True
    backend._stream_block_frames = 13
    item = SimpleNamespace(previous=None, prompt_wav="ref", last_chunk=False, tts_is_last_chunk=False)

    def decode(codes):
        item.tokens = torch.tensor(codes, dtype=torch.long)
        wave, cache = backend.decode(item)
        item.previous = SimpleNamespace(token2wav=cache)
        return wave

    opening = list(range(1, 14 + tail_count))
    first = decode(opening[:13])
    item.tts_is_last_chunk = True
    second = decode(opening[13:])
    assert first.numel() == 13 * 960 and second.numel() == 12 * 960
    next_unit = list(range(100, 125))
    third = decode(next_unit)
    item.last_chunk = True
    audio = torch.cat([first, second, third, decode([])])
    expected = [SILENCE_CODE] * 7 + opening + [SILENCE_CODE] * (12 - tail_count) + next_unit
    torch.testing.assert_close(audio, torch.tensor(expected, dtype=torch.float32).repeat_interleave(960))
