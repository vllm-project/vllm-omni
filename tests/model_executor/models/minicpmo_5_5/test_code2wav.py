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
