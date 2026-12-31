# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for MiniCPM-o 5.5 Stage 2 ragged Whole-Euler Flow batching (Phase 11C)."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

import vllm_omni.model_executor.models.minicpmo_5_5.code2wav as c2w
from vllm_omni.model_executor.models.minicpmo_5_5.code2wav import CausalVocoder

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _DummyFlowBackend:
    _flow_cache_suffix = 100

    def __init__(self, *, cfm_calls: list[list[int]] | None = None, att_cache: object | None = None):
        self._cfm_calls = cfm_calls
        self._att_cache = att_cache

    def _whole_euler_ragged_active(self) -> bool:
        return True

    def _autocast(self, device):
        return nullcontext()

    def prepare_prompt(self, cache_id, wav):
        return SimpleNamespace(cache_key=(cache_id, wav), mels=torch.zeros(1, 300, 80))

    def setup_batch(self, features, n):
        return [
            SimpleNamespace(
                flow_cache={
                    "conformer_cnn_cache": torch.zeros(1, 4, 2),
                    "conformer_att_cache": torch.zeros(2, 1, 2, 10, 4),
                    "estimator_cnn_cache": torch.zeros(1, 1, 2, 4),
                    "estimator_att_cache": (
                        self._att_cache if self._att_cache is not None else torch.zeros(1, 1, 2, 2, 1, 300, 4)
                    ),
                }
            )
            for _ in range(n)
        ]

    def _graph_encode(self, tokens, states, copy_outputs=False):
        return None

    def _encode_chunk(self, tokens, *, last_chunk, cnn_cache, att_cache, precaptured_checked=False):
        b, t = tokens.shape
        mel_t = t * 2 if last_chunk else (t - 3) * 2
        return torch.ones(b, mel_t, 80), cnn_cache.clone(), att_cache.clone()

    def _batch_conditioning(self, features, batch_size):
        return [300] * batch_size, torch.zeros(batch_size, 80)

    def _stack_flow_cache(self, states, *, include_conformer=True):
        return {"estimator_cnn_cache": torch.cat([s.flow_cache["estimator_cnn_cache"] for s in states], dim=2)}

    def _decode_cfm(self, hidden_t, spk, cond, *, cnn_cache, att_cache, valid_lengths=None, **kwargs):
        if self._cfm_calls is not None:
            self._cfm_calls.append(list(valid_lengths or []))
        b = int(hidden_t.shape[0])
        return hidden_t.clone(), torch.zeros(1, 1, 2 * b, 4), list(att_cache)

    def _trim_conformer_cache(self, att, prompt_len):
        return att


class _DummyBoundedVocoder:
    block_frames = 64
    hop = 480
    f0_left = 0
    f0_right = 0
    history = 0
    decoder_right = 0
    model = SimpleNamespace(conv_pre=SimpleNamespace(weight=torch.zeros(1), in_channels=80), nb_harmonics=8)

    def stream(self, mel, finalize=False):
        return torch.ones(1, int(mel.shape[-1]) * 480)


def _make_ragged_backend(
    monkeypatch,
    *,
    flow_backend: _DummyFlowBackend,
    silence_prefix: bool = True,
    patch_tensor: bool = True,
) -> CausalVocoder:
    backend = CausalVocoder.__new__(CausalVocoder)
    backend.silence_prefix = silence_prefix
    backend._max_graph_batch = 16
    backend._flow_backend = flow_backend
    fake_cuda_dev = torch.device("cuda", 0)
    backend.decoder = SimpleNamespace(
        flow=SimpleNamespace(pre_lookahead_len=3, parameters=lambda: iter([SimpleNamespace(device=fake_cuda_dev)])),
        bounded_vocoder=_DummyBoundedVocoder(),
        source_cache_len=0,
        hop_samples=480,
        prefix_wave_notch=None,
    )
    if patch_tensor:
        orig_tensor = torch.tensor

        def fake_tensor(data, *args, **kwargs):
            kwargs.pop("pin_memory", None)
            return orig_tensor(data, *args, **kwargs)

        monkeypatch.setattr(torch, "tensor", fake_tensor)
        monkeypatch.setattr(torch.Tensor, "to", lambda self, *a, **k: self)
    return backend


def _item(n_tokens: int, *, last: bool = False, previous: object = None) -> SimpleNamespace:
    return SimpleNamespace(
        previous=previous,
        tokens=torch.arange(n_tokens, dtype=torch.int32),
        last_chunk=last,
        prompt_cache_id="v1",
        prompt_wav="v1.wav",
    )


def test_decode_batch_ragged_flow_merges_mixed_cache_and_terminal_rows(monkeypatch):
    cfm_calls: list[list[int]] = []
    backend = _make_ragged_backend(monkeypatch, flow_backend=_DummyFlowBackend(cfm_calls=cfm_calls))
    monkeypatch.setattr(c2w, "_trim_streaming_cache", lambda att, p, s: att)
    monkeypatch.setattr(c2w, "_batched_vocode_nonfinal", lambda *a, **k: None)
    monkeypatch.setattr(c2w, "_batched_vocode_final", lambda *a, **k: None)

    prev_cache = {
        "conformer_cnn_cache": torch.zeros(1, 4, 2),
        "conformer_att_cache": torch.zeros(2, 1, 2, 14, 4),
        "estimator_cnn_cache": torch.zeros(1, 1, 2, 4),
        "estimator_att_cache": torch.zeros(1, 1, 2, 2, 1, 350, 4),
    }
    prev_hift = c2w._new_bounded_vocoder_cache(backend.decoder.bounded_vocoder)
    prev_hift["first_chunk"].zero_()
    prev_state = c2w._TurnState(prev_cache, prev_hift, pending=(1, 2, 3), flushed=True, mel_floor=0)
    prev = SimpleNamespace(token2wav=prev_state)
    items = [_item(25), _item(25, previous=prev), _item(9, last=True, previous=prev)]
    out = backend.decode_batch(items)
    assert len(out) == 3
    assert cfm_calls == [[50, 50, 24]]
    assert out[0][0].numel() == 50 * 480
    assert out[1][0].numel() == 50 * 480
    assert out[2][0].numel() == 24 * 480


def test_decode_batch_homogeneous_terminal_rows_keep_exact_path(monkeypatch):
    exact_calls: list[bool] = []
    backend = _make_ragged_backend(monkeypatch, flow_backend=_DummyFlowBackend())
    monkeypatch.setattr(c2w, "_batched_vocode_final", lambda *a, **k: None)

    def run_exact(flow_backend, tokens, features, states, *, last_chunk):
        exact_calls.append(last_chunk)
        return torch.ones(tokens.shape[0], 24, 80), [state.flow_cache for state in states]

    backend._run_flow_batch = run_exact
    monkeypatch.setattr(
        CausalVocoder,
        "_run_flow_ragged_batch",
        staticmethod(lambda *a, **k: pytest.fail("homogeneous terminal rows used ragged Flow")),
    )
    items = [_item(9, last=True) for _ in range(2)]

    out = backend.decode_batch(items)
    assert len(out) == 2
    assert exact_calls == [True]


def test_decode_batch_ragged_flow_error_restores_resident_layout(monkeypatch):
    class DummyPool:
        n_timesteps = 1
        depth = 1
        heads = 1
        head_dim = 1
        dtype = torch.float32
        device = torch.device("cpu")
        suffix = 1
        frames = 400

    handle = object.__new__(c2w.ResidentAttCache)
    handle.pool = DummyPool()
    handle.slot = 0
    handle.layout = [1]

    backend = _make_ragged_backend(
        monkeypatch,
        flow_backend=_DummyFlowBackend(att_cache=handle),
        silence_prefix=False,
        patch_tensor=False,
    )

    def fail_ragged(flow_backend, sub_codes, sub_rows, sub_last, *, device):
        sub_rows[0].flow_cache["estimator_att_cache"].layout = [99]
        raise RuntimeError("ragged Flow failure")

    monkeypatch.setattr(CausalVocoder, "_run_flow_ragged_batch", staticmethod(fail_ragged))
    items = [_item(25), _item(9, last=True)]

    with pytest.raises(RuntimeError, match="ragged Flow failure"):
        backend.decode_batch(items)
    assert handle.layout == [1]


def test_single_25_code_turn_preserves_onset_padding_in_batched_and_serial(monkeypatch):
    """A single 25-code turn (28 with silence prefix) must keep its non-final first pass and 160ms onset zeros."""
    calls: list[tuple[int, bool]] = []
    backend = _make_ragged_backend(monkeypatch, flow_backend=_DummyFlowBackend(), silence_prefix=True)
    backend.decoder.source_cache_len = 3840
    monkeypatch.setattr(c2w, "_batched_vocode_final", lambda *a, **k: None)
    monkeypatch.setattr(c2w, "_batched_vocode_nonfinal", lambda *a, **k: None)

    def fake_run_flow(flow_backend, tokens, features, states, *, last_chunk):
        calls.append((int(tokens.shape[1]), bool(last_chunk)))
        mel_t = int(tokens.shape[1]) * 2 if last_chunk else (int(tokens.shape[1]) - 3) * 2
        return torch.ones(int(tokens.shape[0]), 80, mel_t), [state.flow_cache for state in states]

    backend._run_flow_batch = fake_run_flow

    # Single-chunk 25-code turn: 3 silence + 25 = 28 -> split [(28, False), (3, True)] with 3840 leading zeros.
    ((wav25, _),) = backend.decode_batch([_item(25, last=True)])
    assert calls == [(28, False), (3, True)]
    assert wav25.numel() == 30720
    assert torch.all(wav25[:3840] == 0)

    # Single-chunk 24-code turn: 3 silence + 24 = 27 -> single final pass [(27, True)], 25920 samples.
    calls.clear()
    ((wav24, _),) = backend.decode_batch([_item(24, last=True)])
    assert calls == [(27, True)]
    assert wav24.numel() == 25920

    # Multi-chunk (already flushed) 25-code final chunk: 3 lookahead + 25 = 28 -> single terminal pass [(28, True)].
    calls.clear()
    prev_hift = c2w._new_bounded_vocoder_cache(backend.decoder.bounded_vocoder)
    prev_hift["first_chunk"].zero_()
    prev_state = c2w._TurnState(
        backend._flow_backend.setup_batch(None, 1)[0].flow_cache,
        prev_hift,
        pending=(1, 2, 3),
        flushed=True,
        mel_floor=0,
    )
    ((wav_cont25, _),) = backend.decode_batch([_item(25, last=True, previous=SimpleNamespace(token2wav=prev_state))])
    assert calls == [(28, True)]
    assert wav_cont25.numel() == 28 * 2 * 480

    # Serial _render path shares the same threshold rule for unflushed vs flushed 25-code turns.
    serial_calls: list[tuple[int, bool]] = []

    class _FakeDecoder:
        flow = SimpleNamespace(pre_lookahead_len=3)
        bounded_vocoder = SimpleNamespace(block_frames=64)

        def stream(self, codes, *, last_chunk=False, return_waveform=True):
            serial_calls.append((len(codes), bool(last_chunk)))
            mel_t = len(codes) * 2 if last_chunk else (len(codes) - 3) * 2
            pad = 3840 if (len(serial_calls) == 1 and not last_chunk) else 0
            return torch.zeros(pad + mel_t * 480, dtype=torch.float32)

    serial_dec = _FakeDecoder()
    pending25 = [c2w.SILENCE_CODE] * 3 + list(range(25))
    serial_wav25 = backend._render(serial_dec, pending25, flushed=False, final=True)
    assert serial_calls == [(28, False), (3, True)]
    assert serial_wav25.numel() == 30720

    serial_calls.clear()
    pending_flushed25 = [1, 2, 3] + list(range(25))
    backend._render(serial_dec, pending_flushed25, flushed=True, final=True)
    assert serial_calls == [(28, True)]


def test_setup_lookahead_from_prompt_uses_prompt_prefix():
    """BatchedToken2Wav setup_lookahead_from_prompt matches Token2wav.set_stream_cache prompt[:, :3]."""
    from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.token2wav import BatchedToken2Wav, PromptFeatures

    seen_tokens: list[torch.Tensor] = []
    backend = BatchedToken2Wav.__new__(BatchedToken2Wav)
    backend._setup_lookahead_from_prompt = True
    backend._flow_cache_suffix = 100
    backend._watchdog = SimpleNamespace(phase=lambda *a, **k: None)
    backend._pre_lookahead_len = lambda: 3
    backend._autocast = lambda _dev: nullcontext()
    backend._project_speakers = lambda spk: spk
    backend._cfm_watchdog_mode = lambda: "eager"
    backend._split_flow_cache = lambda cache, b: [cache for _ in range(b)]

    def fake_encode(tokens, *, last_chunk, cnn_cache, att_cache):
        seen_tokens.append(tokens.clone())
        return torch.zeros(1, 8, 80), torch.zeros(1, 1, 1), torch.zeros(1, 1, 1, 1, 1)

    backend._encode_chunk = fake_encode
    backend._decode_cfm = lambda *a, **k: (torch.zeros(1, 80, 8), torch.zeros(1, 1, 2, 1), [torch.zeros(1)])

    feats = PromptFeatures(
        cache_key=("id", "wav"),
        speech_tokens=torch.tensor([[11, 22, 33, 44]], dtype=torch.int32),
        speaker_embedding=torch.zeros(1, 192),
        mels=torch.zeros(1, 8, 80),
    )
    backend._create_initial_states(feats, 1)
    assert seen_tokens[0].tolist() == [[11, 22, 33, 44, 11, 22, 33]]

    # Default (False) retains legacy _SILENCE_TOKEN lookahead for 4.5 compatibility.
    seen_tokens.clear()
    backend._setup_lookahead_from_prompt = False
    backend._create_initial_states(feats, 1)
    assert seen_tokens[0].tolist() == [[11, 22, 33, 44, 4218, 4218, 4218]]
