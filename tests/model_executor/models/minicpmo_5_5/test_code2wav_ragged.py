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


def test_decode_batch_ragged_flow_merges_mixed_cache_and_terminal_rows(monkeypatch):
    cfm_calls: list[list[int]] = []

    class DummyFlowBackend:
        _flow_cache_suffix = 100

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
                        "estimator_att_cache": torch.zeros(1, 1, 2, 2, 1, 300, 4),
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
            return {
                "estimator_cnn_cache": torch.cat([s.flow_cache["estimator_cnn_cache"] for s in states], dim=2),
            }

        def _decode_cfm(self, hidden_t, spk, cond, *, cnn_cache, att_cache, valid_lengths=None, **kwargs):
            cfm_calls.append(list(valid_lengths or []))
            b = int(hidden_t.shape[0])
            return hidden_t.clone(), torch.zeros(1, 1, 2 * b, 4), list(att_cache)

        def _trim_conformer_cache(self, att, prompt_len):
            return att

    class DummyBoundedVocoder:
        block_frames = 64
        hop = 480
        f0_left = 0
        f0_right = 0
        history = 0
        decoder_right = 0
        model = SimpleNamespace(conv_pre=SimpleNamespace(weight=torch.zeros(1), in_channels=80), nb_harmonics=8)

        def stream(self, mel, finalize=False):
            return torch.ones(1, int(mel.shape[-1]) * 480)

    backend = CausalVocoder.__new__(CausalVocoder)
    backend.silence_prefix = True
    backend.early_first_packet = False
    backend._max_graph_batch = 16
    backend._flow_backend = DummyFlowBackend()
    fake_cuda_dev = torch.device("cuda", 0)
    backend.decoder = SimpleNamespace(
        flow=SimpleNamespace(pre_lookahead_len=3, parameters=lambda: iter([SimpleNamespace(device=fake_cuda_dev)])),
        bounded_vocoder=DummyBoundedVocoder(),
        source_cache_len=0,
        hop_samples=480,
        prefix_wave_notch=None,
    )
    monkeypatch.setattr(c2w, "_trim_streaming_cache", lambda att, p, s: att)
    monkeypatch.setattr(c2w, "_batched_vocode_nonfinal", lambda *a, **k: None)
    monkeypatch.setattr(c2w, "_batched_vocode_final", lambda *a, **k: None)
    orig_tensor = torch.tensor

    def fake_tensor(data, *args, **kwargs):
        kwargs.pop("pin_memory", None)
        return orig_tensor(data, *args, **kwargs)

    monkeypatch.setattr(torch, "tensor", fake_tensor)
    monkeypatch.setattr(torch.Tensor, "to", lambda self, *a, **k: self)

    prev_cache = {
        "conformer_cnn_cache": torch.zeros(1, 4, 2),
        "conformer_att_cache": torch.zeros(2, 1, 2, 14, 4),
        "estimator_cnn_cache": torch.zeros(1, 1, 2, 4),
        "estimator_att_cache": torch.zeros(1, 1, 2, 2, 1, 350, 4),
    }
    prev_hift = c2w._new_bounded_vocoder_cache(backend.decoder.bounded_vocoder)
    prev_hift["first_chunk"].zero_()
    prev_state = c2w._TurnState(prev_cache, prev_hift, pending=(1, 2, 3), flushed=True, mel_floor=0)
    items = [
        SimpleNamespace(
            previous=None,
            tokens=torch.arange(25, dtype=torch.int32),
            last_chunk=False,
            prompt_cache_id="v1",
            prompt_wav="v1.wav",
        ),
        SimpleNamespace(
            previous=SimpleNamespace(token2wav=prev_state),
            tokens=torch.arange(25, dtype=torch.int32),
            last_chunk=False,
            prompt_cache_id="v1",
            prompt_wav="v1.wav",
        ),
        SimpleNamespace(
            previous=SimpleNamespace(token2wav=prev_state),
            tokens=torch.arange(9, dtype=torch.int32),
            last_chunk=True,
            prompt_cache_id="v1",
            prompt_wav="v1.wav",
        ),
    ]
    out = backend.decode_batch(items)
    assert len(out) == 3
    assert cfm_calls == [[50, 50, 24]]
    assert out[0][0].numel() == 50 * 480
    assert out[1][0].numel() == 50 * 480
    assert out[2][0].numel() == 24 * 480


def test_decode_batch_homogeneous_terminal_rows_keep_exact_path(monkeypatch):
    exact_calls: list[bool] = []

    class DummyFlowBackend:
        _flow_cache_suffix = 100

        def _whole_euler_ragged_active(self) -> bool:
            return True

        def _autocast(self, device):
            return nullcontext()

        def prepare_prompt(self, cache_id, wav):
            return SimpleNamespace(cache_key=(cache_id, wav), mels=torch.zeros(1, 300, 80))

        def setup_batch(self, features, n):
            cache = {
                "conformer_cnn_cache": torch.zeros(1, 4, 2),
                "conformer_att_cache": torch.zeros(2, 1, 2, 10, 4),
                "estimator_cnn_cache": torch.zeros(1, 1, 2, 4),
                "estimator_att_cache": torch.zeros(1, 1, 2, 2, 1, 300, 4),
            }
            return [SimpleNamespace(flow_cache=cache) for _ in range(n)]

        def _batch_conditioning(self, features, batch_size):
            return [300] * batch_size, torch.zeros(batch_size, 80)

    class DummyBoundedVocoder:
        block_frames = 64
        hop = 480
        f0_left = 0
        f0_right = 0
        history = 0
        decoder_right = 0
        model = SimpleNamespace(conv_pre=SimpleNamespace(weight=torch.zeros(1), in_channels=80), nb_harmonics=8)

        def stream(self, mel, finalize=False):
            return torch.ones(1, int(mel.shape[-1]) * 480)

    backend = CausalVocoder.__new__(CausalVocoder)
    backend.silence_prefix = True
    backend.early_first_packet = False
    backend._max_graph_batch = 16
    backend._flow_backend = DummyFlowBackend()
    fake_cuda_dev = torch.device("cuda", 0)
    backend.decoder = SimpleNamespace(
        flow=SimpleNamespace(pre_lookahead_len=3, parameters=lambda: iter([SimpleNamespace(device=fake_cuda_dev)])),
        bounded_vocoder=DummyBoundedVocoder(),
        source_cache_len=0,
        hop_samples=480,
        prefix_wave_notch=None,
    )
    monkeypatch.setattr(c2w, "_batched_vocode_final", lambda *a, **k: None)
    orig_tensor = torch.tensor

    def fake_tensor(data, *args, **kwargs):
        kwargs.pop("pin_memory", None)
        return orig_tensor(data, *args, **kwargs)

    monkeypatch.setattr(torch, "tensor", fake_tensor)
    monkeypatch.setattr(torch.Tensor, "to", lambda self, *a, **k: self)

    def run_exact(flow_backend, tokens, features, states, *, last_chunk):
        exact_calls.append(last_chunk)
        return torch.ones(tokens.shape[0], 24, 80), [state.flow_cache for state in states]

    backend._run_flow_batch = run_exact
    monkeypatch.setattr(
        CausalVocoder,
        "_run_flow_ragged_batch",
        staticmethod(lambda *a, **k: pytest.fail("homogeneous terminal rows used ragged Flow")),
    )
    items = [
        SimpleNamespace(
            previous=None,
            tokens=torch.arange(9, dtype=torch.int32),
            last_chunk=True,
            prompt_cache_id="v1",
            prompt_wav="v1.wav",
        )
        for _ in range(2)
    ]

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

    class DummyFlowBackend:
        _flow_cache_suffix = 100

        def _whole_euler_ragged_active(self) -> bool:
            return True

        def prepare_prompt(self, cache_id, wav):
            return SimpleNamespace(cache_key=(cache_id, wav), mels=torch.zeros(1, 300, 80))

        def setup_batch(self, features, n):
            cache = {
                "conformer_cnn_cache": torch.zeros(1, 4, 2),
                "conformer_att_cache": torch.zeros(2, 1, 2, 10, 4),
                "estimator_cnn_cache": torch.zeros(1, 1, 2, 4),
                "estimator_att_cache": handle,
            }
            return [SimpleNamespace(flow_cache=cache) for _ in range(n)]

    class DummyBoundedVocoder:
        model = SimpleNamespace(conv_pre=SimpleNamespace(weight=torch.zeros(1), in_channels=80), nb_harmonics=8)

    backend = CausalVocoder.__new__(CausalVocoder)
    backend.silence_prefix = False
    backend.early_first_packet = False
    backend._max_graph_batch = 16
    backend._flow_backend = DummyFlowBackend()
    fake_cuda_dev = torch.device("cuda", 0)
    backend.decoder = SimpleNamespace(
        flow=SimpleNamespace(pre_lookahead_len=3, parameters=lambda: iter([SimpleNamespace(device=fake_cuda_dev)])),
        bounded_vocoder=DummyBoundedVocoder(),
        source_cache_len=0,
        hop_samples=480,
        prefix_wave_notch=None,
    )

    def fail_ragged(flow_backend, sub_codes, sub_rows, sub_last, *, device):
        sub_rows[0].flow_cache["estimator_att_cache"].layout = [99]
        raise RuntimeError("ragged Flow failure")

    monkeypatch.setattr(CausalVocoder, "_run_flow_ragged_batch", staticmethod(fail_ragged))
    items = [
        SimpleNamespace(
            previous=None,
            tokens=torch.arange(25, dtype=torch.int32),
            last_chunk=False,
            prompt_cache_id="v1",
            prompt_wav="v1.wav",
        ),
        SimpleNamespace(
            previous=None,
            tokens=torch.arange(9, dtype=torch.int32),
            last_chunk=True,
            prompt_cache_id="v1",
            prompt_wav="v1.wav",
        ),
    ]

    with pytest.raises(RuntimeError, match="ragged Flow failure"):
        backend.decode_batch(items)
    assert handle.layout == [1]
