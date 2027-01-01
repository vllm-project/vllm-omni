# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import weakref
from types import SimpleNamespace

import pytest
import torch

from vllm_omni.model_executor.models.minicpmo_4_5.streaming_audio_encoder import (
    StreamingAudioChunk,
    StreamingAudioKVCache,
)
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.silent_prefix import SilentPrefix

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _state():
    return SimpleNamespace(audio_past_key_values=None, audio_encoder_chunk_idx=0)


def _step(prefix, state, *, speech=False, expect_hit=False):
    index = state.audio_encoder_chunk_idx
    features = torch.full((1, 80, 104 if index else 102), -1.5)
    if speech:
        features[0, 0, -1] += 0.001
    chunk = StreamingAudioChunk(features, state.audio_past_key_values, 2 if index else 0, 2)

    def encode(requests):
        assert not expect_hit
        kv = chunk.cache or StreamingAudioKVCache(2, 4, 2, 1500, 50)
        kv.reserve(kv.length + 50, dtype=torch.float32, device=torch.device("cpu"))
        kv.commit(kv.length, torch.full((2, 2, 50, 4), float(index + 1)))
        kv.length += 50
        state.audio_past_key_values = kv
        return [torch.full((12, 4), float(index))]

    result = prefix.encode_batch([SimpleNamespace(state=state)], lambda _: chunk, encode)
    state.audio_encoder_chunk_idx += 1
    return result[0]


def test_silent_prefix_matches_and_isolates_kv_and_output():
    prefix, a, b = SilentPrefix(), _state(), _state()
    for _ in range(3):
        _step(prefix, a).fill_(42)
    a.audio_past_key_values.history(150).fill_(-99)
    for i in range(3):
        assert (_step(prefix, b, expect_hit=True) == i).all()
    assert b.audio_past_key_values.length == 150
    for i, part in enumerate(b.audio_past_key_values.history(150).split(50, dim=2)):
        assert (part == i + 1).all()
    assert all(unit.template.capacity == 0 for unit in prefix.units)


def test_speech_or_untracked_history_stops_reuse():
    prefix, a, b, c = SilentPrefix(), _state(), _state(), _state()
    for _ in range(3):
        _step(prefix, a)
    _step(prefix, b, expect_hit=True)
    _step(prefix, b, speech=True)
    _step(prefix, b)
    _step(prefix, c, expect_hit=True)
    previous = weakref.ref(c.audio_past_key_values._buffer)
    c.audio_past_key_values = b.audio_past_key_values
    _step(prefix, c)
    assert previous() is None
    assert c.audio_past_key_values.length == 200
    assert len(prefix.units) == 3


@pytest.fixture
def silent_worker():
    from vllm_omni.model_executor.models.minicpmo_5_5.duplex.stage0 import MiniCPMO55Stage0DuplexRuntime

    worker = object.__new__(MiniCPMO55Stage0DuplexRuntime)
    worker._silent_prefix = SilentPrefix()
    calls = []

    def encode(chunks):
        calls.append(len(chunks))
        caches = []
        for _ in chunks:
            kv = StreamingAudioKVCache(2, 4, 2, 1500)
            kv.reserve(50, dtype=torch.float32, device=torch.device("cpu"))
            kv.commit(0, torch.ones((2, 2, 50, 4)))
            kv.length = 50
            caches.append(kv)
        return [torch.ones(12, 4) for _ in chunks], caches

    worker._batched_audio_encoder_fn = encode

    def request(length=102):
        features = {"audio_features": torch.full((1, 80, 102), -1.5), "audio_feature_lens": [torch.tensor([length])]}
        return SimpleNamespace(state=_state(), batch_feature=features)

    return worker, request, calls


def test_worker_only_reuses_matching_features(silent_worker):
    worker, request, calls = silent_worker
    first, hit = request(), request()
    worker._stage_audio_embeddings_batch([first])
    worker._stage_audio_embeddings_batch([hit])
    assert hit.state.audio_past_key_values.length == 50
    worker._stage_audio_embeddings_batch([request(101)])
    batch = [first, hit]
    previous = [weakref.ref(req.state.audio_past_key_values._buffer) for req in batch]
    for req in batch:
        req.state.audio_encoder_chunk_idx += 1
    worker._stage_audio_embeddings_batch(batch)
    assert all(buffer() is None for buffer in previous)
    assert calls == [1, 1, 2]


def test_native_audio_cache_bypasses_silent_prefix_and_clears_cursors(silent_worker):
    worker, request, calls = silent_worker
    worker._stage_audio_embeddings_batch([request()])
    worker._stage_audio_embeddings_batch([request(), request()])
    assert calls == [1]

    batch = [request(), request()]
    for row in batch:
        row.state._silent_prefix_cursor = object()
    worker._use_native_audio_cache = True
    actual = worker._stage_audio_embeddings_batch(batch)
    assert calls == [1, 2]
    assert all(row.state._silent_prefix_cursor is None for row in batch)

    worker._silent_prefix = None
    reference = worker._stage_audio_embeddings_batch([request(), request()])
    assert calls == [1, 2, 2]
    for output, expected in zip(actual, reference, strict=True):
        assert torch.equal(output, expected)


def test_mixed_prefix_preserves_order_and_private_history_across_speech_and_reset():
    from vllm_omni.model_executor.models.minicpmo_5_5.duplex.stage0 import MiniCPMO55Stage0DuplexRuntime

    calls = []

    def encode(chunks):
        calls.append(len(chunks))
        outputs, caches = [], []
        for chunk in chunks:
            kv = chunk.cache or StreamingAudioKVCache(2, 4, 2, 1500)
            kv.reserve(kv.length + 50, dtype=torch.float32, device=torch.device("cpu"))
            kv.commit(kv.length, chunk.features.mean().expand(2, 2, 50, 4))
            kv.length += 50
            outputs.append(kv.history(kv.length).sum(dim=(0, 1, 2)))
            caches.append(kv)
        return outputs, caches

    def worker(prefix):
        runtime = object.__new__(MiniCPMO55Stage0DuplexRuntime)
        runtime._batched_audio_encoder_fn = encode
        runtime._silent_prefix = prefix
        return runtime

    def step(runtime, states, values):
        requests = []
        for state, value in zip(states, values, strict=True):
            frames = 104 if state.audio_encoder_chunk_idx else 102
            features = torch.full((1, 80, frames), value)
            data = {"audio_features": features, "audio_feature_lens": [torch.tensor([frames])]}
            requests.append(SimpleNamespace(state=state, batch_feature=data))
        outputs = runtime._stage_audio_embeddings_batch(requests)
        for state in states:
            state.audio_encoder_chunk_idx += 1
        return outputs

    cached, reference = worker(SilentPrefix()), worker(None)
    silent = -1.5
    warm = [_state(), _state()]
    for _ in range(3):
        step(cached, warm, [silent, 1.0])
    assert calls == [2, 2, 2]
    states, baseline = [_state() for _ in range(4)], [_state() for _ in range(4)]
    for values, expected in [
        ([silent, 1.0, silent, 2.0], [2]),
        ([3.0, silent, silent, 4.0], [3]),
        ([silent] * 4, [3]),
        ([1.0, 2.0, 3.0, 4.0], [4]),
        ([silent] * 4, [4]),
        ([silent] * 4, []),
    ]:
        if not expected:
            for state in states + baseline:
                state.audio_past_key_values = None
                state.audio_encoder_chunk_idx = 0
        oracle = step(reference, baseline, values)
        calls.clear()
        actual = step(cached, states, values)
        assert calls == expected
        for row, state in enumerate(states):
            assert torch.equal(actual[row], oracle[row])
            kv = state.audio_past_key_values
            ref = baseline[row].audio_past_key_values
            assert kv.length == ref.length
            assert torch.equal(kv.history(kv.length), ref.history(ref.length))
        assert len({s.audio_past_key_values.history(1).data_ptr() for s in states}) == len(states)


def test_silent_prefix_enabled_without_early_cpu_preprocessing(monkeypatch):
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0 import MiniCPMO45Stage0DuplexRuntime
    from vllm_omni.model_executor.models.minicpmo_5_5.duplex.stage0 import MiniCPMO55Stage0DuplexRuntime

    def fake_init(self, stage_model, *, model_path, device, early_cpu_preprocessing=False):
        self.processor = object()
        self.thinker = SimpleNamespace()
        self.device = device

    monkeypatch.setattr(MiniCPMO45Stage0DuplexRuntime, "__init__", fake_init)
    stage_model = SimpleNamespace(
        vllm_config=SimpleNamespace(lora_config=None),
        config=SimpleNamespace(duplex_cache_silent_prefix=True, duplex_cache_ref_audio=True),
    )
    runtime = MiniCPMO55Stage0DuplexRuntime(stage_model, model_path="m", device="cpu", early_cpu_preprocessing=False)
    assert runtime._cache_markers is False
    assert runtime._cache_ref_audio is True
    assert runtime._silent_prefix is not None

    lora_model = SimpleNamespace(
        vllm_config=SimpleNamespace(lora_config=object()),
        config=SimpleNamespace(duplex_cache_silent_prefix=True, duplex_cache_ref_audio=True),
    )
    lora_runtime = MiniCPMO55Stage0DuplexRuntime(
        lora_model, model_path="m", device="cpu", early_cpu_preprocessing=False
    )
    assert lora_runtime._cache_ref_audio is False
    assert lora_runtime._silent_prefix is None


def test_silent_prefix_stops_before_rollover_unit():
    prefix, state = SilentPrefix(), _state()
    for _ in range(29):
        _step(prefix, state)
    assert len(prefix.units) == 29
    assert state.audio_encoder_chunk_idx == 29
    assert getattr(state, "_silent_prefix_cursor", None) is not None
    _step(prefix, state)
    assert len(prefix.units) == 29
    assert getattr(state, "_silent_prefix_cursor", None) is None
