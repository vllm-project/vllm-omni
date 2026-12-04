# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from weakref import ref

import numpy as np
import pytest

from vllm_omni.model_executor.models.minicpmo_4_5.duplex import voice_query_provider as voice
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.media_index import IndexItem, MediaIndexWorker
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.voice_retrieval import HistoryMedia, IndexedHistory

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def image_item(name):
    return IndexItem("vision", name, len(name))


def test_queue_batching_and_releasing_unowned_media():
    started, unblock = Event(), Event()
    seen: list = []

    def encode(batch):
        inputs = [i.payload for i in batch]
        seen.append(inputs)
        if inputs == ["first"]:
            started.set()
            assert unblock.wait(5)
        return inputs

    worker = MediaIndexWorker(encode, max_pending=3, max_bytes=16)
    first, second, third, discarded, rejected = map(image_item, ("first", "second", "third", "gone", "later"))
    assert worker.push(first)
    assert started.wait(5)
    try:
        assert worker.push(second)
        assert worker.push(third)
        assert worker.push(discarded)
        assert not worker.push(rejected)
        weak = ref(discarded)
        del discarded
        assert weak() is None
    finally:
        unblock.set()
    assert first.result.result(5) == "first"
    assert second.result.result(5) == "second"
    assert third.result.result(5) == "third"
    assert seen == [["first"], ["second", "third"]]


def test_prefetch_indexes_only_recoverable_or_near_eviction_media(monkeypatch):
    seen: list = []

    def encode(batch):
        seen.extend((i.kind, i.payload) for i in batch)
        return [np.array([1.0, 0.0]) if i.kind == "vision" else None for i in batch]

    worker = MediaIndexWorker(encode)
    monkeypatch.setattr(voice, "_index_worker", lambda: worker)
    provider = voice.OnlineVoiceRetriever()
    first = HistoryMedia(1, 0, 1000, True, True)
    last = HistoryMedia(2, 1000, 2000, True, True)
    silence = bytes(64000)
    a = provider.index(first, silence, ("first-jpeg",))
    b = provider.index(last, silence, ("second-jpeg",))
    assert a.audio is b.audio
    provider.index(last, silence, ())
    provider.advance_index((), [])
    assert not a.vision.submitted
    assert not seen

    archive = (IndexedHistory(first, a),)
    provider.advance_index((), [{"voice_history": IndexedHistory(first, a)}])
    a.vision.result.result(5)
    a.audio[0].result.result(5)
    snapshot = provider.settle_index(archive, "session")
    assert a.vision.payload is None
    assert not b.vision.submitted
    assert sorted((kind, len(payload)) for kind, payload in seen) == [("audio", 64000), ("vision", 10)]
    assert voice.OnlineVoiceRetriever._rank(
        "question", (np.array([1.0, 0.0]), np.array([1.0, 0.0])), snapshot
    ).scores == ((1, 1.0, None),)


def test_camera_off_history_reaches_clap_and_ranks_as_audio(monkeypatch):
    encoded = []

    def sound_embeddings(audio):
        encoded.extend(audio)
        return [np.array([0.0, 1.0]) for _ in audio]

    worker = MediaIndexWorker(voice._encode_index_batch)
    monkeypatch.setattr(voice, "_index_worker", lambda: worker)
    monkeypatch.setattr(voice, "_media_encoder", lambda: SimpleNamespace(sound_embeddings=sound_embeddings))
    provider = voice.OnlineVoiceRetriever()
    pcm = np.full(16000, 0.1, dtype="<f4").tobytes()
    archive = []
    for seq in range(1, 5):
        media = HistoryMedia(seq, (seq - 1) * 1000, seq * 1000, True, False)
        feature = provider.index(media, pcm, ())
        assert feature is not None and feature.vision is None
        archive.append(IndexedHistory(media, feature))
    provider.advance_index(archive, [])
    archive[0].feature.audio[0].result.result(5)
    snapshot = provider.settle_index(archive, "camera-off")
    assert len(encoded) == 1 and len(encoded[0]) == 4 * 48000
    assert provider._rank("question", (np.array([1.0, 0.0]), np.array([0.0, 1.0])), snapshot).scores == tuple(
        (seq, None, 1.0) for seq in range(1, 5)
    )


def test_pending_index_does_not_hold_next_sessions_snapshot(monkeypatch):
    started, unblock = Event(), Event()
    vector = np.array([1.0, 0.0])

    def encode(batch):
        started.set()
        assert unblock.wait(5)
        return [vector] * len(batch)

    worker = MediaIndexWorker(encode)
    monkeypatch.setattr(voice, "_index_worker", lambda: worker)
    slow, ready = voice.OnlineVoiceRetriever(), voice.OnlineVoiceRetriever()
    media = HistoryMedia(1, 0, 1000, False, True)
    slow_row = IndexedHistory(media, slow.index(media, b"", ("slow",)))
    ready_row = IndexedHistory(media, ready.index(media, b"", ("ready",)))
    ready_row.feature.vision.result.set_result(vector)
    slow.advance_index((slow_row,), [])
    assert started.wait(5)

    def plan_in_order():
        return slow.settle_index((slow_row,), "slow")[0], ready.settle_index((ready_row,), "ready")[0]

    with ThreadPoolExecutor(max_workers=1) as planner:
        try:
            first, second = planner.submit(plan_in_order).result(timeout=0.5)
            assert first.feature.vision is None
            assert second.feature.vision is vector
            assert not slow_row.feature.vision.result.done()
        finally:
            unblock.set()
    assert slow_row.feature.vision.result.result(5) is vector
    assert slow.settle_index((slow_row,), "later")[0].feature.vision is vector
