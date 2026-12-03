# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from threading import Event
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
    snapshot = provider.settle_index(archive, "session")
    assert a.vision.payload is None
    assert not b.vision.submitted
    assert sorted((kind, len(payload)) for kind, payload in seen) == [("audio", 64000), ("vision", 10)]
    assert voice.OnlineVoiceRetriever._rank(
        voice.Prepared("question", (np.array([1.0, 0.0]), np.array([1.0, 0.0]))), snapshot
    ).scores == ((1, 1.0, None),)
