# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import io
import threading
import weakref

import av
import pytest
import torch

from vllm_omni.diffusion.utils import chunked_video, media_utils
from vllm_omni.diffusion.utils.chunked_video import ChunkedVideoMP4Session

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.mark.parametrize("terminal", ["begin_finish", "finish", "abort"])
@pytest.mark.parametrize("action", ["start", "push"])
def test_empty_terminal_session_rejects_new_work(terminal, action):
    session = ChunkedVideoMP4Session(value_range=(0.0, 1.0), fps=24, batch_frames=3, transfer_slots=0)
    try:
        getattr(session, terminal)()
        with pytest.raises(RuntimeError, match="already closed"):
            if action == "start":
                session.start(width=24, height=16, batch_size=1)
            else:
                session.push(torch.ones((1, 3, 1, 16, 24)))
        assert session.frame_counts == []
    finally:
        session.abort()


def test_started_session_rejects_late_subthreshold_chunk():
    session = ChunkedVideoMP4Session(value_range=(0.0, 1.0), fps=24, batch_frames=3, transfer_slots=0)
    try:
        session.push(torch.ones((1, 3, 3, 16, 24)))
        session.begin_finish()
        with pytest.raises(RuntimeError, match="already closed"):
            session.push(torch.zeros((1, 3, 1, 16, 24)))
        result = session.finish()
        assert session.finish() == result
        assert session.frame_counts == [3]
        with av.open(io.BytesIO(result[0])) as container:
            assert len(list(container.decode(video=0))) == 3
    finally:
        session.abort()


def test_close_flushes_pending_batch_and_remains_idempotent():
    source = torch.linspace(0, 1, 3 * 2 * 16 * 24).reshape(1, 3, 2, 16, 24)
    outputs = []
    for split_finish in (False, True):
        session = ChunkedVideoMP4Session(value_range=(0.0, 1.0), fps=24, batch_frames=3, transfer_slots=0)
        try:
            session.push(source)
            if split_finish:
                session.begin_finish()
                session.begin_finish()
            result = session.finish()
            assert session.finish() == result
            assert session.frame_counts == [2]
            outputs.append(result)
        finally:
            session.abort()
    assert outputs[0] == outputs[1]


def test_closed_session_rejects_context_only_chunk():
    session = ChunkedVideoMP4Session(value_range=(0.0, 1.0), fps=24, skip_frames=3, transfer_slots=0)
    try:
        session.begin_finish()
        with pytest.raises(RuntimeError, match="already closed"):
            session.push(torch.ones((1, 3, 1, 16, 24)))
        assert session.frame_counts == []
    finally:
        session.abort()


def test_abort_releases_unflushed_tensor():
    session = ChunkedVideoMP4Session(value_range=(0.0, 1.0), fps=24, batch_frames=3, transfer_slots=0)
    chunk = torch.ones((1, 3, 1, 16, 24))
    reference = weakref.ref(chunk)
    session.push(chunk)
    del chunk
    assert reference() is not None
    session.abort()
    assert reference() is None
    assert session.finish() == []


@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_failed_close_never_returns_encoded_prefix(monkeypatch, cleanup_fails):
    session = ChunkedVideoMP4Session(value_range=(0.0, 1.0), fps=24, batch_frames=1, transfer_slots=4)
    chunk = torch.ones((1, 3, 1, 16, 24))
    original_wait = chunked_video.ChunkLease.wait
    original_discard = chunked_video.ChunkLease.discard
    try:
        session.push(chunk)
        monkeypatch.setattr(chunked_video.ChunkLease, "ready", lambda self: False)
        session.push(chunk)
        session.push(chunk)
        failed, remaining = session._inflight

        def wait(lease):
            if lease is failed:
                raise RuntimeError("copy failed")
            return original_wait(lease)

        def discard(lease):
            if cleanup_fails and lease is remaining:
                raise RuntimeError("cleanup failed")
            return original_discard(lease)

        monkeypatch.setattr(chunked_video.ChunkLease, "wait", wait)
        monkeypatch.setattr(chunked_video.ChunkLease, "discard", discard)
        with pytest.raises(RuntimeError, match="copy failed") as raised:
            session.begin_finish()
        if cleanup_fails:
            assert isinstance(raised.value.__cause__, RuntimeError)
            assert str(raised.value.__cause__) == "cleanup failed"
        with pytest.raises(RuntimeError, match="already closed"):
            session.push(chunk)
        with pytest.raises(RuntimeError, match="aborted"):
            session.finish()
    finally:
        monkeypatch.setattr(chunked_video.ChunkLease, "discard", original_discard)
        session.abort()


@pytest.mark.parametrize("ring_fallback", [False, True])
def test_blocking_path_uses_chunk_limit_without_byte_admission(monkeypatch, ring_fallback):
    started, resume, completed = threading.Event(), threading.Event(), threading.Event()
    real_mux = media_utils.mux_av_video_audio_bytes
    failures = []
    producer = None

    def mux(frames, **kwargs):
        started.set()
        assert resume.wait(timeout=5)
        return real_mux(frames, **kwargs)

    def unavailable(*args, **kwargs):
        raise RuntimeError("ring unavailable")

    monkeypatch.setattr(media_utils, "mux_av_video_audio_bytes", mux)
    if ring_fallback:
        monkeypatch.setattr(chunked_video, "PinnedChunkRing", unavailable)
    session = ChunkedVideoMP4Session(
        value_range=(0.0, 1.0),
        fps=24,
        batch_frames=1,
        transfer_slots=2 if ring_fallback else 0,
        max_pending=8,
        max_pending_bytes=1,
    )

    def publish():
        try:
            for _ in range(4):
                session.push(torch.ones((1, 3, 1, 16, 24)))
        except BaseException as error:
            failures.append(error)
        finally:
            completed.set()

    try:
        session.start(width=24, height=16, batch_size=1)
        assert started.wait(timeout=5)
        producer = threading.Thread(target=publish)
        producer.start()
        assert completed.wait(timeout=1)
        assert not failures
        assert session.ring is None
        resume.set()
        result = session.finish()
        assert session.frame_counts == [4]
        with av.open(io.BytesIO(result[0])) as container:
            assert len(list(container.decode(video=0))) == 4
    finally:
        resume.set()
        session.abort()
        if producer is not None:
            producer.join(timeout=5)
            assert not producer.is_alive()
