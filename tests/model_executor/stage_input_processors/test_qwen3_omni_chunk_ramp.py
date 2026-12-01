# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

from collections import defaultdict
from types import SimpleNamespace

import pytest
import torch

import vllm_omni.model_executor.stage_input_processors.qwen3_omni as q3
from vllm_omni.model_executor.stage_input_processors.chunk_size_utils import ramp_decode_windows

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_Q = 2
_RAMP = [1, 2, 4, 8, 16, 25]


def _manager(**extra):
    config = {"codec_chunk_frames": 25, "codec_left_context_frames": 25, "initial_codec_chunk_frames": 4, **extra}
    return SimpleNamespace(
        code_prompt_token_ids=defaultdict(list),
        put_req_chunk=defaultdict(int),
        ramp_chunk_count=defaultdict(int),
        connector=SimpleNamespace(config={"extra": config}),
    )


def _request(request_id="req"):
    return SimpleNamespace(external_req_id=request_id, sampling_params=SimpleNamespace(stop_token_ids=[]))


def _frame(index: int) -> dict:
    return {
        "codes": {"audio": torch.tensor([[index, 1000 + index]], dtype=torch.long)},
        "meta": {"codec_frame_valid": torch.ones(1, dtype=torch.int8)},
    }


def _stream(manager, num_frames, finish_after_last=True):
    request = _request()
    chunks = []

    def emit(payload):
        if payload is None:
            return
        codes = payload.codes.audio.reshape(_Q, -1)
        chunks.append((codes[0].tolist(), int(payload.meta.left_context_size), bool(payload.meta.finished)))
        # The transport counts every enqueued chunk.
        manager.put_req_chunk[request.external_req_id] += 1
        manager.ramp_chunk_count[request.external_req_id] += 1

    for index in range(num_frames):
        last = finish_after_last and index == num_frames - 1
        emit(q3.talker2code2wav_async_chunk(manager, _frame(index), request, is_finished=last))
    return chunks


def test_null_initial_width_emits_two_steady_packets():
    chunks = _stream(_manager(initial_codec_chunk_frames=None), 50)
    assert [len(window) - left for window, left, _ in chunks] == [25, 25]


def test_ramp_decode_windows_include_left_context():
    assert ramp_decode_windows(_RAMP, 25) == [1, 3, 7, 15, 31, 50]
    assert ramp_decode_windows([1, 2], 0) == [1, 2]


def test_ramp_chunks_grow_and_resend_left_context():
    chunks = _stream(_manager(codec_chunk_ramp=_RAMP), 56 + 25, finish_after_last=False)

    new_frames = [len(window) - left for window, left, _finished in chunks]
    assert new_frames == [1, 2, 4, 8, 16, 25, 25]
    assert [left for _window, left, _finished in chunks] == [0, 1, 3, 7, 15, 25, 25]
    assert [len(window) for window, _left, _finished in chunks] == [1, 3, 7, 15, 31, 50, 50]
    emitted = 0
    for window, left, _finished in chunks:
        # Each window ends at the newest frame and re-sends `left` earlier ones.
        assert window == list(range(emitted - left, emitted + len(window) - left))
        emitted += len(window) - left
    # The first chunk is the stream's first frame alone (no context).
    assert chunks[0][0] == [0]


def test_ramp_flushes_partial_tail_with_left_context():
    chunks = _stream(_manager(codec_chunk_ramp=_RAMP), 10)

    assert [len(window) - left for window, left, _finished in chunks] == [1, 2, 4, 3]
    window, left, finished = chunks[-1]
    assert finished and left == 7 and window == list(range(0, 10))


def test_ramp_finish_on_chunk_boundary_leaves_the_marker_to_the_transport():
    manager = _manager(codec_chunk_ramp=_RAMP)
    request = _request()
    for index in range(3):
        payload = q3.talker2code2wav_async_chunk(manager, _frame(index), request)
        if payload is not None:
            manager.ramp_chunk_count[request.external_req_id] += 1
    # Frames 0 and 1-2 went out as chunks 0 and 1; the finish step has no frame.
    finish = {"codes": {"audio": torch.zeros((1, _Q), dtype=torch.long)}, "meta": {"codec_frame_valid": torch.zeros(1)}}
    assert q3.talker2code2wav_async_chunk(manager, finish, request, is_finished=True) is None


@pytest.mark.parametrize("ramp", [None, _RAMP])
def test_finish_without_any_frame_sends_explicit_empty_codes(ramp):
    """A Talker that ends before emitting a codec frame (e.g. an empty Thinker
    turn) must clear Code2Wav's prewarmed placeholder prompt with explicit empty
    codes, as the other codec senders do, instead of leaving the bare marker."""
    manager = _manager() if ramp is None else _manager(codec_chunk_ramp=ramp)
    payload = q3.talker2code2wav_async_chunk(manager, None, _request(), is_finished=True)

    assert payload is not None
    assert payload.codes.audio.numel() == 0
    assert bool(payload.meta.finished)


def test_without_ramp_the_initial_chunk_setting_is_unchanged():
    chunks = _stream(_manager(), 29 + 3)

    assert [(len(window), left) for window, left, _finished in chunks] == [(4, 0), (29, 4), (28, 25)]


def test_fixed_chunks_mark_segment_start_with_zero_context():
    manager = _manager(codec_state_slots=32, codec_left_context_frames=0)
    request = _request()
    manager.put_req_chunk["req"] = 8
    observed = []
    for index in range(54):
        payload = q3.talker2code2wav_async_chunk(manager, _frame(index), request)
        if payload is not None:
            observed.append((payload.meta.chunk_seq, payload.meta.is_segment_start, payload.meta.left_context_size))
            manager.put_req_chunk["req"] += 1
            manager.ramp_chunk_count["req"] += 1
    assert observed == [(8, True, 0), (9, False, 4), (10, False, 0)]


def test_first_audio_marker_only_reaches_initial_codec_chunk():
    manager = _manager(codec_chunk_ramp=[1, 1])
    for index in range(2):
        frame = _frame(index)
        frame["meta"]["first_audio"] = torch.tensor([True])
        payload = q3.talker2code2wav_async_chunk(manager, frame, _request())
        assert bool(payload.meta.first_audio) is (index == 0)
        manager.put_req_chunk["req"] += 1
        manager.ramp_chunk_count["req"] += 1


@pytest.mark.parametrize("length", [1, 3, 4, 5, 28, 29, 30, 54, 64])
def test_compact_frames_keep_packet_boundaries(length):
    manager = _manager(talker_compact_frames=True)
    request = _request()
    rid = request.external_req_id
    chunks = []
    for i in range(length):
        last = i == length - 1
        frame = _frame(i)["codes"]["audio"]
        flat = {"meta.owned_frame": True, "codes.audio": frame}
        if not last and q3._defer_frame(manager, rid, flat):
            continue
        payload = {"codes": {"audio": frame}, "meta": {"owned_frame": True}}
        chunk = q3.talker2code2wav_async_chunk(manager, payload, request, is_finished=last)
        if chunk is not None:
            chunks.append(
                (
                    chunk.codes.audio.reshape(_Q, -1)[0].tolist(),
                    int(chunk.meta.left_context_size),
                    bool(chunk.meta.finished),
                )
            )
            manager.put_req_chunk[rid] += 1
            manager.ramp_chunk_count[rid] += 1
    assert chunks == _stream(_manager(), length)


def test_compact_frames_leave_first_audio_and_ramps_to_chunk_builder():
    flat = {"meta.owned_frame": True, "codes.audio": _frame(1)["codes"]["audio"]}
    manager = _manager(talker_compact_frames=True, codec_chunk_ramp=_RAMP)
    assert not q3._defer_frame(manager, "req", flat)
    assert not q3._defer_frame(_manager(talker_compact_frames=True), "req", {**flat, "meta.first_audio": True})
    assert not q3._defer_frame(_manager(), "req", flat)
