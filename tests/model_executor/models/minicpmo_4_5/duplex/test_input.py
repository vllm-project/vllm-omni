# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import base64

import numpy as np
import pytest

from vllm_omni.engine.duplex.realtime_commands import build_append_audio
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.input import MiniCPMO45PcmAppendBuffer
from vllm_omni.protocol.realtime import RealtimeInputDefaults

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def pcm_payload(samples: int, *, speech: bool = True) -> dict[str, object]:
    audio = np.ones(samples, dtype=np.float32).tobytes()
    return {
        "type": "audio",
        "audio": base64.b64encode(audio).decode("ascii"),
        "format": "pcm_f32le",
        "sample_rate_hz": 16_000,
        "is_speech": speech,
    }


def _b64_audio(payload: dict[str, object]) -> bytes:
    audio = payload["audio"]
    assert isinstance(audio, str)
    return base64.b64decode(audio)


@pytest.mark.parametrize("tail_samples", [0, 1, 15_999])
def test_commit_flushes_only_an_actual_residual_after_incremental_audio(tail_samples):
    buffer = MiniCPMO45PcmAppendBuffer()

    emitted = buffer.append(pcm_payload(16_000), chunk_period_ms=1_000)
    if tail_samples:
        # Exercise PCM16 decoding too: one sample has a zero-ms duration hint.
        tail = build_append_audio(
            {
                "type": "input_audio_buffer.append",
                "audio": base64.b64encode(bytes(tail_samples * 2)).decode(),
                "input_audio_format": "pcm16",
                "sample_rate_hz": 16_000,
                "duration_ms": tail_samples // 16,
                "audio_end_ms": 1000 + tail_samples // 16,
            },
            defaults=RealtimeInputDefaults(),
        )
        assert buffer.append(tail.payload(), chunk_period_ms=1_000) is None
        assert buffer.pending_byte_count == tail_samples * 4
    reservation = buffer.prepare_commit(operation_id="commit", chunk_period_ms=1_000)
    reservation.commit()
    committed = reservation.payload

    assert emitted is not None
    assert not buffer.has_pending()
    if tail_samples:
        assert committed is not None and committed["final"] is True
        assert committed["is_speech"] is False
        assert _b64_audio(committed) == bytes(16_000 * 4)
    else:
        assert committed is None
    empty = buffer.prepare_commit(operation_id="empty-commit", chunk_period_ms=1_000)
    empty.commit()
    assert empty.payload is None


def test_append_emits_one_model_unit_when_multiple_units_are_buffered():
    buffer = MiniCPMO45PcmAppendBuffer()

    emitted = buffer.append(pcm_payload(32_000), chunk_period_ms=1_000)

    assert emitted is not None
    assert len(base64.b64decode(emitted["audio"])) == 16_000 * 4
    assert buffer.pending_byte_count == 16_000 * 4


def test_speech_marker_does_not_leak_across_irregular_chunk_boundaries():
    buffer = MiniCPMO45PcmAppendBuffer()

    assert buffer.append(pcm_payload(15_000), chunk_period_ms=1_000) is None
    speech_unit = buffer.append(pcm_payload(2_000, speech=False), chunk_period_ms=1_000)
    silence_unit = buffer.append(pcm_payload(15_000, speech=False), chunk_period_ms=1_000)

    assert speech_unit is not None
    assert speech_unit["is_speech"] is True
    assert silence_unit is not None
    assert silence_unit["is_speech"] is False


def test_force_listen_marker_does_not_leak_across_irregular_chunk_boundaries():
    buffer = MiniCPMO45PcmAppendBuffer()
    forced = pcm_payload(15_000, speech=False)
    forced["force_listen"] = True

    assert buffer.append(forced, chunk_period_ms=1_000) is None
    forced_unit = buffer.append(pcm_payload(2_000, speech=False), chunk_period_ms=1_000)
    unforced_unit = buffer.append(pcm_payload(15_000, speech=False), chunk_period_ms=1_000)

    assert forced_unit is not None
    assert forced_unit["force_listen"] is True
    assert unforced_unit is not None
    assert unforced_unit["force_listen"] is False


def test_pcm_append_rollback_restores_per_span_speech_markers():
    buffer = MiniCPMO45PcmAppendBuffer()
    assert buffer.append(pcm_payload(15_000), chunk_period_ms=1_000) is None
    reservation = buffer.prepare_append(
        pcm_payload(2_000, speech=False),
        operation_id="mixed-unit",
        chunk_period_ms=1_000,
    )

    assert reservation is not None
    reservation.rollback()
    first = buffer.append(pcm_payload(15_000, speech=False), chunk_period_ms=1_000)
    second = buffer.flush(chunk_period_ms=1_000)

    assert first is not None
    assert first["is_speech"] is True
    assert second is not None
    assert second["is_speech"] is False


def test_commit_without_speech_does_not_synthesize_terminal_audio():
    buffer = MiniCPMO45PcmAppendBuffer()
    buffer.append(pcm_payload(8_000, speech=False), chunk_period_ms=1_000)

    reservation = buffer.prepare_commit(operation_id="silent-commit", chunk_period_ms=1_000)
    reservation.commit()

    assert reservation.payload is None


def test_pcm_append_reservation_rollback_restores_emitted_audio():
    buffer = MiniCPMO45PcmAppendBuffer()
    original = pcm_payload(16_000)

    reservation = buffer.prepare_append(
        original,
        operation_id="append-1",
        chunk_period_ms=1_000,
    )

    assert reservation is not None
    assert not buffer.has_pending()
    reservation.rollback()
    assert buffer.has_pending()

    retried = buffer.flush(chunk_period_ms=1_000)
    assert retried is not None
    assert _b64_audio(retried) == _b64_audio(original)


def test_pcm_commit_keeps_prior_append_reservation_active():
    buffer = MiniCPMO45PcmAppendBuffer()
    append_reservation = buffer.prepare_append(
        pcm_payload(16_000),
        operation_id="append-before-commit",
        chunk_period_ms=1_000,
    )

    commit_reservation = buffer.prepare_commit(
        operation_id="commit-after-append",
        chunk_period_ms=1_000,
    )

    assert append_reservation is not None
    assert append_reservation.active
    assert commit_reservation.payload is None
    append_reservation.commit()
    commit_reservation.commit()


def test_pcm_commit_reservation_rollback_restores_residual_audio():
    buffer = MiniCPMO45PcmAppendBuffer()
    original = pcm_payload(8_000)
    assert (
        buffer.prepare_append(
            original,
            operation_id="buffer-half-chunk",
            chunk_period_ms=1_000,
        )
        is None
    )

    reservation = buffer.prepare_commit(
        operation_id="final-half-chunk",
        chunk_period_ms=1_000,
    )

    assert reservation.payload is not None
    assert reservation.payload["final"] is True
    reservation.rollback()

    retried = buffer.prepare_commit(
        operation_id="retry-final-half-chunk",
        chunk_period_ms=1_000,
    )
    assert retried.payload is not None
    assert _b64_audio(retried.payload) == (_b64_audio(original) + b"\x00" * (8_000 * 4))


def _frame_payload(samples: int, frames: list[str]) -> dict[str, object]:
    payload = pcm_payload(samples)
    payload["video_frames"] = frames
    return payload


def test_stacked_frames_do_not_accumulate_across_units():
    """Each closing append's base frame and composite belong to the same unit."""
    buffer = MiniCPMO45PcmAppendBuffer()

    for unit in range(64):
        emitted = buffer.append(
            _frame_payload(16_000, [f"base-{unit}", f"stack-{unit}"]),
            chunk_period_ms=1_000,
        )
        assert emitted is not None
        assert emitted["video_frames"] == [f"base-{unit}", f"stack-{unit}"]
        assert buffer._frame_queue == []


def test_frames_from_partial_appends_ride_the_unit_they_close():
    """200 ms client chunks: the frames arrive with the 5th chunk of each
    second and attach to the unit that chunk completes, one group per unit."""
    buffer = MiniCPMO45PcmAppendBuffer()

    emitted_units: list[dict[str, object]] = []
    for unit in range(3):
        for chunk in range(5):
            frames = [f"base-{unit}", f"stack-{unit}"] if chunk == 4 else []
            emitted = buffer.append(_frame_payload(3_200, frames), chunk_period_ms=1_000)
            if emitted is not None:
                emitted_units.append(emitted)

    assert [unit["video_frames"] for unit in emitted_units] == [
        ["base-0", "stack-0"],
        ["base-1", "stack-1"],
        ["base-2", "stack-2"],
    ]
    assert buffer._frame_queue == []


def test_single_frame_per_unit_still_attaches_one_frame_per_unit():
    buffer = MiniCPMO45PcmAppendBuffer()

    first = buffer.append(_frame_payload(16_000, ["base-0"]), chunk_period_ms=1_000)
    second = buffer.append(_frame_payload(16_000, ["base-1"]), chunk_period_ms=1_000)

    assert first is not None and first["video_frames"] == ["base-0"]
    assert second is not None and second["video_frames"] == ["base-1"]


def test_frame_groups_stay_queued_when_audio_outruns_units():
    """Two appends land before one unit closes: the later group waits for the
    next unit instead of merging into the first."""
    buffer = MiniCPMO45PcmAppendBuffer()

    assert buffer.append(_frame_payload(8_000, ["base-0", "stack-0"]), chunk_period_ms=1_000) is None
    first = buffer.append(_frame_payload(16_000, ["base-1", "stack-1"]), chunk_period_ms=1_000)
    second = buffer.append(pcm_payload(8_000), chunk_period_ms=1_000)

    assert first is not None and first["video_frames"] == ["base-0", "stack-0"]
    assert second is not None and second["video_frames"] == ["base-1", "stack-1"]
    assert buffer._frame_queue == []


def test_rollback_restores_frame_groups_in_wire_order():
    buffer = MiniCPMO45PcmAppendBuffer()

    first = buffer.prepare_append(
        _frame_payload(16_000, ["base-0", "stack-0"]),
        operation_id="append-0",
        chunk_period_ms=1_000,
    )
    second = buffer.prepare_append(
        _frame_payload(16_000, ["base-1", "stack-1"]),
        operation_id="append-1",
        chunk_period_ms=1_000,
    )
    assert first is not None and second is not None
    assert first.payload is not None and first.payload["video_frames"] == ["base-0", "stack-0"]

    first.rollback()

    assert buffer._frame_queue == [["base-0", "stack-0"], ["base-1", "stack-1"]]
    retried = buffer.flush(chunk_period_ms=1_000)
    assert retried is not None
    assert retried["video_frames"] == ["base-0", "stack-0"]
    assert buffer._frame_queue == [["base-1", "stack-1"]]


def test_queued_vision_units_count_toward_pending_bytes_until_rollback_or_commit():
    buffer = MiniCPMO45PcmAppendBuffer()
    first = "frame-a" + ("x" * 40)
    second = "frame-b" + ("y" * 40)

    held = buffer.prepare_append(
        dict(pcm_payload(0, speech=False), video_frames=[first]),
        operation_id="first",
        chunk_period_ms=1000,
        allow_emit=False,
    )
    assert held is not None and held.payload is None
    assert buffer.pending_byte_count == len(first)
    held.commit()
    assert buffer.pending_byte_count == len(first)

    rejected = buffer.prepare_append(
        dict(pcm_payload(0, speech=False), video_frames=[second]),
        operation_id="second",
        chunk_period_ms=1000,
        allow_emit=False,
    )
    assert buffer.pending_byte_count == len(first) + len(second)
    assert rejected is not None
    rejected.rollback()
    assert buffer.pending_byte_count == len(first)
    assert [item["video_frames"] for item in buffer._vision_queue] == [[first]]

    emitted = buffer.flush(chunk_period_ms=1000)
    assert emitted is not None and emitted["video_frames"] == [first]
    assert emitted["audio"] == ""
    assert buffer.pending_byte_count == 0
    assert not buffer.has_pending()


def test_first_audio_after_vision_keeps_the_first_mel_window_across_rollback():
    buffer = MiniCPMO45PcmAppendBuffer()
    vision = buffer.prepare_append(
        dict(pcm_payload(0, speech=False), video_frames=["frame"]),
        operation_id="vision",
        chunk_period_ms=1000,
    )
    assert vision is not None and vision.payload is not None
    assert vision.payload.get("first_audio_window") is not True
    vision.commit()

    speech = buffer.prepare_append(pcm_payload(32_000), operation_id="two-seconds", chunk_period_ms=1000)
    assert speech is not None and speech.payload is not None
    assert speech.payload["first_audio_window"] is True
    speech.rollback()

    retried = buffer.flush(chunk_period_ms=1000)
    assert retried is not None and retried["first_audio_window"] is True
    later = buffer.append(pcm_payload(16_000), chunk_period_ms=1000)
    assert later is not None and later.get("first_audio_window") is not True


def test_accepted_silence_consumes_the_first_audio_window():
    """A silence continuation is encoded outside the buffer.

    Two buffered seconds after that are two normal chunks, not the single
    first-window unit.
    """
    buffer = MiniCPMO45PcmAppendBuffer()
    vision = buffer.prepare_append(
        dict(pcm_payload(0, speech=False), video_frames=["frame"]),
        operation_id="vision",
        chunk_period_ms=1000,
    )
    assert vision is not None
    vision.commit()
    buffer.note_audio_window_started()

    speech = buffer.prepare_append(pcm_payload(32_000), operation_id="two-seconds", chunk_period_ms=1000)
    assert speech is not None and speech.payload is not None
    assert speech.payload.get("first_audio_window") is not True


def test_vision_only_append_emits_without_audio_and_survives_rollback():
    buffer = MiniCPMO45PcmAppendBuffer()
    payload = dict(pcm_payload(0, speech=False), video_frames=["base", "stack"])
    payload.pop("audio")
    reserved = buffer.prepare_append(payload, operation_id="vision", chunk_period_ms=1000)
    assert reserved is not None
    assert reserved.payload["audio"] == ""
    assert reserved.payload["video_frames"] == ["base", "stack"]
    reserved.rollback()
    assert buffer.has_pending()
    retried = buffer.flush(chunk_period_ms=1000)
    assert retried["video_frames"] == ["base", "stack"]
    assert retried["audio"] == ""
    assert not buffer.has_pending()
    empty = buffer.prepare_commit(operation_id="vision-commit", chunk_period_ms=1000)
    empty.commit()
    assert empty.payload is None


def test_video_only_bypasses_partial_microphone_audio_and_restores_on_rollback():
    buffer = MiniCPMO45PcmAppendBuffer()
    partial = dict(pcm_payload(3200), video_frames=["audio-frame"])
    assert buffer.append(partial, chunk_period_ms=1000) is None
    vision = dict(pcm_payload(0, speech=False), video_frames=["muted-frame"])
    reservation = buffer.prepare_append(vision, operation_id="muted", chunk_period_ms=1000)
    assert reservation.payload["video_frames"] == ["muted-frame"]
    assert not reservation.payload["audio"]
    reservation.rollback()
    retry = buffer.flush(chunk_period_ms=1000)
    assert retry["video_frames"] == ["muted-frame"]
    assert not retry["audio"]
    assert buffer.pending_byte_count == 3200 * 4 + len("audio-frame")
    resumed = buffer.append(pcm_payload(12800), chunk_period_ms=1000)
    assert resumed is not None
    assert len(_b64_audio(resumed)) == 16000 * 4
    assert resumed["video_frames"] == ["audio-frame"]
    assert not buffer.has_pending()
    assert buffer.pending_byte_count == 0


def test_backlog_preserves_vision_order_and_partial_pcm_across_rollback():
    buffer = MiniCPMO45PcmAppendBuffer()
    partial = pcm_payload(8000)
    buffer.prepare_append(partial, operation_id="speech", chunk_period_ms=1000, allow_emit=False)
    for frame in ("first", "second"):
        hold = buffer.prepare_append(
            dict(pcm_payload(0, speech=False), video_frames=[frame], force_listen=True),
            operation_id=frame,
            chunk_period_ms=1000,
            allow_emit=False,
        )
        hold.commit()
    first = buffer.prepare_backlog(operation_id="rollback", chunk_period_ms=1000)
    assert first is not None and first.payload["video_frames"] == ["first"]
    first.rollback()
    for frame in ("first", "second"):
        unit = buffer.prepare_backlog(operation_id=frame, chunk_period_ms=1000)
        assert unit is not None
        assert unit.payload["video_frames"] == [frame]
        assert not unit.payload["audio"]
        assert unit.payload["force_listen"] is True
        unit.commit()
    assert buffer.prepare_backlog(operation_id="partial", chunk_period_ms=1000) is None
    assert buffer.pending_byte_count == 8000 * 4
    tail = pcm_payload(8000)
    payload = buffer.append(tail, chunk_period_ms=1000)
    assert _b64_audio(payload) == _b64_audio(partial) + _b64_audio(tail)
    assert not buffer.has_pending() and not buffer.has_reserved()


def test_commit_prefix_rollback_preserves_frames_and_speech_tail():
    buffer = MiniCPMO45PcmAppendBuffer()
    for frame in ("first", "second"):
        buffer.prepare_append(
            dict(pcm_payload(0, speech=False), video_frames=[frame]),
            operation_id=frame,
            chunk_period_ms=1000,
            allow_emit=False,
        )
    buffer.prepare_append(pcm_payload(1600), operation_id="speech", chunk_period_ms=1000, allow_emit=False)
    first = buffer.prepare_commit_prefix(operation_id="prefix", chunk_period_ms=1000)
    assert first is not None
    assert first.payload["video_frames"] == ["first"]
    first.rollback()
    for frame in ("first", "second"):
        reservation = buffer.prepare_commit_prefix(operation_id=frame, chunk_period_ms=1000)
        assert reservation is not None
        assert reservation.payload["video_frames"] == [frame]
        assert not reservation.payload.get("audio")
        reservation.commit()
    assert buffer.prepare_commit_prefix(operation_id="end", chunk_period_ms=1000) is None
    terminal = buffer.prepare_commit(operation_id="commit", chunk_period_ms=1000)
    assert terminal.byte_count == 1600 * 4
    assert terminal.payload["final"] is True
    assert len(_b64_audio(terminal.payload)) == 16000 * 4
    terminal.commit()
    assert not buffer.has_pending()
    assert not buffer.has_reserved()
