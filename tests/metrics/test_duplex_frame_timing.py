# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict, defaultdict
from contextlib import contextmanager
from types import MethodType, SimpleNamespace

import pytest

from vllm_omni.metrics import duplex_frame_timing
from vllm_omni.metrics.duplex_frame_timing import (
    DuplexTickPacer,
    duplex_frame_timing_enabled,
    frame_timing_clock,
    frame_timing_synchronize,
    get_tick_pacer,
    log_append_event,
    log_audio_emit_event,
    log_connector_get_event,
    log_frame_timing,
    log_stage1_decode_event,
    put_stamp_of,
    stamp_chunk_payload,
    stamp_chunk_put,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_MODULE_LOGGER = "vllm_omni.metrics.duplex_frame_timing"


@contextmanager
def _capture_module_logs(caplog: pytest.LogCaptureFixture, level: int = logging.INFO):
    target = logging.getLogger(_MODULE_LOGGER)
    target.addHandler(caplog.handler)
    previous_level = target.level
    previous_propagate = target.propagate
    target.setLevel(level)
    # caplog also listens at the root; without this the same record lands
    # in caplog twice via propagation.
    target.propagate = False
    try:
        yield
    finally:
        target.removeHandler(caplog.handler)
        target.setLevel(previous_level)
        target.propagate = previous_propagate


def _lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [record.getMessage() for record in caplog.records]


@pytest.fixture
def timing_enabled(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(duplex_frame_timing, "_DUPLEX_FRAME_TIMING_ENABLED", True)
    monkeypatch.setattr(duplex_frame_timing, "_event_counts", {})


@pytest.fixture
def timing_disabled(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(duplex_frame_timing, "_DUPLEX_FRAME_TIMING_ENABLED", False)


def test_disabled_by_default_emits_nothing(
    timing_disabled: None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    assert not duplex_frame_timing_enabled()
    with _capture_module_logs(caplog):
        log_frame_timing("append", session="s1", jitter_ms=1.0)

    assert _lines(caplog) == []


@pytest.mark.parametrize("value", ["1", "true", "yes", "on", "TRUE"])
def test_flag_accepts_truthy_values(value: str) -> None:
    assert duplex_frame_timing._parse_flag(value)


@pytest.mark.parametrize("value", ["", "0", "false", "off", "no", None])
def test_flag_rejects_falsy_values(value: str | None) -> None:
    assert not duplex_frame_timing._parse_flag(value)


@pytest.mark.parametrize("raw,expected", [("1", 1), ("5", 5), ("0", 1), ("-3", 1), ("", 1), (None, 1), ("n/a", 1)])
def test_log_every_parsing_clamps_to_every_event(raw: str | None, expected: int) -> None:
    assert duplex_frame_timing._parse_log_every(raw) == expected


def test_log_line_is_greppable_and_joinable(
    timing_enabled: None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    with _capture_module_logs(caplog):
        log_frame_timing(
            "append",
            session="s1",
            epoch=3,
            bytes=7680,
            jitter_ms=1.25,
            drift_ms=None,
        )

    (line,) = _lines(caplog)
    assert line.startswith("DUPLEX_FRAME_TIMING event=append t_ns=")
    stamp = int(line.split("t_ns=")[1].split()[0])
    assert stamp > 0
    assert "session=s1" in line
    assert "epoch=3" in line
    assert "bytes=7680" in line
    assert "jitter_ms=1.250" in line
    assert "drift_ms=na" in line


def test_log_every_throttles_per_event_lines(
    monkeypatch: pytest.MonkeyPatch,
    timing_enabled: None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(duplex_frame_timing, "_LOG_EVERY", 3)

    with _capture_module_logs(caplog):
        for _ in range(7):
            log_frame_timing("audio_emit", session="s1")

    emitted = _lines(caplog)
    assert len(emitted) == 3  # events 1, 4 and 7 survive the 1-in-3 throttle


def test_log_every_counts_per_event_name(
    monkeypatch: pytest.MonkeyPatch,
    timing_enabled: None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(duplex_frame_timing, "_LOG_EVERY", 2)

    # Alternating sites must not starve each other: a single global
    # sequence would let one event type monopolize the surviving phase.
    with _capture_module_logs(caplog):
        for _ in range(4):
            log_frame_timing("connector_put", key="r1_1_0")
            log_frame_timing("connector_get", key="r1_1_0")

    emitted = _lines(caplog)
    assert len(emitted) == 4
    assert sum("event=connector_put" in line for line in emitted) == 2
    assert sum("event=connector_get" in line for line in emitted) == 2


def test_tick_pacer_first_observation_has_no_jitter() -> None:
    pacer = DuplexTickPacer(0.08)

    jitter_s, drift_s = pacer.observe(now_ns=1_000_000_000)

    assert jitter_s is None
    assert drift_s == pytest.approx(0.0)


def test_tick_pacer_reports_jitter_and_drift() -> None:
    pacer = DuplexTickPacer(0.08)
    pacer.observe(now_ns=1_000_000_000)

    # 85 ms after the anchor: 5 ms late for an 80 ms tick.
    jitter_s, drift_s = pacer.observe(now_ns=1_000_000_000 + 85_000_000)

    assert jitter_s == pytest.approx(0.005)
    assert drift_s == pytest.approx(0.005)


def test_tick_pacer_scales_expected_interval_with_frame_count() -> None:
    pacer = DuplexTickPacer(0.08)
    pacer.observe(now_ns=1_000_000_000)

    # A 5-frame batch is on time if it lands 400 ms after the previous emit.
    jitter_s, drift_s = pacer.observe(now_ns=1_000_000_000 + 400_000_000, ticks=5)

    assert jitter_s == pytest.approx(0.0)
    assert drift_s == pytest.approx(0.0)


def test_tick_pacer_reports_stream_running_ahead_of_realtime() -> None:
    pacer = DuplexTickPacer(0.08)
    pacer.observe(now_ns=1_000_000_000)

    # 6 frames of audio delivered over 400 ms: one frame ahead of realtime,
    # reported as negative drift (positive would mean the stream is late).
    _, drift_s = pacer.observe(now_ns=1_000_000_000 + 400_000_000, ticks=6)

    assert drift_s == pytest.approx(-0.08)


def test_tick_pacer_reanchors_after_a_long_pause() -> None:
    pacer = DuplexTickPacer(0.08, reanchor_s=2.0)
    pacer.observe(now_ns=1_000_000_000)
    pacer.observe(now_ns=1_000_000_000 + 80_000_000)

    # A 4 s pause is a stream restart, not 50 dropped ticks: the anchor
    # re-bases so the following measurements stay meaningful.
    _, drift_s = pacer.observe(now_ns=5_000_000_000)
    assert drift_s == pytest.approx(0.0)

    jitter_s, drift_s = pacer.observe(now_ns=5_000_000_000 + 80_000_000)
    assert jitter_s == pytest.approx(0.0)
    assert drift_s == pytest.approx(0.0)


def test_get_tick_pacer_reuses_stream_state(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(duplex_frame_timing, "_tick_pacers", OrderedDict())

    first = get_tick_pacer("append", "s1", 0.08)
    assert get_tick_pacer("append", "s1", 0.08) is first
    assert get_tick_pacer("emit", "s1", 0.08) is not first
    # A changed tick period invalidates the cached cadence state.
    assert get_tick_pacer("append", "s1", 0.1) is not first


def test_get_tick_pacer_evicts_oldest_streams(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(duplex_frame_timing, "_tick_pacers", OrderedDict())
    monkeypatch.setattr(duplex_frame_timing, "_MAX_TRACKED_STREAMS", 2)

    get_tick_pacer("append", "s1", 0.08)
    get_tick_pacer("append", "s2", 0.08)
    get_tick_pacer("append", "s3", 0.08)

    assert ("append", "s1") not in duplex_frame_timing._tick_pacers
    assert ("append", "s3") in duplex_frame_timing._tick_pacers


def test_stamp_chunk_put_stamps_meta_only_when_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_omni.data_entry_keys import MetaStruct

    meta = MetaStruct()
    monkeypatch.setattr(duplex_frame_timing, "_DUPLEX_FRAME_TIMING_ENABLED", False)
    stamp_chunk_put(meta)
    # Unstamped meta keeps omit_defaults true, so the field stays off the
    # wire for consumers running any code version.
    assert meta.put_t_ns is None

    monkeypatch.setattr(duplex_frame_timing, "_DUPLEX_FRAME_TIMING_ENABLED", True)
    before_ns = time.monotonic_ns()
    stamp_chunk_put(meta)
    assert meta.put_t_ns is not None
    assert before_ns <= meta.put_t_ns <= time.monotonic_ns()


def test_put_t_ns_msgpack_round_trip_is_mixed_version_compatible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_omni.data_entry_keys import MetaStruct, OmniPayloadStruct
    from vllm_omni.distributed.omni_connectors.utils.serialization import OmniSerializer

    def _over_the_connector_wire(meta: MetaStruct) -> tuple[bytes, dict[str, object]]:
        wire = OmniSerializer.serialize(OmniPayloadStruct(meta=meta))
        # The connector receive path decodes to plain dicts and reads the
        # stamp with ``meta.get("put_t_ns")`` (chunk_transfer_adapter), so
        # the dict — not the struct — is the wire contract.
        return wire, OmniSerializer.deserialize(wire)

    # Producer with the flag on: the stamp crosses the connector codec
    # unchanged, so the other process measures the same put instant.
    monkeypatch.setattr(duplex_frame_timing, "_DUPLEX_FRAME_TIMING_ENABLED", True)
    stamped = MetaStruct(chunk_seq=7)
    stamp_chunk_put(stamped)
    wire_on, decoded_on = _over_the_connector_wire(stamped)
    assert b"put_t_ns" in wire_on
    stamped_meta = decoded_on.get("meta")
    assert isinstance(stamped_meta, dict)
    # Exact receiver-side read: a plain int the get path feeds into
    # chunk_age_ms.
    put_t_ns = stamped_meta.get("put_t_ns")
    assert isinstance(put_t_ns, int) and not isinstance(put_t_ns, bool)
    assert put_t_ns == stamped.put_t_ns
    # An old-version consumer of the same chunk: the one extra key is inert
    # next to the keys it already knows.
    assert stamped_meta.get("chunk_seq") == 7

    # Producer with the flag off: omit_defaults keeps the stamp off the wire
    # entirely, so old consumers see no new field at any level.
    monkeypatch.setattr(duplex_frame_timing, "_DUPLEX_FRAME_TIMING_ENABLED", False)
    unstamped = MetaStruct(chunk_seq=8)
    stamp_chunk_put(unstamped)
    wire_off, decoded_off = _over_the_connector_wire(unstamped)
    assert b"put_t_ns" not in wire_off
    # Old producer, new consumer: the field is absent rather than zero, so
    # the receiver reports chunk_age_ms=na instead of a bogus age.
    unstamped_meta = decoded_off.get("meta")
    assert isinstance(unstamped_meta, dict)
    assert unstamped_meta.get("put_t_ns") is None


def test_stamp_chunk_payload_stamps_a_copy_and_spares_the_input(
    timing_enabled: None,
) -> None:
    from vllm_omni.data_entry_keys import MetaStruct, OmniPayloadStruct

    before_ns = time.monotonic_ns()
    meta = MetaStruct(chunk_seq=3)
    payload = OmniPayloadStruct(meta=meta)

    stamped = stamp_chunk_payload(payload)

    # A copy at both levels: the native MRv2 save thread stamps on its own
    # thread a payload the model thread built and may reuse.
    assert stamped is not payload
    assert stamped.meta is not meta
    assert stamped.meta.chunk_seq == 3
    assert before_ns <= stamped.meta.put_t_ns <= time.monotonic_ns()
    assert payload.meta is meta
    assert meta.put_t_ns is None


def test_stamp_chunk_payload_covers_the_dict_chunks_and_a_missing_meta(
    timing_enabled: None,
) -> None:
    """The native MRv2 transport hands its send loop plain dicts on several
    paths (finish markers, resumable chunks, collect_stats sessions) and a
    struct whose optional meta is unset; all of them must leave stamped."""
    from vllm_omni.data_entry_keys import OmniPayloadStruct

    # Finish-marker shape: the existing meta gains the stamp, nothing else.
    marker = {"meta": {"finished": True}}
    stamped = stamp_chunk_payload(marker)
    assert stamped is not marker
    assert stamped["meta"] is not marker["meta"]
    assert stamped["meta"]["finished"] is True
    assert stamped["meta"]["put_t_ns"] is not None
    assert marker == {"meta": {"finished": True}}

    # No meta at all: one is added, the rest of the chunk is shared as is.
    codes = {"codes": {"audio": [1, 2]}}
    stamped = stamp_chunk_payload(codes)
    assert stamped["codes"] is codes["codes"]
    assert stamped["meta"]["put_t_ns"] is not None
    assert "meta" not in codes

    # A struct built without meta gets one.
    bare = OmniPayloadStruct()
    stamped = stamp_chunk_payload(bare)
    assert stamped is not bare
    assert stamped.meta is not None
    assert stamped.meta.put_t_ns is not None
    assert bare.meta is None


def test_stamp_chunk_payload_returns_the_input_itself_when_unstampable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_omni.data_entry_keys import MetaStruct, OmniPayloadStruct

    meta = MetaStruct()
    payload = OmniPayloadStruct(meta=meta)
    marker = {"meta": {"finished": True}}

    # Flag off: the same objects go out, so the disabled put sends exactly
    # what was queued.
    monkeypatch.setattr(duplex_frame_timing, "_DUPLEX_FRAME_TIMING_ENABLED", False)
    assert stamp_chunk_payload(payload) is payload
    assert stamp_chunk_payload(marker) is marker

    # Flag on, but nothing the hook knows how to stamp: unchanged too.
    monkeypatch.setattr(duplex_frame_timing, "_DUPLEX_FRAME_TIMING_ENABLED", True)
    assert stamp_chunk_payload(None) is None
    untouched = ["not", "a", "chunk"]
    assert stamp_chunk_payload(untouched) is untouched
    assert meta.put_t_ns is None


def test_append_event_reports_tick_period_with_default_fallback(
    monkeypatch: pytest.MonkeyPatch,
    timing_enabled: None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(duplex_frame_timing, "_tick_pacers", OrderedDict())

    with _capture_module_logs(caplog):
        # Capabilities advertise 80 ms; a missing value falls back to the
        # duplex tick default rather than a per-site constant.
        log_append_event("s1", 2, 7680, 80)
        log_append_event("s1", 2, 7680, None)

    first, second = _lines(caplog)
    assert first.startswith("DUPLEX_FRAME_TIMING event=append t_ns=")
    assert "bytes=7680" in first
    assert "tick_period_ms=80.000" in first
    assert "tick_period_ms=80.000" in second


def test_append_event_skips_empty_reservations_and_the_disabled_flag(
    monkeypatch: pytest.MonkeyPatch,
    timing_enabled: None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    with _capture_module_logs(caplog):
        log_append_event("s1", 2, 0, 80)

    assert _lines(caplog) == []

    monkeypatch.setattr(duplex_frame_timing, "_DUPLEX_FRAME_TIMING_ENABLED", False)
    with _capture_module_logs(caplog):
        log_append_event("s1", 2, 7680, 80)

    assert _lines(caplog) == []


def test_audio_emit_event_derives_frames_from_duration(
    monkeypatch: pytest.MonkeyPatch,
    timing_enabled: None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(duplex_frame_timing, "_tick_pacers", OrderedDict())

    with _capture_module_logs(caplog):
        log_audio_emit_event("s1", 1, "req-1", {"audio_duration_ms": 240}, 80, sent_ms=160, response_id="resp-1")

    (line,) = _lines(caplog)
    assert line.startswith("DUPLEX_FRAME_TIMING event=audio_emit t_ns=")
    assert "request_id=req-1" in line
    assert "response_id=resp-1" in line
    assert "frames=3" in line
    assert "audio_duration_ms=240.000" in line
    # Pre-emit playback watermark: with the stream's first emitted t_ns the
    # underrun margin is sent_ms - elapsed, joinable offline.
    assert "sent_ms=160" in line


def test_audio_emit_event_reports_na_watermark_without_a_playback_ledger(
    monkeypatch: pytest.MonkeyPatch,
    timing_enabled: None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(duplex_frame_timing, "_tick_pacers", OrderedDict())

    with _capture_module_logs(caplog):
        log_audio_emit_event("s1", 1, "req-1", {"audio_duration_ms": 240}, 80)

    (line,) = _lines(caplog)
    assert "sent_ms=na" in line


@pytest.mark.parametrize(
    "audio_result",
    [None, "text-delta", {}, {"audio_duration_ms": 0}, {"audio_duration_ms": "n/a"}],
)
def test_audio_emit_event_skips_non_cadence_results(
    timing_enabled: None,
    caplog: pytest.LogCaptureFixture,
    audio_result: object,
) -> None:
    with _capture_module_logs(caplog):
        log_audio_emit_event("s1", 1, "req-1", audio_result, 80)

    assert _lines(caplog) == []


def test_audio_emit_site_attributes_overlap_chunk_to_draining_response(
    monkeypatch: pytest.MonkeyPatch,
    timing_enabled: None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A late chunk of a draining response must be timed against that
    response's own playback watermark, not the newer active response's zero
    cursor, and output the channel rejects must stay out of the stream."""
    import asyncio

    from vllm_omni.engine.duplex.config import DuplexCapabilities, DuplexSessionConfig
    from vllm_omni.engine.duplex.session.engine_session import DuplexEngineSession
    from vllm_omni.engine.duplex.session.model_channel import ModelChannel

    monkeypatch.setattr(duplex_frame_timing, "_tick_pacers", OrderedDict())

    session = DuplexEngineSession(
        session_id="s-overlap-emit",
        config=DuplexSessionConfig(model="m", modalities=["text", "audio"], extra_body={"auto_response": True}),
        capabilities=DuplexCapabilities(supports_concurrent_turn_requests=True, supports_core_resumable_request=False),
    )
    session.begin_response(turn_id=1)
    r1 = session.active_response_id
    assert r1 is not None
    session.mark_audio_sent(160)
    r1_request = "duplex-s.x.e.0.r.stage3-turn1"
    session.bind_draining_request(r1_request, r1)
    session.begin_response(turn_id=2)
    session.bind_request("duplex-s.x.e.0.r.stage1-turn2")
    # r1 keeps its watermark while the active response restarts at zero —
    # the overlap state the pre-rework site misread via session.playback.
    assert session.playback_for_response(r1).sent_ms == 160
    assert session.playback.sent_ms == 0

    class _Plane:
        def is_terminal(self, request_id: str | None) -> bool:
            del request_id
            return False

    class _Out:
        def __init__(self) -> None:
            self.events: list[dict[str, object]] = []

        def auto_responds(self) -> bool:
            return True

        def emit(self, payload: dict[str, object]) -> None:
            self.events.append(payload)

    out = _Out()

    async def _noop(*_args: object, **_kwargs: object) -> None:
        return None

    channel = ModelChannel(
        SimpleNamespace(
            session=session,
            plugin=SimpleNamespace(data_plane=_Plane()),
            run=SimpleNamespace(closing=False),
            # The emit path records into the history-calibration ledger
            # before emitting; this session runs without one.
            history_calibration=None,
        ),
        out,
        close_from_runtime=_noop,
        schedule_silence_continuation=_noop,
        abort_request=_noop,
    )

    def _delta(request_id: str) -> dict[str, object]:
        return {
            "data_plane_request_id": request_id,
            "audio": "b64",
            "audio_duration_ms": 240,
            "end_of_turn": False,
        }

    with _capture_module_logs(caplog):
        asyncio.run(channel._send_one_model_output_event(_delta(r1_request)))
        # Unknown request: rejected at the acceptance gate, so it must not
        # reach the cadence stream either.
        asyncio.run(channel._send_one_model_output_event(_delta("duplex-s.x.e.0.r.unknown")))

    (line,) = [message for message in _lines(caplog) if "event=audio_emit" in message]
    assert line.startswith("DUPLEX_FRAME_TIMING event=audio_emit t_ns=")
    assert f"request_id={r1_request}" in line
    assert f"response_id={r1}" in line
    # The owning response's pre-emit watermark, read before mark_audio_sent
    # advanced it; the old site would have logged the active cursor's 0.
    assert "sent_ms=160" in line


def test_connector_get_event_reports_chunk_age_from_put_stamp(
    timing_enabled: None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    with _capture_module_logs(caplog):
        log_connector_get_event("r1_0_0", 1, 128, frame_timing_clock(), put_t_ns=time.monotonic_ns() - 1_500_000)

    (line,) = _lines(caplog)
    assert line.startswith("DUPLEX_FRAME_TIMING event=connector_get t_ns=")
    assert "bytes=128" in line
    assert "wrap_ms=" in line
    age_ms = float(line.split("chunk_age_ms=")[1].split()[0])
    # The stamp is a host-clock monotonic stamp, so the age crosses process
    # boundaries; here it is the 1.5 ms since the synthetic put.
    assert age_ms == pytest.approx(1.5, abs=0.5)


def test_connector_get_event_reports_na_without_a_put_stamp(
    timing_enabled: None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    with _capture_module_logs(caplog):
        log_connector_get_event("r1_0_0", 1, 128, frame_timing_clock())

    (line,) = _lines(caplog)
    # Producer ran with the flag off: no stamp rode the chunk.
    assert "chunk_age_ms=na" in line


def test_frame_timing_synchronize_only_syncs_when_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import vllm_omni.platforms as platforms_module

    sync_calls: list[str] = []
    monkeypatch.setattr(
        platforms_module,
        "current_omni_platform",
        SimpleNamespace(synchronize=lambda: sync_calls.append("sync")),
    )

    monkeypatch.setattr(duplex_frame_timing, "_DUPLEX_FRAME_TIMING_ENABLED", False)
    frame_timing_synchronize()
    assert sync_calls == []

    monkeypatch.setattr(duplex_frame_timing, "_DUPLEX_FRAME_TIMING_ENABLED", True)
    frame_timing_synchronize()
    assert sync_calls == ["sync"]


def test_site_hooks_are_free_when_disabled(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(duplex_frame_timing, "_DUPLEX_FRAME_TIMING_ENABLED", False)

    assert frame_timing_clock() == 0.0
    with _capture_module_logs(caplog):
        log_stage1_decode_event("req-1", 5, frame_timing_clock(), 1)

    assert _lines(caplog) == []
    # No perf_counter stamp is taken while disabled, so wrap timings stay
    # free of clock reads on the disabled path.
    assert duplex_frame_timing_enabled() is False


def test_stage1_decode_event_maps_missing_request_id(
    timing_enabled: None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    with _capture_module_logs(caplog):
        log_stage1_decode_event(None, 5, frame_timing_clock(), 3)

    (line,) = _lines(caplog)
    assert line.startswith("DUPLEX_FRAME_TIMING event=stage1_decode t_ns=")
    assert "request_id=unknown" in line
    assert "frames=5" in line
    assert "num_req=3" in line
    assert "decode_ms=" in line


def test_connector_put_site_emits_and_stamps(
    timing_enabled: None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from vllm_omni.data_entry_keys import OmniPayloadStruct
    from vllm_omni.distributed.omni_connectors.transfer_adapter import chunk_transfer_adapter

    put_payloads: list[OmniPayloadStruct] = []

    def _fake_put(**kwargs: object) -> tuple[bool, int, dict]:
        put_payloads.append(kwargs["data"])
        return True, 128, {}

    adapter = SimpleNamespace(
        connector=SimpleNamespace(stage_id=1, put=_fake_put),
        custom_process_next_stage_input_func=lambda **_kwargs: OmniPayloadStruct(),
        _accepts_new_token_ids=lambda _processor: False,
        put_req_chunk=defaultdict(int),
        ramp_chunk_count=defaultdict(int),
        _sender_state_lock=threading.Lock(),
        _sender_tokens={},
        record_send_failure=lambda *_args, **_kwargs: None,
    )
    task = {
        "multimodal_output": None,
        "request": SimpleNamespace(request_id="internal-1", external_req_id="r1"),
        "is_finished": False,
        "is_segment_finished": False,
    }

    with _capture_module_logs(caplog):
        chunk_transfer_adapter.OmniChunkTransferAdapter._send_single_request_for_generation(adapter, task)

    (line,) = _lines(caplog)
    assert line.startswith("DUPLEX_FRAME_TIMING event=connector_put t_ns=")
    assert "key=r1_1_0" in line
    assert "ok=true" in line
    assert "bytes=128" in line
    assert "wrap_ms=" in line
    # The outgoing chunk itself carries the put stamp the receiving process
    # will report as its chunk_age_ms.
    (payload,) = put_payloads
    assert payload.meta.put_t_ns is not None


def test_put_stamp_of_reads_the_stamp_like_the_consumer() -> None:
    stamped = time.monotonic_ns()
    assert put_stamp_of(({"meta": {"put_t_ns": stamped}}, 128, {})) == stamped
    # No stamp, no meta, nothing received: each reads as an unknown age.
    assert put_stamp_of(({"meta": {}}, 128, {})) is None
    assert put_stamp_of(({"codes": [1]}, 128, {})) is None
    assert put_stamp_of((None, 0, None)) is None
    assert put_stamp_of(()) is None
    assert put_stamp_of(None) is None
    # bool is an int subclass; it is never a stamp.
    assert put_stamp_of(({"meta": {"put_t_ns": True}}, 128, {})) is None


def test_native_mrv2_connector_put_site_emits_and_stamps(
    timing_enabled: None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The native MRv2 data plane sends chunks from its own save loop; its
    hook stamps the payload and logs the same line as the adapter's."""
    from vllm_omni.data_entry_keys import MetaStruct, OmniPayloadStruct
    from vllm_omni.distributed.omni_connectors.model_runner import omni_connector_payload_transport as transport

    put_payloads: list[OmniPayloadStruct] = []

    def _fake_put(**kwargs: object) -> tuple[bool, int, dict]:
        put_payloads.append(kwargs["data"])
        return True, 128, {}

    runner = SimpleNamespace(
        _omni_connector=SimpleNamespace(put=_fake_put),
        _async_chunk=True,
        _decrement_pending_save_count=lambda _request_id: None,
    )
    meta = MetaStruct()
    queued = OmniPayloadStruct(meta=meta)
    task = {
        "stage_id": 0,
        "next_stage_id": 1,
        "put_key": "r1_0_0",
        "data": queued,
        "request_id": "r1",
        "completion": None,
    }

    with _capture_module_logs(caplog):
        sent = transport._OmniConnectorPayloadTransportMixin._send_single_request(runner, task)

    assert sent is True
    (line,) = _lines(caplog)
    assert line.startswith("DUPLEX_FRAME_TIMING event=connector_put t_ns=")
    assert "key=r1_0_0" in line
    assert "stage=0" in line
    assert "ok=true" in line
    assert "bytes=128" in line
    # The outgoing chunk itself carries the put stamp the receiving process
    # will report as its chunk_age_ms — on a copy, so the payload the model
    # thread queued for this send stays as built.
    (payload,) = put_payloads
    assert payload is not queued
    assert payload.meta.put_t_ns is not None
    assert meta.put_t_ns is None

    # A full-payload stage shares this send loop. Its put is not a chunk
    # handoff: the payload goes out unstamped and no line is logged.
    caplog.clear()
    full_payload = OmniPayloadStruct(meta=MetaStruct())
    runner._async_chunk = False
    with _capture_module_logs(caplog):
        sent = transport._OmniConnectorPayloadTransportMixin._send_single_request(runner, dict(task, data=full_payload))

    assert sent is True
    assert _lines(caplog) == []
    assert full_payload.meta.put_t_ns is None


@pytest.mark.parametrize("shape", ["struct", "struct_without_meta", "finish_marker", "collect_stats_dict"])
def test_native_mrv2_chunk_age_crosses_the_wire_for_every_chunk_shape(
    timing_enabled: None,
    caplog: pytest.LogCaptureFixture,
    shape: str,
) -> None:
    """Put site, connector codec, get site — for each chunk shape the native
    MRv2 transport queues. The dict shapes and a struct with no meta used to
    go out unstamped, so the receiving stage logged ``chunk_age_ms=na``."""
    from vllm_omni.data_entry_keys import MetaStruct, OmniPayloadStruct, to_dict
    from vllm_omni.distributed.omni_connectors.model_runner import omni_connector_payload_transport as transport
    from vllm_omni.distributed.omni_connectors.utils.serialization import OmniSerializer

    mixin = transport._OmniConnectorPayloadTransportMixin
    if shape == "struct":
        payload: object = OmniPayloadStruct(meta=MetaStruct(chunk_seq=1))
    elif shape == "struct_without_meta":
        payload = OmniPayloadStruct(request_id="r1")
    elif shape == "finish_marker":
        payload = mixin._finish_marker_payload()
    else:
        # What _publish_chunk_cohort queues for a collect_stats session.
        chunk = to_dict(OmniPayloadStruct(meta=MetaStruct(chunk_seq=1)))
        payload = {**chunk, "meta": {**(chunk.get("meta") or {}), "duplex_perf_chunk": [0, 1]}}

    wire: list[bytes] = []

    def _put(**kwargs: object) -> tuple[bool, int, dict]:
        wire.append(OmniSerializer.serialize(kwargs["data"]))
        return True, len(wire[-1]), {}

    def _get(*_args: object, **_kwargs: object) -> tuple[object, int, dict]:
        return OmniSerializer.deserialize(wire[0]), 128, {}

    connector = SimpleNamespace(put=_put, get=_get)
    sender = SimpleNamespace(
        _omni_connector=connector,
        _async_chunk=True,
        _decrement_pending_save_count=lambda _request_id: None,
    )
    receiver = SimpleNamespace(_stage_payload_broadcast_groups=lambda: ())
    # The real funnel decides whether a get happens at all, so bind it.
    receiver._recv_ordinary_stage_result = MethodType(mixin._recv_ordinary_stage_result, receiver)
    receiver._get_stage_payload = MethodType(mixin._get_stage_payload, receiver)

    with _capture_module_logs(caplog):
        sent = mixin._send_single_request(
            sender,
            {
                "stage_id": 0,
                "next_stage_id": 1,
                "put_key": "r1_0_0",
                "data": payload,
                "request_id": "r1",
                "completion": None,
            },
        )
        received = mixin._recv_async_chunk_result(receiver, connector, "0", "1", "r1_0_0", None)

    assert sent is True
    assert isinstance(received, tuple)
    put_line, get_line = _lines(caplog)
    assert put_line.startswith("DUPLEX_FRAME_TIMING event=connector_put t_ns=")
    assert get_line.startswith("DUPLEX_FRAME_TIMING event=connector_get t_ns=")
    # Numeric, not na: the stamp rode this shape through the real codec.
    assert "chunk_age_ms=na" not in get_line
    age_ms = float(get_line.split("chunk_age_ms=")[1].split()[0])
    assert 0.0 <= age_ms < 1000.0


def test_native_mrv2_connector_get_site_reports_chunk_age_from_put_stamp(
    timing_enabled: None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from vllm_omni.distributed.omni_connectors.model_runner import omni_connector_payload_transport as transport

    put_t_ns = time.monotonic_ns() - 1_500_000
    connector = SimpleNamespace(get=lambda *_args, **_kwargs: ({"meta": {"put_t_ns": put_t_ns}}, 128, {}))
    mixin = transport._OmniConnectorPayloadTransportMixin

    def _runner(*, leader: bool) -> SimpleNamespace:
        runner = SimpleNamespace(
            _stage_payload_broadcast_groups=lambda: (),
            is_data_transfer_rank=lambda: leader,
        )
        # The real funnel decides whether a get happens at all, so bind it.
        runner._recv_ordinary_stage_result = MethodType(mixin._recv_ordinary_stage_result, runner)
        runner._get_stage_payload = MethodType(mixin._get_stage_payload, runner)
        return runner

    runner = _runner(leader=True)

    with _capture_module_logs(caplog):
        result = mixin._recv_async_chunk_result(runner, connector, "0", "1", "r1_0_0", None)

    assert isinstance(result, tuple)
    (line,) = _lines(caplog)
    assert line.startswith("DUPLEX_FRAME_TIMING event=connector_get t_ns=")
    assert "key=r1_0_0" in line
    assert "stage=1" in line
    assert "bytes=128" in line
    age_ms = float(line.split("chunk_age_ms=")[1].split()[0])
    # Host-clock monotonic stamp: the age is the 1.5 ms since the synthetic put.
    assert age_ms == pytest.approx(1.5, abs=0.5)

    # A poll that found nothing is not a handoff, and neither is a rank that
    # only mirrors the leader's payload: no line for either.
    caplog.clear()
    empty_connector = SimpleNamespace(get=lambda *_args, **_kwargs: None)
    # A TP group is what makes the rank matter; without one every rank leads.
    follower = _runner(leader=False)
    follower._stage_payload_broadcast_groups = lambda: (object(),)
    with _capture_module_logs(caplog):
        missed = mixin._recv_async_chunk_result(runner, empty_connector, "0", "1", "r1_0_0", None)
        mirrored = mixin._recv_async_chunk_result(follower, connector, "0", "1", "r1_0_0", None)

    assert missed is None
    assert mirrored is None
    assert _lines(caplog) == []


def test_native_mrv2_connector_sites_are_free_when_disabled(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """With the flag off neither site may touch the host: upstream's own
    mixin tests drive both from a host that carries no runner state."""
    from vllm_omni.data_entry_keys import OmniPayloadStruct
    from vllm_omni.distributed.omni_connectors.model_runner import omni_connector_payload_transport as transport

    monkeypatch.setattr(duplex_frame_timing, "_DUPLEX_FRAME_TIMING_ENABLED", False)
    mixin = transport._OmniConnectorPayloadTransportMixin
    connector = SimpleNamespace(
        get=lambda *_args, **_kwargs: ({"meta": {}}, 128, {}),
        put=lambda **_kwargs: (True, 128, {}),
    )
    # No _stage_id or _async_chunk anywhere: the hooks never look for them.
    receiver = SimpleNamespace(_stage_payload_broadcast_groups=lambda: ())
    receiver._recv_ordinary_stage_result = MethodType(mixin._recv_ordinary_stage_result, receiver)
    receiver._get_stage_payload = MethodType(mixin._get_stage_payload, receiver)
    sender = SimpleNamespace(
        _omni_connector=connector,
        _decrement_pending_save_count=lambda _request_id: None,
    )
    payload = OmniPayloadStruct()

    with _capture_module_logs(caplog):
        received = mixin._recv_async_chunk_result(receiver, connector, "0", "1", "r1_0_0", None)
        sent = mixin._send_single_request(
            sender,
            {"stage_id": 0, "next_stage_id": 1, "put_key": "r1_0_0", "data": payload, "request_id": "r1"},
        )

    assert isinstance(received, tuple)
    assert sent is True
    assert _lines(caplog) == []
    assert payload.meta is None


def test_stage1_decode_site_reports_frame_count(
    monkeypatch: pytest.MonkeyPatch,
    timing_enabled: None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import torch
    from torch import nn

    import vllm_omni.platforms as platforms_module
    from vllm_omni.model_executor.models.personaplex.personaplex_code2wav import PersonaPlexCode2Wav

    # The site closes its span with a platform host sync; stub it so the
    # test stays on CPU and records that the sync ran.
    sync_calls: list[str] = []
    monkeypatch.setattr(
        platforms_module,
        "current_omni_platform",
        SimpleNamespace(synchronize=lambda: sync_calls.append("sync")),
    )

    class _FakeStreamingMimi(nn.Module):
        def streaming_init(self, num_rows: int, *, encode: bool = True) -> None:
            pass

        def decode_frame(self, codes: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
            # Shared-row decoder interface (#8441): codes [rows, k] -> PCM [rows, samples].
            return torch.zeros(codes.shape[0], 4, dtype=torch.float32)

        def reset_slot(self, row: int) -> None:
            pass

    mimi_config = SimpleNamespace(num_codebooks=2, sample_rate=24000, samples_per_frame=4, mimi_name=None)
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            model="/unused",
            hf_config=SimpleNamespace(mimi_config=mimi_config, mimi_name=None),
            duplex_max_sessions=1,
        ),
        device_config=SimpleNamespace(device="cpu"),
    )
    model = PersonaPlexCode2Wav(vllm_config=vllm_config)
    model.mimi = _FakeStreamingMimi()
    model._mimi_device = torch.device("cpu")

    # 2 codebooks x 3 frames, flattened codebook-major.
    codes = torch.arange(3, dtype=torch.long).repeat(2)

    with _capture_module_logs(caplog):
        model(input_ids=codes, request_ids=["req-1"])

    (line,) = _lines(caplog)
    assert line.startswith("DUPLEX_FRAME_TIMING event=stage1_decode t_ns=")
    assert "request_id=req-1" in line
    assert "frames=3" in line
    assert "num_req=1" in line
    assert "decode_ms=" in line
    assert sync_calls == ["sync"]


def test_stage1_decode_site_covers_the_async_spans_path(
    monkeypatch: pytest.MonkeyPatch,
    timing_enabled: None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import torch
    from torch import nn

    import vllm_omni.platforms as platforms_module
    from vllm_omni.model_executor.models.personaplex.personaplex_code2wav import PersonaPlexCode2Wav

    # Async-chunk steps decode through _decode_input_id_spans' shared batched
    # pass, not the per-request fallback; the site must fire there too.
    sync_calls: list[str] = []
    monkeypatch.setattr(
        platforms_module,
        "current_omni_platform",
        SimpleNamespace(synchronize=lambda: sync_calls.append("sync")),
    )

    class _FakeBatchedMimi(nn.Module):
        def streaming_init(self, num_rows: int, *, encode: bool = True) -> None:
            pass

        def decode_frame(self, codes: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
            return torch.zeros(codes.shape[0], 4, dtype=torch.float32)

        def reset_slot(self, row: int) -> None:
            pass

    mimi_config = SimpleNamespace(num_codebooks=2, sample_rate=24000, samples_per_frame=4, mimi_name=None)
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            model="/unused",
            hf_config=SimpleNamespace(mimi_config=mimi_config, mimi_name=None),
            duplex_max_sessions=1,
            async_chunk=True,
        ),
        device_config=SimpleNamespace(device="cpu"),
    )
    model = PersonaPlexCode2Wav(vllm_config=vllm_config)
    model._install_mimi(_FakeBatchedMimi(), torch.device("cpu"))

    # 2 codebooks x 3 frames, flattened codebook-major; the runner hands the
    # step's token spans via seq_token_counts, taking the fast path.
    codes = torch.arange(3, dtype=torch.long).repeat(2)

    with _capture_module_logs(caplog):
        model(input_ids=codes, request_ids=["req-1"], seq_token_counts=[codes.numel()])

    (line,) = _lines(caplog)
    assert line.startswith("DUPLEX_FRAME_TIMING event=stage1_decode t_ns=")
    assert "request_id=req-1" in line
    assert "frames=3" in line
    assert "num_req=1" in line
    assert "decode_ms=" in line
    assert sync_calls == ["sync"]
