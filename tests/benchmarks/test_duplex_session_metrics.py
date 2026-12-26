# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pybase64 as base64
import pytest
from websockets.exceptions import ConnectionClosedOK

from vllm_omni.benchmarks.duplex_session_metrics import (
    apply_session_stats_to_request_metrics,
    build_duplex_metrics_report,
    collect_duplex_session_metrics,
    duplex_chunk_metrics,
    duplex_response_latency_metrics,
    print_duplex_chunk_metrics,
    print_duplex_response_latency_metrics,
    session_stats_chunk_metrics,
    session_stats_turn_metrics,
    union_ns,
)
from vllm_omni.clients import duplex, realtime
from vllm_omni.clients.duplex import EventCollector
from vllm_omni.engine.duplex.session.engine_session import RESPONSE_REQUEST_MEASUREMENT_ORIGIN
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.data_plane import THINKER_FIRST_TEXT_TTFT_ORIGIN

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.benchmark]


def _server_timed(event: dict[str, object], *, ttft_ms: float, ttfp_ms: float) -> dict[str, object]:
    """Attach the server's request-start TTFT/TTFP, as the duplex runtime does."""
    event["metadata"] = {
        "vllm_omni": {
            "response_request_metrics": {
                "source": "server_monotonic_request_start",
                "measurement_origin": {"ttft": "accepted native-append start", "ttfp": "accepted native-append start"},
                "ttft_ms": ttft_ms,
                "ttfp_ms": ttfp_ms,
            }
        }
    }
    return event


def _turn(collector: EventCollector, response_id: str, created_at_s: float, *, text_s: float, audio_s: float) -> None:
    collector.add({"type": "response.created", "response": {"id": response_id}}, received_at_s=created_at_s)
    collector.add(
        _server_timed(
            {"type": "response.output_audio_transcript.delta", "response_id": response_id, "delta": "Hi"},
            ttft_ms=50.0,
            ttfp_ms=150.0,
        ),
        received_at_s=created_at_s + text_s,
    )
    collector.add(
        _server_timed(
            {"type": "response.output_audio.delta", "response_id": response_id, "delta": "AAAA"},
            ttft_ms=50.0,
            ttfp_ms=150.0,
        ),
        received_at_s=created_at_s + audio_s,
    )
    collector.add({"type": "response.done", "response": {"id": response_id}}, received_at_s=created_at_s + 1.0)


def test_client_append_ttfp_is_not_mixed_with_created_ttfp():
    collector = EventCollector()
    collector.note_client_append({"sent_at_s": 9.6, "event_id": "append-last"})
    _turn(collector, "r1", 10.0, text_s=0.3, audio_s=0.4)

    bundle = collect_duplex_session_metrics(collector, stream_start=9.0, session_id="s")

    (metric,) = bundle.request_metrics
    assert metric["client_ttfp_ms"] == 800.0
    assert metric["response_created_to_first_audio_ms"] == 400.0
    assert bundle.session_metrics["client_ttfp_ms"]["mean"] == 800.0


def test_client_latency_is_absent_for_a_response_without_output():
    collector = EventCollector()
    _turn(collector, "r1", 10.0, text_s=0.3, audio_s=0.4)
    collector.add({"type": "response.created", "response": {"id": "r2"}}, received_at_s=12.0)
    collector.add({"type": "response.done", "response": {"id": "r2"}}, received_at_s=12.1)

    bundle = collect_duplex_session_metrics(collector, stream_start=9.0, session_id="s")

    assert [metric["response_id"] for metric in bundle.request_metrics] == ["r1"]


def test_response_latency_splits_ttft_by_measurement_origin(capsys):
    rows: list[dict[str, object]] = [
        {"ttft_ms": 70.0, "measurement_origin": {"ttft": THINKER_FIRST_TEXT_TTFT_ORIGIN}},
        {"ttft_ms": 500.0, "measurement_origin": {"ttft": RESPONSE_REQUEST_MEASUREMENT_ORIGIN["ttft"]}},
    ]

    metrics = duplex_response_latency_metrics(rows)

    assert metrics["num_duplex_response_ttft_ms_samples"] == 2
    assert metrics["mean_duplex_response_ttft_ms"] == 285.0
    assert metrics["num_duplex_response_thinker_ttft_ms_samples"] == 1
    assert metrics["mean_duplex_response_thinker_ttft_ms"] == 70.0
    assert metrics["median_duplex_response_thinker_ttft_ms"] == 70.0
    assert metrics["p99_duplex_response_thinker_ttft_ms"] == 70.0
    assert metrics["num_duplex_response_fallback_ttft_ms_samples"] == 1
    assert metrics["mean_duplex_response_fallback_ttft_ms"] == 500.0
    assert metrics["median_duplex_response_fallback_ttft_ms"] == 500.0
    assert metrics["p99_duplex_response_fallback_ttft_ms"] == 500.0

    thinker_only = duplex_response_latency_metrics(
        [{"ttft_ms": 70.0, "measurement_origin": {"ttft": THINKER_FIRST_TEXT_TTFT_ORIGIN}}]
    )
    assert thinker_only["num_duplex_response_thinker_ttft_ms_samples"] == 1
    assert thinker_only["num_duplex_response_fallback_ttft_ms_samples"] == 0
    assert "mean_duplex_response_fallback_ttft_ms" not in thinker_only

    print_duplex_response_latency_metrics(metrics)
    printed = capsys.readouterr().out
    lines = [" ".join(line.split()) for line in printed.splitlines()]
    assert "Thinker TTFT samples: 1" in lines
    assert "Fallback TTFT samples: 1" in lines
    assert "Mean server Thinker TTFT (ms): 70.00" in lines
    assert "Mean server fallback TTFT (ms): 500.00" in lines


def test_response_latency_counts_every_response_once_across_sessions():
    # One session has three responses, the other one. A mean of session means
    # would weigh the lone response like the other three together.
    rows: list[dict[str, object]] = [{"ttft_ms": 10.0, "client_rtf": 0.5}] * 3
    rows.append({"ttft_ms": 50.0, "client_rtf": 0.7})
    rows.append({"ttft_ms": None, "ttfp_ms": True, "client_rtf": True})

    metrics = duplex_response_latency_metrics(rows)

    assert metrics == {
        "num_duplex_response_ttft_ms_samples": 4,
        "mean_duplex_response_ttft_ms": 20.0,
        "median_duplex_response_ttft_ms": 10.0,
        "p99_duplex_response_ttft_ms": 50.0,
        "num_duplex_client_rtf_samples": 4,
        "mean_duplex_client_rtf": 0.55,
        "median_duplex_client_rtf": 0.5,
        "p99_duplex_client_rtf": 0.7,
    }
    assert duplex_response_latency_metrics([]) == {}


def test_response_latency_flattens_busy_rtf_and_stall_ratio():
    rows: list[dict[str, object]] = [
        {"busy_rtf": 0.2, "stall_ratio": 0.1},
        {"busy_rtf": 0.2, "stall_ratio": 0.1},
        {"busy_rtf": 0.2, "stall_ratio": 0.1},
        {"busy_rtf": 0.4, "stall_ratio": 0.3},
        {"busy_rtf": None, "stall_ratio": float("nan")},
    ]

    metrics = duplex_response_latency_metrics(rows)

    assert metrics["num_duplex_busy_rtf_samples"] == 4
    assert metrics["mean_duplex_busy_rtf"] == 0.25
    assert metrics["median_duplex_busy_rtf"] == 0.2
    assert metrics["p99_duplex_busy_rtf"] == 0.4
    assert metrics["num_duplex_stall_ratio_samples"] == 4
    assert metrics["mean_duplex_stall_ratio"] == 0.15
    assert metrics["median_duplex_stall_ratio"] == 0.1
    assert metrics["p99_duplex_stall_ratio"] == 0.3


def test_report_and_console_expose_the_flat_latency_keys(capsys):
    collector = EventCollector()
    _turn(collector, "r1", 10.0, text_s=0.3, audio_s=0.4)
    bundle = collect_duplex_session_metrics(collector, stream_start=9.0, session_id="s")

    report = build_duplex_metrics_report(
        request_metrics=bundle.request_metrics,
        session_metrics=[bundle.session_metrics],
    )
    assert "mean_duplex_client_ttfp_ms" not in report
    assert "mean_duplex_client_rtf" not in report
    assert "mean_duplex_busy_rtf" not in report
    assert "mean_duplex_stall_ratio" not in report
    assert report["mean_duplex_response_ttfp_ms"] == 150.0
    assert bundle.request_metrics[0]["response_created_to_first_audio_ms"] == 400.0

    print_duplex_response_latency_metrics(duplex_response_latency_metrics(bundle.request_metrics))
    printed = capsys.readouterr().out
    assert "Duplex Per-Response Latency" in printed
    assert "Mean server TTFT (ms):" in printed and "50.00" in printed
    assert "Mean client append TTFP" not in printed
    assert "Mean client append RTF" not in printed
    print_duplex_response_latency_metrics({})
    assert capsys.readouterr().out == ""


# --------------------------------------------------------------------------- #
# Server-side session stats (RFC #8325)                                       #
# --------------------------------------------------------------------------- #

_MS = 1_000_000


def _audio(duration_ms):
    return {"response_id": "r", "emitted_ns": 0, "duration_ms": duration_ms}


def _stats_chunk(seq, submitted, done, spans_by_stage, *, complete=True, truncated=False):
    return {
        "seq": seq,
        "submitted_ns": submitted * _MS,
        "done_ns": None if done is None else done * _MS,
        "complete": complete,
        "truncated": truncated,
        "stage_work": [
            {"stage_id": stage_id, "spans": [[start * _MS, length * _MS] for start, length in spans]}
            for stage_id, spans in spans_by_stage.items()
        ],
    }


def test_native_unit_deadlines_pool_units_and_ignore_drain_padding():
    from vllm_omni.benchmarks.duplex_session_metrics import collect_unit_metrics, duplex_stream_metrics

    collector = EventCollector()
    for i in range(4):
        collector.note_client_append({"event_id": str(i), "sent_at_s": 10.0 + i})

    def receipt(end_ms, decision, at):
        collector.add(
            {"type": "input_audio_buffer.processed", "units": [{"end_ms": end_ms, "decision": decision}]},
            received_at_s=at,
        )

    receipt(1000, "listen", 10.25)
    receipt(1000, "listen", 10.5)
    receipt(2000, "speak", 12.25)
    receipt(3000, "timed_out", 13)
    receipt(4000, "listen", 13.9)
    row = collect_unit_metrics(collector, expected=3, period_ms=1000, success=True)
    assert row == {
        "unit_lags_s": [0.25, 1.25],
        "units_expected": 3,
        "units_completed": 2,
        "units_on_time": 1,
        "units_missed": 2,
        "sessions_failed": 0,
    }
    failed = collect_unit_metrics(collector, expected=1, period_ms=1000, success=False)
    assert duplex_stream_metrics([failed])["unit_lag_s"]["p90"] is None
    summary = duplex_stream_metrics([row, failed])
    assert summary["unit_lag_s"]["p90"] == pytest.approx(1.15)
    assert summary["unit_miss_rate"] == 3 / 4
    assert summary["sessions_failed"] == 1
    assert summary["units_completed"] == 2
    assert summary["units_on_time"] == 1
    assert summary["units_on_time"] + summary["units_missed"] == summary["units_expected"]
    assert "unit_lag_s" not in duplex_stream_metrics([{}])


def test_union_ns_counts_overlap_once() -> None:
    assert union_ns([]) == 0
    assert union_ns([[0, 10], [5, 10], [30, 5]]) == 20
    assert union_ns([[30, 5], [0, 10], [10, 5]]) == 20


def test_turn_metrics_union_pipelined_chunks_and_skip_input_waits() -> None:
    # Chunk 1: [0, 100] in engine; stage spans 10-50 and 40-90. Chunk 2 arrives at
    # 1000 (input wait not counted) and pipelines with nothing: 1010-1060.
    turn = {
        "epoch": 0,
        "turn_id": 3,
        "status": "done",
        "final": True,
        "chunks": [
            _stats_chunk(1, 0, 100, {0: [(10, 40)], 1: [(40, 50)]}),
            _stats_chunk(2, 1000, 1070, {0: [(1010, 50)]}),
        ],
        "audio": [_audio(500.0), _audio(500.0)],
    }

    metrics = session_stats_turn_metrics(turn)

    assert metrics["final"] is True
    assert metrics["generation_ms"] == 130.0  # 10..90 plus 1010..1060
    assert metrics["turn_span_ms"] == 170.0  # 0..100 plus 1000..1070
    assert metrics["audio_ms"] == 1000.0
    assert metrics["busy_rtf"] == 0.13
    assert metrics["stall_ms"] == 40.0
    assert metrics["stall_ratio"] == 0.04


@pytest.mark.parametrize(
    "turn",
    [
        # The server's verdict decides: not final means no numbers, even if every chunk looks done.
        {"status": "done", "final": False, "chunks": [_stats_chunk(1, 0, 10, {0: [(0, 5)]})], "audio": [_audio(1.0)]},
        {"status": "cancelled", "final": False, "chunks": [_stats_chunk(1, 0, None, {}, complete=False)]},
        # A final flag without chunk end times is not trusted either.
        {"status": "done", "final": True, "chunks": [_stats_chunk(1, 0, None, {})]},
    ],
)
def test_turn_metrics_are_withheld_until_final(turn: dict[str, object]) -> None:
    metrics = session_stats_turn_metrics({"epoch": 0, "turn_id": 0, **turn})
    assert metrics == {"final": False, "epoch": 0, "turn_id": 0}


def test_listen_turn_has_stall_time_but_no_ratios() -> None:
    turn = {
        "epoch": 0,
        "turn_id": 0,
        "status": "listen",
        "final": True,
        "chunks": [_stats_chunk(1, 0, 30, {0: [(10, 10)]})],
        "audio": [],
    }
    metrics = session_stats_turn_metrics(turn)
    assert (metrics["busy_rtf"], metrics["stall_ratio"], metrics["stall_ms"]) == (None, None, 20.0)


def test_an_audio_turn_missing_a_stages_spans_gets_no_numbers() -> None:
    turn = {
        "epoch": 0,
        "turn_id": 0,
        "status": "done",
        "final": True,
        "chunks": [_stats_chunk(1, 0, 100, {0: [(10, 40)], 1: [(40, 50)]})],
        "audio": [_audio(500.0)],
    }
    # Busy RTF without the vocoder's work would read low.
    assert session_stats_turn_metrics(turn, stage_ids=[0, 1, 2]) == {
        "final": False,
        "epoch": 0,
        "turn_id": 0,
        "missing_stage_ids": [2],
    }
    assert session_stats_turn_metrics(turn, stage_ids=[0, 1])["busy_rtf"] == 0.16
    # A listen turn needs no work from the speaking stages.
    listen = {**turn, "status": "listen", "audio": []}
    assert session_stats_turn_metrics(listen, stage_ids=[0, 1, 2])["final"] is True


def test_apply_session_stats_is_skipped_without_a_snapshot() -> None:
    rows: list[dict[str, object]] = [{"response_id": "r1"}]
    apply_session_stats_to_request_metrics(rows, None)
    assert "busy_rtf" not in rows[0]


def test_collect_attaches_session_stats_and_flattens_busy_rtf(capsys) -> None:
    collector = EventCollector()
    _turn(collector, "r1", 10.0, text_s=0.3, audio_s=0.4)
    stats = {
        "stages": [{"stage_id": 0}, {"stage_id": 1}, {"stage_id": 2}],
        "turns": [
            {
                "response_ids": ["r1"],
                "final": True,
                "status": "done",
                "epoch": 0,
                "turn_id": 0,
                "chunks": [_stats_chunk(1, 0, 20, {0: [(0, 10)], 1: [(10, 5)], 2: [(15, 5)]})],
                "audio": [_audio(100.0)],
            }
        ],
    }

    bundle = collect_duplex_session_metrics(collector, stream_start=9.0, session_id="s", session_stats=stats)
    (metric,) = bundle.request_metrics
    assert metric["busy_rtf"] == 0.2
    assert metric["stall_ratio"] == 0.0
    assert metric["server_stats_final"] is True
    assert bundle.session_metrics["busy_rtf"]["mean"] == 0.2

    report = build_duplex_metrics_report(
        request_metrics=bundle.request_metrics,
        session_metrics=[bundle.session_metrics],
    )
    assert report["mean_duplex_busy_rtf"] == 0.2
    assert report["mean_duplex_stall_ratio"] == 0.0
    print_duplex_response_latency_metrics(duplex_response_latency_metrics(bundle.request_metrics))
    printed = capsys.readouterr().out
    lines = [" ".join(line.split()) for line in printed.splitlines()]
    assert "Mean busy RTF: 0.200000" in lines
    assert "Mean stall ratio: 0.000000" in lines


def _stats_turn(turn_id, chunks, *, final=True, status="done"):
    return {"epoch": 0, "turn_id": turn_id, "status": status, "final": final, "chunks": chunks, "audio": []}


def test_chunk_metrics_time_the_chunks_of_final_turns_in_submission_order() -> None:
    stats = {
        "turns": [
            _stats_turn(1, [_stats_chunk(2, 1000, 2300, {0: [(1100, 900)], 1: [(1900, 400)]})]),
            _stats_turn(0, [_stats_chunk(1, 0, 300, {0: [(20, 200)]})], status="listen"),
            _stats_turn(2, [_stats_chunk(3, 2000, None, {0: [(2010, 50)]})], final=False, status="open"),
        ]
    }

    rows = session_stats_chunk_metrics(stats)

    assert [(row["turn_id"], row["seq"]) for row in rows] == [(0, 1), (1, 2), (2, 3)]
    assert [row["in_engine_ms"] for row in rows] == [300.0, 1300.0, None]
    assert [row["queue_ms"] for row in rows] == [20.0, 100.0, None]
    assert session_stats_chunk_metrics(None) == []
    assert session_stats_chunk_metrics({"turns": None}) == []


def test_chunk_metrics_leave_spanless_chunks_and_turns_missing_a_stage_untimed() -> None:
    listen = _stats_turn(0, [_stats_chunk(1, 0, 40, {0: [(10, 30)]}), _stats_chunk(2, 1000, 1000, {})])
    speaking = {**_stats_turn(1, [_stats_chunk(3, 3000, 3100, {0: [(3010, 90)]})]), "audio": [_audio(500.0)]}

    rows = session_stats_chunk_metrics({"stages": [{"stage_id": 0}, {"stage_id": 2}], "turns": [listen, speaking]})

    assert [(row["seq"], row["in_engine_ms"], row["queue_ms"]) for row in rows] == [
        (1, 40.0, 10.0),
        (2, None, None),
        (3, None, None),
    ]


def test_chunk_metrics_pool_sessions_into_flat_keys(capsys) -> None:
    sessions = [
        {"chunk_metrics": [{"seq": 1, "in_engine_ms": 100.0, "queue_ms": 10.0}]},
        {
            "units_expected": 3,
            "chunk_metrics": [
                {"seq": 1, "in_engine_ms": 300.0, "queue_ms": 30.0},
                {"seq": 2, "in_engine_ms": 200.0, "queue_ms": 20.0},
                {"seq": 3, "in_engine_ms": None, "queue_ms": None},
                {"seq": 4, "in_engine_ms": 900.0, "queue_ms": 800.0},
            ],
        },
        {
            "units_expected": 1,
            "sessions_failed": 1,
            "chunk_metrics": [{"seq": 1, "in_engine_ms": 5000.0, "queue_ms": 4000.0}],
        },
        {},
    ]

    metrics = duplex_chunk_metrics(sessions)

    assert metrics == {
        "num_duplex_chunk_in_engine_ms_samples": 3,
        "mean_duplex_chunk_in_engine_ms": 200.0,
        "median_duplex_chunk_in_engine_ms": 200.0,
        "p99_duplex_chunk_in_engine_ms": 300.0,
        "num_duplex_chunk_queue_ms_samples": 3,
        "mean_duplex_chunk_queue_ms": 20.0,
        "median_duplex_chunk_queue_ms": 20.0,
        "p99_duplex_chunk_queue_ms": 30.0,
        "num_duplex_chunk_untimed": 1,
        "num_duplex_chunk_after_input": 1,
    }
    assert duplex_chunk_metrics([{}]) == {}
    only_silence = [{"units_expected": 0, "chunk_metrics": [{"seq": 1, "in_engine_ms": 9.0, "queue_ms": 1.0}]}]
    assert duplex_chunk_metrics(only_silence) == {"num_duplex_chunk_untimed": 0, "num_duplex_chunk_after_input": 1}
    report = build_duplex_metrics_report(request_metrics=[], session_metrics=sessions)
    assert report["num_duplex_chunk_untimed"] == 1

    print_duplex_chunk_metrics(metrics)
    lines = [" ".join(line.split()) for line in capsys.readouterr().out.splitlines()]
    assert "Median chunk in-engine time (ms): 200.00" in lines
    assert "Untimed chunks: 1" in lines
    assert "Chunks after the input: 1" in lines
    print_duplex_chunk_metrics({})
    assert capsys.readouterr().out == ""


def test_collect_attaches_chunk_metrics_to_the_session_row() -> None:
    collector = EventCollector()
    _turn(collector, "r1", 10.0, text_s=0.3, audio_s=0.4)
    stats = {"turns": [{**_stats_turn(0, [_stats_chunk(1, 0, 20, {0: [(5, 15)]})]), "response_ids": ["r1"]}]}

    bundle = collect_duplex_session_metrics(collector, stream_start=9.0, session_id="s", session_stats=stats)

    (row,) = bundle.session_metrics["chunk_metrics"]
    assert (row["in_engine_ms"], row["queue_ms"]) == (20.0, 5.0)
    without = collect_duplex_session_metrics(collector, stream_start=9.0, session_id="s")
    assert "chunk_metrics" not in without.session_metrics


def _cancelled_before_output(*, modalities: list[str] | None) -> EventCollector:
    collector = EventCollector()
    response: dict[str, object] = {"id": "resp-a"}
    if modalities is not None:
        response["modalities"] = modalities
    collector.add({"type": "response.created", "response": response}, received_at_s=10.1)
    collector.add(
        {
            "type": "response.done",
            "response": {
                "id": "resp-a",
                "status": "cancelled",
                "metadata": {"vllm_omni": {"stage_metrics": {"0": {"num_tokens_out": 1}}}},
            },
        },
        received_at_s=10.4,
    )
    return collector


def test_text_response_without_any_output_is_a_text_turn():
    bundle = collect_duplex_session_metrics(
        _cancelled_before_output(modalities=["text"]), stream_start=10.0, session_id="sess-1"
    )

    assert bundle.session_metrics["text_turn_count"] == 1
    assert bundle.session_metrics["audio_turn_count"] == 0


def test_response_without_declared_modalities_keeps_the_audio_default():
    bundle = collect_duplex_session_metrics(
        _cancelled_before_output(modalities=None), stream_start=10.0, session_id="sess-1"
    )

    assert bundle.session_metrics["audio_turn_count"] == 1
    assert "text_turn_count" not in bundle.session_metrics


@pytest.mark.asyncio
async def test_real_time_factor_uses_received_pcm_and_pools_responses(monkeypatch, capsys):
    client = realtime.RealtimeDuplexClient("ws://localhost")
    collector = client.events
    collector.output_sample_rate_hz = 16_000
    frames = []
    times = []
    for rid in ("a", "b", "single"):
        frames.append(json.dumps({"type": "response.created", "response": {"id": rid}}))
        times.append(10.0)

    def packet(rid, at, samples):
        data = base64.b64encode(bytes(2 * samples)).decode()
        frames.append(json.dumps({"type": "response.output_audio.delta", "response_id": rid, "delta": data}))
        times.append(at)

    packet("a", 11.0, 8000)
    packet("b", 11.0, 4000)
    packet("single", 11.1, 4000)
    packet("a", 11.125, 0)
    packet("b", 11.25, 8000)
    packet("a", 11.25, 8000)
    packet("a", 11.5, 160)
    client._ws = SimpleNamespace(recv=AsyncMock(side_effect=[*frames, ConnectionClosedOK(None, None)]))
    monkeypatch.setattr(realtime, "time", SimpleNamespace(monotonic=iter(times).__next__))
    processed_times = [t + i * 0.001 for i, t in enumerate(times)]
    monkeypatch.setattr(duplex, "time", SimpleNamespace(monotonic=iter(processed_times).__next__))
    await client._read_events()
    assert collector.event_received_at_s == processed_times

    def rows(enabled):
        return collect_duplex_session_metrics(
            collector, stream_start=10.0, session_id="s", measure_real_time_factor=enabled
        ).request_metrics

    a, b, single = rows(True)
    assert (a["first_audio_from_stream_start_s"], a["last_audio_from_stream_start_s"]) == (1, 1.5)
    assert a["audio_before_last_packet_s"] == 1
    assert a["real_time_factor"] == 0.5
    assert b["real_time_factor"] == 1
    assert single["real_time_factor"] is None
    stats = duplex_response_latency_metrics([a, b, single])
    assert stats["real_time_factor"] == pytest.approx({"count": 2, "p50": 0.75, "p90": 0.95, "p99": 0.995, "max": 1})
    assert duplex_response_latency_metrics([single])["real_time_factor"] == {
        "count": 0,
        "p50": None,
        "p90": None,
        "p99": None,
        "max": None,
    }
    print_duplex_response_latency_metrics(stats)
    assert "Audio Delivery RTF P90: 0.9500 (2 replies)" in capsys.readouterr().out
    legacy = rows(False)
    assert "real_time_factor" not in duplex_response_latency_metrics(legacy)
    assert [{k: row[k] for k in original} for row, original in zip(rows(True), legacy, strict=True)] == legacy


@pytest.mark.parametrize("silent_reply", [False, True])
def test_server_vad_without_audio_preserves_legacy_turn_counts(silent_reply):
    collector = EventCollector()
    if silent_reply:
        collector.add({"type": "response.created", "response": {"id": "s"}})
        collector.add({"type": "response.done", "response": {"id": "s"}})
    legacy = collect_duplex_session_metrics(collector, stream_start=0.0, session_id="empty")
    bundle = collect_duplex_session_metrics(
        collector, stream_start=0.0, session_id="empty", measure_real_time_factor=True
    )
    assert bundle.session_metrics["audio_turn_count"] == legacy.session_metrics["audio_turn_count"] == 0
    assert bundle.request_metrics == legacy.request_metrics == []
    report = build_duplex_metrics_report(
        request_metrics=bundle.request_metrics, session_metrics=[bundle.session_metrics]
    )
    assert report["real_time_factor_coverage"]["replies"] == int(silent_reply)
    assert report["real_time_factor"]["count"] == 0
    assert report["real_time_factor"]["p90"] is None


@pytest.mark.parametrize("created", [0.5, 1.0])
def test_rtf_counts_only_pooled_replies_and_uses_negotiated_rate(created):
    collector = EventCollector()
    collector.add({"type": "response.created", "response": {"id": "r"}}, received_at_s=created)
    for i in range(2):
        event = {
            "type": "response.output_audio.delta",
            "response_id": "r",
            "delta": base64.b64encode(bytes(16000)).decode(),
        }
        if i:
            event["sample_rate_hz"] = 16000
        collector.add(event, received_at_s=2.0 + i * 0.25)
    collector.add({"type": "response.done", "response": {"id": "r", "status": "cancelled"}}, received_at_s=3.0)
    bundle = collect_duplex_session_metrics(collector, stream_start=1.0, session_id="s", measure_real_time_factor=True)
    report = build_duplex_metrics_report(
        request_metrics=bundle.request_metrics, session_metrics=[bundle.session_metrics]
    )
    coverage = report["real_time_factor_coverage"]
    assert coverage["interrupted"] == 1
    assert coverage["measured"] == report["real_time_factor"]["count"] == int(created >= 1.0)
    assert report["real_time_factor"]["p90"] == (0.5 if created >= 1.0 else None)


@pytest.mark.parametrize(
    ("clip_us", "arrivals", "expected_lags", "missed"),
    [
        (2_500_000, [101.16, 103.0, 103.1], [0.2, 1.08, 0.6], 1),
        (2_500_000, [101.16, 102.12], [0.2, 0.2], 1),
        (2_000_000, [101.96, 102.92], [1.0, 1.0], 0),
        (1_999_937, [101.16, 102.12], [0.2, 0.120063], 0),  # One 16 kHz sample trimmed for commit.
        (500_000, [100.8], [0.3], 0),
    ],
)
def test_wall_clock_unit_deadlines(clip_us, arrivals, expected_lags, missed):
    from vllm_omni.benchmarks.duplex_session_metrics import collect_unit_metrics, duplex_stream_metrics

    collector = EventCollector()
    for index, offset in enumerate(range(0, clip_us, 80_000)):
        collector.note_client_append({"event_id": str(index), "sent_at_s": 100 + offset / 1e6})
    collector.commit_sent_at_s = 100 + clip_us / 1e6
    for n, at in enumerate(arrivals, 1):
        collector.add(
            {
                "type": "input_audio_buffer.unit_done",
                "audio_end_us": min(n * 1_000_000, clip_us),
                "decision": "speak" if n == 2 else "listen",
            },
            received_at_s=at,
        )
    expected = (clip_us + 999_999) // 1_000_000
    row = collect_unit_metrics(
        collector, expected=expected, period_ms=1000, packet_ms=80, clip_end_us=clip_us, success=True
    )
    assert row["unit_lags_s"] == pytest.approx(expected_lags)
    assert row["units_missed"] == missed
    summary = duplex_stream_metrics([row])
    assert summary["unit_miss_rate"] == missed / expected
    if len(arrivals) == 3:
        assert summary["unit_lag_s"]["p90"] == pytest.approx(0.984)


@pytest.mark.parametrize("packet_ms", [1000, 80])
def test_wall_clock_drain_cannot_complete_discarded_clip_tail(packet_ms):
    from vllm_omni.benchmarks.duplex_session_metrics import collect_unit_metrics, duplex_stream_metrics

    collector = EventCollector()
    for offset in range(0, 2500, packet_ms):
        collector.note_client_append({"event_id": str(offset), "sent_at_s": offset / 1000})
    collector.commit_sent_at_s = 2.5
    # The silent 0.5 s tail was discarded. Only the drain advances audio time to 3 s.
    for index in range(6):
        collector.note_client_append({"event_id": f"drain-{index}", "sent_at_s": 2.5 + index})
    for end_us, at in [(1_000_000, 1.0), (2_000_000, 2.0), (3_000_000, 2.6)]:
        collector.add(
            {"type": "input_audio_buffer.unit_done", "audio_end_us": end_us, "decision": "listen"}, received_at_s=at
        )
    row = collect_unit_metrics(
        collector, expected=3, period_ms=1000, packet_ms=packet_ms, clip_end_us=2_500_000, success=True
    )
    assert row["units_completed"] == 2
    assert "unit_timing_errors" not in row
    assert duplex_stream_metrics([row])["unit_miss_rate"] == 1 / 3


def test_wall_clock_bad_receipt_cannot_be_replaced_by_duplicate_or_drain():
    from vllm_omni.benchmarks.duplex_session_metrics import collect_unit_metrics, duplex_stream_metrics

    collector = EventCollector()
    collector.note_client_append({"event_id": "a", "sent_at_s": 1.0})
    for end_us, at in [(1_000_000, 0.5), (1_000_000, 1.5), (2_000_000, 2.5)]:
        collector.add(
            {"type": "input_audio_buffer.unit_done", "audio_end_us": end_us, "decision": "listen"}, received_at_s=at
        )
    row = collect_unit_metrics(
        collector, expected=1, period_ms=1000, packet_ms=1000, clip_end_us=1_000_000, success=True
    )
    assert row["units_missed"] == 1
    assert duplex_stream_metrics([row])["unit_timing_errors"] == 1
