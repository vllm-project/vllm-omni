# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import pytest

from vllm_omni.benchmarks.duplex_session_metrics import (
    apply_session_stats_to_request_metrics,
    build_duplex_metrics_report,
    collect_duplex_session_metrics,
    duplex_response_latency_metrics,
    print_duplex_response_latency_metrics,
    session_stats_speak_open_ttfp_ms,
    session_stats_turn_metrics,
    union_ns,
)
from vllm_omni.clients.duplex import EventCollector
from vllm_omni.engine.duplex.session.perf_ledger import SessionPerfLedger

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


def _speaking_turn(**overrides):
    turn = {
        "epoch": 0,
        "turn_id": 0,
        "status": "done",
        "final": True,
        "response_ids": ["r1"],
        "chunks": [
            _stats_chunk(1, 0, 150, {0: [(10, 140)]}),
            _stats_chunk(2, 1000, 1150, {0: [(1010, 140)]}),
            _stats_chunk(3, 2000, 3900, {0: [(2010, 1500)], 1: [(3510, 300)], 2: [(3810, 90)]}),
            _stats_chunk(4, 3000, 4250, {0: [(3910, 100)], 1: [(4010, 200)], 2: [(4210, 40)]}),
            _stats_chunk(5, 4000, 4400, {0: [(4250, 50)], 1: [(4300, 60)], 2: [(4360, 40)]}),
        ],
        "audio": [
            {"response_id": "r1", "emitted_ns": 4300 * _MS, "duration_ms": 1000.0},
            {"response_id": "r1", "emitted_ns": 4400 * _MS, "duration_ms": 1000.0},
        ],
    }
    turn.update(overrides)
    return turn


def test_stats_ttfp_starts_at_the_speak_open_chunk_where_the_append_origin_wraps(capsys) -> None:
    collector = EventCollector()
    collector.add({"type": "response.created", "response": {"id": "r1"}}, received_at_s=14.25)
    collector.add(
        _server_timed(
            {"type": "response.output_audio.delta", "response_id": "r1", "delta": "AAAA"}, ttft_ms=250.0, ttfp_ms=300.0
        ),
        received_at_s=14.3,
    )
    collector.add({"type": "response.done", "response": {"id": "r1"}}, received_at_s=15.0)
    stats = {"stages": [{"stage_id": 0}, {"stage_id": 1}, {"stage_id": 2}], "turns": [_speaking_turn()]}

    bundle = collect_duplex_session_metrics(collector, stream_start=10.0, session_id="s", session_stats=stats)

    (metric,) = bundle.request_metrics
    assert metric["ttfp_ms"] == 300.0
    assert metric["stats_ttfp_ms"] == 2300.0
    assert bundle.session_metrics["stats_ttfp_ms"]["mean"] == 2300.0
    report = build_duplex_metrics_report(
        request_metrics=bundle.request_metrics,
        session_metrics=[bundle.session_metrics],
    )
    assert report["mean_duplex_response_ttfp_ms"] == 300.0
    assert report["mean_duplex_stats_ttfp_ms"] == 2300.0
    assert report["num_duplex_stats_ttfp_ms_samples"] == 1
    print_duplex_response_latency_metrics(duplex_response_latency_metrics(bundle.request_metrics))
    lines = [" ".join(line.split()) for line in capsys.readouterr().out.splitlines()]
    assert "Mean stats speak-open TTFP (ms): 2300.00" in lines


def test_stats_ttfp_follows_the_last_stage_of_the_snapshot() -> None:
    turns = [_speaking_turn()]
    assert session_stats_speak_open_ttfp_ms(turns, "r1", audio_stage_id=2) == 2300.0
    assert session_stats_speak_open_ttfp_ms(turns, "r1", audio_stage_id=0) == 4300.0
    assert session_stats_speak_open_ttfp_ms(turns, "r1", audio_stage_id=None) is None


@pytest.mark.parametrize(
    "overrides",
    [
        {"final": False},
        {"status": "cancelled", "final": False},
        {"response_ids": ["r0", "r1"]},
        {"audio": []},
        {"audio": [{"response_id": "r2", "emitted_ns": 4300 * _MS, "duration_ms": 1000.0}]},
        {"audio": [{"response_id": "r1", "emitted_ns": 1500 * _MS, "duration_ms": 1000.0}]},
        {"chunks": [_stats_chunk(1, 0, 150, {0: [(10, 140)]}), _stats_chunk(2, 1000, 1150, {0: [(1010, 140)]})]},
    ],
)
def test_stats_ttfp_is_withheld_without_one_final_speaking_response(overrides) -> None:
    assert session_stats_speak_open_ttfp_ms([_speaking_turn(**overrides)], "r1", audio_stage_id=2) is None


def test_stats_ttfp_is_withheld_when_a_response_is_listed_in_two_turns() -> None:
    later = _speaking_turn(turn_id=1, chunks=[], audio=[])
    assert session_stats_speak_open_ttfp_ms([_speaking_turn(), later], "r1", audio_stage_id=2) is None


def test_stats_ttfp_finds_a_speak_open_chunk_that_the_ledger_put_in_the_previous_turn() -> None:
    first = {
        "epoch": 0,
        "turn_id": 0,
        "status": "done",
        "final": True,
        "response_ids": ["r0"],
        "chunks": [
            _stats_chunk(1, 0, 150, {0: [(10, 140)]}),
            _stats_chunk(2, 1000, 1550, {0: [(1010, 200)], 1: [(1220, 200)], 2: [(1500, 50)]}),
            _stats_chunk(12, 11000, 18020, {0: [(17050, 700)], 1: [(17760, 180)], 2: [(17960, 60)]}),
        ],
        "audio": [{"response_id": "r0", "emitted_ns": 1600 * _MS, "duration_ms": 1000.0}],
    }
    second = {
        "epoch": 0,
        "turn_id": 1,
        "status": "done",
        "final": True,
        "response_ids": ["r1"],
        "chunks": [
            _stats_chunk(13, 12000, 18520, {0: [(17710, 500)], 1: [(18130, 160)], 2: [(18490, 30)]}),
            _stats_chunk(18, 17000, 19200, {0: [(19050, 150)]}),
        ],
        "audio": [
            {"response_id": "r1", "emitted_ns": 18030 * _MS, "duration_ms": 360.0},
            {"response_id": "r1", "emitted_ns": 18520 * _MS, "duration_ms": 1000.0},
        ],
    }
    rows: list[dict[str, object]] = [{"response_id": "r0"}, {"response_id": "r1"}]

    apply_session_stats_to_request_metrics(
        rows, {"stages": [{"stage_id": 0}, {"stage_id": 1}, {"stage_id": 2}], "turns": [first, second]}
    )

    assert [row["stats_ttfp_ms"] for row in rows] == [600.0, 7030.0]


@pytest.mark.parametrize("stage_ids", [[0], [0, 2]], ids=["single_stage", "vocoder_on_every_chunk"])
def test_stats_ttfp_is_withheld_when_the_last_stage_works_on_every_chunk(stage_ids) -> None:
    """Without a chunk that leaves the last stage idle, its work does not say where the reply opens."""
    chunks = [
        _stats_chunk(seq, seq * 1000, seq * 1000 + 90, {sid: [(seq * 1000 + 10 + sid, 20)] for sid in stage_ids})
        for seq in range(5)
    ]
    rows: list[dict[str, object]] = [{"response_id": "r1"}]
    stats = {"stages": [{"stage_id": sid} for sid in stage_ids], "turns": [_speaking_turn(chunks=chunks)]}
    apply_session_stats_to_request_metrics(rows, stats)
    assert rows[0]["busy_rtf"] is not None
    assert rows[0]["stats_ttfp_ms"] is None


def test_stats_ttfp_is_absent_without_the_snapshot_stages() -> None:
    rows: list[dict[str, object]] = [{"response_id": "r1"}]
    apply_session_stats_to_request_metrics(rows, {"turns": [_speaking_turn()]})
    assert rows[0]["stats_ttfp_ms"] is None
    assert "mean_duplex_stats_ttfp_ms" not in duplex_response_latency_metrics(rows)


@pytest.mark.parametrize("late", [False, True], ids=["before_final", "after_final"])
def test_stats_ttfp_with_the_speak_open_span_reaching_a_finalized_previous_turn(late) -> None:
    """Backlog through the real ledger: chunk 2 joins turn 0, and its Code2Wav work opens r1.

    If that span arrives after turn 0 became final, the ledger drops it into ``late_spans`` and the
    next chunk with Code2Wav work (chunk 3) would read 1000 ms short, so r1 is withheld instead.
    """
    now = [0]

    def at(ms):
        now[0] = ms * _MS

    ledger = SessionPerfLedger(stages=[(0, "llm"), (1, "tts"), (2, "code2wav")], opened_at_ns=0, clock=lambda: now[0])
    ledger.bind_response(epoch=0, turn_id=0, response_id="r0")
    listening = ledger.open_chunk(epoch=0, seq=0, turn_id=0, turn_seq=0, submitted_ns=0)
    ledger.record_stage_work([(0, *listening, 1 * _MS, 5 * _MS)])
    c1 = ledger.open_chunk(epoch=0, seq=1, turn_id=0, turn_seq=1, submitted_ns=0)
    ledger.record_stage_work(
        [(0, *c1, 10 * _MS, 100 * _MS), (1, *c1, 120 * _MS, 100 * _MS), (2, *c1, 230 * _MS, 40 * _MS)]
    )
    at(280)
    ledger.mark_handled([listening, c1])
    at(300)
    ledger.record_audio(response_id="r0", duration_ms=1000.0)
    c2 = ledger.open_chunk(epoch=0, seq=2, turn_id=0, turn_seq=2, submitted_ns=1000 * _MS)
    ledger.record_stage_work([(0, *c2, 1010 * _MS, 100 * _MS)])
    at(1110)
    ledger.mark_handled([c2])
    r1_open = [(1, *c2, 1300 * _MS, 150 * _MS), (2, *c2, 1500 * _MS, 50 * _MS)]
    if not late:
        ledger.record_stage_work(r1_open)
    ledger.close_turns(epoch=0, up_to_turn_id=0)
    ledger.end_response("r0")
    if late:
        ledger.record_stage_work(r1_open)
    ledger.bind_response(epoch=0, turn_id=1, response_id="r1")
    c3 = ledger.open_chunk(epoch=0, seq=3, turn_id=1, turn_seq=0, submitted_ns=2000 * _MS)
    ledger.record_stage_work(
        [(0, *c3, 2010 * _MS, 100 * _MS), (1, *c3, 2120 * _MS, 150 * _MS), (2, *c3, 2300 * _MS, 50 * _MS)]
    )
    at(2360)
    ledger.mark_handled([c3])
    at(2400)
    ledger.record_audio(response_id="r1", duration_ms=1000.0)
    ledger.close_turns(epoch=0, up_to_turn_id=1)
    ledger.end_response("r1")
    stats = ledger.snapshot()
    assert [(t["final"], t["late_spans"]) for t in stats["turns"]] == [(True, 2 if late else 0), (True, 0)]

    rows: list[dict[str, object]] = [
        {"response_id": "r0", "ttfp_ms": 300.0},
        {"response_id": "r1", "ttfp_ms": 400.0},
    ]
    apply_session_stats_to_request_metrics(rows, stats)

    assert [row["stats_ttfp_ms"] for row in rows] == [300.0, None if late else 1400.0]
    report = build_duplex_metrics_report(request_metrics=rows, session_metrics=[])
    assert report["num_duplex_response_ttfp_ms_samples"] == 2
    assert report["num_duplex_stats_ttfp_ms_samples"] == (1 if late else 2)
    assert report["mean_duplex_stats_ttfp_ms"] == (300.0 if late else 850.0)


@pytest.mark.parametrize("turns_behind", [1, 2])
def test_stats_ttfp_is_withheld_when_the_ledger_evicted_the_speak_open_chunk(turns_behind) -> None:
    """Under backlog turn 0 holds the chunks that open the next ``turns_behind`` responses.

    Chunk k opens r_k, and the first chunk of turn 1 starts its Code2Wav work just before the last of
    those speaks. Once the last turn evicts turn 0, that one would read one unit short. The last
    response is opened by its own turn's chunk, after a kept chunk that worked for earlier audio.
    """
    now = [0]
    last = turns_behind + 1
    ledger = SessionPerfLedger(
        stages=[(0, "llm"), (2, "code2wav")], opened_at_ns=0, max_turns=last, clock=lambda: now[0]
    )
    chunks: list[tuple[int, int]] = []

    def append(turn_id, turn_seq):
        seq = len(chunks)
        submitted_ns = seq * 1000 * _MS
        chunk = ledger.open_chunk(epoch=0, seq=seq, turn_id=turn_id, turn_seq=turn_seq, submitted_ns=submitted_ns)
        ledger.record_stage_work([(0, *chunk, (4000 + seq) * _MS, 1 * _MS)])
        chunks.append(chunk)

    def vocode(chunk, at_ms):
        ledger.record_stage_work([(2, *chunk, at_ms * _MS, 30 * _MS)])

    def speak(turn_id):
        now[0] = (5100 + turn_id * 1000) * _MS
        ledger.record_audio(response_id=f"r{turn_id}", duration_ms=1000.0)

    for turn_seq in range(turns_behind + 1):
        append(0, turn_seq)
    for turn_id in range(turns_behind + 1):
        ledger.bind_response(epoch=0, turn_id=turn_id, response_id=f"r{turn_id}")
        if turn_id:
            append(turn_id, 0)
        vocode(chunks[turn_id], 5000 + turn_id * 1000)
        if turn_id == turns_behind:
            vocode(chunks[turns_behind + 1], 5060 + turn_id * 1000)
        speak(turn_id)
    ledger.mark_handled(chunks)
    ledger.close_turns(epoch=0, up_to_turn_id=turns_behind)
    for turn_id in range(turns_behind + 1):
        ledger.end_response(f"r{turn_id}")
    ledger.bind_response(epoch=0, turn_id=last, response_id=f"r{last}")
    append(last, 0)
    vocode(chunks[-1], 5000 + last * 1000)
    append(last, 1)
    speak(last)
    ledger.mark_handled(chunks[-2:])
    ledger.close_turns(epoch=0, up_to_turn_id=last)
    ledger.end_response(f"r{last}")
    stats = ledger.snapshot()
    assert ([turn["turn_id"] for turn in stats["turns"]], stats["dropped_turns"]) == (list(range(1, last + 1)), 1)
    assert [(turn["final"], turn["late_spans"]) for turn in stats["turns"]] == [(True, 0)] * last

    rows: list[dict[str, object]] = [{"response_id": f"r{turn_id}"} for turn_id in range(1, last + 1)]
    apply_session_stats_to_request_metrics(rows, stats)

    assert [row["stats_ttfp_ms"] for row in rows] == [None] * turns_behind + [5100.0 - turns_behind * 1000]


def test_stats_ttfp_withholds_only_the_response_a_dropped_span_could_open() -> None:
    """Turn 0 ends with a listening chunk and has a late span: only r1 could have opened there.

    r2's speak-open work starts after r1's audio, and chunks are handled in order, so a chunk submitted
    before r1's Code2Wav work cannot open r2.
    """

    def spoken(turn_id, rid, chunks, audio_ms):
        return {
            "epoch": 0,
            "turn_id": turn_id,
            "status": "done",
            "final": True,
            "late_spans": 1,
            "response_ids": [rid],
            "chunks": chunks,
            "audio": [{"response_id": rid, "emitted_ns": ms * _MS, "duration_ms": 100.0} for ms in audio_ms],
        }

    turns = [
        spoken(
            0, "r0", [_stats_chunk(1, 0, 280, {2: [(230, 40)]}), _stats_chunk(2, 1000, 1100, {0: [(1010, 90)]})], [300]
        ),
        spoken(1, "r1", [_stats_chunk(3, 2000, 2350, {2: [(2300, 40)]})], [2400, 2500]),
        spoken(
            2,
            "r2",
            [_stats_chunk(4, 3000, 3100, {0: [(3010, 90)]}), _stats_chunk(5, 4000, 4350, {2: [(4300, 40)]})],
            [4400],
        ),
    ]
    rows: list[dict[str, object]] = [{"response_id": rid} for rid in ("r0", "r1", "r2")]
    apply_session_stats_to_request_metrics(rows, {"stages": [{"stage_id": 0}, {"stage_id": 2}], "turns": turns})
    assert [row["stats_ttfp_ms"] for row in rows] == [300.0, None, 400.0]


def test_stats_ttfp_is_withheld_when_the_candidate_also_worked_for_the_previous_audio() -> None:
    """r0's draining chunk 2 has Code2Wav work on both sides of r0's last audio: it is not r1's speak-open chunk."""
    first = {
        "epoch": 0,
        "turn_id": 0,
        "status": "done",
        "final": True,
        "response_ids": ["r0"],
        "chunks": [
            _stats_chunk(1, 0, 280, {2: [(230, 40)]}),
            _stats_chunk(2, 1000, 1600, {2: [(1230, 40), (1550, 40)]}),
        ],
        "audio": [
            {"response_id": "r0", "emitted_ns": 300 * _MS, "duration_ms": 100.0},
            {"response_id": "r0", "emitted_ns": 1300 * _MS, "duration_ms": 100.0},
        ],
    }
    second = {
        "epoch": 0,
        "turn_id": 1,
        "status": "done",
        "final": True,
        "response_ids": ["r1"],
        "chunks": [_stats_chunk(3, 2000, 2350, {2: [(2300, 40)]}), _stats_chunk(4, 3000, 3050, {0: [(3010, 40)]})],
        "audio": [{"response_id": "r1", "emitted_ns": 1600 * _MS, "duration_ms": 100.0}],
    }
    rows: list[dict[str, object]] = [{"response_id": "r0"}, {"response_id": "r1"}]
    apply_session_stats_to_request_metrics(
        rows, {"stages": [{"stage_id": 0}, {"stage_id": 2}], "turns": [first, second]}
    )
    assert [row["stats_ttfp_ms"] for row in rows] == [300.0, None]


def test_stats_ttfp_looks_only_at_the_response_epoch() -> None:
    """A barge-in starts epoch 1: the cancelled epoch-0 turn's audio and Code2Wav work are not r_new's."""
    cancelled = {
        "epoch": 0,
        "turn_id": 0,
        "status": "cancelled",
        "final": False,
        "response_ids": ["r_old"],
        "chunks": [_stats_chunk(1, 0, 280, {2: [(230, 40)]}), _stats_chunk(2, 1000, 1500, {2: [(1450, 40)]})],
        "audio": [{"response_id": "r_old", "emitted_ns": 400 * _MS, "duration_ms": 100.0}],
    }
    spoken = {
        "epoch": 1,
        "turn_id": 0,
        "status": "done",
        "final": True,
        "response_ids": ["r_new"],
        "chunks": [_stats_chunk(3, 3000, 3550, {2: [(3500, 40)]}), _stats_chunk(4, 4000, 4050, {0: [(4010, 40)]})],
        "audio": [{"response_id": "r_new", "emitted_ns": 3600 * _MS, "duration_ms": 100.0}],
    }
    rows: list[dict[str, object]] = [{"response_id": "r_old"}, {"response_id": "r_new"}]
    apply_session_stats_to_request_metrics(
        rows, {"stages": [{"stage_id": 0}, {"stage_id": 2}], "turns": [cancelled, spoken]}
    )
    assert [row["stats_ttfp_ms"] for row in rows] == [None, 600.0]


def test_stats_ttfp_keeps_a_previous_turn_whose_late_spans_follow_its_audio_work() -> None:
    """Every speaking turn usually reports a late span for its last step: that alone withholds nothing."""
    first = _speaking_turn(response_ids=["r0"], late_spans=1)
    first["audio"] = [{**piece, "response_id": "r0"} for piece in first["audio"]]
    second = {
        "epoch": 0,
        "turn_id": 1,
        "status": "done",
        "final": True,
        "late_spans": 1,
        "response_ids": ["r1"],
        "chunks": [
            _stats_chunk(6, 5000, 5150, {0: [(5010, 140)]}),
            _stats_chunk(7, 6000, 6500, {0: [(6010, 150)], 1: [(6170, 150)], 2: [(6330, 40)]}),
        ],
        "audio": [{"response_id": "r1", "emitted_ns": 6400 * _MS, "duration_ms": 1000.0}],
    }
    rows: list[dict[str, object]] = [{"response_id": "r0"}, {"response_id": "r1"}]
    apply_session_stats_to_request_metrics(
        rows, {"stages": [{"stage_id": 0}, {"stage_id": 1}, {"stage_id": 2}], "turns": [first, second]}
    )
    assert [row["stats_ttfp_ms"] for row in rows] == [2300.0, 400.0]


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
