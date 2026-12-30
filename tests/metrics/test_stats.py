# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import pytest

from vllm_omni.metrics import OrchestratorAggregator
from vllm_omni.metrics.stats import RequestE2EStats, StageRequestStats, StageStats

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _get_request_entry(table: list[dict], request_id: str) -> dict:
    for entry in table:
        if entry.get("request_id") == request_id:
            return entry
    raise AssertionError(f"request_id={request_id} not found")


def test_orchestrator_aggregator_builds_summary() -> None:
    agg = OrchestratorAggregator(num_stages=2, log_stats=True, wall_start_ts=0.0, final_stage_id_for_e2e=1)
    agg.stage_first_ts[0] = 0.0
    agg.stage_last_ts[0] = 0.03
    agg.stage_first_ts[1] = 0.05
    agg.stage_last_ts[1] = 0.07

    agg.on_forward(0, 1, "r1", size_bytes=1024, tx_ms=5.0, used_shm=False)

    agg.on_stage_metrics(
        0,
        "r1",
        StageRequestStats(
            batch_id=1,
            batch_size=1,
            num_tokens_in=3,
            num_tokens_out=3,
            stage_gen_time_ms=30.0,
            rx_transfer_bytes=0,
            rx_decode_time_ms=0.0,
            rx_in_flight_time_ms=0.0,
            stage_stats=StageStats(),
        ),
    )
    agg.on_stage_metrics(
        1,
        "r1",
        StageRequestStats(
            batch_id=1,
            batch_size=1,
            num_tokens_in=0,
            num_tokens_out=4,
            stage_gen_time_ms=20.0,
            rx_transfer_bytes=1024,
            rx_decode_time_ms=5.0,
            rx_in_flight_time_ms=2.0,
            stage_stats=StageStats(),
        ),
    )
    agg.on_finalize_request(1, "r1", req_start_ts=0.0)

    summary = agg.build_and_log_summary()
    overall = summary["overall_summary"]
    assert overall["e2e_requests"] == 1

    stage_entry = _get_request_entry(summary["stage_table"], "r1")
    stage_ids = [row["stage_id"] for row in stage_entry["stages"]]
    assert stage_ids == [0, 1]

    transfer_entry = _get_request_entry(summary["trans_table"], "r1")
    assert transfer_entry["transfers"][0]["edge"] == "0->1"
    assert transfer_entry["transfers"][0]["size_kbytes"] == 1.0

    e2e_entry = _get_request_entry(summary["e2e_table"], "r1")
    assert e2e_entry["e2e_total_tokens"] == 10


def test_build_and_log_summary_e2e_only() -> None:
    agg = OrchestratorAggregator(num_stages=1, log_stats=True, wall_start_ts=0.0, final_stage_id_for_e2e=0)
    agg.e2e_events.append(
        RequestE2EStats(
            request_id="r",
            e2e_total_ms=10.0,
            e2e_total_tokens=5,
            transfers_total_time_ms=0.0,
            transfers_total_bytes=0,
        )
    )

    summary = agg.build_and_log_summary()
    e2e_entry = _get_request_entry(summary["e2e_table"], "r")
    assert e2e_entry["e2e_total_tokens"] == 5
    stage_entry = _get_request_entry(summary["stage_table"], "r")
    assert stage_entry["stages"] == []


def test_aggregator_counts_prompt_tokens_from_bypassed_entry_stage() -> None:
    agg = OrchestratorAggregator(num_stages=2, log_stats=True, wall_start_ts=0.0, final_stage_id_for_e2e=1)
    agg.stage_first_ts[1] = 0.0
    agg.stage_last_ts[1] = 0.02
    agg.on_stage_metrics(
        1,
        "r-bypass",
        StageRequestStats(
            batch_id=1,
            batch_size=1,
            num_tokens_in=30,
            num_tokens_out=16,
            stage_gen_time_ms=20.0,
            rx_transfer_bytes=0,
            rx_decode_time_ms=0.0,
            rx_in_flight_time_ms=0.0,
            stage_stats=StageStats(),
        ),
    )
    agg.on_finalize_request(1, "r-bypass", req_start_ts=0.0)

    assert agg.stage_total_tokens[0] == 0
    assert agg.stage_total_tokens[1] == 46
    summary = agg.build_and_log_summary()
    assert _get_request_entry(summary["e2e_table"], "r-bypass")["e2e_total_tokens"] == 46


@pytest.mark.parametrize("entry_stage_id", [0, 1], ids=["stage0-entry", "stage1-entry"])
def test_aggregator_counts_entry_stage_prompt_tokens_once_across_two_stages(entry_stage_id: int) -> None:
    downstream_stage_id = entry_stage_id + 1
    agg = OrchestratorAggregator(
        num_stages=downstream_stage_id + 1,
        log_stats=True,
        wall_start_ts=0.0,
        final_stage_id_for_e2e=downstream_stage_id,
    )
    for stage_id, num_tokens_in, num_tokens_out in (
        (entry_stage_id, 30, 16),
        (downstream_stage_id, 0, 4),
    ):
        agg.on_stage_metrics(
            stage_id,
            "r-two-stage",
            StageRequestStats(
                batch_id=1,
                batch_size=1,
                num_tokens_in=num_tokens_in,
                num_tokens_out=num_tokens_out,
                stage_gen_time_ms=20.0,
                rx_transfer_bytes=0,
                rx_decode_time_ms=0.0,
                rx_in_flight_time_ms=0.0,
                stage_stats=StageStats(),
                stage_id=stage_id,
            ),
        )
    agg.on_finalize_request(downstream_stage_id, "r-two-stage", req_start_ts=0.0)

    summary = agg.build_and_log_summary()
    stage_rows = _get_request_entry(summary["stage_table"], "r-two-stage")["stages"]
    assert [row["num_tokens_in"] for row in stage_rows] == [30, 0]
    assert agg.stage_total_tokens[entry_stage_id] == 46
    assert agg.stage_total_tokens[downstream_stage_id] == 4
    assert summary["overall_summary"]["e2e_total_tokens"] == 50
    assert _get_request_entry(summary["e2e_table"], "r-two-stage")["e2e_total_tokens"] == 50


def test_build_and_log_summary_multiple_requests() -> None:
    agg = OrchestratorAggregator(
        num_stages=2, log_stats=True, wall_start_ts=0.0, final_stage_id_for_e2e={"r1": 1, "r2": 0}
    )

    # Request r1 goes through both stages
    agg.on_stage_metrics(
        0,
        "r1",
        StageRequestStats(
            batch_id=1,
            batch_size=1,
            num_tokens_in=2,
            num_tokens_out=4,
            stage_gen_time_ms=10.0,
            rx_transfer_bytes=0,
            rx_decode_time_ms=0.0,
            rx_in_flight_time_ms=0.0,
            stage_stats=StageStats(),
        ),
    )
    agg.on_stage_metrics(
        1,
        "r1",
        StageRequestStats(
            batch_id=1,
            batch_size=1,
            num_tokens_in=4,
            num_tokens_out=5,
            stage_gen_time_ms=8.0,
            rx_transfer_bytes=0,
            rx_decode_time_ms=0.0,
            rx_in_flight_time_ms=0.0,
            stage_stats=StageStats(),
        ),
    )
    agg.on_finalize_request(1, "r1", req_start_ts=0.0)

    # Request r2 only goes through stage 0
    agg.on_stage_metrics(
        0,
        "r2",
        StageRequestStats(
            batch_id=2,
            batch_size=1,
            num_tokens_in=1,
            num_tokens_out=2,
            stage_gen_time_ms=12.0,
            rx_transfer_bytes=0,
            rx_decode_time_ms=0.0,
            rx_in_flight_time_ms=0.0,
            stage_stats=StageStats(),
        ),
    )
    agg.on_finalize_request(0, "r2", req_start_ts=0.0)

    summary = agg.build_and_log_summary()
    assert len(summary["stage_table"]) == 2
    assert {entry["request_id"] for entry in summary["e2e_table"]} == {"r1", "r2"}
    # Check that r1 has two stages and r2 has one
    r1_stage_entry = next(e for e in summary["stage_table"] if e["request_id"] == "r1")
    r2_stage_entry = next(e for e in summary["stage_table"] if e["request_id"] == "r2")
    assert len(r1_stage_entry["stages"]) == 2
    assert len(r2_stage_entry["stages"]) == 1


def test_log_timing_summary_skips_tables_unless_debug(monkeypatch) -> None:
    from vllm_omni.metrics import stats

    agg = OrchestratorAggregator(num_stages=1, log_stats=True, wall_start_ts=0.0, final_stage_id_for_e2e=0)
    agg.stage_first_ts[0] = 0.0
    agg.stage_last_ts[0] = 0.02
    agg.on_stage_metrics(
        0,
        "r1",
        StageRequestStats(
            batch_id=1,
            batch_size=1,
            num_tokens_in=3,
            num_tokens_out=3,
            stage_gen_time_ms=20.0,
            rx_transfer_bytes=0,
            rx_decode_time_ms=0.0,
            rx_in_flight_time_ms=0.0,
            stage_stats=StageStats(),
        ),
    )
    agg.on_finalize_request(0, "r1", req_start_ts=0.0)
    tables, lines = [], []

    def record_table(*args, **kwargs):
        tables.append(args)
        return ""

    monkeypatch.setattr(stats, "_format_table", record_table)
    monkeypatch.setattr(stats.logger, "info", lambda msg, *args: lines.append(msg % args))
    monkeypatch.setattr(stats.logger, "isEnabledFor", lambda level: False)
    agg.log_timing_summary()
    assert not tables
    assert len(lines) == 1 and lines[0].startswith("[OmniTiming] req=r1 total=")


_PHASE_FIELDS = ("vllm_queued_ms", "vllm_prefill_ms", "vllm_decode_ms", "vllm_num_preemptions")


def _phase_split_summary(**phase_split) -> dict:
    agg = OrchestratorAggregator(num_stages=2, log_stats=True, wall_start_ts=0.0, final_stage_id_for_e2e=1)
    for stage_id, split in ((0, phase_split), (1, {})):  # stage 1 stands in for a diffusion stage
        agg.on_stage_metrics(
            stage_id,
            "r1",
            StageRequestStats(
                batch_id=1,
                batch_size=1,
                num_tokens_in=0,
                num_tokens_out=4,
                stage_gen_time_ms=20.0,
                rx_transfer_bytes=0,
                rx_decode_time_ms=0.0,
                rx_in_flight_time_ms=0.0,
                stage_stats=StageStats(),
                **split,
            ),
        )
    agg.on_finalize_request(1, "r1", req_start_ts=0.0)
    return agg.build_and_log_summary()


def _logged_stage_table_rows(monkeypatch, **phase_split) -> dict[str, list[str]]:
    from vllm_omni.metrics import stats

    tables: list[str] = []
    monkeypatch.setattr(stats.logger, "isEnabledFor", lambda level: True)
    monkeypatch.setattr(stats.logger, "debug", lambda msg, *args: tables.append(msg % args))
    monkeypatch.setattr(stats.logger, "info", lambda *args, **kwargs: None)
    _phase_split_summary(**phase_split)
    table = next(table for table in tables if "[StageRequestStats [request_id=r1]]" in table)
    rows = {}
    for line in table.splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        rows[cells[0]] = cells[1:]
    return rows


def test_stage_table_summary_keeps_measured_zero_apart_from_missing_phase_split() -> None:
    summary = _phase_split_summary(vllm_queued_ms=3.0, vllm_prefill_ms=40.0, vllm_decode_ms=0.0, vllm_num_preemptions=0)

    ar_row, diffusion_row = _get_request_entry(summary["stage_table"], "r1")["stages"]
    assert {field: ar_row[field] for field in _PHASE_FIELDS} == {
        "vllm_queued_ms": 3.0,
        "vllm_prefill_ms": 40.0,
        "vllm_decode_ms": 0.0,
        "vllm_num_preemptions": 0,
    }
    assert all(diffusion_row[field] is None for field in _PHASE_FIELDS)


def test_logged_stage_table_renders_phase_split_rows(monkeypatch) -> None:
    rows = _logged_stage_table_rows(
        monkeypatch, vllm_queued_ms=3.0, vllm_prefill_ms=40.0, vllm_decode_ms=900.0, vllm_num_preemptions=2
    )

    assert {field: rows[field] for field in _PHASE_FIELDS} == {
        "vllm_queued_ms": ["3.000", "None"],
        "vllm_prefill_ms": ["40.000", "None"],
        "vllm_decode_ms": ["900.000", "None"],
        "vllm_num_preemptions": ["2", "None"],
    }


def test_logged_stage_table_has_no_phase_split_rows_when_unobserved(monkeypatch) -> None:
    rows = _logged_stage_table_rows(monkeypatch)

    assert "stage_gen_time_ms" in rows
    assert not set(_PHASE_FIELDS) & set(rows)


def test_stage_snapshot_merges_bounded_queue_and_engine_diagnostics() -> None:
    agg = OrchestratorAggregator(num_stages=3, log_stats=True, wall_start_ts=0.0, final_stage_id_for_e2e=2)
    common = {
        "batch_id": 1,
        "batch_size": 1,
        "num_tokens_in": 0,
        "num_tokens_out": 4,
        "stage_stats": StageStats(),
    }
    agg.on_stage_metrics(
        2,
        "r1",
        StageRequestStats(
            **common,
            stage_gen_time_ms=10.0,
            rx_transfer_bytes=100,
            rx_decode_time_ms=1.0,
            rx_in_flight_time_ms=2.0,
            scheduler_queue_wait_ms=5.0,
            vllm_queued_ms=2.0,
            vllm_prefill_ms=3.0,
            vllm_decode_ms=4.0,
            vllm_num_preemptions=1,
            orchestrator_dispatch_wait_ms=6.0,
            orchestrator_dispatch_wait_max_ms=6.0,
            orchestrator_dispatch_batches=1,
            pipeline_timings={"queue_wait_ms": 1.0},
            orchestrator_snapshot={"dispatch_queue_high_water": 3},
        ),
    )
    agg.on_stage_metrics(
        2,
        "r1",
        StageRequestStats(
            **common,
            stage_gen_time_ms=20.0,
            rx_transfer_bytes=200,
            rx_decode_time_ms=3.0,
            rx_in_flight_time_ms=4.0,
            scheduler_queue_wait_ms=7.0,
            vllm_decode_ms=8.0,
            orchestrator_dispatch_wait_ms=10.0,
            orchestrator_dispatch_wait_max_ms=8.0,
            orchestrator_dispatch_batches=2,
            pipeline_timings={"queue_wait_ms": 9.0},
            orchestrator_snapshot={"dispatch_queue_high_water": 9},
        ),
    )

    stage = agg._build_stage_metrics_snapshot("r1")["2"]
    assert stage["stage_gen_time_ms"] == pytest.approx(30.0)
    assert stage["rx_transfer_bytes"] == 300
    assert stage["rx_decode_time_ms"] == pytest.approx(4.0)
    assert stage["rx_in_flight_time_ms"] == pytest.approx(6.0)
    assert stage["scheduler_queue_wait_ms"] == pytest.approx(12.0)
    assert stage["vllm_queued_ms"] == pytest.approx(2.0)
    assert stage["vllm_prefill_ms"] == pytest.approx(3.0)
    assert stage["vllm_decode_ms"] == pytest.approx(12.0)
    assert stage["vllm_num_preemptions"] == 1
    assert stage["orchestrator_dispatch_wait_ms"] == pytest.approx(16.0)
    assert stage["orchestrator_dispatch_wait_max_ms"] == pytest.approx(8.0)
    assert stage["orchestrator_dispatch_batches"] == 3
    assert stage["pipeline_timings"] == {"queue_wait_ms": 9.0}
    assert stage["orchestrator_snapshot"] == {"dispatch_queue_high_water": 9}
