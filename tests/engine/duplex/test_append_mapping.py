# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Clock-to-ledger joins at the data-plane success boundary."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from vllm_omni.engine.duplex.config import DuplexCapabilities, DuplexSessionConfig
from vllm_omni.engine.duplex.contracts import DuplexAppendPlan, DuplexStageSubmissionResult
from vllm_omni.engine.duplex.session.engine_session import DuplexEngineSession
from vllm_omni.engine.duplex.session.model_channel import AppendMapping, ModelChannel
from vllm_omni.engine.duplex.session.perf_ledger import SessionPerfLedger

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _channel(session_id="s"):
    ctx = MagicMock(history_calibration=None)
    session = ctx.session = DuplexEngineSession(
        session_id=session_id,
        config=DuplexSessionConfig(model="test", modalities=["text"]),
        capabilities=DuplexCapabilities(supports_core_resumable_request=True, supports_input_append=True),
    )
    session.barge_in()
    session.perf = SessionPerfLedger(stages=[(0, "thinker")], opened_at_ns=0)
    session.reserve_stage_request(0, "req", fence=session.fence)
    ctx.manager.stage_request_id.return_value = "req"
    ctx.manager.ensure_stage_request.return_value.request_id = "req"
    ctx.plugin.interruption_payload.return_value = None
    ctx.plugin.input_stage_id.return_value = 0
    ctx.plugin.context_view_policy.return_value = None
    ctx.plugin.uses_history_context = False
    ctx.plugin.prepare_append_plan = AsyncMock(return_value=DuplexAppendPlan(prompt={}))
    ctx.plugin.runtime_patch_for_submitted_prompt.return_value = None
    ctx.stage_port.submit = AsyncMock(return_value=DuplexStageSubmissionResult("req", 0, 0))
    ctx.stage_port.cleanup = AsyncMock()
    channel = ModelChannel(
        ctx,
        MagicMock(),
        close_from_runtime=AsyncMock(),
        schedule_silence_continuation=AsyncMock(),
        abort_request=AsyncMock(),
    )
    return channel, ctx


async def _append(channel, seq):
    return await channel._append_via_data_plane(
        {}, final=False, operation_id="test", expected_epoch=None, input_audio_part=None, clock_unit_seq=seq
    )


@pytest.mark.asyncio
async def test_only_successful_retry_links_to_raw_stage_work():
    channel, ctx = _channel()
    rows: list[AppendMapping] = []
    channel.on_append_mapping = rows.append
    ctx.stage_port.submit.side_effect = RuntimeError("stage down")
    for seq in (1, 2):
        with pytest.raises(RuntimeError, match="stage down"):
            await _append(channel, seq)
    ctx.stage_port.submit.side_effect = None
    await _append(channel, 3)
    assert rows == [AppendMapping("s", 1, 3, 1, (1, -2))]
    ledger = ctx.session.perf
    ledger.record_stage_work([(0, 1, 1, 10, 1), (0, 1, -1, 20, 2), (0, 1, -2, 30, 3)])
    (chunk,) = ledger.snapshot()["turns"][0]["chunks"]
    assert chunk["seq"] == 1
    assert chunk["stage_work"] == [{"stage_id": 0, "spans": [[30, 3]]}]


@pytest.mark.asyncio
async def test_no_mapping_after_compensation_or_cancellation():
    channel, ctx = _channel()
    rows: list[AppendMapping] = []
    channel.on_append_mapping = rows.append
    ctx.plugin.commit_append_plan.side_effect = RuntimeError("plugin failed")
    with pytest.raises(RuntimeError, match="plugin failed"):
        await _append(channel, 4)
    assert ctx.session.input_seq == 1
    ctx.stage_port.submit.side_effect = asyncio.CancelledError()
    with pytest.raises(asyncio.CancelledError):
        await _append(channel, 5)
    assert not rows
    assert not ctx.session.perf.snapshot()["turns"]


@pytest.mark.asyncio
async def test_optional_mapping_is_session_local_and_observer_errors_are_isolated():
    a, ctx = _channel("a")
    b, _ = _channel("b")
    ctx.session.perf = None
    rows: list[AppendMapping] = []
    a.on_append_mapping = rows.append
    await asyncio.gather(_append(a, 7), _append(b, 7))
    await _append(a, None)
    assert rows == [AppendMapping("a", 1, 7, 1, None)]
    assert b.on_append_mapping is None
    b.on_append_mapping = MagicMock(side_effect=RuntimeError("sink full"))
    assert (await _append(b, 8))["ok"]
    b.on_append_mapping.assert_called_once()
    assert b.dropped_append_mappings == 1
    assert a.dropped_append_mappings == 0


@pytest.mark.asyncio
async def test_same_chunk_seq_after_barge_in_is_scoped_to_the_new_epoch():
    channel, ctx = _channel()
    rows: list[AppendMapping] = []
    channel.on_append_mapping = rows.append
    await _append(channel, 1)
    session = ctx.session
    session.release_all_requests()
    session.barge_in()
    session.reserve_stage_request(0, "req", fence=session.fence)
    await _append(channel, 2)
    assert rows == [AppendMapping("s", 1, 1, 1, (1, 1)), AppendMapping("s", 2, 2, 1, (2, 1))]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("units", "collect_stats", "fail_second"), [(2, True, False), (3, True, False), (3, False, False), (3, True, True)]
)
async def test_split_commit_maps_each_clock_unit(units: int, collect_stats: bool, fail_second: bool) -> None:
    from vllm_omni.engine.duplex.session.input_clock import DECISION_CANCELLED
    from vllm_omni.engine.duplex.session.runner import DuplexSessionRunner

    _, ctx = _channel()
    ctx.session.config.extra_body["unit_receipts"] = True
    if not collect_stats:
        ctx.session.perf = None
    ctx.manager.runtime_config.max_tool_calls_per_session = 100
    ctx.plugin.input_audio_channels = 1
    ctx.plugin.supports_auxiliary_requests = False
    ctx.plugin.buffers_native_tool_input.return_value = False
    ctx.plugin.history_calibrator.return_value = None
    ctx.plugin.split_transcription_input.side_effect = lambda p: (p, None)
    runner = DuplexSessionRunner(
        session=ctx.session, plugin=ctx.plugin, stage_port=ctx.stage_port, manager=ctx.manager, model_config=None
    )
    rows: list[AppendMapping] = []
    runner.model.on_append_mapping = rows.append
    clock = runner._unit_tracker
    assert clock is not None
    cancelled = clock.new_unit(input_us=0, epoch=ctx.session.epoch)
    clock.settle_unit(cancelled, DECISION_CANCELLED)
    if fail_second:
        ctx.stage_port.submit.side_effect = [ctx.stage_port.submit.return_value, RuntimeError("rejected prefix")]
    prefix = {"format": "pcm16", "sample_rate_hz": 16000, "audio": bytes(32000)}
    terminal = {**prefix, "audio": bytes(8000), "final": True}
    ctx.plugin.split_committed_audio.return_value = ([prefix.copy() for _ in range(units - 1)], terminal)
    try:
        task = await runner._start_append({**terminal, "audio": bytes(32000 * (units - 1) + 8000)}, final=True)
        assert (await task) is not fail_second
        assert ctx.stage_port.submit.await_count == (2 if fail_second else units)
        successful = 1 if fail_second else units
        assert rows == [
            AppendMapping("s", 1, i + 1, i, (1, i) if collect_stats else None) for i in range(1, successful + 1)
        ]
    finally:
        if runner._input_clock_timer:
            runner._input_clock_timer.cancel()
