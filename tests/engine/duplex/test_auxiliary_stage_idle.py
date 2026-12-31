# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Stage completion may release private work without ending spoken output."""

import pytest
import pytest_asyncio

from tests.engine.duplex.test_session_auxiliary import auxiliary_submissions, finish_work, install_work, wait_until
from tests.engine.duplex.test_session_runner import tts_output
from tests.model_executor.models.qwen3_omni.test_duplex_plugin import open_qwen
from vllm_omni.engine.duplex.commands import CreateItem, Heartbeat
from vllm_omni.engine.duplex.contracts import DuplexAppendPlan
from vllm_omni.engine.duplex.plugin import DuplexAuxiliaryPolicy

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def question(identifier):
    return CreateItem(
        item={
            "id": identifier,
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": "Recall an earlier event."}],
        }
    )


async def start_question(h, identifier):
    h.submit(question(identifier))
    await wait_until(lambda: identifier in h.runner.memory._pending_user_items)
    task = await h.runner._start_append({}, final=True, precreate_response=True)
    assert await task
    return next(s.context.request_id for s in reversed(h.port.submissions) if "auxiliary-" not in s.context.request_id)


@pytest_asyncio.fixture
async def stage_idle(mocker):
    h = await open_qwen()
    try:
        work = install_work(h, mocker)
        mocker.patch.object(
            h.runner.plugin,
            "auxiliary_policy",
            side_effect=lambda **kw: (
                DuplexAuxiliaryPolicy(work.revision, allow_during_response=True, after_interaction_stage=0)
                if work.ready
                else None
            ),
        )
        mocker.patch.object(
            h.runner.plugin, "prepare_append_plan", return_value=DuplexAppendPlan(prompt={"prompt_token_ids": [1]})
        )
        yield h, work, await start_question(h, "first")
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
async def test_stage_idle_work_progresses_while_audio_response_remains_open(stage_idle):
    h, work, request_id = stage_idle
    await h.run(Heartbeat())
    assert not auxiliary_submissions(h)
    response_id = h.session.active_response_id
    h.deliver(
        tts_output(request_id, samples=0, text="An earlier event.", finished=True),
        stage_id=0,
        segment_finished=True,
    )
    await wait_until(lambda: len(auxiliary_submissions(h)) == 1)
    assert h.session.active_response_id == response_id
    assert h.runner.run.stream_request_id == request_id
    finish_work(h)
    await wait_until(lambda: work.applied == [0])
    assert h.session.active_response_id == response_id
    h.deliver(tts_output(request_id, finished=True), stage_id=2, segment_finished=True)
    await wait_until(lambda: h.session.playback.sent_ms > 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid", ["unfinished", "segment", "stage", "request", "epoch", "turn", "pending"])
async def test_only_current_stage_terminal_releases_work(stage_idle, invalid):
    h, _, request_id = stage_idle
    if invalid == "pending":
        await h.run(question("next-question"))
    h.deliver(
        tts_output(
            request_id + "-other" if invalid == "request" else request_id,
            samples=0,
            text="Earlier event.",
            finished=invalid != "unfinished",
        ),
        stage_id=1 if invalid == "stage" else 0,
        segment_finished=invalid != "segment",
        epoch=-1 if invalid == "epoch" else None,
        model_turn_id=999 if invalid == "turn" else h.session.active_response_turn_id,
    )
    await h.settle()
    assert not auxiliary_submissions(h)
    if invalid == "pending":
        await h.run(question("another-question"))
        assert not auxiliary_submissions(h)
    else:
        h.deliver(tts_output(request_id, samples=0, finished=True), stage_id=0, segment_finished=True)
        await wait_until(lambda: len(auxiliary_submissions(h)) == 1)


@pytest.mark.asyncio
async def test_next_question_preempts_stage_idle_work_and_old_terminal_cannot_restart_it(stage_idle):
    h, _, old_request = stage_idle
    h.deliver(tts_output(old_request, samples=0, finished=True), stage_id=0, segment_finished=True)
    await wait_until(lambda: len(auxiliary_submissions(h)) == 1)
    private_id = auxiliary_submissions(h)[0].context.request_id
    h.deliver(tts_output(old_request, finished=True), stage_id=2, segment_finished=True)
    await wait_until(lambda: h.session.active_response_id is None)
    next_request = await start_question(h, "second")
    assert next_request != old_request
    await wait_until(lambda: ([private_id], True) in h.port.cleanups)
    await h.deliver_and_settle(tts_output(old_request, samples=0, finished=True), stage_id=0, segment_finished=True)
    assert len(auxiliary_submissions(h)) == 1
    h.deliver(tts_output(next_request, samples=0, finished=True), stage_id=0, segment_finished=True)
    await wait_until(lambda: len(auxiliary_submissions(h)) == 2)
