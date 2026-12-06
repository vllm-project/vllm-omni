# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Stage completion may release private work without ending spoken output."""

import asyncio

import pytest

from tests.engine.duplex.test_session_auxiliary import auxiliary_submissions, finish_work, install_work, wait_until
from tests.engine.duplex.test_session_runner import tts_output
from tests.model_executor.models.qwen3_omni.test_duplex_plugin import open_qwen
from vllm_omni.engine.duplex.commands import CreateItem, Heartbeat
from vllm_omni.engine.duplex.contracts import DuplexAppendPlan
from vllm_omni.engine.duplex.plugin import DuplexAuxiliaryPolicy

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.asyncio
async def test_stage_idle_work_progresses_while_audio_response_remains_open(mocker):
    h = await open_qwen()
    try:
        work = install_work(h, mocker)
        mocker.patch.object(
            h.runner.plugin,
            "auxiliary_policy",
            side_effect=lambda **kw: (
                DuplexAuxiliaryPolicy(source_key=work.revision, allow_during_response=True, after_interaction_stage=0)
                if work.ready
                else None
            ),
        )
        mocker.patch.object(
            h.runner.plugin, "prepare_append_plan", return_value=DuplexAppendPlan(prompt={"prompt_token_ids": [1]})
        )
        await h.run(
            CreateItem(
                item={
                    "id": "question",
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "Describe the earlier event."}],
                }
            )
        )
        task = await h.runner._start_append({}, final=True, precreate_response=True)
        assert await task
        await h.run(Heartbeat())
        assert not auxiliary_submissions(h)
        response_id = h.session.active_response_id
        request_id = h.port.submissions[-1].context.request_id
        h.deliver(
            tts_output(request_id, samples=0, text="An earlier event.", finished=True),
            stage_id=0,
            segment_finished=True,
        )
        # The first stage is done; the speech stages still own the response.
        await wait_until(lambda: len(auxiliary_submissions(h)) == 1)
        assert h.session.active_response_id == response_id
        assert h.runner.run.stream_request_id == request_id
        finish_work(h)
        await wait_until(lambda: work.applied == [0])
        assert h.session.active_response_id == response_id
        h.deliver(tts_output(request_id, finished=True), stage_id=2, segment_finished=True)
        await asyncio.sleep(0.02)
        assert h.session.playback.sent_ms > 0
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid", ["unfinished", "segment", "stage", "request", "epoch", "turn", "pending"])
async def test_only_current_stage_terminal_releases_work(mocker, invalid):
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
        await h.run(
            CreateItem(
                item={
                    "id": "question",
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "Recall the beginning."}],
                }
            )
        )
        task = await h.runner._start_append({}, final=True, precreate_response=True)
        assert await task
        request_id = h.port.submissions[-1].context.request_id
        if invalid == "pending":
            await h.run(
                CreateItem(
                    item={
                        "id": "next-question",
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": "Answer this next."}],
                    }
                )
            )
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
        await asyncio.sleep(0.02)
        assert not auxiliary_submissions(h)
        if invalid == "pending":
            h.submit(
                CreateItem(
                    item={
                        "id": "another-question",
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": "Keep question priority."}],
                    }
                )
            )
            await asyncio.sleep(0.02)
            assert not auxiliary_submissions(h)
        else:
            h.deliver(
                tts_output(request_id, samples=0, text="Earlier event.", finished=True),
                stage_id=0,
                segment_finished=True,
            )
            await wait_until(lambda: len(auxiliary_submissions(h)) == 1)
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
async def test_next_question_preempts_stage_idle_work_and_old_terminal_cannot_restart_it(mocker):
    h = await open_qwen()
    try:
        work = install_work(h, mocker)
        mocker.patch.object(
            h.runner.plugin,
            "auxiliary_policy",
            side_effect=lambda **kw: DuplexAuxiliaryPolicy(
                work.revision, allow_during_response=True, after_interaction_stage=0
            ),
        )
        mocker.patch.object(
            h.runner.plugin, "prepare_append_plan", return_value=DuplexAppendPlan(prompt={"prompt_token_ids": [1]})
        )

        async def question(identifier):
            await h.run(
                CreateItem(
                    item={
                        "id": identifier,
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": "Recall an event."}],
                    }
                )
            )
            task = await h.runner._start_append({}, final=True, precreate_response=True)
            assert await task
            return next(
                s.context.request_id for s in reversed(h.port.submissions) if "auxiliary-" not in s.context.request_id
            )

        old_request = await question("first")
        h.deliver(tts_output(old_request, samples=0, finished=True), stage_id=0, segment_finished=True)
        await wait_until(lambda: len(auxiliary_submissions(h)) == 1)
        private_id = auxiliary_submissions(h)[0].context.request_id
        h.deliver(tts_output(old_request, finished=True), stage_id=2, segment_finished=True)
        await wait_until(lambda: h.session.active_response_id is None)
        next_request = await question("second")
        assert next_request != old_request
        await wait_until(lambda: ([private_id], True) in h.port.cleanups)
        h.deliver(tts_output(old_request, samples=0, finished=True), stage_id=0, segment_finished=True)
        await asyncio.sleep(0.02)
        assert len(auxiliary_submissions(h)) == 1
        h.deliver(tts_output(next_request, samples=0, finished=True), stage_id=0, segment_finished=True)
        await wait_until(lambda: len(auxiliary_submissions(h)) == 2)
    finally:
        await h.manager.shutdown()
