# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Qwen budget/summary memory through the real session runner mailbox."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
import pytest

from tests.engine.duplex.test_session_runner import Harness, close_harness, open_harness, tts_output
from vllm_omni.config.stage_config import DuplexSessionRuntimeConfig
from vllm_omni.engine.duplex.commands import (
    AckPlayback,
    AppendAudio,
    CancelResponse,
    CloseSession,
    Commit,
    CreateItem,
    CreateResponse,
    DeleteItem,
    TruncateItem,
    UpdateSession,
)
from vllm_omni.engine.duplex.contracts import DuplexStageSubmission, duplex_is_auxiliary_request
from vllm_omni.engine.duplex.events import DuplexEvent
from vllm_omni.engine.duplex.session.context_ledger import DuplexContextLevel
from vllm_omni.model_executor.models.qwen3_omni.duplex.context_budget import CONTEXT_OMITTED, CONTEXT_TOOL_SOURCES
from vllm_omni.model_executor.models.qwen3_omni.duplex.context_memory import ContextSummary
from vllm_omni.model_executor.models.qwen3_omni.duplex.plugin import Qwen3OmniDuplexPlugin

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@dataclass(frozen=True)
class _FeatureExtractor:
    hop_length: int = 160


class _Processor:
    """Deterministic prompt expansion; model output still comes from the runner."""

    feature_extractor = _FeatureExtractor()

    def apply_chat_template(self, conversation: list[dict[str, object]], **kwargs: object) -> str:
        del kwargs
        return "\n".join(self._message(message) for message in conversation)

    @staticmethod
    def _message(message: dict[str, object]) -> str:
        content = message.get("content", "")
        if isinstance(content, list):
            parts = []
            for part in content:
                if not isinstance(part, dict):
                    continue
                if part.get("type") == "text":
                    parts.append(str(part.get("text", "")))
                else:
                    parts.append(f"[{part.get('type')}]")
            content = " ".join(parts)
        return f"{message.get('role', '')}:{content}"

    @staticmethod
    def _tokens(text: str, audio: list[np.ndarray] | None = None, images: list[object] | None = None) -> int:
        return len(text) + 64 * len(audio or ()) + 128 * len(images or ())

    def tokenizer(self, *, text: list[str], **kwargs: object) -> dict[str, list[list[int]]]:
        del kwargs
        return {"input_ids": [list(range(self._tokens(value))) for value in text]}

    def __call__(
        self,
        *,
        text: str,
        audio: list[np.ndarray] | None = None,
        images: list[object] | None = None,
        sampling_rate: int,
        return_tensors: str,
    ) -> dict[str, np.ndarray]:
        del sampling_rate, return_tensors
        return {"input_ids": np.zeros((1, self._tokens(text, audio, images)), dtype=np.int64)}


@dataclass(frozen=True)
class _Completion:
    text: str
    token_ids: tuple[int, ...]
    finish_reason: str = "stop"


@dataclass(frozen=True)
class _Output:
    request_id: str
    outputs: tuple[_Completion, ...]
    accepted: bool = True
    finished: bool = True


_FACTS = (
    (
        "MARKER_ALPHA the access code is 4271 and it must remain available for a later request.",
        "MARKER_ALPHA_ACK I will retain the access code for the rest of this conversation.",
    ),
    (
        "MARKER_BRAVO the preferred meeting room is Cedar and the booking starts at nine.",
        "MARKER_BRAVO_ACK The Cedar room at nine is recorded as the preferred booking.",
    ),
    (
        "MARKER_CHARLIE the vegetarian meal must not contain peanuts or shellfish.",
        "MARKER_CHARLIE_ACK The dietary restriction is recorded for future meal suggestions.",
    ),
    (
        "MARKER_DELTA the delivery address is 18 River Street and the gate code is 5510.",
        "MARKER_DELTA_ACK The River Street address and gate code are retained.",
    ),
) + tuple(
    (
        f"CHECKPOINT_{index} the package for office {index} must arrive before noon and use the rear entrance.",
        f"CHECKPOINT_{index}_ACK The delivery deadline and rear entrance for office {index} are recorded.",
    )
    for index in range(8)
)


def _runtime() -> DuplexSessionRuntimeConfig:
    return DuplexSessionRuntimeConfig(
        qwen_context_policy="budget_summary",
        qwen_context_max_tokens=1600,
        qwen_summary_max_tokens=128,
        qwen_summary_input_max_tokens=1472,
        qwen_summary_timeout_s=5.0,
    )


def _plugin(runtime: DuplexSessionRuntimeConfig) -> Qwen3OmniDuplexPlugin:
    plugin = Qwen3OmniDuplexPlugin(lambda *args: "")
    plugin.processor = _Processor()
    plugin.max_model_len = 4096
    plugin.context_view_policy(stage_id=0, runtime_config=runtime)
    return plugin


async def _open(
    policy: Literal["budget", "budget_summary"] = "budget_summary",
    *,
    qwen_summary_timeout_s: float = 5.0,
) -> Harness:
    runtime = replace(_runtime(), qwen_context_policy=policy, qwen_summary_timeout_s=qwen_summary_timeout_s)
    return await open_harness(
        plugin=_plugin(runtime),
        auto_response=False,
        stage_count=3,
        modalities=("text",),
        runtime_config=runtime,
        model="Qwen/Qwen3-Omni-30B-A3B-Instruct",
    )


def _seed_history(h: Harness) -> None:
    for index, (question, answer) in enumerate(_FACTS):
        h.session.register_history_item(f"fact-{index}-user", {"role": "user", "content": question})
        h.session.register_history_item(f"fact-{index}-assistant", {"role": "assistant", "content": answer})


async def _commit_audio(h: Harness, transcript: str | None) -> None:
    audio = np.linspace(0.05, 0.1, 16000, dtype=np.float32)
    await h.run(AppendAudio(audio=audio.tobytes(), format="pcm_f32le", sample_rate_hz=16000, is_speech=True))
    events = await h.run(Commit(final=True, create_response=False))
    assert not [event for event in events if event.type == "error"]
    item_id = h.session.history_snapshot().item_ids[-1]
    assert isinstance(item_id, str)
    if transcript is not None:
        assert h.session.update_input_transcript(item_id, transcript, audio_part=h.session.input_audio_part(item_id))


def _submissions(h: Harness, *, auxiliary: bool) -> list[DuplexStageSubmission]:
    return [
        submission
        for submission in h.port.submissions
        if duplex_is_auxiliary_request(submission.context.request_id) == auxiliary
    ]


async def _wait_auxiliary(h: Harness, *, count: int = 1):
    async def wait() -> None:
        while len(_submissions(h, auxiliary=True)) < count:
            await asyncio.sleep(0.005)

    await asyncio.wait_for(wait(), timeout=2)
    return _submissions(h, auxiliary=True)[count - 1]


async def _respond(h: Harness) -> str:
    before = len(_submissions(h, auxiliary=False))
    events = await h.run(CreateResponse())
    assert len(_submissions(h, auxiliary=False)) == before + 1, [event.type for event in events]
    request_id = _submissions(h, auxiliary=False)[-1].context.request_id
    await h.deliver_and_settle(
        tts_output(request_id, samples=0, text="short private answer", finished=True), stage_id=0
    )
    await h.deliver_and_settle(tts_output(request_id, samples=0, finished=True), stage_id=2)
    return request_id


async def _finish_summary(h: Harness, request_id: str, text: str) -> list[DuplexEvent]:
    assert h.deliver(
        _Output(request_id, (_Completion(text, tuple(range(min(len(text), 32)))),)),
        stage_id=0,
        segment_finished=True,
    )
    return await h.settle(idle_s=0.01, timeout_s=0.2)


@pytest.mark.asyncio
@pytest.mark.parametrize("mutation", ["delete", "revise"])
@pytest.mark.parametrize("bare_followup", [True, False])
@pytest.mark.parametrize("policy", ["budget", "budget_summary"])
async def test_stale_tool_result_does_not_block_next_turn(policy, mutation, bare_followup) -> None:
    h = await _open(policy)
    try:
        await _commit_audio(h, None)
        item_id = h.session.history_snapshot().item_ids[-1]
        await h.run(CreateResponse())
        request_id = _submissions(h, auxiliary=False)[-1].context.request_id
        await h.deliver_and_settle(
            tts_output(
                request_id, samples=0, text='<tool_call>{"name":"lookup","arguments":{}}</tool_call>', finished=True
            ),
            stage_id=0,
        )
        await h.deliver_and_settle(tts_output(request_id, samples=0, finished=True), stage_id=2)
        (call_id,) = [event.call_id for event in h.events if event.type == "response.function_call_arguments.done"]
        await h.run(
            CreateItem(
                item={"id": "result", "type": "function_call_output", "call_id": call_id, "output": "STALE_RESULT"}
            )
        )
        assert h.session.runtime_config[CONTEXT_TOOL_SOURCES][call_id]
        assert h.runner.plugin.has_pending_tool_followup(h.session.runtime_config)
        if mutation == "delete":
            await h.run(DeleteItem(item_id=item_id))
        else:
            assert h.session.update_input_transcript(
                item_id, "Revised input", audio_part=h.session.input_audio_part(item_id)
            )

        if bare_followup:
            h.submit(CreateResponse())
            h.submit(UpdateSession(patch={"max_response_output_tokens": 64}))
            events = await h.settle()
            assert [event.code for event in events if event.type == "error"] == ["context_source_unavailable"]
            assert any(event.type == "session.updated" for event in events)
            assert len(_submissions(h, auxiliary=False)) == 1
            assert call_id not in h.session.runtime_config.get(CONTEXT_TOOL_SOURCES, {})

        await h.run(
            CreateItem(
                item={
                    "id": "next",
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "Unrelated question"}],
                }
            )
        )
        await _respond(h)
        assert len(_submissions(h, auxiliary=False)) == 2
        prompt = _submissions(h, auxiliary=False)[-1].prompt["prompt"]
        assert "Unrelated question" in prompt and "STALE_RESULT" not in prompt
        assert call_id not in h.session.runtime_config.get(CONTEXT_TOOL_SOURCES, {})
        assert not h.runner.plugin.has_pending_tool_followup(h.session.runtime_config)
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_budget_summary_is_private_and_reused_by_the_next_real_prompt() -> None:
    h = await _open()
    try:
        _seed_history(h)
        before = h.session.history_snapshot()
        await _commit_audio(h, "What should I remember from the earlier conversation?")
        await _respond(h)

        omitted = h.session.runtime_config.get(CONTEXT_OMITTED)
        assert isinstance(omitted, tuple) and omitted
        assert "MARKER_ALPHA" not in _submissions(h, auxiliary=False)[-1].prompt["prompt"]
        summary_request = await _wait_auxiliary(h)
        assert summary_request.context.stage_id == 0
        assert "MARKER_ALPHA the access code" in summary_request.prompt["prompt"]

        events = await _finish_summary(h, summary_request.context.request_id, "Earlier facts are retained.")
        assert not any(event.to_realtime()["type"].startswith("response.") for event in events)
        memory = h.runner.model_state.context_memory
        assert isinstance(memory.summary, ContextSummary)
        assert memory.summary.text == "Earlier facts are retained."
        assert memory.ledger is not None and memory.ledger.valid(memory.summary.node_id)
        summaries = [node for node in memory.ledger.nodes() if node.level == DuplexContextLevel.SUMMARY]
        assert [node.node_id for node in summaries] == [memory.summary.node_id]
        assert h.session.history_snapshot() == before or len(h.session.history_snapshot().messages) > len(
            before.messages
        )

        await _commit_audio(h, "Please continue using the earlier facts.")
        before_next = len(_submissions(h, auxiliary=False))
        await h.run(CreateResponse())
        assert len(_submissions(h, auxiliary=False)) == before_next + 1
        next_prompt = _submissions(h, auxiliary=False)[-1].prompt["prompt"]
        assert "Earlier facts are retained." in next_prompt
        assert "MARKER_ALPHA the access code" not in next_prompt
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_source_deletion_rejects_an_inflight_summary_result() -> None:
    h = await _open()
    try:
        _seed_history(h)
        await _commit_audio(h, "Use the earlier facts for this answer.")
        await _respond(h)
        summary_request = await _wait_auxiliary(h)
        assert h.session.delete_history_item("fact-0-user")

        await _finish_summary(h, summary_request.context.request_id, "Stale summary must not publish.")
        memory = h.runner.model_state.context_memory
        assert memory.summary is None
        assert memory.ledger is not None
        assert not [node for node in memory.ledger.nodes() if node.level == DuplexContextLevel.SUMMARY]
        assert "fact-0-user" not in h.session.history_snapshot().item_ids
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_new_audio_preempts_summary_and_rejects_its_late_output() -> None:
    h = await _open()
    try:
        _seed_history(h)
        await _commit_audio(h, "First question that leaves older turns behind.")
        await _respond(h)
        summary_request = await _wait_auxiliary(h)
        summary_id = summary_request.context.request_id

        await _commit_audio(h, "A new live question must take priority.")
        await _respond(h)
        assert ([summary_id], True) in h.port.cleanups
        await _finish_summary(h, summary_id, "Late summary must be ignored.")
        memory = h.runner.model_state.context_memory
        assert memory.summary is None
        assert memory.ledger is not None
        assert not [node for node in memory.ledger.nodes() if node.level == DuplexContextLevel.SUMMARY]
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_failed_source_does_not_loop_but_new_omitted_evidence_retries() -> None:
    h = await _open()
    try:
        _seed_history(h)
        await _commit_audio(h, "First question that leaves older turns behind.")
        await _respond(h)
        first = await _wait_auxiliary(h)

        await _finish_summary(h, first.context.request_id, "")
        await asyncio.sleep(0.05)
        assert len(_submissions(h, auxiliary=True)) == 1
        memory = h.runner.model_state.context_memory
        assert memory.summary is None and memory.attempted is not None
        first_omitted = set(memory.omitted)

        for index, (question, answer) in enumerate(_FACTS, start=len(_FACTS)):
            h.session.register_history_item(f"fact-{index}-user", {"role": "user", "content": question})
            h.session.register_history_item(f"fact-{index}-assistant", {"role": "assistant", "content": answer})

        await _commit_audio(h, "A later question that omits additional history.")
        await _respond(h)
        second = await _wait_auxiliary(h, count=2)
        later_omitted = h.session.runtime_config.get(CONTEXT_OMITTED)
        assert isinstance(later_omitted, tuple)
        assert first_omitted < set(later_omitted)
        assert second.context.request_id != first.context.request_id
        assert "MARKER_ALPHA the access code" in second.prompt["prompt"]
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_live_lease_resume_preserves_summary_and_source_revisions() -> None:
    h = await _open()
    try:
        _seed_history(h)
        await _commit_audio(h, "Keep the earlier facts available.")
        await _respond(h)
        request = await _wait_auxiliary(h)
        await _finish_summary(h, request.context.request_id, "Access code 4271.")
        state = h.session.model_state
        summary = h.runner.model_state.context_memory.summary
        assert summary is not None
        snapshot = h.session.history_snapshot()
        generation = h.session.lease.generation
        h.session.detach_lease()
        assert h.session.resume_lease(expected_lease_generation=generation) == generation + 1
        assert h.session.model_state is state
        assert h.session.history_snapshot() == snapshot
        h.runner.plugin.observe_history_context(
            snapshot=h.session.history_snapshot(),
            ledger=h.session.context_ledger,
            state=h.runner.model_state,
            runtime_config=h.session.runtime_config,
        )
        assert h.runner.model_state.context_memory.summary == summary
        assert h.session.context_ledger.valid(summary.node_id)
    finally:
        await close_harness(h)


async def _wait_until(predicate) -> None:
    async def wait() -> None:
        while not predicate():
            await asyncio.sleep(0.001)

    await asyncio.wait_for(wait(), timeout=2)


async def _seed_public_history(h: Harness) -> None:
    for index, (question, answer) in enumerate(_FACTS):
        for role, content in (("user", question), ("assistant", answer)):
            h.submit(
                CreateItem(
                    item={
                        "id": f"fact-{index}-{role}",
                        "type": "message",
                        "role": role,
                        "content": [{"type": "input_text" if role == "user" else "output_text", "text": content}],
                    }
                )
            )
    events = await h.settle()
    assert not [event for event in events if event.type == "error"]
    h.session.reset_unanswered_user_items()


@pytest.mark.asyncio
@pytest.mark.parametrize("input_type", ["audio", "text"])
async def test_budget_overflow_retries_same_input_with_lower_output_limit(input_type) -> None:
    h = await _open()
    question = "Retry this input."
    try:
        if input_type == "audio":
            await _commit_audio(h, question)
        else:
            await h.run(
                CreateItem(
                    item={
                        "id": "text-question",
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": question}],
                    }
                )
            )
        sources = h.session.history_snapshot().source_ids
        assert len(sources) == 1

        events = await h.run(UpdateSession(patch={"max_response_output_tokens": 1599}))
        assert not [event for event in events if event.type == "error"]
        events = await h.run(CreateResponse())
        (error,) = [event for event in events if event.type == "error"]
        assert error.code == "context_budget_exceeded"
        assert error.error["retryable"] is True
        assert not _submissions(h, auxiliary=False)
        assert h.session.active_response_id is None
        assert not h.session.request_resources
        assert not h.manager._request_index
        assert h.session.pending_user_source_ids() == sources

        events = await h.run(UpdateSession(patch={"max_response_output_tokens": 8}))
        assert not [event for event in events if event.type == "error"]
        await _respond(h)
        (submission,) = _submissions(h, auxiliary=False)
        if input_type == "audio":
            ((audio, sample_rate),) = submission.prompt["multi_modal_data"]["audio"]
            assert sample_rate == 16000
            np.testing.assert_array_equal(audio, np.linspace(0.05, 0.1, 16000, dtype=np.float32))
        else:
            assert question in submission.prompt["prompt"]
    finally:
        await close_harness(h)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mutation", ["selected_delete", "selected_correction", "summary_delete", "transcript_edit", "merged_audio_delete"]
)
async def test_foreground_history_fence_rejects_stale_plan_and_retry_recovers(monkeypatch, mutation) -> None:
    h = await _open()
    entered, release = asyncio.Event(), asyncio.Event()
    original = h.runner.plugin.prepare_append_plan
    prepared = []

    async def blocked_prepare(**kwargs):
        plan = await original(**kwargs)
        prepared.append((kwargs["request_id"], plan))
        entered.set()
        await release.wait()
        return plan

    try:
        await _seed_public_history(h)
        if mutation == "summary_delete":
            await _commit_audio(h, "Remember these facts.")
            await _respond(h)
            request = await _wait_auxiliary(h)
            await _finish_summary(h, request.context.request_id, "Historical access code 4271.")
        if mutation == "merged_audio_delete":
            await _commit_audio(h, "First audio in a merged input.")
        submitted_before = len(_submissions(h, auxiliary=False))
        await _commit_audio(h, None if mutation == "transcript_edit" else "Retain this input across retries.")
        current_item = h.session.history_snapshot().item_ids[-1]
        assert isinstance(current_item, str)
        monkeypatch.setattr(h.runner.plugin, "prepare_append_plan", blocked_prepare)
        h.submit(CreateResponse())
        await asyncio.wait_for(entered.wait(), timeout=2)
        rejected_id, plan = prepared[0]
        stale_prompt = plan.prompt["prompt"]
        assert "user:[audio]" in stale_prompt
        assert "CHECKPOINT_7 the package" in stale_prompt
        revision = h.session.history_revision
        if mutation == "summary_delete":
            assert "Historical access code 4271." in stale_prompt
            assert "MARKER_ALPHA the access code" not in stale_prompt
            h.submit(DeleteItem(item_id="fact-0-user"))
        elif mutation == "transcript_edit":
            assert h.session.update_input_transcript(
                current_item, "Corrected transcript.", audio_part=h.session.input_audio_part(current_item)
            )
        elif mutation == "merged_audio_delete":
            ((merged, _),) = plan.prompt["multi_modal_data"]["audio"]
            assert len(merged) == 32000
            h.submit(DeleteItem(item_id=current_item))
        elif mutation == "selected_delete":
            h.submit(DeleteItem(item_id="fact-11-user"))
        else:
            h.submit(DeleteItem(item_id="fact-11-user"))
            h.submit(
                CreateItem(
                    item={
                        "id": "fact-11-user",
                        "type": "message",
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": "CORRECTED_SOURCE: office 7 uses the front entrance."}
                        ],
                    }
                )
            )
            await _wait_until(lambda: h.session.history_revision >= revision + 2)
        await _wait_until(lambda: h.session.history_revision > revision)
        release.set()
        events = await h.settle(timeout_s=0.3)
        assert [event.code for event in events if event.type == "error"] == ["context_changed"]
        assert len(_submissions(h, auxiliary=False)) == submitted_before
        assert h.session.active_response_id is None
        assert not h.session.lease.active_operations
        assert (0, rejected_id) not in h.session.request_resources
        assert rejected_id not in h.manager._request_index
        assert len(prepared) == 1
        assert h.session.pending_user_source_ids()

        monkeypatch.setattr(h.runner.plugin, "prepare_append_plan", original)
        if mutation == "summary_delete":
            h.submit(CreateResponse())

            async def _finish_rebuilds() -> None:
                seen_aux = 1
                while len(_submissions(h, auxiliary=False)) == submitted_before:
                    if len(_submissions(h, auxiliary=True)) > seen_aux:
                        aux_req = _submissions(h, auxiliary=True)[seen_aux]
                        seen_aux += 1
                        await _finish_summary(h, aux_req.context.request_id, "Meeting room is Cedar.")
                    else:
                        await asyncio.sleep(0.005)

            await asyncio.wait_for(_finish_rebuilds(), timeout=2)
            req_id = _submissions(h, auxiliary=False)[-1].context.request_id
            await h.deliver_and_settle(
                tts_output(req_id, samples=0, text="short private answer", finished=True), stage_id=0
            )
            await h.deliver_and_settle(tts_output(req_id, samples=0, finished=True), stage_id=2)
        else:
            await _respond(h)
        assert len(_submissions(h, auxiliary=False)) == submitted_before + 1
        submitted = _submissions(h, auxiliary=False)[-1].prompt
        prompt = submitted["prompt"]
        assert "user:[audio]" in prompt
        if mutation != "merged_audio_delete":
            assert current_item in h.session.history_snapshot().item_ids
        audio = submitted["multi_modal_data"]["audio"]
        assert any(np.array_equal(value[0], np.linspace(0.05, 0.1, 16000, dtype=np.float32)) for value in audio)
        if mutation == "summary_delete":
            assert "Historical access code 4271." not in prompt
        elif mutation == "selected_correction":
            assert "CORRECTED_SOURCE" in prompt
            assert "CHECKPOINT_7 the package" not in prompt
        elif mutation == "selected_delete":
            assert "CHECKPOINT_7 the package" not in prompt
            assert "fact-11-user" not in h.session.history_snapshot().item_ids
        assert not h.session.lease.active_operations
    finally:
        release.set()
        await close_harness(h)


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["cancel", "close"])
async def test_foreground_prepare_cancel_or_close_releases_work(monkeypatch, action) -> None:
    h = await _open()
    entered, release, cancelled = asyncio.Event(), asyncio.Event(), asyncio.Event()
    original = h.runner.plugin.prepare_append_plan

    async def blocked_prepare(**kwargs):
        plan = await original(**kwargs)
        entered.set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return plan

    try:
        _seed_history(h)
        await _commit_audio(h, "Pending input before cancellation.")
        monkeypatch.setattr(h.runner.plugin, "prepare_append_plan", blocked_prepare)
        old_epoch = h.session.epoch
        h.submit(CreateResponse())
        await asyncio.wait_for(entered.wait(), timeout=2)
        h.submit(CancelResponse() if action == "cancel" else CloseSession(reason="client_close"))
        await asyncio.wait_for(cancelled.wait(), timeout=2)
        await h.settle()
        assert not _submissions(h, auxiliary=False)
        assert h.session.active_response_id is None
        assert not h.session.lease.active_operations
        assert not h.session.request_resources
        assert not [task for task in h.runner.tasks.append_tasks if not task.done()]
        assert h.runner.memory._request_id is None
        assert h.runner.memory._output is None
        if action == "cancel":
            assert h.session.epoch > old_epoch
            monkeypatch.setattr(h.runner.plugin, "prepare_append_plan", original)
            events = await h.run(CreateResponse())
            assert [event.code for event in events if event.type == "error"] == ["response_create_without_input"]
            await _commit_audio(h, "NEW_EPOCH_INPUT must be answered after cancellation.")
            await _respond(h)
            assert "user:[audio]" in _submissions(h, auxiliary=False)[0].prompt["prompt"]
            assert _submissions(h, auxiliary=False)[0].context.fence.epoch == h.session.epoch
    finally:
        release.set()
        await close_harness(h)


@pytest.mark.asyncio
async def test_context_changed_does_not_rearm_deleted_current_input(monkeypatch) -> None:
    h = await _open()
    entered, release = asyncio.Event(), asyncio.Event()
    original = h.runner.plugin.prepare_append_plan

    async def blocked_prepare(**kwargs):
        plan = await original(**kwargs)
        entered.set()
        await release.wait()
        return plan

    try:
        _seed_history(h)
        await _commit_audio(h, "Delete this pending question before it is submitted.")
        current_item = h.session.history_snapshot().item_ids[-1]
        assert isinstance(current_item, str)
        monkeypatch.setattr(h.runner.plugin, "prepare_append_plan", blocked_prepare)
        h.submit(CreateResponse())
        await asyncio.wait_for(entered.wait(), timeout=2)
        h.submit(DeleteItem(item_id=current_item))
        await _wait_until(lambda: current_item not in h.session.history_snapshot().item_ids)
        release.set()
        events = await h.settle()
        assert [event.code for event in events if event.type == "error"] == ["context_changed"]
        assert not h.session.pending_user_source_ids()
        assert not h.session.request_resources
        assert not h.session.lease.active_operations
        assert h.runner.model_state.committed_audio_payload is None
        events = await h.run(CreateResponse())
        assert [event.code for event in events if event.type == "error"] == ["response_create_without_input"]
        assert not _submissions(h, auxiliary=False)
    finally:
        release.set()
        await close_harness(h)


@pytest.mark.asyncio
async def test_unrelated_appends_during_preparation_submit_original_prompt_once(monkeypatch) -> None:
    h = await _open()
    entered, release = asyncio.Event(), asyncio.Event()
    original = h.runner.plugin.prepare_append_plan
    attempts = 0

    async def blocked_prepare(**kwargs):
        nonlocal attempts
        attempts += 1
        plan = await original(**kwargs)
        entered.set()
        await release.wait()
        return plan

    try:
        await _seed_public_history(h)
        await _commit_audio(h, "The same committed input must survive repeated preparation races.")
        current_item = h.session.history_snapshot().item_ids[-1]
        monkeypatch.setattr(h.runner.plugin, "prepare_append_plan", blocked_prepare)
        h.submit(CreateResponse())
        await asyncio.wait_for(entered.wait(), timeout=2)
        for index in range(5):
            revision = h.session.history_revision
            h.submit(
                CreateItem(
                    item={
                        "id": f"observation-{index}",
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": f"Unrelated observation {index}."}],
                    }
                )
            )
            await _wait_until(lambda: h.session.history_revision > revision)
        release.set()
        events = await h.settle()
        assert not [event for event in events if event.type == "error"]
        assert attempts == 1
        (submission,) = _submissions(h, auxiliary=False)
        assert "user:[audio]" in submission.prompt["prompt"]
        assert "Unrelated observation" not in submission.prompt["prompt"]
        assert current_item in h.session.history_snapshot().item_ids
    finally:
        release.set()
        await close_harness(h)


@pytest.mark.asyncio
async def test_source_deletion_during_auxiliary_preparation_prevents_submit_and_recovers(monkeypatch) -> None:
    h = await _open()
    entered, release = asyncio.Event(), asyncio.Event()
    original = h.runner.plugin.prepare_auxiliary_request
    prepared = []

    async def blocked_prepare(**kwargs):
        request = await original(**kwargs)
        prepared.append(request)
        entered.set()
        await release.wait()
        return request

    try:
        await _seed_public_history(h)
        monkeypatch.setattr(h.runner.plugin, "prepare_auxiliary_request", blocked_prepare)
        await _commit_audio(h, "Summarize the earlier facts after answering.")
        await _respond(h)
        await asyncio.wait_for(entered.wait(), timeout=2)
        assert prepared[0] is not None
        assert "MARKER_ALPHA the access code" in prepared[0].prompt["prompt"]
        h.submit(DeleteItem(item_id="fact-0-user"))
        await _wait_until(lambda: "fact-0-user" not in h.session.history_snapshot().item_ids)
        release.set()
        await h.settle(timeout_s=0.2)
        assert all(
            "MARKER_ALPHA the access code" not in submission.prompt["prompt"]
            for submission in _submissions(h, auxiliary=True)
        )
        assert h.runner.model_state.context_memory.summary is None

        monkeypatch.setattr(h.runner.plugin, "prepare_auxiliary_request", original)
        request = await _wait_auxiliary(h)
        assert "MARKER_ALPHA the access code" not in request.prompt["prompt"]
        await _finish_summary(h, request.context.request_id, "Meeting room Cedar remains available.")
        summary = h.runner.model_state.context_memory.summary
        assert summary is not None and "Cedar" in summary.text
    finally:
        release.set()
        await close_harness(h)


@pytest.mark.asyncio
async def test_source_deletion_after_summary_output_before_publication_rejects_result(monkeypatch) -> None:
    h = await _open()
    entered, release = asyncio.Event(), asyncio.Event()
    original = h.port.cleanup

    async def blocked_cleanup(request_ids, *, abort):
        if any(duplex_is_auxiliary_request(request_id) for request_id in request_ids):
            entered.set()
            await release.wait()
        return await original(request_ids, abort=abort)

    try:
        await _seed_public_history(h)
        await _commit_audio(h, "Use the earlier facts.")
        await _respond(h)
        request = await _wait_auxiliary(h)
        monkeypatch.setattr(h.port, "cleanup", blocked_cleanup)
        assert h.deliver(
            _Output(request.context.request_id, (_Completion("Access code 4271.", (1, 2)),)),
            stage_id=0,
            segment_finished=True,
        )
        await asyncio.wait_for(entered.wait(), timeout=2)
        h.submit(DeleteItem(item_id="fact-0-user"))
        await _wait_until(lambda: "fact-0-user" not in h.session.history_snapshot().item_ids)
        release.set()
        await h.settle(timeout_s=0.2)
        memory = h.runner.model_state.context_memory
        assert memory.summary is None
        assert not [node for node in memory.ledger.nodes() if node.level == DuplexContextLevel.SUMMARY]
        assert (0, request.context.request_id) not in h.session.request_resources
        replacement = await _wait_auxiliary(h, count=2)
        assert "MARKER_ALPHA the access code" not in replacement.prompt["prompt"]
        await _finish_summary(h, replacement.context.request_id, "Meeting room Cedar remains available.")
        assert memory.summary is not None and "Cedar" in memory.summary.text
    finally:
        release.set()
        await close_harness(h)


@pytest.mark.asyncio
@pytest.mark.parametrize("played_ms", [0, 1000, 2000], ids=["zero", "partial", "full"])
@pytest.mark.parametrize("ack_before_cancel", [True, False], ids=["ack-before-cancel", "ack-after-cancel"])
async def test_calibrated_playback_cutoff_controls_summary_source(played_ms, ack_before_cancel) -> None:
    """Exact synthetic alignment marks test memory admission, not acoustic alignment."""
    h = await _open()
    first, second = "HEARD_FACT: the badge is violet.", "UNHEARD_FACT: the locker is 9127."
    try:
        h.session.config.playback_commit_policy = "ack_only"
        await h.run(
            CreateItem(
                item={
                    "id": "playback-question",
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "Tell me the badge color and locker number."}],
                }
            )
        )
        response_id = h.session.begin_response()
        h.runner.emit(h.runner.model.response_created_payload(response_id, epoch=h.session.epoch))
        h.session.append_assistant_text(first + " " + second)
        h.session.mark_audio_sent(1000, text_chars=len(first))
        h.session.mark_audio_sent(2000, text_chars=len(first + " " + second), audio_complete=True)
        h.runner.emit(
            {
                "type": "response.output_audio.delta",
                "response_id": response_id,
                "audio": "AAA=",
                "text": first + " " + second,
                "audio_duration_ms": 2000,
                "audio_text_marks": [
                    {"text_chars": len(first), "audio_end_ms": 1000},
                    {"text_chars": len(first + " " + second), "audio_end_ms": 2000},
                ],
            }
        )
        await h.settle()
        if ack_before_cancel:
            await h.run(AckPlayback(response_id=response_id, played_ms=played_ms))
        await h.run(CancelResponse())
        if not ack_before_cancel:
            await h.run(AckPlayback(response_id=response_id, played_ms=played_ms))
        events = await h.run(TruncateItem(item_id=f"item_{response_id}", audio_end_ms=played_ms))
        assert not [event for event in events if event.type == "error"]
        await h.run(AckPlayback(response_id=response_id, played_ms=2000))
        history_text = str(h.session.history_snapshot().messages)
        assert (first in history_text) is (played_ms >= 1000)
        assert (second in history_text) is (played_ms == 2000)

        await _seed_public_history(h)
        await _commit_audio(h, "Use the earlier conversation.")
        await _respond(h)
        request = await _wait_auxiliary(h)
        prompt = request.prompt["prompt"]
        assert "MARKER_ALPHA the access code" in prompt
        assert (
            "assistant [interrupted mid-reply; nothing spoken, do not complete]"
            if played_ms == 0
            else "assistant [interrupted mid-reply; spoken prefix only, do not complete]:"
        ) in prompt
        assert (first in prompt) is (played_ms >= 1000)
        assert (second in prompt) is (played_ms == 2000)
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_selective_deletion_rebuilds_summary_before_immediate_followup() -> None:
    h = await _open()
    try:
        await _seed_public_history(h)
        await _commit_audio(h, "Use the earlier facts.")
        await _respond(h)

        first_req = await _wait_auxiliary(h, count=1)
        assert "MARKER_ALPHA" in first_req.prompt["prompt"]
        assert "Cedar" in first_req.prompt["prompt"]
        await _finish_summary(h, first_req.context.request_id, "Access code is 4271. Meeting room is Cedar.")
        seen_aux = 1
        while len(_submissions(h, auxiliary=True)) > seen_aux:
            extra_req = _submissions(h, auxiliary=True)[seen_aux]
            seen_aux += 1
            await _finish_summary(h, extra_req.context.request_id, "Access code is 4271. Meeting room is Cedar.")
        assert h.runner.model_state.context_memory.summary is not None

        before_fg = len(_submissions(h, auxiliary=False))
        before_aux = len(_submissions(h, auxiliary=True))
        h.submit(DeleteItem(item_id="fact-0-user"))
        h.submit(
            CreateItem(
                item={
                    "id": "ask-room-1",
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "Which meeting room did we pick?"}],
                }
            )
        )
        h.submit(CreateResponse())

        rebuild_req = await _wait_auxiliary(h, count=before_aux + 1)
        assert "MARKER_ALPHA" not in rebuild_req.prompt["prompt"]
        assert "Cedar" in rebuild_req.prompt["prompt"]
        await asyncio.sleep(0.02)
        assert len(_submissions(h, auxiliary=False)) == before_fg

        await _finish_summary(h, rebuild_req.context.request_id, "Meeting room is Cedar.")
        seen_rebuild = before_aux + 1
        while (
            len(_submissions(h, auxiliary=False)) == before_fg and len(_submissions(h, auxiliary=True)) > seen_rebuild
        ):
            next_req = _submissions(h, auxiliary=True)[seen_rebuild]
            seen_rebuild += 1
            assert "MARKER_ALPHA" not in next_req.prompt["prompt"]
            await _finish_summary(h, next_req.context.request_id, "Meeting room is Cedar.")
        await _wait_until(lambda: len(_submissions(h, auxiliary=False)) == before_fg + 1)
        fg_req = _submissions(h, auxiliary=False)[-1]
        prompt = fg_req.prompt["prompt"]
        assert "4271" not in prompt
        assert "Meeting room is Cedar." in prompt
        assert not h.runner.model_state.context_memory.rebuild_required
        await h.deliver_and_settle(
            tts_output(fg_req.context.request_id, samples=0, text="Cedar", finished=True), stage_id=0
        )
        await h.deliver_and_settle(tts_output(fg_req.context.request_id, samples=0, finished=True), stage_id=2)

        aux_after_rebuild = len(_submissions(h, auxiliary=True))
        h.submit(
            CreateItem(
                item={
                    "id": "ask-room-2",
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "Confirm the meeting room again."}],
                }
            )
        )
        await _respond(h)
        assert len(_submissions(h, auxiliary=True)) == aux_after_rebuild
        assert "Meeting room is Cedar." in _submissions(h, auxiliary=False)[-1].prompt["prompt"]
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_selective_deletion_rebuild_timeout_degrades_without_blocking_response() -> None:
    h = await _open(qwen_summary_timeout_s=0.4)
    try:
        await _seed_public_history(h)
        await _commit_audio(h, "Use the earlier facts.")
        await _respond(h)

        first_req = await _wait_auxiliary(h, count=1)
        await _finish_summary(h, first_req.context.request_id, "Access code is 4271. Meeting room is Cedar.")

        before_fg = len(_submissions(h, auxiliary=False))
        h.submit(DeleteItem(item_id="fact-0-user"))
        h.submit(
            CreateItem(
                item={
                    "id": "ask-room-timeout",
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "Which meeting room did we pick?"}],
                }
            )
        )
        h.submit(CreateResponse())
        await _wait_until(lambda: len(_submissions(h, auxiliary=False)) == before_fg + 1)
        prompt = _submissions(h, auxiliary=False)[-1].prompt["prompt"]
        assert "4271" not in prompt
    finally:
        await close_harness(h)
