# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exercise camera admission and private summaries through the Qwen runner."""

import asyncio
import json

import pytest
import pytest_asyncio

from tests.engine.duplex.test_session_auxiliary import auxiliary_submissions, wait_until
from tests.model_executor.models.qwen3_omni.test_duplex_plugin import _publish_call, open_qwen, tts_output
from tests.model_executor.models.qwen3_omni.test_history_multimodal import image_message
from tests.model_executor.models.qwen3_omni.test_history_policy import completion, runtime, sync_history
from vllm_omni.engine.duplex.commands import CreateItem, CreateResponse, Heartbeat
from vllm_omni.engine.duplex.session.tool_calls import ToolCallState
from vllm_omni.protocol.realtime.items import normalize_conversation_item

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest_asyncio.fixture
async def history_session():
    h = await open_qwen()
    try:
        h.runner.plugin._history_runtime = runtime(recent_messages=2)
        h.runner.plugin.supports_auxiliary_requests = True
        yield h
    finally:
        await h.manager.shutdown()


def camera_item(index, *, timestamped=True, color="red", integer_time=False):
    url = image_message(color)["content"][0]["image_url"]["url"]
    content = [{"type": "input_image", "image_url": url}]
    if timestamped:
        timestamp = str(index) if integer_time else f"{index}.000"
        content.insert(0, {"type": "input_text", "text": f"<{timestamp} seconds>"})
    return CreateItem(item={"id": f"camera-{index}", "type": "message", "role": "user", "content": content})


async def append_camera(h, index, **options):
    previous = h.session.history_revision
    h.submit(camera_item(index, **options))
    await wait_until(lambda: h.session.history_revision != previous)


async def deliver_summary(h, submission, text):
    output = completion(text)
    output.request_id = submission.context.request_id
    memory = h.runner.memory
    task = memory._task
    assert task is not None and not task.done()
    assert h.deliver(output, stage_id=0, segment_finished=True)
    await wait_until(lambda: task.done() and not memory._completion_pending)


@pytest.mark.asyncio
async def test_response_snapshot_excludes_a_camera_item_queued_after_response_create():
    h = await open_qwen(history_policy="full_history", auto_response=False)
    h.runner.plugin._history_runtime = runtime("full_history")
    try:
        await append_camera(h, 0)
        await h.run(
            CreateItem(
                item={
                    "id": "question",
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "What is visible now?"}],
                }
            )
        )
        h.submit(CreateResponse())
        h.submit(camera_item(1))
        await wait_until(lambda: bool(h.port.submissions))
        prompt = h.port.submissions[0].prompt["prompt"]
        assert "<0.000 seconds>" in prompt
        assert "<1.000 seconds>" not in prompt
    finally:
        await h.manager.shutdown()


@pytest_asyncio.fixture
async def running_summary(history_session):
    h = history_session
    for index in range(4):
        await append_camera(h, index)
    await wait_until(lambda: bool(auxiliary_submissions(h)))
    return h, auxiliary_submissions(h)[0]


@pytest.mark.asyncio
async def test_running_camera_summary_does_not_copy_history_for_each_observation(running_summary, monkeypatch):
    h, first = running_summary
    snapshots = []
    original = type(h.session).history_snapshot

    def snapshot(session):
        snapshots.append(session.history_revision)
        return original(session)

    monkeypatch.setattr(type(h.session), "history_snapshot", snapshot)
    for index in range(4, 20):
        await append_camera(h, index)
    assert len(h.session.history) == 20
    assert snapshots == []
    await deliver_summary(h, first, "The early frames show a red square.")
    await wait_until(lambda: h.runner.model_state.history_policy_state.visual.covered > 0)
    assert len(h.runner.model_state.history_policy_state.visual.inputs) == 20
    assert snapshots


@pytest.mark.asyncio
@pytest.mark.parametrize("mutation", ["replace", "delete"])
async def test_deferred_camera_history_rejects_changed_source_at_completion(running_summary, mutation):
    h, first = running_summary
    for index in range(4, 8):
        await append_camera(h, index)
    if mutation == "replace":
        h.session.register_history_item("camera-0", image_message("blue"))
    else:
        h.session.delete_history_item("camera-0")
    await deliver_summary(h, first, "This stale red-square description must not be published.")
    memory = h.runner.model_state.history_policy_state
    assert memory.visual.covered == 0
    assert not memory.counts.get("visual_summaries")


@pytest.mark.asyncio
async def test_real_question_preempts_summary_after_deferred_camera_observations(running_summary):
    h, first = running_summary
    for index in range(4, 8):
        await append_camera(h, index)
    h.submit(
        CreateItem(
            item={
                "id": "real-question",
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "What color was the square?"}],
            }
        )
    )
    h.submit(CreateResponse())
    await wait_until(lambda: any("auxiliary-" not in item.context.request_id for item in h.port.submissions))
    await wait_until(
        lambda: all(request_id != first.context.request_id for _, request_id in h.session.request_resources)
    )
    assert h.session.active_response_id is not None
    foreground = next(item for item in h.port.submissions if "auxiliary-" not in item.context.request_id)
    assert "<7.000 seconds>" in foreground.prompt["prompt"]


@pytest.mark.asyncio
@pytest.mark.parametrize("boundary", ["close", "epoch"])
async def test_deferred_camera_summary_is_cancelled_at_session_boundary(running_summary, boundary):
    h, first = running_summary
    task = h.runner.memory._task
    assert task is not None and not task.done()
    for index in range(4, 8):
        await append_camera(h, index)
    if boundary == "close":
        await h.manager.shutdown()
        assert (0, first.context.request_id) not in h.session.request_resources
        assert ([first.context.request_id], True) in h.port.cleanups
    else:
        h.session.barge_in()
        h.submit(Heartbeat())
        await wait_until(lambda: ([first.context.request_id], True) in h.port.cleanups)
    await wait_until(task.done)
    assert not h.runner.model_state.history_policy_state.visual.covered


@pytest.mark.parametrize("image_limit", [8, 128])
def test_many_camera_groups_fit_without_preprocessing_every_prefix(monkeypatch, image_limit):
    owner = runtime()
    owner.max_model_len, owner.max_images = 100000, image_limit
    state = owner.create_state()
    history = []
    for i in range(100):
        message = image_message()
        message["content"].insert(0, {"type": "text", "text": f"<{i} seconds>"})
        history.append(message)
    history.append({"role": "user", "content": "What did you see?"})
    sync_history(state, history)
    counts, original = [], owner._input_tokens

    def count(prompt, audio, images):
        counts.append(len(images))
        return original(prompt, audio, images)

    monkeypatch.setattr(owner, "_input_tokens", count)
    prompt = owner.build_foreground(owner.foreground(state, {}), {}, 128)
    retained = min(100, image_limit)
    assert len(prompt["multi_modal_data"]["image"]) == retained
    assert f"<{100 - retained} seconds>" in prompt["prompt"]
    if retained < 100:
        assert f"<{99 - retained} seconds>" not in prompt["prompt"]
    assert sum(counts) <= 2 * 100


@pytest.mark.asyncio
@pytest.mark.parametrize("timestamped", [False, True])
async def test_camera_makes_progress_before_first_question(history_session, timestamped):
    h = history_session
    for index in range(4):
        await append_camera(h, index, integer_time=True, timestamped=timestamped)
    assert len(h.session.history) == 4
    await wait_until(lambda: bool(auxiliary_submissions(h)))
    first = auxiliary_submissions(h)[0]
    await deliver_summary(h, first, "A red square appeared in the initial frames.")
    await wait_until(lambda: h.runner.model_state.history_policy_state.visual.covered > 0)
    assert not h.session.active_response_id


@pytest.mark.asyncio
@pytest.mark.parametrize("timestamped", [False, True])
async def test_camera_items_allow_completed_history_to_make_progress(history_session, timestamped):
    h = history_session
    h.session.register_history_item("old-image", image_message())
    h.session.register_history_item("old-answer", {"role": "assistant", "content": "A red square."})
    h.session.register_history_item("old-question", {"role": "user", "content": "Remember its color."})
    h.session.register_history_item("old-answer-2", {"role": "assistant", "content": "I will."})
    for index in range(3):
        await append_camera(h, index, color="blue", timestamped=timestamped)
    assert len(h.session.history) == 7
    await wait_until(lambda: bool(auxiliary_submissions(h)))
    first = auxiliary_submissions(h)[0]
    await deliver_summary(h, first, "A red square was visible in the earlier image.")
    await wait_until(lambda: h.runner.model_state.history_policy_state.visual.covered == 1)
    assert not h.runner.memory._pending_user_items
    assert not h.session.active_response_id


@pytest.mark.asyncio
@pytest.mark.parametrize("with_image", [False, True])
async def test_camera_traffic_does_not_clear_a_pending_question(history_session, with_image):
    h = history_session
    content = [{"type": "input_text", "text": "What color is this?"}]
    if with_image:
        url = image_message()["content"][0]["image_url"]["url"]
        content.append({"type": "input_image", "image_url": url})
    await h.run(CreateItem(item={"id": "question", "type": "message", "role": "user", "content": content}))
    await h.run(camera_item(1))
    await asyncio.sleep(0)
    assert "question" in h.runner.memory._pending_user_items
    assert "camera-1" not in h.runner.memory._pending_user_items
    assert await h.runner.plugin._history_runtime.prepare(h.runner.model_state.history_policy_state) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("system,question", [(False, False), (True, False), (False, True), (True, True)])
async def test_response_after_camera_only_history_is_fully_processed(history_session, system, question):
    h = history_session
    owner = runtime(compression_trigger_tokens=32)
    owner.max_images = 1
    h.runner.plugin._history_runtime = owner
    await append_camera(h, 0, integer_time=True)
    await wait_until(lambda: bool(auxiliary_submissions(h)))
    await deliver_summary(h, auxiliary_submissions(h)[0], "A red square.")
    state = h.runner.model_state.history_policy_state
    await wait_until(lambda: state.processed == 1)
    instruction = " ".join(["Describe the score."] * 8)
    if system:
        content = [{"type": "input_text", "text": instruction}]
        await h.run(CreateItem(item={"id": "rules", "type": "message", "role": "system", "content": content}))
        await wait_until(lambda: len(auxiliary_submissions(h)) == 2)
        await deliver_summary(h, auxiliary_submissions(h)[1], "The user requested a description.")
        await wait_until(lambda: state.processed == 2)
    if question:
        content = [{"type": "input_text", "text": "What is visible?"}]
        await h.run(CreateItem(item={"id": "ask", "type": "message", "role": "user", "content": content}))
    await h.run(CreateResponse())
    foreground = [item for item in h.port.submissions if item not in auxiliary_submissions(h)]
    assert len(foreground) == 1
    prompt = foreground[0].prompt
    (frame,) = prompt["multi_modal_data"]["image"]
    assert frame.getpixel((0, 0)) == (255, 0, 0)
    if system:
        assert instruction in prompt["prompt"]
    if question:
        assert "What is visible?" in prompt["prompt"]


@pytest.mark.asyncio
async def test_pending_tool_result_survives_camera_compression(monkeypatch):
    h = await open_qwen(extra_body={"function_call_interrupt_policy": "keep"})
    try:
        owner = h.runner.plugin._history_runtime = runtime(max_model_len=8192)
        owner.max_images = 32
        h.runner.plugin.supports_auxiliary_requests = True
        await append_camera(h, 0)
        await _publish_call(h, "call-red", name="lookup", arguments='{"key":"red"}')
        for i in range(1, 9):
            await append_camera(h, i, color="blue")
        await wait_until(lambda: bool(auxiliary_submissions(h)))
        await deliver_summary(h, auxiliary_submissions(h)[0], "The first frame was red.")
        state = h.runner.model_state.history_policy_state
        assert state.visual.covered == 1

        item = normalize_conversation_item({"type": "function_call_output", "call_id": "call-red", "output": "code-73"})
        await h.run(CreateItem(item=item))
        assert h.runner.tool_calls.record("call-red").state is ToolCallState.ACCEPTED
        assert not h.session.runtime_config.get("qwen_tool_turns_inflight")
        (waiting,) = h.session.runtime_config["qwen_tool_turns"]
        with monkeypatch.context() as patch:
            patch.setattr(owner, "max_model_len", 128)
            events = await h.run(CreateResponse())
            assert any(event.type == "error" and event.code == "input_capacity_exceeded" for event in events)
            assert h.session.runtime_config["qwen_tool_turns"] == [waiting]
            assert not h.session.runtime_config.get("qwen_tool_turns_inflight")

        await h.run(CreateResponse())
        prompt = h.port.submissions[-1].prompt
        messages = json.loads(prompt["prompt"])
        assert prompt["prompt"].count("code-73") == 1
        assert "The first frame was red." in messages[0]["content"]
        assert messages[1]["tool_calls"][0]["id"] == messages[2]["tool_call_id"] == "call-red"
        assert messages[2]["content"] == waiting["exchange"].output == "code-73"
        assert {"type": "text", "text": "<1.000 seconds>"} in messages[3]["content"]
        assert len(prompt["multi_modal_data"]["image"]) == 8
        assert not h.session.runtime_config.get("qwen_tool_turns")
        (inflight,) = h.session.runtime_config["qwen_tool_turns_inflight"]
        assert inflight["response_id"] == h.session.active_response_id
        assert inflight["exchange"] == waiting["exchange"]
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
async def test_late_tool_result_after_all_dialogue_compressed():
    h = await open_qwen(
        modalities=["text"],
        playback_commit_policy="commit_all_on_done",
        extra_body={"function_call_interrupt_policy": "keep"},
    )
    try:
        h.runner.plugin._history_runtime = runtime(max_model_len=8192, recent_messages=1)
        h.runner.plugin.supports_auxiliary_requests = True
        await append_camera(h, 0)
        await _publish_call(h, "call-red", name="lookup", arguments='{"key":"red"}')
        item = {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "How are you?"}]}
        await h.run(CreateItem(item=normalize_conversation_item(item)))
        await h.run(CreateResponse())
        rid = h.port.submissions[-1].context.request_id
        await h.deliver_and_settle(tts_output(rid, samples=0, text="Fine.", finished=True), stage_id=0)
        await h.deliver_and_settle(tts_output(rid, samples=0, text="", finished=True), stage_id=2)

        state = h.runner.model_state.history_policy_state
        for i in range(2):
            if state.processed == len(h.session.history):
                break
            await wait_until(lambda: len(auxiliary_submissions(h)) > i)
            await deliver_summary(h, auxiliary_submissions(h)[i], "The frame was red. The user said hello.")
        assert state.processed == len(h.session.history) == 3
        assert state.summary and state.visual.covered == 1

        result = {"type": "function_call_output", "call_id": "call-red", "output": "code-73"}
        await h.run(CreateItem(item=normalize_conversation_item(result)))
        assert h.runner.tool_calls.record("call-red").state is ToolCallState.ACCEPTED
        (waiting,) = h.session.runtime_config["qwen_tool_turns"]
        assert waiting["exchange"].source_id in state.snapshot.source_ids
        previous = len(h.port.submissions)
        events = await h.run(CreateResponse())
        assert not [(e.code, e.message) for e in events if e.type == "error"]
        assert len(h.port.submissions) == previous + 1
        assert h.port.submissions[-1].prompt["prompt"].count("code-73") == 1
    finally:
        await h.manager.shutdown()
