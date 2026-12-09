# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exercise camera admission and private summaries through the Qwen runner."""

import asyncio

import pytest

from tests.engine.duplex.test_session_auxiliary import auxiliary_submissions, wait_until
from tests.model_executor.models.qwen3_omni.test_duplex_plugin import open_qwen
from tests.model_executor.models.qwen3_omni.test_history_multimodal import image_message
from tests.model_executor.models.qwen3_omni.test_history_policy import completion, runtime, sync_history
from vllm_omni.engine.duplex.commands import CreateItem, CreateResponse, Heartbeat

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


async def open_history():
    h = await open_qwen()
    h.runner.plugin._history_runtime = runtime(recent_messages=2)
    h.runner.plugin.supports_auxiliary_requests = True
    return h


async def append_camera(h, index):
    url = image_message()["content"][0]["image_url"]["url"]
    previous = h.session.history_revision
    h.submit(
        CreateItem(
            item={
                "id": f"camera-{index}",
                "type": "message",
                "role": "user",
                "content": [
                    {"type": "input_text", "text": f"<{index}.000 seconds>"},
                    {"type": "input_image", "image_url": url},
                ],
            }
        )
    )
    await wait_until(lambda: h.session.history_revision != previous)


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
        url = image_message()["content"][0]["image_url"]["url"]
        h.submit(
            CreateItem(
                item={
                    "id": "future",
                    "type": "message",
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "<1.000 seconds>"},
                        {"type": "input_image", "image_url": url},
                    ],
                }
            )
        )
        await wait_until(lambda: bool(h.port.submissions))
        prompt = h.port.submissions[0].prompt["prompt"]
        assert "<0.000 seconds>" in prompt
        assert "<1.000 seconds>" not in prompt
    finally:
        await h.manager.shutdown()


async def open_running_camera_summary():
    h = await open_history()
    for index in range(4):
        await append_camera(h, index)
    await wait_until(lambda: bool(auxiliary_submissions(h)))
    return h, auxiliary_submissions(h)[0]


@pytest.mark.asyncio
async def test_running_camera_summary_does_not_copy_history_for_each_observation(monkeypatch):
    h, first = await open_running_camera_summary()
    snapshots = []
    original = type(h.session).history_snapshot

    def snapshot(session):
        snapshots.append(session.history_revision)
        return original(session)

    monkeypatch.setattr(type(h.session), "history_snapshot", snapshot)
    try:
        for index in range(4, 20):
            await append_camera(h, index)
        assert len(h.session.history) == 20
        assert snapshots == []
        output = completion("The early frames show a red square.")
        output.request_id = first.context.request_id
        await h.deliver_and_settle(output, stage_id=0, segment_finished=True)
        await wait_until(lambda: h.runner.model_state.history_policy_state.visual.covered > 0)
        assert len(h.runner.model_state.history_policy_state.visual.inputs) == 20
        assert snapshots
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("mutation", ["replace", "delete"])
async def test_deferred_camera_history_rejects_changed_source_at_completion(mutation):
    h, first = await open_running_camera_summary()
    try:
        for index in range(4, 8):
            await append_camera(h, index)
        if mutation == "replace":
            h.session.register_history_item("camera-0", image_message("blue"))
        else:
            h.session.delete_history_item("camera-0")
        output = completion("This stale red-square description must not be published.")
        output.request_id = first.context.request_id
        await h.deliver_and_settle(output, stage_id=0, segment_finished=True)
        memory = h.runner.model_state.history_policy_state
        assert memory.visual.covered == 0
        assert not memory.counts.get("visual_summaries")
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
async def test_real_question_preempts_summary_after_deferred_camera_observations():
    h, first = await open_running_camera_summary()
    try:
        for index in range(4, 8):
            await append_camera(h, index)
        await h.run(
            CreateItem(
                item={
                    "id": "real-question",
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "What color was the square?"}],
                }
            )
        )
        await h.run(CreateResponse())
        await wait_until(lambda: any("auxiliary-" not in item.context.request_id for item in h.port.submissions))
        await wait_until(
            lambda: all(request_id != first.context.request_id for _, request_id in h.session.request_resources)
        )
        assert h.session.active_response_id is not None
        foreground = next(item for item in h.port.submissions if "auxiliary-" not in item.context.request_id)
        assert "<7.000 seconds>" in foreground.prompt["prompt"]
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("boundary", ["close", "epoch"])
async def test_deferred_camera_summary_is_cancelled_at_session_boundary(boundary):
    h, first = await open_running_camera_summary()
    task = h.runner.memory._task
    assert task is not None and not task.done()
    try:
        for index in range(4, 8):
            await append_camera(h, index)
        if boundary == "close":
            await h.manager.shutdown()
            assert (0, first.context.request_id) not in h.session.request_resources
            assert ([first.context.request_id], True) in h.port.cleanups
        else:
            h.session.barge_in()
            await h.run(Heartbeat())
            await wait_until(lambda: ([first.context.request_id], True) in h.port.cleanups)
        assert task.done()
        assert not h.runner.model_state.history_policy_state.visual.covered
    finally:
        await h.manager.shutdown()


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
async def test_timestamped_camera_makes_progress_before_first_question():
    h = await open_history()
    try:
        url = image_message()["content"][0]["image_url"]["url"]
        for index in range(4):
            await h.run(
                CreateItem(
                    item={
                        "id": f"camera-{index}",
                        "type": "message",
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": f"<{index} seconds>"},
                            {"type": "input_image", "image_url": url},
                        ],
                    }
                )
            )
        assert len(h.session.history) == 4
        await wait_until(lambda: bool(auxiliary_submissions(h)))
        first = auxiliary_submissions(h)[0]
        output = completion("A red square appeared in the initial frames.")
        output.request_id = first.context.request_id
        await h.deliver_and_settle(output, stage_id=0, segment_finished=True)
        await wait_until(lambda: h.runner.model_state.history_policy_state.visual.covered > 0)
        assert not h.session.active_response_id
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("timestamped", [False, True])
async def test_camera_items_allow_completed_history_to_make_progress(timestamped):
    h = await open_history()
    try:
        h.session.register_history_item("old-image", image_message())
        h.session.register_history_item("old-answer", {"role": "assistant", "content": "A red square."})
        h.session.register_history_item("old-question", {"role": "user", "content": "Remember its color."})
        h.session.register_history_item("old-answer-2", {"role": "assistant", "content": "I will."})
        url = image_message("blue")["content"][0]["image_url"]["url"]
        for index in range(3):
            content = [{"type": "input_image", "image_url": url}]
            if timestamped:
                content.insert(0, {"type": "input_text", "text": f"<{index:.3f} seconds>"})
            await h.run(
                CreateItem(
                    item={
                        "id": f"camera-{index}",
                        "type": "message",
                        "role": "user",
                        "content": content,
                    }
                )
            )
        assert len(h.session.history) == 7
        await wait_until(lambda: bool(auxiliary_submissions(h)))
        first = auxiliary_submissions(h)[0]
        output = completion("A red square was visible in the earlier image.")
        output.request_id = first.context.request_id
        await h.deliver_and_settle(output, stage_id=0, segment_finished=True)
        await wait_until(lambda: h.runner.model_state.history_policy_state.visual.covered == 1)
        assert not h.runner.memory._pending_user_items
        assert not h.session.active_response_id
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("with_image", [False, True])
async def test_camera_traffic_does_not_clear_a_pending_question(with_image):
    h = await open_history()
    try:
        url = image_message()["content"][0]["image_url"]["url"]
        content = [{"type": "input_text", "text": "What color is this?"}]
        if with_image:
            content.append({"type": "input_image", "image_url": url})
        await h.run(CreateItem(item={"id": "question", "type": "message", "role": "user", "content": content}))
        await h.run(
            CreateItem(
                item={
                    "id": "camera",
                    "type": "message",
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "<1.000 seconds>"},
                        {"type": "input_image", "image_url": url},
                    ],
                }
            )
        )
        await asyncio.sleep(0)
        assert "question" in h.runner.memory._pending_user_items
        assert "camera" not in h.runner.memory._pending_user_items
        assert await h.runner.plugin._history_runtime.prepare(h.runner.model_state.history_policy_state) is None
    finally:
        await h.manager.shutdown()
