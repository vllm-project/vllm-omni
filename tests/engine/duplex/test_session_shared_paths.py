# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Session paths every duplex model shares, driven with the real plugin of each.

The plugin hooks on these paths (instruction updates, image items, epoch
restarts, input clearing and closing) have defaults for models that do not
override them. A model that relies on the defaults must not notice the hooks.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from tests.engine.duplex.test_session_runner import (
    Harness,
    append_audio,
    close_harness,
    open_harness,
    tts_output,
    types,
)
from tests.engine.duplex.test_session_runner_personaplex import (
    _fake_prefill,  # noqa: F401  (autouse fixture: PersonaPlex opens without its weights)
    code2wav_output,
    open_personaplex_harness,
)
from tests.engine.duplex.test_session_runner_personaplex import frame as personaplex_frame
from tests.model_executor.models.joyai_vl_interaction.test_duplex_plugin import frame as camera_frame
from tests.model_executor.models.joyai_vl_interaction.test_duplex_plugin import open_joyai
from tests.model_executor.models.qwen3_omni.test_duplex_plugin import open_qwen
from vllm_omni.engine.duplex import commands
from vllm_omni.model_executor.models.personaplex.duplex.config import FRAME_SIZE

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

MODELS = ["minicpmo", "qwen3_omni", "personaplex", "joyai"]
TURN_BASED = {"qwen3_omni", "joyai"}
IMAGE_MODELS = ["qwen3_omni", "joyai"]


async def open_model(model: str) -> Harness:
    if model == "minicpmo":
        return await open_harness()
    if model == "qwen3_omni":
        return await open_qwen(instructions="Be brief.")
    if model == "personaplex":
        return await open_personaplex_harness()
    return await open_joyai()


def input_unit(model: str) -> commands.AppendAudio:
    if model == "joyai":
        return commands.AppendAudio(video_frames=(camera_frame(),))
    if model == "personaplex":
        return personaplex_frame()
    return append_audio()


def partial_input(model: str, *, speech: bool) -> commands.AppendAudio:
    """Input that stays in the buffer: less than one unit, or not committed yet.

    Speech interrupts a running response by itself on some models. Silence does
    not, but Qwen3-Omni does not buffer it.
    """
    value = 0.05 if speech else 0.0
    if model == "joyai":
        return commands.AppendAudio(video_frames=(camera_frame(),))
    if model == "personaplex":
        return replace(personaplex_frame(FRAME_SIZE // 2, value=value), is_speech=speech)
    return append_audio(samples=8000, value=value, is_speech=speech)


async def start_response(h: Harness, model: str) -> str:
    """Send one unit and get a response going; return the stage request that renders it."""
    await h.run(input_unit(model))
    if model in TURN_BASED:
        await h.run(commands.Commit(final=True, create_response=True))
    request_id = h.port.submissions[-1].context.request_id
    if model == "minicpmo":
        await h.deliver_and_settle(tts_output(request_id, text="hello", epoch=h.session.epoch), stage_id=1)
    elif model == "personaplex":
        await h.deliver_and_settle(code2wav_output(request_id, samples=FRAME_SIZE, text="hello"), stage_id=1)
    assert h.session.active_response_id is not None
    return request_id


def image_item(item_id: str, images: int = 1) -> commands.CreateItem:
    part = {"type": "input_image", "image_url": f"data:image/png;base64,{camera_frame()}"}
    return commands.CreateItem(
        item={"id": item_id, "type": "message", "role": "user", "content": [part] * images}, event_id=f"evt-{item_id}"
    )


def errors(events: list) -> list[str]:
    return [event.code for event in events if event.type == "error"]


@pytest.mark.asyncio
@pytest.mark.parametrize("model", MODELS)
async def test_instructions_are_fixed_once_the_context_is_locked(model: str) -> None:
    h = await open_model(model)
    try:
        await start_response(h, model)
        assert h.runner.model_state.context_locked
        before, submitted = h.session.config.instructions, len(h.port.submissions)

        events = await h.run(commands.UpdateSession(patch={"instructions": "changed"}, event_id="evt-upd"))

        assert types(events) == ["error"]
        assert events[0].code == "instructions_update_unsupported"
        assert events[0].related_event_id == "evt-upd"
        assert h.session.config.instructions == before
        # Sending the same instructions again is not a change.
        assert not errors(await h.run(commands.UpdateSession(patch={"instructions": before})))
        assert len(h.port.submissions) == submitted
    finally:
        await close_harness(h)


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", ["count", "bytes"])
@pytest.mark.parametrize("model", IMAGE_MODELS)
async def test_images_over_the_history_limit_are_refused_until_one_is_deleted(monkeypatch, model: str, limit) -> None:
    h = await open_model(model)
    size = len(f"data:image/png;base64,{camera_frame()}")
    limits = (2, 100 * size) if limit == "count" else (100, 2 * size)
    monkeypatch.setattr(h.runner.plugin, "image_history_limits", lambda: limits)
    try:
        assert errors(await h.run(image_item("both", images=2))) == []
        history = h.session.history
        submitted = len(h.port.submissions)

        assert errors(await h.run(image_item("third"))) == ["input_backpressure"]
        assert h.session.history == history

        assert errors(await h.run(commands.DeleteItem(item_id="both"))) == []
        assert errors(await h.run(image_item("third"))) == []
        assert len(h.session.history) == 1
        assert len(h.port.submissions) == submitted, "an image item is context, not input"
    finally:
        await close_harness(h)


@pytest.mark.asyncio
async def test_the_default_image_limit_admits_eight() -> None:
    h = await open_model("joyai")
    try:
        assert errors(await h.run(image_item("eight", images=8))) == []
        assert errors(await h.run(image_item("ninth"))) == ["input_backpressure"]
    finally:
        await close_harness(h)


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["minicpmo", "personaplex"])
async def test_images_are_refused_by_a_model_without_image_input(model: str) -> None:
    h = await open_model(model)
    try:
        assert errors(await h.run(image_item("image"))) == ["unsupported"]
        assert not h.session.history
    finally:
        await close_harness(h)


@pytest.mark.asyncio
@pytest.mark.parametrize("command", [commands.CancelResponse(), commands.CancelInput()], ids=["response", "input"])
@pytest.mark.parametrize("model", MODELS)
async def test_a_cancel_aborts_the_request_and_the_next_input_opens_a_new_one(model: str, command) -> None:
    h = await open_model(model)
    try:
        request_id = await start_response(h, model)
        response_id = h.session.active_response_id
        epoch = h.session.epoch

        events = await h.run(command)

        assert not errors(events)
        assert h.session.epoch == epoch + 1
        assert ([request_id], True) in h.port.cleanups
        (done,) = [event for event in events if event.type == "response.done"]
        assert done.to_realtime()["response"]["id"] == response_id
        assert done.to_realtime()["response"]["status"] == "cancelled"
        # Output the old request still had in flight belongs to nobody.
        late = await h.deliver_and_settle(tts_output(request_id, text="late", epoch=epoch), stage_id=1, epoch=epoch)
        assert not [event for event in late if event.type.endswith(".delta")]

        assert await start_response(h, model) != request_id
        assert not errors(h.events)
    finally:
        await close_harness(h)


@pytest.mark.asyncio
@pytest.mark.parametrize("command", [commands.CancelInput(), commands.ClearInput()], ids=["cancel", "clear"])
@pytest.mark.parametrize("model", MODELS)
async def test_buffered_input_can_be_dropped(model: str, command) -> None:
    h = await open_model(model)
    try:
        await h.run(partial_input(model, speech=True))
        assert h.session.pending_input_bytes > 0
        events = await h.run(command)
        assert "input_audio_buffer.cleared" in types(events) and not errors(events)
        assert h.session.pending_input_bytes == 0
        assert not h.runner.model_state.audio_buffer.has_pending()
        assert h.port.submissions == []
    finally:
        await close_harness(h)


@pytest.mark.asyncio
@pytest.mark.parametrize("model", MODELS)
async def test_clear_leaves_the_running_response_alone(model: str) -> None:
    h = await open_model(model)
    try:
        request_id = await start_response(h, model)
        response_id, epoch = h.session.active_response_id, h.session.epoch
        await h.run(partial_input(model, speech=False))
        submitted = len(h.port.submissions)

        events = await h.run(commands.ClearInput())

        assert types(events) == ["input_audio_buffer.cleared"]
        assert h.session.pending_input_bytes == 0
        assert not h.runner.model_state.audio_buffer.has_pending()
        assert (h.session.active_response_id, h.session.epoch) == (response_id, epoch)
        assert len(h.port.submissions) == submitted
        assert ([request_id], True) not in h.port.cleanups
    finally:
        await close_harness(h)


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ["client", "backpressure", "lease"])
@pytest.mark.parametrize("model", MODELS)
async def test_a_close_in_the_middle_of_a_response_aborts_it_at_once(model: str, how: str) -> None:
    h = await open_model(model)
    try:
        request_id = await start_response(h, model)
        response_id, epoch = h.session.active_response_id, h.session.epoch
        await h.run(partial_input(model, speech=False))
        submitted = len(h.port.submissions)
        invalidated = []
        invalidate = h.manager.invalidate_output

        def record(session_id, response, *, through_epoch):
            invalidated.append((response, through_epoch))
            return invalidate(session_id, response, through_epoch=through_epoch)

        h.manager.invalidate_output = record
        closed = "session.closed"
        if how == "client":
            events = await h.run(commands.CloseSession(reason="client_close"))
        elif how == "backpressure":
            h.manager.close_from_runner(h.runner, "output_backpressure")
            events = await h.settle()
        else:
            closed = "session.expired"
            assert await h.manager.reap_expired(now=h.session.lease.last_activity + 1e6) == 1
            events = await h.settle()

        # No drain: buffered input is not rendered and undelivered output is dropped.
        assert types(events)[-1] == closed
        assert h.manager.runners == {}
        assert len(h.port.submissions) == submitted
        assert ([request_id], True) in h.port.cleanups
        if how != "lease":
            assert (response_id, epoch) in invalidated
    finally:
        await close_harness(h)


@pytest.mark.asyncio
@pytest.mark.parametrize("model", MODELS)
async def test_a_refused_append_reports_the_failure_and_still_closes(model: str) -> None:
    h = await open_model(model)
    try:
        h.port.fail_submit = RuntimeError("stage refused the append")
        await h.run(input_unit(model))
        if model in TURN_BASED:
            await h.run(commands.Commit(final=True, create_response=True))
        assert "runtime_append_failed" in errors(h.events)
        assert not h.runner.model_state.context_locked
        events = await h.run(commands.CloseSession(reason="client_close"))
        assert types(events)[-1] == "session.closed"
        assert h.manager.runners == {}
    finally:
        await close_harness(h)


@pytest.mark.asyncio
@pytest.mark.parametrize("model", MODELS)
async def test_kv_reset_is_refused_by_models_without_it(model: str) -> None:
    h = await open_model(model)
    try:
        request_id = await start_response(h, model)
        response_id, submitted = h.session.active_response_id, len(h.port.submissions)
        events = await h.run(commands.ResetKV(event_id="evt-reset"))
        assert types(events) == ["error"]
        assert (events[0].code, events[0].related_event_id) == ("kv_reset_unsupported", "evt-reset")
        assert h.session.active_response_id == response_id
        assert len(h.port.submissions) == submitted
        assert ([request_id], True) not in h.port.cleanups
    finally:
        await close_harness(h)
