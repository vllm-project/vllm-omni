# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Default duplex plugin hooks must preserve non-diffusion session behavior."""

from __future__ import annotations

from dataclasses import replace

import pytest

from tests.engine.duplex.test_session_runner import (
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


@pytest.fixture
async def harness(model):
    if model == "minicpmo":
        h = await open_harness()
    elif model == "qwen3_omni":
        h = await open_qwen(instructions="Be brief.")
    elif model == "personaplex":
        h = await open_personaplex_harness()
    else:
        h = await open_joyai()
    yield h
    await close_harness(h)


def image_item(item_id: str, images: int = 1) -> commands.CreateItem:
    part = {"type": "input_image", "image_url": f"data:image/png;base64,{camera_frame()}"}
    return commands.CreateItem(
        item={"id": item_id, "type": "message", "role": "user", "content": [part] * images}, event_id=f"evt-{item_id}"
    )


def errors(events: list) -> list[str]:
    return [event.code for event in events if event.type == "error"]


@pytest.fixture(params=MODELS)
def model(request):
    return request.param


@pytest.fixture
async def running(harness, model):
    h = harness
    if model == "joyai":
        await h.run(commands.AppendAudio(video_frames=(camera_frame(),)))
    else:
        await h.run(personaplex_frame() if model == "personaplex" else append_audio())
    if model in ("qwen3_omni", "joyai"):
        await h.run(commands.Commit(final=True, create_response=True))
    request_id = h.port.submissions[-1].context.request_id
    if model == "minicpmo":
        await h.deliver_and_settle(tts_output(request_id, text="hello", epoch=h.session.epoch), stage_id=1)
    elif model == "personaplex":
        await h.deliver_and_settle(code2wav_output(request_id, samples=FRAME_SIZE, text="hello"), stage_id=1)
    assert h.session.active_response_id is not None
    return h, request_id


async def test_instructions_are_fixed_once_the_context_is_locked(running):
    h, _ = running
    assert h.runner.model_state.context_locked
    before, submitted = h.session.config.instructions, len(h.port.submissions)
    events = await h.run(commands.UpdateSession(patch={"instructions": "changed"}, event_id="evt-upd"))
    assert types(events) == ["error"]
    assert (events[0].code, events[0].related_event_id) == ("instructions_update_unsupported", "evt-upd")
    assert h.session.config.instructions == before
    assert not errors(await h.run(commands.UpdateSession(patch={"instructions": before})))
    assert len(h.port.submissions) == submitted


async def test_kv_reset_is_refused_by_models_without_it(running):
    h, request_id = running
    response_id, submitted = h.session.active_response_id, len(h.port.submissions)
    events = await h.run(commands.ResetKV(event_id="evt-reset"))
    assert types(events) == ["error"]
    assert (events[0].code, events[0].related_event_id) == ("kv_reset_unsupported", "evt-reset")
    assert h.session.active_response_id == response_id
    assert len(h.port.submissions) == submitted
    assert ([request_id], True) not in h.port.cleanups


@pytest.mark.parametrize(
    ("model", "limit"),
    [("joyai", "default"), ("joyai", "count"), ("joyai", "bytes"), ("qwen3_omni", "count"), ("qwen3_omni", "bytes")],
)
async def test_image_limits_and_delete(harness, monkeypatch, limit):
    h = harness
    count = 8 if limit == "default" else 2
    if limit != "default":
        size = len(f"data:image/png;base64,{camera_frame()}")
        limits = (2, 100 * size) if limit == "count" else (100, 2 * size)
        monkeypatch.setattr(h.runner.plugin, "image_history_limits", lambda: limits)
    submitted = len(h.port.submissions)
    assert not errors(await h.run(image_item("full", images=count)))
    history = h.session.history
    assert errors(await h.run(image_item("extra"))) == ["input_backpressure"]
    assert h.session.history == history
    assert not errors(await h.run(commands.DeleteItem(item_id="full")))
    assert not errors(await h.run(image_item("extra")))
    assert len(h.session.history) == 1
    assert len(h.port.submissions) == submitted


@pytest.mark.parametrize("model", ["minicpmo", "personaplex"])
async def test_images_are_refused_by_a_model_without_image_input(harness):
    assert errors(await harness.run(image_item("image"))) == ["unsupported"]
    assert not harness.session.history


@pytest.mark.parametrize("how", ["client", "backpressure", "lease"])
async def test_close_aborts_without_draining(running, model, how, mocker):
    h, request_id = running
    response_id, epoch = h.session.active_response_id, h.session.epoch
    if model == "joyai":
        pending = commands.AppendAudio(video_frames=(camera_frame(),))
    elif model == "personaplex":
        pending = replace(personaplex_frame(FRAME_SIZE // 2, value=0.0), is_speech=False)
    else:
        pending = append_audio(samples=8000, value=0.0, is_speech=False)
    await h.run(pending)
    submitted = len(h.port.submissions)
    invalidate = mocker.spy(h.manager, "invalidate_output")
    if how == "client":
        events = await h.run(commands.CloseSession(reason="client_close"))
    elif how == "backpressure":
        h.manager.close_from_runner(h.runner, "output_backpressure")
        events = await h.settle()
    else:
        assert await h.manager.reap_expired(now=h.session.lease.last_activity + 1e6) == 1
        events = await h.settle()
    assert types(events)[-1] == ("session.expired" if how == "lease" else "session.closed")
    assert not h.manager.runners
    assert len(h.port.submissions) == submitted
    assert ([request_id], True) in h.port.cleanups
    if how != "lease":
        invalidate.assert_any_call(h.session.session_id, response_id, through_epoch=epoch)
