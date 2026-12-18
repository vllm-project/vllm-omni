# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Camera bursts can leave headroom for intact dialogue between visual folds."""

import json

import pytest

from tests.model_executor.models.qwen3_omni.test_history_multimodal import image_message
from tests.model_executor.models.qwen3_omni.test_history_policy import (
    audio_message,
    completion,
    runtime,
    sync_history,
    text_history,
)
from vllm_omni.engine.duplex.session.visual_history import VisualWork
from vllm_omni.model_executor.models.qwen3_omni.duplex.history_policy import HistoryLimits

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def camera(index: int) -> dict:
    message = image_message("blue" if index % 2 else "red")
    message["content"].insert(0, {"type": "text", "text": f"<{index}.000 seconds>"})
    return message


def test_visual_tail_is_optional_and_requires_a_larger_trigger():
    assert HistoryLimits().keep_recent_image_tokens is None
    assert HistoryLimits(compression_trigger_tokens=500, keep_recent_image_tokens=200).keep_recent_image_tokens == 200
    for trigger, target in [(None, 100), (100, 100), (100, 101), (100, 0), (100, -1), (100, True)]:
        with pytest.raises(ValueError, match="keep_recent_image_tokens"):
            HistoryLimits(compression_trigger_tokens=trigger, keep_recent_image_tokens=target)


@pytest.mark.asyncio
async def test_camera_burst_retains_short_qa_across_dialogue_chunk_boundary():
    owner = runtime(compression_trigger_tokens=1200, keep_recent_image_tokens=350, dialogue_input_tokens_per_summary=32)
    owner.max_images = 100
    state = owner.create_state()
    qa = [
        {"role": "user", "content": "Which player served the ball first?"},
        {"role": "assistant", "content": "The player in the white shirt."},
    ]
    frames = [camera(i) for i in range(10)]
    sync_history(state, [*qa, *frames[:5]])
    assert await owner.prepare(state) is None
    sync_history(state, [*qa, *frames])
    request = await owner.prepare(state)
    assert isinstance(request.model_source, VisualWork)
    assert len(request.prompt["multi_modal_data"]["image"]) == 8
    assert not state.processed
    assert owner.apply(state, request, completion("Two players are on the court."))
    assert owner.policy_for(state, state.history, state.snapshot.history_revision) is None
    sync_history(state, [*qa, *frames, camera(10)])
    assert await owner.prepare(state) is None
    assert not state.summary
    history = [*qa, *frames, camera(10), {"role": "user", "content": "What did that player do next?"}]
    sync_history(state, history)
    prompt = owner.build_foreground(owner.foreground(state, {}), {}, 64)
    assert len(prompt["multi_modal_data"]["image"]) == 3
    text = prompt["prompt"]
    assert "Two players" in text and "white shirt" in text and "served the ball first" in text
    assert "<7.000 seconds>" not in text and "<8.000 seconds>" in text
    assert "Original image from" not in text
    assert len(state.history) == len(history)
    assert [m["role"] for m in json.loads(text)][-2:] == ["assistant", "user"]


@pytest.mark.asyncio
async def test_visual_tail_preserves_current_and_ignores_failed_candidates():
    owner = runtime(
        compression_trigger_tokens=1200, keep_recent_image_tokens=350, dialogue_input_tokens_per_summary=250
    )
    owner.max_images = 100
    state = owner.create_state()
    history = [camera(i) for i in range(10)]
    current = image_message("green")
    current["content"].append({"type": "text", "text": "Which one?"})
    history.append(current)
    sync_history(state, history)
    request = await owner.prepare(state)
    assert isinstance(request.model_source, VisualWork)
    assert not owner.apply(state, request, completion("fragment", reason="length"))
    assert not state.visual.covered
    before = owner.build_foreground(owner.foreground(state, {}), {}, 64)
    assert len(before["multi_modal_data"]["image"]) == 11
    retry = await owner.prepare(state)
    assert owner.apply(state, retry, completion("Two players."))
    after = owner.build_foreground(owner.foreground(state, {}), {}, 64)
    assert len(after["multi_modal_data"]["image"]) == 11 - state.visual.covered
    assert after["multi_modal_data"]["image"][-1].getpixel((0, 0)) == (0, 128, 0)
    assert "Which one?" in after["prompt"]
    history[0] = camera(100)
    sync_history(state, history)
    assert not state.visual.covered
    restored = owner.build_foreground(owner.foreground(state, {}), {}, 64)
    assert len(restored["multi_modal_data"]["image"]) == 11
    assert "Two players." not in restored["prompt"]


@pytest.mark.asyncio
async def test_small_tail_keeps_the_most_recent_observation_for_a_camera_only_response():
    owner = runtime(compression_trigger_tokens=220, keep_recent_image_tokens=1, dialogue_input_tokens_per_summary=200)
    state = owner.create_state()
    sync_history(state, [camera(0), camera(1)])
    request = await owner.prepare(state)
    assert owner.apply(state, request, completion("First frame is red."))
    context = owner.foreground(state, {})
    assert state.visual.covered == 1
    assert len(owner.build_foreground(context, {}, 64)["multi_modal_data"]["image"]) == 1


@pytest.mark.asyncio
async def test_old_image_does_not_block_fixed_dialogue_batch():
    owner = runtime(compression_trigger_tokens=800, dialogue_input_tokens_per_summary=1024, max_model_len=16384)
    state = owner.create_state()
    history = [image_message(), {"role": "assistant", "content": "OK"}, *text_history(48)]
    sync_history(state, history)
    visual = await owner.prepare(state)
    assert visual is not None and isinstance(visual.model_source, VisualWork)
    assert owner.apply(state, visual, completion("A red object."))
    assert state.visual.covered == 1
    dialogue = await owner.prepare(state)
    assert dialogue is not None and not isinstance(dialogue.model_source, VisualWork)
    assert owner.apply(state, dialogue, completion("Earlier conversation."))
    assert state.processed > 2


@pytest.mark.asyncio
async def test_text_dominates_after_camera_compression():
    owner = runtime(
        compression_trigger_tokens=800, keep_recent_image_tokens=350, dialogue_input_tokens_per_summary=1024
    )
    state = owner.create_state()
    history = [camera(0), *text_history(48), {"role": "user", "content": "New question"}]
    sync_history(state, history)
    request = await owner.prepare(state)
    assert request is not None and isinstance(request.model_source, VisualWork)
    assert owner.apply(state, request, completion("Red object."))
    dialogue = await owner.prepare(state)
    assert dialogue is not None and not isinstance(dialogue.model_source, VisualWork)
    assert "New question" not in dialogue.prompt["prompt"]
    assert "seconds>" not in dialogue.prompt["prompt"]
    assert owner.apply(state, dialogue, completion("Remember the previous messages."))
    assert "New question" in owner.build_foreground(owner.foreground(state, {}), {}, 64)["prompt"]


@pytest.mark.asyncio
async def test_audio_pressure_below_the_token_trigger_keeps_priority():
    owner = runtime(
        compression_trigger_tokens=6000,
        keep_recent_image_tokens=200,
        dialogue_input_tokens_per_summary=256,
        audio_summary_trigger_bytes=10,
    )
    state = owner.create_state()
    message, payload = audio_message(0)
    state.retain([((message["content"],), payload)], owner.limits)
    sync_history(state, [message, {"role": "assistant", "content": "heard"}, *[camera(i) for i in range(4)]])
    req = await owner.prepare(state)
    assert req is not None and not isinstance(req.model_source, VisualWork)
    assert len(req.prompt["multi_modal_data"]["audio"]) == 1


@pytest.mark.asyncio
async def test_partial_and_damaged_camera_inputs_keep_their_markers():
    owner = runtime(
        compression_trigger_tokens=650,
        keep_recent_image_tokens=170,
        dialogue_input_tokens_per_summary=256,
        max_images_per_summary=2,
    )
    state = owner.create_state()
    history = [camera(i) for i in range(5)]
    history[0]["content"][1]["image_url"]["url"] = "data:image/png;base64,YnJva2Vu"
    history[1]["content"].append(image_message("blue")["content"][0])
    sync_history(state, history)
    request = await owner.prepare(state)
    assert owner.apply(state, request, completion("A blue object."))
    prompt = owner.build_foreground(owner.foreground(state, {}), {}, 64)
    assert not state.visual.covered_image(0, 1)
    assert not state.visual.covered_image(1, 0)
    assert state.visual.covered_image(1, 1)
    assert not state.visual.covered_image(1, 2)
    assert not state.visual.covered_image(4, 1)
    assert "image decoding failed" in prompt["prompt"]
    assert "<1.000 seconds>" in prompt["prompt"]
    assert "Original image from source message 2 omitted" in prompt["prompt"]
    assert len(prompt["multi_modal_data"]["image"]) == 4


@pytest.mark.asyncio
async def test_deleting_later_text_restores_a_covered_camera_as_the_latest_input():
    owner = runtime(compression_trigger_tokens=220, keep_recent_image_tokens=1, dialogue_input_tokens_per_summary=200)
    state = owner.create_state()
    first = camera(0)
    sync_history(state, [first, *text_history(12)])
    request = await owner.prepare(state)
    assert owner.apply(state, request, completion("The first frame was red."))
    sync_history(state, [first])
    assert state.visual.covered == 1
    prompt = owner.build_foreground(owner.foreground(state, {}), {}, 64)
    assert len(prompt["multi_modal_data"]["image"]) == 1
    assert "<0.000 seconds>" in prompt["prompt"]
