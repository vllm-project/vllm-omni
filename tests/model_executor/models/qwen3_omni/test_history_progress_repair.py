# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Observed summary failures must change the next attempt without losing sources."""

import pytest

from tests.model_executor.models.qwen3_omni.test_history_multimodal import image_message
from tests.model_executor.models.qwen3_omni.test_history_policy import completion, runtime, sync_history, text_history
from tests.model_executor.models.qwen3_omni.test_history_visual_failures import state_for

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.asyncio
async def test_truncated_visual_batch_retries_a_smaller_prefix_and_preserves_remaining_images():
    owner = runtime(recent_messages=2, visual_chunk_images=8, model_context_tokens=16384)
    state = state_for(owner)
    history = []
    for index in range(8):
        message = image_message()
        message["content"].insert(0, {"type": "text", "text": f"<{index:.6f} seconds>"})
        history.append(message)
    history.extend(text_history(4))
    sync_history(state, history)
    request = await owner.prepare(state)
    assert request.model_source.source.kind == "frames"
    original_ids = request.model_source.source.covered_ids
    assert len(original_ids) == 8
    assert not owner.apply(state, request, completion("repeated scene description", "length"))
    assert state.visual.covered == 0
    retry = await owner.prepare(state)
    retry_ids = retry.model_source.source.covered_ids
    assert 0 < len(retry_ids) < len(original_ids)
    assert retry_ids == original_ids[: len(retry_ids)]
    assert owner.apply(state, retry, completion("A person puts a red cup on a shelf."))
    assert state.visual.covered == len(retry_ids)
    remaining = await owner.prepare(state)
    assert remaining.model_source.source.covered_ids[0] == original_ids[len(retry_ids)]


@pytest.mark.asyncio
async def test_dialogue_compressor_excludes_already_summarized_camera_scaffolding():
    owner = runtime(recent_messages=2, model_context_tokens=16384)
    state = state_for(owner)
    message = image_message()
    message["content"].insert(0, {"type": "text", "text": "<10.000000 seconds>"})
    history = [
        message,
        {"role": "user", "content": "Remember that my budget is 3000."},
        {"role": "assistant", "content": "Your budget is 3000."},
        *text_history(4),
    ]
    sync_history(state, history)
    visual = await owner.prepare(state)
    assert visual.model_source.source.kind == "frames"
    assert owner.apply(state, visual, completion("A person holds a red cup."))
    dialogue = await owner.prepare(state)
    assert dialogue is not None
    prompt = dialogue.prompt["prompt"]
    assert "budget is 3000" in prompt
    assert "Original image from source" not in prompt
    assert "<10.000000 seconds>" not in prompt


@pytest.mark.asyncio
async def test_visual_summary_preserves_source_video_time_in_its_input():
    owner = runtime(recent_messages=2)
    state = state_for(owner)
    message = image_message()
    message["content"].insert(0, {"type": "text", "text": "<123.000000 seconds>"})
    sync_history(state, [message, *text_history(4)])
    request = await owner.prepare(state)
    assert "123.000000 seconds" in request.prompt["prompt"]


@pytest.mark.asyncio
async def test_recent_token_target_keeps_original_visual_tail_after_compression():
    owner = runtime(recent_tokens=1000, chunk_tokens=3328, visual_chunk_images=100, model_context_tokens=65536)
    owner.max_images = 100
    state = state_for(owner)
    history = []
    for index in range(20):
        message = image_message()
        message["content"].insert(0, {"type": "text", "text": f"<{index:.6f} seconds>"})
        history.append(message)
    sync_history(state, [*history, *text_history(4)])
    request = await owner.prepare(state)
    assert request.model_source.source.kind == "frames"
    assert len(request.model_source.source.covered_ids) <= 16
    assert owner.apply(state, request, completion("Earlier images show a red cup."))
    context = owner.foreground(state, {"type": "conversation"})
    assert sum(len(group.images) for group in context.groups) >= 4


@pytest.mark.asyncio
@pytest.mark.parametrize(("recent_tokens", "retained"), [(1000, 6), (7680, 15)])
async def test_image_pressure_keeps_recent_images_when_older_images_can_resolve_it(recent_tokens, retained):
    owner = runtime(recent_tokens=recent_tokens, chunk_tokens=3328, visual_chunk_images=100, model_context_tokens=65536)
    owner.max_images = 16
    state = state_for(owner)
    images = []
    for index in range(20):
        message = image_message()
        message["content"].insert(0, {"type": "text", "text": f"<{index:.6f} seconds>"})
        images.append(message)
    sync_history(state, [*images, *text_history(4)])
    request = await owner.prepare(state)
    assert request.model_source.source.kind == "frames"
    assert len(request.model_source.source.covered_ids) <= 20 - retained
    assert owner.apply(state, request, completion("Earlier images show a red cup."))
    context = owner.foreground(state, {"type": "conversation"})
    assert sum(len(group.images) for group in context.groups) >= retained


@pytest.mark.asyncio
async def test_camera_only_dialogue_prefix_advances_using_its_published_visual_evidence():
    owner = runtime(recent_messages=1)
    state = state_for(owner)
    images = [image_message(), image_message()]
    for index, image in enumerate(images):
        image["content"].insert(0, {"type": "text", "text": f"<{index} seconds>"})
    sync_history(state, [*images, {"role": "system", "content": "recent update"}])
    visual = await owner.prepare(state)
    assert owner.apply(state, visual, completion("A red cup."))
    assert await owner.prepare(state) is None
    assert state.processed == 2
    assert state.summary == ""
    assert state.visual.covered == 2
    assert state.counts["planned_requests"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("visual", [False, True])
async def test_truncation_feedback_wakes_a_changed_plan_without_waiting_for_new_input(visual):
    owner = runtime(recent_messages=2)
    state = state_for(owner)
    history = [image_message(), image_message()] if visual else []
    sync_history(state, [*history, *text_history(8)])
    request = await owner.prepare(state)
    before = owner.policy_for(state, state.history).source_key
    assert not owner.apply(state, request, completion("unfinished", "length"))
    after = owner.policy_for(state, state.history).source_key
    assert after != before


@pytest.mark.asyncio
async def test_repeated_length_failures_are_bounded_without_publishing_or_discarding_sources():
    owner = runtime(recent_messages=2)
    state = state_for(owner)
    sync_history(state, [image_message(), *text_history(4)])
    for _ in range(8):
        request = await owner.prepare(state)
        assert request is not None
        assert not owner.apply(state, request, completion("unfinished", "length"))
    assert await owner.prepare(state) is None
    assert state.visual.covered == 0
    assert len(state.visual.memory.pending) == 1
    assert state.counts["stalled_summaries"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("mutation", ["edit", "delete"])
async def test_stalled_dialogue_recovers_when_a_nonfirst_source_changes(mutation):
    owner = runtime(recent_messages=2, chunk_messages=4)
    state = state_for(owner)
    history = text_history(8)
    sync_history(state, history)
    first_source = state.sources[0]
    for _ in range(8):
        request = await owner.prepare(state)
        assert request is not None and request.model_source.end > 1
        assert not owner.apply(state, request, completion("unfinished", "length"))
    assert owner.policy_for(state, history) is None
    assert await owner.prepare(state) is None
    if mutation == "edit":
        history[1] = {"role": "assistant", "content": "A corrected earlier answer."}
    else:
        del history[1]
    sync_history(state, history)
    assert state.sources[0] == first_source
    assert owner.policy_for(state, history) is not None
    request = await owner.prepare(state)
    assert request is not None
    assert request.sampling_params.repetition_penalty == 1.0
    assert owner.apply(state, request, completion("Memory of the corrected dialogue."))


@pytest.mark.asyncio
async def test_unrelated_append_does_not_reset_a_stalled_dialogue_batch():
    owner = runtime(recent_messages=2, chunk_messages=4)
    state = state_for(owner)
    history = text_history(8)
    sync_history(state, history)
    for _ in range(8):
        request = await owner.prepare(state)
        assert request is not None
        assert not owner.apply(state, request, completion("unfinished", "length"))
    retry = state.compression_retry
    history.append({"role": "system", "content": "Unrelated later update."})
    sync_history(state, history)
    assert state.compression_retry == retry
    assert owner.policy_for(state, history) is None
    assert await owner.prepare(state) is None
