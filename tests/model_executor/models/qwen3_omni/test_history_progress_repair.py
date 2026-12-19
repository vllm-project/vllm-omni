# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Observed summary failures must change the next attempt without losing sources."""

from dataclasses import replace

import pytest

from tests.model_executor.models.qwen3_omni.test_history_multimodal import image_message
from tests.model_executor.models.qwen3_omni.test_history_policy import completion, runtime, sync_history, text_history
from tests.model_executor.models.qwen3_omni.test_history_visual_failures import state_for
from vllm_omni.engine.duplex.plugin import DuplexInputCapacityError
from vllm_omni.model_executor.models.qwen3_omni.duplex.history_runtime import MAX_COMPRESSION_ATTEMPTS

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def camera_frames(count):
    frames = [image_message() for _ in range(count)]
    for index, frame in enumerate(frames):
        frame["content"].insert(0, {"type": "text", "text": f"<{index:.6f} seconds>"})
    return frames


@pytest.mark.asyncio
async def test_truncated_visual_batch_retries_a_smaller_prefix_and_preserves_remaining_images():
    owner = runtime(recent_messages=2, max_images_per_summary=8, max_model_len=16384)
    state = state_for(owner)
    history = camera_frames(8)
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
    owner = runtime(recent_messages=2, max_model_len=16384)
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
@pytest.mark.parametrize(
    ("max_images", "compression_trigger_tokens", "retained"),
    [
        pytest.param(100, 1000, 4, id="token-pressure"),
        pytest.param(16, 1000, 6, id="image-and-token-pressure"),
        pytest.param(16, 7680, 15, id="image-pressure"),
    ],
)
async def test_recent_visual_retention(max_images, compression_trigger_tokens, retained):
    owner = runtime(
        compression_trigger_tokens=compression_trigger_tokens,
        dialogue_input_tokens_per_summary=3328,
        max_images_per_summary=100,
        max_model_len=65536,
    )
    owner.max_images = max_images
    state = state_for(owner)
    sync_history(state, [*camera_frames(20), *text_history(4)])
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


async def stalled_dialogue(*, tokens=False):
    owner = (
        runtime(compression_trigger_tokens=32, dialogue_input_tokens_per_summary=256)
        if tokens
        else runtime(recent_messages=2, chunk_messages=4)
    )
    state = state_for(owner)
    history = text_history(8)
    sync_history(state, history)
    for _ in range(8):
        request = await owner.prepare(state)
        assert request is not None and request.model_source.end > 1
        assert not owner.apply(state, request, completion("unfinished", "length"))
    assert owner.policy_for(state, history) is None
    assert await owner.prepare(state) is None
    return owner, state, history


@pytest.mark.asyncio
@pytest.mark.parametrize("mutation", ["edit", "delete"])
async def test_stalled_dialogue_recovers_when_a_nonfirst_source_changes(mutation):
    owner, state, history = await stalled_dialogue()
    first_source = state.sources[0]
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
    owner, state, history = await stalled_dialogue()
    retry = state.compression_retry
    history.append({"role": "system", "content": "Unrelated later update."})
    sync_history(state, history)
    assert state.compression_retry == retry
    assert owner.policy_for(state, history) is None
    assert await owner.prepare(state) is None


@pytest.mark.asyncio
async def test_mixed_question_stays_in_dialogue_and_fits_one_visual_frame():
    owner = runtime(compression_trigger_tokens=200, max_model_len=8192, max_visual_summary_tokens=4096)
    state = state_for(owner)
    message = camera_frames(1)[0]
    question = "Describe the object. " * 850
    message["content"].append({"type": "text", "text": question})
    sync_history(state, [message])
    assert question in owner.build_foreground(owner.foreground(state, {}), {}, 256)["prompt"]
    sync_history(state, [message, {"role": "assistant", "content": "A cup."}, *text_history(4)])
    visual = await owner.prepare(state)
    assert visual is not None
    assert "<0.000000 seconds>" in visual.prompt["prompt"]
    assert "Describe the object" not in visual.prompt["prompt"]
    assert owner.apply(state, visual, completion("A red cup."))
    dialogue = await owner.prepare(state)
    assert "Describe the object" in dialogue.prompt["prompt"]


@pytest.mark.asyncio
@pytest.mark.parametrize("tokens", [False, True])
async def test_stalled_dialogue_allows_independent_visual_work(tokens):
    owner, state, history = await stalled_dialogue(tokens=tokens)
    history.extend(camera_frames(owner.max_images + 3))
    sync_history(state, history)
    assert owner.policy_for(state, history) is not None
    request = await owner.prepare(state)
    assert request is not None
    admitted = len(request.model_source.source.covered_ids)
    assert not owner.apply(state, request, completion("unfinished", "length"))
    retry = await owner.prepare(state)
    assert owner.apply(state, retry, completion("Earlier red frames."))
    assert 0 < state.visual.covered < admitted
    remaining = await owner.prepare(state)
    assert owner.apply(state, remaining, completion("More red frames."))
    assert state.visual.covered == admitted
    followup = await owner.prepare(state)
    assert owner.apply(state, followup, completion("Last red frames."))
    retained = 1 if tokens else owner.limits.recent_messages
    assert state.visual.covered == len(state.visual.inputs) - retained
    assert state.processed == 0
    assert owner.policy_for(state, history) is None
    assert await owner.prepare(state) is None


@pytest.mark.asyncio
async def test_standalone_frame_cost_is_shared_with_visual_retention(mocker):
    owner = runtime(compression_trigger_tokens=200, dialogue_input_tokens_per_summary=256)
    state = state_for(owner)
    sync_history(state, camera_frames(2))
    count = mocker.spy(owner, "_source_tokens")
    assert await owner.prepare(state) is not None
    assert count.call_count == 2


@pytest.mark.asyncio
async def test_reply_after_processed_camera_can_be_rendered_and_summarized():
    owner = runtime(compression_trigger_tokens=32)
    owner.max_images = 1
    state = state_for(owner)
    history = camera_frames(1)
    sync_history(state, history)
    visual = await owner.prepare(state)
    assert owner.apply(state, visual, completion("A red square."))
    assert await owner.prepare(state) is None
    assert state.processed == 1

    history.append({"role": "assistant", "content": "It is red. " * 16})
    history.append({"role": "user", "content": "What color was it?"})
    sync_history(state, history)
    prompt = owner.build_foreground(owner.foreground(state, {}), {}, 64)
    assert "It is red." in prompt["prompt"]
    assert not prompt.get("multi_modal_data", {}).get("image")
    dialogue = await owner.prepare(state)
    assert dialogue is not None and "It is red." in dialogue.prompt["prompt"]
    assert owner.apply(state, dialogue, completion("The assistant identified red."))
    assert state.processed == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("frames", [3, 8])
async def test_stalled_dialogue_does_not_block_visual_token_trigger(frames):
    owner, state, history = await stalled_dialogue(tokens=True)
    retry = state.compression_retry
    history.extend(camera_frames(frames))
    assert frames <= owner.max_images
    sync_history(state, history)
    assert owner.policy_for(state, history) is not None
    request = await owner.prepare(state)
    assert request.model_source.source.kind == "frames"
    assert len(request.prompt["multi_modal_data"]["image"]) == frames - 1
    assert owner.apply(state, request, completion("A red cup."))
    assert state.compression_retry == retry
    assert state.processed == 0
    assert owner.policy_for(state, history) is None


@pytest.mark.asyncio
async def test_latest_frame_and_separate_question_take_priority_over_visual_notes():
    owner = runtime(max_model_len=1024, recent_messages=1, max_images_per_summary=1)
    state = state_for(owner)
    frames = camera_frames(3)
    frames[-1]["content"][-1] = image_message("blue")["content"][0]
    sync_history(state, frames)
    for label in ("first", "second"):
        request = await owner.prepare(state)
        assert owner.apply(state, request, completion(label + "R" * 1600))
    sync_history(state, [*frames, {"role": "user", "content": "What is the score?"}])
    context = owner.foreground(state, {})
    prompt = owner.build_foreground(context, {}, 64)
    (frame,) = prompt["multi_modal_data"]["image"]
    assert frame.getpixel((0, 0)) == (0, 0, 255)
    assert "What is the score?" in prompt["prompt"]
    assert "firstRR" not in prompt["prompt"] and "secondRR" in prompt["prompt"]
    with pytest.raises(DuplexInputCapacityError):
        owner.build_foreground(context, {}, 920)


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["complete", "truncated", "empty", "metadata", "no_space"])
async def test_oversized_visual_note_does_not_block_new_frames(outcome, monkeypatch):
    owner = runtime(
        max_model_len=6144,
        recent_messages=1,
        max_images_per_summary=1,
        max_visual_summary_tokens=4096,
        visual_summaries_per_merge=2,
    )
    state = state_for(owner)
    frames = camera_frames(4)
    sync_history(state, frames)
    first = "R" * 12000
    for note in (first, "Next scene."):
        request = await owner.prepare(state)
        assert owner.apply(state, request, completion(note))
    expected = first
    if outcome == "no_space":
        original = owner.policy.build_compression

        def large_merge_prompt(batch, previous, limits):
            prompt = original(batch, previous, limits)
            return replace(prompt, instructions="P" * 13000) if batch[0].is_visual_note else prompt

        monkeypatch.setattr(owner.policy, "build_compression", large_merge_prompt)
    else:
        rejected = {
            "truncated": ("cut off", "length"),
            "empty": ("", "stop"),
            "metadata": ("Visual source message 1:", "stop"),
        }
        for attempt in range(1, MAX_COMPRESSION_ATTEMPTS + 1):
            request = await owner.prepare(state)
            assert request.model_source.source.kind == "long"
            assert len(request.model_source.source.covered_ids) == 1
            assert first in request.prompt["prompt"] and "Next scene." not in request.prompt["prompt"]
            tokens = len(owner.processor.tokenizer(text=[request.prompt["prompt"]])["input_ids"][0])
            assert request.sampling_params.max_tokens == owner.max_model_len - tokens
            if outcome == "complete":
                expected = "Short scene."
                assert owner.apply(state, request, completion(expected))
                break
            assert not owner.apply(state, request, completion(*rejected[outcome]))
            if attempt < MAX_COMPRESSION_ATTEMPTS:
                assert state.visual_retry.attempts == attempt
                assert not state.visual.memory.long_term
        assert state.visual_retry is None
    request = await owner.prepare(state)
    assert [note.text for note in state.visual.summaries()] == [expected, "Next scene."]
    assert len(state.visual.memory.long_term) == 1
    assert len(state.visual.memory.mid_term) == 1
    assert request.model_source.source.kind == "frames"
    assert request.sampling_params.max_tokens == 4096
    assert owner.apply(state, request, completion("Third scene."))
    assert state.visual.covered == 3
    sync_history(state, [*frames, {"role": "user", "content": "Which frame?"}])
    prompt = owner.build_foreground(owner.foreground(state, {}), {}, 3200)
    assert "Which frame?" in prompt["prompt"] and "cut off" not in prompt["prompt"]
    images = prompt["multi_modal_data"]["image"]
    assert len(images) == 1
    assert owner._input_tokens(prompt["prompt"], [], images) + 3200 <= owner.max_model_len
    if outcome != "complete":
        assert first not in prompt["prompt"]
        assert state.visual.summaries()[0].text == first

    session = state._test_session
    session.delete_history_item("source-0")
    sync_history(state, list(session.history), session=session)
    assert [note.text for note in state.visual.summaries()] == ["Next scene.", "Third scene."]


@pytest.mark.asyncio
@pytest.mark.parametrize("tokens", [False, True])
async def test_stalled_visual_allows_only_independent_dialogue(tokens):
    owner = runtime(**({"compression_trigger_tokens": 32, "dialogue_input_tokens_per_summary": 256} if tokens else {}))
    state = state_for(owner)
    history = [*text_history(16), *camera_frames(11)]
    sync_history(state, history)
    for _ in range(MAX_COMPRESSION_ATTEMPTS):
        request = await owner.prepare(state)
        assert request.model_source.source.kind == "frames"
        assert not owner.apply(state, request, completion("unfinished", "length"))
    retry = state.visual_retry
    while state.processed < 16:
        assert owner.policy_for(state, history) is not None
        request = await owner.prepare(state)
        assert request is not None and state.processed < request.model_source.end <= 16
        assert not request.prompt["multi_modal_data"].get("image")
        assert owner.apply(state, request, completion("Text facts."))
        assert state.visual_retry == retry
    assert owner.policy_for(state, history) is None
    assert await owner.prepare(state) is None
    assert state.visual.covered == 0 and state.visual.memory.pending


@pytest.mark.asyncio
async def test_stalled_dialogue_allows_images_outside_recent_message_window():
    owner, state, history = await stalled_dialogue()
    retry = state.compression_retry
    history.extend(camera_frames(3))
    sync_history(state, history)
    assert owner.policy_for(state, history) is not None
    request = await owner.prepare(state)
    assert len(request.prompt["multi_modal_data"]["image"]) == 1
    assert owner.apply(state, request, completion("A red cup."))
    assert state.compression_retry == retry and state.processed == 0
    assert await owner.prepare(state) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("tokens", [False, True])
async def test_frame_over_context_limit_only_blocks_dependent_dialogue(tokens):
    options = {"compression_trigger_tokens": 32, "dialogue_input_tokens_per_summary": 512} if tokens else {}
    owner = runtime(max_model_len=4096, max_visual_summary_tokens=4000, **options)
    state = state_for(owner)
    history = [*text_history(4), image_message(), *text_history(12)]
    sync_history(state, history)
    assert owner.policy_for(state, history, 1) is not None
    request = await owner.prepare(state)
    assert request is not None and request.model_source.end == 4
    assert not request.prompt["multi_modal_data"].get("image")
    assert owner.apply(state, request, completion("Earlier conversation."))
    assert state.processed == 4 and state.visual.covered == 0
    assert len(state.visual.memory.pending) == 1 and state.visual_retry is None
    assert owner.policy_for(state, history, 1) is None
    assert await owner.prepare(state) is None

    owner.max_model_len = 8192
    assert owner.policy_for(state, history, 1) is not None
    retry = await owner.prepare(state)
    assert retry.model_source.source.kind == "frames"
    assert owner.apply(state, retry, completion("A red square."))
    assert state.visual.covered == 1
