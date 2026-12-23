# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Observed summary failures must change the next attempt without losing sources."""

from itertools import cycle, islice

import pytest

from tests.model_executor.models.qwen3_omni.test_history_multimodal import image_message
from tests.model_executor.models.qwen3_omni.test_history_policy import completion, runtime, sync_history, text_history
from vllm_omni.engine.duplex.plugin import DuplexInputCapacityError
from vllm_omni.model_executor.models.qwen3_omni.duplex.history_runtime import MAX_COMPRESSION_ATTEMPTS

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.asyncio]

REJECTED_VISUAL_OUTPUTS = [("cut off", "length"), ("", "stop"), ("<0.000000 seconds>", "stop")]


def camera_frames(count):
    frames = [image_message() for _ in range(count)]
    for index, frame in enumerate(frames):
        frame["content"].insert(0, {"type": "text", "text": f"<{index:.6f} seconds>"})
    return frames


@pytest.mark.parametrize("visual", [False, True])
async def test_truncation_feedback_wakes_a_changed_plan_without_waiting_for_new_input(visual):
    owner = runtime(recent_messages=2)
    state = owner.create_state()
    history = [image_message(), image_message()] if visual else []
    sync_history(state, [*history, *text_history(8)])
    request = await owner.prepare(state)
    before = owner.policy_for(state, state.history).source_key
    assert not owner.apply(state, request, completion("unfinished", "length"))
    after = owner.policy_for(state, state.history).source_key
    assert after != before


async def stalled_dialogue(*, tokens=False):
    owner = (
        runtime(compression_trigger_tokens=32, dialogue_input_tokens_per_summary=256)
        if tokens
        else runtime(recent_messages=2, chunk_messages=4)
    )
    state = owner.create_state()
    history = text_history(8)
    sync_history(state, history)
    for _ in range(MAX_COMPRESSION_ATTEMPTS):
        request = await owner.prepare(state)
        assert request is not None and request.model_source.end > 1
        assert not owner.apply(state, request, completion("unfinished", "length"))
    assert owner.policy_for(state, history) is None
    assert await owner.prepare(state) is None
    return owner, state, history


@pytest.mark.parametrize("mutation", ["edit", "delete"])
async def test_stalled_dialogue_recovers_when_a_nonfirst_source_changes(mutation):
    owner, state, history = await stalled_dialogue()
    history.append({"role": "system", "content": "Unrelated later update."})
    sync_history(state, history)
    assert owner.policy_for(state, history) is None
    assert await owner.prepare(state) is None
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


async def test_mixed_question_stays_in_dialogue_and_fits_one_visual_frame():
    # Reserve enough space for the entire question in one dialogue batch.
    owner = runtime(
        compression_trigger_tokens=200,
        max_model_len=8192,
        max_dialogue_summary_tokens=512,
        max_visual_summary_tokens=4096,
    )
    state = owner.create_state()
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


@pytest.mark.parametrize("tokens", [False, True])
async def test_stalled_dialogue_does_not_block_visual_retries_or_later_batches(tokens):
    owner, state, history = await stalled_dialogue(tokens=tokens)
    history.extend(camera_frames(owner.max_images + 3))
    sync_history(state, history)
    request = await owner.prepare(state)
    assert not owner.apply(state, request, completion("unfinished", "length"))
    remaining = len(state.visual.inputs) - (1 if tokens else owner.limits.recent_messages)
    while remaining:
        assert owner.policy_for(state, history) is not None
        request = await owner.prepare(state)
        size = len(request.prompt["multi_modal_data"]["image"])
        assert 0 < size <= remaining
        assert owner.apply(state, request, completion("Earlier red frames."))
        remaining -= size
    # Three successful frame batches now schedule consolidation even while dialogue is stalled.
    merge = await owner.prepare(state)
    assert merge.model_source.source.kind == "long"
    assert owner.apply(state, merge, completion("The earlier frames show red."))
    assert not state.summary
    assert owner.policy_for(state, history) is None
    assert await owner.prepare(state) is None


async def test_reply_after_processed_camera_can_be_rendered_and_summarized():
    owner = runtime(compression_trigger_tokens=32)
    owner.max_images = 1
    state = owner.create_state()
    history = camera_frames(1)
    sync_history(state, history)
    visual = await owner.prepare(state)
    assert owner.apply(state, visual, completion("A red square."))
    assert await owner.prepare(state) is None
    assert not state.summary

    history.append({"role": "assistant", "content": "It is red. " * 16})
    history.append({"role": "user", "content": "What color was it?"})
    sync_history(state, history)
    prompt = owner.build_foreground(owner.foreground(state, {}), {}, 64)
    assert "It is red." in prompt["prompt"]
    assert not prompt.get("multi_modal_data", {}).get("image")
    dialogue = await owner.prepare(state)
    assert dialogue is not None and "It is red." in dialogue.prompt["prompt"]
    assert owner.apply(state, dialogue, completion("The assistant identified red."))
    assert state.summary == "The assistant identified red."


@pytest.mark.parametrize("tokens, frames, retained", [(False, 3, 2), (True, 3, 1), (True, 8, 1)])
async def test_stalled_dialogue_allows_camera_work_within_image_limit(tokens, frames, retained):
    owner, state, history = await stalled_dialogue(tokens=tokens)
    history.extend(camera_frames(frames))
    assert frames <= owner.max_images
    sync_history(state, history)
    assert owner.policy_for(state, history) is not None
    request = await owner.prepare(state)
    assert len(request.prompt["multi_modal_data"]["image"]) == frames - retained
    assert owner.apply(state, request, completion("A red cup."))
    assert not state.summary
    assert owner.policy_for(state, history) is None
    assert await owner.prepare(state) is None


async def test_latest_frame_and_separate_question_take_priority_over_visual_notes():
    owner = runtime(max_model_len=1024, recent_messages=1, max_images_per_summary=1)
    state = owner.create_state()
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
    assert state.visual.summaries()[0].text.startswith("firstRR")
    with pytest.raises(DuplexInputCapacityError):
        owner.build_foreground(context, {}, 920)


@pytest.mark.parametrize(("text", "reason"), REJECTED_VISUAL_OUTPUTS)
async def test_rejected_merge_keeps_oldest_note_and_allows_later_frames(text, reason):
    owner = runtime(recent_messages=1, max_images_per_summary=1, visual_summaries_per_merge=2)
    state = owner.create_state()
    sync_history(state, camera_frames(4))
    for note in ("First scene.", "Second scene."):
        assert owner.apply(state, await owner.prepare(state), completion(note))

    for attempt in range(MAX_COMPRESSION_ATTEMPTS):
        request = await owner.prepare(state)
        assert request.sampling_params.max_tokens == owner.limits.max_visual_summary_tokens
        assert "First scene." in request.prompt["prompt"]
        assert ("Second scene." in request.prompt["prompt"]) == (attempt == 0)
        assert not owner.apply(state, request, completion(text, reason))

    assert [note.text for note in state.visual.summaries()] == ["First scene.", "Second scene."]
    request = await owner.prepare(state)
    assert request.model_source.source.kind == "frames"
    assert owner.apply(state, request, completion("Third scene."))
    assert state.visual.covered == 3


@pytest.mark.parametrize("outcome", ["complete", "exhausted", "no_space"])
async def test_oversized_visual_note_does_not_block_new_frames(outcome):
    owner = runtime(
        max_model_len=6144,
        recent_messages=1,
        max_images_per_summary=1,
        max_visual_summary_tokens=4096,
        visual_summaries_per_merge=2,
    )
    state = owner.create_state()
    sync_history(state, camera_frames(4))
    first = ('"R"\n' * 4000).strip() if outcome == "no_space" else "R" * 12000
    for note in (first, "Next scene."):
        assert owner.apply(state, await owner.prepare(state), completion(note))

    expected = first
    if outcome == "complete":
        expected = "Short scene."
        assert owner.apply(state, await owner.prepare(state), completion(expected))
    elif outcome == "exhausted":
        invalid_outputs = cycle([("", "stop"), ("Visual source message 1:", "stop"), ("cut off", "length")])
        for text, reason in islice(invalid_outputs, 8):
            request = await owner.prepare(state)
            prompt = request.prompt["prompt"]
            assert first in prompt and "Next scene." not in prompt
            tokens = len(owner.processor.tokenizer(text=[prompt])["input_ids"][0])
            assert 0 < request.sampling_params.max_tokens == owner.max_model_len - tokens < 4096
            assert not owner.apply(state, request, completion(text, reason))

    request = await owner.prepare(state)
    assert [note.text for note in state.visual.summaries()] == [expected, "Next scene."]
    assert request.model_source.source.kind == "frames"
    assert request.sampling_params.max_tokens == 4096
    assert owner.apply(state, request, completion("Third scene."))
    assert state.visual.covered == 3
    if outcome == "exhausted":
        session = state._test_session
        session.delete_history_item("source-0")
        sync_history(state, session.history, session=session)
        assert [note.text for note in state.visual.summaries()] == ["Next scene.", "Third scene."]


@pytest.mark.parametrize("tokens", [False, True])
@pytest.mark.parametrize(("text", "reason"), REJECTED_VISUAL_OUTPUTS)
async def test_stalled_visual_allows_only_independent_dialogue(tokens, text, reason):
    owner = runtime(
        **(
            {"compression_trigger_tokens": 32, "dialogue_input_tokens_per_summary": 256}
            if tokens
            else {"recent_messages": 8, "chunk_messages": 8}
        )
    )
    state = owner.create_state()
    history = [*text_history(16), *camera_frames(11)]
    sync_history(state, history)
    batches = []
    for _ in range(MAX_COMPRESSION_ATTEMPTS):
        request = await owner.prepare(state)
        assert request.model_source.source.kind == "frames"
        batches.append(request.model_source.source.covered_ids)
        assert not owner.apply(state, request, completion(text, reason))
    assert len(batches[0]) > len(batches[-1]) == 1
    assert state.counts["stalled_summaries"] == 1
    while state.processed < 16:
        assert owner.policy_for(state, history) is not None
        request = await owner.prepare(state)
        assert request is not None and state.processed < request.model_source.end <= 16
        assert not request.prompt["multi_modal_data"].get("image")
        assert owner.apply(state, request, completion("Text facts."))
    assert owner.policy_for(state, history) is None
    assert await owner.prepare(state) is None
    assert state.visual.covered == 0
    assert tuple(frame.id for frame in state.visual.memory.pending) == batches[0]


@pytest.mark.parametrize("tokens", [False, True])
async def test_frame_over_context_limit_only_blocks_dependent_dialogue(tokens):
    options = (
        {"compression_trigger_tokens": 32, "dialogue_input_tokens_per_summary": 512}
        if tokens
        else {"recent_messages": 8}
    )
    owner = runtime(max_model_len=4096, max_visual_summary_tokens=4000, **options)
    state = owner.create_state()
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
