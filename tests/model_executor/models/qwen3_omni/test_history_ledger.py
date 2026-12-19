# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Qwen L2 lifecycle against real Session source identity and shared authority."""

import json

import pytest

from tests.model_executor.models.qwen3_omni.test_history_multimodal import image_message
from tests.model_executor.models.qwen3_omni.test_history_policy import completion, runtime, sync_history, text_history
from vllm_omni.engine.duplex.config import DuplexContextViewPolicy, DuplexSessionConfig
from vllm_omni.engine.duplex.session.context_ledger import DuplexContextLevel, source_refs
from vllm_omni.engine.duplex.session.engine_session import DuplexEngineSession

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def setup_history(messages, *, owner):
    session = DuplexEngineSession(session_id="qwen-ledger", config=DuplexSessionConfig(model="test"))
    for index, message in enumerate(messages):
        session.register_history_item(str(index), message)
    state = owner.create_state()
    refresh(state, session)
    return state, session


def refresh(state, session):
    sync_history(state, session.history, session=session)


def summaries(session):
    return tuple(n for n in session.context_ledger.nodes() if n.level is DuplexContextLevel.SUMMARY)


@pytest.mark.asyncio
@pytest.mark.parametrize("mutation", ["edit", "delete_recreate", "truncate"])
async def test_rolling_summary_inherits_earliest_sources_and_rejects_late_result(mutation):
    owner = runtime(recent_messages=2, chunk_messages=2)
    state, session = setup_history(text_history(1) if mutation == "truncate" else text_history(10), owner=owner)
    if mutation == "truncate":
        response_id = session.begin_response()
        session.append_assistant_text("hello worlds")
        session.mark_audio_sent(duration_ms=2000, text_chars=12)
        session.acknowledge_playback(played_ms=2000)
        item_id = f"item_{response_id}"
        session.register_history_item(item_id, session.end_response())
        session.truncate_history_item(item_id, audio_end_ms=1999, hard=True)
        for index, message in enumerate(text_history(10)[2:], 2):
            session.register_history_item(str(index), message)
        refresh(state, session)
    for index in range(3):
        request = await owner.prepare(state)
        assert owner.apply(state, request, completion(f"memory {index}"))
        (node,) = summaries(session)
        assert node.node_id == state.summary_node_id and not node.parents
        assert set(node.sources) == set(
            source_refs(session.history_snapshot(), *session.history_snapshot().source_ids[: 2 * (index + 1)])
        )
    pending = await owner.prepare(state)
    if mutation == "edit":
        session.register_history_item("0", {"role": "user", "content": "corrected budget 5000"})
    elif mutation == "delete_recreate":
        session.delete_history_item("0")
        session.register_history_item("0", text_history(1)[0])
    else:
        before = session.history_snapshot()
        session.truncate_history_item(item_id, audio_end_ms=1998, hard=True)
        assert session.history_snapshot().messages == before.messages
        assert session.history_snapshot().source_revisions != before.source_revisions
    refresh(state, session)
    assert not summaries(session) and state.summary == "" and state.processed == 0
    assert not owner.apply(state, pending, completion("stale rolling result"))


@pytest.mark.asyncio
async def test_append_preserves_pending_sources_and_ledger_is_summary_authority():
    owner = runtime(recent_messages=2, chunk_messages=2)
    state, session = setup_history(text_history(6), owner=owner)
    request = await owner.prepare(state)
    session.register_history_item("tail", {"role": "user", "content": "new budget is 5000"})
    refresh(state, session)
    assert owner.apply(state, request, completion("budget 3000"))
    (node,) = summaries(session)
    assert node.sources == source_refs(session.history_snapshot(), *session.history_snapshot().source_ids[:2])
    context = owner.foreground(state, {})
    assert context.summary == node.message["content"]
    prompt = owner.build_foreground(context, {}, 128)["prompt"]
    assert "new budget is 5000" in prompt and "Later messages and corrections take precedence" in prompt
    session.context_ledger.remove(node.node_id)
    refresh(state, session)
    assert state.summary == "" and state.processed == 0
    assert owner.foreground(state, {}).summary == ""


@pytest.mark.asyncio
async def test_omitted_audio_is_not_claimed_as_summary_evidence():
    from tests.model_executor.models.qwen3_omni.test_history_policy import audio_message

    missing, _ = audio_message(0)
    owner = runtime(recent_messages=2, chunk_messages=2)
    state, session = setup_history([missing, {"role": "assistant", "content": "heard"}, *text_history(6)], owner=owner)
    request = await owner.prepare(state)
    assert state.processed == 2 and request.model_source.start == 2
    assert list(state.omissions) == [(0, 2, "source_unavailable")]
    assert "heard" not in request.prompt["prompt"]
    assert owner.apply(state, request, completion("text facts"))
    assert state.processed > 2
    (node,) = summaries(session)
    assert node.sources == source_refs(session.history_snapshot(), *session.history_snapshot().source_ids[2:4])


@pytest.mark.asyncio
@pytest.mark.parametrize("mutation", ["caption", "delete"])
async def test_visual_merge_inherits_sources_l1_coexists_and_old_nodes_are_cleaned(mutation):
    owner = runtime(
        recent_messages=2, max_images_per_summary=1, visual_summaries_per_merge=2, max_long_term_visual_summaries=1
    )
    messages = []
    for color in ("red", "blue", "green", "yellow"):
        messages.extend([image_message(color), {"role": "assistant", "content": color}])
    state, session = setup_history([*messages, *text_history(4)], owner=owner)
    session.render_history_view(DuplexContextViewPolicy(keep_media_user_turns=0))
    l1_ids = {n.node_id for n in session.context_ledger.nodes() if n.level is DuplexContextLevel.MEDIA_DROPPED}
    for index in range(2):
        for _ in range(2):
            request = await owner.prepare(state)
            assert request.model_source.source.kind == "frames"
            assert owner.apply(state, request, completion("visual mid"))
        request = await owner.prepare(state)
        assert request.model_source.source.kind == "long"
        assert owner.apply(state, request, completion(f"visual long {index}"))
        (node,) = summaries(session)
        expected = session.history_snapshot().source_ids[4 * index : 4 * index + 4 : 2]
        assert set(node.sources) == set(source_refs(session.history_snapshot(), *expected))
        assert not state.visual.memory.long_term[0].text  # No second authoritative summary string.
    assert l1_ids <= {n.node_id for n in session.context_ledger.nodes()}
    assert "visual long 1" in owner.foreground(state, {}).visual_summaries[0].text
    if mutation == "caption":
        # Identical pixels with a changed caption still revoke derived memory.
        changed = image_message("green")
        changed["content"].append({"type": "text", "text": "corrected caption"})
        session.register_history_item("4", changed)
    else:
        session.delete_history_item("4")
    refresh(state, session)
    assert not summaries(session) and not state.visual.summaries()
    assert state.visual.covered == 2
    repair = await owner.prepare(state)
    (frame,) = repair.prompt["multi_modal_data"]["image"]
    assert frame.getpixel((0, 0)) == ((0, 128, 0) if mutation == "caption" else (255, 255, 0))


@pytest.mark.asyncio
async def test_mailbox_checks_current_snapshot_before_registering_result():
    from tests.model_executor.models.joyai_vl_interaction.test_duplex_memory import start_summary, summary_output
    from tests.model_executor.models.qwen3_omni.test_duplex_plugin import open_qwen

    h = await open_qwen()
    try:
        h.runner.plugin._history_runtime = runtime(recent_messages=2, chunk_messages=2)
        h.runner.plugin.supports_auxiliary_requests = True
        for index, message in enumerate(text_history(6)):
            h.session.register_history_item(str(index), message)
        submission = await start_summary(h)
        # Mutation happens after preparation/submission, before mailbox writeback.
        h.session.register_history_item("0", {"role": "user", "content": "corrected budget 5000"})
        h.deliver(summary_output(submission.context.request_id, "stale budget 3000"), stage_id=0, segment_finished=True)
        await h.settle()
        state = h.runner.model_state.history_policy_state
        assert state.ledger is h.session.context_ledger
        assert state.snapshot.history_revision == h.session.history_revision
        assert not summaries(h.session) and not state.summary
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
async def test_foreground_refreshes_ledger_before_reading_summary():
    from tests.model_executor.models.qwen3_omni.test_duplex_plugin import open_qwen
    from vllm_omni.engine.duplex.commands import CreateItem, CreateResponse

    h = await open_qwen()
    try:
        owner = runtime(recent_messages=2, chunk_messages=2)
        h.runner.plugin._history_runtime = owner
        for index, message in enumerate(text_history(6)):
            h.session.register_history_item(str(index), message)
        state = h.runner.model_state.history_policy_state
        refresh(state, h.session)
        request = await owner.prepare(state)
        assert owner.apply(state, request, completion("obsolete unique summary"))
        h.session.register_history_item("0", {"role": "user", "content": "corrected budget 5000"})
        await h.run(
            CreateItem(
                item={
                    "id": "tail",
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "current question"}],
                }
            )
        )
        await h.run(CreateResponse())
        assert h.port.submissions
        prompt = h.port.submissions[-1].prompt["prompt"]
        assert "obsolete unique summary" not in prompt
        assert "current question" in prompt
        assert not summaries(h.session) and not state.summary
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("mutation", ["edit", "delete"])
@pytest.mark.parametrize("merged", [False, True])
async def test_visual_edit_only_rebuilds_dependent_frames(mutation, merged):
    owner = runtime(recent_messages=1, max_images_per_summary=2, visual_summaries_per_merge=2 if merged else 5)
    width = 4 if merged else 2
    frames = [image_message() for _ in range(width * 3)]
    state, session = setup_history([*frames, *text_history(2)], owner=owner)
    for index in range(3):
        for _ in range(width // 2):
            request = await owner.prepare(state)
            assert owner.apply(state, request, completion(f"observations {index}"))
        if merged:
            request = await owner.prepare(state)
            assert request.model_source.source.kind == "long"
            assert owner.apply(state, request, completion(f"observations {index}"))
    left, middle, right = summaries(session)
    if mutation == "edit":
        session.register_history_item(str(width), image_message("green"))
    else:
        session.delete_history_item(str(width))
    refresh(state, session)
    assert summaries(session) == (left, right)
    assert not session.context_ledger.valid(middle.node_id)
    context = owner.foreground(state, {})
    assert "observations 0" in context.visual_summaries[0].text
    assert "observations 2" in context.visual_summaries[1].text
    missing = width - int(mutation == "delete")
    assert len(context.repairs) == missing
    assert not any(group.images for group in context.groups)
    actual = owner.build_foreground(context, {}, 64)
    assert len(actual["multi_modal_data"]["image"]) == missing
    assert actual["prompt"].index("observations 0") < actual["prompt"].index("Visual source message")
    assert actual["prompt"].rindex("Visual source message") < actual["prompt"].index("observations 2")
    assert (
        f"{2 * width + 1 - int(mutation == 'delete')}–{3 * width - int(mutation == 'delete')}"
        in context.visual_summaries[1].text
    )
    while missing:
        repair = await owner.prepare(state)
        size = len(repair.prompt["multi_modal_data"]["image"])
        assert 0 < size <= missing
        assert owner.apply(state, repair, completion("repaired observations"))
        missing -= size
    if merged:
        merge = await owner.prepare(state)
        assert merge.model_source.source.kind == "long"
        assert "observations 2" not in merge.prompt["prompt"]
        assert owner.apply(state, merge, completion("repaired observations"))
    context = owner.foreground(state, {})
    assert not context.repairs and not any(group.images for group in context.groups)
    assert "repaired observations" in context.visual_summaries[1].text
    assert "observations 2" in context.visual_summaries[2].text


@pytest.mark.asyncio
async def test_edit_during_merge_preserves_surviving_labels_and_rejects_stale_work():
    owner = runtime(recent_messages=1, max_images_per_summary=1, visual_summaries_per_merge=2)
    state, session = setup_history(
        [*text_history(2), image_message(), image_message("blue"), *text_history(2)], owner=owner
    )
    for note in ("red cup", "blue cup"):
        request = await owner.prepare(state)
        assert owner.apply(state, request, completion(note))
    stale = await owner.prepare(state)
    assert stale.model_source.source.kind == "long"
    session.register_history_item("0", image_message("green"))
    refresh(state, session)
    assert not owner.apply(state, stale, completion("stale merge"))
    merge = await owner.prepare(state)
    assert "red cup" in merge.prompt["prompt"] and "blue cup" in merge.prompt["prompt"]
    assert owner.apply(state, merge, completion("Red then blue."))
    assert state.visual.covered == 0
    repair = await owner.prepare(state)
    assert repair.prompt["multi_modal_data"]["image"][0].getpixel((0, 0)) == (0, 128, 0)
    assert owner.apply(state, repair, completion("Green cup."))
    assert state.visual.covered == 3
    earlier, later = owner.foreground(state, {}).visual_summaries
    assert "Green cup" in earlier.text and "Red then blue" in later.text


@pytest.mark.asyncio
async def test_repair_earlier_than_long_memory_limit_keeps_newer_note():
    owner = runtime(
        recent_messages=1, max_images_per_summary=1, visual_summaries_per_merge=1, max_long_term_visual_summaries=1
    )
    state, session = setup_history([*text_history(2), image_message("blue"), *text_history(2)], owner=owner)
    for text in ("blue cup", "later blue cup"):
        assert owner.apply(state, await owner.prepare(state), completion(text))
    (newer,) = summaries(session)
    session.register_history_item("0", image_message("green"))
    refresh(state, session)
    for text in ("green cup", "earlier green cup"):
        assert owner.apply(state, await owner.prepare(state), completion(text))
    assert summaries(session) == (newer,)
    (note,) = state.visual.summaries()
    assert note.text == "later blue cup"
    assert state.visual.covered == 2


@pytest.mark.asyncio
async def test_merge_spans_the_last_source_when_repair_is_inside_a_surviving_note():
    owner = runtime(recent_messages=1, max_images_per_summary=2, visual_summaries_per_merge=2)
    state, session = setup_history(
        [image_message(), {"role": "system", "content": "update"}, image_message("blue"), *text_history(2)],
        owner=owner,
    )
    assert owner.apply(state, await owner.prepare(state), completion("Red then blue."))
    session.register_history_item("1", image_message("green"))
    refresh(state, session)
    repair = await owner.prepare(state)
    assert len(repair.prompt["multi_modal_data"]["image"]) == 1
    assert owner.apply(state, repair, completion("Green in between."))
    merge = await owner.prepare(state)
    assert merge.model_source.source.kind == "long"
    assert owner.apply(state, merge, completion("Red, green, blue."))
    assert "1–3" in owner.foreground(state, {}).visual_summaries[0].text
    session.register_history_item("3", image_message("yellow"))
    refresh(state, session)
    assert state.visual.covered == 3


@pytest.mark.asyncio
async def test_edit_preserves_unrelated_decode_failure_until_bad_source_is_replaced():
    owner = runtime(recent_messages=1)
    bad = image_message()
    bad["content"][0]["image_url"]["url"] = "data:image/png;base64,YnJva2Vu"
    state, session = setup_history([image_message(), bad, image_message("blue"), *text_history(2)], owner=owner)
    assert owner.apply(state, await owner.prepare(state), completion("Red and blue."))
    session.delete_history_item("0")
    refresh(state, session)
    prompt = owner.build_foreground(owner.foreground(state, {}), {}, 64)
    assert "image decoding failed" in prompt["prompt"]
    assert len(prompt["multi_modal_data"]["image"]) == 1
    session.register_history_item("1", image_message("green"))
    refresh(state, session)
    prompt = owner.build_foreground(owner.foreground(state, {}), {}, 64)
    assert "image decoding failed" not in prompt["prompt"]
    assert len(prompt["multi_modal_data"]["image"]) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("mutation", ["delete", "edit"])
async def test_camera_repair_preserves_independent_dialogue(mutation):
    owner = runtime(recent_messages=2, chunk_messages=4)
    state, session = setup_history([image_message(), image_message(), *text_history(8)], owner=owner)
    assert owner.apply(state, await owner.prepare(state), completion("Two red frames."))
    assert owner.apply(state, await owner.prepare(state), completion("Remember the budget."))
    node = session.context_ledger.get(state.summary_node_id)
    assert node.sources == state.sources[2:4]
    pending = await owner.prepare(state)
    if mutation == "delete":
        session.delete_history_item("0")
    else:
        session.register_history_item("0", image_message("blue"))
    refresh(state, session)
    assert session.context_ledger.valid(node.node_id) and state.summary_node_id == node.node_id
    assert state.processed == 4 - int(mutation == "delete")
    assert not owner.apply(state, pending, completion("Stale."))
    view = owner.foreground(state, {})
    assert view.summary == "Remember the budget."
    assert len(view.repairs) == 2 - int(mutation == "delete")
    repair = await owner.prepare(state)
    assert len(repair.prompt["multi_modal_data"]["image"]) == 2 - int(mutation == "delete")
    assert owner.apply(state, repair, completion("Updated frames."))
    next_batch = await owner.prepare(state)
    prompt = next_batch.prompt["prompt"]
    assert "Remember the budget." in prompt and "message 2" in prompt and "message 0" not in prompt
    assert owner.apply(state, next_batch, completion("Updated budget."))
    assert set(session.context_ledger.get(state.summary_node_id).sources) == set(
        state.sources[state.processed - 6 : state.processed]
    )


@pytest.mark.asyncio
async def test_revoked_note_restores_image_without_replaying_summarized_question():
    owner = runtime(recent_messages=2, chunk_messages=4)
    question = image_message("blue")
    question["content"].append({"type": "text", "text": "Identify this color."})
    state, session = setup_history(
        [image_message(), question, {"role": "assistant", "content": "Blue."}, *text_history(2)], owner=owner
    )
    assert owner.apply(state, await owner.prepare(state), completion("Two colors."))
    assert owner.apply(state, await owner.prepare(state), completion("The answer was blue."))
    session.delete_history_item("0")
    refresh(state, session)
    prompt = owner.build_foreground(owner.foreground(state, {}), {}, 128)
    assert "The answer was blue." in prompt["prompt"] and "Identify this color." not in prompt["prompt"]
    assert len(prompt["multi_modal_data"]["image"]) == 1
    request = await owner.prepare(state)
    assert len(request.prompt["multi_modal_data"]["image"]) == 1
    assert owner.apply(state, request, completion("Only blue."))
    assert await owner.prepare(state) is None
    assert state.processed == 2 and state.summary == "The answer was blue."


@pytest.mark.asyncio
@pytest.mark.parametrize(("deleted", "shared_message"), [(0, False), (2, False), (0, True)])
async def test_recovered_frame_keeps_visual_order_and_stays_out_of_current_question(deleted, shared_message):
    owner = runtime(recent_messages=1, chunk_messages=8, max_images_per_summary=2)
    frames = [image_message(color) for color in ("orange", "red", "blue", "blue")]
    frames[deleted + 1]["content"].insert(0, {"type": "text", "text": "<1.234 seconds>"})
    if shared_message:
        frames[1]["content"].extend(frames.pop(2)["content"])
    state, session = setup_history([*frames, *text_history(2)], owner=owner)
    for text in ("Orange then red.", "Blue twice.", "Remember the number four."):
        assert owner.apply(state, await owner.prepare(state), completion(text))
    question = "What color did you last see?"
    session.register_history_item("question", {"role": "user", "content": question})
    session.delete_history_item(str(deleted))
    refresh(state, session)
    context = owner.foreground(state, {})
    prompt = owner.build_foreground(context, {}, 64)
    (image,) = prompt["multi_modal_data"]["image"]
    assert image.getpixel((0, 0)) == ((255, 0, 0) if deleted == 0 else (0, 0, 255))
    messages = json.loads(prompt["prompt"])
    assert messages[-1] == {"role": "user", "content": [{"type": "text", "text": question}]}
    assert messages[0]["content"].endswith("Remember the number four.")
    first, second = messages[1:-1]
    repaired, retained = (first, second) if deleted == 0 else (second, first)
    note = "Blue twice." if deleted == 0 else "Orange then red."
    assert isinstance(retained["content"], str) and retained["content"].endswith(note)
    label, part = repaired["content"]
    assert f"Visual source message {deleted + 1}:" in label["text"] and "<1.234 seconds>" in label["text"]
    assert part == {"type": "image"}

    owner.processor.image_tokens = owner.max_model_len
    clipped = owner.build_foreground(context, {}, 64)
    assert not clipped["multi_modal_data"].get("image")
    assert json.loads(clipped["prompt"]) == [messages[0], retained, messages[-1]]


@pytest.mark.asyncio
async def test_deleting_unrelated_frames_does_not_reopen_retired_visual_sources():
    owner = runtime(
        recent_messages=6, max_images_per_summary=1, visual_summaries_per_merge=1, max_long_term_visual_summaries=1
    )
    history = [image_message("red"), image_message("blue"), *text_history(2)]
    history.extend(image_message("green") for _ in range(4))
    state, session = setup_history([*history, *text_history(2)], owner=owner)
    for text in ("Red.", "Red.", "Blue.", "Blue.", "Remember the number four."):
        assert owner.apply(state, await owner.prepare(state), completion(text))
    notes = summaries(session)
    for index in range(4, 8):
        session.delete_history_item(str(index))
    refresh(state, session)
    assert summaries(session) == notes
    prompt = owner.build_foreground(owner.foreground(state, {}), {}, 64)
    assert "Blue." in prompt["prompt"] and "Red." not in prompt["prompt"]
    assert not prompt["multi_modal_data"].get("image")
    assert owner.policy_for(state, session.history, session.history_revision) is None
    assert await owner.prepare(state) is None

    session.register_history_item("0", image_message("purple"))
    refresh(state, session)
    assert summaries(session) == notes
    repair = await owner.prepare(state)
    (frame,) = repair.prompt["multi_modal_data"]["image"]
    assert frame.getpixel((0, 0)) == (128, 0, 128)


@pytest.mark.asyncio
@pytest.mark.parametrize(("advance", "earlier_dialogue"), [(False, False), (True, False), (True, True)])
async def test_reopened_camera_is_historical_even_when_dialogue_cursor_precedes_it(advance, earlier_dialogue):
    owner = runtime(recent_messages=1, chunk_messages=8, max_images_per_summary=2)
    history = text_history(2) if earlier_dialogue else []
    first_frame = len(history)
    history.extend(image_message(c) for c in ("orange", "red", "blue", "blue", "green"))
    state, session = setup_history(history, owner=owner)
    for text in ("Orange then red.", "Blue twice."):
        assert owner.apply(state, await owner.prepare(state), completion(text))
    if advance:
        request = await owner.prepare(state)
        if earlier_dialogue:
            assert owner.apply(state, request, completion("Earlier text."))
        else:
            assert request is None
        assert state.processed == first_frame + 4

    question = "What is visible now?"
    session.register_history_item("q", {"role": "user", "content": question})
    session.delete_history_item(str(first_frame))
    refresh(state, session)
    assert state.processed == first_frame
    prompt = owner.build_foreground(owner.foreground(state, {}), {}, 64)
    messages = json.loads(prompt["prompt"])
    assert messages[-1]["content"] == [{"type": "image"}, {"type": "text", "text": question}]
    assert "Blue twice." in messages[-2]["content"]
    assert "Earlier visual memory" in messages[-3]["content"][0]["text"]
    assert [im.getpixel((0, 0)) for im in prompt["multi_modal_data"]["image"]] == [(255, 0, 0), (0, 128, 0)]
    repair = await owner.prepare(state)
    assert owner.apply(state, repair, completion("Previously red."))
    updated = owner.build_foreground(owner.foreground(state, {}), {}, 64)
    assert updated["prompt"].index("Previously red.") < updated["prompt"].index("Blue twice.")
    assert len(updated["multi_modal_data"]["image"]) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("note_limit", [1, 2])
@pytest.mark.parametrize("image_limit", [1, 8])
async def test_revised_camera_stays_historical_after_note_retirement(note_limit, image_limit):
    owner = runtime(
        recent_messages=1,
        max_images_per_summary=1,
        visual_summaries_per_merge=1,
        max_long_term_visual_summaries=note_limit,
    )
    owner.max_images = image_limit
    dialogue = [
        {"role": "user", "content": "Remember my number 452."},
        {"role": "assistant", "content": "I will remember it."},
    ]
    frames = [image_message(color) for color in ("red", "blue", "green")]
    state, session = setup_history([*dialogue, *frames], owner=owner)
    for text in ("Red.", "Red.", "Blue.", "Blue."):
        assert owner.apply(state, await owner.prepare(state), completion(text))
    assert len(state.visual.memory.long_term) == note_limit and state.processed == 0

    question = "What is visible now, and what was my number?"
    session.register_history_item("2", image_message("purple"))
    session.register_history_item("q", {"role": "user", "content": question})
    refresh(state, session)
    prompt = owner.build_foreground(owner.foreground(state, {}), {}, 64)
    messages = json.loads(prompt["prompt"])
    assert messages[-1]["content"] == [{"type": "image"}, {"type": "text", "text": question}]
    assert messages[-3:-1] == [
        {"role": message["role"], "content": [{"type": "text", "text": message["content"]}]} for message in dialogue
    ]
    assert messages[-4]["content"].endswith("Blue.")
    pixels = [image.getpixel((0, 0)) for image in prompt["multi_modal_data"]["image"]]
    assert pixels == ([(0, 128, 0)] if image_limit == 1 else [(128, 0, 128), (0, 128, 0)])
    if image_limit > 1:
        assert "Visual source message 3:" in messages[0]["content"][0]["text"]
