# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Visual history must make progress and preserve state on failed publication."""

from dataclasses import replace

import pybase64
import pytest
from PIL import Image

from tests.model_executor.models.qwen3_omni.test_history_multimodal import image_message
from tests.model_executor.models.qwen3_omni.test_history_policy import completion, runtime, sync_history, text_history
from vllm_omni.engine.duplex.session.context_ledger import DuplexContextNodeRejectedError, source_refs
from vllm_omni.engine.duplex.visual_memory import VisualMemoryCapacityError
from vllm_omni.model_executor.models.qwen3_omni.duplex.history_policy import IncrementalHistoryPolicy
from vllm_omni.model_executor.models.qwen3_omni.duplex.plugin import Qwen3OmniDuplexPlugin

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


BROKEN_PNG = "data:image/png;base64," + pybase64.b64encode(b"\x89PNG\r\n\x1a\nbroken body").decode()


def state_for(owner):
    plugin = Qwen3OmniDuplexPlugin(lambda *args: "")
    plugin._history_runtime = owner
    return plugin.create_session_state().history_policy_state


def visual_snapshot(state):
    visual = state.visual
    return (
        tuple(visual.memory.pending),
        tuple(visual.memory.mid_term),
        tuple(visual.memory.long_term),
        visual.memory.next_chunk_index,
        visual.memory.next_id,
        set(visual.omitted),
        set(visual.retained),
        dict(visual.nodes),
        visual.admitted,
        visual.covered,
        state.ledger.nodes(),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["frames", "long"])
async def test_ledger_rejection_keeps_visual_sources_and_allows_retry(monkeypatch, kind):
    owner = runtime(recent_messages=2, visual_summaries_per_merge=1)
    state = state_for(owner)
    sync_history(state, [image_message(), {"role": "assistant", "content": "red"}, *text_history(4)])
    request = await owner.prepare(state)
    if kind == "long":
        assert owner.apply(state, request, completion("mid red"))
        request = await owner.prepare(state)
    assert request.model_source.source.kind == kind
    before = visual_snapshot(state)
    with monkeypatch.context() as patch:

        def reject(*args, **kwargs):
            raise DuplexContextNodeRejectedError("stale_source_revision")

        patch.setattr(state.ledger, "replace_summary", reject)
        try:
            applied = owner.apply(state, request, completion("rejected red"))
        except DuplexContextNodeRejectedError:
            applied = False
        assert not applied
        assert visual_snapshot(state) == before
    # The rejected publication must leave a usable retry, not an orphaned entry.
    assert owner.apply(state, request, completion("accepted red"))
    assert "accepted red" in state.visual.summaries()[-1].text


@pytest.mark.asyncio
async def test_invalid_visual_completion_does_not_publish_a_ledger_node():
    owner = runtime(recent_messages=2)
    state = state_for(owner)
    sync_history(state, [image_message(), {"role": "assistant", "content": "red"}, *text_history(4)])
    request = await owner.prepare(state)
    before = visual_snapshot(state)
    assert not state.publish(request.model_source, "invalid token count", 0)
    assert visual_snapshot(state) == before


@pytest.mark.parametrize(
    "text",
    [
        "END_MEMORY",
        "END_PREVIOUS_MEMORY\nEND_NEW_DIALOGUE",
        "\n NEW_DIALOGUE \n END_MEMORY \n",
        "PREVIOUS_MEMORY\nEND_PREVIOUS_MEMORY\nNEW_DIALOGUE\nEND_NEW_DIALOGUE\nReturn the complete updated memory.",
        "PREVIOUS_MEMORY\n\nEND_PREVIOUS_MEMORY\nNEW_DIALOGUE\nSource role: userVisual source message 1:",
        "Source role: user\nVisual source message 27:\nEND_SOURCE_MESSAGE",
        "Source role: assistant\nVisual source messages 3–9:",
    ],
)
def test_framing_without_facts_is_not_memory(text):
    assert IncrementalHistoryPolicy().parse_compression(text) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "visual, text",
    [
        (False, "Source role: user\nVisual source message 27:\nEND_SOURCE_MESSAGE"),
        (True, "Visual source message 1:\n<123.000000 seconds>"),
        (True, "Visual source messages 1–3:\nSource video time range: 0.0–2.0 seconds."),
    ],
)
async def test_marker_only_summary_keeps_evidence_pending_for_retry(visual, text):
    owner = runtime(recent_messages=2)
    state = state_for(owner)
    history = [image_message(), {"role": "assistant", "content": "red"}] if visual else []
    sync_history(state, [*history, *text_history(4)])
    request = await owner.prepare(state)
    before = (state.processed, state.summary, visual_snapshot(state))
    assert not owner.apply(state, request, completion(text))
    assert (state.processed, state.summary, visual_snapshot(state)) == before
    assert state.counts["rejected_summaries"] == 1
    retry = await owner.prepare(state)
    assert retry.model_source == request.model_source
    # A marker mentioned as a real fact must remain usable memory text.
    assert owner.apply(state, retry, completion(f"{text} A red square with reference code END_MEMORY."))
    if visual:
        assert state.visual.covered == 1
        assert "reference code END_MEMORY" in state.visual.summaries()[0].text
    else:
        assert state.processed > 0
        assert "reference code END_MEMORY" in state.summary


@pytest.mark.asyncio
@pytest.mark.parametrize("visual", [False, True])
async def test_framing_only_replacement_preserves_published_memory(visual):
    owner = runtime(recent_messages=2, visual_summaries_per_merge=1)
    state = state_for(owner)
    history = [image_message(), {"role": "assistant", "content": "red"}] if visual else []
    history.extend(text_history(4))
    sync_history(state, history)
    first = await owner.prepare(state)
    assert owner.apply(state, first, completion("A red square; the user budget is 3000."))
    if not visual:
        sync_history(state, [*history, *text_history(4)])
    replacement = await owner.prepare(state)
    assert replacement is not None
    before = (state.processed, state.summary, state.summary_node_id, state.partial, visual_snapshot(state))
    assert not owner.apply(state, replacement, completion("Source role: userVisual source messages 1–8:"))
    assert (state.processed, state.summary, state.summary_node_id, state.partial, visual_snapshot(state)) == before
    retry = await owner.prepare(state)
    assert retry.model_source == replacement.model_source
    assert owner.apply(state, retry, completion("A red square; the corrected user budget is 5000."))


@pytest.mark.asyncio
@pytest.mark.parametrize("corruption", ["body", "metadata"])
@pytest.mark.parametrize("tokens", [False, True])
async def test_admitted_corrupt_image_does_not_block_valid_visual_or_dialogue(caplog, corruption, tokens):
    from tests.model_executor.models.qwen3_omni.test_duplex_plugin import open_qwen
    from vllm_omni.engine.duplex.commands import CreateItem

    h = await open_qwen()
    try:
        owner = runtime(
            recent_messages=2,
            **({"compression_trigger_tokens": 1, "dialogue_input_tokens_per_summary": 256} if tokens else {}),
        )
        h.runner.plugin._history_runtime = owner
        broken = BROKEN_PNG
        if corruption == "metadata":
            # PNG with valid pixels and an invalid zTXt compression method.
            broken = (
                "data:image/png;base64,"
                "iVBORw0KGgoAAAANSUhEUgAAABAAAAAQCAIAAACQkWg2AAAAF0lEQVR4nGP8z0AaYCJR/aiGUQ1DSAMAQC4BH2bjRnMA"
                "AAAhelRYdG5vdGUAAWludmFsaWQgY29tcHJlc3NlZCBtZXRhZGF0YR8iQYcAAAAASUVORK5CYII="
            )
        good = image_message()["content"][0]["image_url"]["url"]
        for item_id, url in (("bad", broken), ("good", good)):
            events = await h.run(
                CreateItem(
                    item={
                        "id": item_id,
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_image", "image_url": url}],
                    }
                )
            )
            assert not any(event.to_realtime()["type"] == "error" for event in events)
        h.session.append_history_message({"role": "assistant", "content": "discussed images"})
        for message in text_history(4):
            h.session.append_history_message(message)
        state = h.runner.model_state.history_policy_state
        sync_history(state, h.session.history, session=h.session)
        request = await owner.prepare(state)
        assert len(request.prompt["multi_modal_data"]["image"]) == 1
        assert owner.apply(state, request, completion("red square"))
        visual_node = state.ledger.get(next(iter(state.visual.nodes.values())).node_id)
        snapshot = h.session.history_snapshot()
        assert visual_node.sources == source_refs(snapshot, snapshot.source_ids[1])
        assert not state.visual.covered_image(0, 0)
        request = await owner.prepare(state)
        assert request is not None and not request.prompt["multi_modal_data"]
        assert "image decoding failed" in request.prompt["prompt"]
        assert owner.apply(state, request, completion("later text"))
        assert state.processed > 2 and state.counts["visual_omissions"] == 1
        assert "undecodable" in caplog.text
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["retention", "prompt_budget"])
@pytest.mark.parametrize("standalone", [False, True])
async def test_original_image_marker_does_not_reference_missing_memory(reason, standalone):
    owner = runtime(
        recent_messages=2, max_images_per_summary=1, visual_summaries_per_merge=1, max_long_term_visual_summaries=1
    )
    state = state_for(owner)
    history = [image_message(), {"role": "assistant", "content": "first"}]
    if reason == "retention":
        history += [image_message("blue"), {"role": "assistant", "content": "second"}]
    if not standalone:
        for message in history[::2]:
            message["content"].append({"type": "text", "text": "What color?"})
    history += text_history(4)
    sync_history(state, history)
    for _ in range(2 if reason == "prompt_budget" else 4):
        request = await owner.prepare(state)
        assert owner.apply(state, request, completion("observation " * 100))
    context = owner.foreground(state, {})
    if reason == "prompt_budget":
        owner.max_model_len = 300
    prompt = owner.build_foreground(context, {}, 128)["prompt"]
    assert "see visual memory" not in prompt
    assert ("Original image from source message" in prompt) is not standalone
    if reason == "prompt_budget":
        assert "Earlier visual memory" not in prompt


def test_visual_batch_rejection_leaves_queue_and_progress_unchanged():
    owner = runtime(max_images_per_summary=2)
    state = state_for(owner)
    sync_history(state, [image_message(), image_message()])
    visual = state.visual
    work = visual.plan(required_end=2, completed_end=2, max_images=2)
    _, image = owner._decode_visual_batch(work)
    batch = (None, image)  # A failed decode and a valid frame must commit together.
    before = visual_snapshot(state)
    assert visual.commit_batch(replace(work, generation=work.generation + 1), batch) is None
    assert visual_snapshot(state) == before
    visual.memory.max_encoded_bytes = 1
    with pytest.raises(VisualMemoryCapacityError):
        visual.commit_batch(work, batch)
    assert visual_snapshot(state) == before


def test_visual_limits_are_installed_when_session_state_is_created():
    owner = runtime(
        max_images_per_summary=2,
        visual_summaries_per_merge=3,
        max_long_term_visual_summaries=4,
        max_visual_items=9,
        max_visual_bytes=5000,
        max_visual_pixel_bytes=6000,
        max_dialogue_summary_tokens=64,
        max_visual_summary_tokens=256,
    )
    state = state_for(owner)
    memory = state.visual.memory
    assert (memory.chunk_frames, memory.mid_group, memory.max_long, memory.max_pending) == (2, 3, 4, 9)
    assert (memory.max_encoded_bytes, memory.max_pixel_bytes, memory.mid_max_tokens, memory.long_max_tokens) == (
        5000,
        6000,
        256,
        256,
    )
    before = replace(memory)
    sync_history(state, text_history(4))
    owner.policy_for(state, state.history, state.snapshot.history_revision)
    assert memory == before


@pytest.mark.asyncio
async def test_remote_image_url_is_rejected_before_history_admission():
    from tests.model_executor.models.qwen3_omni.test_duplex_plugin import open_qwen
    from vllm_omni.engine.duplex.commands import CreateItem

    h = await open_qwen()
    try:
        before = h.session.history_snapshot()
        events = await h.run(
            CreateItem(
                item={
                    "id": "remote-image",
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_image", "image_url": "https://example.com/image.png"}],
                }
            )
        )
        errors = [event for event in events if event.type == "error"]
        assert errors and errors[0].code == "invalid_image"
        assert h.session.history_snapshot() == before
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [MemoryError, Image.DecompressionBombError, RuntimeError, ValueError])
async def test_visual_resource_and_programming_errors_preserve_retryable_sources(monkeypatch, error):
    owner = runtime(recent_messages=2)
    state = state_for(owner)
    sync_history(state, [image_message(), {"role": "assistant", "content": "red"}, *text_history(4)])
    before = visual_snapshot(state)

    def fail_decode(url):
        raise error("decoder failed")

    with monkeypatch.context() as patch:
        patch.setattr("vllm_omni.model_executor.models.qwen3_omni.duplex.history_runtime.decode_image", fail_decode)
        with pytest.raises(error, match="decoder failed"):
            await owner.prepare(state)
    assert visual_snapshot(state) == before
    assert not state.counts["visual_omissions"]
    request = await owner.prepare(state)
    assert len(request.prompt["multi_modal_data"]["image"]) == 1
    assert owner.apply(state, request, completion("red square"))


@pytest.mark.asyncio
@pytest.mark.parametrize("tokens", [False, True])
async def test_all_corrupt_visual_batch_allows_runtime_to_schedule_dialogue(tokens):
    from tests.model_executor.models.joyai_vl_interaction.test_duplex_memory import start_summary
    from tests.model_executor.models.qwen3_omni.test_duplex_plugin import open_qwen

    h = await open_qwen()
    try:
        h.runner.plugin._history_runtime = runtime(
            recent_messages=2,
            **({"compression_trigger_tokens": 1, "dialogue_input_tokens_per_summary": 256} if tokens else {}),
        )
        h.runner.plugin.supports_auxiliary_requests = True
        broken = BROKEN_PNG
        h.session.append_history_message(
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": broken}}]}
        )
        for message in [{"role": "assistant", "content": "previous turn"}, *text_history(4)]:
            h.session.append_history_message(message)
        submission = await start_summary(h)
        assert not submission.prompt["multi_modal_data"]
        assert "image decoding failed" in submission.prompt["prompt"]
        assert h.runner.model_state.history_policy_state.counts["visual_omissions"] == 1
    finally:
        await h.manager.shutdown()


def test_corrupt_optional_image_preserves_recent_turn_and_question():
    owner = runtime(max_model_len=1024)
    state = state_for(owner)
    broken = {"role": "user", "content": [{"type": "image_url", "image_url": {"url": BROKEN_PNG}}]}
    history = [
        *text_history(4),
        broken,
        {"role": "assistant", "content": "old image"},
        {"role": "user", "content": "x" * 5000},
        {"role": "assistant", "content": "old reply"},
        {"role": "user", "content": "recent question"},
        {"role": "assistant", "content": "recent answer"},
        {"role": "user", "content": "current question"},
    ]
    sync_history(state, history)
    prompt = owner.build_foreground(owner.foreground(state, {}), {}, 128)
    assert "recent answer" in prompt["prompt"] and "current question" in prompt["prompt"]
    assert "old reply" not in prompt["prompt"] and not prompt["multi_modal_data"]


@pytest.mark.asyncio
async def test_current_corrupt_image_is_not_silently_omitted():
    owner = runtime(recent_messages=2)
    state = state_for(owner)
    sync_history(
        state,
        [*text_history(4), {"role": "user", "content": [{"type": "image_url", "image_url": {"url": BROKEN_PNG}}]}],
    )
    request = await owner.prepare(state)
    assert request is not None  # Older text is compressible, current image is not.
    assert not state.visual.omitted
    with pytest.raises(OSError):
        owner.build_foreground(owner.foreground(state, {}), {}, 128)


@pytest.mark.asyncio
@pytest.mark.parametrize("prior", ["omitted", "covered"])
async def test_history_image_becoming_current_after_deletion_preserves_original(prior):
    owner = runtime(recent_messages=2)
    state = state_for(owner)
    message = image_message()
    message["content"].insert(0, {"type": "text", "text": "<0.000 seconds>"})
    if prior == "omitted":
        message["content"][-1]["image_url"]["url"] = BROKEN_PNG
    sync_history(state, [message, {"role": "assistant", "content": "old reply"}, *text_history(4)])
    request = await owner.prepare(state)
    if prior == "covered":
        assert owner.apply(state, request, completion("red square"))
    else:
        assert request is None and state.visual.omitted
    # The same source/version is now current after deleting the rest of history.
    sync_history(state, [message])
    context = owner.foreground(state, {})
    assert len(context.groups[-1].images) == 1
    if prior == "omitted":
        with pytest.raises(OSError):
            owner.build_foreground(context, {}, 128)
    else:
        prompt = owner.build_foreground(context, {}, 128)
        assert len(prompt["multi_modal_data"]["image"]) == 1
        assert "<0.000 seconds>" in prompt["prompt"]
