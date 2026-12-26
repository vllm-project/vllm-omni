# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Retain recent dialogue and time-ordered camera evidence under media and token pressure."""

import json
from unittest.mock import Mock

import pytest

from tests.model_executor.models.qwen3_omni.test_history_full import plan, plugin_for
from tests.model_executor.models.qwen3_omni.test_history_multimodal import image_message
from tests.model_executor.models.qwen3_omni.test_history_policy import (
    audio_message,
    completion,
    runtime,
    sync_history,
    text_history,
)
from vllm_omni.config.stage_config import DuplexSessionRuntimeConfig
from vllm_omni.engine.duplex.config import DuplexSessionConfig
from vllm_omni.engine.duplex.plugin import DuplexRuntimeConfigError
from vllm_omni.engine.duplex.session.engine_session import DuplexEngineSession
from vllm_omni.engine.duplex.session.visual_history import VisualWork
from vllm_omni.model_executor.models.qwen3_omni.duplex.history_policy import HistoryLimits
from vllm_omni.model_executor.models.qwen3_omni.duplex.history_prompt import PromptGroup

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def camera(index: int) -> dict:
    message = image_message("blue" if index % 2 else "red")
    message["content"].insert(0, {"type": "text", "text": f"<{index}.000 seconds>"})
    return message


def test_visual_tail_is_optional_and_requires_a_larger_trigger():
    assert HistoryLimits(keep_recent_image_tokens=None).keep_recent_image_tokens is None
    limits = HistoryLimits(
        compression_trigger_tokens=500, keep_recent_image_tokens=200, keep_recent_dialogue_tokens=None
    )
    assert limits.keep_recent_image_tokens == 200
    for trigger, target in [(None, 100), (100, 100), (100, 101), (100, 0), (100, -1), (100, True)]:
        with pytest.raises(ValueError, match="keep_recent_image_tokens"):
            HistoryLimits(compression_trigger_tokens=trigger, keep_recent_image_tokens=target)


@pytest.mark.parametrize(
    "options",
    [
        dict(compression_trigger_tokens=None, keep_recent_dialogue_tokens=10, keep_recent_image_tokens=None),
        dict(
            compression_trigger_tokens=50,
            keep_recent_dialogue_tokens=10,
            keep_recent_image_tokens=None,
            dialogue_input_tokens_per_summary=30,
        ),
        dict(compression_trigger_tokens=50, keep_recent_dialogue_tokens=40, keep_recent_image_tokens=10),
    ],
)
def test_invalid_retention_limits(options):
    with pytest.raises(ValueError):
        HistoryLimits(**options)


def test_timestamp_survives_deletion_and_does_not_change_protocol_or_pcm():
    clock = Mock(return_value=10.25)
    session = DuplexEngineSession(
        session_id="clock", config=DuplexSessionConfig(model="test"), created_monotonic=10.0, _clock=clock
    )
    st = runtime(camera_timestamps=True).create_state()
    session.register_history_item("first", image_message("green"))
    clock.return_value = 12.5
    session.register_history_item("second", image_message("red"))
    clock.return_value = 15.0
    session.register_history_item("explicit", camera(15))
    msg, _ = audio_message(0)
    session.register_history_item("mic", msg)
    mixed = image_message("blue")
    mixed["content"].append(dict(type="text", text="What is this?"))
    session.register_history_item("mixed", mixed)
    sync_history(st, session.history, session=session)
    assert st.history[0]["content"][0]["text"] == "<0.250000 seconds>"
    assert st.history[1]["content"][0]["text"] == "<2.500000 seconds>"
    assert st.history[2] == camera(15)
    assert st.history[3]["content"] is msg["content"]
    assert st.history[4] == mixed
    assert len(session.history[1]["content"]) == 1
    session.delete_history_item("first")
    clock.return_value = 20.0
    sync_history(st, session.history, session=session)
    assert st.history[0]["content"][0]["text"] == "<2.500000 seconds>"
    assert session.history_snapshot().source_times_s == (2.5, 5.0, 5.0, 5.0)
    session.delete_history_item("second")
    session.register_history_item("second", image_message("red"))
    assert session.history_snapshot().source_times_s[-1] == 10.0


@pytest.mark.parametrize("enabled", [None, False, True])
def test_camera_clock_is_opt_in_and_preserves_client_timestamps_across_policies(enabled):
    session = DuplexEngineSession(
        session_id="upload", config=DuplexSessionConfig(model="test"), _clock=lambda: 12.5, created_monotonic=10.0
    )
    session.register_history_item("photo", image_message())
    session.register_history_item("stamped", camera(15))
    session.register_history_item("question", {"role": "user", "content": "Describe the images."})
    snapshot = session.history_snapshot()
    session.context_ledger.refresh(snapshot)
    rendered = []
    for policy in ("full_history", "incremental"):
        plugin = plugin_for(policy, camera_timestamps=enabled)
        state = plugin.create_session_state()
        if plugin.uses_history_context:
            plugin.bind_history_context(state=state, snapshot=snapshot, ledger=session.context_ledger)
        prompt = plan(plugin, session.history, state=state)
        assert prompt["prompt"].count("<2.500000 seconds>") == int(enabled is True)
        assert prompt["prompt"].count("<15.000 seconds>") == 1
        assert len(prompt["multi_modal_data"]["image"]) == 2
        rendered.append([m for m in json.loads(prompt["prompt"]) if m["role"] == "user"])
    assert rendered[0] == rendered[1]
    assert len(session.history[0]["content"]) == 1


def test_camera_timestamps_reconfigure_without_changing_policy():
    plugin = plugin_for()
    assert not plugin.uses_history_context
    for enabled in (True, False):
        plugin.configure_server(DuplexSessionRuntimeConfig(model_custom_options={"history_camera_timestamps": enabled}))
        assert plugin.uses_history_context is enabled
    with pytest.raises(DuplexRuntimeConfigError, match="model_custom_options"):
        plugin.configure_server(DuplexSessionRuntimeConfig(model_custom_options={"history_camera_timestamps": "false"}))


@pytest.mark.parametrize("chunk, expected", [(None, 24), (1, 2)])
async def test_retention_works_past_eight_messages_and_preserves_whole_turns(chunk, expected):
    history = text_history(32)
    probe = runtime()
    s = probe.create_state()
    sync_history(s, history)
    costs = [probe._source_tokens(PromptGroup.from_history(s, i, i + 2)) for i in range(0, len(history), 2)]
    owner = runtime(
        compression_trigger_tokens=sum(costs) - 1, keep_recent_dialogue_tokens=sum(costs[-4:]), chunk_messages=chunk
    )
    state = owner.create_state()
    sync_history(state, history)
    req = await owner.prepare(state)
    assert req.model_source.end == expected
    assert f"message {expected - 1}" in req.prompt["prompt"] and f"message {expected}" not in req.prompt["prompt"]
    assert owner.apply(state, req, completion("Earlier facts."))
    assert await owner.prepare(state) is None
    assert state.processed == expected
    assert len(owner.foreground(state, {}).groups) == (len(history) - expected) // 2


async def test_audio_pressure_and_unanswered_turn_take_priority():
    owner = runtime(
        compression_trigger_tokens=5000,
        keep_recent_dialogue_tokens=1024,
        keep_recent_image_tokens=512,
        audio_summary_trigger_bytes=10,
    )
    state = owner.create_state()
    msg, payload = audio_message(0)
    state.retain([((msg["content"],), payload)], owner.limits)
    history = [
        msg,
        {"role": "assistant", "content": "A"},
        image_message("red"),
        {"role": "user", "content": "Current question"},
    ]
    sync_history(state, history)
    req = await owner.prepare(state)
    assert req.model_source.end == 2
    assert len(req.prompt["multi_modal_data"]["audio"]) == 1
    assert "Current question" not in req.prompt["prompt"]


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
        keep_recent_image_tokens=None,  # Measure retention using the trigger as the image budget.
        dialogue_input_tokens_per_summary=3328,
        max_images_per_summary=100,
        max_model_len=65536,
    )
    owner.max_images = max_images
    state = owner.create_state()
    sync_history(state, [*(camera(i) for i in range(20)), *text_history(4)])
    request = await owner.prepare(state)
    assert request.model_source.source.kind == "frames"
    assert len(request.model_source.source.covered_ids) <= 20 - retained
    assert owner.apply(state, request, completion("Earlier images show a red cup."))
    context = owner.foreground(state, {"type": "conversation"})
    assert sum(len(group.images) for group in context.groups) >= retained


@pytest.mark.parametrize("dialogue_messages, keep_dialogue", [(4, 350), (0, 350), (0, None)])
async def test_dialogue_chunk_does_not_limit_camera_progress(dialogue_messages, keep_dialogue):
    owner = runtime(
        compression_trigger_tokens=1200,
        keep_recent_dialogue_tokens=keep_dialogue,
        keep_recent_image_tokens=350,
        chunk_messages=4,
    )
    owner.max_images = 100
    state = owner.create_state()
    history = text_history(dialogue_messages)
    for added, covered in ((10, 8), (8, 16)):
        history.extend(image_message("blue") for _ in range(added))
        sync_history(state, history)
        request = await owner.prepare(state)
        assert request is not None and isinstance(request.model_source, VisualWork)
        assert len(request.prompt["multi_modal_data"]["image"]) == 8
        assert owner.apply(state, request, completion("Two players on court."))
        assert state.visual.covered == covered


@pytest.mark.parametrize(
    "clock, limits, expected_compressed",
    [
        (False, {}, 1),
        (True, {"keep_recent_dialogue_tokens": 350, "keep_recent_image_tokens": 350}, 8),
        (False, {"dialogue_input_tokens_per_summary": 32, "keep_recent_image_tokens": 350}, 8),
    ],
)
async def test_camera_burst_compresses_before_recent_dialogue(clock, limits, expected_compressed):
    owner = runtime(camera_timestamps=clock, compression_trigger_tokens=1200, **limits)
    owner.max_images = 100
    state = owner.create_state()
    qa = [
        {"role": "user", "content": "Which player served the ball first?"},
        {"role": "assistant", "content": "The player in the white shirt."},
    ]
    frames = [image_message("blue") for _ in range(10)]
    sync_history(state, [*qa, *frames[:5]])
    assert await owner.prepare(state) is None
    sync_history(state, [*qa, *frames])
    request = await owner.prepare(state)
    assert ("seconds>" in request.prompt["prompt"]) is clock
    compressed = len(request.prompt["multi_modal_data"]["image"])
    assert compressed == expected_compressed
    assert owner.apply(state, request, completion("Two players on court."))
    if limits.get("keep_recent_image_tokens") is not None:
        frames.append(image_message("green"))
        sync_history(state, [*qa, *frames])
        assert await owner.prepare(state) is None
    sync_history(state, [*qa, *frames, {"role": "user", "content": "What happened next?"}])
    prompt = owner.build_foreground(owner.foreground(state, {}), {}, 64)
    text = prompt["prompt"]
    assert ("Source video time range" in text) is clock
    assert "Two players" in text and "Original image" not in text
    assert "white shirt" in text and "served the ball first" in text
    assert [m["role"] for m in json.loads(text)][-2:] == ["assistant", "user"]
    assert len(prompt["multi_modal_data"]["image"]) == len(frames) - compressed
    if limits.get("keep_recent_image_tokens") is not None:
        assert prompt["multi_modal_data"]["image"][-1].getpixel((0, 0)) == (0, 128, 0)
    assert all(len(frame["content"]) == 1 for frame in frames)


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
    original = request.model_source.source.covered_ids
    assert not owner.apply(state, request, completion("fragment", reason="length"))
    assert not state.visual.covered
    before = owner.build_foreground(owner.foreground(state, {}), {}, 64)
    assert len(before["multi_modal_data"]["image"]) == 11
    retry = await owner.prepare(state)
    prefix = retry.model_source.source.covered_ids
    assert 0 < len(prefix) < len(original) and prefix == original[: len(prefix)]
    assert owner.apply(state, retry, completion("Two players."))
    remaining = await owner.prepare(state)
    assert remaining.model_source.source.covered_ids[0] == original[len(prefix)]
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


async def test_small_tail_keeps_the_most_recent_observation_for_a_camera_only_response(mocker):
    owner = runtime(compression_trigger_tokens=220, keep_recent_image_tokens=1, dialogue_input_tokens_per_summary=200)
    state = owner.create_state()
    sync_history(state, [camera(0), camera(1)])
    cost = mocker.spy(owner, "_source_tokens")
    request = await owner.prepare(state)
    assert cost.call_count <= 2
    assert owner.apply(state, request, completion("First frame is red."))
    context = owner.foreground(state, {})
    assert state.visual.covered == 1
    assert len(owner.build_foreground(context, {}, 64)["multi_modal_data"]["image"]) == 1


@pytest.mark.parametrize("image_target", [None, 350])
async def test_old_image_does_not_block_dialogue_or_leak_into_its_summary(image_target):
    owner = runtime(
        compression_trigger_tokens=800, keep_recent_image_tokens=image_target, dialogue_input_tokens_per_summary=1024
    )
    state = owner.create_state()
    sync_history(state, [camera(0), *text_history(48), {"role": "user", "content": "New question"}])
    visual = await owner.prepare(state)
    assert "<0.000 seconds>" in visual.prompt["prompt"]
    assert owner.apply(state, visual, completion("Red object."))
    dialogue = await owner.prepare(state)
    text = dialogue.prompt["prompt"]
    assert "message 0" in text and "New question" not in text
    assert "seconds>" not in text and "Original image" not in text
    assert owner.apply(state, dialogue, completion("Earlier conversation."))
    assert "New question" in owner.build_foreground(owner.foreground(state, {}), {}, 64)["prompt"]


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


async def test_visual_note_ranges_match_in_foreground_and_merge():
    owner = runtime(
        compression_trigger_tokens=1,
        dialogue_input_tokens_per_summary=64,
        max_images_per_summary=2,
        visual_summaries_per_merge=2,
    )
    state = owner.create_state()
    history = [camera(i) for i in range(4)]
    for frame, seconds in zip(history, ("0", "1.2500", "2.00", "3"), strict=True):
        frame["content"][0]["text"] = f"<{seconds} seconds>"
    sync_history(state, [*history, *text_history(4)])
    for note in ("Opened the box.", "Closed the box."):
        request = await owner.prepare(state)
        assert len(request.prompt["multi_modal_data"]["image"]) == 2
        assert owner.apply(state, request, completion(note * 10))
    foreground = owner.build_foreground(owner.foreground(state, {}), {}, 64)
    merge = await owner.prepare(state)
    assert merge.model_source.source.kind == "long"
    assert "Opened the box." in merge.prompt["prompt"] and "Closed the box." in merge.prompt["prompt"]
    for prompt in (foreground["prompt"], merge.prompt["prompt"]):
        assert "Source video time range: 0–1.2500 seconds." in prompt
        assert "Source video time range: 2.00–3 seconds." in prompt
    assert owner.apply(state, merge, completion("Opened and closed the box."))
    recalled = owner.build_foreground(owner.foreground(state, {}), {}, 64)
    assert "Source video time range: 0–3 seconds." in recalled["prompt"]


@pytest.mark.parametrize("image_limit", [8, 128])
def test_fitting_recent_images_does_not_preprocess_every_prefix(mocker, image_limit):
    owner = runtime(max_model_len=100000)
    owner.max_images = image_limit
    state = owner.create_state()
    frames = [camera(i) for i in range(100)]
    sync_history(state, [*frames, {"role": "user", "content": "What did you see?"}])
    count = mocker.spy(owner, "_input_tokens")
    prompt = owner.build_foreground(owner.foreground(state, {}), {}, 128)
    retained = min(len(frames), image_limit)
    assert len(prompt["multi_modal_data"]["image"]) == retained
    assert f"<{100 - retained}.000 seconds>" in prompt["prompt"]
    if retained < len(frames):
        assert f"<{99 - retained}.000 seconds>" not in prompt["prompt"]
    assert sum(len(call.args[2]) for call in count.call_args_list) <= 2 * len(frames)
