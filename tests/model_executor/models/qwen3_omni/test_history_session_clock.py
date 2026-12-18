# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Session camera clock and retention-based dialogue compression."""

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
from tests.model_executor.models.qwen3_omni.test_history_visual_tail import camera
from vllm_omni.config.stage_config import DuplexSessionRuntimeConfig
from vllm_omni.engine.duplex.config import DuplexSessionConfig
from vllm_omni.engine.duplex.plugin import DuplexRuntimeConfigError
from vllm_omni.engine.duplex.session.engine_session import DuplexEngineSession
from vllm_omni.engine.duplex.session.visual_history import VisualWork
from vllm_omni.model_executor.models.qwen3_omni.duplex.history_policy import HistoryLimits
from vllm_omni.model_executor.models.qwen3_omni.duplex.history_prompt import PromptGroup

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize(
    "options",
    [
        dict(keep_recent_dialogue_tokens=10),
        dict(compression_trigger_tokens=50, keep_recent_dialogue_tokens=10, dialogue_input_tokens_per_summary=30),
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
    owner = runtime(
        camera_timestamps=True,
        compression_trigger_tokens=1024,
        keep_recent_image_tokens=310,
        keep_recent_dialogue_tokens=300,
    )
    st = owner.create_state()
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


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [False, True])
async def test_bare_camera_stream_triggers_visual_first_without_text_or_client_clock(enabled):
    owner = runtime(
        camera_timestamps=enabled,
        compression_trigger_tokens=1200,
        keep_recent_dialogue_tokens=350,
        keep_recent_image_tokens=350,
    )
    owner.max_images = 100
    state = owner.create_state()
    h = [*text_history(2), *[image_message("blue") for _ in range(10)]]
    sync_history(state, h)
    req = await owner.prepare(state)
    assert req is not None and isinstance(req.model_source, VisualWork)
    assert "single short paragraph for each distinct scene" in req.prompt["prompt"]
    assert "tokens" not in req.prompt["prompt"]
    assert ("seconds>" in req.prompt["prompt"]) is enabled
    assert len(req.prompt["multi_modal_data"]["image"]) == 8
    assert owner.apply(state, req, completion("Blue tiles."))
    assert await owner.prepare(state) is None
    assert not state.summary
    sync_history(state, [*h, {"role": "user", "content": "Which tiles?"}])
    prompt = owner.build_foreground(owner.foreground(state, {}), {}, 64)
    assert ("Source video time range" in prompt["prompt"]) is enabled
    assert "message 0" in prompt["prompt"] and "message 1" in prompt["prompt"]
    assert len(prompt["multi_modal_data"]["image"]) == 2
    assert "Original image" not in prompt["prompt"]


@pytest.mark.asyncio
async def test_retention_works_past_eight_messages_and_preserves_whole_turns():
    history = text_history(32)
    probe = runtime()
    s = probe.create_state()
    sync_history(s, history)
    costs = [probe._source_tokens(PromptGroup.from_history(s, i, i + 2)) for i in range(0, len(history), 2)]
    owner = runtime(
        compression_trigger_tokens=sum(costs) - 1, keep_recent_dialogue_tokens=sum(costs[-4:]), chunk_messages=1
    )
    state = owner.create_state()
    sync_history(state, history)
    req = await owner.prepare(state)
    assert req.model_source.end == 24
    assert "message 23" in req.prompt["prompt"] and "message 24" not in req.prompt["prompt"]
    assert owner.apply(state, req, completion("Earlier facts."))
    assert await owner.prepare(state) is None
    assert state.processed == 24
    assert len(owner.foreground(state, {}).groups) == 4


@pytest.mark.asyncio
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


@pytest.mark.parametrize("policy", [None, "full_history", "incremental"])
@pytest.mark.parametrize("enabled", [None, False, True])
def test_server_camera_timestamps_are_opt_in(policy, enabled):
    session = DuplexEngineSession(
        session_id="upload", config=DuplexSessionConfig(model="test"), _clock=lambda: 12.5, created_monotonic=10.0
    )
    session.register_history_item("photo", image_message("red"))
    session.register_history_item("stamped", camera(15))
    session.register_history_item("question", {"role": "user", "content": "Describe the images."})
    plugin = plugin_for(policy, camera_timestamps=enabled)
    state = plugin.create_session_state()
    if plugin.uses_history_context:
        snapshot = session.history_snapshot()
        session.context_ledger.refresh(snapshot)
        plugin.bind_history_context(state=state, snapshot=snapshot, ledger=session.context_ledger)
    prompt = plan(plugin, session.history, state=state)
    assert prompt["prompt"].count("<2.500000 seconds>") == int(enabled is True)
    assert prompt["prompt"].count("<15.000 seconds>") == 1
    assert len(prompt["multi_modal_data"]["image"]) == 2
    assert len(session.history[0]["content"]) == 1


def test_camera_timestamps_reconfigure_without_changing_policy():
    plugin = plugin_for()
    for enabled in (True, False):
        plugin.configure_server(DuplexSessionRuntimeConfig(model_custom_options={"history_camera_timestamps": enabled}))
        assert plugin.uses_history_context is enabled
    with pytest.raises(DuplexRuntimeConfigError, match="model_custom_options"):
        plugin.configure_server(DuplexSessionRuntimeConfig(model_custom_options={"history_camera_timestamps": "false"}))


@pytest.mark.parametrize(
    "options",
    [{}, {"compression_trigger_tokens": 1536}, {"compression_trigger_tokens": 1536, "keep_recent_image_tokens": 512}],
)
def test_timed_images_are_identical_before_compression_on_both_policies(options):
    clock = Mock(return_value=30.25)
    session = DuplexEngineSession(
        session_id="same", config=DuplexSessionConfig(model="test"), _clock=clock, created_monotonic=30.0
    )
    history = [image_message("blue"), {"role": "user", "content": "Describe the image."}]
    for i, m in enumerate(history):
        session.register_history_item(str(i), m)
    snapshot = session.history_snapshot()
    session.context_ledger.refresh(snapshot)
    rendered = []
    for policy in ("full_history", "incremental"):
        plugin = plugin_for(policy, history_limits=options, camera_timestamps=True)
        state = plugin.create_session_state()
        assert plugin.uses_history_context
        plugin.bind_history_context(state=state, snapshot=snapshot, ledger=session.context_ledger)
        actual = plan(plugin, history, state=state, runtime={"instructions": "Describe camera observations."})
        rendered.append([m for m in json.loads(actual["prompt"]) if m["role"] == "user"])
        assert actual["prompt"].count("<0.250000 seconds>") == 1
    assert rendered[0] == rendered[1]
    assert len(history[0]["content"]) == 1


@pytest.mark.asyncio
async def test_retention_makes_progress_after_repeated_camera_batches_and_merge():
    owner = runtime(
        camera_timestamps=True,
        compression_trigger_tokens=1000,
        keep_recent_image_tokens=220,
        keep_recent_dialogue_tokens=300,
        max_images_per_summary=4,
        visual_summaries_per_merge=2,
    )
    owner.max_images = 100
    state = owner.create_state()
    h = [image_message("blue") for _ in range(16)]
    sync_history(state, h)
    for i in range(2):
        req = await owner.prepare(state)
        assert req.model_source.source.kind == "frames"
        assert len(req.prompt["multi_modal_data"]["image"]) == 4
        assert owner.apply(state, req, completion(f"Blue object at position {i}"))
    req = await owner.prepare(state)
    assert req.model_source.source.kind == "long"
    assert "single short paragraph for each distinct scene" in req.prompt["prompt"]
    assert "tokens" not in req.prompt["prompt"]
    assert req.prompt["prompt"].count("Source video time range") == 2
    assert owner.apply(state, req, completion("Two blue objects"))
    assert state.visual.covered == 8
    assert not state.summary


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "options",
    [{}, {"compression_trigger_tokens": 600}, {"compression_trigger_tokens": 600, "keep_recent_image_tokens": 200}],
)
async def test_camera_retention_changes_only_the_window(options):
    owner = runtime(camera_timestamps=True, **options)
    owner.max_images = 100
    state = owner.create_state()
    frames = [image_message("blue") for _ in range(12)]
    sync_history(state, frames)
    request = await owner.prepare(state)
    assert request is not None and isinstance(request.model_source, VisualWork)
    assert "compact timeline" in request.prompt["prompt"]
    assert "seconds>" in request.prompt["prompt"]
    assert 0 < len(request.prompt["multi_modal_data"]["image"]) < len(frames)
    assert owner.apply(state, request, completion("Blue tiles."))
    sync_history(state, [*frames, {"role": "user", "content": "What color?"}])
    prompt = owner.build_foreground(owner.foreground(state, {}), {}, 64)
    assert "Blue tiles." in prompt["prompt"]
    assert "Original image" not in prompt["prompt"]
    assert len(prompt["multi_modal_data"]["image"]) == len(frames) - state.visual.covered
    assert all(len(frame["content"]) == 1 for frame in frames)


@pytest.mark.asyncio
@pytest.mark.parametrize("options", [{}, {"keep_recent_image_tokens": 220}])
async def test_visual_priority_does_not_depend_on_image_retention(options):
    owner = runtime(compression_trigger_tokens=1100, dialogue_input_tokens_per_summary=100, **options)
    owner.max_images = 100
    state = owner.create_state()
    # The old dialogue alone fits. A burst of observations crosses the shared trigger.
    dialogue = text_history(4)
    frames = [image_message("red") for _ in range(12)]
    sync_history(state, [*dialogue, *frames])
    request = await owner.prepare(state)
    assert request is not None and isinstance(request.model_source, VisualWork)
    assert owner.apply(state, request, completion("A red square appeared."))
    assert not state.summary and state.processed == 0
    prompt = owner.build_foreground(owner.foreground(state, {}), {}, 64)["prompt"]
    assert "message 0" in prompt and "message 3" in prompt
    assert "Original image from source" not in prompt


@pytest.mark.asyncio
async def test_visual_note_ranges_match_in_foreground_and_merge():
    owner = runtime(recent_messages=2, max_images_per_summary=2, visual_summaries_per_merge=2)
    state = owner.create_state()
    history = [camera(i) for i in range(4)]
    for frame, seconds in zip(history, ("0", "1.2500", "2.00", "3"), strict=True):
        frame["content"][0]["text"] = f"<{seconds} seconds>"
    sync_history(state, [*history, *text_history(4)])
    for note in ("Opened the box.", "Closed the box."):
        request = await owner.prepare(state)
        assert owner.apply(state, request, completion(note))
    foreground = owner.build_foreground(owner.foreground(state, {}), {}, 64)
    merge = await owner.prepare(state)
    assert merge.model_source.source.kind == "long"
    for prompt in (foreground["prompt"], merge.prompt["prompt"]):
        assert "Source video time range: 0–1.2500 seconds." in prompt
        assert "Source video time range: 2.00–3 seconds." in prompt
    assert owner.apply(state, merge, completion("Opened and closed the box."))
    recalled = owner.build_foreground(owner.foreground(state, {}), {}, 64)
    assert "Source video time range: 0–3 seconds." in recalled["prompt"]
