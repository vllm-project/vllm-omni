# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Token-triggered history compression and independently bounded source batches."""

import asyncio
import threading
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image
from vllm.config import ModelConfig
from vllm.config.multimodal import MultiModalConfig

from tests.model_executor.models.qwen3_omni.test_history_multimodal import image_message
from tests.model_executor.models.qwen3_omni.test_history_policy import (
    IdleHistoryPolicy,
    Processor,
    audio_message,
    completion,
    runtime,
    sync_history,
)
from vllm_omni.config.stage_config import load_deploy_config
from vllm_omni.model_executor.models.qwen3_omni.duplex.history_prompt import PromptGroup
from vllm_omni.model_executor.models.qwen3_omni.duplex.history_state import AudioEntry
from vllm_omni.model_executor.models.qwen3_omni.duplex.plugin import Qwen3OmniDuplexPlugin

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class GeometryProcessor:
    image_token = "<|image_pad|>"
    audio_token = "<|audio_pad|>"
    video_token = "<|video_pad|>"

    def __init__(self, native_count=123):
        self.feature_calls = 0
        self.native_count = native_count
        self.image_processor = SimpleNamespace(
            do_resize=True,
            merge_size=2,
            get_number_of_image_patches=lambda height, width: height * width,
        )

    def tokenizer(self, text, **kwargs):
        return {"input_ids": [list(range(len(text[0].replace(self.image_token, "i"))))]}

    def __call__(self, **kwargs):
        self.feature_calls += 1
        return {"input_ids": [list(range(self.native_count))]}


@pytest.mark.parametrize(
    ("prompt", "sizes", "expected"),
    [("x<|image_pad|>y", [(4, 4)], 6), ("a<|image_pad|>b<|image_pad|>c", [(4, 4), (8, 4)], 15)],
)
def test_image_geometry_count_does_not_extract_unused_pixel_features(prompt, sizes, expected):
    owner = runtime()
    owner.processor = processor = GeometryProcessor(expected)
    images = [Image.new("RGB", size) for size in sizes]
    assert owner._input_tokens(prompt, (), images) == expected
    assert processor.feature_calls == 0


@pytest.mark.parametrize(
    "unsupported",
    [
        "audio",
        "no_geometry",
        "resize_disabled",
        "placeholder_mismatch",
        "placeholder_literal",
        "audio_token",
        "video_token",
    ],
)
def test_image_geometry_count_preserves_native_fallback(unsupported):
    owner = runtime()
    owner.processor = processor = GeometryProcessor()
    prompt = "x<|image_pad|>y"
    audio: tuple[np.ndarray, ...] = ()
    if unsupported == "audio":
        audio = (np.zeros(160, dtype=np.float32),)
    elif unsupported == "no_geometry":
        processor.image_processor.get_number_of_image_patches = None
    elif unsupported == "resize_disabled":
        processor.image_processor.do_resize = False
    elif unsupported == "placeholder_mismatch":
        prompt += processor.image_token
    elif unsupported == "placeholder_literal":
        prompt += "<|image_placeholder|>"
    elif unsupported == "audio_token":
        prompt += processor.audio_token
    elif unsupported == "video_token":
        prompt += processor.video_token
    assert owner._input_tokens(prompt, audio, (Image.new("RGB", (4, 4)),)) == 123
    assert processor.feature_calls == 1


def turn(width):
    return [
        {"role": "user", "content": [{"type": "text", "text": "x" * width}]},
        {"role": "assistant", "content": [{"type": "text", "text": "ok"}]},
    ]


@pytest.mark.asyncio
async def test_deployment_overlay_loads_token_targets_into_compression(tmp_path):
    config_path = tmp_path / "tokens.yaml"
    base = Path(__file__).resolve().parents[4] / "vllm_omni/deploy/qwen3_omni_duplex.yaml"
    config_path.write_text(
        f"""base_config: {base}
stages:
  - stage_id: 0
    max_model_len: 4096
duplex_session:
  model_custom_options:
    history_policy: incremental
    history_limits:
      recent_messages: 1
      chunk_messages: 1
      compression_trigger_tokens: 1000
      keep_recent_image_tokens: 200
      dialogue_input_tokens_per_summary: 230
      max_dialogue_summary_tokens: 64
      max_visual_summary_tokens: 512
      max_images_per_summary: 12
      visual_summaries_per_merge: 3
      max_long_term_visual_summaries: 7
"""
    )
    plugin = Qwen3OmniDuplexPlugin(lambda *args: "")
    deploy = load_deploy_config(config_path)
    plugin.configure_server(deploy.duplex_session)
    thinker = next(stage for stage in deploy.stages if stage.stage_id == 0)
    plugin._history_runtime.bind(
        Processor(), Mock(spec=ModelConfig, max_model_len=thinker.max_model_len, multimodal_config=None)
    )
    assert plugin._history_runtime.max_model_len == 4096
    state = plugin.create_session_state()
    limits = state.history_policy_state.limits
    assert limits.compression_trigger_tokens == 1000
    assert limits.dialogue_input_tokens_per_summary == 230
    assert limits.keep_recent_image_tokens == 200
    memory = state.history_policy_state.visual.memory
    assert (memory.chunk_frames, memory.mid_group, memory.max_long) == (12, 3, 7)
    assert memory.mid_max_tokens == memory.long_max_tokens == 512
    history = [message for _ in range(10) for message in turn(300)]
    sync_history(state.history_policy_state, history)
    plugin.prepare_prompt_config({"conversation": history}, state=state, payload={})
    request = await plugin.prepare_auxiliary_request(state=state, history=(), runtime_config={})
    assert request is not None and request.model_source.end == 4
    assert request.sampling_params.max_tokens == 64


@pytest.mark.asyncio
@pytest.mark.parametrize(("turns", "width", "compress"), [(12, 1, False), (1, 2400, True)])
async def test_token_trigger_distinguishes_many_short_and_few_long_messages(turns, width, compress):
    owner = runtime(recent_messages=1, compression_trigger_tokens=512)
    state = owner.create_state()
    sync_history(state, [message for _ in range(turns) for message in turn(width)])
    request = await owner.prepare(state)
    assert (request is not None) is compress
    assert state.processed == 0 and not state.omissions and not state.ledger.nodes()


@pytest.mark.asyncio
@pytest.mark.parametrize("margin", [-1, 0, 1])
async def test_token_trigger_counts_rendered_originals_and_requires_exceeding_target(margin):
    owner = runtime()
    history = turn(200)
    original = owner.processor.apply_chat_template(history)
    count = len(owner.processor.tokenizer(text=[original])["input_ids"][0])
    owner = runtime(recent_messages=1, compression_trigger_tokens=count + margin)
    state = owner.create_state()
    sync_history(state, history)
    assert (await owner.prepare(state) is not None) is (margin < 0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("limits", "end", "more"),
    [
        (
            {
                "recent_messages": 1000,
                "compression_trigger_tokens": 1000,
                "chunk_messages": 1,
                "dialogue_input_tokens_per_summary": 230,
            },
            4,
            False,
        ),
        ({"recent_messages": 2, "chunk_messages": 1, "dialogue_input_tokens_per_summary": 230}, 4, True),
        ({"recent_messages": 1000, "compression_trigger_tokens": 200, "chunk_messages": 2}, 2, True),
    ],
)
async def test_token_targets_independently_replace_their_message_targets(limits, end, more):
    owner = runtime(max_dialogue_summary_tokens=64, **limits)
    state = owner.create_state()
    sync_history(state, [message for _ in range(10) for message in turn(300)])
    request = await owner.prepare(state)
    assert request is not None and request.model_source.end == end
    assert owner.apply(state, request, completion("remember the original facts"))
    assert state.processed == end
    assert len(state.ledger.get(state.summary_node_id).sources) == end
    assert (await owner.prepare(state) is not None) is more


@pytest.mark.asyncio
async def test_token_batch_folds_a_single_turn_that_fits_the_model_context():
    owner = runtime(
        compression_trigger_tokens=128, dialogue_input_tokens_per_summary=160, max_dialogue_summary_tokens=64
    )
    state = owner.create_state()
    history = turn(1800)
    history[0]["content"][0]["text"] += " USER_TAIL"
    history[1]["content"][0]["text"] = "ASSISTANT_TAIL"
    sync_history(state, history)
    prompts = []
    for _ in range(30):
        request = await owner.prepare(state)
        assert request is not None
        prompts.append(request.prompt["prompt"])
        assert owner.apply(state, request, completion("folded original facts"))
        if state.processed:
            break
        assert state.partial is not None and not state.summary and not state.ledger.nodes()
    assert len(prompts) > 1 and state.processed == 2 and state.partial is None
    assert any("USER_TAIL" in prompt for prompt in prompts)
    assert any("ASSISTANT_TAIL" in prompt for prompt in prompts)
    assert state.summary == "folded original facts" and not state.omissions


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["audio", "image"])
@pytest.mark.parametrize(("target", "compress"), [(80, True), (10000, False)])
async def test_token_trigger_counts_expanded_media_without_early_message_compression(kind, target, compress):
    owner = runtime(recent_messages=1, compression_trigger_tokens=target, dialogue_input_tokens_per_summary=64)
    state = owner.create_state()
    if kind == "audio":
        message, payload = audio_message(0)
        state.retain([((message["content"],), payload)], owner.limits)
    else:
        message = image_message()
    sync_history(state, [message, {"role": "assistant", "content": "heard or seen"}])
    request = await owner.prepare(state)
    assert (request is not None) is compress
    if request is not None:
        assert len(request.prompt["multi_modal_data"][kind]) == 1
        assert owner.apply(state, request, completion("original media fact"))
    assert not state.omissions


@pytest.mark.asyncio
async def test_source_edit_during_token_counting_discards_the_old_plan(monkeypatch):
    owner = runtime(compression_trigger_tokens=128, dialogue_input_tokens_per_summary=256)
    state = owner.create_state()
    sync_history(state, turn(1600))
    entered, release = threading.Event(), threading.Event()
    count = owner._source_tokens

    def delayed(group):
        entered.set()
        assert release.wait(5)
        return count(group)

    monkeypatch.setattr(owner, "_source_tokens", delayed)
    task = asyncio.create_task(owner.prepare(state))
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        replacement = turn(1800)
        replacement[0]["content"][0]["text"] += " corrected"
        sync_history(state, replacement)
    finally:
        release.set()
    assert await task is None
    assert state.processed == 0 and not state.ledger.nodes() and not state.preparing
    request = await owner.prepare(state)
    assert request is not None
    assert request.model_source.sources == state.sources


@pytest.mark.asyncio
@pytest.mark.parametrize("frames,input_target,timestamped", [(3, 200, False), (3, 200, True), (100, 3328, True)])
async def test_visual_batch_ignores_dialogue_input_target(mocker, frames, input_target, timestamped):
    owner = runtime(compression_trigger_tokens=1, dialogue_input_tokens_per_summary=input_target, max_model_len=65536)
    owner.bind(
        Processor(),
        mocker.Mock(
            spec=ModelConfig,
            max_model_len=65536,
            multimodal_config=MultiModalConfig(limit_per_prompt={"audio": 4, "image": 128}),
        ),
    )
    state = owner.create_state()
    history = [image_message() for _ in range(frames)]
    if timestamped:
        for index, message in enumerate(history):
            message["content"].insert(0, {"type": "text", "text": f"<{index} seconds>"})
    sync_history(state, [*history, {"role": "assistant", "content": "seen"}])
    key = owner.policy_for(state, state.history).source_key
    request = await owner.prepare(state)
    assert request is not None
    assert len(request.prompt["multi_modal_data"]["image"]) == frames
    assert len(request.model_source.source.covered_ids) == frames
    group = PromptGroup.from_visual(state.visual.memory.pending, request.model_source.inputs, state.history)
    assert owner._render_visual(request.model_source, group)[1] > input_target
    assert owner.policy_for(state, state.history).source_key == key
    assert owner.apply(state, request, completion("visual fact"))
    assert state.visual.covered == frames and not state.omissions


@pytest.mark.asyncio
async def test_visual_note_merge_ignores_dialogue_input_target():
    owner = runtime(
        compression_trigger_tokens=1,
        dialogue_input_tokens_per_summary=64,
        max_images_per_summary=1,
        visual_summaries_per_merge=2,
    )
    state = owner.create_state()
    sync_history(state, [image_message(), image_message("blue"), {"role": "assistant", "content": "seen"}])
    for _ in range(2):
        request = await owner.prepare(state)
        assert request.model_source.source.kind == "frames"
        assert owner.apply(state, request, completion("A person places a red cup on a shelf. " * 10))
    request = await owner.prepare(state)
    assert request.model_source.source.kind == "long"
    assert "compact timeline" in request.prompt["prompt"]
    assert len(request.model_source.source.covered_ids) == 2
    assert owner.apply(state, request, completion("A person places a cup on a shelf."))
    assert not state.visual.memory.mid_term
    assert len(state.visual.memory.long_term) == 1


@pytest.mark.asyncio
async def test_visual_batch_still_fits_context_and_preserves_the_remaining_frames(monkeypatch):
    owner = runtime(compression_trigger_tokens=1, dialogue_input_tokens_per_summary=64)
    state = owner.create_state()
    sync_history(state, [image_message() for _ in range(3)] + [{"role": "assistant", "content": "seen"}])
    request = await owner.prepare(state)
    entries = tuple(state.visual.memory.pending)
    assert len(request.model_source.source.covered_ids) == 3
    small = PromptGroup.from_visual(entries[:2], request.model_source.inputs, state.history)
    _, count, _, _ = owner._render_visual(request.model_source, small)
    owner.max_model_len = count + owner.limits.max_visual_summary_tokens
    group = PromptGroup.from_visual(entries, request.model_source.inputs, state.history)
    image_type = type(entries[0].encoded_image)
    decode = image_type.decode
    decoded = []

    def track_decode(image):
        decoded.append(id(image))
        return decode(image)

    monkeypatch.setattr(image_type, "decode", track_decode)
    prompt, actual, _, work = owner._render_visual(request.model_source, group)
    assert decoded == [id(entry.encoded_image) for entry in entries]
    assert actual + owner.limits.max_visual_summary_tokens <= owner.max_model_len
    assert len(prompt["multi_modal_data"]["image"]) == len(work.source.covered_ids) == 2
    assert owner.apply(state, replace(request, prompt=prompt, model_source=work), completion("Two events."))
    assert state.visual.covered == 2 and len(state.visual.memory.pending) == 1
    request = await owner.prepare(state)
    assert len(request.model_source.source.covered_ids) == 1
    assert owner.apply(state, request, completion("Third event."))
    assert state.visual.covered == 3 and not state.visual.memory.pending and not state.omissions


@pytest.mark.asyncio
async def test_fitted_token_batch_keeps_retry_evidence_and_rejects_changed_sources():
    owner = runtime(
        compression_trigger_tokens=1000, dialogue_input_tokens_per_summary=230, max_dialogue_summary_tokens=64
    )
    state = owner.create_state()
    history = [message for _ in range(10) for message in turn(300)]
    sync_history(state, history)
    key = owner.policy_for(state, history, 1).source_key
    request = await owner.prepare(state)
    assert request is not None and request.model_source.end == 4
    assert not owner.apply(state, request, completion("truncated", "length"))
    retry_key = owner.policy_for(state, history, 1).source_key
    assert retry_key != key
    history.append({"role": "system", "content": "unrelated later instruction"})
    sync_history(state, history)
    assert owner.policy_for(state, history, 2).source_key == retry_key
    retry = await owner.prepare(state)
    assert retry.model_source == request.model_source
    assert retry.sampling_params.repetition_penalty > request.sampling_params.repetition_penalty
    history[0] = {"role": "user", "content": "corrected original fact " * 30}
    sync_history(state, history)
    assert not owner.apply(state, retry, completion("stale"))
    assert owner.policy_for(state, history, 3).source_key != key
    assert state.token_plan is None and not state.ledger.nodes()


@pytest.mark.asyncio
async def test_cached_token_plan_respects_custom_policy_deferral_after_rejection():
    owner = runtime(compression_trigger_tokens=128, dialogue_input_tokens_per_summary=256)
    owner.policy = IdleHistoryPolicy()
    state = owner.create_state()
    sync_history(state, turn(1600))
    request = await owner.prepare(state)
    assert request is not None
    assert not owner.apply(state, request, completion("truncated", "length"))
    assert owner.policy_for(state, state.history, 1) is None
    assert await owner.prepare(state) is None
    assert state.processed == 0 and not state.ledger.nodes()


@pytest.mark.asyncio
async def test_counting_preserves_retained_audio_when_the_selected_batch_is_text_only():
    owner = runtime(compression_trigger_tokens=10000, dialogue_input_tokens_per_summary=200, max_audio_items=2)
    state = owner.create_state()
    history, entries = turn(500), []
    for index in range(3):
        message, payload = audio_message(index)
        history.extend([message, {"role": "assistant", "content": "heard"}])
        entries.append(((message["content"],), payload))
    sync_history(state, history)
    state.retain(entries[-2:], owner.limits)
    retained = tuple(state.audio)
    request = await owner.prepare(state, lambda: entries)
    assert request is not None and request.model_source.end == 2
    assert not request.prompt["multi_modal_data"].get("audio")
    assert tuple(state.audio) == retained


@pytest.mark.asyncio
async def test_ready_text_batch_does_not_count_unrelated_later_media(monkeypatch):
    owner = runtime(compression_trigger_tokens=1000, dialogue_input_tokens_per_summary=400)
    state = owner.create_state()
    history = [message for _ in range(10) for message in turn(1200)]
    history.extend([image_message(), {"role": "assistant", "content": "image"}])
    sync_history(state, history)
    count = owner._source_tokens

    def fail_for_later_image(group):
        if group.images:
            raise MemoryError("later image counting failed")
        return count(group)

    monkeypatch.setattr(owner, "_source_tokens", fail_for_later_image)
    request = await owner.prepare(state)
    assert request is not None and request.model_source.end == 2
    assert not request.prompt["multi_modal_data"].get("image")


@pytest.mark.asyncio
@pytest.mark.parametrize("input_target", [None, 256])
async def test_session_rechecks_token_trigger_after_growth_without_recounting_unchanged_history(input_target):
    from tests.model_executor.models.joyai_vl_interaction.test_duplex_memory import start_summary
    from tests.model_executor.models.qwen3_omni.test_duplex_plugin import open_qwen
    from vllm_omni.engine.duplex.commands import CreateItem, Heartbeat

    h = await open_qwen()
    try:
        owner = runtime(compression_trigger_tokens=512, dialogue_input_tokens_per_summary=input_target)
        h.runner.plugin._history_runtime = owner
        h.runner.plugin.supports_auxiliary_requests = True
        for _ in range(4):
            for message in turn(1):
                h.session.append_history_message(message)
        await h.run(Heartbeat())
        assert not h.port.submissions
        revision = h.runner.model_state.history_policy_state.media_revision
        await h.run(Heartbeat())
        assert not h.port.submissions
        assert h.runner.model_state.history_policy_state.media_revision == revision
        h.submit(
            CreateItem(
                item={
                    "id": "later-system",
                    "type": "message",
                    "role": "system",
                    "content": [{"type": "input_text", "text": "x" * 2400}],
                }
            )
        )
        submission = await start_summary(h)
        assert submission.context.stage_id == 0 and not submission.resumable
        assert not h.runner.model_state.history_policy_state.omissions
    finally:
        await h.manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["text", "audio", "reused_audio", "image"])
async def test_unchanged_turn_costs_are_reused_after_appends_and_only_changed_sources_recount(kind, mocker):
    owner = runtime(compression_trigger_tokens=100000, dialogue_input_tokens_per_summary=512)
    state = owner.create_state()
    count = mocker.spy(owner, "_source_tokens")
    history = []
    entries: list[AudioEntry] = []
    for index in range(3):
        if kind == "text":
            messages = turn(100)
        else:
            if kind in {"audio", "reused_audio"}:
                message, payload = audio_message(index)
                if kind == "reused_audio" and entries:
                    payload = entries[0][1]
                entries.append(((message["content"],), payload))
            else:
                message = image_message()
            messages = [message, {"role": "assistant", "content": "observed"}]
        history.extend(messages)
        sync_history(state, history)
        state.retain(entries, owner.limits)
        assert await owner.prepare(state) is None
        assert count.call_count == index + 1
    if kind in {"audio", "reused_audio"}:
        _, replacement = audio_message(8)
        entries[1] = (entries[1][0], replacement)
    elif kind == "image":
        history[2] = image_message("blue")
    else:
        history[2] = {"role": "user", "content": "corrected original"}
    sync_history(state, history)
    state.retain(entries, owner.limits)
    assert await owner.prepare(state) is None
    assert count.call_count == 4
    assert len(state.source_costs) == 3
    sync_history(state, history[2:])
    assert await owner.prepare(state) is None
    assert len(state.source_costs) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["text", "audio", "image"])
async def test_estimation_keeps_media_revision_when_owned_allocations_do_not_change(kind):
    owner = runtime(compression_trigger_tokens=100000, dialogue_input_tokens_per_summary=512)
    state = owner.create_state()
    if kind == "text":
        history = turn(100)
    else:
        if kind == "audio":
            message, payload = audio_message(0)
            state.retain([((message["content"],), payload)], owner.limits)
        else:
            message = image_message()
        history = [message, {"role": "assistant", "content": "observed"}]
    sync_history(state, history)
    revision = state.media_revision
    assert await owner.prepare(state) is None
    assert state.media_revision == revision
    assert not state.preparing


@pytest.mark.asyncio
async def test_compression_reuses_the_measured_original_turn_cost(mocker):
    owner = runtime(compression_trigger_tokens=1, dialogue_input_tokens_per_summary=512)
    state = owner.create_state()
    sync_history(state, turn(400))
    count = mocker.spy(owner, "_source_tokens")
    request = await owner.prepare(state)
    assert request is not None
    assert count.call_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("decodable", [False, True])
async def test_visual_token_cost_expires_when_the_same_source_becomes_summary_or_omission(decodable, mocker):
    owner = runtime(compression_trigger_tokens=100000, dialogue_input_tokens_per_summary=512)
    state = owner.create_state()
    message = image_message()
    if not decodable:
        message["content"][0]["image_url"]["url"] = "data:image/png;base64,iVBORw0KGgpub3QgYW4gaW1hZ2U="
    sync_history(state, [message, {"role": "assistant", "content": "seen"}])
    refs = state.sources
    count = mocker.spy(owner, "_source_tokens")
    assert await owner.prepare(state) is None
    assert count.call_count == 1
    work = state.visual.plan(required_end=2, completed_end=2, max_images=owner.max_images)
    assert work is not None
    from vllm_omni.model_executor.models.qwen3_omni.duplex.history_runtime import PreparationOutcome

    request = await owner._prepare_visual(state, work)
    if decodable:
        assert request is not None and owner.apply(state, request, completion("red image"))
    else:
        assert request is PreparationOutcome.DEFERRED and state.counts["visual_omissions"] == 1
    assert state.sources == refs
    assert await owner.prepare(state) is None
    assert count.call_count == 2
    assert len(state.source_costs) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("extra_observations", [1, 4])
async def test_camera_appends_during_counting_preserve_eligible_original_prefix(monkeypatch, extra_observations):
    owner = runtime(compression_trigger_tokens=128, dialogue_input_tokens_per_summary=512)
    state = owner.create_state()
    history = turn(1600)
    sync_history(state, history)
    original_sources = state.sources
    entered, release = threading.Event(), threading.Event()
    count = owner._source_tokens

    def delayed(group):
        entered.set()
        assert release.wait(5)
        return count(group)

    monkeypatch.setattr(owner, "_source_tokens", delayed)
    task = asyncio.create_task(owner.prepare(state))
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        appended = list(history)
        for index in range(extra_observations):
            camera = image_message("blue")
            camera["content"].insert(0, {"type": "text", "text": f"<{index} seconds>"})
            appended.append(camera)
            sync_history(state, appended)
            assert state.sources[: len(original_sources)] == original_sources
    finally:
        release.set()
    request = await task
    assert request is not None
    assert request.history_length == len(history)
    assert state.processed == 0 and not state.preparing
