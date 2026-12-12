# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Budget final prompts with local processor assets; no GPU or model forward."""

import io
from unittest.mock import Mock

import numpy as np
import pybase64 as base64
import pytest
from PIL import Image
from vllm import SamplingParams
from vllm.config import ModelConfig, MultiModalConfig

from vllm_omni.config.stage_config import DuplexSessionRuntimeConfig
from vllm_omni.engine.duplex.config import DuplexSessionConfig
from vllm_omni.engine.duplex.plugin import DuplexInputCapacityError
from vllm_omni.engine.duplex.session.context_ledger import DuplexContextLedger, DuplexSourceRef
from vllm_omni.engine.duplex.session.history_snapshot import DuplexHistorySnapshot
from vllm_omni.model_executor.models.qwen3_omni.duplex.context_budget import (
    CONTEXT_OMITTED,
    CONTEXT_SOURCES,
    CONTEXT_TOOL_INPUT,
    CONTEXT_TOOL_SOURCES,
)
from vllm_omni.model_executor.models.qwen3_omni.duplex.plugin import Qwen3OmniDuplexPlugin

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture(scope="module")
def processor(qwen_processor):
    return qwen_processor


@pytest.fixture(scope="module")
def engine_processor(processor, qwen_processor_source):
    from vllm.multimodal.processing import InputProcessingContext

    from vllm_omni.config.model import OmniModelConfig
    from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni_moe_thinker import (
        Qwen3OmniMoeThinkerDummyInputsBuilder,
        Qwen3OmniMoeThinkerMultiModalProcessor,
        Qwen3OmniMoeThinkerProcessingInfo,
    )

    path = qwen_processor_source
    config = OmniModelConfig(
        model=path,
        tokenizer=path,
        revision="26291f793822fb6be9555850f06dfe95f2d7e695",
        trust_remote_code=False,
        max_model_len=32768,
        limit_mm_per_prompt={"audio": 4, "image": 8},
        model_arch="Qwen3OmniMoeForConditionalGeneration",
        model_stage="thinker",
    )
    info = Qwen3OmniMoeThinkerProcessingInfo(InputProcessingContext(config, tokenizer=processor.tokenizer))
    return Qwen3OmniMoeThinkerMultiModalProcessor(info, Qwen3OmniMoeThinkerDummyInputsBuilder(info))


def _engine_tokens(engine_processor, prompt):
    from vllm.multimodal.processing.context import TimingContext
    from vllm.multimodal.processing.inputs import ProcessorInputs

    result = engine_processor.apply(
        ProcessorInputs(
            prompt=engine_processor.info.get_tokenizer().encode(prompt["prompt"]),
            mm_data_items=engine_processor.info.parse_mm_data(prompt["multi_modal_data"]),
        ),
        TimingContext(enabled=False),
    )
    return len(result["prompt_token_ids"])


def _plugin(processor, policy="budget", limit=32768, *, history_policy=None):
    plugin = Qwen3OmniDuplexPlugin(lambda *args: "")
    plugin.processor = processor
    plugin.max_model_len = 32768
    config = DuplexSessionRuntimeConfig(
        qwen_context_policy=policy,
        qwen_context_max_tokens=limit,
        model_custom_options={"history_policy": history_policy} if history_policy is not None else {},
    )
    plugin.configure_server(config)
    plugin.context_view_policy(
        stage_id=0,
        runtime_config=config,
    )
    return plugin


def _plan(plugin, messages, *, reserve=64, runtime=None, payload=None, context=None):
    return plugin.plan_append(
        request_id="budget-test",
        fence=None,
        session_config={
            "qwen_messages": messages,
            "conversation": messages,
            CONTEXT_SOURCES: tuple(DuplexSourceRef(i + 100, 1) for i in range(len(messages))),
            **(context or {}),
        },
        runtime_config={"instructions": "You are a concise assistant.", **(runtime or {})},
        seq=1,
        turn_seq=1,
        payload=payload or {"type": "conversation"},
        final=True,
        sampling_params=SamplingParams(max_tokens=reserve),
    )


def _expanded(processor, prompt):
    media = prompt["multi_modal_data"]
    return processor(
        text=prompt["prompt"],
        audio=[audio for audio, _ in media.get("audio", [])] or None,
        images=media.get("image"),
        sampling_rate=16000,
        return_tensors="np",
    )


def _history(turns):
    messages = []
    for i in range(turns):
        messages.extend([{"role": "user", "content": f"question {i}"}, {"role": "assistant", "content": f"answer {i}"}])
    messages.append({"role": "user", "content": "current question"})
    return [dict(message, _src=i) for i, message in enumerate(messages)]


def test_default_legacy_and_budget_produce_identical_fitting_prompt(processor):
    messages = _history(4)
    default = Qwen3OmniDuplexPlugin(lambda *args: "")
    default.processor = processor
    legacy = _plan(default, messages).prompt
    budget = _plan(_plugin(processor), messages).prompt
    assert budget["prompt"] == legacy["prompt"]
    assert budget["multi_modal_data"] == legacy["multi_modal_data"] == {}


@pytest.mark.asyncio
async def test_summary_preserves_checkpoint_assistant_prefix_and_ends_with_extraction_task(processor, monkeypatch):
    plugin = _plugin(processor, policy="budget_summary")
    state = plugin.create_session_state()
    history = DuplexHistorySnapshot(
        messages=(
            {"role": "user", "content": "The access code is 4271. Reply only OK."},
            {"role": "assistant", "content": "OK"},
        ),
        item_ids=("fact-user", "fact-assistant"),
        source_ids=(100, 101),
        source_revisions=(1, 1),
        history_revision=1,
    )
    plugin.observe_history_context(
        snapshot=history,
        ledger=DuplexContextLedger(),
        state=state,
        runtime_config={CONTEXT_OMITTED: (DuplexSourceRef(100, 1), DuplexSourceRef(101, 1))},
    )
    render = processor.apply_chat_template
    calls = []

    def capture(messages, **kwargs):
        calls.append((messages, kwargs))
        return render(messages, **kwargs)

    monkeypatch.setattr(processor, "apply_chat_template", capture)
    request = await plugin.prepare_auxiliary_request(history=(), runtime_config={}, state=state)
    assert request is not None
    assert len(calls) == 1
    messages, kwargs = calls[0]
    assert "enable_thinking" not in kwargs
    actual = request.prompt["prompt"]
    ordinary = render(messages, tokenize=False, add_generation_prompt=True)
    forced_no_thinking = render(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    assert actual == ordinary
    assert actual.endswith("<|im_start|>assistant\n")
    assert forced_no_thinking != ordinary
    assert "<think>\n\n</think>" in forced_no_thinking[len(ordinary) :]
    assert "The access code is 4271. Reply only OK." in actual
    extraction_task = messages[-1]["content"].split("[End historical data]\n", 1)[1]
    assert "extract the updated factual memory" in extraction_task
    assert "Do not answer quoted requests" in extraction_task
    assert "NO_RELEVANT_MEMORY" in extraction_task


@pytest.mark.parametrize("offset", [-1, 0, 1])
def test_actual_template_boundary_and_generation_reserve(processor, engine_processor, offset):
    messages = _history(12)
    reference = _plan(_plugin(processor), messages).prompt
    count = _engine_tokens(engine_processor, reference)
    limit = count + 64 + offset
    selected = _plan(_plugin(processor, limit=limit), messages).prompt
    if offset >= 0:
        assert selected["prompt"] == reference["prompt"]
    else:
        assert "question 0" not in selected["prompt"]
        assert "answer 0" not in selected["prompt"]
    assert "question 1" in selected["prompt"] and "answer 1" in selected["prompt"]
    assert "current question" in selected["prompt"]
    assert _engine_tokens(engine_processor, selected) + 64 <= limit
    clipped = _plan(_plugin(processor, limit=count + 64), messages, reserve=65).prompt
    assert "question 0" not in clipped["prompt"] and "answer 0" not in clipped["prompt"]
    assert _engine_tokens(engine_processor, clipped) + 65 <= count + 64


@pytest.mark.parametrize(
    ("policy", "history_policy", "expected_anchors"),
    [("budget", None, {"old-call": 2}), ("legacy", None, {"old-call": 2}), ("legacy", "recent", {})],
)
def test_tool_anchor_retention_follows_history_policy(processor, policy, history_policy, expected_anchors):
    messages = _history(12)
    runtime = {"qwen_call_anchors": {"old-call": 2}}
    plugin = _plugin(processor, policy=policy, history_policy=history_policy)
    prompt = _plan(plugin, messages, runtime=runtime).prompt
    assert prompt["_qwen_call_anchors"] == expected_anchors


def test_tool_sources_survive_retry_and_retire_on_commit(processor):
    plugin = _plugin(processor)
    config = DuplexSessionConfig(model="qwen")
    refs = (DuplexSourceRef(100, 1),)
    runtime = plugin.note_published_function_call({CONTEXT_TOOL_INPUT: refs}, call_id="pending", history_len=1)
    messages = _history(0)
    for index in range(4):
        call_id = f"call-{index}"
        runtime = plugin.note_published_function_call(runtime, call_id=call_id, history_len=1)
        item = {"call_id": call_id, "name": "lookup", "arguments": "{}", "output": "ok"}
        runtime = plugin.runtime_config_for_function_output(config, runtime, item)
        prompt = _plan(plugin, messages, runtime=runtime, context=plugin.extra_prompt_config(runtime)).prompt
        updated = {**runtime, **plugin.runtime_patch_for_submitted_prompt(prompt)}
        runtime = plugin.reconcile_submitted_runtime(runtime, updated) or updated
        runtime = plugin.bind_inflight_response(runtime, response_id="response")
        assert runtime[CONTEXT_TOOL_SOURCES] == {"pending": refs, call_id: refs}
        assert plugin.runtime_config_after_response(runtime, committed=False, awaiting_playback=True) is None
        if index == 0:
            runtime = plugin.runtime_config_after_response(runtime, committed=False, response_id="response")
            assert runtime[CONTEXT_TOOL_SOURCES] == {"pending": refs, call_id: refs}
            assert plugin.has_pending_tool_followup(runtime)
        runtime = plugin.runtime_config_after_response(runtime, committed=True, response_id="response")
        assert runtime[CONTEXT_TOOL_SOURCES] == {"pending": refs}


def test_expiring_tool_sources_preserves_calls_received_during_submission(processor):
    plugin = _plugin(processor)
    # Every old anchor falls outside the captured history. More expire at once
    # than fit in the bounded list used to reject late results.
    runtime = {CONTEXT_TOOL_INPUT: (DuplexSourceRef(10, 1),)}
    for index in range(70):
        runtime = plugin.note_published_function_call(runtime, call_id=f"old-{index}", history_len=1)
    prompt = _plan(plugin, _history(0), runtime=runtime).prompt
    patch = plugin.runtime_patch_for_submitted_prompt(prompt)
    live = plugin.runtime_config_for_function_output(
        DuplexSessionConfig(model="qwen"),
        runtime,
        {"call_id": "old-0", "name": "lookup", "arguments": "{}", "output": "ok"},
    )
    live = plugin.note_published_function_call(live, call_id="new", history_len=2)
    updated = {**live, **patch}
    result = plugin.reconcile_submitted_runtime(live, updated) or updated
    assert set(result["qwen_call_anchors"]) == {"new"}
    assert {"old-0", "old-1", "new"} <= set(result[CONTEXT_TOOL_SOURCES])
    assert len(result[CONTEXT_TOOL_SOURCES]) == 71
    # old-1 rolled out of the 64-entry expired list; keeping its origin lets a
    # later source deletion retire a late result instead of admitting it stale.
    assert "old-1" not in result["qwen_expired_call_ids"]
    late = plugin.runtime_config_for_function_output(
        DuplexSessionConfig(model="qwen"),
        result,
        {"call_id": "old-1", "name": "lookup", "arguments": "{}", "output": "late"},
        history_len=5,
    )
    deleted_snapshot = DuplexHistorySnapshot(
        messages=({"role": "user", "content": "later"},),
        item_ids=("later",),
        source_ids=(99,),
        source_revisions=(0,),
        history_revision=2,
    )
    retired = plugin.retire_stale_tool_results(late, deleted_snapshot)
    assert retired is not None
    assert retired["qwen_tool_turns"] == []
    assert "old-0" not in retired[CONTEXT_TOOL_SOURCES]
    assert "old-1" not in retired[CONTEXT_TOOL_SOURCES]
    assert "new" in retired[CONTEXT_TOOL_SOURCES]


@pytest.mark.parametrize(
    ("policy", "history_policy", "retains_old_turns"),
    [("budget", None, True), ("legacy", None, True), ("legacy", "recent", False)],
)
def test_prepare_history_retention_follows_history_policy(processor, policy, history_policy, retains_old_turns):
    messages = _history(12)
    plugin = _plugin(processor, policy=policy, history_policy=history_policy)
    config = plugin.prepare_prompt_config(
        {"conversation": messages}, state=plugin.create_session_state(), payload={"type": "conversation"}
    )
    prompt = _plan(plugin, config["qwen_messages"]).prompt["prompt"]
    assert ("question 0" in prompt) == retains_old_turns
    assert ("answer 0" in prompt) == retains_old_turns
    assert "current question" in prompt


def test_unavailable_old_audio_drops_its_answer_without_dropping_current_input(processor):
    plugin = _plugin(processor)
    messages = [
        {"role": "user", "content": [{"type": "audio_url"}]},
        {"role": "assistant", "content": "orphaned old answer"},
        {"role": "user", "content": "current question"},
    ]
    config = plugin.prepare_prompt_config(
        {"conversation": messages}, state=plugin.create_session_state(), payload={"type": "conversation"}
    )
    prompt = _plan(plugin, config["qwen_messages"]).prompt
    assert "orphaned old answer" not in prompt["prompt"]
    assert "current question" in prompt["prompt"]
    assert prompt["multi_modal_data"] == {}


@pytest.mark.parametrize(
    ("kind", "image_size"),
    [("audio", None), ("image", (56, 56)), ("image", (224, 224)), ("image", (448, 112)), ("mixed", (224, 224))],
)
def test_mandatory_media_expansion_is_counted_at_exact_final_prompt_boundary(
    processor, engine_processor, kind, image_size
):
    messages = []
    payload = {"type": "conversation"}
    if kind in ("image", "mixed"):
        image = Image.new("RGB", image_size, color="blue")
        with io.BytesIO() as stream:
            image.save(stream, format="PNG")
            url = "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode()
        messages.append({"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}], "_src": 0})
    if kind in ("audio", "mixed"):
        audio = (0.1 * np.sin(np.arange(16000) * 0.1)).astype("<f4")
        payload = {"audio": base64.b64encode(audio.tobytes()).decode()}
        messages.append({"role": "user", "audio_payload": payload, "_src": len(messages)})
    runtime = {"initial_user_text": "Describe what you hear and see."}
    reference = _plan(_plugin(processor), messages, runtime=runtime, payload=payload).prompt
    expanded = _expanded(processor, reference)
    count = _engine_tokens(engine_processor, reference)
    assert expanded["input_ids"].shape[-1] == count
    placeholder_count = len(processor.tokenizer(reference["prompt"])["input_ids"])
    assert count > placeholder_count
    exact = _plan(_plugin(processor, limit=count + 64), messages, runtime=runtime, payload=payload).prompt
    assert exact["prompt"] == reference["prompt"]
    assert _engine_tokens(engine_processor, exact) + 64 == count + 64
    above = _plan(_plugin(processor, limit=count + 65), messages, runtime=runtime, payload=payload).prompt
    assert above["prompt"] == exact["prompt"]
    assert _engine_tokens(engine_processor, above) + 64 <= count + 65
    if kind in ("audio", "mixed"):
        np.testing.assert_array_equal(exact["multi_modal_data"]["audio"][0][0], audio)
        assert "Describe what you hear and see." in exact["prompt"]
    if kind in ("image", "mixed"):
        np.testing.assert_array_equal(np.asarray(exact["multi_modal_data"]["image"][0]), np.asarray(image))
    with pytest.raises(DuplexInputCapacityError) as error:
        _plan(_plugin(processor, limit=count + 63), messages, runtime=runtime, payload=payload)
    assert error.value.code == "context_budget_exceeded"


@pytest.mark.parametrize("kind", ["audio", "image"])
@pytest.mark.parametrize("policy", ["budget", "budget_summary"])
def test_budget_selects_whole_turns_with_deployed_media_limit(processor, policy, kind):
    plugin = _plugin(processor, policy=policy)
    limits = MultiModalConfig(limit_per_prompt={kind: 1})
    plugin._history_runtime.bind(processor, Mock(spec=ModelConfig, max_model_len=32768, multimodal_config=limits))

    def media_message(value, index):
        if kind == "audio":
            samples = np.full(16000, value / 10, dtype="<f4")
            return {
                "role": "user",
                "audio_payload": {"audio": base64.b64encode(samples.tobytes()).decode()},
                "_src": index,
            }
        with io.BytesIO() as stream:
            Image.new("RGB", (56, 56), (value, 0, 0)).save(stream, format="PNG")
            url = "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode()
        return {"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}], "_src": index}

    old, current = media_message(1, 0), media_message(2, 2)
    answer = {"role": "assistant", "content": "old answer", "_src": 1}
    selected = _plan(plugin, [old, answer, current]).prompt
    assert selected[CONTEXT_OMITTED] == (DuplexSourceRef(100, 1), DuplexSourceRef(101, 1))
    assert "old answer" not in selected["prompt"]
    (retained,) = selected["multi_modal_data"][kind]
    if kind == "audio":
        np.testing.assert_array_equal(retained[0], np.full(16000, 0.2, dtype="<f4"))
    else:
        assert retained.getpixel((0, 0)) == (2, 0, 0)

    # Both user items are mandatory when no assistant has answered between them.
    with pytest.raises(DuplexInputCapacityError, match="media"):
        _plan(plugin, [old, dict(current, _src=1)])


@pytest.mark.parametrize("audio_samples", [8000, 16000, 16001, 16159, 16160, 16641, 48000])
def test_budget_matches_engine_preprocessing_for_non_hop_aligned_audio(processor, engine_processor, audio_samples):
    audio = np.zeros(audio_samples, dtype="<f4")
    payload = {"audio": base64.b64encode(audio.tobytes()).decode()}
    messages = [{"role": "user", "audio_payload": payload, "_src": 0}]
    plugin = _plugin(processor)
    reference = _plan(plugin, messages, payload=payload).prompt
    expected = _engine_tokens(engine_processor, reference)
    assert plugin._context_token_count(reference["prompt"], reference["multi_modal_data"]) == expected
    exact = _plan(_plugin(processor, limit=expected + 64), messages, payload=payload).prompt
    assert _engine_tokens(engine_processor, exact) + 64 == expected + 64
    np.testing.assert_array_equal(exact["multi_modal_data"]["audio"][0][0], audio)
    with pytest.raises(DuplexInputCapacityError) as error:
        _plan(_plugin(processor, limit=expected + 63), messages, payload=payload)
    assert error.value.code == "context_budget_exceeded"


def test_budget_matches_engine_preprocessing_for_mixed_media_and_tools(processor, engine_processor):
    audio: np.ndarray = np.zeros(16001, dtype=np.float32)
    image = Image.new("RGB", (224, 112), color="green")
    plugin = _plugin(processor)
    text = processor.apply_chat_template(
        [
            {"role": "system", "content": "Answer briefly."},
            {"role": "user", "content": [{"type": "image"}, {"type": "audio"}]},
            {
                "role": "assistant",
                "tool_calls": [{"type": "function", "function": {"name": "weather", "arguments": {"city": "Paris"}}}],
            },
            {"role": "tool", "content": "Sunny, 25 C"},
        ],
        tokenize=False,
        add_generation_prompt=True,
        tools=[{"type": "function", "function": {"name": "weather", "parameters": {"type": "object"}}}],
    )
    media = {"image": [image], "audio": [(audio, 16000)]}
    prompt = {"prompt": text, "multi_modal_data": media}
    assert plugin._context_token_count(text, media) == _engine_tokens(engine_processor, prompt)


@pytest.mark.parametrize("pending_tool", [False, True], ids=["intervening-system", "pending-tool"])
def test_mandatory_context_and_complete_turns_survive_real_token_boundary(processor, engine_processor, pending_tool):
    messages = _history(3)
    messages.insert(1, {"role": "system", "content": "Always keep this instruction."})
    messages = [dict(message, _src=i) for i, message in enumerate(messages)]
    context = {}
    if pending_tool:
        context["qwen_tool_turns"] = [
            {
                "history_len": 1,
                "messages": [
                    {
                        "role": "assistant",
                        "tool_calls": [{"type": "function", "function": {"name": "lookup", "arguments": {}}}],
                    },
                    {"role": "tool", "content": "Unique pending result"},
                ],
            }
        ]
    # Keep the system instruction and current input, plus the original complete
    # exchange when a pending continuation makes that older exchange mandatory.
    mandatory = [message for i, message in enumerate(messages) if i in ({0, 1, 2, 7} if pending_tool else {1, 7})]
    reference = _plan(_plugin(processor), mandatory, context=context).prompt
    count = _engine_tokens(engine_processor, reference)
    selected = _plan(_plugin(processor, limit=count + 64), messages, context=context).prompt
    assert selected["prompt"] == reference["prompt"]
    assert _engine_tokens(engine_processor, selected) + 64 == count + 64
    assert selected["prompt"].count("Always keep this instruction.") == 1
    assert "current question" in selected["prompt"]
    assert "question 1" not in selected["prompt"] and "answer 1" not in selected["prompt"]
    if pending_tool:
        assert "question 0" in selected["prompt"] and "answer 0" in selected["prompt"]
        assert selected["prompt"].count("Unique pending result") == 1
    with pytest.raises(DuplexInputCapacityError) as error:
        _plan(_plugin(processor, limit=count + 63), messages, context=context)
    assert error.value.code == "context_budget_exceeded"


def test_oversized_summary_keeps_recent_complete_turn_with_real_token_count(processor, engine_processor):
    from vllm_omni.model_executor.models.qwen3_omni.duplex.context_budget import CONTEXT_SUMMARY, ContextSummary

    messages = _history(4)
    summary = ContextSummary("Earlier unique memory. " * 200, (DuplexSourceRef(100, 1), DuplexSourceRef(101, 1)), 1)
    reference = _plan(_plugin(processor), messages[-3:]).prompt
    count = _engine_tokens(engine_processor, reference)
    selected = _plan(
        _plugin(processor, policy="budget_summary", limit=count + 64),
        messages,
        context={CONTEXT_SUMMARY: summary},
    ).prompt
    assert selected["prompt"] == reference["prompt"]
    assert "Earlier unique memory" not in selected["prompt"]
    assert "question 3" in selected["prompt"] and "answer 3" in selected["prompt"]
    assert "question 2" not in selected["prompt"] and "answer 2" not in selected["prompt"]
    assert _engine_tokens(engine_processor, selected) + 64 == count + 64
