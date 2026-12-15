# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Source-order and expired-media boundaries for budget selection."""

import pytest

from vllm_omni.config.stage_config import DuplexSessionRuntimeConfig
from vllm_omni.engine.duplex.session.context_ledger import DuplexSourceRef
from vllm_omni.model_executor.models.qwen3_omni.duplex.context_budget import ContextSummary, select_history, whole_turns
from vllm_omni.model_executor.models.qwen3_omni.duplex.plugin import Qwen3OmniDuplexPlugin

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _cost(messages, summary):
    return len(messages) * 10 + (10 if summary else 0)


def test_intervening_system_preserves_exchange_and_source_order():
    messages = [
        {"role": role, "content": str(i), "_src": i} for i, role in enumerate(["user", "system", "assistant", "user"])
    ]
    assert whole_turns(messages)[0] == [messages[0], messages[2]]
    selected = select_history(messages, limit=40, generation_tokens=10, count=_cost)
    assert selected.messages == [messages[1], messages[3]]
    selected = select_history(messages, limit=50, generation_tokens=10, count=_cost)
    assert selected.messages == messages


def test_prompt_preparation_preserves_intervening_system_once():
    plugin = Qwen3OmniDuplexPlugin(lambda *args: "")
    plugin.configure_server(DuplexSessionRuntimeConfig(qwen_context_policy="budget"))
    history = [
        {"role": "user", "content": "old question"},
        {"role": "system", "content": "keep this instruction"},
        {"role": "assistant", "content": "old answer"},
        {"role": "user", "content": "current question"},
    ]
    prepared = plugin.prepare_prompt_config(
        {"conversation": history}, state=plugin.create_session_state(), payload={"type": "conversation"}
    )
    assert [message["content"] for message in prepared["qwen_messages"]] == [
        "old question",
        "keep this instruction",
        "old answer",
        "current question",
    ]


def test_summary_survives_when_expired_media_is_absent_from_fitting_candidates():
    sources = tuple(DuplexSourceRef(i, 0) for i in range(5))
    messages = [{"role": "user", "content": "current", "_src": 4}]
    summary = ContextSummary("The earlier audio transcript contained a preference.", sources[:2], 1)
    selected = select_history(messages, limit=100, generation_tokens=10, count=_cost, sources=sources, summary=summary)
    assert selected.summary == summary
    assert selected.omitted == sources[:4]


def test_missing_old_audio_does_not_leave_answer_attached_to_system():
    plugin = Qwen3OmniDuplexPlugin(lambda *args: "")
    plugin.context_view_policy(stage_id=0, runtime_config=DuplexSessionRuntimeConfig(qwen_context_policy="budget"))
    history = [
        {"role": "user", "content": [{"type": "audio_url", "audio_url": {"url": "native-duplex:audio"}}]},
        {"role": "system", "content": "Be concise."},
        {"role": "assistant", "content": "orphaned answer"},
        {"role": "user", "content": "current"},
    ]
    config = plugin.prepare_prompt_config(
        {"conversation": history}, state=plugin.create_session_state(), payload={"type": "conversation"}
    )
    assert [m["content"] for m in config["qwen_messages"]] == ["Be concise.", "current"]


def test_tool_result_with_missing_original_media_fails_before_rendering():
    from vllm import SamplingParams

    from vllm_omni.engine.duplex.plugin import DuplexRuntimeConfigError

    plugin = Qwen3OmniDuplexPlugin(lambda *args: "")
    plugin.context_view_policy(stage_id=0, runtime_config=DuplexSessionRuntimeConfig(qwen_context_policy="budget"))
    plugin.max_model_len = 4096
    conversation: list[dict[str, object]] = [
        {"role": "user", "content": "unrelated"},
        {"role": "assistant", "content": "answer"},
        {"role": "user", "content": [{"type": "audio_url"}]},
        {"role": "assistant", "content": "tool call"},
        {"role": "user", "content": "current"},
    ]
    with pytest.raises(DuplexRuntimeConfigError) as error:
        plugin.plan_append(
            request_id="missing-tool-source",
            fence=None,
            session_config={
                "conversation": conversation,
                "qwen_messages": [dict(conversation[i], _src=i) for i in (0, 1, 4)],
                "qwen_tool_turns": [{"history_len": 3, "messages": []}],
            },
            runtime_config={},
            seq=1,
            turn_seq=1,
            payload={"type": "conversation"},
            final=True,
            sampling_params=SamplingParams(max_tokens=128),
        )
    assert error.value.code == "context_source_unavailable"


@pytest.mark.parametrize("current", [(), (DuplexSourceRef(10, 1),)])
def test_tool_continuation_rejects_deleted_or_revised_source(current):
    from vllm import SamplingParams

    from vllm_omni.engine.duplex.plugin import DuplexRuntimeConfigError
    from vllm_omni.model_executor.models.qwen3_omni.duplex.context_budget import (
        CONTEXT_SOURCES,
        CONTEXT_TOOL_INPUT,
        CONTEXT_TOOL_SOURCES,
    )

    plugin = Qwen3OmniDuplexPlugin(lambda *args: "")
    plugin.context_view_policy(stage_id=0, runtime_config=DuplexSessionRuntimeConfig(qwen_context_policy="budget"))
    plugin.max_model_len = 4096
    runtime = plugin.note_published_function_call(
        {CONTEXT_TOOL_INPUT: (DuplexSourceRef(10, 0),)}, call_id="call-1", history_len=1
    )
    assert runtime[CONTEXT_TOOL_SOURCES]["call-1"] == (DuplexSourceRef(10, 0),)
    history = [{"role": "user", "content": "replacement", "_src": 0}]
    pair = [{"role": "tool", "tool_call_id": "call-1", "content": "result"}]
    with pytest.raises(DuplexRuntimeConfigError) as error:
        plugin.plan_append(
            request_id="edited-tool-source",
            fence=None,
            session_config={
                "conversation": history,
                "qwen_messages": history,
                CONTEXT_SOURCES: current,
                "qwen_tool_turns": [{"history_len": 1, "messages": pair}],
            },
            runtime_config=runtime,
            seq=1,
            turn_seq=1,
            payload={"type": "conversation"},
            final=True,
            sampling_params=SamplingParams(max_tokens=128),
        )
    assert error.value.code == "context_source_unavailable"


def test_retire_stale_result_keeps_other_waiting_and_inflight_calls():
    from vllm_omni.engine.duplex.session.history_snapshot import DuplexHistorySnapshot
    from vllm_omni.model_executor.models.qwen3_omni.duplex.context_budget import CONTEXT_TOOL_SOURCES

    def pair(call_id):
        return {"messages": [{"role": "tool", "tool_call_id": call_id, "content": "result"}]}

    kept = DuplexSourceRef(10, 0)
    revised = DuplexSourceRef(11, 0)
    inflight = {**pair("inflight"), "response_id": "answer"}
    runtime = {
        CONTEXT_TOOL_SOURCES: {"stale": (kept, revised), "waiting": (kept,), "inflight": (kept,)},
        "qwen_tool_turns": [pair("stale"), pair("waiting")],
        "qwen_tool_turns_inflight": [inflight],
        "qwen_tool_response_id": "answer",
    }
    snapshot = DuplexHistorySnapshot(
        messages=({"role": "user", "content": "A"}, {"role": "user", "content": "B"}),
        item_ids=("a", "b"),
        source_ids=(10, 11),
        source_revisions=(0, 1),
        history_revision=3,
    )
    plugin = Qwen3OmniDuplexPlugin(lambda *args: "")
    updated = plugin.retire_stale_tool_results(runtime, snapshot)
    assert updated == {
        **runtime,
        CONTEXT_TOOL_SOURCES: {"waiting": (kept,), "inflight": (kept,)},
        "qwen_tool_turns": [pair("waiting")],
    }
    assert plugin.retire_stale_tool_results(updated, snapshot) is None


def test_late_tool_result_after_expired_list_rollover_still_retires_on_source_deletion():
    from vllm_omni.engine.duplex.config import DuplexSessionConfig
    from vllm_omni.engine.duplex.session.history_snapshot import DuplexHistorySnapshot
    from vllm_omni.model_executor.models.qwen3_omni.duplex.context_budget import (
        CONTEXT_TOOL_INPUT,
        CONTEXT_TOOL_SOURCES,
    )

    plugin = Qwen3OmniDuplexPlugin(lambda *args: "")
    plugin.configure_server(DuplexSessionRuntimeConfig(qwen_context_policy="budget"))
    config = DuplexSessionConfig(model="qwen")
    refs = (DuplexSourceRef(10, 0),)
    runtime: dict[str, object] = {CONTEXT_TOOL_INPUT: refs}
    for index in range(70):
        runtime = plugin.note_published_function_call(runtime, call_id=f"old-{index}", history_len=1)
    runtime = plugin.note_published_function_call(runtime, call_id="dropped", history_len=1)
    runtime = plugin.runtime_config_for_function_output(
        config,
        runtime,
        {"call_id": "dropped", "name": "lookup", "arguments": "{}", "output": "gone"},
    )
    expired_ids = [f"old-{index}" for index in range(70)]
    updated = {
        **runtime,
        "qwen_call_anchors": {},
        "qwen_tool_turns": [],
        "qwen_expired_call_ids": expired_ids[-64:],
        "_qwen_newly_expired_call_ids": expired_ids,
        "_qwen_dropped_tool_call_ids": ["dropped"],
    }
    reconciled = plugin.reconcile_submitted_runtime(runtime, updated) or updated
    assert not reconciled.get("qwen_call_anchors")
    expired = reconciled["qwen_expired_call_ids"]
    assert isinstance(expired, list)
    assert "old-0" not in expired
    tool_sources = reconciled[CONTEXT_TOOL_SOURCES]
    assert isinstance(tool_sources, dict)
    assert "dropped" not in tool_sources
    assert tool_sources["old-0"] == refs

    late = plugin.runtime_config_for_function_output(
        config,
        reconciled,
        {"call_id": "old-0", "name": "lookup", "arguments": "{}", "output": "late"},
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
    assert plugin.retire_stale_tool_results(retired, deleted_snapshot) is None
