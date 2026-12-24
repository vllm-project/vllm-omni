# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for the modular streaming-session KV continuation pipeline."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from vllm.v1.request import RequestStatus

from vllm_omni.core.sched.hybrid_checkpoint import ORDERED_CONTROL_BARRIER_KEY
from vllm_omni.core.sched.streaming_session import (
    extend_streaming_session_upstream,
    prepare_streaming_update_fence,
    try_window_policy_update,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _make_session(
    *,
    prompt_tokens: list[int],
    output_tokens: list[int],
    num_computed_tokens: int,
    num_output_placeholders: int = 0,
    num_in_flight_tokens: int = 0,
) -> SimpleNamespace:
    all_ids = [*prompt_tokens, *output_tokens]
    return SimpleNamespace(
        request_id="req-1",
        status=RequestStatus.WAITING_FOR_STREAMING_REQ,
        num_prompt_tokens=len(prompt_tokens),
        num_computed_tokens=num_computed_tokens,
        num_output_placeholders=num_output_placeholders,
        num_output_placeholder_steps=1 if num_output_placeholders else 0,
        num_in_flight_tokens=num_in_flight_tokens,
        _all_token_ids=all_ids,
        spec_token_ids=[999],
        _queued_interruption_barriers=2,
        _omni_segment_generation=0,
        drop_stale_output=False,
        num_stale_output_tokens=0,
        async_tokens_to_discard=0,
        model_intermediate_buffer=None,
    )


def test_prepare_streaming_update_fence_captures_confirmed_span_and_clears_async_state() -> None:
    scheduler = SimpleNamespace(_new_prompt_len_snapshot={"req-1": 5})
    session = _make_session(
        prompt_tokens=[1, 2, 3],
        output_tokens=[10, 11, 12],
        num_computed_tokens=6,
        num_output_placeholders=1,
        num_in_flight_tokens=2,
    )
    update = SimpleNamespace(
        prompt_token_ids=[20, 21],
        model_intermediate_buffer={ORDERED_CONTROL_BARRIER_KEY: True},
        additional_information=None,
    )

    fence = prepare_streaming_update_fence(scheduler, session, update)
    assert fence.prior_prompt_len_snapshot == 5
    assert scheduler._new_prompt_len_snapshot["req-1"] == 2
    assert fence.segment_output_ids == [10, 11]
    assert fence.completed_terminator == 12
    assert session.num_computed_tokens == 5
    assert session.num_output_placeholders == 0
    assert session.async_tokens_to_discard == 1
    assert session.drop_stale_output is True
    assert session.num_stale_output_tokens == 2
    assert session.spec_token_ids == []
    assert session._is_interruption_barrier is True
    assert session._queued_interruption_barriers == 1


def test_window_policy_compaction_runs_before_upstream_append() -> None:
    events: list[str] = []

    class _Policy:
        def prepare_append(self, scheduler, session, update, *, segment_output_ids, completed_terminator):
            events.append("window_compact")
            assert segment_output_ids == [10]
            assert completed_terminator == 11
            # Simulate in-place compaction shifting computed frontier down before append.
            session.num_computed_tokens -= 2
            return None

    scheduler = SimpleNamespace(
        _new_prompt_len_snapshot={},
        _window_policy=_Policy(),
        _streaming_update_overflows=lambda *args, **kwargs: False,
        _snapshot_dropped_streaming_update_reply=lambda _s: events.append("dropped"),
    )
    session = _make_session(prompt_tokens=[1, 2, 3, 4], output_tokens=[10, 11], num_computed_tokens=5)
    session.num_tokens = len(session._all_token_ids)
    update = SimpleNamespace(
        prompt_token_ids=[20, 21], model_intermediate_buffer={"k": "v"}, additional_information=None
    )

    fence = prepare_streaming_update_fence(scheduler, session, update)
    assert try_window_policy_update(scheduler, session, update, fence) is None

    def _super_update(s, u) -> bool:
        events.append("upstream_append")
        assert s.num_computed_tokens == 3
        return True

    assert extend_streaming_session_upstream(scheduler, session, update, fence, _super_update) is True
    assert events == ["window_compact", "upstream_append"]
    assert session.model_intermediate_buffer == {"k": "v"}


def test_upstream_drop_rolls_back_provisional_sentinel_and_snapshot() -> None:
    dropped_calls: list[str] = []
    scheduler = SimpleNamespace(
        _new_prompt_len_snapshot={"req-1": 4},
        _streaming_update_overflows=lambda *args, **kwargs: False,
        _snapshot_dropped_streaming_update_reply=lambda s: dropped_calls.append(s.request_id),
    )
    session = _make_session(prompt_tokens=[1, 2, 3], output_tokens=[10], num_computed_tokens=4)
    session.num_tokens = 4
    update = SimpleNamespace(
        prompt_token_ids=[20, 21], model_intermediate_buffer={"new": 1}, additional_information=None
    )

    fence = prepare_streaming_update_fence(scheduler, session, update)
    assert extend_streaming_session_upstream(scheduler, session, update, fence, lambda _s, _u: False) is False
    assert session._all_token_ids == [1, 2, 3, 10]
    assert session.num_computed_tokens == 4
    assert scheduler._new_prompt_len_snapshot["req-1"] == 4
    assert session.model_intermediate_buffer is None
    assert dropped_calls == ["req-1"]
