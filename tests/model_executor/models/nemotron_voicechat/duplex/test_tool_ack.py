# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""The client's on-hold message has to reach the talker, or the wait is silent."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from vllm_omni.engine.duplex.config import DuplexSessionConfig
from vllm_omni.engine.duplex.contracts import DuplexFence, ToolCallAbandonReason, duplex_resource_request_id
from vllm_omni.engine.duplex.session.tool_calls import ToolCallAbandonment, ToolCallOrigin
from vllm_omni.model_executor.models.nemotron_voicechat.duplex.data_plane import NemotronVoiceChatDataPlaneSession
from vllm_omni.model_executor.models.nemotron_voicechat.duplex.plugin import (
    _MAX_PENDING_FUNCTION_RESPONSE_BATCHES,
    _MIN_ACK_PAD_TOKENS,
    NemotronVoiceChatClientRuntimeConfigError,
    NemotronVoiceChatDuplexPlugin,
    _ack_token_sequence,
    _tool_ack_phrases,
)
from vllm_omni.model_executor.models.nemotron_voicechat.nemotron_voicechat_thinker import (
    NemotronVoiceChatThinkerForConditionalGeneration,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _Tokenizer:
    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [self.vocab.setdefault(word, 100 + len(self.vocab)) for word in text.split()]


def _plugin() -> NemotronVoiceChatDuplexPlugin:
    return object.__new__(NemotronVoiceChatDuplexPlugin)


def test_ack_tokens_are_bos_phrase_and_pads_without_eos() -> None:
    tokenizer = _Tokenizer()
    phrase = "One moment while I generate a number."
    tokens = _ack_token_sequence(tokenizer, phrase, bos_id=1, eos_id=2, pad_id=12)

    body = tokenizer.encode(phrase)
    assert tokens[0] == 1
    assert tokens[1 : 1 + len(body)] == body
    assert tokens[-1] == 12
    pads = tokens[1 + len(body) :]
    assert 2 not in tokens
    assert pads and set(pads) == {12}
    assert len(pads) == _MIN_ACK_PAD_TOKENS


def test_ack_tokens_are_empty_when_the_phrase_tokenises_to_nothing() -> None:
    assert _ack_token_sequence(_Tokenizer(), "   ", bos_id=1, eos_id=2, pad_id=12) == []


def test_phrases_are_read_per_tool() -> None:
    tools = [
        {"name": "generate_random_number", "ack_messages": ["One moment."]},
        {"name": "get_recipe"},
    ]
    assert _tool_ack_phrases(tools) == {"generate_random_number": ["One moment."]}


def test_ack_phrases_reject_mixed_type_entries() -> None:
    tools = [{"name": "generate_random_number", "ack_messages": ["One moment.", None, 123]}]
    with pytest.raises(NemotronVoiceChatClientRuntimeConfigError, match="ack_messages entries must be strings"):
        _tool_ack_phrases(tools)


def test_publishing_a_call_marks_it_outstanding_and_queues_ack() -> None:
    runtime = {
        "nvc_tool_ack_tokens": {"generate_random_number": [[1, 100, 12, 2], [1, 101, 12, 2]]},
    }
    updated = _plugin().note_published_function_call(
        runtime, call_id="call_1", history_len=3, name="generate_random_number"
    )
    assert updated is not None
    assert updated["nvc_outstanding_tool_calls"] == ["call_1"]
    batch = updated["nvc_tool_ack_batch"]
    assert updated["nvc_tool_ack_generation"] == 1
    assert batch["generation"] == 1
    assert batch["call_id"] == "call_1"
    assert batch["name"] == "generate_random_number"
    assert batch["tokens"] in ([1, 100, 12, 2], [1, 101, 12, 2])
    assert updated["nvc_tool_ack_batches"] == [batch]
    assert updated["nvc_tool_ack_tokens"] == runtime["nvc_tool_ack_tokens"]


def test_publishing_an_unconfigured_tool_still_marks_it_outstanding() -> None:
    runtime = {"nvc_tool_ack_tokens": {"generate_random_number": [[1, 100, 12, 2]]}}
    for name in ("get_recipe", None):
        updated = _plugin().note_published_function_call(runtime, call_id="call_1", history_len=3, name=name)
        assert updated is not None
        assert updated["nvc_outstanding_tool_calls"] == ["call_1"]
        assert "nvc_tool_ack_batch" not in updated
        assert "nvc_tool_ack_batches" not in updated


def test_publishing_two_calls_preserves_both_ack_phrases() -> None:
    runtime = {
        "nvc_tool_ack_tokens": {
            "first_tool": [[1, 100, 12, 2]],
            "second_tool": [[1, 101, 12, 2]],
        }
    }
    plugin = _plugin()
    first = plugin.note_published_function_call(runtime, call_id="call_1", history_len=3, name="first_tool")
    assert first is not None
    second = plugin.note_published_function_call(first, call_id="call_2", history_len=4, name="second_tool")
    assert second is not None
    assert second["nvc_outstanding_tool_calls"] == ["call_1", "call_2"]
    assert second["nvc_tool_ack_generation"] == 2
    assert [batch["call_id"] for batch in second["nvc_tool_ack_batches"]] == ["call_1", "call_2"]
    assert [batch["name"] for batch in second["nvc_tool_ack_batches"]] == ["first_tool", "second_tool"]

    session: dict[str, Any] = {}
    NemotronVoiceChatThinkerForConditionalGeneration._sync_tool_ack(session, second)
    assert session["nvc_outstanding_tool_calls"] == ["call_1", "call_2"]
    assert session["nvc_tool_ack_generation"] == 2
    assert session["nvc_tool_ack_queues"] == {
        "call_1": [1, 100, 12, 2],
        "call_2": [1, 101, 12, 2],
    }
    assert session["nvc_tool_ack_order"] == ["call_1", "call_2"]


def test_plugin_reports_pending_ack_without_exposing_queue_shape() -> None:
    plugin = _plugin()
    assert plugin.has_pending_tool_ack({}) is False
    assert plugin.has_pending_tool_ack({"nvc_tool_ack_batches": []}) is False
    assert plugin.has_pending_tool_ack({"nvc_tool_ack_batches": [{"call_id": "call_1"}]}) is True
    assert plugin.has_pending_tool_ack({"nvc_tool_ack_batch": {"call_id": "call_1"}}) is True


def test_sync_adopts_each_published_batch_once() -> None:
    session: dict[str, Any] = {}
    batch = {"generation": 1, "call_id": "call_1", "tokens": [7, 8, 9]}
    runtime = {"nvc_outstanding_tool_calls": ["call_1"], "nvc_tool_ack_batches": [batch]}

    NemotronVoiceChatThinkerForConditionalGeneration._sync_tool_ack(session, runtime)
    assert session["nvc_tool_ack_generation"] == 1
    assert session["nvc_tool_ack_queues"] == {"call_1": [7, 8, 9]}
    assert session["nvc_tool_ack_order"] == ["call_1"]

    session["nvc_tool_ack_queues"]["call_1"] = []
    NemotronVoiceChatThinkerForConditionalGeneration._sync_tool_ack(session, runtime)
    assert session["nvc_tool_ack_queues"] == {"call_1": []}

    newer = {"generation": 2, "call_id": "call_1", "tokens": [4]}
    NemotronVoiceChatThinkerForConditionalGeneration._sync_tool_ack(
        session,
        {
            "nvc_outstanding_tool_calls": ["call_1"],
            "nvc_tool_ack_batches": [batch, newer],
        },
    )
    assert session["nvc_tool_ack_generation"] == 2
    assert session["nvc_tool_ack_queues"] == {"call_1": [4]}


def test_sync_rejects_malformed_batches() -> None:
    session: dict[str, Any] = {}
    for bad in (
        {},
        {"generation": 1},
        {"generation": 1, "call_id": "call_1"},
        {"generation": 1, "call_id": "call_1", "tokens": []},
        {"generation": "x", "call_id": "call_1", "tokens": [1]},
    ):
        NemotronVoiceChatThinkerForConditionalGeneration._sync_tool_ack(
            session,
            {
                "nvc_outstanding_tool_calls": ["call_1"],
                "nvc_tool_ack_batches": [bad],
            },
        )
    assert session["nvc_tool_ack_queues"] == {}
    assert session["nvc_tool_ack_order"] == []


def test_sync_adopts_new_batches_without_replaying_adopted_ones() -> None:
    session: dict[str, Any] = {}
    first = {"generation": 1, "call_id": "call_1", "tokens": [7, 8]}
    second = {"generation": 2, "call_id": "call_2", "tokens": [9, 10]}
    runtime = {
        "nvc_outstanding_tool_calls": ["call_1", "call_2"],
        "nvc_tool_ack_batches": [first, second],
    }

    NemotronVoiceChatThinkerForConditionalGeneration._sync_tool_ack(session, runtime)
    assert session["nvc_tool_ack_generation"] == 2
    assert session["nvc_tool_ack_queues"] == {"call_1": [7, 8], "call_2": [9, 10]}
    assert session["nvc_tool_ack_order"] == ["call_1", "call_2"]

    NemotronVoiceChatThinkerForConditionalGeneration._sync_tool_ack(session, runtime)
    assert session["nvc_tool_ack_queues"] == {"call_1": [7, 8], "call_2": [9, 10]}

    third = {"generation": 3, "call_id": "call_1", "tokens": [11]}
    NemotronVoiceChatThinkerForConditionalGeneration._sync_tool_ack(
        session,
        {
            "nvc_outstanding_tool_calls": ["call_1", "call_2"],
            "nvc_tool_ack_batches": [first, second, third],
        },
    )
    assert session["nvc_tool_ack_generation"] == 3
    assert session["nvc_tool_ack_queues"] == {"call_1": [7, 8, 11], "call_2": [9, 10]}
    assert session["nvc_tool_ack_order"] == ["call_1", "call_2"]


def _abandonment(reason: ToolCallAbandonReason) -> ToolCallAbandonment:
    origin = ToolCallOrigin(
        call_id="call_1",
        epoch=1,
        turn_id=2,
        response_id="response_1",
        item_id="item_1",
        name="lookup",
        arguments="{}",
    )
    return ToolCallAbandonment(origin, reason)


@pytest.mark.parametrize(
    "reason",
    [ToolCallAbandonReason.TIMEOUT, ToolCallAbandonReason.CLIENT_CANCELLED],
)
def test_full_queue_abandonment_retires_call_and_resumes_sampling(reason: ToolCallAbandonReason) -> None:
    import torch

    plugin = _plugin()
    plugin._tokenizers = {"tok": (None, _Tokenizer())}
    ack = {"generation": 1, "call_id": "call_1", "name": "lookup", "tokens": [101, 102]}
    response_batches = [
        {"generation": generation, "token_ids": [generation]}
        for generation in range(1, _MAX_PENDING_FUNCTION_RESPONSE_BATCHES + 1)
    ]
    current = {
        "nvc_tokenizer_ref": "tok",
        "nvc_outstanding_tool_calls": ["call_1"],
        "nvc_tool_ack_batches": [ack],
        "nvc_tool_ack_batch": ack,
        "nvc_function_response_generation": _MAX_PENDING_FUNCTION_RESPONSE_BATCHES,
        "nvc_function_response_batches": response_batches,
    }

    updated = plugin.runtime_config_for_abandoned_tool_call(
        DuplexSessionConfig(model="m"), current, _abandonment(reason), history_len=0
    )
    assert updated is not None
    assert updated["nvc_outstanding_tool_calls"] == []
    assert updated["nvc_tool_ack_batches"] == []
    assert "nvc_tool_ack_batch" not in updated
    assert updated["nvc_function_response_batches"] == response_batches

    # The queue has drained in this model-owned state: no forced result, ack,
    # or outstanding call remains, so ordinary sampling resumes.
    session = _sampler_session(None, outstanding=[])
    NemotronVoiceChatThinkerForConditionalGeneration._sync_tool_ack(session, updated)
    model = _sampler_model(session)
    logits = torch.zeros(1, 1000)
    logits[0, 999] = 10.0
    out = model.sample(logits, None)
    assert int(out.sampled_token_ids[0, 0].item()) == 999


def _sampler_model(session: dict[str, Any]):
    import torch

    model = object.__new__(NemotronVoiceChatThinkerForConditionalGeneration)
    model._duplex_sampling_rows = {0: "req-1"}
    model._nvc_function_sampling_tokens = torch.tensor([12], dtype=torch.int64)
    model._use_function_head = True
    model._mrv2_duplex_sampling = True
    model._sessions = {"req-1": session}
    model._duplex_previous_text_tokens = {}
    return model


def _sampler_session(
    queues: dict[str, list[int]] | None = None,
    *,
    outstanding: list[str] | None = None,
    active: bool = False,
) -> dict[str, Any]:
    session: dict[str, Any] = {
        "sampling_frame_eligible": True,
        "nvc_text_pad_id": 12,
        "nvc_function_sotc_id": 20,
        "nvc_function_eotc_id": 21,
        "function_call_active": active,
        "func_token": 12,
    }
    if queues is not None:
        session["nvc_tool_ack_queues"] = {call: list(tokens) for call, tokens in queues.items()}
        session["nvc_tool_ack_order"] = list(queues)
        session["nvc_outstanding_tool_calls"] = list(queues) if outstanding is None else outstanding
    elif outstanding is not None:
        session["nvc_tool_ack_queues"] = {}
        session["nvc_tool_ack_order"] = []
        session["nvc_outstanding_tool_calls"] = outstanding
    return session


def test_retire_drops_ack_and_outstanding_calls() -> None:
    runtime = {
        "nvc_function_response_generation": 1,
        "nvc_function_response_floor_generation": 1,
        "nvc_function_response_batches": [{"generation": 1, "token_ids": [5]}],
        "nvc_outstanding_tool_calls": ["call_1"],
        "nvc_tool_ack_batch": {
            "generation": 1,
            "call_id": "call_1",
            "name": "tool",
            "tokens": [1, 2],
        },
    }
    updated = _plugin().retire_pending_function_output(DuplexSessionConfig(model="nemotron"), runtime)
    assert updated is not None
    assert updated["nvc_outstanding_tool_calls"] == []
    assert "nvc_tool_ack_batch" not in updated
    assert "nvc_tool_ack_batches" not in updated
    assert updated["nvc_function_response_batches"] == []


def test_queueing_one_result_preserves_the_other_call_ack() -> None:
    plugin = _plugin()
    plugin._tokenizers = {"tok": (None, _Tokenizer())}
    first = {"generation": 1, "call_id": "call_1", "name": "first", "tokens": [1, 2]}
    second = {"generation": 2, "call_id": "call_2", "name": "second", "tokens": [3, 4]}
    runtime = {
        "nvc_tokenizer_ref": "tok",
        "nvc_outstanding_tool_calls": ["call_1", "call_2"],
        "nvc_tool_ack_batches": [first, second],
        "nvc_tool_ack_batch": second,
    }

    updated = plugin._queue_function_response(runtime, "20", "call_1")
    assert updated is not None
    assert updated["nvc_outstanding_tool_calls"] == ["call_2"]
    assert updated["nvc_tool_ack_batches"] == [second]
    assert updated["nvc_tool_ack_batch"] == second
    assert updated["nvc_function_response_generation"] == 1
    assert updated["nvc_function_response_batches"][0]["generation"] == 1


def test_result_reconciliation_removes_only_that_call_ack() -> None:
    plugin = _plugin()
    plugin._tokenizers = {"tok": (None, _Tokenizer())}
    first = {"generation": 1, "call_id": "call_1", "name": "first", "tokens": [1, 2]}
    second = {"generation": 2, "call_id": "call_2", "name": "second", "tokens": [3, 4]}
    runtime = {
        "nvc_tokenizer_ref": "tok",
        "nvc_outstanding_tool_calls": ["call_1", "call_2"],
        "nvc_tool_ack_batches": [first, second],
    }
    session: dict[str, Any] = {}
    NemotronVoiceChatThinkerForConditionalGeneration._sync_tool_ack(session, runtime)
    assert session["nvc_tool_ack_queues"] == {"call_1": [1, 2], "call_2": [3, 4]}

    updated = plugin._queue_function_response(runtime, "20", "call_1")
    assert updated is not None
    NemotronVoiceChatThinkerForConditionalGeneration._sync_tool_ack(session, updated)
    NemotronVoiceChatThinkerForConditionalGeneration._sync_forced_function_response(session, updated)
    assert session["nvc_outstanding_tool_calls"] == ["call_2"]
    assert session["nvc_tool_ack_queues"] == {"call_2": [3, 4]}
    assert session["nvc_tool_ack_order"] == ["call_2"]
    assert session["forced_function_token"] is not None


def test_sampler_preserves_ack_on_active_function_frames() -> None:
    import torch

    session = _sampler_session({"call_1": [101, 102]}, active=False)
    model = _sampler_model(session)
    logits = torch.zeros(1, 1000)
    logits[0, 999] = 10.0

    # SOTC and an interior call frame are muted by the data plane. Their ack
    # tokens must remain queued rather than being consumed invisibly.
    for function_token in (20, 12):
        model._duplex_sampling_rows = {0: "req-1"}
        model._nvc_function_sampling_tokens = torch.tensor([function_token], dtype=torch.int64)
        out = model.sample(logits, None)
        assert int(out.sampled_token_ids[0, 0].item()) == 12
        assert session["nvc_tool_ack_queues"]["call_1"] == [101, 102]

    # EOTC can speak an ACK that was already adopted before this second call.
    # Arming the publication fence after that decision keeps a FIFO-queued
    # N+1 frame muted until the session publishes the new call.
    session["nvc_tool_ack_generation"] = 1
    model._duplex_sampling_rows = {0: "req-1"}
    model._nvc_function_sampling_tokens = torch.tensor([21], dtype=torch.int64)
    out = model.sample(logits, None)
    assert int(out.sampled_token_ids[0, 0].item()) == 101
    assert session["nvc_tool_ack_queues"]["call_1"] == [102]
    assert session["nvc_awaiting_publication"] is True

    same_publication = {
        "nvc_outstanding_tool_calls": ["call_1"],
        "nvc_tool_ack_batches": [],
        "nvc_function_publication_generation": 0,
    }
    NemotronVoiceChatThinkerForConditionalGeneration._sync_tool_ack(session, same_publication)
    model._duplex_sampling_rows = {0: "req-1"}
    model._nvc_function_sampling_tokens = torch.tensor([12], dtype=torch.int64)
    out = model.sample(logits, None)
    assert int(out.sampled_token_ids[0, 0].item()) == 12
    assert session["nvc_tool_ack_queues"]["call_1"] == [102]

    published = {**same_publication, "nvc_function_publication_generation": 1}
    NemotronVoiceChatThinkerForConditionalGeneration._sync_tool_ack(session, published)
    assert session["nvc_awaiting_publication"] is False
    model._duplex_sampling_rows = {0: "req-1"}
    model._nvc_function_sampling_tokens = torch.tensor([12], dtype=torch.int64)
    out = model.sample(logits, None)
    assert int(out.sampled_token_ids[0, 0].item()) == 102
    assert session["nvc_tool_ack_queues"]["call_1"] == []


def test_first_eotc_is_padded_until_publication() -> None:
    import torch

    session = _sampler_session(None, outstanding=[], active=True)
    session["nvc_function_publication_generation"] = 0
    session["nvc_publication_fence"] = 0
    session["nvc_awaiting_publication"] = False
    model = _sampler_model(session)
    logits = torch.zeros(1, 1000)
    logits[0, 999] = 10.0

    model._nvc_function_sampling_tokens = torch.tensor([21], dtype=torch.int64)
    out = model.sample(logits, None)
    assert int(out.sampled_token_ids[0, 0].item()) == 12
    assert session["nvc_awaiting_publication"] is True

    published = {
        "nvc_outstanding_tool_calls": ["call_1"],
        "nvc_tool_ack_batches": [{"generation": 1, "call_id": "call_1", "name": "lookup", "tokens": [101, 102]}],
        "nvc_function_publication_generation": 1,
    }
    NemotronVoiceChatThinkerForConditionalGeneration._sync_tool_ack(session, published)
    assert session["nvc_awaiting_publication"] is False
    model._duplex_sampling_rows = {0: "req-1"}
    model._nvc_function_sampling_tokens = torch.tensor([12], dtype=torch.int64)
    out = model.sample(logits, None)
    assert int(out.sampled_token_ids[0, 0].item()) == 101
    assert session["nvc_tool_ack_queues"]["call_1"] == [102]


def test_prequeued_frame_waits_for_function_call_publication() -> None:
    import torch

    session = _sampler_session(None, outstanding=["call_1"], active=True)
    session["nvc_function_publication_generation"] = 0
    session["nvc_publication_fence"] = 0
    session["nvc_awaiting_publication"] = False
    model = _sampler_model(session)
    logits = torch.zeros(1, 1000)
    logits[0, 999] = 10.0

    # EOTC is sampled before model-channel publication. Arm the fence at the
    # publication generation this worker has already seen.
    model._nvc_function_sampling_tokens = torch.tensor([21], dtype=torch.int64)
    out = model.sample(logits, None)
    assert int(out.sampled_token_ids[0, 0].item()) == 12
    assert session["nvc_awaiting_publication"] is True

    # A FIFO-queued N+1 append carries the pre-publication runtime snapshot.
    # It must remain muted even though ordinary speech has the highest logit.
    stale_runtime = {
        "nvc_outstanding_tool_calls": [],
        "nvc_tool_ack_batches": [],
        "nvc_function_publication_generation": 0,
    }
    NemotronVoiceChatThinkerForConditionalGeneration._sync_tool_ack(session, stale_runtime)
    model._duplex_sampling_rows = {0: "req-1"}
    model._nvc_function_sampling_tokens = torch.tensor([12], dtype=torch.int64)
    out = model.sample(logits, None)
    assert int(out.sampled_token_ids[0, 0].item()) == 12
    assert session["nvc_tool_ack_queues"] == {}

    # The next snapshot carries both the publication decision and the ACK batch.
    # The fence releases, the ACK is adopted, and speech resumes from ACK text.
    published_runtime = {
        "nvc_outstanding_tool_calls": ["call_1"],
        "nvc_tool_ack_batches": [{"generation": 1, "call_id": "call_1", "name": "lookup", "tokens": [101, 102, 103]}],
        "nvc_function_publication_generation": 1,
    }
    NemotronVoiceChatThinkerForConditionalGeneration._sync_tool_ack(session, published_runtime)
    assert session["nvc_awaiting_publication"] is False
    model._duplex_sampling_rows = {0: "req-1"}
    model._nvc_function_sampling_tokens = torch.tensor([12], dtype=torch.int64)
    out = model.sample(logits, None)
    assert int(out.sampled_token_ids[0, 0].item()) == 101
    assert session["nvc_tool_ack_queues"]["call_1"] == [102, 103]


def test_sampler_prefers_a_forced_result_over_pending_ack() -> None:
    import torch

    session = _sampler_session({"call_1": [101, 102], "call_2": [103]})
    session["forced_function_token"] = 30
    session["forced_function_tokens"] = [30]
    model = _sampler_model(session)
    logits = torch.zeros(1, 1000)
    logits[0, 999] = 10.0

    out = model.sample(logits, None)
    assert int(out.sampled_token_ids[0, 0].item()) == 12
    assert session["func_token"] == 30


def test_sampler_speaks_ack_then_pads_while_call_is_outstanding() -> None:
    import torch

    session = _sampler_session({"call_1": [101, 102]}, active=False)
    model = _sampler_model(session)
    logits = torch.zeros(1, 1000)
    logits[0, 999] = 10.0

    out = model.sample(logits, None)
    assert int(out.sampled_token_ids[0, 0].item()) == 101
    assert session["nvc_tool_ack_queues"]["call_1"] == [102]
    assert model._duplex_previous_text_tokens["req-1"] == 101

    model._duplex_sampling_rows = {0: "req-1"}
    model._nvc_function_sampling_tokens = torch.tensor([12], dtype=torch.int64)
    out = model.sample(logits, None)
    assert int(out.sampled_token_ids[0, 0].item()) == 102
    assert session["nvc_tool_ack_queues"]["call_1"] == []

    model._duplex_sampling_rows = {0: "req-1"}
    model._nvc_function_sampling_tokens = torch.tensor([12], dtype=torch.int64)
    out = model.sample(logits, None)
    # The ack clip has drained, but the external tool is still outstanding.
    assert int(out.sampled_token_ids[0, 0].item()) == 12


def test_sampler_drains_ack_pads_and_releases_the_paced_ack_path() -> None:
    import torch

    session = _sampler_session({"call_1": [101, 12, 12]})
    model = _sampler_model(session)
    model._dtype = torch.float32

    class FunctionHead:
        def __call__(self, _hidden: object) -> torch.Tensor:
            return torch.tensor([[12]], dtype=torch.int64)

    model.function_head = FunctionHead()
    model_outputs = torch.zeros(1, 1, dtype=torch.float32)
    info = {"request_id": "req-1"}
    logits = torch.zeros(1, 1000)
    logits[0, 999] = 10.0

    data_plane = NemotronVoiceChatDataPlaneSession(lambda *_args, **_kwargs: None)
    data_plane.configure_runtime(
        {
            "nvc_text_bos_id": 1,
            "nvc_text_eos_id": 2,
            "nvc_text_pad_id": 12,
            "nvc_function_sotc_id": 20,
            "nvc_function_eotc_id": 21,
            "nvc_tokenizer_ref": "test",
        },
        tokenizer=SimpleNamespace(decode=lambda *_args, **_kwargs: ""),
    )
    plugin = _plugin()
    plugin.data_plane = data_plane
    request_id = duplex_resource_request_id(DuplexFence("session-a", epoch=1), "stage0")
    data_plane.begin_request(request_id)

    expected = [(1, 101, 0), (1, 12, 1), (0, 12, 0)]
    for expected_flag, expected_token, expected_steps in expected:
        output = model.make_omni_output(model_outputs, model_intermediate_buffer=[info])
        if expected_flag:
            assert "nvc_ack_continuation" in output.multimodal_outputs
            continuation = output.multimodal_outputs["nvc_ack_continuation"][0]
            progress = output.multimodal_outputs["nvc_ack_progress"][0]
        else:
            assert "nvc_ack_continuation" not in output.multimodal_outputs
            continuation = torch.tensor([0], dtype=torch.int64)
            progress = torch.tensor([0], dtype=torch.int64)
        assert int(continuation.item()) == expected_flag

        active = plugin.ack_path_active(
            request_id, {"nvc_ack_continuation": continuation, "nvc_ack_progress": progress}
        )
        assert active is bool(expected_flag)
        assert data_plane._requests[request_id].ack_path_steps == expected_steps

        model._duplex_sampling_rows = {0: "req-1"}
        model._nvc_function_sampling_tokens = torch.tensor([12], dtype=torch.int64)
        sampled = model.sample(logits, None)
        assert int(sampled.sampled_token_ids[0, 0].item()) == expected_token

    assert session["nvc_tool_ack_queues"] == {"call_1": []}


def test_ack_words_do_not_consume_the_no_progress_budget(monkeypatch) -> None:
    from vllm_omni.model_executor.models.nemotron_voicechat.duplex import plugin as plugin_module

    monkeypatch.setattr(plugin_module, "_ACK_PATH_MAX_STEPS", 2)
    data_plane = NemotronVoiceChatDataPlaneSession(lambda *_args, **_kwargs: None)
    plugin = _plugin()
    plugin.data_plane = data_plane
    request_id = duplex_resource_request_id(DuplexFence("session-budget", epoch=1), "stage0")
    data_plane.begin_request(request_id)

    for _ in range(10):
        assert plugin.ack_path_active(request_id, {"nvc_ack_continuation": 1, "nvc_ack_progress": 1})
        assert data_plane._requests[request_id].ack_path_steps == 0

    assert plugin.ack_path_active(request_id, {"nvc_ack_continuation": 1, "nvc_ack_progress": 0})
    assert data_plane._requests[request_id].ack_path_steps == 1
    assert plugin.ack_path_active(request_id, {"nvc_ack_continuation": 1, "nvc_ack_progress": 0})
    assert data_plane._requests[request_id].ack_path_steps == 2
    assert not plugin.ack_path_active(request_id, {"nvc_ack_continuation": 1, "nvc_ack_progress": 0})
    assert data_plane._requests[request_id].ack_path_steps == 2

    # A newly admitted phrase is speech progress, so its waiting tail receives
    # a fresh no-progress budget instead of inheriting the exhausted one.
    assert plugin.ack_path_active(request_id, {"nvc_ack_continuation": 1, "nvc_ack_progress": 1})
    assert data_plane._requests[request_id].ack_path_steps == 0


def test_buffered_tool_input_rejects_ack_messages() -> None:
    plugin = _plugin()
    plugin.data_plane = SimpleNamespace(configure_runtime=lambda *_args, **_kwargs: None)
    config = DuplexSessionConfig(
        model="nemotron-voicechat",
        extra_body={
            "auto_response": True,
            "tool_input_policy": "buffer",
            "realtime_tools": [{"name": "lookup", "ack_messages": ["One moment."]}],
        },
    )

    with pytest.raises(
        NemotronVoiceChatClientRuntimeConfigError,
        match="buffered tool input does not support ack_messages",
    ):
        asyncio.run(plugin.prepare_runtime_config(config, model_config=None))


def test_awaiting_publication_keeps_one_ack_token_on_the_paced_path() -> None:
    import torch

    session = _sampler_session({"call_1": [101]})
    session["nvc_awaiting_publication"] = True
    model = _sampler_model(session)
    model._dtype = torch.float32

    class FunctionHead:
        def __call__(self, _hidden: object) -> torch.Tensor:
            return torch.tensor([[12]], dtype=torch.int64)

    model.function_head = FunctionHead()
    model_outputs = torch.zeros(1, 1, dtype=torch.float32)
    info = {"request_id": "req-1"}
    logits = torch.zeros(1, 1000)
    logits[0, 999] = 10.0

    output = model.make_omni_output(model_outputs, model_intermediate_buffer=[info])
    assert int(output.multimodal_outputs["nvc_ack_continuation"][0].item()) == 1
    assert int(output.multimodal_outputs["nvc_ack_progress"][0].item()) == 0

    model._duplex_sampling_rows = {0: "req-1"}
    model._nvc_function_sampling_tokens = torch.tensor([12], dtype=torch.int64)
    sampled = model.sample(logits, None)
    assert int(sampled.sampled_token_ids[0, 0].item()) == 12
    assert session["nvc_tool_ack_queues"]["call_1"] == [101]

    session["nvc_awaiting_publication"] = False
    output = model.make_omni_output(model_outputs, model_intermediate_buffer=[info])
    assert "nvc_ack_continuation" not in output.multimodal_outputs


def test_next_ack_starts_after_a_completed_phrase_leaves_only_pads() -> None:
    import torch

    plugin = _plugin()
    plugin._tokenizers = {"tok": (None, _Tokenizer())}
    first = {"generation": 1, "call_id": "call_a", "name": "first", "tokens": [101, 102, *([12] * 64)]}
    second = {"generation": 2, "call_id": "call_b", "name": "second", "tokens": [201, 202, *([12] * 64)]}
    runtime = {
        "nvc_tokenizer_ref": "tok",
        "nvc_outstanding_tool_calls": ["call_a", "call_b"],
        "nvc_tool_ack_batches": [first, second],
    }
    session = _sampler_session()
    NemotronVoiceChatThinkerForConditionalGeneration._sync_tool_ack(session, runtime)
    model = _sampler_model(session)
    logits = torch.zeros(1, 1000)
    logits[0, 999] = 10.0

    for expected in (101, 102):
        out = model.sample(logits, None)
        assert int(out.sampled_token_ids[0, 0].item()) == expected
        model._duplex_sampling_rows = {0: "req-1"}
        model._nvc_function_sampling_tokens = torch.tensor([12], dtype=torch.int64)

    # A's trailing silence must not delay B's phrase. Within the requested
    # 25-frame window B speaks both words.
    spoken: list[int] = []
    for _ in range(25):
        out = model.sample(logits, None)
        token = int(out.sampled_token_ids[0, 0].item())
        if token != 12:
            spoken.append(token)
        model._duplex_sampling_rows = {0: "req-1"}
        model._nvc_function_sampling_tokens = torch.tensor([12], dtype=torch.int64)
        if spoken == [201, 202]:
            break
    assert spoken == [201, 202]

    updated = plugin._queue_function_response(runtime, "20", "call_b")
    NemotronVoiceChatThinkerForConditionalGeneration._sync_tool_ack(session, updated)
    model._duplex_sampling_rows = {0: "req-1"}
    model._nvc_function_sampling_tokens = torch.tensor([12], dtype=torch.int64)
    out = model.sample(logits, None)
    assert int(out.sampled_token_ids[0, 0].item()) == 12
    assert "call_a" in session["nvc_outstanding_tool_calls"]


def test_result_arriving_mid_ack_hands_the_text_channel_to_the_answer() -> None:
    import torch

    plugin = _plugin()
    plugin._tokenizers = {"tok": (None, _Tokenizer())}
    runtime = {
        "nvc_tokenizer_ref": "tok",
        "nvc_outstanding_tool_calls": ["call_1"],
        "nvc_tool_ack_batches": [
            {"generation": 1, "call_id": "call_1", "name": "lookup", "tokens": [101, 102, 103, 104]}
        ],
    }
    session = _sampler_session()
    NemotronVoiceChatThinkerForConditionalGeneration._sync_tool_ack(session, runtime)
    model = _sampler_model(session)
    logits = torch.zeros(1, 1000)
    logits[0, 999] = 10.0

    for expected in (101, 102):
        out = model.sample(logits, None)
        assert int(out.sampled_token_ids[0, 0].item()) == expected
        model._duplex_sampling_rows = {0: "req-1"}
        model._nvc_function_sampling_tokens = torch.tensor([12], dtype=torch.int64)

    updated = plugin._queue_function_response(runtime, "20", "call_1")
    assert updated is not None
    NemotronVoiceChatThinkerForConditionalGeneration._sync_tool_ack(session, updated)
    NemotronVoiceChatThinkerForConditionalGeneration._sync_forced_function_response(session, updated)
    assert "call_1" not in session["nvc_tool_ack_queues"]

    model._duplex_sampling_rows = {0: "req-1"}
    model._nvc_function_sampling_tokens = torch.tensor([12], dtype=torch.int64)
    out = model.sample(logits, None)
    assert int(out.sampled_token_ids[0, 0].item()) == 12

    model._duplex_sampling_rows = {0: "req-1"}
    model._nvc_function_sampling_tokens = torch.tensor([12], dtype=torch.int64)
    out = model.sample(logits, None)
    assert int(out.sampled_token_ids[0, 0].item()) == 999


def test_closing_a_session_releases_request_owned_ack_budget() -> None:
    data_plane = NemotronVoiceChatDataPlaneSession(lambda *_: None)
    data_plane.configure_runtime(
        {
            "nvc_text_bos_id": 1,
            "nvc_text_eos_id": 2,
            "nvc_text_pad_id": 12,
            "nvc_function_sotc_id": 20,
            "nvc_function_eotc_id": 21,
            "nvc_tokenizer_ref": "test",
        },
        tokenizer=SimpleNamespace(decode=lambda *_args, **_kwargs: ""),
    )
    plugin = _plugin()
    plugin.data_plane = data_plane
    request_a = duplex_resource_request_id(DuplexFence("session-a", epoch=1), "stage0")
    request_b = duplex_resource_request_id(DuplexFence("session-b", epoch=1), "stage0")
    data_plane.begin_request(request_a)
    data_plane.begin_request(request_b)
    metadata = {"nvc_ack_continuation": 1}

    assert plugin.ack_path_active(request_a, metadata) is True
    assert data_plane._requests[request_a].ack_path_steps == 1
    data_plane.close_session("session-a", active_request_id=request_a)
    assert request_a not in data_plane._requests
    assert plugin.ack_path_active(request_a, metadata) is False
    assert request_b in data_plane._requests


def test_ack_messages_do_not_change_the_model_visible_tool_prompt() -> None:
    plugin = _plugin()
    plugin.data_plane = SimpleNamespace(configure_runtime=lambda *_args, **_kwargs: None)
    special = {
        "nvc_text_bos_id": 1,
        "nvc_text_eos_id": 2,
        "nvc_text_pad_id": 12,
    }

    async def tokenizer_runtime(_model_config):
        return special, _Tokenizer()

    plugin._tokenizer_runtime = tokenizer_runtime

    def runtime(include_ack: bool) -> dict[str, object]:
        tool: dict[str, object] = {
            "type": "function",
            "name": "generate_random_number",
            "description": "Generate an integer.",
        }
        if include_ack:
            tool["ack_messages"] = ["One moment."]
        config = DuplexSessionConfig(
            extra_body={"auto_response": True, "realtime_tools": [tool]},
        )
        return asyncio.run(plugin.prepare_runtime_config(config, model_config=SimpleNamespace(max_model_len=4096)))

    without_ack = runtime(False)
    with_ack = runtime(True)
    assert with_ack["nvc_prompt_token_ids"] == without_ack["nvc_prompt_token_ids"]
    ack_tokens = with_ack["nvc_tool_ack_tokens"]
    assert isinstance(ack_tokens, dict)
    assert ack_tokens["generate_random_number"]
    assert "nvc_tool_ack_tokens" not in without_ack
    assert with_ack["nvc_tools_signature"] != without_ack["nvc_tools_signature"]


def test_prepare_runtime_config_rejects_mixed_ack_message_types() -> None:
    plugin = _plugin()
    plugin.data_plane = SimpleNamespace(configure_runtime=lambda *_args, **_kwargs: None)
    special = {
        "nvc_text_bos_id": 1,
        "nvc_text_eos_id": 2,
        "nvc_text_pad_id": 12,
    }

    async def tokenizer_runtime(_model_config):
        return special, _Tokenizer()

    plugin._tokenizer_runtime = tokenizer_runtime
    config = DuplexSessionConfig(
        extra_body={
            "auto_response": True,
            "realtime_tools": [
                {
                    "type": "function",
                    "name": "generate_random_number",
                    "ack_messages": ["One moment.", None, 123],
                }
            ],
        }
    )
    with pytest.raises(NemotronVoiceChatClientRuntimeConfigError, match="ack_messages entries must be strings"):
        asyncio.run(plugin.prepare_runtime_config(config, model_config=SimpleNamespace(max_model_len=4096)))


@pytest.mark.parametrize(("literal", "token_id"), [("<s>", 1), ("</s>", 2), ("<SPECIAL_12>", 12)])
def test_prepare_runtime_config_rejects_embedded_speech_control_tokens(literal: str, token_id: int) -> None:
    plugin = _plugin()
    plugin.data_plane = SimpleNamespace(configure_runtime=lambda *_args, **_kwargs: None)
    tokenizer = _Tokenizer()
    tokenizer.vocab[literal] = token_id
    special = {
        "nvc_text_bos_id": 1,
        "nvc_text_eos_id": 2,
        "nvc_text_pad_id": 12,
    }

    async def tokenizer_runtime(_model_config):
        return special, tokenizer

    plugin._tokenizer_runtime = tokenizer_runtime
    config = DuplexSessionConfig(
        extra_body={
            "auto_response": True,
            "realtime_tools": [
                {
                    "type": "function",
                    "name": "generate_random_number",
                    "ack_messages": [f"One {literal} moment."],
                }
            ],
        }
    )
    with pytest.raises(NemotronVoiceChatClientRuntimeConfigError, match="speech control"):
        asyncio.run(plugin.prepare_runtime_config(config, model_config=SimpleNamespace(max_model_len=4096)))


def test_prepare_runtime_config_tokenizes_ack_messages() -> None:
    plugin = _plugin()
    plugin.data_plane = SimpleNamespace(configure_runtime=lambda *_args, **_kwargs: None)
    tokenizer = _Tokenizer()
    special = {
        "nvc_text_bos_id": 1,
        "nvc_text_eos_id": 2,
        "nvc_text_pad_id": 12,
    }

    async def tokenizer_runtime(_model_config):
        return special, tokenizer

    plugin._tokenizer_runtime = tokenizer_runtime
    config = DuplexSessionConfig(
        extra_body={
            "auto_response": True,
            "realtime_tools": [
                {
                    "type": "function",
                    "name": "generate_random_number",
                    "ack_messages": ["One moment."],
                }
            ],
        }
    )
    runtime = asyncio.run(plugin.prepare_runtime_config(config, model_config=SimpleNamespace(max_model_len=4096)))
    sequences = runtime["nvc_tool_ack_tokens"]["generate_random_number"]
    assert len(sequences) == 1
    tokens = sequences[0]
    body = tokenizer.encode("One moment.")
    assert tokens[0] == 1
    assert tokens[1 : 1 + len(body)] == body
    assert tokens[-1] == 12
    assert 2 not in tokens
    assert tokens[1 + len(body) :] == [12] * _MIN_ACK_PAD_TOKENS
