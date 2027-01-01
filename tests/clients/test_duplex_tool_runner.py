# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""The client tool API and ``DuplexToolRunner`` against a fake socket."""

from __future__ import annotations

import asyncio
import json

import pytest

from tests.clients.test_duplex_client import SESSION_CLOSED, SESSION_CREATED, FakeSocket, make_client
from vllm_omni.clients.duplex import wrap_event
from vllm_omni.clients.tool_calls import _MAX_AUTO_CREATE_RETRIES, DuplexToolRunner, function_call_session_defaults

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def call_event(call_id="call_a", name="get_weather", arguments='{"city":"Taipei"}'):
    return {
        "type": "response.output_item.done",
        "response_id": "resp_1",
        "item": {"type": "function_call", "id": "item_1", "call_id": call_id, "name": name, "arguments": arguments},
    }


def settled_event(call_id="call_a"):
    return {
        "type": "duplex.function_call.settled",
        "event": {"call_id": call_id, "state": "timed_out", "reason": "timeout"},
    }


def sent(sock: FakeSocket, event_type: str) -> list[dict[str, object]]:
    return [event for event in sock.sent if event.get("type") == event_type]


def sent_call_ids(sock: FakeSocket) -> list[str]:
    ids = []
    for event in sent(sock, "conversation.item.create"):
        item = event["item"]
        assert isinstance(item, dict)
        ids.append(item["call_id"])
    return ids


def session_with(continuation: str) -> dict[str, object]:
    created = json.loads(json.dumps(SESSION_CREATED))
    created["session"]["capabilities"] = {"function_call_output_continuation": continuation}
    return created


async def settle() -> None:
    for _ in range(10):
        await asyncio.sleep(0)


async def run_with(sock: FakeSocket, handlers, body) -> None:
    client, _ = make_client(sock)
    async with client:
        task = asyncio.create_task(DuplexToolRunner(client, handlers).run())
        await settle()
        await body()
        await settle()
        sock.feed(SESSION_CLOSED)
        await asyncio.wait_for(task, 2)


def test_defaults_keep_pending_tools_across_an_interruption():
    assert function_call_session_defaults() == {"function_call_interrupt_policy": "keep"}


@pytest.mark.asyncio
async def test_client_helpers_send_documented_events():
    sock = FakeSocket()
    sock.feed(SESSION_CREATED)
    client, _ = make_client(sock)
    async with client:
        await client.send_function_call_output("call_a", "20")
        await client.cancel_function_call("call_a", reason="failed")
        items = sent(sock, "conversation.item.create")
        cancels = sent(sock, "function_call.cancel")
        sock.feed(SESSION_CLOSED)
    assert items[0]["item"] == {"type": "function_call_output", "call_id": "call_a", "output": "20"}
    assert (cancels[0]["call_id"], cancels[0]["reason"]) == ("call_a", "failed")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("continuation", "creates"),
    [("client_response_create", 1), ("automatic", 0), ("next_observation", 0)],
)
async def test_result_is_sent_and_continued_only_where_the_model_needs_it(continuation, creates):
    sock = FakeSocket()
    sock.feed(session_with(continuation))
    seen: list[dict[str, object]] = []

    async def get_weather(arguments):
        seen.append(arguments)
        return "25C"

    async def body():
        sock.feed(call_event())

    await run_with(sock, {"get_weather": get_weather}, body)
    assert seen == [{"city": "Taipei"}]
    item = sent(sock, "conversation.item.create")[0]["item"]
    assert isinstance(item, dict) and item["output"] == "25C"
    assert len(sent(sock, "response.create")) == creates


@pytest.mark.asyncio
async def test_a_failed_handler_reports_failure_without_its_text():
    sock = FakeSocket()
    sock.feed(SESSION_CREATED)

    async def broken(arguments):
        raise RuntimeError("secret detail")

    async def body():
        sock.feed(call_event())

    await run_with(sock, {"get_weather": broken}, body)
    assert sent(sock, "conversation.item.create") == []
    assert sent(sock, "function_call.cancel")[0]["reason"] == "failed"
    assert "secret detail" not in json.dumps(sent(sock, "function_call.cancel"))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "event",
    [call_event(name="unknown"), call_event(arguments="not json"), call_event(arguments="[1]")],
)
async def test_an_unusable_call_is_reported_as_failed(event):
    sock = FakeSocket()
    sock.feed(SESSION_CREATED)

    async def get_weather(arguments):
        return "25C"

    async def body():
        sock.feed(event)

    await run_with(sock, {"get_weather": get_weather}, body)
    assert sent(sock, "function_call.cancel")[0]["reason"] == "failed"


@pytest.mark.asyncio
async def test_a_settled_call_stops_its_tool_and_drops_the_result():
    sock = FakeSocket()
    sock.feed(SESSION_CREATED)
    cancelled = asyncio.Event()

    async def slow(arguments):
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return "late"

    async def body():
        sock.feed(call_event())
        await settle()
        sock.feed(settled_event())

    await run_with(sock, {"get_weather": slow}, body)
    assert cancelled.is_set()
    assert sent(sock, "conversation.item.create") == []


@pytest.mark.asyncio
async def test_a_call_that_settles_during_a_tool_gets_no_result_or_follow_up():
    sock = FakeSocket()
    sock.feed(session_with("client_response_create"))
    started = asyncio.Event()

    async def ignores_cancellation(arguments):
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            pass
        return "late"

    async def body():
        sock.feed(call_event())
        await started.wait()
        sock.feed(settled_event())

    await run_with(sock, {"get_weather": ignores_cancellation}, body)
    assert sent(sock, "conversation.item.create") == []
    assert sent(sock, "response.create") == []


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["raises", "returns_a_dict"])
async def test_a_call_that_settles_during_a_tool_gets_no_failure_report(outcome):
    sock = FakeSocket()
    sock.feed(SESSION_CREATED)
    started = asyncio.Event()

    async def ignores_cancellation(arguments):
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            pass
        if outcome == "raises":
            raise RuntimeError("late failure")
        return {"late": True}

    async def body():
        sock.feed(call_event())
        await started.wait()
        sock.feed(settled_event())

    await run_with(sock, {"get_weather": ignores_cancellation}, body)
    assert sent(sock, "function_call.cancel") == []


@pytest.mark.asyncio
async def test_run_waits_for_a_settled_tool_to_finish_its_cleanup():
    sock = FakeSocket()
    sock.feed(session_with("client_response_create"))
    cleanup_started = asyncio.Event()
    release = asyncio.Event()
    cleanup_done = asyncio.Event()

    async def cleans_up_slowly(arguments):
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cleanup_started.set()
            await release.wait()
            cleanup_done.set()
            raise
        return "late"

    client, _ = make_client(sock)
    async with client:
        task = asyncio.create_task(DuplexToolRunner(client, {"get_weather": cleans_up_slowly}).run())
        sock.feed(call_event())
        await settle()
        sock.feed(settled_event())
        await asyncio.wait_for(cleanup_started.wait(), 2)
        sock.feed(SESSION_CLOSED)
        await settle()
        assert not task.done()
        release.set()
        await asyncio.wait_for(task, 2)
        assert cleanup_done.is_set()
    assert sent(sock, "conversation.item.create") == []
    assert sent(sock, "function_call.cancel") == []
    assert sent(sock, "response.create") == []


@pytest.mark.asyncio
async def test_settled_calls_are_forgotten_once_their_tool_stops():
    sock = FakeSocket()
    sock.feed(SESSION_CREATED)
    client, _ = make_client(sock)
    async with client:
        runner = DuplexToolRunner(client, {})
        task = asyncio.create_task(asyncio.Event().wait())
        runner._tasks["call_a"] = task
        task.add_done_callback(lambda done: runner._forget("call_a", done))

        runner.handle_event(wrap_event(settled_event()))
        assert runner._settled == {"call_a"}
        assert runner._tasks == {"call_a": task}
        await settle()
        assert runner._settled == set()
        assert runner._tasks == {}

        runner.handle_event(wrap_event(settled_event("call_with_no_tool")))
        assert runner._settled == set()
        sock.feed(SESSION_CLOSED)


@pytest.mark.asyncio
async def test_a_non_string_output_is_reported_as_a_failed_tool():
    sock = FakeSocket()
    sock.feed(SESSION_CREATED)

    async def returns_a_dict(arguments):
        return {"temperature_c": 17}

    async def body():
        sock.feed(call_event())

    await run_with(sock, {"get_weather": returns_a_dict}, body)
    assert sent(sock, "conversation.item.create") == []
    assert sent(sock, "function_call.cancel")[0]["reason"] == "failed"


@pytest.mark.asyncio
async def test_a_slow_tool_does_not_block_the_next_one():
    sock = FakeSocket()
    sock.feed(SESSION_CREATED)
    release = asyncio.Event()
    order: list[str] = []

    async def slow(arguments):
        await release.wait()
        order.append("slow")
        return "slow"

    async def fast(arguments):
        order.append("fast")
        release.set()
        return "fast"

    async def body():
        sock.feed(call_event("call_a", name="slow"))
        await settle()
        sock.feed(call_event("call_b", name="fast"))

    await run_with(sock, {"slow": slow, "fast": fast}, body)
    assert order == ["fast", "slow"]


@pytest.mark.asyncio
async def test_a_tool_error_does_not_fail_a_consumer_waiting_for_an_event():
    sock = FakeSocket()
    sock.feed(SESSION_CREATED)
    client, _ = make_client(sock)
    async with client:
        waiter = asyncio.create_task(client.wait_for("response.done", timeout_s=2))
        await settle()
        sock.feed({"type": "error", "error": {"code": "tool_result_timeout", "message": "expired"}})
        sock.feed({"type": "response.done", "response": {"id": "resp_1"}})
        event = await asyncio.wait_for(waiter, 2)
        assert event.type == "response.done"
        sock.feed(SESSION_CLOSED)


@pytest.mark.asyncio
async def test_failed_result_is_recoverable_without_rerunning_handler(monkeypatch):
    from vllm_omni.clients.duplex import DuplexConnectionError

    sock = FakeSocket()
    sock.feed(session_with("client_response_create"))
    client, _ = make_client(sock)
    calls = []

    async def handler(arguments):
        calls.append(arguments)
        return "25C"

    async with client:
        runner = DuplexToolRunner(client, {"get_weather": handler})
        original = client.send_function_call_output

        async def fail(*args, **kwargs):
            raise DuplexConnectionError("disconnected")

        monkeypatch.setattr(client, "send_function_call_output", fail)
        runner.handle_event(wrap_event(call_event()))
        await settle()
        assert runner.undelivered_results == {"call_a": "25C"}
        assert isinstance(runner.delivery_errors["call_a"], DuplexConnectionError)
        assert sent(sock, "response.create") == []
        monkeypatch.setattr(client, "send_function_call_output", original)
        assert await runner.retry_result("call_a")
        assert len(calls) == 1
        assert runner.undelivered_results == {}
        assert runner.delivery_errors == {}
        assert len(sent(sock, "response.create")) == 1
        sock.feed(SESSION_CLOSED)


@pytest.mark.asyncio
@pytest.mark.parametrize("ack_only", [False, True])
async def test_immediate_tool_waits_for_generation_and_playback(ack_only):
    sock = FakeSocket()
    created = session_with("client_response_create")
    session = created["session"]
    assert isinstance(session, dict)
    session["playback_commit_policy"] = "ack_only" if ack_only else "commit_all_on_done"
    sock.feed(created)
    client, _ = make_client(sock)

    async def handler(arguments):
        return "25C"

    async with client:
        runner = DuplexToolRunner(client, {"get_weather": handler})
        runner.handle_event(wrap_event({"type": "response.created", "response": {"id": "resp_1"}}))
        runner.handle_event(wrap_event(call_event()))
        await settle()
        assert len(sent(sock, "conversation.item.create")) == 1
        assert sent(sock, "response.create") == []
        runner.handle_event(
            wrap_event(
                {
                    "type": "response.done",
                    "response": {"id": "resp_1", "metadata": {"playback": {"sent_ms": 100, "committed_ms": 0}}},
                }
            )
        )
        await settle()
        if ack_only:
            assert sent(sock, "response.create") == []
            for committed in (50, 100, 100):
                runner.handle_event(
                    wrap_event(
                        {
                            "type": "playback.acknowledged",
                            "event": {
                                "item_id": "item_resp_1",
                                "playback": {"sent_ms": 100, "committed_ms": committed},
                            },
                        }
                    )
                )
                await settle()
                assert len(sent(sock, "response.create")) == (0 if committed < 100 else 1)
        assert len(sent(sock, "response.create")) == 1
        sock.feed(SESSION_CLOSED)


@pytest.mark.asyncio
async def test_two_ready_tool_results_share_one_followup():
    sock = FakeSocket()
    sock.feed(session_with("client_response_create"))
    client, _ = make_client(sock)

    async def handler(arguments):
        return "25C"

    async with client:
        runner = DuplexToolRunner(client, {"get_weather": handler})
        runner.handle_event(wrap_event({"type": "response.created", "response": {"id": "resp_1"}}))
        runner.handle_event(wrap_event(call_event("call_a")))
        runner.handle_event(wrap_event(call_event("call_b")))
        await settle()
        assert len(sent(sock, "conversation.item.create")) == 2
        runner.handle_event(wrap_event({"type": "response.done", "response": {"id": "resp_1"}}))
        await settle()
        assert len(sent(sock, "response.create")) == 1
        assert runner._tasks == {}
        sock.feed(SESSION_CLOSED)


@pytest.mark.asyncio
@pytest.mark.parametrize("done_during_send", [False, True])
async def test_response_lifecycle_during_send_does_not_block_next_tool(monkeypatch, done_during_send):
    sock = FakeSocket()
    sock.feed(session_with("client_response_create"))
    client, _ = make_client(sock)

    async def handler(arguments):
        return "25C"

    async with client:
        runner = DuplexToolRunner(client, {"get_weather": handler})
        original = client.send
        sending = asyncio.Event()
        release = asyncio.Event()

        async def backpressured(event):
            await original(event)
            if event.get("type") == "response.create" and len(sent(sock, "response.create")) == 1:
                sending.set()
                await release.wait()

        monkeypatch.setattr(client, "send", backpressured)
        runner.handle_event(wrap_event(call_event()))
        await asyncio.wait_for(sending.wait(), 2)
        runner.handle_event(wrap_event({"type": "response.created", "response": {"id": "followup"}}))
        if done_during_send:
            runner.handle_event(wrap_event({"type": "response.done", "response": {"id": "followup"}}))
        release.set()
        await settle()
        if not done_during_send:
            runner.handle_event(wrap_event({"type": "response.done", "response": {"id": "followup"}}))
        runner.handle_event(wrap_event(call_event("call_b")))
        await settle()
        assert len(sent(sock, "response.create")) == 2
        sock.feed(SESSION_CLOSED)


@pytest.mark.asyncio
@pytest.mark.parametrize("created_before_failure", [False, True])
async def test_failed_continuation_is_retryable_without_resending_result(monkeypatch, created_before_failure):
    from vllm_omni.clients.duplex import DuplexConnectionError

    sock = FakeSocket()
    sock.feed(session_with("client_response_create"))
    client, _ = make_client(sock)
    handled = []

    async def handler(arguments):
        handled.append(arguments)
        return "25C"

    async with client:
        runner = DuplexToolRunner(client, {"get_weather": handler})
        original = client.send

        async def fail(event):
            if event.get("type") == "response.create":
                if created_before_failure:
                    runner.handle_event(wrap_event({"type": "response.created", "response": {"id": "observed"}}))
                raise DuplexConnectionError("continuation disconnected")
            return await original(event)

        monkeypatch.setattr(client, "send", fail)
        runner.handle_event(wrap_event(call_event()))
        await settle()
        assert runner.undelivered_results == {}
        assert runner.pending_continuations == {"call_a"}
        assert isinstance(runner.continuation_errors["call_a"], DuplexConnectionError)
        assert runner._ready.is_set() is not created_before_failure
        monkeypatch.setattr(client, "send", original)
        retry = asyncio.create_task(runner.retry_continuation("call_a"))
        await settle()
        if created_before_failure:
            assert not retry.done()
            runner.handle_event(wrap_event({"type": "response.done", "response": {"id": "observed"}}))
        assert await asyncio.wait_for(retry, 2)
        assert len(handled) == 1
        assert len(sent(sock, "conversation.item.create")) == 1
        assert len(sent(sock, "response.create")) == 1
        assert runner.pending_continuations == set()
        assert runner.continuation_errors == {}
        sock.feed(SESSION_CLOSED)


@pytest.mark.asyncio
async def test_result_delivered_during_followup_send_gets_its_own_continuation(monkeypatch):
    sock = FakeSocket()
    sock.feed(session_with("client_response_create"))
    client, _ = make_client(sock)

    async def handler(arguments):
        return "25C"

    async with client:
        runner = DuplexToolRunner(client, {"get_weather": handler})
        original = client.send
        sending = asyncio.Event()
        release = asyncio.Event()

        async def backpressured(event):
            await original(event)
            if event.get("type") == "response.create" and len(sent(sock, "response.create")) == 1:
                sending.set()
                await release.wait()

        monkeypatch.setattr(client, "send", backpressured)
        runner.handle_event(wrap_event(call_event()))
        await asyncio.wait_for(sending.wait(), 2)
        runner.handle_event(wrap_event(call_event("call_b")))
        await settle()
        release.set()
        await settle()
        assert len(sent(sock, "conversation.item.create")) == 2
        assert len(sent(sock, "response.create")) == 1
        runner.handle_event(wrap_event({"type": "response.created", "response": {"id": "followup"}}))
        runner.handle_event(wrap_event({"type": "response.done", "response": {"id": "followup"}}))
        await settle()
        assert len(sent(sock, "response.create")) == 2
        assert runner.pending_continuations == set()
        sock.feed(SESSION_CLOSED)


@pytest.mark.asyncio
async def test_settlement_discards_a_failed_continuation(monkeypatch):
    from vllm_omni.clients.duplex import DuplexConnectionError

    sock = FakeSocket()
    sock.feed(session_with("client_response_create"))
    client, _ = make_client(sock)

    async def handler(arguments):
        return "25C"

    async with client:
        runner = DuplexToolRunner(client, {"get_weather": handler})
        original = client.send

        async def fail(event):
            if event.get("type") == "response.create":
                raise DuplexConnectionError("disconnected")
            return await original(event)

        monkeypatch.setattr(client, "send", fail)
        runner.handle_event(wrap_event(call_event()))
        await settle()
        assert runner.pending_continuations == {"call_a"}
        runner.handle_event(wrap_event(settled_event()))
        assert runner.pending_continuations == set()
        assert runner.continuation_errors == {}
        with pytest.raises(KeyError):
            await runner.retry_continuation("call_a")
        assert sent(sock, "response.create") == []
        sock.feed(SESSION_CLOSED)


@pytest.mark.asyncio
@pytest.mark.parametrize("truncate_before_done", [False, True])
async def test_hard_truncate_releases_playback_without_another_ack(truncate_before_done):
    sock = FakeSocket()
    created = session_with("client_response_create")
    session = created["session"]
    assert isinstance(session, dict)
    session["playback_commit_policy"] = "ack_only"
    sock.feed(created)
    client, _ = make_client(sock)

    async def handler(arguments):
        return "25C"

    async with client:
        runner = DuplexToolRunner(client, {"get_weather": handler})
        runner.handle_event(wrap_event({"type": "response.created", "response": {"id": "resp_1"}}))
        runner.handle_event(wrap_event(call_event()))
        await settle()
        done = wrap_event(
            {
                "type": "response.done",
                "response": {"id": "resp_1", "metadata": {"playback": {"sent_ms": 1000, "committed_ms": 0}}},
            }
        )
        truncated = wrap_event(
            {
                "type": "playback.acknowledged",
                "event": {
                    "item_id": "item_resp_1",
                    "truncate": True,
                    "playback": {"sent_ms": 1000, "committed_ms": 200},
                },
            }
        )
        runner.handle_event(truncated if truncate_before_done else done)
        await settle()
        assert sent(sock, "response.create") == []
        runner.handle_event(done if truncate_before_done else truncated)
        await settle()
        assert len(sent(sock, "response.create")) == 1
        assert len(sent(sock, "conversation.item.create")) == 1
        # A stale ACK for the stopped response must not restore its debt while
        # the next response completes and another tool needs continuation.
        runner.handle_event(wrap_event({"type": "response.created", "response": {"id": "followup"}}))
        runner.handle_event(
            wrap_event(
                {
                    "type": "playback.acknowledged",
                    "event": {
                        "item_id": "item_resp_1",
                        "playback": {"sent_ms": 1000, "committed_ms": 200},
                    },
                }
            )
        )
        runner.handle_event(wrap_event({"type": "response.done", "response": {"id": "followup"}}))
        runner.handle_event(wrap_event(call_event("call_b")))
        await settle()
        assert len(sent(sock, "response.create")) == 2
        sock.feed(SESSION_CLOSED)


@pytest.mark.asyncio
async def test_sibling_tool_defers_response_create_until_batch_finishes():
    sock = FakeSocket()
    sock.feed(session_with("client_response_create"))
    client, _ = make_client(sock)
    gate = asyncio.Event()
    calls: list[str] = []

    async def lookup(args):
        city = str(args["city"])
        calls.append(city)
        if city == "Tokyo":
            await gate.wait()
        return city

    async with client:
        runner = DuplexToolRunner(client, {"get_weather": lookup})
        runner.handle_event(wrap_event(call_event("a", arguments='{"city":"Paris"}')))
        runner.handle_event(wrap_event(call_event("b", arguments='{"city":"Tokyo"}')))
        await settle()
        assert sent_call_ids(sock) == ["a"]
        assert sent(sock, "response.create") == []
        assert runner.pending_continuations == {"a"}

        gate.set()
        await settle()
        assert sent_call_ids(sock) == ["a", "b"]
        assert len(sent(sock, "response.create")) == 1
        assert calls == ["Paris", "Tokyo"]
        assert runner.pending_continuations == set()
        assert runner._pending_response_create_id is not None
        sock.feed(SESSION_CLOSED)


@pytest.mark.asyncio
async def test_sibling_timeout_settlement_releases_waiting_continuation():
    sock = FakeSocket()
    sock.feed(session_with("client_response_create"))
    client, _ = make_client(sock)
    gate = asyncio.Event()

    async def lookup(args):
        if args["city"] == "Tokyo":
            await gate.wait()
        return str(args["city"])

    async with client:
        runner = DuplexToolRunner(client, {"get_weather": lookup})
        runner.handle_event(wrap_event(call_event("a", arguments='{"city":"Paris"}')))
        runner.handle_event(wrap_event(call_event("b", arguments='{"city":"Tokyo"}')))
        await settle()
        assert sent(sock, "response.create") == []

        runner.handle_event(
            wrap_event({"type": "duplex.function_call.settled", "event": {"call_id": "b", "reason": "timeout"}})
        )
        await settle()
        assert sent_call_ids(sock) == ["a"]
        assert len(sent(sock, "response.create")) == 1
        assert runner.pending_continuations == set()
        sock.feed(SESSION_CLOSED)


@pytest.mark.asyncio
async def test_correlated_error_retries_after_active_turn_via_runner_run():
    sock = FakeSocket()
    sock.feed(session_with("client_response_create"))
    client, _ = make_client(sock)

    async def lookup(args):
        return str(args["city"])

    async with client:
        runner = DuplexToolRunner(client, {"get_weather": lookup})
        run_task = asyncio.create_task(runner.run())
        try:
            sock.feed(call_event("a", arguments='{"city":"Paris"}'))
            await settle()
            creates = sent(sock, "response.create")
            assert len(creates) == 1
            first_id = creates[0]["event_id"]
            assert runner.pending_continuations == set()

            sock.feed(
                {
                    "type": "error",
                    "error": {
                        "event_id": first_id,
                        "code": "response_already_active",
                        "message": "Another response is already active",
                    },
                }
            )
            sock.feed({"type": "response.created", "response": {"id": "resp_other"}})
            await settle()
            assert len(sent(sock, "response.create")) == 1
            assert runner.pending_continuations == {"a"}

            sock.feed({"type": "response.done", "response": {"id": "resp_other"}})
            await settle()
            creates = sent(sock, "response.create")
            assert len(creates) == 2
            assert creates[1]["event_id"] != first_id
            assert sent_call_ids(sock) == ["a"]
            assert runner.pending_continuations == set()
        finally:
            sock.feed(SESSION_CLOSED)
            await asyncio.wait_for(run_task, timeout=2.0)


@pytest.mark.asyncio
async def test_correlated_error_during_backpressured_send_retries_once_ready(monkeypatch):
    sock = FakeSocket()
    sock.feed(session_with("client_response_create"))
    client, _ = make_client(sock)

    async def lookup(args):
        return str(args["city"])

    async with client:
        runner = DuplexToolRunner(client, {"get_weather": lookup})
        original = client.send
        sending = asyncio.Event()
        release = asyncio.Event()

        async def backpressured(event):
            await original(event)
            if event.get("type") == "response.create" and len(sent(sock, "response.create")) == 1:
                sending.set()
                await release.wait()

        monkeypatch.setattr(client, "send", backpressured)
        runner.handle_event(wrap_event(call_event("a", arguments='{"city":"Paris"}')))
        await asyncio.wait_for(sending.wait(), 2.0)
        first_id = sent(sock, "response.create")[0]["event_id"]

        runner.handle_event(
            wrap_event(
                {
                    "type": "error",
                    "error": {
                        "event_id": first_id,
                        "code": "response_already_active",
                        "message": "Active response in progress",
                    },
                }
            )
        )
        runner.handle_event(wrap_event({"type": "response.created", "response": {"id": "resp_other"}}))
        release.set()
        await settle()
        assert len(sent(sock, "response.create")) == 1
        assert runner.pending_continuations == {"a"}

        task_a = runner._tasks["a"]
        runner.handle_event(wrap_event({"type": "response.done", "response": {"id": "resp_other"}}))
        await asyncio.wait_for(task_a, timeout=1.0)
        creates = sent(sock, "response.create")
        assert len(creates) == 2
        assert creates[1]["event_id"] != first_id
        assert runner.pending_continuations == set()
        sock.feed(SESSION_CLOSED)


@pytest.mark.asyncio
async def test_unrelated_error_does_not_clear_pending_response_create():
    sock = FakeSocket()
    sock.feed(session_with("client_response_create"))
    client, _ = make_client(sock)

    async def lookup(args):
        return str(args["city"])

    async with client:
        runner = DuplexToolRunner(client, {"get_weather": lookup})
        runner.handle_event(wrap_event(call_event("a", arguments='{"city":"Paris"}')))
        await settle()
        first_id = sent(sock, "response.create")[0]["event_id"]

        runner.handle_event(
            wrap_event({"type": "error", "error": {"event_id": "evt_other", "code": "invalid_request"}})
        )
        runner.handle_event(wrap_event({"type": "error", "error": {"code": "server_error"}}))
        runner.handle_event(wrap_event({"type": "error", "event_id": first_id, "error": {"code": "server_error"}}))
        await settle()
        assert len(sent(sock, "response.create")) == 1
        assert runner._pending_response_create_id == first_id

        runner.handle_event(
            wrap_event(
                {
                    "type": "error",
                    "error": {
                        "event_id": first_id,
                        "code": "response_already_active",
                        "message": "Active response in progress",
                    },
                }
            )
        )
        task_a = runner._tasks["a"]
        await asyncio.wait_for(task_a, timeout=1.0)
        creates = sent(sock, "response.create")
        assert len(creates) == 2
        assert creates[1]["event_id"] != first_id
        assert runner.pending_continuations == set()
        sock.feed(SESSION_CLOSED)


@pytest.mark.asyncio
async def test_correlated_error_retries_when_previous_task_done_before_forget():
    sock = FakeSocket()
    sock.feed(session_with("client_response_create"))
    client, _ = make_client(sock)

    async def lookup(args):
        return str(args["city"])

    async with client:
        runner = DuplexToolRunner(client, {"get_weather": lookup})
        runner.handle_event(wrap_event(call_event("a", arguments='{"city":"Paris"}')))
        done_task = runner._tasks["a"]
        await asyncio.wait_for(done_task, timeout=1.0)
        runner._tasks["a"] = done_task
        first_id = sent(sock, "response.create")[0]["event_id"]

        runner.handle_event(
            wrap_event(
                {
                    "type": "error",
                    "error": {
                        "event_id": first_id,
                        "code": "response_already_active",
                        "message": "Active response in progress",
                    },
                }
            )
        )
        await settle()
        creates = sent(sock, "response.create")
        assert len(creates) == 2
        assert creates[1]["event_id"] != first_id
        assert runner.pending_continuations == set()
        sock.feed(SESSION_CLOSED)


@pytest.mark.asyncio
async def test_response_created_before_correlated_error_still_retries_after_done():
    sock = FakeSocket()
    sock.feed(session_with("client_response_create"))
    client, _ = make_client(sock)

    async def lookup(args):
        return str(args["city"])

    async with client:
        runner = DuplexToolRunner(client, {"get_weather": lookup})
        run_task = asyncio.create_task(runner.run())
        try:
            sock.feed(call_event("a", arguments='{"city":"Paris"}'))
            await settle()
            creates = sent(sock, "response.create")
            assert len(creates) == 1
            first_id = creates[0]["event_id"]

            sock.feed({"type": "response.created", "response": {"id": "resp_other"}})
            sock.feed(
                {
                    "type": "error",
                    "error": {
                        "event_id": first_id,
                        "code": "response_already_active",
                        "message": "Another response is already active",
                    },
                }
            )
            await settle()
            assert len(sent(sock, "response.create")) == 1
            assert runner.pending_continuations == {"a"}

            sock.feed({"type": "response.done", "response": {"id": "resp_other"}})
            await settle()
            creates = sent(sock, "response.create")
            assert len(creates) == 2
            assert creates[1]["event_id"] != first_id
            assert runner.pending_continuations == set()
        finally:
            sock.feed(SESSION_CLOSED)
            await asyncio.wait_for(run_task, timeout=2.0)


@pytest.mark.asyncio
async def test_non_retryable_correlated_error_does_not_loop_and_keeps_pending():
    sock = FakeSocket()
    sock.feed(session_with("client_response_create"))
    client, _ = make_client(sock)

    async def lookup(args):
        return str(args["city"])

    async with client:
        runner = DuplexToolRunner(client, {"get_weather": lookup})
        runner.handle_event(wrap_event(call_event("a", arguments='{"city":"Paris"}')))
        await settle()
        first_id = sent(sock, "response.create")[0]["event_id"]

        runner.handle_event(
            wrap_event(
                {
                    "type": "error",
                    "error": {
                        "event_id": first_id,
                        "code": "invalid_request",
                        "message": "Invalid response.create payload",
                    },
                }
            )
        )
        await settle()
        assert len(sent(sock, "response.create")) == 1
        assert runner._pending_response_create_id is None
        assert runner.pending_continuations == {"a"}

        assert await runner.retry_continuation("a") is True
        creates = sent(sock, "response.create")
        assert len(creates) == 2
        assert creates[1]["event_id"] != first_id
        assert runner.pending_continuations == set()
        sock.feed(SESSION_CLOSED)


@pytest.mark.asyncio
async def test_settling_one_restored_sibling_does_not_strand_other_retry():
    sock = FakeSocket()
    sock.feed(session_with("client_response_create"))
    client, _ = make_client(sock)

    async def lookup(args):
        return str(args["city"])

    async with client:
        runner = DuplexToolRunner(client, {"get_weather": lookup})
        runner.handle_event(wrap_event(call_event("a", arguments='{"city":"Paris"}')))
        runner.handle_event(wrap_event(call_event("b", arguments='{"city":"Tokyo"}')))
        await settle()
        assert len(sent(sock, "response.create")) == 1
        first_id = sent(sock, "response.create")[0]["event_id"]

        runner.handle_event(wrap_event({"type": "response.created", "response": {"id": "resp_other"}}))
        runner.handle_event(
            wrap_event(
                {
                    "type": "error",
                    "error": {
                        "event_id": first_id,
                        "code": "response_already_active",
                        "message": "Active response in progress",
                    },
                }
            )
        )
        await settle()
        assert runner.pending_continuations == {"a", "b"}

        runner.handle_event(
            wrap_event({"type": "duplex.function_call.settled", "event": {"call_id": "a", "reason": "cancelled"}})
        )
        await settle()
        assert runner.pending_continuations == {"b"}
        assert len(sent(sock, "response.create")) == 1

        runner.handle_event(wrap_event({"type": "response.done", "response": {"id": "resp_other"}}))
        await settle()
        creates = sent(sock, "response.create")
        assert len(creates) == 2
        assert creates[1]["event_id"] != first_id
        assert runner.pending_continuations == set()
        sock.feed(SESSION_CLOSED)


@pytest.mark.asyncio
@pytest.mark.parametrize("code", ["invalid_request", "response_already_active"])
async def test_queued_sibling_respects_shared_create_retry_limit(monkeypatch, code):
    sock = FakeSocket()
    sock.feed(session_with("client_response_create"))
    client, _ = make_client(sock)

    async def lookup(args):
        return args["city"]

    async with client:
        runner = DuplexToolRunner(client, {"get_weather": lookup})
        original = client.send

        async def reject_before_send_returns(event):
            event_id = await original(event)
            if event["type"] == "response.create":
                runner.handle_event(
                    wrap_event(
                        {
                            "type": "error",
                            "error": {"event_id": event["event_id"], "code": code, "message": "Rejected"},
                        }
                    )
                )
                await asyncio.sleep(0)
            return event_id

        monkeypatch.setattr(client, "send", reject_before_send_returns)
        for cid in ("a", "b"):
            runner.handle_event(wrap_event(call_event(cid)))
        await asyncio.wait_for(asyncio.gather(*runner._tasks.values()), timeout=2)
        attempts = 1 if code == "invalid_request" else 1 + _MAX_AUTO_CREATE_RETRIES
        assert len(sent(sock, "response.create")) == attempts
        assert runner.pending_continuations == {"a", "b"}
        assert set(runner.continuation_errors) == {"a", "b"}

        monkeypatch.setattr(client, "send", original)
        assert await asyncio.wait_for(runner.retry_continuation("b"), timeout=2)
        assert len(sent(sock, "response.create")) == attempts + 1
        assert sent_call_ids(sock) == ["a", "b"]
        assert not runner.pending_continuations
        assert not runner.continuation_errors
        sock.feed(SESSION_CLOSED)


@pytest.mark.asyncio
@pytest.mark.parametrize("settle_during_send", [False, True])
async def test_failed_sibling_waits_for_server_settlement(monkeypatch, settle_during_send):
    sock = FakeSocket()
    sock.feed(session_with("client_response_create"))
    client, _ = make_client(sock)

    async def lookup(args):
        if args["city"] == "Tokyo":
            raise ValueError("tool failed")
        return args["city"]

    async with client:
        runner = DuplexToolRunner(client, {"get_weather": lookup})
        settled = wrap_event(
            {
                "type": "duplex.function_call.settled",
                "event": {"call_id": "b", "state": "cancelled", "reason": "client_failed"},
            }
        )
        original = client.cancel_function_call

        async def cancel(call_id, **kwargs):
            await original(call_id, **kwargs)
            if settle_during_send:
                runner.handle_event(settled)

        monkeypatch.setattr(client, "cancel_function_call", cancel)
        runner.handle_event(wrap_event(call_event("a")))
        runner.handle_event(wrap_event(call_event("b", arguments='{"city":"Tokyo"}')))
        await settle()
        assert sent_call_ids(sock) == ["a"]
        assert [e["call_id"] for e in sent(sock, "function_call.cancel")] == ["b"]
        if not settle_during_send:
            assert sent(sock, "response.create") == []
            runner.handle_event(settled)
            await settle()
        assert len(sent(sock, "response.create")) == 1
        assert not runner.pending_continuations
        sock.feed(SESSION_CLOSED)


@pytest.mark.asyncio
async def test_failed_cancel_write_blocks_sibling_until_cancellation_recovers(monkeypatch):
    from vllm_omni.clients.duplex import DuplexConnectionError

    sock = FakeSocket()
    sock.feed(session_with("client_response_create"))
    client, _ = make_client(sock)

    async def lookup(args):
        return args["city"]

    async def fail_cancel(*args, **kwargs):
        raise DuplexConnectionError("not delivered")

    async with client:
        runner = DuplexToolRunner(client, {"get_weather": lookup})
        original = client.cancel_function_call
        monkeypatch.setattr(client, "cancel_function_call", fail_cancel)
        runner.handle_event(wrap_event(call_event("ok")))
        runner.handle_event(wrap_event(call_event("bad", name="unknown")))
        await settle()
        assert sent_call_ids(sock) == ["ok"]
        assert runner.pending_cancellations == {"bad"}
        assert not sent(sock, "response.create")
        monkeypatch.setattr(client, "cancel_function_call", original)
        await client.cancel_function_call("bad", reason="failed")
        await settle()
        assert not sent(sock, "response.create")
        runner.handle_event(wrap_event(settled_event("bad")))
        await settle()
        assert not runner.pending_cancellations
        assert len(sent(sock, "response.create")) == 1
        sock.feed(SESSION_CLOSED)


@pytest.mark.asyncio
@pytest.mark.parametrize("retry", [False, True])
async def test_undelivered_sibling_blocks_continuation_until_retried_or_settled(monkeypatch, retry):
    from vllm_omni.clients.duplex import DuplexConnectionError

    sock = FakeSocket()
    sock.feed(session_with("client_response_create"))
    client, _ = make_client(sock)

    async def lookup(args):
        return args["city"]

    async with client:
        runner = DuplexToolRunner(client, {"get_weather": lookup})
        original = client.send_function_call_output

        async def fail_b(call_id, output):
            if call_id == "b":
                raise DuplexConnectionError("disconnected")
            await original(call_id, output)

        monkeypatch.setattr(client, "send_function_call_output", fail_b)
        runner.handle_event(wrap_event(call_event("a")))
        runner.handle_event(wrap_event(call_event("b")))
        await settle()
        assert sent_call_ids(sock) == ["a"]
        assert runner.pending_continuations == {"a"}
        assert runner.undelivered_results == {"b": "Taipei"}
        assert not sent(sock, "response.create")
        if retry:
            monkeypatch.setattr(client, "send_function_call_output", original)
            assert await asyncio.wait_for(runner.retry_result("b"), timeout=2)
        else:
            runner.handle_event(wrap_event(settled_event("b")))
        await settle()
        assert sent_call_ids(sock) == (["a", "b"] if retry else ["a"])
        assert len(sent(sock, "response.create")) == 1
        assert not runner.undelivered_results
        assert not runner.pending_continuations
        sock.feed(SESSION_CLOSED)


@pytest.mark.asyncio
async def test_settlement_during_create_does_not_automatically_resend(monkeypatch):
    sock = FakeSocket()
    sock.feed(session_with("client_response_create"))
    client, _ = make_client(sock)

    async def lookup(args):
        return args["city"]

    async with client:
        runner = DuplexToolRunner(client, {"get_weather": lookup})
        original = client.send
        written = asyncio.Event()

        async def pause_after_write(event):
            event_id = await original(event)
            if event["type"] == "response.create":
                written.set()
                await asyncio.Event().wait()
            return event_id

        monkeypatch.setattr(client, "send", pause_after_write)
        runner.handle_event(wrap_event(call_event("a")))
        runner.handle_event(wrap_event(call_event("b")))
        await asyncio.wait_for(written.wait(), timeout=2)
        runner.handle_event(wrap_event(settled_event("a")))
        await settle()
        assert len(sent(sock, "response.create")) == 1
        assert runner.pending_continuations == {"b"}
        assert set(runner.continuation_errors) == {"b"}
        monkeypatch.setattr(client, "send", original)
        assert await asyncio.wait_for(runner.retry_continuation("b"), timeout=2)
        assert len(sent(sock, "response.create")) == 2
        assert sent_call_ids(sock) == ["a", "b"]
        sock.feed(SESSION_CLOSED)


@pytest.mark.asyncio
@pytest.mark.parametrize("last", ["settled", "retried", "settled_during_retry"])
async def test_failed_sibling_outputs_can_be_retried_sequentially(monkeypatch, last):
    from vllm_omni.clients.duplex import DuplexConnectionError

    sock = FakeSocket()
    sock.feed(session_with("client_response_create"))
    client, _ = make_client(sock)

    async def lookup(args):
        return args["city"]

    async def fail(*args, **kwargs):
        raise DuplexConnectionError("disconnected")

    async with client:
        runner = DuplexToolRunner(client, {"get_weather": lookup})
        original = client.send_function_call_output
        monkeypatch.setattr(client, "send_function_call_output", fail)
        runner.handle_event(wrap_event(call_event("a")))
        runner.handle_event(wrap_event(call_event("b")))
        await settle()
        assert set(runner.delivery_errors) == {"a", "b"}
        monkeypatch.setattr(client, "send_function_call_output", original)
        assert await asyncio.wait_for(runner.retry_result("a"), timeout=2)
        assert runner.pending_continuations == {"a"}
        assert not sent(sock, "response.create")
        if last == "retried":
            assert await asyncio.wait_for(runner.retry_result("b"), timeout=2)
        elif last == "settled_during_retry":
            runner.handle_event(wrap_event({"type": "response.created", "response": {"id": "active"}}))
            retry = asyncio.create_task(runner.retry_result("b"))
            await settle()
            assert runner.pending_continuations == {"a", "b"}
            runner.handle_event(wrap_event(settled_event("b")))
            assert not await asyncio.wait_for(retry, timeout=2)
            assert not sent(sock, "response.create")
            runner.handle_event(wrap_event({"type": "response.done", "response": {"id": "active"}}))
        else:
            runner.handle_event(wrap_event(settled_event("b")))
        await settle()
        assert sent_call_ids(sock) == (["a"] if last == "settled" else ["a", "b"])
        assert len(sent(sock, "response.create")) == 1
        assert not runner.pending_continuations
        assert not runner.delivery_errors
        sock.feed(SESSION_CLOSED)
