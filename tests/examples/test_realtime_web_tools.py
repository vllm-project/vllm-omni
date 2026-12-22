# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
import json

import pytest

from examples.online_serving.realtime_web import server, tools

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _run(executor: tools.RealtimeToolExecutor, name: str, arguments: str) -> dict:
    return json.loads(asyncio.run(executor.run(name, arguments)))


def test_realtime_tools_use_the_flat_session_shape() -> None:
    names = [tool["name"] for tool in tools.RealtimeToolExecutor().realtime_tools]
    assert names == [
        "calculator",
        "get_current_datetime",
        "get_city_weather",
        "convert_currency",
        "DeepSeek",
        "get_current_location",
        "WebSearch",
    ]
    tool = tools.RealtimeToolExecutor().realtime_tools[0]
    assert tool["type"] == "function"
    assert tool["parameters"]["required"] == ["expression"]


def test_calculator_returns_the_result_and_rejects_code() -> None:
    executor = tools.RealtimeToolExecutor()
    assert _run(executor, "calculator", '{"expression": "17 * 23"}') == {
        "ok": True,
        "result": {"expression": "17 * 23", "result": 391, "summary": "17 * 23 = 391"},
    }
    assert _run(executor, "calculator", '{"expression": "__import__(\'os\')"}')["error"]["code"] == (
        "calculator_unsupported_function"
    )


def test_bad_calls_become_error_outputs() -> None:
    executor = tools.RealtimeToolExecutor()
    assert _run(executor, "rm_rf", "{}")["error"]["code"] == "unknown_tool"
    assert _run(executor, "calculator", "not json")["error"]["code"] == "invalid_tool_arguments"
    assert _run(executor, "calculator", '{"expr": "1"}')["error"]["code"] == "invalid_tool_arguments"


def test_weather_aliases_map_to_the_registered_tool() -> None:
    assert tools._canonical_tool_name("get_weather") == "get_city_weather"
    assert tools._canonical_tool_name("Get City Weather") == "get_city_weather"
    assert tools._canonical_tool_name("get_current_location") == "get_current_location"


def test_optional_tools_need_their_env_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VLLM_REALTIME_WEB_TOOL_DDG", "1")
    names = [tool["name"] for tool in tools.RealtimeToolExecutor().realtime_tools]
    assert "duckduckgo_search" in names
    assert "WebFetch" not in names


def test_webfetch_blocks_private_hosts() -> None:
    with pytest.raises(ValueError, match="webfetch_ssrf_blocked"):
        tools._check_ssrf("http://127.0.0.1:8091/")


class _Tools:
    realtime_tools = [{"type": "function", "name": "calculator"}]

    async def run(self, name: str, arguments: str) -> str:
        return json.dumps({"name": name, "arguments": arguments})


def test_session_update_gets_tools_only_when_it_has_none() -> None:
    update = json.dumps({"type": "session.update", "session": {"instructions": "x"}})
    assert json.loads(server._with_session_tools(update, _Tools()))["session"] == {
        "instructions": "x",
        "tools": _Tools.realtime_tools,
    }
    own = json.dumps({"type": "session.update", "session": {"tools": []}})
    assert server._with_session_tools(own, _Tools()) == own
    append = json.dumps({"type": "input_audio_buffer.append", "audio": "AA"})
    assert server._with_session_tools(append, _Tools()) == append


def test_function_call_is_answered_then_followed_up() -> None:
    sent: list[dict] = []

    class _Backend:
        async def send(self, message: str) -> None:
            sent.append(json.loads(message))

    event = {
        "type": "response.output_item.done",
        "item": {
            "type": "function_call",
            "call_id": "call_1",
            "name": "calculator",
            "arguments": '{"expression": "1+1"}',
        },
    }
    call = server._finished_function_call(event)
    assert call is not None
    assert server._finished_function_call({"type": "response.function_call_arguments.done", "call_id": "x"}) is None
    assert server._finished_function_call({"type": "response.output_item.done", "item": {"type": "message"}}) is None
    asyncio.run(server._answer_function_call(_Backend(), _Tools(), call))
    assert [message["type"] for message in sent] == ["conversation.item.create", "response.create"]
    sent.clear()
    asyncio.run(server._answer_function_call(_Backend(), _Tools(), call, follow_up=False))
    assert [message["type"] for message in sent] == ["conversation.item.create"]
    assert server._is_user_commit('{"type":"input_audio_buffer.commit"}')


def test_follow_up_waits_until_the_tool_response_is_done() -> None:
    sent: list[dict] = []

    class _Backend:
        async def send(self, message: str) -> None:
            sent.append(json.loads(message))

    call = {
        "type": "function_call",
        "call_id": "call_1",
        "name": "calculator",
        "arguments": '{"expression": "1+1"}',
    }
    state = {"count": 0, "gen": 0, "pending_gen": 0, "awaiting_done": False, "ready": False}
    server._hold_follow_up_for_response_done(state)
    asyncio.run(server._answer_function_call(_Backend(), _Tools(), call, follow_state=state))
    assert [message["type"] for message in sent] == ["conversation.item.create"]
    assert state["ready"] is True
    assert server._take_deferred_follow_up(state) is True
    assert server._take_deferred_follow_up(state) is False

    state["ready"] = True
    state["pending_gen"] = 0
    state["gen"] = 1
    assert server._take_deferred_follow_up(state) is False

    class _CommitDuringTool(_Tools):
        async def run(self, name: str, arguments: str) -> str:
            state["gen"] += 1
            state["awaiting_done"] = False
            state["ready"] = False
            return await super().run(name, arguments)

    state.update({"awaiting_done": True, "ready": False, "gen": 0, "pending_gen": 0})
    sent.clear()
    asyncio.run(server._answer_function_call(_Backend(), _CommitDuringTool(), call, follow_state=state))
    assert [message["type"] for message in sent] == ["conversation.item.create"]
    assert state["ready"] is False

    state.update({"awaiting_done": False, "ready": False, "gen": 2, "pending_gen": 0})
    sent.clear()
    asyncio.run(server._answer_function_call(_Backend(), _Tools(), call, follow_state=state))
    assert [message["type"] for message in sent] == ["conversation.item.create", "response.create"]
    assert not server._is_user_commit('{"type":"input_audio_buffer.append"}')
    item = sent[0]["item"]
    assert item["type"] == "function_call_output"
    assert item["call_id"] == "call_1"
    assert json.loads(item["output"]) == {"name": "calculator", "arguments": '{"expression": "1+1"}'}


def test_latest_frame_is_kept_and_passed_only_when_the_executor_asks() -> None:
    state = {"gen": 0, "count": 0, "awaiting_done": False, "ready": False, "last_frame": "", "turn_frame": ""}
    server._note_client_event(state, {"type": "input_audio_buffer.append", "video_frames": ["frame-a", "frame-b"]})
    server._note_client_event(state, {"type": "input_audio_buffer.append", "audio": "pcm"})
    assert state["last_frame"] == "frame-b"
    server._note_client_event(state, {"type": "input_audio_buffer.commit"})
    assert state["turn_frame"] == "frame-b"

    seen: dict[str, str] = {}

    class _FrameTools(_Tools):
        uses_latest_frame = True

        async def run(self, name: str, arguments: str, frame_b64: str = "") -> str:
            seen["frame"] = frame_b64
            return await super().run(name, arguments)

    sent: list[dict] = []

    class _Backend:
        async def send(self, message: str) -> None:
            sent.append(json.loads(message))

    call = {"type": "function_call", "call_id": "call_1", "name": "calculator", "arguments": "{}"}
    asyncio.run(
        server._answer_function_call(
            _Backend(), _FrameTools(), call, follow_up=False, follow_state=state, frame_b64=state["turn_frame"]
        )
    )
    assert seen["frame"] == "frame-b"
    asyncio.run(server._answer_function_call(_Backend(), _Tools(), call, follow_up=False, follow_state=state))
    assert sent[-1]["item"]["output"]


def test_two_calls_in_one_turn_follow_up_once() -> None:
    sent: list[dict] = []

    class _Backend:
        async def send(self, message: str) -> None:
            sent.append(json.loads(message))

    state = {"count": 0, "gen": 0, "pending_gen": 0, "awaiting_done": False, "ready": False}
    call = {"type": "function_call", "call_id": "call_1", "name": "calculator", "arguments": "{}"}
    server._hold_follow_up_for_response_done(state)
    server._begin_tool_call(state)
    server._begin_tool_call(state)
    asyncio.run(server._answer_function_call(_Backend(), _Tools(), call, follow_state=state))
    asyncio.run(server._answer_function_call(_Backend(), _Tools(), {**call, "call_id": "call_2"}, follow_state=state))
    assert [message["type"] for message in sent] == ["conversation.item.create", "conversation.item.create"]
    assert server._take_deferred_follow_up(state) is True


def test_tool_followups_allow_five_rounds_then_one_final_answer() -> None:
    assert server._MAX_TOOL_FOLLOWUPS == 5
    state = {
        "count": 5,
        "gen": 1,
        "pending_gen": 0,
        "awaiting_done": False,
        "ready": False,
        "final_answer": False,
        "inflight": 0,
        "inflight_gen": None,
    }
    # At the cap, the proxy still opens one answer create (AURA injects the nudge).
    follow_up = state["count"] < server._MAX_TOOL_FOLLOWUPS
    final_answer = not follow_up and not state.get("final_answer")
    assert follow_up is False and final_answer is True
    state["final_answer"] = True
    assert not (not follow_up and not state.get("final_answer"))
    server._note_client_event(state, {"type": "input_audio_buffer.commit"})
    assert state["count"] == 0 and state["final_answer"] is False


def test_vision_tools_hide_search_and_report_unknown_names() -> None:
    executor = tools.VisionToolExecutor()
    names = [tool["name"] for tool in executor.realtime_tools]
    assert names == [
        "deepseek_vlm_search",
        "get_current_datetime",
        "DeepSeek",
        "get_current_location",
        "get_city_weather",
        "visual_web_search",
    ]
    assert executor.uses_latest_frame is True
    assert asyncio.run(executor.run("draw", "{}")) == "tool not found: draw"
    assert "no video frame" in asyncio.run(executor.run("visual_web_search", '{"query": "logo"}'))


@pytest.mark.asyncio
async def test_backend_close_cancels_outstanding_tool_tasks() -> None:
    cancelled = asyncio.Event()

    class _Tools:
        async def run(self, name, arguments, frame_b64=""):
            del name, arguments, frame_b64
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                cancelled.set()
                raise
            return "{}"

    class _Backend:
        def __init__(self) -> None:
            self._sent = False

        def __aiter__(self):
            return self

        async def __anext__(self):
            if self._sent:
                await asyncio.sleep(30)
            self._sent = True
            return json.dumps(
                {
                    "type": "response.output_item.done",
                    "item": {
                        "type": "function_call",
                        "call_id": "call_x",
                        "name": "calculator",
                        "arguments": "{}",
                    },
                }
            )

        async def send(self, message):
            del message

    class _Client:
        async def send_text(self, message):
            del message

        async def send_bytes(self, message):
            del message

    task = asyncio.create_task(
        server._pump_backend_to_client(
            _Client(),
            _Backend(),
            _Tools(),
            {"count": 0, "gen": 0, "final_answer": False},
        )
    )
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert cancelled.is_set()


class _QueueBackend:
    """Backend stub: yields pushed events and records what the proxy sends."""

    def __init__(self) -> None:
        self.inbox: asyncio.Queue[str] = asyncio.Queue()
        self.sent: list[dict] = []

    def push(self, event: dict) -> None:
        self.inbox.put_nowait(json.dumps(event))

    def __aiter__(self):
        return self

    async def __anext__(self) -> str:
        return await self.inbox.get()

    async def send(self, message: str) -> None:
        self.sent.append(json.loads(message))

    def types(self) -> list[str]:
        return [message["type"] for message in self.sent]


class _NullClient:
    async def send_text(self, message: str) -> None:
        del message

    async def send_bytes(self, message: bytes) -> None:
        del message


def _call_event(call_id: str, response_id: str | None) -> dict:
    event: dict = {
        "type": "response.output_item.done",
        "item": {"type": "function_call", "call_id": call_id, "name": "calculator", "arguments": "{}"},
    }
    if response_id is not None:
        event["response_id"] = response_id
    return event


def _proxy_state() -> dict:
    return {
        "count": 0,
        "gen": 0,
        "pending_gen": 0,
        "awaiting_done": False,
        "ready": False,
        "final_answer": False,
        "inflight": 0,
        "inflight_gen": None,
        "last_frame": "",
        "speech_turn_frame": "",
        "speech_input_frames": {},
        "speech_clear_cuts": [],
        "append_counter": 0,
        "turn_frame": "",
        "frames_by_response": {},
        "admitted_frames": [],
        "client_commit_ack_ids": [],
        "pending_response_id": None,
    }


def _note_speech_appends(state: dict, frames: list[tuple[str, str]]) -> None:
    for event_id, frame in frames:
        server._note_client_event(
            state,
            {
                "type": "input_audio_buffer.append",
                "event_id": event_id,
                "video_frames": [frame],
            },
        )


async def _settle() -> None:
    for _ in range(5):
        await asyncio.sleep(0.01)


@pytest.mark.asyncio
@pytest.mark.parametrize("result_before_other_done", [False, True])
async def test_follow_up_waits_for_the_response_that_owns_the_call(result_before_other_done: bool) -> None:
    # A is still draining when B publishes a call. A finishes first.
    gate = asyncio.Event()

    class _GatedTools(_Tools):
        async def run(self, name: str, arguments: str) -> str:
            await gate.wait()
            return await super().run(name, arguments)

    backend = _QueueBackend()
    state = _proxy_state()
    server._note_client_event(state, {"type": "input_audio_buffer.commit"})
    pump = asyncio.create_task(server._pump_backend_to_client(_NullClient(), backend, _GatedTools(), state))
    try:
        backend.push(_call_event("call_b", "resp_B"))
        await _settle()
        if result_before_other_done:
            gate.set()
            await _settle()
            assert backend.types() == ["conversation.item.create"]
        backend.push({"type": "response.done", "response_id": "resp_A"})
        await _settle()
        if not result_before_other_done:
            gate.set()
            await _settle()
        # A's completion must not release B's follow-up: B is still active.
        assert "response.create" not in backend.types()
        backend.push({"type": "response.done", "response_id": "resp_B"})
        await _settle()
        assert backend.types().count("response.create") == 1
        assert backend.types()[-1] == "response.create"
    finally:
        pump.cancel()
        await asyncio.gather(pump, return_exceptions=True)


@pytest.mark.asyncio
async def test_follow_up_keeps_the_old_release_when_the_response_id_is_missing() -> None:
    backend = _QueueBackend()
    state = _proxy_state()
    server._note_client_event(state, {"type": "input_audio_buffer.commit"})
    pump = asyncio.create_task(server._pump_backend_to_client(_NullClient(), backend, _Tools(), state))
    try:
        backend.push(_call_event("call_x", None))
        await _settle()
        backend.push({"type": "response.done"})
        await _settle()
        assert backend.types() == ["conversation.item.create", "response.create"]
    finally:
        pump.cancel()
        await asyncio.gather(pump, return_exceptions=True)


@pytest.mark.asyncio
async def test_tool_frame_belongs_to_the_turn_that_made_the_call() -> None:
    seen: list[str] = []

    class _FrameTools(_Tools):
        uses_latest_frame = True

        async def run(self, name: str, arguments: str, frame_b64: str = "") -> str:
            seen.append(frame_b64)
            return await super().run(name, arguments)

    backend = _QueueBackend()
    state = _proxy_state()
    pump = asyncio.create_task(server._pump_backend_to_client(_NullClient(), backend, _FrameTools(), state))
    try:
        # Turn 1: camera on.
        server._note_client_event(state, {"type": "input_audio_buffer.append", "video_frames": ["frame-1"]})
        server._note_client_event(state, {"type": "input_audio_buffer.commit"})
        backend.push({"type": "response.created", "response_id": "resp_1"})
        backend.push(_call_event("call_1", "resp_1"))
        await _settle()
        # A second call in the same turn keeps that turn's frame.
        backend.push(_call_event("call_1b", "resp_1"))
        await _settle()
        # Turn 2: camera turned off, audio only.
        server._note_client_event(state, {"type": "input_audio_buffer.append", "audio": "pcm"})
        server._note_client_event(state, {"type": "input_audio_buffer.commit"})
        backend.push({"type": "response.created", "response_id": "resp_2"})
        backend.push(_call_event("call_2", "resp_2"))
        await _settle()
    finally:
        pump.cancel()
        await asyncio.gather(pump, return_exceptions=True)
    assert seen == ["frame-1", "frame-1", ""]


@pytest.mark.asyncio
async def test_unsubmitted_commit_does_not_replace_the_admitted_response_frame() -> None:
    seen: list[str] = []

    class _FrameTools(_Tools):
        uses_latest_frame = True

        async def run(self, name: str, arguments: str, frame_b64: str = "") -> str:
            seen.append(frame_b64)
            return await super().run(name, arguments)

    backend = _QueueBackend()
    state = _proxy_state()
    pump = asyncio.create_task(server._pump_backend_to_client(_NullClient(), backend, _FrameTools(), state))
    try:
        server._note_client_event(state, {"type": "input_audio_buffer.append", "video_frames": ["frame-a"]})
        server._note_client_event(state, {"type": "input_audio_buffer.commit"})
        backend.push({"type": "response.created", "response_id": "resp_A"})
        await _settle()
        # A later video-only commit rotates the client buffer but is not admitted.
        server._note_client_event(state, {"type": "input_audio_buffer.append", "video_frames": ["frame-b"]})
        server._note_client_event(state, {"type": "input_audio_buffer.commit"})
        backend.push(_call_event("call_a", "resp_A"))
        await _settle()
    finally:
        pump.cancel()
        await asyncio.gather(pump, return_exceptions=True)
    assert seen == ["frame-a"]


@pytest.mark.asyncio
async def test_response_done_drops_the_bound_frame() -> None:
    backend = _QueueBackend()
    state = _proxy_state()
    pump = asyncio.create_task(server._pump_backend_to_client(_NullClient(), backend, _Tools(), state))
    try:
        server._note_client_event(state, {"type": "input_audio_buffer.append", "video_frames": ["frame-a"]})
        server._note_client_event(state, {"type": "input_audio_buffer.commit"})
        backend.push({"type": "response.created", "response_id": "resp_A"})
        await _settle()
        assert state["frames_by_response"]["resp_A"] == "frame-a"
        backend.push({"type": "response.done", "response_id": "resp_A"})
        await _settle()
    finally:
        pump.cancel()
        await asyncio.gather(pump, return_exceptions=True)
    assert "resp_A" not in state["frames_by_response"]


def test_tool_followup_state_is_omitted_without_tools() -> None:
    assert server._tool_followup_state(None) is None
    state = server._tool_followup_state(_Tools())
    assert state is not None
    assert state["client_commit_ack_ids"] == []
    assert state["admitted_frames"] == []


@pytest.mark.asyncio
async def test_server_commit_binds_speech_frame_not_the_observation() -> None:
    seen: list[str] = []

    class _FrameTools(_Tools):
        uses_latest_frame = True

        async def run(self, name: str, arguments: str, frame_b64: str = "") -> str:
            seen.append(frame_b64)
            return await super().run(name, arguments)

    backend = _QueueBackend()
    state = _proxy_state()
    pump = asyncio.create_task(server._pump_backend_to_client(_NullClient(), backend, _FrameTools(), state))
    try:
        server._note_client_event(state, {"type": "input_audio_buffer.append", "video_frames": ["frame-a"]})
        server._note_client_event(state, {"type": "input_audio_buffer.commit"})
        backend.push({"type": "response.created", "response_id": "resp_obs"})
        await _settle()
        server._note_client_event(state, {"type": "input_audio_buffer.append", "video_frames": ["frame-b"]})
        backend.push({"type": "input_audio_buffer.committed"})
        backend.push({"type": "response.created", "response_id": "resp_speech"})
        backend.push(_call_event("call_b", "resp_speech"))
        await _settle()
    finally:
        pump.cancel()
        await asyncio.gather(pump, return_exceptions=True)
    assert seen == ["frame-b"]
    assert state["frames_by_response"]["resp_obs"] == "frame-a"
    assert state["frames_by_response"]["resp_speech"] == "frame-b"


@pytest.mark.asyncio
async def test_client_commit_ack_keeps_the_committed_frame_when_a_newer_append_arrives() -> None:
    seen: list[str] = []

    class _FrameTools(_Tools):
        uses_latest_frame = True

        async def run(self, name: str, arguments: str, frame_b64: str = "") -> str:
            seen.append(frame_b64)
            return await super().run(name, arguments)

    backend = _QueueBackend()
    state = _proxy_state()
    pump = asyncio.create_task(server._pump_backend_to_client(_NullClient(), backend, _FrameTools(), state))
    try:
        server._note_client_event(state, {"type": "input_audio_buffer.append", "video_frames": ["frame-a"]})
        server._note_client_event(state, {"type": "input_audio_buffer.commit", "event_id": "web-commit-a"})
        server._note_client_event(state, {"type": "input_audio_buffer.append", "video_frames": ["frame-b"]})
        backend.push(
            {
                "type": "input_audio_buffer.committed",
                "event": {"realtime_event_id": "web-commit-a"},
            }
        )
        backend.push({"type": "response.created", "response_id": "resp_obs"})
        backend.push(_call_event("call_a", "resp_obs"))
        await _settle()
    finally:
        pump.cancel()
        await asyncio.gather(pump, return_exceptions=True)
    assert seen == ["frame-a"]
    assert state["frames_by_response"]["resp_obs"] == "frame-a"


@pytest.mark.asyncio
async def test_two_client_commits_keep_their_own_frames_until_the_first_ack() -> None:
    seen: list[str] = []

    class _FrameTools(_Tools):
        uses_latest_frame = True

        async def run(self, name: str, arguments: str, frame_b64: str = "") -> str:
            seen.append(frame_b64)
            return await super().run(name, arguments)

    backend = _QueueBackend()
    state = _proxy_state()
    pump = asyncio.create_task(server._pump_backend_to_client(_NullClient(), backend, _FrameTools(), state))
    try:
        server._note_client_event(state, {"type": "input_audio_buffer.append", "video_frames": ["frame-a"]})
        server._note_client_event(state, {"type": "input_audio_buffer.commit", "event_id": "web-commit-1"})
        server._note_client_event(state, {"type": "input_audio_buffer.append", "video_frames": ["frame-b"]})
        server._note_client_event(state, {"type": "input_audio_buffer.commit", "event_id": "web-commit-2"})
        backend.push(
            {
                "type": "input_audio_buffer.committed",
                "event": {"realtime_event_id": "web-commit-1"},
            }
        )
        backend.push({"type": "response.created", "response_id": "resp_a"})
        backend.push(_call_event("call_a", "resp_a"))
        await _settle()
        backend.push(
            {
                "type": "input_audio_buffer.committed",
                "event": {"realtime_event_id": "web-commit-2"},
            }
        )
        backend.push({"type": "response.created", "response_id": "resp_b"})
        backend.push(_call_event("call_b", "resp_b"))
        await _settle()
    finally:
        pump.cancel()
        await asyncio.gather(pump, return_exceptions=True)
    assert seen == ["frame-a", "frame-b"]
    assert state["frames_by_response"]["resp_a"] == "frame-a"
    assert state["frames_by_response"]["resp_b"] == "frame-b"


@pytest.mark.asyncio
async def test_rejected_empty_commit_does_not_steal_the_next_camera_frame() -> None:
    seen: list[str] = []

    class _FrameTools(_Tools):
        uses_latest_frame = True

        async def run(self, name: str, arguments: str, frame_b64: str = "") -> str:
            seen.append(frame_b64)
            return await super().run(name, arguments)

    backend = _QueueBackend()
    state = _proxy_state()
    pump = asyncio.create_task(server._pump_backend_to_client(_NullClient(), backend, _FrameTools(), state))
    try:
        server._note_client_event(state, {"type": "input_audio_buffer.commit"})
        backend.push(
            {
                "type": "error",
                "error": {
                    "type": "invalid_request_error",
                    "code": "input_audio_buffer_empty",
                    "message": "input_audio_buffer.commit requires a non-empty input audio buffer",
                },
            }
        )
        await _settle()
        server._note_client_event(state, {"type": "input_audio_buffer.append", "video_frames": ["frame-a"]})
        server._note_client_event(state, {"type": "input_audio_buffer.commit", "event_id": "web-commit-a"})
        backend.push(
            {
                "type": "input_audio_buffer.committed",
                "event": {"realtime_event_id": "web-commit-a"},
            }
        )
        backend.push({"type": "response.created", "response_id": "resp_ok"})
        backend.push(_call_event("call_ok", "resp_ok"))
        await _settle()
    finally:
        pump.cancel()
        await asyncio.gather(pump, return_exceptions=True)
    assert seen == ["frame-a"]
    assert state["frames_by_response"]["resp_ok"] == "frame-a"


@pytest.mark.asyncio
async def test_aborted_client_commit_does_not_steal_the_next_vad_speech_frame() -> None:
    seen: list[str] = []

    class _FrameTools(_Tools):
        uses_latest_frame = True

        async def run(self, name: str, arguments: str, frame_b64: str = "") -> str:
            seen.append(frame_b64)
            return await super().run(name, arguments)

    backend = _QueueBackend()
    state = _proxy_state()
    pump = asyncio.create_task(server._pump_backend_to_client(_NullClient(), backend, _FrameTools(), state))
    try:
        server._note_client_event(state, {"type": "input_audio_buffer.append", "video_frames": ["frame-a"]})
        server._note_client_event(state, {"type": "input_audio_buffer.commit"})
        backend.push(
            {
                "type": "error",
                "error": {
                    "type": "server_error",
                    "code": "commit_aborted",
                    "message": "the commit was not applied because the preceding append failed",
                },
            }
        )
        await _settle()
        server._note_client_event(state, {"type": "input_audio_buffer.append", "video_frames": ["frame-b"]})
        backend.push({"type": "input_audio_buffer.committed"})
        backend.push({"type": "response.created", "response_id": "resp_speech"})
        backend.push(_call_event("call_speech", "resp_speech"))
        await _settle()
    finally:
        pump.cancel()
        await asyncio.gather(pump, return_exceptions=True)
    assert seen == ["frame-b"]
    assert state["frames_by_response"]["resp_speech"] == "frame-b"
    assert state["client_commit_ack_ids"] == []


@pytest.mark.asyncio
async def test_unrelated_commit_aborted_does_not_retire_a_pending_client_commit() -> None:
    seen: list[str] = []

    class _FrameTools(_Tools):
        uses_latest_frame = True

        async def run(self, name: str, arguments: str, frame_b64: str = "") -> str:
            seen.append(frame_b64)
            return await super().run(name, arguments)

    backend = _QueueBackend()
    state = _proxy_state()
    pump = asyncio.create_task(server._pump_backend_to_client(_NullClient(), backend, _FrameTools(), state))
    try:
        server._note_client_event(state, {"type": "input_audio_buffer.append", "video_frames": ["frame-a"]})
        server._note_client_event(state, {"type": "input_audio_buffer.commit", "event_id": "web-commit-1"})
        backend.push(
            {
                "type": "error",
                "event_id": "evt_server",
                "error": {
                    "type": "server_error",
                    "code": "commit_aborted",
                    "message": "the function_call_output could not be prepared",
                    "event_id": "tool-output-1",
                },
            }
        )
        await _settle()
        backend.push(
            {
                "type": "input_audio_buffer.committed",
                "event": {"realtime_event_id": "web-commit-1"},
            }
        )
        backend.push({"type": "response.created", "response_id": "resp_obs"})
        backend.push(_call_event("call_obs", "resp_obs"))
        await _settle()
    finally:
        pump.cancel()
        await asyncio.gather(pump, return_exceptions=True)
    assert seen == ["frame-a"]
    assert state["frames_by_response"]["resp_obs"] == "frame-a"


@pytest.mark.asyncio
async def test_refused_append_leaves_an_earlier_vad_frame_for_its_ack() -> None:
    seen: list[str] = []

    class _FrameTools(_Tools):
        uses_latest_frame = True

        async def run(self, name: str, arguments: str, frame_b64: str = "") -> str:
            seen.append(frame_b64)
            return await super().run(name, arguments)

    backend = _QueueBackend()
    state = _proxy_state()
    pump = asyncio.create_task(server._pump_backend_to_client(_NullClient(), backend, _FrameTools(), state))
    try:
        _note_speech_appends(state, [("append-a", "frame-a"), ("append-b", "frame-b")])
        backend.push(
            {
                "type": "error",
                "error": {
                    "type": "rate_limit_error",
                    "code": "input_backpressure",
                    "message": "Duplex session has too many pending input bytes",
                    "event_id": "append-b",
                },
            }
        )
        await _settle()
        assert state["speech_input_frames"] == {"append-a": "frame-a"}
        backend.push({"type": "input_audio_buffer.committed", "event": {"input_event_id": "append-a"}})
        backend.push({"type": "response.created", "response_id": "resp_a"})
        backend.push(_call_event("call_a", "resp_a"))
        await _settle()
    finally:
        pump.cancel()
        await asyncio.gather(pump, return_exceptions=True)
    assert seen == ["frame-a"]
    assert state["frames_by_response"]["resp_a"] == "frame-a"
    assert state["speech_input_frames"] == {}


class _FeedClient:
    def __init__(self, events: list[dict]) -> None:
        self._messages = [{"type": "websocket.receive", "text": json.dumps(event)} for event in events]
        self._index = 0

    async def receive(self) -> dict:
        if self._index >= len(self._messages):
            return {"type": "websocket.disconnect"}
        message = self._messages[self._index]
        self._index += 1
        return message


class _SinkBackend:
    def __init__(self) -> None:
        self.sent: list[str] = []

    async def send(self, message: str) -> None:
        self.sent.append(message)

    async def close(self) -> None:
        return


@pytest.mark.asyncio
async def test_disabled_tools_do_not_queue_repeated_camera_commits() -> None:
    events: list[dict] = []
    for index in range(5):
        events.append({"type": "input_audio_buffer.append", "video_frames": [f"jpeg-{index}"]})
        events.append({"type": "input_audio_buffer.commit", "event_id": f"c{index}"})
    backend = _SinkBackend()
    await server._pump_client_to_backend(_FeedClient(events), backend, None, None)
    commits = [json.loads(message) for message in backend.sent if "commit" in message]
    assert len(commits) == 5
    backend_events = _QueueBackend()
    pump = asyncio.create_task(server._pump_backend_to_client(_NullClient(), backend_events, None, None))
    try:
        for index in range(8):
            backend_events.push({"type": "input_audio_buffer.committed", "item_id": f"item-{index}"})
            backend_events.push({"type": "response.created", "response_id": f"resp-{index}"})
        await _settle()
    finally:
        pump.cancel()
        await asyncio.gather(pump, return_exceptions=True)


@pytest.mark.asyncio
async def test_no_response_commit_does_not_bind_its_frame_to_the_next_turn() -> None:
    seen: list[str] = []

    class _FrameTools(_Tools):
        uses_latest_frame = True

        async def run(self, name: str, arguments: str, frame_b64: str = "") -> str:
            seen.append(frame_b64)
            return await super().run(name, arguments)

    backend = _QueueBackend()
    state = _proxy_state()
    pump = asyncio.create_task(server._pump_backend_to_client(_NullClient(), backend, _FrameTools(), state))
    try:
        server._note_client_event(state, {"type": "input_audio_buffer.append", "video_frames": ["frame-a"]})
        server._note_client_event(state, {"type": "input_audio_buffer.commit", "event_id": "web-commit-a"})
        backend.push(
            {
                "type": "input_audio_buffer.committed",
                "event": {
                    "type": "input.committed",
                    "no_response": True,
                    "realtime_event_id": "web-commit-a",
                },
            }
        )
        await _settle()
        server._note_client_event(state, {"type": "input_audio_buffer.append", "video_frames": ["frame-b"]})
        backend.push({"type": "input_audio_buffer.committed"})
        backend.push({"type": "response.created", "response_id": "resp_speech"})
        backend.push(_call_event("call_b", "resp_speech"))
        await _settle()
    finally:
        pump.cancel()
        await asyncio.gather(pump, return_exceptions=True)
    assert seen == ["frame-b"]
    assert state["frames_by_response"]["resp_speech"] == "frame-b"
    assert state["admitted_frames"] == []
    assert state["client_commit_ack_ids"] == []


@pytest.mark.asyncio
async def test_overlap_ack_does_not_steal_a_pending_observation_frame() -> None:
    seen: list[str] = []

    class _FrameTools(_Tools):
        uses_latest_frame = True

        async def run(self, name: str, arguments: str, frame_b64: str = "") -> str:
            seen.append(frame_b64)
            return await super().run(name, arguments)

    backend = _QueueBackend()
    state = _proxy_state()
    pump = asyncio.create_task(server._pump_backend_to_client(_NullClient(), backend, _FrameTools(), state))
    try:
        server._note_client_event(state, {"type": "input_audio_buffer.append", "video_frames": ["frame-a"]})
        server._note_client_event(state, {"type": "input_audio_buffer.commit", "event_id": "web-commit-a"})
        backend.push(
            {
                "type": "input_audio_buffer.committed",
                "event": {"no_response": True, "overlap_ack": True, "empty": True},
            }
        )
        await _settle()
        backend.push(
            {
                "type": "input_audio_buffer.committed",
                "event": {"realtime_event_id": "web-commit-a"},
            }
        )
        backend.push({"type": "response.created", "response_id": "resp_obs"})
        backend.push(_call_event("call_a", "resp_obs"))
        await _settle()
    finally:
        pump.cancel()
        await asyncio.gather(pump, return_exceptions=True)
    assert seen == ["frame-a"]
    assert state["frames_by_response"]["resp_obs"] == "frame-a"


@pytest.mark.asyncio
async def test_vad_committed_does_not_steal_a_queued_observation_frame() -> None:
    seen: list[str] = []

    class _FrameTools(_Tools):
        uses_latest_frame = True

        async def run(self, name: str, arguments: str, frame_b64: str = "") -> str:
            seen.append(frame_b64)
            return await super().run(name, arguments)

    backend = _QueueBackend()
    state = _proxy_state()
    pump = asyncio.create_task(server._pump_backend_to_client(_NullClient(), backend, _FrameTools(), state))
    try:
        server._note_client_event(state, {"type": "input_audio_buffer.append", "video_frames": ["frame-a"]})
        server._note_client_event(state, {"type": "input_audio_buffer.commit", "event_id": "web-commit-a"})
        server._note_client_event(state, {"type": "input_audio_buffer.append", "video_frames": ["frame-b"]})
        backend.push({"type": "input_audio_buffer.committed"})
        backend.push({"type": "response.created", "response_id": "resp_vad"})
        backend.push(_call_event("call_vad", "resp_vad"))
        await _settle()
        backend.push(
            {
                "type": "input_audio_buffer.committed",
                "event": {"realtime_event_id": "web-commit-a"},
            }
        )
        backend.push({"type": "response.created", "response_id": "resp_obs"})
        backend.push(_call_event("call_obs", "resp_obs"))
        await _settle()
    finally:
        pump.cancel()
        await asyncio.gather(pump, return_exceptions=True)
    assert seen == ["frame-b", "frame-a"]
    assert state["frames_by_response"]["resp_vad"] == "frame-b"
    assert state["frames_by_response"]["resp_obs"] == "frame-a"
    assert state["client_commit_ack_ids"] == []


@pytest.mark.asyncio
async def test_vad_ack_keeps_the_speech_frame_when_an_observation_queues_first() -> None:
    seen: list[str] = []

    class _FrameTools(_Tools):
        uses_latest_frame = True

        async def run(self, name: str, arguments: str, frame_b64: str = "") -> str:
            seen.append(frame_b64)
            return await super().run(name, arguments)

    backend = _QueueBackend()
    state = _proxy_state()
    pump = asyncio.create_task(server._pump_backend_to_client(_NullClient(), backend, _FrameTools(), state))
    try:
        server._note_client_event(state, {"type": "input_audio_buffer.append", "video_frames": ["frame-a"]})
        server._note_client_event(
            state,
            {"type": "input_audio_buffer.append", "video_frames": ["frame-b"], "is_speech": False},
        )
        server._note_client_event(state, {"type": "input_audio_buffer.commit", "event_id": "web-commit-b"})
        backend.push({"type": "input_audio_buffer.committed"})
        backend.push({"type": "response.created", "response_id": "resp_vad"})
        backend.push(_call_event("call_vad", "resp_vad"))
        await _settle()
        backend.push(
            {
                "type": "input_audio_buffer.committed",
                "event": {"realtime_event_id": "web-commit-b"},
            }
        )
        backend.push({"type": "response.created", "response_id": "resp_obs"})
        backend.push(_call_event("call_obs", "resp_obs"))
        await _settle()
    finally:
        pump.cancel()
        await asyncio.gather(pump, return_exceptions=True)
    assert seen == ["frame-a", "frame-b"]
    assert state["frames_by_response"]["resp_vad"] == "frame-a"
    assert state["frames_by_response"]["resp_obs"] == "frame-b"
    assert state["client_commit_ack_ids"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("no_response", [False, True])
async def test_tagged_vision_follow_commit_binds_only_the_admitted_frame(no_response: bool) -> None:
    seen: list[str] = []

    class _FrameTools(_Tools):
        uses_latest_frame = True

        async def run(self, name: str, arguments: str, frame_b64: str = "") -> str:
            seen.append(frame_b64)
            return await super().run(name, arguments)

    backend = _QueueBackend()
    state = _proxy_state()
    pump = asyncio.create_task(server._pump_backend_to_client(_NullClient(), backend, _FrameTools(), state))
    try:
        _note_speech_appends(state, [("speech", "speech-frame")])
        server._note_client_event(
            state,
            {
                "type": "input_audio_buffer.append",
                "video_frames": ["frame-obs"],
                "is_speech": False,
            },
        )
        server._note_client_event(
            state,
            {
                "type": "input_audio_buffer.commit",
                "event_id": "web-commit-obs",
                "is_speech": False,
            },
        )
        ack: dict[str, object] = {"realtime_event_id": "web-commit-obs"}
        if no_response:
            ack["no_response"] = True
        else:
            ack["input_event_id"] = "speech"
        backend.push({"type": "input_audio_buffer.committed", "event": ack})
        await _settle()
        assert state["speech_input_frames"] == {"speech": "speech-frame"}
        if no_response:
            backend.push({"type": "input_audio_buffer.committed", "event": {"input_event_id": "speech"}})
        backend.push({"type": "response.created", "response_id": "resp"})
        backend.push(_call_event("call", "resp"))
        await _settle()
    finally:
        pump.cancel()
        await asyncio.gather(pump, return_exceptions=True)
    expected = "speech-frame" if no_response else "frame-obs"
    assert seen == [expected]
    assert state["frames_by_response"]["resp"] == expected
    assert state["client_commit_ack_ids"] == []


@pytest.mark.asyncio
async def test_post_commit_mic_append_does_not_replace_the_committed_vad_frame() -> None:
    seen: list[str] = []

    class _FrameTools(_Tools):
        uses_latest_frame = True

        async def run(self, name: str, arguments: str, frame_b64: str = "") -> str:
            seen.append(frame_b64)
            return await super().run(name, arguments)

    backend = _QueueBackend()
    state = _proxy_state()
    pump = asyncio.create_task(server._pump_backend_to_client(_NullClient(), backend, _FrameTools(), state))
    try:
        server._note_client_event(
            state,
            {
                "type": "input_audio_buffer.append",
                "event_id": "append-a",
                "video_frames": ["frame-a"],
            },
        )
        backend.push(
            {
                "type": "input_audio_buffer.committed",
                "event": {"input_event_id": "append-a"},
            }
        )
        server._note_client_event(
            state,
            {
                "type": "input_audio_buffer.append",
                "event_id": "append-c",
                "video_frames": ["frame-c"],
            },
        )
        backend.push({"type": "response.created", "response_id": "resp_a"})
        backend.push(_call_event("call_a", "resp_a"))
        await _settle()
    finally:
        pump.cancel()
        await asyncio.gather(pump, return_exceptions=True)
    assert seen == ["frame-a"]
    assert state["frames_by_response"]["resp_a"] == "frame-a"
    assert state["speech_turn_frame"] == "frame-c"
    assert state["speech_input_frames"] == {"append-c": "frame-c"}


@pytest.mark.asyncio
async def test_vad_commit_drains_prior_speech_jpegs_and_keeps_the_next_turn() -> None:
    seen: list[str] = []

    class _FrameTools(_Tools):
        uses_latest_frame = True

        async def run(self, name: str, arguments: str, frame_b64: str = "") -> str:
            seen.append(frame_b64)
            return await super().run(name, arguments)

    backend = _QueueBackend()
    state = _proxy_state()
    pump = asyncio.create_task(server._pump_backend_to_client(_NullClient(), backend, _FrameTools(), state))
    try:
        _note_speech_appends(state, [("a1", "frame-a1"), ("a2", "frame-a2"), ("a3", "frame-a3")])
        backend.push({"type": "input_audio_buffer.committed", "event": {"input_event_id": "a3"}})
        _note_speech_appends(state, [("b1", "frame-b1"), ("b2", "frame-b2")])
        backend.push({"type": "response.created", "response_id": "resp_a"})
        backend.push(_call_event("call_a", "resp_a"))
        await _settle()
        assert state["speech_input_frames"] == {"b1": "frame-b1", "b2": "frame-b2"}
        backend.push({"type": "input_audio_buffer.committed", "event": {"input_event_id": "b2"}})
        backend.push({"type": "response.created", "response_id": "resp_b"})
        backend.push(_call_event("call_b", "resp_b"))
        await _settle()
    finally:
        pump.cancel()
        await asyncio.gather(pump, return_exceptions=True)
    assert seen == ["frame-a3", "frame-b2"]
    assert state["speech_input_frames"] == {}


@pytest.mark.asyncio
async def test_audio_clear_and_rejected_append_drain_completed_speech_jpegs() -> None:
    backend = _QueueBackend()
    state = _proxy_state()
    pump = asyncio.create_task(server._pump_backend_to_client(_NullClient(), backend, _Tools(), state))
    try:
        _note_speech_appends(state, [("c1", "frame-c1"), ("c2", "frame-c2")])
        backend.push({"type": "input_audio_buffer.cleared"})
        await _settle()
        assert state["speech_input_frames"] == {}
        assert state["speech_turn_frame"] == ""
        _note_speech_appends(state, [("d1", "frame-d1"), ("d2", "frame-d2"), ("d3", "frame-d3")])
        backend.push(
            {
                "type": "error",
                "error": {
                    "type": "server_error",
                    "code": "commit_aborted",
                    "message": "the commit was not applied because the preceding append failed",
                    "event_id": "d2",
                },
            }
        )
        await _settle()
    finally:
        pump.cancel()
        await asyncio.gather(pump, return_exceptions=True)
    assert state["speech_input_frames"] == {"d3": "frame-d3"}


@pytest.mark.asyncio
async def test_no_response_vad_commit_drains_completed_speech_jpegs() -> None:
    backend = _QueueBackend()
    state = _proxy_state()
    pump = asyncio.create_task(server._pump_backend_to_client(_NullClient(), backend, _Tools(), state))
    try:
        _note_speech_appends(state, [("e1", "frame-e1"), ("e2", "frame-e2"), ("e3", "frame-e3")])
        backend.push(
            {
                "type": "input_audio_buffer.committed",
                "event": {"no_response": True, "input_event_id": "e2"},
            }
        )
        await _settle()
    finally:
        pump.cancel()
        await asyncio.gather(pump, return_exceptions=True)
    assert state["speech_input_frames"] == {"e3": "frame-e3"}
    assert state["admitted_frames"] == []
    assert state["speech_turn_frame"] == "frame-e3"


def test_tagged_ptt_commit_ending_with_audio_only_keeps_the_last_jpeg() -> None:
    state = _proxy_state()
    _note_speech_appends(state, [("a1", "frame-a1")])
    server._note_client_event(state, {"type": "input_audio_buffer.append", "event_id": "a2", "audio": "pcm"})
    server._note_client_event(state, {"type": "input_audio_buffer.commit", "event_id": "commit-a"})
    _note_speech_appends(state, [("b1", "frame-b1")])
    server._admit_server_commit(state, {"event": {"realtime_event_id": "commit-a", "input_event_id": "a2"}})
    assert state["admitted_frames"] == ["frame-a1"]
    assert state["speech_input_frames"] == {"b1": "frame-b1"}


@pytest.mark.asyncio
@pytest.mark.parametrize("reject_last", [False, True])
async def test_tagged_ptt_commit_drains_speech_jpegs_and_keeps_the_next_turn(reject_last: bool) -> None:
    seen: list[str] = []

    class _FrameTools(_Tools):
        uses_latest_frame = True

        async def run(self, name: str, arguments: str, frame_b64: str = "") -> str:
            seen.append(frame_b64)
            return await super().run(name, arguments)

    backend = _QueueBackend()
    state = _proxy_state()
    pump = asyncio.create_task(server._pump_backend_to_client(_NullClient(), backend, _FrameTools(), state))
    try:
        _note_speech_appends(state, [("a1", "frame-a1"), ("a2", "frame-a2")])
        server._note_client_event(state, {"type": "input_audio_buffer.commit", "event_id": "web-commit-a"})
        _note_speech_appends(state, [("b1", "frame-b1"), ("b2", "frame-b2")])
        if reject_last:
            backend.push({"type": "error", "error": {"code": "input_backpressure", "event_id": "a2"}})
        accepted = "a1" if reject_last else "a2"
        backend.push(
            {
                "type": "input_audio_buffer.committed",
                "event": {"realtime_event_id": "web-commit-a", "input_event_id": accepted},
            }
        )
        backend.push({"type": "response.created", "response_id": "resp_a"})
        backend.push(_call_event("call_a", "resp_a"))
        await _settle()
        backend.push({"type": "response.done", "response_id": "resp_a"})
        await _settle()
        assert backend.types().count("response.create") == 1
        backend.push({"type": "response.created", "response_id": "resp_followup"})
        backend.push(_call_event("call_followup", "resp_followup"))
        await _settle()
        assert state["speech_input_frames"] == {"b1": "frame-b1", "b2": "frame-b2"}
        server._note_client_event(state, {"type": "input_audio_buffer.commit", "event_id": "web-commit-b"})
        backend.push(
            {
                "type": "input_audio_buffer.committed",
                "event": {"realtime_event_id": "web-commit-b"},
            }
        )
        backend.push({"type": "response.created", "response_id": "resp_b"})
        backend.push(_call_event("call_b", "resp_b"))
        await _settle()
    finally:
        pump.cancel()
        await asyncio.gather(pump, return_exceptions=True)
    assert seen == [f"frame-{accepted}", f"frame-{accepted}", "frame-b2"]
    assert not state["client_commit_ack_ids"]
    assert state["speech_input_frames"] == {}


@pytest.mark.asyncio
async def test_forwarded_clear_does_not_drop_appends_that_follow_it() -> None:
    seen: list[str] = []

    class _FrameTools(_Tools):
        uses_latest_frame = True

        async def run(self, name: str, arguments: str, frame_b64: str = "") -> str:
            seen.append(frame_b64)
            return await super().run(name, arguments)

    backend = _QueueBackend()
    state = _proxy_state()
    pump = asyncio.create_task(server._pump_backend_to_client(_NullClient(), backend, _FrameTools(), state))
    try:
        _note_speech_appends(state, [("a1", "frame-a1"), ("a2", "frame-a2")])
        server._note_client_event(state, {"type": "input_audio_buffer.clear"})
        _note_speech_appends(state, [("b1", "frame-b1"), ("b2", "frame-b2")])
        backend.push({"type": "input_audio_buffer.cleared"})
        await _settle()
        assert state["speech_input_frames"] == {"b1": "frame-b1", "b2": "frame-b2"}
        assert state["speech_turn_frame"] == "frame-b2"
        backend.push({"type": "input_audio_buffer.committed", "event": {"input_event_id": "b2"}})
        backend.push({"type": "response.created", "response_id": "resp_b"})
        backend.push(_call_event("call_b", "resp_b"))
        await _settle()
    finally:
        pump.cancel()
        await asyncio.gather(pump, return_exceptions=True)
    assert seen == ["frame-b2"]
    assert state["speech_input_frames"] == {}


@pytest.mark.asyncio
async def test_silence_listen_bounds_idle_jpegs_and_keeps_the_next_speech_frame() -> None:
    seen: list[str] = []

    class _FrameTools(_Tools):
        uses_latest_frame = True

        async def run(self, name: str, arguments: str, frame_b64: str = "") -> str:
            seen.append(frame_b64)
            return await super().run(name, arguments)

    backend = _QueueBackend()
    state = _proxy_state()
    pump = asyncio.create_task(server._pump_backend_to_client(_NullClient(), backend, _FrameTools(), state))
    try:
        for index in range(6):
            event_id = f"s{index}"
            _note_speech_appends(state, [(event_id, f"silent-{index}")])
            backend.push(
                {
                    "type": "response.listen",
                    "reason": "silence_or_noise",
                    "input_event_id": event_id,
                }
            )
            await _settle()
            server._note_client_event(
                state,
                {
                    "type": "input_audio_buffer.append",
                    "event_id": f"obs-{index}",
                    "video_frames": [f"obs-{index}"],
                    "is_speech": False,
                },
            )
            assert f"obs-{index}" not in state["speech_input_frames"]
            server._note_client_event(
                state,
                {
                    "type": "input_audio_buffer.commit",
                    "event_id": f"web-commit-obs-{index}",
                    "is_speech": False,
                },
            )
            backend.push(
                {
                    "type": "input_audio_buffer.committed",
                    "event": {"realtime_event_id": f"web-commit-obs-{index}"},
                }
            )
            # Finish the observation turn so its admitted JPEG cannot occupy
            # the later spoken tool call.
            backend.push({"type": "response.created", "response_id": f"resp-obs-{index}"})
            backend.push({"type": "response.done", "response_id": f"resp-obs-{index}"})
            await _settle()
            assert len(state["speech_input_frames"]) <= 1
        _note_speech_appends(state, [("late", "frame-late")])
        backend.push(
            {
                "type": "response.listen",
                "response": {
                    "metadata": {"reason": "silence_or_noise", "input_event_id": "s5"},
                },
            }
        )
        await _settle()
        assert state["speech_input_frames"] == {"late": "frame-late"}
        _note_speech_appends(state, [("speech", "frame-speech")])
        backend.push({"type": "input_audio_buffer.committed", "event": {"input_event_id": "speech"}})
        backend.push({"type": "response.created", "response_id": "resp_speech"})
        backend.push(_call_event("call_speech", "resp_speech"))
        await _settle()
    finally:
        pump.cancel()
        await asyncio.gather(pump, return_exceptions=True)
    assert seen == ["frame-speech"]
    assert state["speech_input_frames"] == {}


@pytest.mark.asyncio
async def test_silence_listen_does_not_drop_in_flight_vad_speech_frames() -> None:
    seen: list[str] = []

    class _FrameTools(_Tools):
        uses_latest_frame = True

        async def run(self, name: str, arguments: str, frame_b64: str = "") -> str:
            seen.append(frame_b64)
            return await super().run(name, arguments)

    backend = _QueueBackend()
    state = _proxy_state()
    pump = asyncio.create_task(server._pump_backend_to_client(_NullClient(), backend, _FrameTools(), state))
    try:
        _note_speech_appends(state, [("s1", "frame-s1"), ("s2", "frame-s2"), ("sil", "frame-sil")])
        backend.push(
            {
                "type": "response.listen",
                "reason": "silence_or_noise",
                "input_event_id": "sil",
            }
        )
        await _settle()
        assert state["speech_input_frames"] == {"s1": "frame-s1", "s2": "frame-s2"}
        backend.push({"type": "input_audio_buffer.committed", "event": {"input_event_id": "s2"}})
        backend.push({"type": "response.created", "response_id": "resp_s"})
        backend.push(_call_event("call_s", "resp_s"))
        await _settle()
    finally:
        pump.cancel()
        await asyncio.gather(pump, return_exceptions=True)
    assert seen == ["frame-s2"]
    assert state["speech_input_frames"] == {}


@pytest.mark.asyncio
async def test_overlap_drop_bounds_playback_jpegs_and_keeps_in_flight_speech() -> None:
    seen: list[str] = []

    class _FrameTools(_Tools):
        uses_latest_frame = True

        async def run(self, name: str, arguments: str, frame_b64: str = "") -> str:
            seen.append(frame_b64)
            return await super().run(name, arguments)

    backend = _QueueBackend()
    state = _proxy_state()
    pump = asyncio.create_task(server._pump_backend_to_client(_NullClient(), backend, _FrameTools(), state))
    try:
        _note_speech_appends(state, [("s1", "frame-s1"), ("s2", "frame-s2")])
        for index in range(6):
            event_id = f"sil-{index}"
            _note_speech_appends(state, [(event_id, f"silent-{index}")])
            backend.push(
                {
                    "type": "overlap.decision",
                    "action": "drop",
                    "reason": "silence_or_noise",
                    "metadata": {
                        "action": "drop",
                        "reason": "silence_or_noise",
                        "input_event_id": event_id,
                    },
                }
            )
            await _settle()
            assert state["speech_input_frames"]["s1"] == "frame-s1"
            assert state["speech_input_frames"]["s2"] == "frame-s2"
            assert event_id not in state["speech_input_frames"]
        assert state["speech_input_frames"] == {"s1": "frame-s1", "s2": "frame-s2"}
        backend.push({"type": "input_audio_buffer.committed", "event": {"input_event_id": "s2"}})
        backend.push({"type": "response.created", "response_id": "resp_s"})
        backend.push(_call_event("call_s", "resp_s"))
        await _settle()
    finally:
        pump.cancel()
        await asyncio.gather(pump, return_exceptions=True)
    assert seen == ["frame-s2"]
    assert state["speech_input_frames"] == {}
