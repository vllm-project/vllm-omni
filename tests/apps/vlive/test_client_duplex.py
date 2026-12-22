# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exercise the upstream Duplex client over an in-memory, text-only socket."""

import asyncio
import base64
import json
import sys
from types import SimpleNamespace

import pytest

if sys.version_info < (3, 11):
    pytest.skip("The Mac client requires Python 3.11 or later", allow_module_level=True)

pytest.importorskip("pybase64")
pytest.importorskip("websockets.asyncio.client")
pytest.importorskip("vllm_omni.clients.duplex")

from apps.vlive.client import transport
from apps.vlive.core.control import Frame

pytestmark = [pytest.mark.cpu, pytest.mark.core_model]


class Socket:
    def __init__(self):
        self.incoming: asyncio.Queue[str] = asyncio.Queue()
        self.commands = []

    async def send(self, raw):
        event = json.loads(raw)
        self.commands.append(event)
        if event["type"] in ("session.update", "session.resume"):
            resumed = event["type"] == "session.resume"
            caps = dict(
                context_resume=True,
                implementation_level="vlive_prefix",
                optional_input_modalities=["audio", "video"],
                supported_output_modalities=["text"],
                supports_independent_io_streams=True,
                tool_mode="declared",
                chunk_period_ms=400,
                function_call_output_continuation="automatic",
            )
            self.incoming.put_nowait(
                json.dumps(
                    dict(
                        type="session.resumed" if resumed else "session.created",
                        session=dict(id="session", capabilities=caps),
                        resume_token="second" if resumed else "first",
                        attachment_generation=2 if resumed else 1,
                    )
                )
            )
        elif event["type"] == "session.close":
            self.incoming.put_nowait(json.dumps(dict(type="session.closed", session_id="session")))

    async def recv(self):
        return await self.incoming.get()

    async def close(self):
        pass


def test_upstream_media_and_resume(monkeypatch):
    async def run():
        socket = Socket()

        async def connect(url):
            assert url.startswith("ws://127.0.0.1:18602/")
            return socket

        monkeypatch.setattr(transport, "local_socket", connect)
        endpoint = transport.Endpoint("gateway", 18602, True)
        records = SimpleNamespace(log=None, path=None)
        first = transport.LiveClient(endpoint, False, records, None)
        await first.__aenter__()
        assert "tools" not in socket.commands[0]["session"]
        assert endpoint.validate(first.session_info["capabilities"]) == 20
        with pytest.raises(ValueError):
            await first.append_audio(bytes(640), extra_fields={"audio_end_ms": 999})
        await first.audio_packet(20, bytes(640), Frame("v7", 0, b"image", (), dict(controls=[])))
        sent = socket.commands[-1]
        assert sent["event_id"] == "a20" and sent["frame_id"] == "v7"
        assert base64.b64decode(sent["audio"]) == bytes(640) and sent["duration_ms"] == 20
        assert sent["desktop_state"] == {"controls": []}
        assert sent["audio_end_ms"] == 20
        await first.audio_packet(21, bytes(640), None)
        assert "frame_id" not in socket.commands[-1] and "desktop_state" not in socket.commands[-1]
        await first.send_function_call_output("call", "posted")
        assert socket.commands[-1]["item"] == dict(type="function_call_output", call_id="call", output="posted")
        first.ticket.audio, first.ticket.video = 21, 7
        await first.detach()
        second = transport.LiveClient(endpoint, False, records, first.ticket)
        await second.__aenter__()
        assert second.ticket == transport.Ticket("session", "second", 2, 21, 7)
        assert socket.commands[-1]["last_received_server_event_seq"] == 0
        await second.shutdown()
        assert second.confirmed_closed

    asyncio.run(asyncio.wait_for(run(), 5))


def test_gateway_cannot_masquerade_as_native():
    endpoint = transport.Endpoint("native", 18391, False)
    options = transport.Options(endpoint, True, None).to_session_payload(model="")
    assert "click" in {f["name"] for f in options["tools"]}
    with pytest.raises(ValueError):
        endpoint.validate({"implementation_level": "vlive_prefix"})


def test_turn_failure_keeps_socket_but_revokes_authority(monkeypatch):
    from apps.vlive.client import session

    async def run():
        monkeypatch.setattr(session, "trace", lambda *a, **k: None)
        client = session.Session(
            transport.Endpoint("gateway", 18602, True),
            True,
            SimpleNamespace(log=None, path=None),
            None,
            lambda text: None,
        )
        client.media = SimpleNamespace(force=False)
        client.gate.ready = True
        client.worker = asyncio.create_task(asyncio.sleep(10))
        await client.receive(dict(type="response.created", response_id="old"))
        await client.receive(dict(type="error", error=dict(code="input_unconfirmed")))
        await asyncio.sleep(0)
        assert client.worker.cancelled() and not client.drafts
        assert client.gate.active and not client.gate.ready
        await client.receive(dict(type="response.created", response_id="new"))
        assert "new" in client.drafts
        with pytest.raises(RuntimeError):
            await client.receive(dict(type="error", error=dict(code="bad_event")))

    asyncio.run(run())


def test_noise_is_logged_but_not_restored(tmp_path, monkeypatch):
    from apps.vlive.client import records, session

    monkeypatch.setattr(records, "LOGS", tmp_path)
    monkeypatch.setattr(records.Path, "home", lambda: tmp_path)
    store = records.Records(123, True, True)
    store.update(1, text="request")
    client = session.Session(transport.Endpoint("gateway", 18602, True), True, store, None, None)
    asyncio.run(
        client.receive(
            dict(
                type="conversation.item.input_audio_transcription.completed",
                voice_packet=2,
                transcript="ambient",
                input_kind="noise",
            )
        )
    )
    assert len(store.log.read_text().splitlines()) == 2
    assert "ambient" not in store.path.read_text()
    assert records.Records(123, True, True).history == [dict(text="request")]


def test_native_speak_counted_once(monkeypatch):
    from apps.vlive.client import session
    from apps.vlive.core.control import Pacer

    async def run():
        monkeypatch.setattr(session, "trace", lambda *a, **k: None)
        client = session.Session(transport.Endpoint("native", 18391, False), False, None, None, None)
        pacer = Pacer()
        pacer.submitted = 10
        client.media = SimpleNamespace(pacer=pacer)
        for rid, early in [("first", True), ("second", False)]:
            await client.receive(dict(type="response.created", response_id=rid, metadata=dict(model_speak=early)))
            for _ in range(2):
                await client.receive(dict(type="response.speak", response_id=rid, metadata=dict(model_speak=True)))
            await client.receive(dict(type="response.done", response=dict(id=rid, status="completed", output=[])))
            await client.receive(dict(type="response.speak", response_id=rid, metadata=dict(model_speak=True)))
        assert pacer.progress == 2
        await client.receive(dict(type="response.listen", metadata=dict(reason="model_listen")))
        assert pacer.progress == 3

    asyncio.run(run())


def test_verified_batch_defers_continuation_and_ignores_early_items(monkeypatch):
    from apps.vlive.client import session

    async def run():
        socket = Socket()

        async def connect(url):
            return socket

        monkeypatch.setattr(transport, "local_socket", connect)
        monkeypatch.setattr(session, "trace", lambda *a, **k: None)
        client = session.Session(transport.Endpoint("native", 18391, False), False, None, None, None)
        async with client.wire:
            client.wire.session_info["capabilities"]["function_call_output_continuation"] = "client_response_create"
            call = dict(type="function_call", name="key", call_id="a", arguments='{"key":"TAB"}', status="completed")
            await client.receive(dict(type="response.created", response_id="r"))
            await client.receive(dict(type="response.created", response_id="busy"))
            await client.receive(dict(type="response.output_item.done", response_id="r", item=call))
            await asyncio.sleep(0)
            assert len(socket.commands) == 1 and client.worker is None
            response = dict(id="r", status="completed", output=[call, dict(call, call_id="b")])
            await client.receive(dict(type="response.done", response=response))
            assert [event["item"]["call_id"] for event in socket.commands[1:]] == ["a", "b"]
            await client.receive(dict(type="duplex.function_call.settled", event=dict(call_id="a")))
            assert client.results.pending_continuations == {"b"}
            await client.receive(dict(type="response.done", response=dict(id="busy", status="completed", output=[])))
            await client.receive(dict(type="response.done", response=response))
            assert [event["type"] for event in socket.commands[3:]] == ["response.create"]

    asyncio.run(asyncio.wait_for(run(), 5))


def test_settlement_during_result_delivery():
    from vllm_omni.clients.duplex import wrap_event
    from vllm_omni.clients.tool_calls import DuplexToolRunner

    async def send(cid, output):
        runner.handle_event(wrap_event(dict(type="duplex.function_call.settled", event=dict(call_id=cid))))

    wire = SimpleNamespace(
        send_function_call_output=send,
        session_info=dict(capabilities=dict(function_call_output_continuation="client_response_create")),
    )
    runner = DuplexToolRunner(wire, {})
    asyncio.run(runner.queue_result("a", "result"))
    assert not runner.pending_continuations and not runner.undelivered_results


@pytest.mark.parametrize("token,generation", [("second", 1), ("first", 2)])
def test_resume_requires_new_token_and_generation(monkeypatch, token, generation):
    async def run():
        socket = Socket()

        async def connect(url):
            return socket

        monkeypatch.setattr(transport, "local_socket", connect)
        endpoint = transport.Endpoint("gateway", 18602, True)
        previous = transport.Ticket("session", token, generation)
        client = transport.LiveClient(endpoint, False, SimpleNamespace(log=None, path=None), previous)
        with pytest.raises(ValueError):
            await client.__aenter__()
        assert client.ticket is None
        assert [e["type"] for e in socket.commands] == ["session.resume"]

    asyncio.run(asyncio.wait_for(run(), 5))


@pytest.mark.parametrize("gateway", [True, False])
def test_endpoint_tool_isolation(monkeypatch, gateway):
    import sys

    monkeypatch.setitem(sys.modules, "apps.vlive.backends.single_model", None)
    endpoint = transport.Endpoint("test", 18602, gateway)
    records = SimpleNamespace(log=False, path=None)
    payload = transport.Options(endpoint, True, records).to_session_payload(model="")
    if gateway:
        assert payload["task_memory"] == []
        assert payload["input_audio_transcription"] == {"model": "vlive-solo"}
    else:
        assert "task_memory" not in payload
    names = {tool["name"] for tool in payload["tools"]}
    direct = ("click", '{"x":2,"y":3}')
    delegated = ("delegate", '{"query":"read the screen"}')
    allowed, forbidden = direct, delegated
    assert allowed[0] in names and forbidden[0] not in names
    assert endpoint.tools.decode(*allowed).name == allowed[0]
    with pytest.raises(ValueError):
        endpoint.tools.decode(*forbidden)


def test_native_observer_requires_live_kv_and_never_offers_control():
    caps = dict(
        implementation_level="model_native_duplex",
        optional_input_modalities=["audio", "video"],
        supported_output_modalities=["text"],
        supports_independent_io_streams=True,
        supports_model_native_turn_policy=True,
        requires_model_runner_kv=True,
        tool_mode="none",
        chunk_period_ms=1000,
    )
    stream = transport.Endpoint("stream", 18635, False, observe_only=True)
    assert stream.validate(caps, control=False) == 50
    assert "tools" not in transport.Options(stream, False, None).options
    for flag in ("requires_model_runner_kv", "supports_model_native_turn_policy", "supports_independent_io_streams"):
        with pytest.raises(ValueError):
            stream.validate({**caps, flag: False}, control=False)
    with pytest.raises(ValueError):
        transport.Options(stream, True, None)
    with pytest.raises(ValueError):
        stream.validate({**caps, "tool_mode": "declared"}, control=True)
    with pytest.raises(ValueError):
        transport.Endpoint("control", 18635, False).validate(caps, control=True)


def test_capture_cancellation_releases_stream():
    from apps.vlive.client.media import Media
    from apps.vlive.core.control import Gate

    async def run():
        entered = asyncio.Event()
        closed = asyncio.Event()

        class Screen:
            async def open(self):
                pass

            async def sample(self, gateway):
                entered.set()
                await asyncio.Future()

            async def close(self):
                closed.set()

        media = Media(
            SimpleNamespace(screen=Screen),
            SimpleNamespace(ticket=None),
            Gate(False),
            False,
            50,
            None,
        )
        task = asyncio.create_task(media.capture())
        await asyncio.wait_for(entered.wait(), 1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert closed.is_set()

    asyncio.run(run())


if sys.version_info >= (3, 11):
    from asyncio import TaskGroup
    from builtins import ExceptionGroup

    @pytest.mark.parametrize("blocked", [True, False])
    def test_open_app_receipt_and_count(monkeypatch, blocked):
        import time

        from apps.vlive.client import session
        from apps.vlive.core.device import UnavailableError

        async def run():
            socket = Socket()

            async def connect(url):
                return socket

            async def execute(action, target, gateway, valid):
                assert action.name == "open_app" and gateway and valid()
                if blocked:
                    raise UnavailableError("focus_changed", failure="blocked")
                return "app_frontmost"

            monkeypatch.setattr(transport, "local_socket", connect)
            records = SimpleNamespace(log=None, path=None, update=lambda *a, **kw: None)
            client = session.Session(
                transport.Endpoint("gateway", 18602, True), True, records, SimpleNamespace(execute=execute), None
            )
            client.media = SimpleNamespace(force=False)
            async with client.wire, TaskGroup() as group:
                client.group = group
                frame = Frame("v1", time.monotonic_ns(), b"frame", ())
                client.gate.ready = True
                client.gate.voice = 7
                client.gate.latest = frame
                client.gate.submitted(frame)
                await client.receive(dict(type="response.created", response_id="r", voice_packet=7, frame_id="v1"))
                call = dict(
                    type="function_call", name="open_app", call_id="a", arguments='{"name":"WPS"}', status="completed"
                )
                await client.receive(
                    dict(type="response.done", response=dict(id="r", status="completed", output=[call]))
                )
                await client.worker
                receipt = json.loads(socket.commands[-1]["item"]["output"])
                assert client.gate.post_count == int(not blocked)
                if blocked:
                    assert receipt["phase"] == "not_started" and receipt["side_effects"] == "none"
                    assert receipt["content"] == "focus_changed" and receipt["failure"] == "blocked"
                else:
                    assert receipt["phase"] == "observed" and receipt["evidence"] == "app_frontmost"

        asyncio.run(asyncio.wait_for(run(), 5))

    def test_retry_requires_all_failures_to_be_transient(capsys):
        from apps.vlive.client.failures import CaptureError, report_failure, retryable

        transient = ExceptionGroup("io", [ConnectionRefusedError(), CaptureError(), TimeoutError()])
        assert retryable(transient)
        assert not retryable(PermissionError())
        try:
            raise AttributeError("private editor content")
        except AttributeError as error:
            failures = ExceptionGroup("session", [transient, error])
            assert not retryable(failures)
            assert report_failure(failures) is error
        lines = capsys.readouterr().out
        assert "private editor content" not in lines
        entries = [json.loads(line) for line in lines.splitlines()]
        assert len(entries) == 4
        assert all(not entry["retry"] for entry in entries)
        assert "test_client_duplex.py:" in entries[-1]["stack"][-1]

    @pytest.mark.parametrize("fault", [AttributeError, ConnectionResetError])
    def test_task_group_failure_disposes_session_by_cause(monkeypatch, fault):
        from apps.vlive.client import session
        from apps.vlive.client.failures import retryable

        async def run():
            socket = Socket()

            async def connect(url):
                return socket

            async def stream(self):
                await asyncio.Future()

            async def capture(self):
                raise fault()

            monkeypatch.setattr(transport, "local_socket", connect)
            monkeypatch.setattr(session.Media, "capture", capture)
            monkeypatch.setattr(session.Media, "stream", stream)
            records = SimpleNamespace(log=None, path=None, id="fixture")
            device = SimpleNamespace(monitor=lambda fn: lambda: None)
            client = session.Session(transport.Endpoint("gateway", 18602, True), True, records, device, lambda _: None)
            with pytest.raises(ExceptionGroup) as caught:
                await client.run()
            assert not client.gate.active
            assert retryable(caught.value) is (fault is ConnectionResetError)
            assert client.wire.confirmed_closed is (fault is AttributeError)
            assert any(c["type"] == "session.close" for c in socket.commands) is (fault is AttributeError)

        asyncio.run(asyncio.wait_for(run(), 5))


@pytest.mark.parametrize("manual", [True, False, None])
@pytest.mark.parametrize("source", [None, "v1", "v2"])
def test_native_response_cannot_borrow_another_turns_frame(monkeypatch, manual, source):
    import time

    from apps.vlive.client import session

    async def run():
        socket = Socket()

        async def connect(url):
            return socket

        async def execute(action, target, gateway, valid):
            assert valid() and not gateway
            return "app_frontmost"

        monkeypatch.setattr(transport, "local_socket", connect)
        monkeypatch.setattr(session, "trace", lambda *a, **k: None)
        client = session.Session(
            transport.Endpoint("native", 18391, False),
            True,
            SimpleNamespace(update=lambda *a, **kw: None),
            SimpleNamespace(execute=execute),
            lambda text: None,
        )
        client.group = asyncio.get_running_loop()
        client.media = SimpleNamespace(force=False)
        async with client.wire:
            for i in (1, 2):
                if i == 2 and manual is not None:
                    client.interrupt(manual=manual)
                frame = Frame(f"v{i}", time.monotonic_ns(), b"frame", (i,))
                client.gate.ready = True
                client.gate.voice = i * 7
                client.gate.latest = frame
                client.gate.submitted(frame)
            await client.receive(dict(type="response.created", response_id="late", frame_id=source))
            call = dict(
                type="function_call", name="open_app", call_id="a", arguments='{"name":"Example"}', status="completed"
            )
            await client.receive(
                dict(type="response.done", response=dict(id="late", status="completed", output=[call]))
            )
            if client.worker:
                await client.worker
            assert client.gate.post_count == int(source == "v2")
            receipt = json.loads(socket.commands[-1]["item"]["output"])
            if source == "v2":
                assert receipt["phase"] == "observed"
            else:
                assert receipt["status"] == "error" and receipt["evidence"] == "failed"
                if manual is not None or source is None:
                    assert receipt["phase"] == "not_started"

    asyncio.run(asyncio.wait_for(run(), 5))


@pytest.mark.parametrize("gateway", [False, True])
def test_inflight_frame_cannot_restore_authority(gateway, monkeypatch):
    import time
    from contextlib import asynccontextmanager

    from apps.vlive.client import media
    from apps.vlive.core.control import Gate

    async def run():
        gate = Gate(True)
        target = ("first",)
        ticket = SimpleNamespace(audio=0, video=0)

        @asynccontextmanager
        async def microphone():
            async def get():
                return time.monotonic_ns(), bytes(640)

            yield get, asyncio.Queue()

        async def send(frame):
            nonlocal target
            assert frame is source
            target = ("second",)
            stream.target()
            target = ("first",)
            stream.target()
            gate.active = False

        async def audio(index, data, frame):
            if gateway:
                await send(frame)

        monkeypatch.setattr(media, "trace", lambda *a, **kw: None)
        wire = SimpleNamespace(ticket=ticket, audio_packet=audio, video_packet=send)
        device = SimpleNamespace(microphone=microphone, focus=lambda: target)
        stream = media.Media(device, wire, gate, gateway, 1, None)
        source = Frame("v1", time.monotonic_ns(), b"frame", stream.target())
        stream.pending = gate.latest = source
        await stream.stream()
        assert ticket.video == 1
        assert not gate.sent and gate.latest is None

    asyncio.run(asyncio.wait_for(run(), 5))


@pytest.mark.parametrize("change_focus", [False, True])
def test_direct_batch_requires_continuous_focus(monkeypatch, change_focus):
    import time

    from apps.vlive.client import session

    async def run():
        socket = Socket()
        target = ("editor",)
        typed = []

        async def connect(url):
            return socket

        async def execute(action, actual, gateway, valid):
            assert actual == ("editor",) and valid()
            typed.append(action.value)
            return "posted"

        monkeypatch.setattr(transport, "local_socket", connect)
        monkeypatch.setattr(session, "trace", lambda *a, **kw: None)
        client = session.Session(
            transport.Endpoint("native", 18391, False),
            True,
            SimpleNamespace(update=lambda *a, **kw: None),
            SimpleNamespace(focus=lambda: target, execute=execute),
            lambda text: None,
        )
        client.group = asyncio.get_running_loop()
        gate = client.gate
        gate.ready = True
        gate.voice = 7

        def submit(name):
            frame = Frame(name, time.monotonic_ns(), b"frame", client.media.target())
            gate.latest = frame
            gate.submitted(frame)
            return frame

        async def fresh():
            nonlocal target
            if change_focus:
                target = ("other",)
                client.media.target()
                target = ("editor",)
            return submit("v2")

        async with client.wire:
            client.media = session.Media(client.device, client.wire, gate, False, None, client.interrupt)
            client.media.fresh = fresh
            submit("v1")
            await client.receive(dict(type="response.created", response_id="r", frame_id="v1"))
            calls = [
                dict(
                    type="function_call",
                    name="type_text",
                    call_id=text,
                    arguments=json.dumps(dict(text=text)),
                    status="completed",
                )
                for text in ("first", "second")
            ]
            await client.receive(dict(type="response.done", response=dict(id="r", status="completed", output=calls)))
            await client.worker
            assert typed == (["first"] if change_focus else ["first", "second"])
            assert gate.post_count == len(typed)
            assert json.loads(socket.commands[-1]["item"]["output"])["status"] == ("error" if change_focus else "ok")

    asyncio.run(asyncio.wait_for(run(), 5))
