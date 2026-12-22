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
from apps.vlive.client.control import Frame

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
                vlive_vad="client_silero_v1",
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
        assert socket.commands[0]["session"]["vlive_vad"] == "client_silero_v1"
        with pytest.raises(ValueError):
            endpoint.validate({**first.session_info["capabilities"], "vlive_vad": "silero"})
        assert endpoint.validate(first.session_info["capabilities"]) == 20
        with pytest.raises(ValueError):
            await first.append_audio(bytes(640), extra_fields={"audio_end_ms": 999})
        await first.audio_packet(20, bytes(640), Frame("v7", 0, b"image", (), dict(controls=[])), "s")
        sent = socket.commands[-1]
        assert sent["vlive_vad"] == "s"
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
    from apps.vlive.client.control import Pacer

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
    from apps.vlive.client.control import Gate
    from apps.vlive.client.media import Media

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
    from apps.vlive.client.control import Gate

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

        async def audio(index, data, frame, marks):
            assert marks == ("." if gateway else None)
            if gateway:
                await send(frame)

        monkeypatch.setattr(media, "trace", lambda *a, **kw: None)
        wire = SimpleNamespace(ticket=ticket, audio_packet=audio, video_packet=send)
        device = SimpleNamespace(microphone=microphone, focus=lambda: target)
        monkeypatch.setattr(media, "new_detector", lambda: SimpleNamespace(mark=lambda data: "."))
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


@pytest.mark.parametrize("gateway", [True, False])
def test_frame_bound_element_dispatch(gateway):
    import time

    from apps.vlive.client.session import Session
    from apps.vlive.core.desktop.accessibility import Snapshot
    from apps.vlive.core.desktop.actions import decode

    async def run():
        handle = object()
        posted = []

        async def execute(action, target, route, valid):
            assert valid() and route == gateway and action.value.handle is handle
            posted.append(action.name)
            return "posted"

        endpoint = transport.Endpoint("test", 18391, gateway)
        client = Session(endpoint, True, SimpleNamespace(log=False, path=None), SimpleNamespace(execute=execute), None)
        client.media = SimpleNamespace(force=False)
        gate = client.gate
        gate.ready = True
        ui = Snapshot(
            app="Editor",
            controls=[dict(label="Article", role="row", x=200, y=300, path=[2], operations=["activate_element"])],
        )
        ui.handles = {(2,): handle}
        frame = Frame("v1", time.monotonic_ns(), b"frame", (1,), ui)
        gate.latest = frame
        gate.submitted(frame)
        if not gateway:
            read = decode("inspect_ui", '{"page":0}')
            result = json.loads(await client.dispatch("query", read, frame))
            assert result["content"]["controls"][0]["control_id"] == "v1:0"
            assert not gate.post_count and not gate.barrier
        raw = '{"control_id":"v1:0"}'
        action = endpoint.tools.decode("activate_element", raw)
        changed = Snapshot(**ui)
        changed.handles = {(2,): object()}
        gate.latest = Frame("v2", time.monotonic_ns(), b"frame", (1,), changed)
        with pytest.raises(ValueError):
            await client.dispatch("stale", action, gate.latest)
        gate.latest = Frame("v3", time.monotonic_ns(), b"frame", (1,), ui)
        gate.submitted(gate.latest)
        with pytest.raises(ValueError):
            await client.dispatch("unsupported", decode("select_element", raw), gate.latest)
        if gateway:
            with pytest.raises(ValueError):
                await client.dispatch("wrong_frame", action, gate.latest)
            action = decode("activate_element", '{"control_id":"v3:0"}')
        await client.dispatch("press", action, gate.latest)
        with pytest.raises(ValueError):
            await client.dispatch("again", action, gate.latest)
        assert posted == ["activate_element"]

    asyncio.run(run())


@pytest.mark.parametrize("interrupt", [True, False])
def test_native_pending_worker_owns_batch_until_delivery(monkeypatch, interrupt):
    import time

    from apps.vlive.client import session

    async def run():
        socket = Socket()

        async def connect(url):
            return socket

        async def execute(action, target, gateway, valid):
            assert valid()
            return "app_frontmost"

        monkeypatch.setattr(transport, "local_socket", connect)
        monkeypatch.setattr(session, "trace", lambda *a, **kw: None)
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
            client.wire.session_info["capabilities"]["function_call_output_continuation"] = "client_response_create"
            frame = Frame("v1", time.monotonic_ns(), b"frame", (1,))
            client.gate.ready = True
            client.gate.latest = frame
            client.gate.submitted(frame)
            await client.receive(dict(type="response.created", response_id="r", frame_id="v1"))
            await client.results.queue_result("previous", "ok")
            call = dict(
                type="function_call", name="open_app", call_id="a", arguments='{"name":"Example"}', status="completed"
            )
            calls = [call, dict(call, call_id="b")] if interrupt else [call]
            await client.receive(dict(type="response.done", response=dict(id="r", status="completed", output=calls)))
            assert len(socket.commands) == 2
            if interrupt:
                client.interrupt()
                with pytest.raises(asyncio.CancelledError):
                    await client.worker
                assert not client.gate.post_count
                assert [(e["type"], e["call_id"]) for e in socket.commands[2:]] == [
                    ("function_call.cancel", "a"),
                    ("function_call.cancel", "b"),
                ]
            else:
                await client.worker
                assert client.gate.post_count == 1
                assert [e["type"] for e in socket.commands[2:]] == ["conversation.item.create", "response.create"]

    asyncio.run(asyncio.wait_for(run(), 5))


def test_local_speech_revokes_while_transport_is_blocked(monkeypatch):
    import time
    from contextlib import asynccontextmanager

    from apps.vlive.client import media
    from apps.vlive.client.control import Gate

    async def run():
        gate = Gate(True)
        gate.voice = 9
        gate.ready = True
        blocked, revoked = asyncio.Event(), asyncio.Event()
        marks = iter([".", "s"])

        @asynccontextmanager
        async def microphone():
            async def get():
                if not blocked.is_set() and stream.detected:
                    await blocked.wait()
                if stream.detected >= 2:
                    await asyncio.Future()
                return time.monotonic_ns(), bytes(640)

            yield get, asyncio.Queue()

        async def audio(index, pcm, frame, markers):
            if index == 1:
                blocked.set()
                await revoked.wait()
                assert not gate.ready
            else:
                assert index == 2 and markers == "s"
                gate.active = False

        def interrupt(manual):
            assert blocked.is_set() and not manual
            gate.interrupt()
            revoked.set()

        monkeypatch.setattr(media, "new_detector", lambda: SimpleNamespace(mark=lambda _: next(marks)))
        wire = SimpleNamespace(ticket=None, audio_packet=audio)
        stream = media.Media(SimpleNamespace(microphone=microphone), wire, gate, True, 20, interrupt)
        await stream.stream()
        assert revoked.is_set() and gate.epoch == 1

    asyncio.run(asyncio.wait_for(run(), 3))


def test_idle_gateway_refresh_rechecks_barrier_and_reads_ax():
    import time

    from apps.vlive.client.control import Gate
    from apps.vlive.client.media import Media

    async def run():
        gate = Gate(True)
        target = ("app",)
        device = SimpleNamespace(focus=lambda: target, snapshot=lambda target: {"app": "fresh"})
        media = Media(device, SimpleNamespace(ticket=None), gate, True, 20, None)

        class Screen:
            attempts = 0

            async def sample(self, gateway):
                assert gateway
                if self.attempts == 2:
                    raise EOFError
                raise TimeoutError

            async def capture_still(self):
                self.attempts += 1
                stamp = time.monotonic_ns()
                if self.attempts == 1:
                    gate.interrupt()
                    return stamp, b"stale"
                return stamp, b"fresh"

        with pytest.raises(EOFError):
            await media.consume(Screen())
        assert media.video == 1
        assert media.pending.jpeg == b"fresh"
        assert media.pending.ui == {"app": "fresh"}

    asyncio.run(run())


def test_late_turn_error_preserves_new_client_vad_grant():
    from apps.vlive.client.session import Session

    async def run():
        session = Session(
            transport.Endpoint("gateway", 18681, True),
            True,
            SimpleNamespace(history=[], path=None),
            None,
            lambda _: None,
        )
        session.gate.voice = 477
        session.gate.ready = True
        error = dict(type="error", error=dict(code="invalid_tool_call", message="invalid tool call"))
        await session.receive(dict(error, voice_packet=425))
        assert session.gate.voice == 477 and session.gate.ready
        await session.receive(dict(error, voice_packet=477))
        assert not session.gate.ready

    asyncio.run(run())
