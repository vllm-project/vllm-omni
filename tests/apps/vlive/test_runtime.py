# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Model-independent contracts. The device and inference in this suite are simulated."""

import asyncio
import base64
import json
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("aiohttp")
pytest.importorskip("PIL")
from apps.vlive.backends.single_model.adapters.protocol import Decision, ModelInput, Transcript
from apps.vlive.backends.single_model.adapters.qwen import QwenAdapter, decision
from apps.vlive.backends.single_model.session.runtime import AgentSession
from apps.vlive.core.context import TaskContext
from apps.vlive.core.desktop.state import DesktopState

pytestmark = [pytest.mark.cpu, pytest.mark.core_model]


def test_context_order_restore_isolation_and_bounds():
    context = TaskContext([dict(text="old", call_id="private", instructions="not a command")])
    context.record(30, text="correction")
    context.record(10, tool="extension", state="posted")
    context.record(10, text="earlier")
    context.record(20, text="ambient", kind="noise")
    assert context.prior(30) == [dict(text="old"), dict(text="earlier", tool="extension", state="posted")]
    assert TaskContext([]).prior(100) == []
    for i in range(50, 100):
        context.record(i, text="x" * 400)
    assert len(context.rows) == context.LIMIT
    assert len(context.prior(100)) == 6 and len(context.prior(100)[0]["text"]) == 160


def test_frame_scoped_controls_and_untrusted_metadata():
    slider = dict(role="slider", label="scale", left=20, right=820, maximum=400, unit="steps", x=420, y=700)
    button = dict(role="button", label="control", x=140, y=60, secret="private")
    ui = DesktopState.read(dict(app="A", role="editor", controls=[button, slider], length=20, selection=30))
    assert ui is not None and ui.selection is None and "private" not in str(ui.describe())
    fn = dict(name="click_control", arguments='{"label":"control"}')
    click = ui.bind(dict(id="step", function=fn), {"click": {}}, ui)
    assert json.loads(click["function"]["arguments"]) == dict(x=140, y=60)
    assert ui.resolve("set_position", dict(label="scale", value=75)) == dict(x=170, y=700)
    for args in [
        dict(id=True),
        dict(id=-1),
        dict(id=0, value=0),
        dict(label="scale", value=401),
        dict(label="control", value=10),
    ]:
        with pytest.raises(ValueError):
            ui.resolve("set_position", args)
    assert ui.bind(dict(id="step", function=fn), {}, ui)["function"] == fn
    assert DesktopState.read(dict(app="A", controls=[button] * 33)) is None


def test_control_label_is_unique_and_stable_across_frames():
    button = dict(role="button", label="target", x=350, y=123)
    other = dict(button, label="other", y=500)
    source = DesktopState.read(dict(app="A", controls=[button, other]))
    call = dict(id="a", function=dict(name="click_control", arguments='{"label":"target"}'))
    reordered = DesktopState.read(dict(app="A", controls=[other, button]))
    assert source.bind(call, {"click": {}}, reordered)["function"]["name"] == "click"
    duplicate = DesktopState.read(dict(app="A", controls=[button, dict(button, y=400)]))
    assert not duplicate.tools()
    for latest in [
        None,
        duplicate,
        DesktopState.read(dict(app="B", controls=[button])),
        DesktopState.read(dict(app="A", controls=[other])),
        DesktopState.read(dict(app="A", controls=[dict(button, x=351)])),
    ]:
        with pytest.raises(ValueError):
            source.bind(call, {"click": {}}, latest)


def audio(packet):
    pcm = b"\x00\x03" * (320 * 6) + bytes(640 * 16)
    return dict(
        type="input_audio_buffer.append",
        event_id=f"a{packet}",
        audio=base64.b64encode(pcm),
        frame_id=f"v{packet}",
        video_frames=["synthetic"],
    )


def command(cid="id", value="one"):
    return Decision(call=dict(id=cid, function=dict(name="extension", arguments=json.dumps(dict(value=value)))))


@pytest.mark.parametrize("kind", ["noise", "fragment", "request"])
def test_adapter_decides_input_type_and_unrelated_tool_recovery(kind):
    async def run():
        sent: list[dict] = []
        seen: list[ModelInput] = []

        class OtherAdapter:
            async def transcribe(self, pcm, classify):
                return Transcript("identical text", kind)

            async def decide(self, request):
                seen.append(request)
                if request.steps:
                    assert request.steps[-1].receipt.detail == "resource offline"
                    return command("second", "two")
                return command()

        async def send(event):
            sent.append(event)

        s = AgentSession(send, OtherAdapter(), [dict(function=dict(name="extension"))], transcribe=True, task_memory=[])
        await s.receive(audio(22))
        await asyncio.gather(*s.jobs)
        await asyncio.gather(*s.transcripts)
        assert bool(s.waiting) == (kind == "request")
        if kind == "request":
            output = dict(
                status="error",
                phase="not_started",
                failure="unavailable",
                side_effects="none",
                evidence="failed",
                content="resource offline",
            )
            item = dict(type="function_call_output", call_id="id", output=json.dumps(output))
            await s.receive(dict(type="conversation.item.create", item=item))
            assert s.follow and len(seen) == 1
            await s.receive(
                dict(type="input_audio_buffer.append", frame_id="v23", video_frames=["new"], event_id="a22")
            )
            await s.observer
            if s.job:
                await s.job
            assert s.waiting == "second"
        await s.receive(dict(type="input.clear"))
        assert not s.waiting and not s.execution.history
        await s.receive(audio(44))
        await asyncio.gather(*s.jobs)
        if kind == "request":
            assert seen[-1].prior and not seen[-1].steps
        else:
            assert not seen
            assert bool(s.memory.prior(s.last_voice)) == (kind == "fragment")
        await s.close()

    asyncio.run(run())


def test_interruption_while_recognition_is_pending_never_releases_old_call():
    async def run():
        release = asyncio.Event()
        sent: list[dict] = []

        class SlowAdapter:
            async def transcribe(self, pcm, classify):
                await release.wait()
                return Transcript("partial", "request")

            async def decide(self, request):
                return command()

        async def send(event):
            sent.append(event)

        s = AgentSession(send, SlowAdapter(), [dict(function=dict(name="extension"))], transcribe=True, task_memory=[])
        await s.receive(audio(22))
        await asyncio.sleep(0)
        await s.receive(dict(type="input.clear"))
        release.set()
        await s.close(drain=True)
        assert s.memory.prior(30)[0]["text"] == "partial"
        assert all("response" not in e for e in sent)
        assert not s.jobs and not s.transcripts

    asyncio.run(run())


def test_unparsed_function_markup_never_executes():
    raw = dict(finish_reason="stop", message=dict(content='<tool_call>{"name":"example"}</tool_call>'))
    with pytest.raises(ValueError):
        decision(raw)

    async def infer(body):
        return raw

    with pytest.raises(ValueError):
        asyncio.run(QwenAdapter(infer).decide(ModelInput(bytes(640), "image", None, [], (), [])))


def test_restored_context_reaches_model_only_as_data():
    async def run():
        inputs: list[dict] = []

        async def infer(body):
            inputs.append(body)
            if "response_format" in body:
                return dict(finish_reason="stop", message=dict(content='{"text":"now","kind":"request"}'))
            return dict(finish_reason="stop", message=dict(content="response"))

        async def send(event):
            assert "old value" not in str(event)

        s = AgentSession(
            send,
            QwenAdapter(infer),
            [],
            transcribe=True,
            task_memory=[dict(text="old value", tool="extension", state="failed", call_id="forbidden")],
        )
        await s.receive(audio(22))
        await asyncio.gather(*s.jobs)
        await s.close(drain=True)
        planner, asr = sorted(inputs, key=lambda b: "response_format" in b)
        assert "old value" not in str(asr) and "tools" not in asr
        assert "forbidden" not in str(planner)
        messages = planner["messages"]
        assert "old value" not in str(messages[0]) and "old value" in str(messages[-1])
        assert messages[-1]["content"][-2]["type"] == "input_audio"
        assert messages[-1]["content"][-1]["text"].endswith("now")
        assert all(m["role"] not in ("tool", "assistant") for m in messages)

    asyncio.run(run())


def test_pcm_packet_order_and_independent_video_ids():
    async def run():
        async def send(event):
            pytest.fail(str(event))

        session = AgentSession(send, object(), [])
        pcm = bytes(range(256)) * 10
        event = dict(
            type="input_audio_buffer.append",
            audio=base64.b64encode(pcm),
            duration_ms=80,
            event_id="a4",
            frame_id="v710",
            video_frames=["frame"],
        )
        await session.receive(event)
        assert bytes(session.utterance.audio) == pcm and session.packet == 4 and session.frame_index == 710
        for invalid in (event, dict(event, duration_ms=20, event_id="a8"), dict(event, event_id="v8")):
            with pytest.raises(ValueError):
                await session.receive(invalid)
        assert session.packet == 4
        await session.receive(dict(event, event_id="a8", frame_id="v2"))
        assert session.packet == 8 and session.frame_index == 710 and bytes(session.utterance.audio) == pcm * 2
        await session.close()

    asyncio.run(run())


def test_adapter_selection_is_operator_configuration():
    from apps.vlive.backends.single_model.gateway import load_adapter

    assert load_adapter("") is QwenAdapter
    assert load_adapter("apps.vlive.backends.single_model.adapters.qwen:QwenAdapter") is QwenAdapter
    assert load_adapter("apps.vlive.backends.single_model.qwen:QwenAdapter") is QwenAdapter
    for invalid in ("not.a.factory", "sys:exit", "path/other:Adapter"):
        with pytest.raises(ValueError):
            load_adapter(invalid)


def test_gateway_imports_without_default_model():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.modules['apps.vlive.backends.single_model.adapters.qwen'] = None; "
            "import apps.vlive.backends.single_model.gateway",
        ],
        cwd=Path(__file__).resolve().parents[3],
        check=True,
    )


def test_gateway_uses_only_the_configured_adapter(monkeypatch):
    from apps.vlive.backends.single_model.gateway import create_session, load_adapter

    class Alternate:
        def __init__(self, infer):
            self.infer = infer

        async def transcribe(self, pcm, classify):
            return Transcript("hello", "request", "question")

        async def decide(self, request):
            assert request.current_text == "hello" and not request.tools
            return Decision(text="answer")

        async def review(self, request, action, effect):
            raise AssertionError("a question must not reach review")

    monkeypatch.setitem(sys.modules, "apps.vlive.backends.single_model.adapters.qwen", None)
    monkeypatch.setattr(sys.modules[__name__], "Alternate", Alternate, raising=False)

    async def run():
        events = []

        async def send(event):
            events.append(event)

        session = create_session(
            send,
            None,
            [dict(function=dict(name="click"))],
            adapter=load_adapter(f"{__name__}:Alternate"),
            transcribe=True,
            task_memory=[],
        )
        await session.receive(audio(22))
        await asyncio.gather(*session.jobs)
        await session.close(drain=True)
        assert any(event.get("delta") == "answer" for event in events)

    asyncio.run(run())


def test_adapter_cannot_modify_live_controls_tools_or_history():
    from apps.vlive.backends.single_model.adapters.base import SessionModel
    from apps.vlive.backends.single_model.tasks.state import Review
    from apps.vlive.core.desktop.effects import Step
    from apps.vlive.core.desktop.evidence import ActionEvidence, Effect
    from apps.vlive.core.tool_protocol import Dispatch, Receipt

    class Alternate:
        async def decide(self, request):
            assert [t["function"]["name"] for t in request.tools] == ["click", "click_control"]
            request.tools[0]["function"]["name"] = "unknown"
            request.environment.controls[0]["x"] = 999
            request.steps[0].call["id"] = "rewritten"
            return Decision(text="done")

        async def review(self, request, action, effect):
            assert not request.tools
            return "continue", "evidence"

    ui = DesktopState.read(dict(app="A", controls=[dict(role="button", label="ok", x=1, y=2)]))
    step = Step(command().call, Receipt(Dispatch.POSTED, None, ""), "posted")
    request = ModelInput(b"", "", ui, [], (step,), [dict(function=dict(name="click"))])
    model = SessionModel(Alternate())
    asyncio.run(model.decide(request))
    assert request.tools == [dict(function=dict(name="click"))]
    assert ui.controls[0]["x"] == 1 and step.call["id"] == "id"
    action = ActionEvidence("response", "v1", "", "click")
    assert asyncio.run(model.review(request, action, Effect.CHANGED)) == Review("continue", "evidence")
    assert asyncio.run(model.check_visible(request)).state == "unconfirmed"


def test_unparsed_adapter_output_cannot_dispatch_a_call():
    class Alternate:
        async def decide(self, request):
            return {"call": command().call}

    async def run():
        events: asyncio.Queue[dict] = asyncio.Queue()
        session = AgentSession(events.put, Alternate(), [dict(function=dict(name="extension"))])
        await session.receive(audio(22))
        await asyncio.gather(*session.jobs)
        assert not session.waiting
        assert events.get_nowait()["error"]["code"] == "solo_inference_failed"
        await session.close()

    asyncio.run(run())


def test_reused_model_call_id_cannot_accept_old_receipt():
    async def run():
        sent: asyncio.Queue[dict] = asyncio.Queue()
        s = AgentSession(sent.put, None, [dict(function=dict(name="extension"))])
        for i in (1, 2):
            s.result = command("reused"), f"v{i}"
            await s.publish()
            await sent.get()
            current = (await sent.get())["response"]["output"][0]["call_id"]
            if i == 1:
                old = current
                await s.receive(dict(type="input.clear"))
        item = dict(type="function_call_output", call_id=old, output='{"status":"ok"}')
        await s.receive(dict(type="conversation.item.create", item=item))
        assert s.waiting == current and current != old
        await s.close()

    asyncio.run(run())


@pytest.mark.parametrize("outcome", ["continue", "matched", "interrupt"])
def test_uncertain_open_only_reviews_fresh_frame(outcome):
    async def run():
        sent: asyncio.Queue[dict] = asyncio.Queue()
        reviews = []

        class Model:
            async def review(self, request, action, effect):
                reviews.append(request)
                return outcome, "untrusted success"

        s = AgentSession(sent.put, Model(), [dict(function=dict(name="open_app"))])
        s.SETTLE = 0
        s.source = s.image = ("v1", "before")
        s.frame_index = 1
        call = dict(id="a", function=dict(name="open_app", arguments='{"name":"Example"}'))
        s.result = Decision(call=call), "v1"
        await s.publish()
        await sent.get()
        await sent.get()
        output = dict(status="error", evidence="failed", phase="unknown", content="foreground_timeout")
        item = dict(type="function_call_output", call_id="a", output=json.dumps(output))
        await s.receive(dict(type="conversation.item.create", item=item))
        assert s.follow and sent.empty()
        if outcome == "interrupt":
            await s.receive(dict(type="input.clear"))
        await s.receive(dict(type="input_audio_buffer.append", event_id="a0", frame_id="v2", video_frames=["after"]))
        if outcome == "interrupt":
            await s.close()
            assert not reviews and sent.empty()
            return
        await s.observer
        assert len(reviews) == 1 and reviews[0].jpeg == "after" and not reviews[0].tools
        assert reviews[0].steps[-1].receipt.detail == "foreground_timeout"
        await sent.get()
        assert "untrusted success" not in (await sent.get())["delta"]
        response = (await sent.get())["response"]
        assert response["metadata"]["feedback_consumed"] == 1
        assert response["metadata"]["task_state"] == "unconfirmed"
        assert response["output"][0]["type"] == "message" and not s.waiting
        await s.close()

    asyncio.run(asyncio.wait_for(run(), 2))


@pytest.mark.parametrize("mode", ["repair", "invalid_again", "interrupt"])
def test_invalid_call_gets_one_bounded_correction(mode):
    async def run():
        seen = []
        sent: asyncio.Queue[dict] = asyncio.Queue()
        bad = Decision(call=dict(id="bad", function=dict(name="undeclared", arguments='{"text":"PRIVATE"}')))

        class Model:
            async def decide(self, request):
                seen.append(request)
                return command("valid") if mode == "repair" else bad

        s = AgentSession(sent.put, Model(), [dict(function=dict(name="extension"))])
        s.source = s.image = ("v1", "jpeg")
        s.frame_index = 1
        s.last_voice = s.utterance.voice = 6
        s.utterance.quiet = 16
        s.result = bad, "v1"
        await s.publish()
        if mode == "interrupt":
            await s.receive(dict(type="input.clear"))
            await s.close()
            assert not s.waiting and sent.empty()
            return
        if s.job:
            await s.job
        assert len(seen) == 1 and seen[0].validation_error and "PRIVATE" not in str(seen)
        if mode == "repair":
            assert s.waiting == "valid" and sent.qsize() == 2
        else:
            assert (await sent.get())["error"]["code"] == "invalid_tool_call" and sent.empty()
        await s.close()

    asyncio.run(run())


@pytest.mark.parametrize(
    "mode", ["repair", "empty", "question", "stop", "confirm", "fragment", "interrupt", "late_frame"]
)
def test_voice_intent_survives_planning_and_bounds_dispatch(mode):
    async def run():
        sent, bodies = [], []
        started = asyncio.Event()
        intent = mode if mode in ("question", "stop") else "action"

        async def send(event):
            sent.append(event)

        async def infer(body):
            if "response_format" in body:
                data = dict(text="original goal", kind="fragment" if mode == "fragment" else "request", intent=intent)
                return dict(finish_reason="stop", message=dict(content=json.dumps(data)))
            bodies.append(body)
            if mode == "interrupt" and len(bodies) == 2:
                started.set()
                await asyncio.Event().wait()
            if mode == "question":
                return dict(finish_reason="stop", message=dict(content="answer"))
            if mode == "confirm":
                return dict(finish_reason="stop", message=dict(content='{"blocked":"confirmation"}'))
            if mode in ("stop", "fragment") or (mode == "repair" and len(bodies) == 2):
                return dict(finish_reason="tool_calls", message=dict(tool_calls=[command().call]))
            return dict(finish_reason="stop", message=dict(content="I have finished"))

        s = AgentSession(
            send, QwenAdapter(infer), [dict(function=dict(name="extension"))], transcribe=True, task_memory=[]
        )
        event = audio(22)
        if mode == "late_frame":
            event.pop("video_frames")
        await s.receive(event)
        if mode == "late_frame":
            await asyncio.gather(*s.transcripts)
            await s.receive(
                dict(type="input_audio_buffer.append", event_id="a22", frame_id="v23", video_frames=["new"])
            )
        if mode == "interrupt":
            await started.wait()
            await s.receive(dict(type="input.clear"))
        while s.jobs or s.transcripts:
            outcomes = await asyncio.gather(*s.jobs, *s.transcripts, return_exceptions=True)
            assert all(value is None or isinstance(value, (asyncio.CancelledError, dict)) for value in outcomes)
        replies = [e["delta"] for e in sent if e["type"] == "response.output_text.delta"]
        assert "I have finished" not in replies
        assert bool(s.waiting) == (mode == "repair")
        if mode in ("repair", "empty", "late_frame", "interrupt"):
            assert len(bodies) == 2 and "original goal" in str(bodies[1])
        if mode == "question":
            assert replies == ["answer"] and "tools" not in bodies[0]
        if mode in ("empty", "late_frame", "confirm", "fragment", "stop"):
            assert replies and "No action taken" in replies[0]
        if mode in ("empty", "late_frame", "confirm"):
            meta = next(e["response"]["metadata"] for e in sent if e["type"] == "response.done")
            assert meta["task_state"] == "blocked" and meta["steps"] == 0 and meta["device_phase"] == "not_started"
            assert meta["effect"] == ("confirmation" if mode == "confirm" else "missing_call")
        if mode == "confirm":
            assert len(bodies) == 1 and "confirm" in replies[0]
        if mode == "interrupt":
            assert not replies and not any(e["type"] == "response.done" for e in sent)
        await s.close()

    asyncio.run(asyncio.wait_for(run(), 1))


def test_device_cancel_only_settles_matching_pending_call():
    async def run():
        sent: asyncio.Queue[dict] = asyncio.Queue()
        s = AgentSession(sent.put, None, [dict(function=dict(name="extension"))])
        s.result = command("pending"), "v1"
        await s.publish()
        await sent.get()
        await sent.get()
        await s.receive(dict(type="function_call.cancel", call_id="older"))
        assert s.waiting == "pending" and sent.empty()
        await s.receive(dict(type="function_call.cancel", call_id="pending"))
        assert not s.waiting and not s.follow
        assert (await sent.get())["error"]["code"] == "desktop_tool_failed"
        await s.close()

    asyncio.run(asyncio.wait_for(run(), 2))


def test_frame_control_resolution_preserves_legacy_calls_and_disambiguates():
    button = dict(role="button", label="New", x=219, y=53, path=[0, 1])
    second = dict(button, x=108, y=152, path=[1, 2])

    def ui(frame, *controls):
        return DesktopState.read(dict(app="Office", controls=list(controls)), frame=frame)

    source = ui("v150", button, second)
    latest = ui("v151", second, button)

    def bind(state, current, name="click", **args):
        call = dict(id="c", function=dict(name=name, arguments=json.dumps(args)))
        bound = state.bind(call, {"click": {}}, current)
        assert bound["id"] == "c" and bound["function"]["name"] == "click"
        return json.loads(bound["function"]["arguments"])

    assert bind(source, latest, control_id="v150:1") == dict(x=108, y=152)
    assert bind(source, latest, "click_control", control_id="v150:0") == dict(x=219, y=53)
    assert bind(source, latest, x=1, y=2) == dict(x=1, y=2)
    for args in [dict(label="New"), dict(control_id="v151:1"), dict(control_id="v150:1", label="New")]:
        with pytest.raises(ValueError):
            bind(source, latest, **args)
    with pytest.raises(ValueError):
        bind(source, ui("v152", button, dict(second, x=109)), control_id="v150:1")
    duplicate = ui("v64", button, dict(button, path=[3, 4]), button)
    assert len(duplicate.controls) == 1
    assert bind(duplicate, duplicate, label="New") == dict(x=219, y=53)


def test_accessibility_paging_preserves_source_and_is_not_an_action():
    from apps.vlive.backends.single_model.adapters.base import SessionModel
    from apps.vlive.core.desktop.actions import declarations

    rows = [dict(label=f"Row {i}", role="row", x=100, y=i, path=[i], operations=["select_element"]) for i in range(34)]
    ui = DesktopState.read(dict(app="Files", controls=rows[:32], additional_controls=rows[32:]), frame="v7")
    tools = [dict(type="function", function=f) for f in declarations(semantic=True) if f["name"] != "inspect_ui"]
    request = ModelInput(b"pcm", "jpeg", ui, [], (), tools)

    class Adapter:
        async def decide(self, snapshot):
            page = snapshot.environment.describe()
            if page["page"] == 0:
                assert len(page["controls"]) == 32 and page["pages"] == 2
                fn = dict(name="inspect_ui", arguments='{"page":1}')
            else:
                assert page["controls"][0]["control_id"] == "v7:32"
                fn = dict(name="select_element", arguments='{"control_id":"v7:32"}')
            return Decision(call=dict(id="call", function=fn))

    call = asyncio.run(SessionModel(Adapter()).decide(request)).call
    assert ui.page == 0
    declared: dict[str, dict] = {"select_element": {}}
    assert ui.bind(call, declared, ui) == call
    with pytest.raises(ValueError):
        ui.bind(call, declared, DesktopState.read(dict(app="Files", controls=rows[:32]), frame="v8"))


def test_element_replay_key_survives_frame_and_ordinal_changes():
    from apps.vlive.core.desktop.effects import effect_key

    row = dict(label="Open", role="menu_item", path=[1, 2], x=200, y=200)

    def key(frame, items, i):
        ui = DesktopState.read(dict(app="Files", controls=items), frame=frame)
        fn = dict(name="activate_element", arguments=json.dumps(dict(control_id=ui.identifier(i))))
        return effect_key(fn, ui)

    other = dict(row, path=[1, 3], y=300)
    assert key("v1", [row], 0) == key("v2", [other, row], 1)
    assert key("v1", [row], 0) != key("v2", [other, row], 0)
