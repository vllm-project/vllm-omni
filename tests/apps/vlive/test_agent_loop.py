# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Drive the real packet reader, Qwen adapter, task state and action validator."""

import asyncio
import base64
import json
from collections import deque

import pytest

pytest.importorskip("aiohttp")
pytest.importorskip("PIL")
from apps.vlive.backends.single_model.adapters.qwen import QwenAdapter
from apps.vlive.backends.single_model.session.runtime import AgentSession

pytestmark = [pytest.mark.cpu, pytest.mark.core_model]


def say(text, intent="action"):
    return {"kind": "request", "intent": intent, "text": text}


def call(name="open_app", cid="same", **args):
    fn = dict(name=name, arguments=json.dumps(args or {"name": "Example"}))
    return dict(tool_calls=[dict(id=cid, type="function", function=fn)])


def task_in(body):
    for part in body["messages"][-1]["content"]:
        if part.get("text", "").startswith('{"task"'):
            return json.loads(part["text"])["task"]
    return None


class Dialogue:
    """Script only HTTP responses. Never bootstrap execution with session.result."""

    def __init__(self, *script):
        self.script = deque(script)
        self.requests = []
        self.sent = []
        self.events: asyncio.Queue[dict] = asyncio.Queue()
        self.wait_decided = asyncio.Event()
        self.app = "Example"
        tools = [dict(type="function", function=dict(name=n)) for n in ("open_app", "click", "type_text")]
        self.s = AgentSession(self.send, QwenAdapter(self.infer), tools, transcribe=True, task_memory=[])
        self.s.SETTLE = 0

    async def infer(self, body):
        self.requests.append(body)
        assert self.script, "unexpected extra inference"
        value = self.script.popleft()
        if callable(value):
            value = await value()
        if value.get("decision") == "wait":
            self.wait_decided.set()
        if "tool_calls" in value:
            return dict(finish_reason="tool_calls", message=value)
        return dict(finish_reason="stop", message=dict(content=json.dumps(value, ensure_ascii=False)))

    async def send(self, event):
        self.sent.append(event)
        if event["type"] == "response.done":
            self.events.put_nowait(event["response"])

    async def frame(self, voice=False, *, link=None, **state):
        index = self.s.frame_index + 1
        ui = dict(app=self.app, controls=[dict(role="button", label="Next", x=123, y=321)])
        packet = self.s.packet + (22 if voice else 0)
        event: dict[str, object] = dict(
            type="input_audio_buffer.append",
            event_id=f"a{packet}",
            frame_id=f"v{index}",
            desktop_state=ui,
            video_frames=[f"jpeg{index}"],
        )
        ui.update(state)
        if link is not None:
            event["vlive_after_action"] = link
        if voice:
            event["audio"] = base64.b64encode(bytes([0, 3]) * 320 * 6 + bytes(640 * 16))
        await self.s.receive(event)

    async def receipt(self, cid):
        item = dict(type="function_call_output", call_id=cid, output='{"status":"ok","evidence":"app_frontmost"}')
        await self.s.receive(dict(type="conversation.item.create", item=item))

    async def done(self):
        return await asyncio.wait_for(self.events.get(), 1)

    async def close(self):
        await self.s.close()
        assert not self.script and self.events.empty()
        assert not self.s.jobs and not self.s.transcripts


@pytest.fixture
def compositor(monkeypatch):
    monkeypatch.setattr(
        "apps.vlive.backends.single_model.adapters.qwen.review_request",
        lambda *args: dict(messages=[dict(content=""), dict(content=[])]),
    )


@pytest.mark.parametrize("plan", ["Choose the next step", "Verify the New button"])
def test_frontmost_review_continues_with_current_controls(compositor, plan):
    async def run():
        goal = "Open Example and proceed"
        d = Dialogue(
            say(goal),
            call(),
            dict(
                state="continue",
                evidence="The view is visible",
                completed=["Open the app"],
                remaining=["Proceed"],
                next_action_plan=plan,
            ),
            call("click_control", cid="b", label="Next"),
        )
        await d.frame(True)
        first = await d.done()
        await d.receipt(first["output"][0]["call_id"])
        await d.frame()
        action = (await d.done())["output"][0]
        _, _, review, follow = d.requests
        assert "tools" not in review and task_in(review)["goal"] == goal
        assert json.loads(review["messages"][-1]["content"][0]["text"])["receipts"][0]["requested_app"] == "Example"
        assert any(t["function"]["name"] == "click_control" for t in follow["tools"])
        assert d.s.waiting == "b" and d.sent[-2]["frame_id"] == "v2"
        assert action["name"] == "click" and json.loads(action["arguments"]) == dict(x=123, y=321)
        task = task_in(follow)
        assert task["next_action_plan"] == plan and task["evidence"] == "The view is visible"
        assert task["completed"] == ["Open the app"] and task["remaining"] == ["Proceed"]
        assert follow["messages"][-2]["tool_call_id"] == first["output"][0]["call_id"]
        await d.close()

    asyncio.run(run())


def test_revision_preserves_original_requirements_and_revokes_old_call(compositor):
    async def run():
        goal = "Open the encyclopedia, search for SGLang and read the first paragraph without downloading"
        d = Dialogue(
            say(goal),
            call(),
            dict(
                state="continue",
                evidence="At the encyclopedia",
                completed=["Opened the encyclopedia"],
                remaining=["Search for SGLang", "Read the first paragraph"],
                next_action_plan="Type SGLang",
            ),
            call("type_text", "old", text="SGLang"),
            say("Wait, search for vLLM instead", "revise"),
            call("type_text", "new", text="vLLM"),
            say("Stop", "stop"),
            say("Continue", "resume"),
        )
        await d.frame(True)
        await d.done()
        await d.receipt("same")
        await d.frame()
        assert (await d.done())["output"][0]["call_id"] == "old"
        await d.frame(True)
        item = (await d.done())["output"][0]
        assert json.loads(item["arguments"]) == {"text": "vLLM"}
        task = task_in(d.requests[-1])
        assert task["goal"] == goal and task["amendments"] == ["Wait, search for vLLM instead"]
        assert not task["completed"] and not task["next_action_plan"]
        assert task["observations"][-1]["completed"] == ["Opened the encyclopedia"]
        assert task["observations"][-1]["revision"] == 1
        assert task["revision"] == 2 and not task["remaining"]
        assert "unknown" in task["last_device_result"]
        assert not any(m["role"] in ("tool", "assistant") for m in d.requests[-1]["messages"])
        await d.receipt("old")
        assert d.s.waiting == "new" and not d.s.execution.history
        await d.frame(True)
        assert "Stop" in (await d.done())["output"][0]["content"][0]["text"]
        assert not d.s.waiting and d.s.tasks.current is None
        await d.frame(True)
        assert (await d.done())["metadata"]["effect"] == "clarify"
        await d.close()

    asyncio.run(run())


@pytest.mark.parametrize("mode", ["revise", "resume", "action", "manual"])
def test_interrupt_during_inference_never_releases_a_superseded_action(mode):
    async def run():
        started = asyncio.Event()

        async def late():
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                return call(cid="stale")

        d = Dialogue(say("Original request"), late, say("New request", mode if mode != "manual" else "resume"))
        if mode != "manual":
            d.script.append(call(cid="fresh"))
        await d.frame(True)
        await asyncio.wait_for(started.wait(), 1)
        await d.s.recognition
        if mode == "manual":
            await d.s.receive(dict(type="input.clear"))
        await d.frame(True)
        result = await d.done()
        if mode == "manual":
            assert result["metadata"]["effect"] == "clarify"
        else:
            assert result["output"][0]["call_id"] == "fresh"
            task = task_in(d.requests[-1])
            assert task["goal"] == ("New request" if mode == "action" else "Original request")
            assert task["revision"] == (1 if mode == "action" else 2)
        assert "stale" not in str(d.sent)
        await d.close()

    asyncio.run(run())


@pytest.mark.parametrize("mode", ["continue", "interrupt", "timeout", "limit"])
def test_wait_requires_new_frame_and_is_revocable(mode):
    async def run():
        d = Dialogue(say("Wait for the screen to load"), dict(decision="wait"))
        if mode == "timeout":
            d.s.FRAME_TIMEOUT = 0.02
        await d.frame(True)
        await asyncio.wait_for(d.wait_decided.wait(), 1)
        assert not d.s.waiting and d.events.empty()
        if mode == "continue":
            d.script.append(call())
            await d.frame()
            assert (await d.done())["output"][0]["call_id"] == "same"
            assert d.sent[-2]["frame_id"] == "v2"
        elif mode == "interrupt":
            d.script.append(say("Cancel", "stop"))
            await d.frame(True)
            assert (await d.done())["output"][0]["type"] == "message" and not d.s.tasks.current
        elif mode == "limit":
            for _ in range(2):
                d.script.append(dict(decision="wait"))
                d.wait_decided.clear()
                await d.frame()
                await asyncio.wait_for(d.wait_decided.wait(), 1)
            assert (await d.done())["metadata"]["effect"] == "wait_limit"
        else:
            assert (await d.done())["metadata"]["effect"] == "missing_frame"
        await d.close()

    asyncio.run(run())


@pytest.mark.parametrize("mode", ["ask", "reclassify", "visible", "unclear", "retry", "question_tool"])
def test_control_decisions(mode):
    async def run():
        if mode == "ask":
            d = Dialogue(say("Please open"), dict(decision="ask", question="Which file should I open?"))
        elif mode == "reclassify":
            d = Dialogue(say("Could you open the editor for me?", "question"), dict(decision="action_request"), call())
        elif mode == "question_tool":
            d = Dialogue(say("How do I open the editor?", "question"), call())
        else:
            state = {"visible": "met", "unclear": "unclear", "retry": "continue"}[mode]
            d = Dialogue(
                say("Open the editor"),
                dict(decision="finish"),
                dict(state=state, evidence="visible window", completed=["editor visible"], remaining=[]),
            )
            if mode == "retry":
                d.script.append(call())
        await d.frame(True)
        result = await d.done()
        if mode in ("visible", "unclear", "retry"):
            assert "tools" not in d.requests[2] and "finish" not in str(d.requests[2]["messages"][-1])
        if mode in ("question_tool", "reclassify"):
            assert "tools" not in d.requests[1]
        if mode in ("reclassify", "retry"):
            assert d.requests[-1]["tools"] and result["output"][0]["type"] == "function_call"
        else:
            assert not d.s.waiting
            reply = result["output"][0]["content"][0]["text"]
            assert "No action taken" in reply
            if mode == "ask":
                assert "Which file should I open" in reply
            if mode == "unclear":
                assert result["metadata"]["effect"] == "unverified"
            if mode == "visible":
                assert "visible window" in reply and d.s.tasks.current is None
        await d.close()

    asyncio.run(run())


@pytest.mark.parametrize("mode", ["revise", "stop", "manual"])
def test_new_speech_before_first_transcript_finishes(mode):
    async def run():
        hearing, release = asyncio.Event(), asyncio.Event()

        async def slow_transcription():
            hearing.set()
            await release.wait()
            return say("Search for SGLang and read the first paragraph")

        d = Dialogue(
            slow_transcription,
            say("Search for vLLM instead" if mode != "stop" else "Stop", "revise" if mode != "stop" else "stop"),
        )
        await d.frame(True)
        await asyncio.wait_for(hearing.wait(), 1)
        if mode == "manual":
            await d.s.receive(dict(type="input.clear"))
        await d.frame(True)
        if mode == "revise":
            d.script.append(call(cid="fresh"))
            release.set()
            output = (await d.done())["output"][0]
            assert output.get("call_id") == "fresh"
            task = task_in(d.requests[-1])
            assert task["goal"] == "Search for SGLang and read the first paragraph" and task["amendments"] == [
                "Search for vLLM instead"
            ]
        else:
            assert (await d.done())["output"][0]["type"] == "message"
            release.set()
            await asyncio.gather(*d.s.transcripts)
            assert d.s.tasks.current is None
        await d.close()

    asyncio.run(run())


@pytest.mark.parametrize("verdict,expected", [("met", "matched"), ("continue", "step_limit")])
def test_last_allowed_action_gets_read_only_review(compositor, verdict, expected):
    async def run():
        d = Dialogue(
            say("Open the app"),
            call(),
            dict(state=verdict, evidence="Observed the foreground app", completed=["Example visible"], remaining=[]),
        )
        d.s.MAX_STEPS = 1
        await d.frame(True)
        await d.done()
        await d.receipt("same")
        assert d.events.empty()
        await d.frame()
        result = await d.done()
        assert result["metadata"]["task_state"] == expected
        assert result["metadata"]["feedback_consumed"] == 1
        assert "tools" not in d.requests[-1] and not d.s.waiting
        await d.close()

    asyncio.run(run())


def test_stale_focus_during_decision_requires_new_reasoning():
    async def run():
        pending, release = asyncio.Event(), asyncio.Event()

        async def old_call():
            pending.set()
            await release.wait()
            return call("type_text", cid="stale", text="hello")

        d = Dialogue(
            say("Type in the current field"), old_call, dict(decision="ask", question="Window switched. Continue?")
        )
        await d.frame(True)
        await asyncio.wait_for(pending.wait(), 1)
        d.app = "Other"
        await d.frame()
        release.set()
        result = await d.done()
        assert result["output"][0]["type"] == "message"
        assert "stale" not in str(d.sent)
        await d.close()

    asyncio.run(run())


@pytest.mark.parametrize("mode", ["backchannel", "manual", "pause"])
def test_acknowledgement_requires_new_frame_and_cannot_resume_takeover(mode):
    async def run():
        d = Dialogue(say("Open the app"), dict(decision="wait"))
        await d.frame(True)
        await asyncio.wait_for(d.wait_decided.wait(), 1)
        await d.s.recognition
        if mode == "manual":
            await d.s.receive(dict(type="input.clear"))
        if mode == "pause":
            d.script.append(say("Pause for now", "pause"))
        else:
            d.script.append(dict(kind="noise", intent="backchannel", text="Uh-huh"))
        await d.frame(True)
        await asyncio.wait_for(d.s.recognition, 1)
        await asyncio.sleep(0)
        if mode == "pause":
            assert "Paused" in (await d.done())["output"][0]["content"][0]["text"]
            assert d.s.tasks.current.paused
            d.script.extend([say("Continue", "resume"), call()])
            await d.frame(True)
            assert (await d.done())["output"][0]["call_id"] == "same"
        elif mode == "manual":
            assert not d.s.tasks.current and not d.s.waiting
        else:
            assert not d.s.waiting and d.events.empty()
            d.script.append(call(cid="reconsidered"))
            await d.frame()
            result = await d.done()
            assert result["output"][0]["call_id"] == "reconsidered"
            assert d.sent[-2]["frame_id"] == "v3"
            assert task_in(d.requests[-1])["goal"] == "Open the app"
        await d.close()

    asyncio.run(run())


@pytest.mark.parametrize("late", ["missing", "observed", "not_started"])
def test_resume_never_replays_an_uncertain_effect(late):
    async def run():
        d = Dialogue(say("Open the app"), call(), say("Paused", "pause"), say("Continue", "resume"), call(cid="retry"))
        await d.frame(True)
        await d.done()
        await d.frame(True)
        await d.done()
        if late == "observed":
            await d.receipt("same")
        if late == "not_started":
            failure = dict(status="error", phase="not_started", side_effects="none", evidence="failed")
            item = dict(type="function_call_output", call_id="same", output=json.dumps(failure))
            await d.s.receive(dict(type="conversation.item.create", item=item))
        assert d.s.tasks.current.paused and not d.s.waiting
        await d.frame(True)
        result = await d.done()
        if late == "not_started":
            assert d.s.waiting == "retry"
        else:
            assert result["metadata"]["effect"] == "uncertain_replay" and not d.s.waiting
        if late != "missing":
            assert late in task_in(d.requests[-1])["late_results"][0]
        await d.close()

    asyncio.run(run())


def test_action_identity_validates_before_normalizing():
    from apps.vlive.core.desktop.effects import Step, effect_key
    from apps.vlive.core.tool_protocol import Dispatch, Receipt

    original = call("click", x=100, y=200)["tool_calls"][0]
    step = Step(original, Receipt(Dispatch.POSTED, None, ""), "")
    reordered = dict(name="click", arguments='{"y":200, "x":100}')
    assert step.matches(reordered)
    assert effect_key(original["function"]) == effect_key(reordered)
    assert len(effect_key(reordered)) == 32
    assert not step.matches(dict(reordered, name="double_click"))
    assert not step.matches(dict(reordered, arguments='{"x":101,"y":200}'))
    for invalid in ('{"x":0,"x":100,"y":200}', "not json", "[]"):
        with pytest.raises(ValueError):
            step.matches(dict(reordered, arguments=invalid))


def test_long_history_keeps_paired_suffix_and_failure_facts():
    from apps.vlive.backends.single_model.adapters.protocol import ModelInput
    from apps.vlive.backends.single_model.adapters.qwen import user_parts
    from apps.vlive.core.desktop.effects import Step
    from apps.vlive.core.tool_protocol import Dispatch, Receipt

    failure = Receipt(Dispatch.NOT_STARTED, "failed", "missing", "unavailable")
    steps = tuple(Step(call(cid=str(i))["tool_calls"][0], failure, "x" * 4000) for i in range(12))
    messages = user_parts(ModelInput(b"", "", None, [], steps, []), {}, {"type": "audio"})
    notes = json.loads(messages[0]["content"][1]["text"])["receipts"]
    assert len(notes) == 10 and notes[0]["failure"] == "unavailable"
    assert [m["tool_call_id"] for m in messages if m["role"] == "tool"] == ["10", "11"]
    assert [m["tool_calls"][0]["id"] for m in messages if m["role"] == "assistant"] == ["10", "11"]


def test_new_device_fact_invalidates_pending_revision():
    async def run():
        async def obsolete():
            await d.receipt("first")
            return call("type_text", "stale", text="before")

        d = Dialogue(
            say("Open the app"),
            call(cid="first"),
            say("Type text instead", "revise"),
            obsolete,
            call("type_text", "fresh", text="after"),
        )
        await d.frame(True)
        await d.done()
        await d.frame(True)
        assert (await d.done())["output"][0]["call_id"] == "fresh"
        assert not task_in(d.requests[-2])["late_results"]
        assert "observed" in task_in(d.requests[-1])["late_results"][0]
        await d.close()

    asyncio.run(run())


def test_relative_move_can_repeat_from_confirmed_new_space(compositor):
    async def run():
        move = call("switch_desktop", direction="right")
        d = Dialogue(say("Switch two spaces"), move, dict(state="continue", evidence="Moved only once"), move)
        d.s.declarations["switch_desktop"] = dict(name="switch_desktop")
        d.s.tools.append(dict(type="function", function=d.s.declarations["switch_desktop"]))
        await d.frame(True)
        await d.done()
        item = dict(type="function_call_output", call_id="same", output='{"status":"ok","evidence":"space_changed"}')
        await d.s.receive(dict(type="conversation.item.create", item=item))
        await d.frame()
        second = (await d.done())["output"][0]
        assert second["name"] == "switch_desktop" and second["call_id"] != "same"
        assert d.sent[-2]["frame_id"] == "v2"
        await d.close()

    asyncio.run(run())


def test_revision_keeps_control_examples_out_of_native_call_prompt():
    async def run():
        d = Dialogue(
            say("Open app Alpha"),
            call(name="open_app", cid="old"),
            say("Switch to app Beta", "revise"),
            dict(decision="open_app", arguments={"name": "Beta"}),
            dict(decision="ask", question="What is the full name of app Beta?"),
        )
        await d.frame(True)
        await d.done()
        await d.frame(True)
        reply = await d.done()
        first, fallback = d.requests[-2:]
        assert first["tool_choice"] == "auto" and first["tools"] == fallback["tools"]
        assert task_in(first)["amendments"] == ["Switch to app Beta"]
        assert '"decision"' not in first["messages"][0]["content"]
        assert '"decision":"ask"' in fallback["messages"][0]["content"]
        assert reply["output"][0]["type"] == "message" and not d.s.waiting
        assert "full name" in reply["output"][0]["content"][0]["text"]
        await d.close()

    asyncio.run(run())


@pytest.mark.parametrize("kind,intent", [("fragment", "context"), ("question", "question"), ("request", "context")])
def test_feedback_and_history_questions_cannot_authorize_actions(kind, intent):
    async def run():
        d = Dialogue(
            dict(text="Please record the message about incomplete speech", kind=kind, intent=intent),
            *([call()] if intent == "question" else []),
        )
        await d.frame(True)
        result = await d.done()
        assert "tools" not in d.requests[-1]
        assert result["output"][0]["type"] == "message" and not d.s.waiting
        assert "Incomplete speech" not in str(result)
        await d.close()

    asyncio.run(run())


@pytest.mark.parametrize("clear", [True, False])
def test_adjacent_speech_requires_continuation_and_live_context(clear):
    async def run():
        d = Dialogue(
            dict(text="Enter the URL", kind="fragment"),
            dict(text="example dot com", intent="complete"),
            *([] if clear else [call("type_text", text="example.com")]),
        )
        await d.frame(True)
        assert (await d.done())["output"][0]["type"] == "message"
        if clear:
            await d.s.receive(dict(type="input.clear"))
        await d.frame(True)
        output = (await d.done())["output"][0]
        if clear:
            assert output["type"] == "message" and not d.s.waiting
        else:
            assert output["name"] == "type_text"
            assert task_in(d.requests[-1])["goal"] == "Enter the URL example dot com"
        await d.close()

    asyncio.run(run())


def test_zero_step_review_cannot_report_execution():
    async def run():
        d = Dialogue(
            say("Create a document"),
            dict(decision="finish"),
            dict(state="met", evidence="Home page visible, goal achieved", completed=["Home visible"], remaining=[]),
        )
        await d.frame(True)
        result = await d.done()
        assert result["metadata"]["task_state"] == "unconfirmed"
        assert result["metadata"]["device_phase"] == "not_started"
        assert "goal achieved" not in str(result)
        await d.close()

    asyncio.run(run())


def test_late_asr_can_complete_suffix_without_blocking_stop():
    async def run():
        entered, release = asyncio.Event(), asyncio.Event()

        async def first():
            entered.set()
            await release.wait()
            return say("Enter the URL")

        async def suffix():
            release.set()
            await asyncio.sleep(0)
            return dict(text="an address", intent="fragment")

        d = Dialogue(first, suffix, dict(text="an address", intent="complete"), call("type_text", text="example.org"))
        await d.frame(True)
        await asyncio.wait_for(entered.wait(), 1)
        await d.frame(True)
        item = (await d.done())["output"][0]
        assert item["name"] == "type_text"
        assert task_in(d.requests[-1])["goal"] == "Enter the URL an address"
        await d.close()

    asyncio.run(run())


def test_recall_uses_only_prior_instruction_without_reauthorizing():
    async def run():
        d = Dialogue(dict(text="What was the last command?", intent="recall"))
        d.s.memory.record(-3, text="Open the editor", kind="request", intent="action")
        d.s.memory.record(-2, text="Why has it not run yet?", kind="request", intent="question")
        d.s.memory.record(-1, text="This message is wrong", kind="request", intent="context")
        await d.frame(True)
        output = (await d.done())["output"][0]
        assert output["type"] == "message" and "Open the editor" in output["content"][0]["text"]
        assert len(d.requests) == 1 and not d.s.waiting
        await d.close()

    asyncio.run(run())


@pytest.mark.parametrize(
    "audit, expected", [("unclear", "unconfirmed"), ("continue", "unconfirmed"), ("met", "matched")]
)
def test_text_completion_needs_fresh_goal_evidence(compositor, audit, expected):
    from apps.vlive.backends.single_model.adapters.protocol import ModelInput
    from apps.vlive.backends.single_model.tasks.state import TaskState
    from apps.vlive.core.desktop.evidence import ActionEvidence, Effect

    async def run():
        goal = "Write a Python function for vector addition"
        result = dict(state="met", evidence="actor_claim", completed=["heading"], remaining=[])
        complete = audit == "met"
        d = Dialogue(
            result,
            dict(
                state=audit,
                evidence="addition visible" if complete else "only a heading",
                completed=["pairwise addition"] if complete else ["heading"],
                remaining=[] if complete else ["function body"],
            ),
        )
        request = ModelInput(
            bytes(640),
            "latest",
            None,
            [{"note": "old_claim"}],
            (),
            [],
            task=TaskState(1, 1, goal, amendments=("Use zip",), evidence="old_progress"),
        )
        review = await QwenAdapter(d.infer).review(
            request, ActionEvidence("r", "v1", "before", "type_text"), Effect.CHANGED
        )
        assert review.state == expected
        body = d.requests[-1]
        assert len(d.requests) == 2 and "tools" not in body
        assert all(item in str(body) for item in (goal, "Use zip", "latest"))
        assert all(item not in str(body) for item in ("old_claim", "old_progress", "actor_claim", "heading_claim"))
        await d.close()

    asyncio.run(run())


def test_heading_only_cannot_complete_when_audit_disagrees(monkeypatch, compositor):
    from apps.vlive.core.desktop.evidence import ActionEvidence, Effect

    monkeypatch.setattr(ActionEvidence, "compare", lambda self, after: Effect.CHANGED)

    async def run():
        d = Dialogue(
            say("Write a Python vector addition function"),
            call("type_text", text="# Vector addition"),
            dict(state="met", evidence="Claimed success", completed=["Title present"], remaining=[]),
            dict(state="unclear", evidence="Only heading", completed=["Title present"], remaining=["Function body"]),
        )
        await d.frame(True)
        assert (await d.done())["output"][0]["name"] == "type_text"
        item = dict(type="function_call_output", call_id="same", output='{"status":"ok","evidence":"posted"}')
        await d.s.receive(dict(type="conversation.item.create", item=item))
        await d.frame()
        result = await d.done()
        assert result["metadata"]["task_state"] == "unconfirmed"
        assert result["metadata"]["feedback_consumed"] == 1
        assert len(d.requests) == 4 and "Claimed success" not in str(result)
        await d.close()

    asyncio.run(run())


def test_screenshot_decision_omits_unbound_element_operations():
    from apps.vlive.backends.single_model.adapters.protocol import ModelInput

    async def run():
        tools = [dict(type="function", function=dict(name=n)) for n in ("focus_element", "key", "type_text")]
        d = Dialogue(call("key", key="CMD+A"))
        request = ModelInput(bytes(640), "screen", None, [], (), tools, intent="revise")
        await QwenAdapter(d.infer).decide(request)
        assert [t["function"]["name"] for t in d.requests[0]["tools"]] == ["key", "type_text"]
        assert len(request.tools) == 3
        await d.close()

    asyncio.run(run())


@pytest.mark.parametrize("length", [0, 5, None])
def test_revision_checks_current_field_without_giving_the_reader_tools(length):
    from apps.vlive.backends.single_model.adapters.protocol import ModelInput
    from apps.vlive.backends.single_model.tasks.state import TaskState
    from apps.vlive.core.desktop.state import DesktopState

    async def run():
        tools = [dict(type="function", function=dict(name=n)) for n in ("key", "type_text")]
        task = TaskState(1, 2, "Original instruction", amendments=("Corrected input",))
        ui = DesktopState("Example", "field", (), length=length) if length is not None else None
        request = ModelInput(bytes(640), "latest", ui, [], (), tools, intent="revise", task=task)
        d = Dialogue(*([dict(empty=True)] if ui is None else []), call("type_text", text="new"))
        await QwenAdapter(d.infer).decide(request)
        if ui is None:
            check, _ = d.requests
            assert "tools" not in check and "latest" in str(check)
            assert task.goal not in str(check) and "input_audio" not in str(check)
        assert ("focused input is empty" in str(d.requests[-1])) == (length in (0, None))
        await d.close()

    asyncio.run(run())


def test_initial_speech_distinguishes_self_correction_from_amending_a_task():
    from apps.vlive.backends.single_model.adapters.base import SessionModel

    async def run():
        d = Dialogue(say("Type red, actually blue"), say("Actually blue", "revise"))
        model = SessionModel(QwenAdapter(d.infer))
        await model.transcribe(bytes(640), True, "", has_task=False)
        await model.transcribe(bytes(640), True, "", has_task=True)
        first, amendment = (body["messages"][0]["content"] for body in d.requests)
        assert "SAME recording" in first and "SAME recording" not in amendment
        await d.close()

    asyncio.run(run())


def field(**updates):
    return dict(
        dict(
            window_token="w" * 24,
            focus_token="f" * 24,
            focus_known=True,
            role="field",
            length=5,
            selection_start=1,
            selection=2,
        ),
        **updates,
    )


@pytest.mark.parametrize("start,count,mode", [(1, 0, "insert"), (1, 2, "replace_selection"), (0, 5, "replace_field")])
def test_edit_contract_tracks_target_and_utf16(start, count, mode):
    from dataclasses import replace

    from apps.vlive.core.desktop.contract import ActionContract
    from apps.vlive.core.desktop.state import DesktopState

    ui = DesktopState.read(dict(app="A", **field(selection_start=start, selection=count)))
    item = call("type_text", text="\u4e2d😀", mode=mode)["tool_calls"][0]
    bound, contract = ActionContract.bind(item, ui)
    assert json.loads(bound["function"]["arguments"]) == {"text": "\u4e2d😀"}
    after = replace(ui, selection_start=start + 3, selection=0, length=5 - count + 3)
    assert contract.satisfied(after)
    assert not contract.satisfied(replace(after, focus_token="x" * 24))
    assert not contract.satisfied(replace(after, selection_start=start + 2))
    with pytest.raises(ValueError, match="mode"):
        ActionContract.bind(call("type_text", text="x", mode="wrong")["tool_calls"][0], ui)


@pytest.mark.parametrize("lost", ["timeout", "window", "interrupt", "recover"])
def test_unknown_focus_never_replays_old_text(lost):
    async def run():
        d = Dialogue(say("write x"), call("type_text", text="old"))
        d.s.FRAME_TIMEOUT = 0.08
        await d.frame(True, **field(focus_known=False))

        async def waiting():
            while not d.s.execution.focus_waited:
                await asyncio.sleep(0)

        await asyncio.wait_for(waiting(), 1)
        assert not d.s.waiting
        if lost == "interrupt":
            await d.s.clear_input()
        elif lost == "recover":
            d.script.append(call("type_text", text="x", mode="replace_selection"))
            await d.frame(**field())
            action = (await d.done())["output"][0]
            assert json.loads(action["arguments"]) == {"text": "x"}
            assert d.sent[-2]["frame_id"] == "v2"
        else:
            if lost == "window":
                await d.frame(**field(window_token="z" * 24))
            assert (await d.done())["metadata"]["task_state"] == "blocked"
        await d.close()

    asyncio.run(run())


@pytest.mark.parametrize("linked", [True, False])
def test_post_action_link_must_match_before_commit(compositor, linked):
    async def run():
        d = Dialogue(say("open Example"), call())
        d.s.FRAME_TIMEOUT = 0.06
        await d.frame(True, link="")
        first = await d.done()
        await d.receipt(first["output"][0]["call_id"])
        await d.frame(link="stale")
        await d.frame()
        if linked:
            d.script.append(dict(state="met", evidence="Example frontmost", completed=["opened"], remaining=[]))
            await d.frame(link=first["id"])
        result = (await d.done())["metadata"]
        assert result["task_state"] == ("matched" if linked else "missing_frame")
        assert (d.s.tasks.current is None) == linked
        await d.close()

    asyncio.run(run())


def test_long_command_has_one_goal_and_no_silence_only_asr():
    async def run():
        for size in (1500, 1506):
            d = Dialogue()
            d.script.extend(
                [say("open Example")]
                if size == 1500
                else [dict(text="open"), dict(text="Example"), dict(intent="action")]
            )
            d.script.append(call())
            await d.frame()
            pcm = bytes([0, 3]) * 320 * size + bytes(640 * 16)
            await d.s.receive(
                dict(type="input_audio_buffer.append", event_id=f"a{size + 16}", audio=base64.b64encode(pcm))
            )
            await d.done()
            assert d.s.tasks.current.goal == "open Example"
            assert d.s.tasks.current.packet == size
            assert len([e for e in d.sent if e["type"].endswith("transcription.completed")]) == 1
            await d.close()

    asyncio.run(run())


def test_interruption_remembers_earlier_edits_but_allows_a_different_target():
    from dataclasses import replace

    from apps.vlive.backends.single_model.session.interruption import Execution, TaskOwner
    from apps.vlive.backends.single_model.tasks.state import TaskState
    from apps.vlive.core.desktop.effects import Step, effect_key
    from apps.vlive.core.desktop.state import DesktopState
    from apps.vlive.core.tool_protocol import Dispatch, Receipt

    ui = DesktopState.read(dict(app="A", **field()))
    edit = call("type_text", text="one")["tool_calls"][0]
    click = call("click", x=1, y=1)["tool_calls"][0]
    key = effect_key(edit["function"], ui)
    task = TaskState(1, 1, "edit both")
    owner = TaskOwner(current=task)
    posted = Receipt(Dispatch.POSTED, "posted", "")
    owner.remember_effects(Execution(history=[Step(edit, posted, "", key), Step(click, posted, "")], call=click))
    assert owner.effects.blocks(task.origin, key)
    assert not owner.effects.blocks(task.origin, effect_key(edit["function"], replace(ui, focus_token="b" * 24)))


@pytest.mark.parametrize("outcome", ["wrong_length", "wrong_field", "partial", "settled"])
def test_range_must_settle_before_content_review(monkeypatch, compositor, outcome):
    from apps.vlive.core.desktop.actions import receipt
    from apps.vlive.core.desktop.evidence import ActionEvidence, Effect

    monkeypatch.setattr(ActionEvidence, "compare", lambda *_: Effect.CHANGED)

    async def run():
        d = Dialogue(say("replace selection with x"), call("type_text", text="x", mode="replace_selection"))
        d.s.CHANGE_TIMEOUT = 0.08
        await d.frame(True, link="", **field())
        first = await d.done()
        action = first["output"][0]
        assert json.loads(action["arguments"]) == {"text": "x"}
        output = receipt("failed", "partial_input") if outcome == "partial" else receipt("posted")
        item = dict(type="function_call_output", call_id=action["call_id"], output=output)
        await d.s.receive(dict(type="conversation.item.create", item=item))
        if outcome != "partial":
            after = field(length=4, selection_start=2, selection=0)
            if outcome == "wrong_field":
                after["focus_token"] = "z" * 24
            else:
                after["length"] = 3
            await d.frame(link=first["id"], **after)
            if outcome == "settled":
                result = dict(state="met", evidence="x in selection", completed=["replaced"], remaining=[])
                d.script.extend([result, result])
                await d.frame(link=first["id"], **field(length=4, selection_start=2, selection=0))
        meta = (await d.done())["metadata"]
        assert meta["task_state"] == {"partial": "rejected", "settled": "matched"}.get(outcome, "unconfirmed")
        assert len(d.requests) == (4 if outcome == "settled" else 2)
        await d.close()

    asyncio.run(run())


def draft_plan():
    return dict(
        changes=[
            dict(quote="set title", outcome="Title updated", replaces=0),
            dict(quote="save draft", outcome="Draft saved", replaces=0),
        ],
        constraints=["never publish"],
    )


def test_multistep_plan_before_dispatch_and_revise():
    async def run():
        goal = "set title red, save draft, never publish"
        d = Dialogue(
            say(goal, "multi_step"),
            draft_plan(),
            call("click", x=4, y=5),
            say("make it blue", "revise"),
            dict(changes=[dict(quote="blue", outcome="Blue title", replaces=1)], constraints=[]),
            call("click", cid="new", x=1, y=2),
        )
        await d.frame(True)
        await d.done()
        assert "tools" not in d.requests[1]
        assert d.requests[1]["response_format"]["json_schema"]["name"] == "task_plan"
        assert len(task_in(d.requests[2])["plan"]["requirements"]) == 2
        await d.frame(True)
        assert (await d.done())["output"][0]["call_id"] == "new"
        plan = task_in(d.requests[-1])["plan"]
        assert [r["outcome"] for r in plan["requirements"]] == ["Blue title", "Draft saved"]
        assert plan["constraints"] == ["never publish"]
        assert not any("needs_plan" in e for e in d.sent)
        await d.close()

    asyncio.run(run())


def test_planner_cannot_execute_or_outlive_interruption():
    async def run():
        started = asyncio.Event()

        async def slow():
            started.set()
            await asyncio.Event().wait()

        d = Dialogue(say("set title and save", "multi_step"), slow, say("stop", "stop"))
        await d.frame(True)
        await asyncio.wait_for(started.wait(), 1)
        await d.frame(True)
        assert (await d.done())["output"][0]["type"] == "message"
        assert not d.s.waiting and d.s.tasks.current is None
        await d.close()
        d = Dialogue(say("save draft", "multi_step"), call())
        await d.frame(True)
        assert (await d.done())["metadata"]["task_state"] == "blocked"
        assert not d.s.waiting
        await d.close()

    asyncio.run(run())


@pytest.mark.parametrize(
    "basis,expected", [("affordance", "unconfirmed"), ("observed", "matched"), ("unmet", "continue")]
)
def test_multistep_final_audit_is_blind_and_can_resume(compositor, basis, expected):
    async def run():
        goal = "set title red, save draft, never publish"
        d = Dialogue(
            say(goal, "multi_step"),
            draft_plan(),
            call(),
            dict(state="met", evidence="actor_claim", completed=["everything"], remaining=[]),
            dict(
                coverage=True,
                result_1=dict(basis="observed", evidence="red title"),
                result_2=dict(
                    basis=basis,
                    evidence={
                        "affordance": "Save button visible",
                        "observed": "Draft saved",
                        "unmet": "Unsaved changes",
                    }[basis],
                ),
                limit_1=dict(basis="observed", evidence="Private draft"),
            ),
        )
        if expected == "continue":
            d.script.append(call("click", cid="save", x=42, y=2))
        await d.frame(True, link="")
        first = await d.done()
        await d.receipt(first["output"][0]["call_id"])
        await d.frame(link=first["id"])
        result = await d.done()
        audit = d.requests[4]
        assert audit["response_format"]["json_schema"]["name"] == "task_evidence"
        assert "tools" not in audit and "actor_claim" not in json.dumps(audit) and "open_app" not in json.dumps(audit)
        if expected == "continue":
            assert result["output"][0]["call_id"] == "save"
            assert task_in(d.requests[-1])["remaining"] == ["Draft saved"]
        else:
            assert result["metadata"]["task_state"] == expected
            assert (d.s.tasks.current is None) == (expected == "matched")
        await d.close()

    asyncio.run(run())


def test_late_receipt_cannot_release_another_pending_effect():
    from apps.vlive.core.desktop.effects import InterruptedEffects, effect_key
    from apps.vlive.core.tool_protocol import AwaitReceipt

    key = effect_key(call("type_text", text="\u5b57")["tool_calls"][0]["function"])
    guard = InterruptedEffects()
    for cid in ("first", "second"):
        guard.remember(1, [], AwaitReceipt(cid, "type_text", "posted", None), key)
    output = json.dumps(dict(status="error", phase="not_started", evidence="failed", side_effects="none"))
    first = dict(call_id="first", output=output)
    assert guard.settle(2, first) is None and guard.blocks(1, key)
    assert guard.settle(1, first) and guard.blocks(1, key)
    assert guard.settle(1, first) is None
    assert guard.settle(1, dict(call_id="second", output=output)) and not guard.blocks(1, key)


@pytest.mark.parametrize("key", ["CMD+W", "COMMAND+Q", "CMD+SHIFT+W", "CMD+A"])
def test_window_shortcuts_require_window_not_editor(key):
    async def run():
        d = Dialogue(say("close"), call("key", key=key))
        d.s.declarations["key"] = dict(name="key")
        d.s.tools.append(dict(type="function", function=d.s.declarations["key"]))
        d.s.FRAME_TIMEOUT = 0.03
        await d.frame(True, **field(focus_known=False))
        result = await d.done()
        if key in ("CMD+W", "COMMAND+Q"):
            assert result["output"][0]["name"] == "key"
        else:
            assert result["metadata"]["effect"] == "unknown_focus"
        await d.close()

    asyncio.run(run())


@pytest.mark.parametrize(
    "initial,intent,expected", [(False, "revise", "revise"), (True, "revise", "action"), (True, "multi_step", "action")]
)
def test_compound_speech_rechecks_routing_without_changing_words(initial, intent, expected):
    async def run():
        text = "Edit the title, save the draft, keep it private."
        d = Dialogue(say(text), dict(intent=intent))
        adapter = QwenAdapter(d.infer)
        result = await adapter.transcribe_context(bytes(640), True, "", initial=initial)
        assert result.text == text and result.intent == expected
        assert result.needs_plan == (intent == "multi_step")
        assert d.requests[1]["messages"][-1]["content"] == text
        assert "tools" not in d.requests[1]
        await d.close()

    asyncio.run(run())
