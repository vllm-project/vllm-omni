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
from apps.vlive.backends.single_model.runtime import AgentSession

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

    async def frame(self, voice=False):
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
        assert task["completed"] == ["Opened the encyclopedia"] and not task["next_action_plan"]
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
            d = Dialogue(say("Open the editor"), dict(decision="finish"), dict(state=state, evidence="visible window"))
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
        d = Dialogue(say("Open the app"), call(), dict(state=verdict, evidence="Observed the foreground app"))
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
    from apps.vlive.backends.single_model.task_context import Step, effect_key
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
    from apps.vlive.backends.single_model.adapters.qwen import user_parts
    from apps.vlive.backends.single_model.task_context import ModelInput, Step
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
            dict(state="met", evidence="Home page visible, goal achieved"),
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
