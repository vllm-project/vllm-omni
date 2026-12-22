# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Task verification with synthetic desktop frames and no device access."""

import asyncio
import base64
import io
import json

import pytest

pytest.importorskip("aiohttp")
pytest.importorskip("PIL")
from PIL import Image, ImageDraw

from apps.vlive.backends.single_model.adapters.qwen import decision, verdict
from apps.vlive.backends.single_model.gateway import create_session
from apps.vlive.core.desktop.evidence import ActionEvidence, Effect

pytestmark = [pytest.mark.cpu, pytest.mark.core_model]


def image(x=200, color="blue", quality=90):
    screen = Image.new("RGB", (400, 300), "white")
    draw = ImageDraw.Draw(screen)
    draw.rectangle((x - 20, 130, x + 20, 170), fill=color)
    out = io.BytesIO()
    screen.save(out, "JPEG", quality=quality)
    return base64.b64encode(out.getvalue()).decode()


@pytest.mark.parametrize(
    "post,effect",
    [
        (image(quality=72), Effect.UNCHANGED),
        (image(color="green"), Effect.CHANGED),
        ("corrupt", Effect.UNREADABLE),
    ],
)
def test_pixel_evidence(post, effect):
    assert ActionEvidence("a", "v1", image(), "click", (500, 500)).compare(post) == effect


def test_missed_target():
    action = ActionEvidence("a", "v1", image(), "click", (80, 500))
    assert action.compare(image(color="green")) == Effect.UNRELATED


@pytest.mark.parametrize(
    "content", ["Done", '{"state":"met","evidence":""}', '{"state":"met","state":"met","evidence":"x"}']
)
def test_bad_verdict(content):
    with pytest.raises(ValueError):
        verdict(dict(finish_reason="stop", message=dict(content=content)))


async def arm(infer, point=(500, 500)):
    events: asyncio.Queue[dict] = asyncio.Queue()
    s = create_session(events.put, infer, [dict(function=dict(name="click"))])
    s.image = ("v1", image())
    s.frame_index = 1
    s.utterance.voice = 8
    s.utterance.quiet = 16
    s.SETTLE = 0
    s.CHANGE_TIMEOUT = 0.05
    s.FRAME_TIMEOUT = 0.1
    args = json.dumps(dict(x=point[0], y=point[1]))
    call = dict(id="op", function=dict(name="click", arguments=args))
    s.result = decision(dict(finish_reason="tool_calls", message=dict(tool_calls=[call]))), "v1"
    await s.publish()
    assert events.get_nowait()["type"] == "response.created"
    action = events.get_nowait()["response"]["id"]
    await acknowledge(s, "op")
    return s, events, action


async def acknowledge(s, cid):
    item = dict(type="function_call_output", call_id=cid, output='{"status":"ok","evidence":"posted"}')
    await s.accept(dict(type="conversation.item.create", item=item))


async def show(s, i, color):
    await s.receive(
        dict(type="input_audio_buffer.append", event_id="a20", frame_id=f"v{i}", video_frames=[image(color=color)])
    )


async def terminal(events):
    async with asyncio.timeout(2):  # type: ignore[attr-defined]
        assert (await events.get())["type"] == "response.created"
        assert (await events.get())["type"] == "response.output_text.delta"
        done = await events.get()
    assert done["type"] == "response.done" and events.empty()
    return done["response"]


@pytest.mark.parametrize("mode", ["missing", "same", "miss", "interrupt"])
def test_no_false_completion_or_blind_retry(mode):
    async def run():
        async def infer(body):
            pytest.fail("no action or review on insufficient evidence")

        s, events, action = await arm(infer, (80, 500) if mode == "miss" else (500, 500))
        if mode == "interrupt":
            await s.receive(dict(type="input.clear"))
            await show(s, 2, "green")
            await s.close()
            assert events.empty()
            return
        if mode != "missing":
            await show(s, 2, "green" if mode == "miss" else "blue")
        result = await terminal(events)
        meta = result["metadata"]
        assert meta["action_response"] == action
        assert meta["task_state"] == ("missing_frame" if mode == "missing" else "no_change")
        assert not s.execution.history and not s.follow and not s.waiting
        await s.close()

    asyncio.run(run())


@pytest.mark.parametrize("mode", ["met", "blocked", "malformed", "interrupt", "changed_again", "multi"])
def test_review_is_read_only_and_bound_to_last_action(monkeypatch, mode):
    async def run():
        reviewing = asyncio.Event()
        release = asyncio.Event()
        calls = []

        def review(action, after, audio, effect):
            assert action.jpeg != after and effect == Effect.CHANGED
            return dict(messages=[dict(content=[audio])])

        monkeypatch.setattr("apps.vlive.backends.single_model.adapters.qwen.review_request", review)

        async def infer(body):
            calls.append(body)
            if "tools" in body:
                if mode == "multi" and len(calls) == 1:
                    call = dict(id="op2", function=dict(name="click", arguments='{"x":500,"y":500}'))
                    return dict(finish_reason="tool_calls", message=dict(tool_calls=[call]))
                return dict(finish_reason="stop", message=dict(content="UNTRUSTED_SUCCESS"))
            assert "UNTRUSTED_SUCCESS" not in str(body)
            receipts = json.loads(body["messages"][-1]["content"][-1]["text"])["receipts"]
            assert len(receipts) == (2 if mode == "multi" else 1)
            assert all(r["phase"] == r["evidence"] == "posted" and r["tool"] == "click" for r in receipts)
            reviewing.set()
            await release.wait()
            state = "blocked" if mode == "blocked" else "met"
            text = (
                "bad"
                if mode == "malformed"
                else json.dumps(dict(state=state, evidence="visible label", completed=["label visible"], remaining=[]))
            )
            return dict(finish_reason="stop", message=dict(content=text))

        s, events, action = await arm(infer)
        await show(s, 2, "blue")
        await asyncio.sleep(0.01)
        await show(s, 3, "green")
        if mode == "multi":
            assert (await asyncio.wait_for(events.get(), 2))["type"] == "response.created"
            response = (await events.get())["response"]
            assert response["output"][0]["call_id"] == "op2"
            action = response["id"]
            await acknowledge(s, "op2")
            await show(s, 4, "red")
        await asyncio.wait_for(reviewing.wait(), 2)
        if mode == "interrupt":
            await s.receive(dict(type="input.clear"))
            release.set()
            await s.close()
            assert events.empty()
            return
        if mode == "changed_again":
            await show(s, 4, "red")
        release.set()
        result = await terminal(events)
        meta = result["metadata"]
        assert meta["action_response"] == action
        assert meta["steps"] == (2 if mode == "multi" else 1)
        assert meta["review_frame"] == ("v4" if mode == "multi" else "v3")
        assert meta["task_state"] == {"met": "matched", "multi": "matched", "blocked": "blocked"}.get(
            mode, "unconfirmed"
        )
        assert "UNTRUSTED_SUCCESS" not in str(result)
        await s.close()

    asyncio.run(run())


@pytest.mark.parametrize("key", ["CTRL+LEFT", "Control + Right", "⌃+LEFT", "LEFT", "CMD+RIGHT"])
def test_space_confirmation_matches_shortcut(key):
    from apps.vlive.core.tool_protocol import check_call, receipt_ok

    call = dict(id="a", function=dict(name="key", arguments=json.dumps(dict(key=key))))
    pending = check_call(call, {"key": {}})
    receipt = '{"status":"ok","evidence":"space_changed"}'
    if key in ("LEFT", "CMD+RIGHT"):
        with pytest.raises(ValueError):
            receipt_ok(receipt, pending)
    else:
        assert receipt_ok(receipt, pending)


def test_same_app_cannot_loop_after_os_confirmation():
    async def run():
        events: asyncio.Queue[dict] = asyncio.Queue()
        s = create_session(events.put, None, [dict(function=dict(name="open_app"))])
        call = dict(id="a", function=dict(name="open_app", arguments='{"name":"Example"}'))
        choice = dict(finish_reason="tool_calls", message=dict(tool_calls=[call]))
        s.image = ("v1", image())
        s.result = decision(choice), "v1"
        await s.publish()
        events.get_nowait()
        events.get_nowait()
        item = dict(type="function_call_output", call_id="a", output='{"status":"ok","evidence":"app_frontmost"}')
        await s.accept(dict(type="conversation.item.create", item=item))
        s.execution.effect = Effect.FRONTMOST
        s.result = decision(choice), "v2"
        await s.publish()
        assert (await terminal(events))["metadata"]["task_state"] == "repeated"
        await s.close()

    asyncio.run(run())


@pytest.mark.parametrize("mode", ["correct", "repeated", "reply", "interrupted"])
def test_missing_app_replans_only_once_after_fresh_frame(mode):
    async def run():
        events: asyncio.Queue[dict] = asyncio.Queue()
        requests = []

        def choice(cid, name):
            args = json.dumps({"name": name})
            call = dict(id=cid, function=dict(name="open_app", arguments=args))
            return dict(finish_reason="tool_calls", message=dict(tool_calls=[call]))

        async def infer(body):
            requests.append(body)
            if mode == "reply":
                return dict(finish_reason="stop", message=dict(content="success"))
            return choice("b", "Missing" if mode == "repeated" else "Editor")

        async def missing(cid):
            output = json.dumps(dict(status="error", evidence="failed", content="app_missing"))
            item = dict(type="function_call_output", call_id=cid, output=output)
            await s.receive(dict(type="conversation.item.create", item=item))

        s = create_session(events.put, infer, [dict(function=dict(name="open_app"))])
        s.image = ("v1", image())
        s.frame_index, s.utterance.voice, s.utterance.quiet = 1, 6, 16
        s.result = decision(choice("a", "Missing")), "v1"
        await s.publish()
        events.get_nowait()
        events.get_nowait()
        await missing("a")
        assert s.follow and not requests
        if mode == "interrupted":
            await s.receive(dict(type="input.clear"))
            await show(s, 2, "blue")
            await s.close()
            assert not requests and events.empty()
            return
        await show(s, 2, "blue")
        if mode == "correct":
            assert (await asyncio.wait_for(events.get(), 2))["frame_id"] == "v2"
            assert (await events.get())["response"]["output"][0]["call_id"] == "b"
            await missing("b")
        assert (await terminal(events))["metadata"]["task_state"] == "rejected"
        assert len(requests) == 1
        await s.close()

    asyncio.run(run())


@pytest.mark.parametrize("failure", ["invalid_target", "unsupported", "unavailable", "permission", "unknown"])
def test_recovery_requires_explicit_preflight_failure(failure):
    from apps.vlive.core.tool_protocol import AwaitReceipt, Dispatch, decode_receipt

    pending = AwaitReceipt("new", "extension", "posted", None)
    info = dict(status="error", evidence="failed", failure=failure, content="target is not available")
    assert not decode_receipt(json.dumps(info), pending).can_replan
    info["phase"] = "not_started"
    with pytest.raises(ValueError):
        decode_receipt(json.dumps(info), pending)
    info["side_effects"] = "none"
    receipt = decode_receipt(json.dumps(info), pending)
    assert receipt.phase == Dispatch.NOT_STARTED
    assert receipt.can_replan == (failure in ("invalid_target", "unsupported", "unavailable"))
    assert not receipt.accepted and receipt.detail == info["content"]
    with pytest.raises(ValueError):
        decode_receipt(json.dumps(dict(info, status="ok", evidence="posted")), pending)


@pytest.mark.parametrize(
    "extra",
    [
        {},
        {"completed": ["heading"]},
        {"completed": [], "remaining": []},
        {"remaining": ["still missing"]},
        {"next_action_plan": "another operation"},
        {"completed": "not a list"},
        {"completed": [None]},
        {"next_action_plan": {"tool": "click"}},
        {"remaining": [""]},
    ],
)
def test_malformed_or_unfinished_review_cannot_complete(extra):
    payload = dict(state="met", evidence="first step visible", **extra)
    with pytest.raises(ValueError):
        verdict(dict(finish_reason="stop", message=dict(content=json.dumps(payload))))


def test_legacy_continue_preserves_evidence_without_executable_authority():
    result = verdict(dict(finish_reason="stop", message=dict(content='{"state":"continue","evidence":"next field"}')))
    assert result.state == "continue" and result.text == "next field"
    assert not result.next_action_plan


def test_unrelated_ax_change_cannot_prove_pointer_success(monkeypatch):
    from apps.vlive.core.desktop.state import DesktopState

    def review(action, after, audio, effect):
        assert effect == Effect.UNRELATED
        return dict(messages=[dict(content=""), dict(content=[audio])])

    monkeypatch.setattr("apps.vlive.backends.single_model.adapters.qwen.review_request", review)

    async def run():
        async def infer(body):
            assert "tools" not in body
            return dict(finish_reason="stop", message=dict(content='{"state":"met","evidence":"UNRELATED_SUCCESS"}'))

        s, events, _ = await arm(infer, (80, 500))
        s.source_ui = DesktopState.read(dict(app="Editor"))
        await s.receive(
            dict(
                type="input_audio_buffer.append",
                event_id="a20",
                frame_id="v2",
                desktop_state=dict(app="Editor", role="field", length=0, selection=0),
                video_frames=[image(color="green")],
            )
        )
        result = await terminal(events)
        assert result["metadata"]["task_state"] == "unconfirmed"
        assert result["metadata"]["effect"] == "unrelated"
        assert "UNRELATED_SUCCESS" not in str(result)
        await s.close()

    asyncio.run(run())


def test_posted_text_is_not_replayed_on_a_fresh_frame():
    async def run():
        events: asyncio.Queue[dict] = asyncio.Queue()
        s = create_session(events.put, None, [dict(function=dict(name="type_text"))])
        fn = dict(name="type_text", arguments='{"text":"example"}')

        def proposal(cid):
            return decision(dict(finish_reason="tool_calls", message=dict(tool_calls=[dict(id=cid, function=fn)])))

        s.image = ("v1", image())
        s.result = proposal("first"), "v1"
        await s.publish()
        events.get_nowait()
        events.get_nowait()
        item = dict(type="function_call_output", call_id="first", output='{"status":"ok","evidence":"posted"}')
        await s.accept(dict(type="conversation.item.create", item=item))
        s.execution.effect = Effect.CHANGED
        s.image = ("v2", image(color="green"))
        s.result = proposal("second"), "v2"
        await s.publish()
        result = await terminal(events)
        assert result["metadata"]["task_state"] == "repeated"
        assert result["metadata"]["steps"] == 1
        await s.close()

    asyncio.run(run())


@pytest.mark.parametrize("missing_evidence", [False, True])
def test_screenshot_only_insertion_requires_review_before_another_action(monkeypatch, missing_evidence):
    async def run():
        requests = []

        async def infer(body):
            requests.append(body)
            assert "tools" not in body
            assert "evidence" in body["response_format"]["json_schema"]["schema"]["required"]
            result = dict(state="met", completed=["title"], remaining=[])
            if not missing_evidence:
                result["evidence"] = "The field shows the requested title."
            return dict(finish_reason="stop", message=dict(content=json.dumps(result)))

        from apps.vlive.backends.single_model.adapters.qwen import review_format

        monkeypatch.setattr(
            "apps.vlive.backends.single_model.adapters.qwen.review_request",
            lambda *args: dict(messages=[dict(content=[])], response_format=review_format()),
        )
        events: asyncio.Queue[dict] = asyncio.Queue()
        s = create_session(events.put, infer, [dict(function=dict(name="type_text"))])
        s.image = ("v1", image())
        s.frame_index = 1
        s.SETTLE = 0
        call = dict(id="op", function=dict(name="type_text", arguments='{"text":"example"}'))
        s.result = decision(dict(finish_reason="tool_calls", message=dict(tool_calls=[call]))), "v1"
        await s.publish()
        events.get_nowait()
        events.get_nowait()
        await acknowledge(s, "op")
        await show(s, 2, "green")
        result = await terminal(events)
        assert result["metadata"]["task_state"] == ("unconfirmed" if missing_evidence else "matched")
        assert len(requests) == (1 if missing_evidence else 2)
        await s.close()

    asyncio.run(run())


@pytest.mark.parametrize(
    "name, raw", [("move", '{"x":1001,"y":1}'), ("scroll", '{"lines":0}'), ("swipe", '{"direction":"bad"}')]
)
def test_gateway_and_device_reject_invalid_arguments(name, raw):
    from apps.vlive.core.desktop.actions import declarations, decode
    from apps.vlive.core.tool_protocol import check_call

    tools = {tool["name"]: tool for tool in declarations()}
    with pytest.raises(ValueError):
        check_call(dict(id="call", function=dict(name=name, arguments=raw)), tools)
    with pytest.raises(ValueError):
        decode(name, raw)
