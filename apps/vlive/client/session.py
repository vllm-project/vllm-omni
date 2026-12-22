# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Coordinate one live connection. All mutating operations share the UI event loop."""

import asyncio
import json
import time
from builtins import ExceptionGroup
from dataclasses import replace

from apps.vlive.client.control import Gate
from apps.vlive.core.desktop.accessibility import OPERATIONS
from apps.vlive.core.desktop.actions import receipt, require, window_shortcut
from apps.vlive.core.desktop.evidence import stable
from apps.vlive.core.desktop.state import DesktopState
from apps.vlive.core.device import ActivationError, Device, PartialInputError, UnavailableError
from vllm_omni.clients.duplex import ErrorEvent, wrap_event
from vllm_omni.clients.tool_calls import DuplexToolRunner

from .failures import retryable
from .media import Media
from .records import pipe_reply, trace
from .responses import Draft
from .transport import LiveClient

TURN_ERRORS = frozenset(
    {
        "input_unconfirmed",
        "solo_inference_failed",
        "invalid_tool_call",
        "desktop_tool_failed",
        "invalid_desktop_receipt",
    }
)


class Session:
    def __init__(self, endpoint, control, records, device: Device, display, previous=None):
        self.endpoint = endpoint
        self.records = records
        self.device = device
        self.display = display
        self.gate = Gate(control)
        self.wire = LiveClient(endpoint, control, records, previous)
        self.drafts = {}
        self.completed = set()
        self.seen = set()
        self.settled = set()
        self.worker = None
        self.current = None
        self.results = DuplexToolRunner(self.wire, {})
        self.media = None
        self.stopping = False
        self.manual_pause = False
        self.launch_failure = None

    def interrupt(self, manual=True):
        if not self.gate.active:
            return
        if manual and self.manual_pause and not self.gate.voice and not self.gate.ready:
            return
        self.manual_pause = manual
        self.gate.interrupt()
        self.launch_failure = None
        if self.media:
            self.media.force = True
        self.results.pending_continuations.clear()
        # A native task cancelled before its first instruction never enters
        # batch's cancellation handler. Let it notice the revoked epoch.
        if self.worker and (self.endpoint.gateway or self.current is not None) and not self.worker.cancelling():
            self.worker.cancel()
        if manual:
            if self.media and hasattr(self.media, "detected"):
                self.media.cleared_through = self.media.detected
            trace("takeover")
            self.display("You have control. Please repeat the command.")
            if self.endpoint.gateway:
                self.group.create_task(self.wire.send({"type": "input.clear"}))

    def stop(self):
        self.stopping = True
        self.gate.interrupt(stop=True)
        if self.worker and not self.worker.cancelling():
            self.worker.cancel()

    async def run(self):
        control = self.gate.enabled
        trace("start", mode="desktop" if control else "preview", trace_id=self.records.id)
        remove = None
        failure = None
        try:
            await self.wire.__aenter__()
            caps = self.wire.session_info["capabilities"]
            unit = self.endpoint.validate(caps, control=control)
            manual = caps.get("function_call_output_continuation") == "client_response_create"
            self.media = Media(self.device, self.wire, self.gate, self.endpoint.gateway, unit, self.interrupt)
            trace(
                "open",
                session=self.wire.session_id,
                implementation=caps["implementation_level"],
                runner_kv=caps.get("requires_model_runner_kv", False),
                native_turn=caps.get("supports_model_native_turn_policy", False),
            )
            trace(
                "plugin",
                id="prefix-gateway" if self.endpoint.gateway else "native-tools" if control else "native-observe",
                packets_per_unit=unit,
            )
            trace("transport", mode=caps["tool_mode"], continuation=manual, preview=not control)
            if self.wire.previous:
                trace("resumed", audio_offset=self.media.audio, generation=self.wire.ticket.generation)
            else:
                trace("session_sent", tools=[t["name"] for t in self.wire.config.options.get("tools", [])])
            self.display("Listening · Chat and control" if control else "Listening · Read only")
            async with asyncio.TaskGroup() as group:
                self.group = group
                if control:
                    remove = self.device.monitor(self.interrupt)
                group.create_task(self.media.stream())
                group.create_task(self.media.capture())
                if caps.get("supports_session_stats"):
                    group.create_task(self.pressure())
                async for event in self.wire:
                    if self.gate.active:
                        await self.receive(event)
                raise ConnectionError("Session ended")
        except Exception as exc:
            failure = exc
            raise
        finally:
            self.gate.interrupt(stop=True)
            resume = bool(failure is not None and retryable(failure) and not self.stopping and self.wire.ticket)
            trace("revoke", reason="stop" if self.stopping else "disconnect" if resume else "failure")
            try:
                try:
                    if remove:
                        remove()
                finally:
                    if resume or not self.wire.session_id:
                        await self.wire.detach()
                    else:
                        await self.wire.shutdown()
            except Exception as cleanup:
                if failure is not None:
                    raise ExceptionGroup("session and teardown", [failure, cleanup]) from None
                raise
            finally:
                trace("summary", frames=self.media.frames if self.media else 0)
                trace("closed", confirmed=self.wire.confirmed_closed)

    async def pressure(self):
        pacer = self.media.pacer
        while self.gate.active:
            await asyncio.sleep(3)
            if pacer.submitted - pacer.progress >= 4:
                try:
                    stats = await self.wire.get_session_stats(timeout_s=2)
                except TimeoutError:
                    continue
                seq = max(
                    (
                        c["seq"]
                        for t in stats.get("turns", [])
                        for c in t.get("chunks", [])
                        if any(s.get("stage_id") == 0 and s.get("spans") for s in c.get("stage_work", []))
                    ),
                    default=0,
                )
                pacer.advance(seq)
                trace("pressure", started_through=seq, estimated_pending=pacer.submitted - pacer.progress)

    async def receive(self, incoming):
        message = wrap_event(incoming) if isinstance(incoming, dict) else incoming
        event = message.raw
        kind = message.type
        response = event.get("response") or {}
        rid = message.response_id
        meta = response.get("metadata") or event.get("metadata") or {}
        packet = event.get("voice_packet")
        labels = ("model_listen", "model_turn_completed_without_output", "empty_input_unit")
        reason = meta.get("reason")
        source = (meta.get("vllm_omni") or {}).get("listen_source")
        trace(
            "receive",
            type=kind,
            response=rid,
            voice_packet=packet,
            status=response.get("status"),
            function_calls=sum(i.get("type") == "function_call" for i in response.get("output", [])),
            native_listen=meta.get("model_listen"),
            native_speak=meta.get("model_speak"),
            listen_reason=reason if reason in labels else "unknown",
            listen_source=source if source in labels else "unknown",
            buffering=bool(meta.get("buffering") or event.get("buffering")),
            messages=sum(i.get("type") == "message" for i in response.get("output", [])),
            function_item=(event.get("item") or {}).get("type") == "function_call",
        )
        if isinstance(message, ErrorEvent):
            code = message.code
            if self.endpoint.gateway and code in TURN_ERRORS:
                if type(packet) is int and self.gate.voice > packet:
                    trace("superseded_error", code=code, voice_packet=packet)
                    return
                self.interrupt(manual=False)
                self.drafts.clear()
                self.results = DuplexToolRunner(self.wire, {})
                trace("turn_error", code=code)
                self.display("Turn incomplete. Still listening.")
                return
            raise RuntimeError("Realtime event rejected")
        if kind == "conversation.item.input_audio_transcription.completed":
            self.records.update(packet, text=event["transcript"], kind=event.get("input_kind"))

        if kind in ("response.created", "response.done") and rid in self.completed:
            return
        if kind in ("response.created", "response.done", "duplex.function_call.settled"):
            self.results.handle_event(message)
        if kind == "duplex.function_call.settled":
            cid = event["event"]["call_id"]
            self.settled.add(cid)
            if cid == self.current and self.worker and not self.worker.cancelling():
                self.worker.cancel()
        if kind == "response.listen" and meta.get("reason") == "model_listen":
            self.media.pacer.advance()
        if kind == "response.speak" and meta.get("model_speak") is True:
            draft = self.drafts.get(rid)
            if rid not in self.completed and (not draft or not draft.spoke):
                self.media.pacer.advance()
                if draft:
                    draft.spoke = True
        if not rid or rid in self.completed:
            return
        g = self.gate
        if kind == "response.created":
            if rid in self.drafts:
                return
            source = event.get("frame_id")
            frame = g.sent.get(source) if isinstance(source, str) else None
            require(len(self.drafts) < 32)
            if self.endpoint.gateway:
                trace(
                    "frame_binding",
                    response=rid,
                    epoch=g.epoch,
                    ready=g.ready,
                    source=source
                    if isinstance(source, str) and source.startswith("v") and source[1:].isdigit() and len(source) <= 20
                    else None,
                    available=frame is not None,
                    latest=g.latest.id if g.latest else None,
                )
            self.drafts[rid] = Draft(g.epoch, frame if g.ready else None, packet)
            if meta.get("model_speak") is True:
                self.drafts[rid].spoke = True
                self.media.pacer.advance()
        elif kind == "response.output_text.delta" and rid in self.drafts:
            draft = self.drafts[rid]
            draft.text += event["delta"]
            require(len(draft.text.encode()) <= 65536)
        elif kind == "response.done":
            self.completed.add(rid)
            draft = self.drafts.pop(rid, None)
            if draft and response.get("status") == "completed" and response.get("output"):
                require(rid == response["id"])
                await self.complete(rid, draft, response, meta)
            await self.continue_if_idle()

    def unhandled_calls(self, response):
        for item in response["output"]:
            if not isinstance(item, dict) or item.get("type") != "function_call":
                continue
            cid = item.get("call_id")
            if isinstance(cid, str) and cid and cid not in self.seen and cid not in self.settled:
                self.seen.add(cid)
                yield cid

    async def complete(self, rid, draft, response, meta):
        gate = self.gate
        if draft.epoch != gate.epoch or (self.endpoint.gateway and draft.packet != gate.voice and gate.enabled):
            trace("superseded_reply", response=rid)
            for cid in self.unhandled_calls(response):
                await self.wire.cancel_function_call(cid)
            return
        try:
            calls = draft.complete(response, self.endpoint.tools.decode, self.seen)
        except (KeyError, ValueError, TypeError, OverflowError):
            trace("reject", response=rid, reason="invalid_call")
            for cid in self.unhandled_calls(response):
                await self.results.queue_result(cid, receipt("failed", "invalid_call", "invalid_call"))
            return
        if draft.text:
            text = draft.text
            if meta.get("task_state") and self.endpoint.gateway:
                state = gate.review(meta, draft.frame)
                trace(
                    "task_review",
                    response=rid,
                    state=state,
                    gateway_state=meta["task_state"],
                    action=meta.get("action_response"),
                    frame=meta.get("review_frame"),
                    **{
                        k: meta.get(k)
                        for k in ("steps", "effect", "feedback_consumed", "structured_observation", "device_phase")
                    },
                )
                self.records.update(draft.packet, state=state)
                if state != meta["task_state"]:
                    text = "Review conflicts with the local action or frame. Outcome unconfirmed."
                action_id = meta.get("action_response")
                if state == "rejected" and self.launch_failure and action_id == self.launch_failure[0]:
                    text = self.launch_failure[1]
                elif (
                    state == "unconfirmed"
                    and gate.anchor
                    and gate.anchor[0] == action_id
                    and gate.anchor[3] == "app_frontmost"
                ):
                    text = "macOS confirmed the target app is in front. In-app results remain unverified."
            self.display(text)
            pipe_reply(text)
            trace("reply", response=rid)
        if not calls:
            trace("route", response=rid, parent=rid, index=0, route="reply", decoded=False)
            return
        if not gate.enabled or not gate.ready or not draft.frame or self.worker and not self.worker.done():
            trace(
                "reject",
                response=rid,
                reason="missing_authority_or_busy",
                enabled=gate.enabled,
                speech_ready=gate.ready,
                frame_bound=draft.frame is not None,
                busy=bool(self.worker and not self.worker.done()),
            )
            for cid, _ in calls:
                if cid not in self.settled:
                    await self.results.queue_result(
                        cid, receipt("failed", "missing_authority_or_busy", "missing_authority_or_busy")
                    )
            return
        self.worker = self.group.create_task(self.batch(rid, draft, calls))

    async def continue_if_idle(self):
        if self.gate.active and (not self.worker or self.worker.done() or self.worker is asyncio.current_task()):
            await self.results.flush_continuations()

    async def batch(self, rid, draft, calls):
        failed = False
        delivered = set()
        fresh = None
        try:
            if draft.epoch != self.gate.epoch or not self.gate.active:
                raise asyncio.CancelledError
            for i, (cid, action) in enumerate(calls):
                if cid in self.settled:
                    failed = True
                    continue
                self.current = cid
                key = rid if i == 0 else f"{rid}-{i}"
                trace(
                    "route",
                    response=key,
                    parent=rid,
                    index=i,
                    route="function_call",
                    candidate=draft.frame.id,
                    decoded=True,
                )
                try:
                    require(not failed and self.gate.epoch == draft.epoch and self.gate.active)
                    app = draft.frame.ui.get("app") if draft.frame.ui else None
                    self.records.update(draft.packet, tool=action.name, app=app)
                    if not i and len(calls) > 1:
                        fresh = self.media.batch_frames(draft.epoch, draft.frame)
                    frame = draft.frame if not i else await fresh()
                    require(frame.target == draft.frame.target and stable(draft.frame.jpeg, frame.jpeg, action.points))
                    output = await self.dispatch(key, action, frame)
                except PartialInputError:
                    failed = True
                    trace("reject", response=key, reason="partial_input", phase="unknown")
                    output = receipt("failed", "partial_input")
                except ActivationError as exc:
                    failed = True
                    trace("reject", response=key, reason=str(exc), phase="unknown")
                    self.launch_failure = (
                        key,
                        {
                            "launch_timeout": "Launch timed out. Check the target app.",
                            "launch_failed": "The system could not confirm the target app opened.",
                            "foreground_timeout": "Launch requested but the app did not appear in front.",
                        }.get(str(exc), "App launch unconfirmed."),
                    )
                    output = receipt("failed", str(exc))
                except UnavailableError as exc:
                    failed = True
                    trace("reject", response=key, reason=exc.reason, phase="not_started")
                    output = receipt("failed", exc.reason, exc.failure)
                except Exception as exc:
                    failed = True
                    trace("reject", response=key, reason=type(exc).__name__)
                    output = receipt("failed", "unconfirmed")
                if cid not in self.settled and self.gate.active and self.gate.epoch == draft.epoch:
                    await self.results.queue_result(cid, output)
                    delivered.add(cid)
                    evidence = json.loads(output)["evidence"]
                    trace(
                        "tool_result_sent",
                        response=key,
                        evidence=evidence,
                        dispatched=evidence in ("posted", "app_frontmost", "space_changed"),
                    )
        except asyncio.CancelledError:
            if self.gate.active and not self.endpoint.gateway:
                for cid, _ in calls:
                    if cid not in self.settled and cid not in delivered:
                        await self.wire.cancel_function_call(cid)
            raise
        finally:
            self.current = None
        await self.continue_if_idle()

    async def dispatch(self, key, action, frame):
        gate = self.gate
        epoch = gate.epoch
        if action.name == "inspect_ui":
            require(not self.endpoint.gateway)
            gate.require_source(epoch, frame)
            state = DesktopState.read(frame.ui, frame=frame.id)
            page = replace(state, page=action.value).describe() if state else None
            return json.dumps(dict(type="tool_result", status="ok", evidence="ui_snapshot", content=page))
        if action.name in OPERATIONS:
            if self.endpoint.gateway:
                require(action.value.partition(":")[0] == frame.id)
            action = gate.element_action(action, frame)
        window_bound = (
            action.name == "key"
            and window_shortcut(action.value)
            and getattr(frame.target, "focused", None) is None
            and getattr(frame.target, "window_hash", None) is not None
            and (frame.ui or {}).get("window_token")
        )
        if self.endpoint.gateway and action.name in ("type_text", "key") and not window_bound:
            validate = getattr(self.device, "validate_edit", None)
            if validate:
                gate.require_source(epoch, frame)
                validate(frame)
        gate.reserve(key, epoch, frame, action)
        self.launch_failure = None
        fields = dict(
            response=key,
            candidate=frame.id,
            kind={"open_app": "switch", "switch_desktop": "desktop"}.get(action.name, action.name),
        )
        if action.name == "switch_desktop":
            fields["direction"] = action.value
        trace("proposal", **fields)
        trace(
            "dispatch",
            **fields,
            **({"scope": "display" if self.endpoint.gateway else "window"} if action.points else {}),
        )

        def valid():
            if action.name in OPERATIONS and gate.sent.get(frame.id) is not frame:
                return False
            return gate.active and gate.epoch == epoch and self.current not in self.settled

        try:
            evidence = await self.device.execute(action, frame.target, self.endpoint.gateway, valid)
            require(valid())
            if evidence == "space_changed":
                trace("space_changed", **fields)
            trace("posted", response=key)
            gate.posted(key, frame, evidence)
            return receipt(
                evidence, "Verify the next observation. Device evidence alone does not establish task success."
            )
        finally:
            gate.barrier = time.monotonic_ns()
            self.media.force = True
