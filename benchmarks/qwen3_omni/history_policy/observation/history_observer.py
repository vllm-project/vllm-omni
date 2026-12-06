# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Read-only experimental observation; never controls scheduling or completion."""

from __future__ import annotations

import asyncio
import atexit
import functools
import hashlib
import json
import os
import queue
import re
import threading
import time
from collections import Counter, OrderedDict
from pathlib import Path

ROOT = Path(os.environ["QWEN_HISTORY_OBSERVATION_DIR"])
ROOT.mkdir(parents=True, exist_ok=True)
QUEUE = queue.Queue(maxsize=16384)
SESSIONS = {}
RENDERS = OrderedDict()
RENDER_LOCK = threading.Lock()
COMPLETED = set()
PROPOSALS = {}
PREPARED = {}
FOREGROUND_INPUTS = set()
SOURCE_SEEN = {}
DROPPED = 0


def emit(event, **values):
    global DROPPED
    try:
        QUEUE.put_nowait({"event": event, "mono": time.monotonic(), "pid": os.getpid(), **values})
    except queue.Full:
        DROPPED += 1


def writer():
    with (ROOT / f"observe-{os.getpid()}.jsonl").open("a", buffering=1) as output:
        while (row := QUEUE.get()) is not None:
            output.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        output.write(json.dumps({"event": "observer_closed", "dropped": DROPPED}) + "\n")


THREAD = threading.Thread(target=writer, daemon=True)
THREAD.start()


def close():
    try:
        QUEUE.put(None, timeout=5)
        THREAD.join(10)
    except queue.Full:
        pass


atexit.register(close)


def key(value):
    return hashlib.sha256(repr(value).encode()).hexdigest()


def tokens(value, attribute):
    ids = getattr(value, attribute, None)
    return len(ids) if ids is not None else None


def session(state):
    return SESSIONS.get(id(state))


def snapshot(state):
    visual = state.visual
    now = time.monotonic()
    seen = SOURCE_SEEN.setdefault(session(state), {})
    for item in visual.inputs:
        seen.setdefault(key(item.source), now)
    oldest = min((seen[key(item.source)] for item in visual.inputs[visual.covered :]), default=now)
    return {
        "processed": state.processed,
        "history_messages": len(state.history),
        "counts": dict(state.counts),
        "visual_inputs": len(visual.inputs),
        "visual_admitted": visual.admitted,
        "visual_covered": visual.covered,
        "pending_frames": len(visual.memory.pending),
        "oldest_uncovered_age_s": now - oldest,
        "visual_slot_headroom": visual.memory.max_pending - len(visual.memory.pending),
        "visual_encoded_headroom_bytes": visual.memory.max_encoded_bytes - visual.memory.encoded_bytes,
        "visual_pixel_headroom_bytes": visual.memory.max_pixel_bytes - visual.memory.pixel_bytes,
        "mid_summaries": len(visual.memory.mid_term),
        "long_summaries": len(visual.memory.long_term),
        "visual_omissions": len(visual.omitted),
        "dialogue_omissions": len(state.omissions),
        "retained_audio_bytes": state.audio_bytes,
    }


def instrument_port(port):
    cls = type(port)
    if cls.__dict__.get("_history_observer_installed"):
        return
    cls._history_observer_installed = True
    submit, cleanup = cls.submit, cls.cleanup

    @functools.wraps(submit)
    async def submitted(self, submission, *args, **kwargs):
        context = submission.context
        emit(
            "port_submit_started",
            request_id=context.request_id,
            session_id=context.session_id,
            stage_id=context.stage_id,
            source_key=PREPARED.get(context.session_id) if "auxiliary-" in context.request_id else None,
        )
        result = await submit(self, submission, *args, **kwargs)
        emit(
            "port_submit_returned",
            request_id=context.request_id,
            session_id=context.session_id,
            stage_id=context.stage_id,
        )
        return result

    @functools.wraps(cleanup)
    async def cleaned(self, request_ids, *args, **kwargs):
        for request_id in request_ids:
            if "auxiliary-" in request_id:
                emit("aux_cleanup", request_id=request_id, completed=request_id in COMPLETED)
                COMPLETED.discard(request_id)
        return await cleanup(self, request_ids, *args, **kwargs)

    cls.submit, cls.cleanup = submitted, cleaned


def install(name, module):
    emit("observer_loaded", module=name)
    if name.endswith("session.runner"):
        cls = module.DuplexSessionRunner
        original = cls.on_stage_output

        @functools.wraps(original)
        def foreground_output(self, stage_id, output, metrics, *, request_id, context, **kwargs):
            identity = (self.session.session_id, request_id)
            count = tokens(output, "prompt_token_ids")
            if stage_id == 0 and "auxiliary-" not in request_id and identity not in FOREGROUND_INPUTS:
                if count is not None or context.segment_finished:
                    FOREGROUND_INPUTS.add(identity)
                    emit("foreground_input", session_id=identity[0], request_id=request_id, input_tokens=count)
            return original(self, stage_id, output, metrics, request_id=request_id, context=context, **kwargs)

        cls.on_stage_output = foreground_output
    elif name.endswith("memory_runtime"):
        cls = module.SessionMemoryRuntime
        original, on_output, on_error, schedule = cls.__init__, cls.on_output, cls.on_error, cls._schedule_retry

        @functools.wraps(original)
        def initialized(self, ctx, *args, **kwargs):
            original(self, ctx, *args, **kwargs)
            memory = getattr(ctx.model_state, "history_policy_state", None)
            if memory is not None:
                SESSIONS[id(memory)] = ctx.session.session_id
            instrument_port(ctx.stage_port)

        @functools.wraps(on_output)
        def output(self, request_id, value, *, finished):
            if "auxiliary-" in request_id and finished:
                COMPLETED.add(request_id)
                completion = next(iter(getattr(value, "outputs", ()) or ()), None)
                emit(
                    "aux_completed",
                    request_id=request_id,
                    session_id=self._ctx.session.session_id,
                    input_tokens=tokens(value, "prompt_token_ids"),
                    output_tokens=tokens(completion, "token_ids"),
                    finish_reason=getattr(completion, "finish_reason", None),
                )
            return on_output(self, request_id, value, finished=finished)

        @functools.wraps(schedule)
        def retried(self, request):
            emit(
                "aux_retry",
                session_id=self._ctx.session.session_id,
                failures=self._failures + 1,
                delays=request.retry_delays_s,
                cooldown=request.retry_cooldown_s,
            )
            return schedule(self, request)

        @functools.wraps(on_error)
        def failed(self, request_id, error):
            if request_id and "auxiliary-" in request_id:
                emit(
                    "aux_error",
                    request_id=request_id,
                    session_id=self._ctx.session.session_id,
                    error_type=type(error).__name__,
                    message=str(error)[:500],
                )
            return on_error(self, request_id, error)

        foreground_stage, run_auxiliary = cls.on_foreground_stage_output, cls._run

        @functools.wraps(foreground_stage)
        def stage_finished(self, stage_id, request_id, context, *, finished):
            if request_id == self._interaction_request_id and finished and context.segment_finished:
                emit(
                    "foreground_stage_finished",
                    session_id=self._ctx.session.session_id,
                    request_id=request_id,
                    stage_id=stage_id,
                    epoch=context.identity.fence.epoch,
                    model_turn_id=context.model_turn_id,
                    active_response_id=self._ctx.session.active_response_id,
                )
            return foreground_stage(self, stage_id, request_id, context, finished=finished)

        @functools.wraps(run_auxiliary)
        async def started(self, *args, **kwargs):
            emit(
                "aux_started",
                session_id=self._ctx.session.session_id,
                idle_stage=kwargs.get("idle_stage"),
                active_response_id=self._ctx.session.active_response_id,
                foreground_request_id=self._interaction_request_id,
            )
            return await run_auxiliary(self, *args, **kwargs)

        cls.__init__, cls.on_output, cls.on_error, cls._schedule_retry = initialized, output, failed, retried
        cls.on_foreground_stage_output, cls._run = stage_finished, started
    elif name.endswith("history_runtime"):
        cls = module.QwenHistoryRuntime
        render, prepare, apply, build, foreground, policy = (
            cls._render,
            cls.prepare,
            cls.apply,
            cls.build_foreground,
            cls.foreground,
            cls.policy_for,
        )

        @functools.wraps(policy)
        def proposed(self, state, *args, **kwargs):
            result = policy(self, state, *args, **kwargs)
            identity = session(state)
            source = key(result.source_key) if result is not None else None
            prior = PROPOSALS.get(identity)
            if prior is None or prior[0] != source:
                PROPOSALS[identity] = (source, time.monotonic())
                emit("work_proposed", session_id=identity, proposal_key=source, state=snapshot(state))
            return result

        @functools.wraps(foreground)
        def front(self, state, *args, **kwargs):
            result = foreground(self, state, *args, **kwargs)
            # Detached diagnostic metadata follows the framework's deepcopy of
            # its immutable prompt view; it never changes Session decisions.
            object.__setattr__(result, "_history_observer_session", session(state))
            object.__setattr__(
                result, "_history_observer_memories", (state.summary, *(item.text for item in state.visual.summaries()))
            )
            return result

        @functools.wraps(render)
        def rendered(self, *args, **kwargs):
            prompt, count = render(self, *args, **kwargs)
            with RENDER_LOCK:
                messages = args[0] if args else kwargs["messages"]
                RENDERS[id(prompt)] = (key(prompt.get("prompt", "")), count, Counter(key(m) for m in messages))
                RENDERS.move_to_end(id(prompt))
                while len(RENDERS) > 2048:
                    RENDERS.popitem(last=False)
            return prompt, count

        @functools.wraps(prepare)
        async def prepared(self, state, *args, **kwargs):
            started = time.monotonic()
            try:
                request = await prepare(self, state, *args, **kwargs)
            except asyncio.CancelledError:
                emit("aux_preparation_cancelled", session_id=session(state), state=snapshot(state))
                raise
            except Exception as error:
                emit(
                    "aux_preparation_error",
                    session_id=session(state),
                    error_type=type(error).__name__,
                    message=str(error)[:500],
                    state=snapshot(state),
                )
                raise
            if request is not None:
                source = key(self._source_key(request.model_source))
                visual_source = getattr(request.model_source, "source", None)
                PREPARED[session(state)] = source
                proposal = PROPOSALS.get(session(state))
                with RENDER_LOCK:
                    measured = RENDERS.get(id(request.prompt))
                count = measured[1] if measured and measured[0] == key(request.prompt.get("prompt", "")) else None
                emit(
                    "aux_prepared",
                    session_id=session(state),
                    source_key=source,
                    proposal_key=proposal[0] if proposal else None,
                    proposal_wait_s=time.monotonic() - proposal[1] if proposal else None,
                    source=repr(self._source_key(request.model_source)),
                    planned_input_tokens=count,
                    output_limit=request.sampling_params.max_tokens,
                    visual_source_kind=getattr(visual_source, "kind", None),
                    visual_source_items=len(getattr(visual_source, "covered_ids", ())),
                    preparation_ms=1000 * (time.monotonic() - started),
                    state=snapshot(state),
                )
            return request

        @functools.wraps(apply)
        def applied(self, state, request, output):
            completion = next(iter(getattr(output, "outputs", ()) or ()), None)
            text = getattr(completion, "text", "") or ""
            accepted = apply(self, state, request, output)
            emit(
                "summary_apply",
                session_id=session(state),
                source_key=key(self._source_key(request.model_source)),
                accepted=accepted,
                rejection_reason=None
                if accepted
                else (
                    "length"
                    if getattr(completion, "finish_reason", None) == "length"
                    else "source_or_content_validation"
                ),
                finish_reason=getattr(completion, "finish_reason", None),
                text_sha256=hashlib.sha256(text.encode()).hexdigest(),
                memory_sha256=hashlib.sha256(text.strip().encode()).hexdigest() if accepted else None,
                text=text,
                output_tokens=len(getattr(completion, "token_ids", ()) or ()),
                state=snapshot(state),
            )
            return accepted

        @functools.wraps(build)
        def built(self, context, *args, **kwargs):
            result = build(self, context, *args, **kwargs)
            with RENDER_LOCK:
                measured = RENDERS.get(id(result))
            if measured and measured[0] != key(result.get("prompt", "")):
                measured = None
            count = measured[1] if measured and measured[0] == key(result.get("prompt", "")) else None
            output_tokens = kwargs.get("output_tokens", args[1] if len(args) > 1 else None)
            expected = Counter(key(message) for group in context.groups for message in group.messages)
            omitted = sum((expected - measured[2]).values()) if measured else None
            emit(
                "foreground_built",
                session_id=getattr(context, "_history_observer_session", None),
                summary_used=bool(context.summary) and context.summary in result.get("prompt", ""),
                visual_summaries_used=sum(text in result.get("prompt", "") for text in context.visual_summaries),
                memory_sha256=[
                    hashlib.sha256(text.encode()).hexdigest()
                    for text in getattr(
                        context, "_history_observer_memories", (context.summary, *context.visual_summaries)
                    )
                    if text and text in result.get("prompt", "")
                ],
                original_images=len(result.get("multi_modal_data", {}).get("image", ())),
                context_messages_omitted=omitted,
                input_tokens=count,
                token_headroom=self.max_model_len - count - output_tokens
                if count is not None and output_tokens is not None
                else None,
            )
            return result

        cls._render, cls.prepare, cls.apply, cls.build_foreground, cls.foreground = (
            rendered,
            prepared,
            applied,
            built,
            front,
        )
        cls.policy_for = proposed
    elif name.endswith("duplex.plugin"):
        cls = module.Qwen3OmniDuplexPlugin
        original = cls.prepare_prompt_config

        @functools.wraps(original)
        def configured(self, config, *, state, payload):
            result = original(self, config, state=state, payload=payload)
            messages = config.get("conversation", ())
            times = []
            questions = []
            for message in messages:
                content = message.get("content", ())
                if isinstance(content, list):
                    text_parts = []
                    for part in content:
                        if isinstance(part, dict) and part.get("type") == "text":
                            match = re.fullmatch(r"<([0-9.]+) seconds>", part.get("text", ""))
                            if match:
                                times.append(float(match[1]))
                            else:
                                text_parts.append(part.get("text", ""))
                    if message.get("role") == "user" and text_parts:
                        questions.append(hashlib.sha256("".join(text_parts).encode()).hexdigest())
                elif message.get("role") == "user" and isinstance(content, str):
                    questions.append(hashlib.sha256(content.encode()).hexdigest())
            emit(
                "foreground_context",
                session_id=session(state.history_policy_state),
                frame_times=times,
                question_sha256=questions[-1] if questions else None,
                state=snapshot(state.history_policy_state),
            )
            return result

        cls.prepare_prompt_config = configured
