# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Local raw-PCM probe. All intervals are process-local host times in ms."""

import hashlib
import json
import os
import re
import time
from pathlib import Path

ENABLED = os.getenv("QTTS_C64_TRACE") == "1"
HEADER = "x-c64-probe"


def emit(label, event):
    path = Path(os.environ["QTTS_C64_TRACE_DIR"]) / f"trace-{os.getpid()}.jsonl"
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps([label, event], allow_nan=False) + "\n")


def tag(request_id):
    match = re.match(r"^speech-[0-9a-f]{16}", request_id or "")
    return hashlib.sha256(match[0].encode()).hexdigest()[:16] if match else None


def ms(start, end):
    return round((end - start) * 1000, 4)


def headers(request_id, start, prepared):
    return json.dumps([tag(request_id), ms(start, prepared), ms(prepared, time.perf_counter())])


def client(request, header, start, post, received, first, marks=None):
    if not header or not hasattr(request, "_c64_task"):
        return
    try:
        key, prep, prime = json.loads(header)
        if not isinstance(key, str) or not re.fullmatch("[0-9a-f]{16}", key):
            return
        if not all(type(x) in (float, int) and 0 <= x < 1e8 for x in (prep, prime)):
            return
    except (TypeError, ValueError):
        return
    index, created = request._c64_task
    entered, acquired = request._c64_gate
    row = dict(
        index=index,
        task=ms(created, entered),
        semaphore=ms(entered, acquired),
        setup=ms(acquired, start),
        to_post=ms(start, post),
        post_headers=ms(post, received),
        headers_pcm=ms(received, first),
        ttfp=ms(start, first),
        prepare=prep,
        prime=prime,
    )
    emit("C64TRACE", dict(key=key, side="client", **row))
    network(key, index, request.prompt, post, received, marks, getattr(request, "_c64_concurrency", None))


def submit(request_id, entered, start):
    end = time.perf_counter()
    key = tag(request_id)
    if key:
        row = dict(key=key, side="engine", before_submit=ms(entered, start), submit=ms(start, end))
        emit("C64TRACE", row)


def add(scheduler, request):
    key = tag(getattr(request, "external_req_id", None)) or tag(request.request_id)
    if not key:
        return
    if not hasattr(scheduler, "_c64_pending"):
        scheduler._c64_pending = {}
    pending = scheduler._c64_pending
    if len(pending) >= 4096:
        pending.pop(next(iter(pending)))
    pending.setdefault(request.request_id, dict(key=key, added=time.perf_counter()))


def ready(scheduler):
    pending = getattr(scheduler, "_c64_pending", None)
    if not pending:
        return
    now = time.perf_counter()
    for req in scheduler.waiting:
        row = pending.get(req.request_id)
        if row and not req.num_in_flight_tokens and len(req.prompt_token_ids) > req.num_computed_tokens:
            row.setdefault("ready", now)


def scheduled(scheduler, output):
    pending = getattr(scheduler, "_c64_pending", None)
    if not pending:
        return
    now = time.perf_counter()
    tokens = output.num_scheduled_tokens
    initial = sum(rid in pending and "scheduled" not in pending[rid] for rid in tokens)
    for rid, count in tokens.items():
        row = pending.get(rid)
        if row and count and "scheduled" not in row:
            row.update(
                scheduled=now, batch=len(tokens), initial=initial, tokens=count, batch_tokens=sum(tokens.values())
            )


def updated(scheduler, output, stage):
    pending = getattr(scheduler, "_c64_pending", None)
    if not pending:
        return
    now = time.perf_counter()
    for rid in output.num_scheduled_tokens:
        row = pending.get(rid)
        if not row or "scheduled" not in row:
            continue
        del pending[rid]
        start = row.pop("scheduled")
        queued = row.pop("added")
        seen = row.pop("ready", None)
        row.update(side=stage, add_schedule=ms(queued, start), first_step=ms(start, now))
        if seen is not None:
            row.update(add_ready=ms(queued, seen), ready_schedule=ms(seen, start))
        emit("C64TRACE", row)


def http_configs():
    """Use aiohttp callbacks on the benchmark client only, with one dict per request."""
    import aiohttp

    trace = aiohttp.TraceConfig()

    def record(name):
        async def event(session, ctx, params):
            if ctx.trace_request_ctx is not None:
                ctx.trace_request_ctx.setdefault(name, []).append(time.perf_counter())

        return event

    trace.on_connection_create_start.append(record("start"))
    trace.on_connection_create_end.append(record("end"))
    trace.on_connection_reuseconn.append(record("reuse"))
    trace.on_request_headers_sent.append(record("headers"))
    trace.on_request_chunk_sent.append(record("body"))
    return [trace]


def network(key, index, prompt, post, received, marks, concurrency):
    fields = ("start", "end", "headers", "body")
    if not marks or set(marks) != set(fields) or not isinstance(prompt, str):
        return
    if any(len(marks[k]) != 1 for k in fields):
        return
    stamps = [post, *(marks[k][0] for k in fields), received]
    if stamps != sorted(stamps):
        return
    names = ("before_connect", "connect", "to_headers", "to_body", "body_to_response")
    record = {name: ms(stamps[i], stamps[i + 1]) for i, name in enumerate(names)}
    record.update(key=key, index=index, concurrency=concurrency, text_sha=hashlib.sha256(prompt.encode()).hexdigest())
    emit("C64NET", record)
