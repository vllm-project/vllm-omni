# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Opt-in per-frame timing instrumentation for the duplex async-chunk path.

Enabled with ``VLLM_OMNI_DUPLEX_FRAME_TIMING=1`` (off by default); per-event
lines can be throttled with ``VLLM_OMNI_DUPLEX_FRAME_TIMING_LOG_EVERY``
(default ``1`` = every event, counted per event name so interleaved sites
keep their sampling rate). Both variables are read once at process start —
the worker processes inherit the serving environment — so every hook stays
free of ``os.environ`` reads. Every line shares the ``DUPLEX_FRAME_TIMING``
prefix and a ``t_ns`` stamp (``time.monotonic_ns()``), the same clock family
the client-side duplex timeline uses, so events from the API server and the
stage worker processes can be joined on one host and, eventually, aligned
with the client/benchmark metrics proposed in #7242 / #7025.

Measurement points — one line per frame/chunk at each site, emitted through
a dedicated ``log_*_event`` helper. The event schema (fields, gating, cadence
state) lives in this module only: call sites are single calls, so a hook can
follow its site across layer moves unchanged (the append and audio_emit hooks
moved from the deleted serving-layer session runner / runtime bridge to the
engine-resident session owner with the #7413 rework, and the connector hooks
sit at both async-chunk transports: the chunk transfer adapter and the native
MRv2 connector transport, the default data plane since #10365 removed
ModelRunner V1).

- ``append`` (duplex session runner, engine): a tick-sized user frame was
  framed and reserved for the engine. Reports inter-append ``jitter_ms`` and
  input ``drift_ms`` against the tick budget.
- ``connector_put`` (connector transport, stage worker): chunk written
  into the inter-stage connector; ``wrap_ms`` is the ``connector.put`` wall
  time, and the site stamps ``meta.put_t_ns`` on the outgoing chunk.
- ``connector_get`` (connector transport, next stage worker): chunk read
  out of the connector; ``wrap_ms`` is the ``connector.get`` wall time and
  ``chunk_age_ms`` the put→get age from the chunk's ``meta.put_t_ns`` stamp.
  Both stamps are host-scoped ``time.monotonic_ns()``, so the age is valid
  across the producer and consumer processes; it reads ``na`` when the
  producing side ran with the flag off.
- ``stage1_decode`` (PersonaPlex Code2Wav, stage-1 worker): decode time for
  the new frames of a request. Every request of a step is decoded in one
  shared-decoder batched pass (#8441), so the site takes one span per
  forward and closes it with a single ``frame_timing_synchronize()`` so
  ``decode_ms`` covers GPU execution, at the documented cost of serializing
  stage-1 decode while the flag is on; each request of the pass logs that
  span under its own ``frames``. ``num_req`` reports that forward's batch
  size (RFC #7389 item 8) so decode cost is only compared to the tick budget
  at a known batch level.
- ``audio_emit`` (model channel, engine): an audio delta was accepted and
  projected for the client, logged after the delta's response is resolved
  so ``request_id``/``response_id`` attribute the line to the response
  that owns the chunk (the draining one during overlap, never the newer
  active response) and rejected output stays out of the cadence stream.
  Reports emit ``jitter_ms`` and output ``drift_ms`` against the tick
  budget — the server-side counterpart of the client receive timeline —
  plus ``sent_ms``, that response's playback watermark before this emit;
  the underrun margin follows offline as ``sent_ms`` minus the wall time
  since the stream's first emitted ``t_ns``.

Name and clock alignment with #7242 / #7025:

- Clock: every ``t_ns`` is ``time.monotonic_ns()`` — the same CLOCK_MONOTONIC
  origin as the ``time.monotonic()`` instants #7242 publishes as
  ``stream_start`` / ``*_at_s``, so client and server lines join on one host
  by ``t_ns / 1e9``.
- Units: every duration field ends in ``_ms``, matching #7242 / #7025.
- ``audio_duration_ms`` is the per-emit counterpart of #7242's session-level
  ``stream_audio_duration_ms``; the ``audio_emit`` cadence lines are the
  server-side counterpart of the client TTFP receive timeline (#7242
  ``ttfp``).
- ``decode_ms`` is the per-chunk counterpart of the stage-1 "stage generation
  time" #7025 reports per stage.
- ``tick_period_ms`` mirrors the capabilities ``chunk_period_ms`` (RFC #7389
  ``duplex_tick_period_ms``); ``chunk_age_ms`` is that RFC's "chunk age".

All hooks are no-ops when the flag is unset; none of them changes control
flow, payload contents, or ordering.
"""

from __future__ import annotations

import os
import time
from collections import OrderedDict
from typing import Any

import msgspec
from vllm.logger import init_logger

logger = init_logger(__name__)

_TRUTHY_FLAGS = ("1", "true", "yes", "on")


def _parse_flag(raw: str | None) -> bool:
    return (raw or "").lower() in _TRUTHY_FLAGS


def _parse_log_every(raw: str | None) -> int:
    try:
        return max(1, int(raw or 1))
    except ValueError:
        return 1


# Read once at import — the same module-cached env-gate pattern as
# DEFAULT_INPUT_WAIT_TIMEOUT_S — so the per-frame hooks never touch
# os.environ on the duplex hot path.
_DUPLEX_FRAME_TIMING_ENABLED = _parse_flag(os.environ.get("VLLM_OMNI_DUPLEX_FRAME_TIMING"))
_LOG_EVERY = _parse_log_every(os.environ.get("VLLM_OMNI_DUPLEX_FRAME_TIMING_LOG_EVERY"))

# Per-event-name cadence counters for the LOG_EVERY throttle: a single
# global sequence interleaves every site, so with alternating
# connector_put / connector_get calls one event type can monopolize the
# surviving phase and the other drops out entirely at LOG_EVERY > 1. Dict
# access races at worst skew one sampled line; not worth a lock.
_event_counts: dict[str, int] = {}

# Tick budget when capabilities do not advertise one. Every native duplex
# serving adapter ships 80 ms ticks (one duplex frame of audio).
DEFAULT_TICK_PERIOD_MS = 80.0

# Streams (session-scoped pacers) come and go without a close hook at these
# sites, so the registry is LRU-capped instead of relying on explicit
# lifecycle plumbing from the callers.
_MAX_TRACKED_STREAMS = 1024


def duplex_frame_timing_enabled() -> bool:
    """Whether per-frame duplex timing instrumentation is switched on."""
    return _DUPLEX_FRAME_TIMING_ENABLED


def log_frame_timing(event: str, /, **fields: Any) -> None:
    """Emit one greppable structured line for a frame-timing event.

    A no-op unless ``VLLM_OMNI_DUPLEX_FRAME_TIMING`` is set; subject to the
    ``..._LOG_EVERY`` throttle otherwise, counted per event name so each
    site keeps a uniform sampling rate even when event types interleave."""
    if not duplex_frame_timing_enabled():
        return
    count = _event_counts.get(event, 0)
    _event_counts[event] = count + 1
    if count % _LOG_EVERY != 0:
        return
    body = " ".join(f"{key}={_format_field(value)}" for key, value in fields.items())
    logger.info("DUPLEX_FRAME_TIMING event=%s t_ns=%d %s", event, time.monotonic_ns(), body)


def _format_field(value: Any) -> str:
    if value is None:
        return "na"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def frame_timing_clock() -> float:
    """Start stamp for a wrap-time interval; ``0.0`` (never logged) when the
    flag is unset, so disabled paths stay free of ``perf_counter`` calls."""
    return time.perf_counter() if duplex_frame_timing_enabled() else 0.0


def frame_timing_synchronize() -> None:
    """Close a ``frame_timing_clock()`` span whose measured work is a device
    launch (stage-1 Mimi decode) with a host sync, so the logged wrap time
    includes GPU execution instead of just the launch.

    Calling this per decode span serializes stage-1 decode — the documented
    cost of real ``decode_ms`` numbers. A no-op while the flag is unset, and
    goes through ``current_omni_platform`` rather than a direct accelerator
    sync so it stays correct on every backend.
    """
    if not duplex_frame_timing_enabled():
        return
    from vllm_omni.platforms import current_omni_platform

    current_omni_platform.synchronize()


class DuplexTickPacer:
    """Inter-arrival jitter and drift of a periodic stream vs its budget.

    ``jitter_s`` is how much each observed interval deviates from the expected
    ``period_s * ticks``; ``drift_s`` is how far the stream has slipped from
    its anchor (``now - anchor - ticks_since_anchor * period_s`` — the anchor
    arrival itself is not counted, so a stream that keeps delivering one
    period of content per period of wall time reads zero drift). Duplex
    streams pause and resume (the user stops talking, drain tasks restart),
    so the anchor re-bases whenever the drift exceeds ``reanchor_s`` — after
    a gap the accumulated number is a pause artifact, not cadence
    information.
    """

    def __init__(self, period_s: float, *, reanchor_s: float = 2.0) -> None:
        self.period_s = float(period_s)
        self.reanchor_s = float(reanchor_s)
        self._last_ns: int | None = None
        self._anchor_ns: int | None = None
        self._ticks = 0

    def observe(self, now_ns: int | None = None, *, ticks: int = 1) -> tuple[float | None, float]:
        """Record one arrival worth ``ticks`` periods; return (jitter_s, drift_s)."""
        now = time.monotonic_ns() if now_ns is None else now_ns
        ticks = max(1, ticks)
        jitter_s: float | None = None
        if self._last_ns is not None:
            jitter_s = (now - self._last_ns) / 1e9 - self.period_s * ticks
        if self._anchor_ns is None:
            self._anchor_ns = now
            self._ticks = 0
            drift_s = 0.0
        else:
            drift_s = (now - self._anchor_ns) / 1e9 - (self._ticks + ticks) * self.period_s
            if abs(drift_s) > self.reanchor_s:
                self._anchor_ns = now
                self._ticks = 0
                drift_s = 0.0
            else:
                self._ticks += ticks
        self._last_ns = now
        return jitter_s, drift_s


_tick_pacers: OrderedDict[tuple[str, str], DuplexTickPacer] = OrderedDict()


def get_tick_pacer(scope: str, stream_id: str, period_s: float) -> DuplexTickPacer:
    """Return the (LRU-capped) pacer for one measured stream, e.g. an append
    or emit cadence of a duplex session."""
    key = (scope, str(stream_id))
    pacer = _tick_pacers.get(key)
    if pacer is None or pacer.period_s != float(period_s):
        pacer = DuplexTickPacer(period_s)
        _tick_pacers[key] = pacer
    else:
        _tick_pacers.move_to_end(key)
    while len(_tick_pacers) > _MAX_TRACKED_STREAMS:
        _tick_pacers.popitem(last=False)
    return pacer


def stamp_chunk_put(meta: Any) -> None:
    """Stamp ``meta.put_t_ns`` on a chunk about to enter the inter-stage
    connector, so the receiving process — possibly a different one — can
    report the handoff age: every stamp is host-scoped
    ``time.monotonic_ns()``, and ``MetaStruct``'s ``omit_defaults`` keeps it
    off the wire (mixed-version safe) while unset. A no-op while the flag is
    unset."""
    if not duplex_frame_timing_enabled():
        return
    meta.put_t_ns = time.monotonic_ns()


def stamp_chunk_payload(payload: Any) -> Any:
    """Return ``payload`` carrying a fresh ``meta.put_t_ns`` stamp, or the
    input object itself while the flag is unset.

    The non-mutating counterpart of ``stamp_chunk_put()`` for the native MRv2
    connector transport: its save loop sends on its own thread a payload the
    model thread built and may reuse, so the stamp rides a copy. That
    transport also hands it plain ``dict`` chunks on several live paths
    (synthesized finish markers, resumable chunks, ``collect_stats`` duplex
    sessions) and an ``OmniPayloadStruct`` whose optional ``meta`` is unset,
    so both shapes are stamped, a missing ``meta`` included; anything else is
    returned unchanged.
    """
    if not duplex_frame_timing_enabled():
        return payload
    from vllm_omni.data_entry_keys import MetaStruct, OmniPayloadStruct

    put_t_ns = time.monotonic_ns()
    if isinstance(payload, OmniPayloadStruct):
        meta = MetaStruct() if payload.meta is None else payload.meta
        return msgspec.structs.replace(payload, meta=msgspec.structs.replace(meta, put_t_ns=put_t_ns))
    if isinstance(payload, dict):
        return {**payload, "meta": {**(payload.get("meta") or {}), "put_t_ns": put_t_ns}}
    return payload


def put_stamp_of(result: Any) -> int | None:
    """Return the ``meta.put_t_ns`` stamp of a received chunk, or ``None``.

    ``result`` is the ``(payload, size, metadata)`` tuple a connector get
    returns; the receive path decodes the payload to a plain dict, so the
    stamp is read the way the consumer does (``meta.get("put_t_ns")``).
    ``None`` when the producer ran with the flag off or without this field.
    """
    if not isinstance(result, tuple) or not result:
        return None
    received = result[0]
    received_meta = received.get("meta") if isinstance(received, dict) else None
    put_t_ns = received_meta.get("put_t_ns") if isinstance(received_meta, dict) else None
    return put_t_ns if isinstance(put_t_ns, int) and not isinstance(put_t_ns, bool) else None


def _tick_period_ms(tick_period_ms: float | None) -> float:
    return float(tick_period_ms) if tick_period_ms else DEFAULT_TICK_PERIOD_MS


def log_append_event(
    session_id: str,
    epoch: int | None,
    byte_count: int,
    tick_period_ms: float | None,
) -> None:
    """Site hook (duplex session runner): a tick-sized user frame was framed
    and reserved for the engine."""
    if not duplex_frame_timing_enabled() or byte_count <= 0:
        return
    period_ms = _tick_period_ms(tick_period_ms)
    jitter_s, drift_s = get_tick_pacer("append", session_id, period_ms / 1e3).observe()
    log_frame_timing(
        "append",
        session=session_id,
        epoch=epoch,
        bytes=byte_count,
        tick_period_ms=period_ms,
        jitter_ms=None if jitter_s is None else jitter_s * 1e3,
        drift_ms=drift_s * 1e3,
    )


def log_audio_emit_event(
    session_id: str,
    epoch: int | None,
    request_id: str | None,
    audio_result: Any,
    tick_period_ms: float | None,
    sent_ms: int | None = None,
    response_id: str | None = None,
) -> None:
    """Site hook (model channel): an audio delta was accepted and projected
    for the client — called after the delta's response is resolved, so
    ``request_id``/``response_id`` attribute the line to the response that
    owns the chunk (the draining one during overlap), never to a response
    the chunk does not belong to, and rejected output never reaches the
    cadence stream. ``audio_result`` is the projected native event;
    non-dict results and events without a positive ``audio_duration_ms``
    are not cadence points. ``sent_ms`` is that response's
    ``playback.sent_ms`` watermark before this emit, so the
    feed-starvation (underrun) margin is derivable offline against the
    stream's first emitted ``t_ns``."""
    if not duplex_frame_timing_enabled() or not isinstance(audio_result, dict):
        return
    duration_ms = audio_result.get("audio_duration_ms")
    if not isinstance(duration_ms, (int, float)) or duration_ms <= 0:
        return
    period_ms = _tick_period_ms(tick_period_ms)
    frames = max(1, round(duration_ms / period_ms))
    jitter_s, drift_s = get_tick_pacer("emit", session_id, period_ms / 1e3).observe(ticks=frames)
    log_frame_timing(
        "audio_emit",
        session=session_id,
        epoch=epoch,
        request_id=request_id,
        response_id=response_id,
        frames=frames,
        # Coerced so the field renders like every other duration regardless
        # of the int/float the projected event carried.
        audio_duration_ms=float(duration_ms),
        sent_ms=sent_ms,
        jitter_ms=None if jitter_s is None else jitter_s * 1e3,
        drift_ms=drift_s * 1e3,
    )


def log_connector_put_event(
    key: str,
    stage_id: int,
    ok: object,
    size: object,
    started_at: float,
) -> None:
    """Site hook (connector transport): chunk written into the connector.
    ``started_at`` is the ``frame_timing_clock()`` stamp taken before the
    put; the site stamps ``meta.put_t_ns`` separately via
    ``stamp_chunk_put()`` (chunk transfer adapter) or
    ``stamp_chunk_payload()`` (native MRv2 connector transport)."""
    if not duplex_frame_timing_enabled():
        return
    log_frame_timing(
        "connector_put",
        key=key,
        stage=stage_id,
        ok=bool(ok),
        bytes=int(size) if isinstance(size, (int, float)) else 0,
        wrap_ms=(time.perf_counter() - started_at) * 1e3,
    )


def log_connector_get_event(
    key: str,
    stage_id: int,
    size: int,
    started_at: float,
    put_t_ns: int | None = None,
) -> None:
    """Site hook (connector transport): chunk read out of the connector.
    ``started_at`` is the ``frame_timing_clock()`` stamp taken before the
    get. ``put_t_ns`` is the chunk's ``meta.put_t_ns`` stamp, so
    ``chunk_age_ms`` is the put→get handoff age — valid across the producer
    and consumer processes because both stamps are host-scoped
    ``time.monotonic_ns()``; ``None`` (logged ``na``) when the producing
    side ran with the flag off."""
    if not duplex_frame_timing_enabled():
        return
    log_frame_timing(
        "connector_get",
        key=key,
        stage=stage_id,
        bytes=int(size),
        wrap_ms=(time.perf_counter() - started_at) * 1e3,
        chunk_age_ms=None if put_t_ns is None else (time.monotonic_ns() - put_t_ns) / 1e6,
    )


def log_stage1_decode_event(
    request_id: str | None,
    frames: int,
    started_at: float,
    num_req: int,
) -> None:
    """Site hook (PersonaPlex Code2Wav): decode of the new frames of a
    request, as part of the forward's shared batched decode pass. ``started_at``
    is the ``frame_timing_clock()`` stamp taken before the pass and closed by
    ``frame_timing_synchronize()``, so ``decode_ms`` covers GPU execution.
    ``num_req`` is the forward's batch size the decode ran under
    (RFC #7389 item 8)."""
    if not duplex_frame_timing_enabled():
        return
    log_frame_timing(
        "stage1_decode",
        request_id=request_id if request_id is not None else "unknown",
        frames=int(frames),
        num_req=int(num_req),
        decode_ms=(time.perf_counter() - started_at) * 1e3,
    )
