# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Fail-open shadow comparison of Python routing actions with the ``omni-shadow`` worker.

One :class:`Shadow` owns one worker process for one bounded run. The caller sends
each sanitized step with :meth:`Shadow.send` and later reports the actions Python
took with :meth:`Shadow.observe`. Neither call performs I/O or waits on the worker:
validated JSON lines go to a bounded queue drained by a writer thread, worker
responses are read by a reader thread, and a comparator thread compares each step
as soon as both sides are present. The worker only ever receives ``Reset`` and
``Step`` lines with the frame, attachments and event. Expected actions and times
stay in this process.

Any fault invalidates the stream with a static label and stops further comparison:
``spawn``, ``invalid_config``, ``invalid_input``, ``invalid_observation``,
``unknown_observation``, ``duplicate_observation``, ``capacity``, ``queue_full``,
``pipe``, ``protocol``, ``worker_exit``, ``worker_status``, ``stall``,
``missing_response``, ``missing_observation``, ``internal``, ``trace_write``,
``report_write`` or ``caller:<label>``. A response nested too deeply to decode is a
``protocol`` fault. Worker stderr is discarded and exception text is never recorded.

On POSIX the worker runs in its own session. :meth:`Shadow.finish` closes the worker
input and waits at most ``timeout`` seconds for the remaining responses and exit. If
the worker is still running, or its exit leaves the pipes held open, for example by
a child process, the whole process group is terminated and then killed. ``finish``
returns within ``timeout + 6 * KILL_GRACE_S`` and never closes a stream that a blocked
thread still holds. The report's ``status`` is ``match`` only if every sent step was
compared equal, the worker exited with status 0, nothing was invalidated and both the
replay file and the report were saved. It is ``mismatch`` if some step differed and
nothing was invalidated, because a later fault such as an extra worker line can mean
the responses were misaligned. Everything else is ``incomplete``. ``first_difference``
always holds the lowest differing step and the first differing action index,
including in ``incomplete`` reports.
``overlap`` records counts and monotonic millisecond offsets proving whether the
first worker response arrived before the last input and before ``finish``.

The replay file is a TraceV1 accepted by ``omni-replay``. It holds the longest
prefix of sent steps that have a Python observation, with that observation as
``expected``, so a mismatch inside the prefix reproduces offline. ``output`` must be
a path. Any report or replay file already at the output paths is removed when the
run starts, so files left after a run always belong to it. A replay file that cannot
be written makes the run ``incomplete`` with reason ``trace_write``. A report that
cannot be saved makes the returned report ``incomplete`` with reason ``report_write``,
unless it was already ``incomplete``, and its replay file is removed.
"""

from __future__ import annotations

import hashlib
import json
import os
import queue
import signal
import subprocess
import threading
import time
from pathlib import Path

MAX_CAPACITY = 4096
MAX_TIMEOUT_S = 600.0
MAX_FRAME_CHARS = 1 << 16
MAX_STEP_CHARS = 1 << 17
MAX_ATTACHED = 64
MAX_ADDR_CHARS = 256
MAX_ACTIONS = 64
MAX_ACTIONS_CHARS = 1 << 14
MAX_LINE_BYTES = 1 << 16
KILL_GRACE_S = 1.0
TRACE_VERSION = 1

_LOWER = frozenset("abcdefghijklmnopqrstuvwxyz")
_LABEL_CHARS = _LOWER | frozenset("0123456789_")
_STOP = object()


def _reject(_name: str) -> None:
    raise ValueError("non-finite number")


def _strict(pairs: list) -> dict:
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("duplicate key")
        out[key] = value
    return out


def _loads(text: str):
    return json.loads(text, object_pairs_hook=_strict, parse_constant=_reject)


def _dumps(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _canon(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))


def _uint(x, bound: int = 1 << 32) -> bool:
    return type(x) is int and 0 <= x < bound


def _flat_envelope(obj) -> bool:
    """Mirror the trace rule: string ``kind``, non-blank ``id``, scalar or scalar-array values."""
    if type(obj) is not dict:
        return False
    kind, rid = obj.get("kind"), obj.get("id")
    if type(kind) is not str or not kind or type(rid) is not str or not rid.strip():
        return False
    for key, value in obj.items():
        if type(key) is not str or isinstance(value, dict):
            return False
        if isinstance(value, (list, tuple)) and any(isinstance(x, (dict, list, tuple)) for x in value):
            return False
    return True


def _attached_ok(attached) -> bool:
    if type(attached) is not list or len(attached) > MAX_ATTACHED:
        return False
    addrs, slots = set(), set()
    for a in attached:
        if type(a) is not dict or a.keys() != {"stage_id", "input_addr", "replica_id"}:
            return False
        stage, addr, replica = a["stage_id"], a["input_addr"], a["replica_id"]
        if not (_uint(stage) and _uint(replica) and type(addr) is str and 0 < len(addr) <= MAX_ADDR_CHARS):
            return False
        if (stage, addr) in addrs or (stage, replica) in slots:
            return False
        addrs.add((stage, addr))
        slots.add((stage, replica))
    return True


def _label_ok(text) -> bool:
    return type(text) is str and 0 < len(text) <= 48 and text[0] in _LOWER and _LABEL_CHARS.issuperset(text)


def _remove(path: Path) -> bool:
    try:
        path.unlink(missing_ok=True)
        return True
    except OSError:
        return False


def _write_json(path: Path, obj: dict) -> bool:
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, path)
        return True
    except (OSError, ValueError):
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        return False


class Shadow:
    """One bounded, isolated shadow run against an ``omni-shadow`` worker binary."""

    def __init__(self, binary, output, *, cursors=(0, 0), capacity=256, timeout=5.0) -> None:
        self._t0 = time.monotonic()
        self._lock = threading.Lock()
        self._flag = threading.Lock()
        self._reason: str | None = None
        self._closed = False
        self._report: dict | None = None
        self._output: Path | None = None
        self._cursors = (0, 0)
        self._capacity = 0
        self._timeout = 0.0
        self._next = 0
        self._lines: list[tuple[int, bytes]] = []
        self._frame_ok: str | None = None
        self._last_input_ms: int | None = None
        self._received = 0
        self._first_response_ms: int | None = None
        self._inputs_at_first_response: int | None = None
        self._expected: dict[int, list] = {}
        self._compared = 0
        self._actions = 0
        self._mismatches = 0
        self._first_difference: dict | None = None
        self._proc: subprocess.Popen | None = None
        self._writer: threading.Thread | None = None
        self._reader: threading.Thread | None = None
        self._comparator: threading.Thread | None = None
        try:
            self._start(binary, output, cursors, capacity, timeout)
        except Exception:
            self._fail("internal")

    def _start(self, binary, output, cursors, capacity, timeout) -> None:
        if not (
            isinstance(cursors, (tuple, list))
            and len(cursors) == 2
            and all(_uint(c, 1 << 63) for c in cursors)
            and _uint(capacity)
            and 1 <= capacity <= MAX_CAPACITY
            and type(timeout) in (int, float)
            and 0 < timeout <= MAX_TIMEOUT_S
        ):
            self._fail("invalid_config")
            return
        try:
            self._output = Path(output)
        except TypeError:
            self._fail("invalid_config")
            return
        for path in (self._output, self._trace_path()):
            _remove(path)
        self._cursors = (cursors[0], cursors[1])
        self._capacity = capacity
        self._timeout = float(timeout)
        self._outq: queue.Queue = queue.Queue(maxsize=capacity + 2)
        self._inbox: queue.Queue = queue.Queue(maxsize=2 * capacity + 4)
        try:
            self._proc = subprocess.Popen(
                [os.fspath(binary)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                close_fds=True,
                start_new_session=os.name == "posix",
            )
        except (OSError, ValueError, TypeError, subprocess.SubprocessError):
            self._fail("spawn")
            return
        self._outq.put_nowait(_dumps({"kind": "Reset", "cursors": list(self._cursors)}).encode() + b"\n")
        self._writer = threading.Thread(target=self._write_loop, name="shadow-writer", daemon=True)
        self._reader = threading.Thread(target=self._read_loop, name="shadow-reader", daemon=True)
        self._comparator = threading.Thread(target=self._compare_loop, name="shadow-compare", daemon=True)
        for thread in (self._comparator, self._reader, self._writer):
            thread.start()

    def _ms(self) -> int:
        return int((time.monotonic() - self._t0) * 1000)

    def _fail(self, reason: str) -> None:
        with self._flag:
            if self._reason is None:
                self._reason = reason

    def send(self, frame: str, attached: list, event: dict) -> int:
        """Queue one step for the worker and return its sequence number. Never blocks or raises."""
        seq = -1
        try:
            line = None
            if self._reason is None and not self._closed:
                try:
                    line = self._step_line(frame, attached, event)
                except Exception:
                    line = None
            with self._lock:
                seq = self._next
                self._next += 1
                if self._reason is not None or self._closed:
                    return seq
                if line is None:
                    self._fail("invalid_input")
                elif seq >= self._capacity:
                    self._fail("capacity")
                else:
                    t = self._ms()
                    self._lines.append((t, line))
                    self._last_input_ms = t
                    try:
                        self._outq.put_nowait(line)
                    except queue.Full:
                        self._fail("queue_full")
        except Exception:
            self._fail("internal")
        return seq

    def _step_line(self, frame, attached, event) -> bytes | None:
        if type(frame) is not str or not frame or len(frame) > MAX_FRAME_CHARS:
            return None
        if frame != self._frame_ok:
            _loads(frame)
            self._frame_ok = frame
        if not _attached_ok(attached) or not _flat_envelope(event):
            return None
        text = _dumps({"kind": "Step", "frame": frame, "attached": attached, "event": event})
        if len(text) > MAX_STEP_CHARS:
            return None
        return text.encode("utf-8") + b"\n"

    def observe(self, seq: int, actions: list) -> None:
        """Record the actions Python took for ``seq``. Never blocks or raises."""
        try:
            if self._reason is not None or self._closed:
                return
            if type(seq) is not int or not 0 <= seq < len(self._lines):
                self._fail("unknown_observation")
                return
            if type(actions) is not list or len(actions) > MAX_ACTIONS or not all(_flat_envelope(a) for a in actions):
                self._fail("invalid_observation")
                return
            text = _dumps(actions)
            if len(text) > MAX_ACTIONS_CHARS:
                self._fail("invalid_observation")
                return
            self._inbox.put_nowait(("py", seq, text))
        except queue.Full:
            self._fail("queue_full")
        except Exception:
            self._fail("invalid_observation")

    def invalidate(self, reason: str) -> None:
        """Mark the stream unusable with a static lowercase label."""
        try:
            label = reason if _label_ok(reason) else "invalid_label"
            self._fail("caller:" + label)
        except Exception:
            self._fail("internal")

    def _write_loop(self) -> None:
        stdin = self._proc.stdin
        try:
            while True:
                item = self._outq.get()
                if item is _STOP or self._reason is not None:
                    break
                stdin.write(item)
                stdin.flush()
        except (OSError, ValueError):
            self._fail("pipe")
        except Exception:
            self._fail("internal")
        finally:
            try:
                stdin.close()
            except (OSError, ValueError):
                pass

    def _read_loop(self) -> None:
        stdout = self._proc.stdout
        reset = False
        try:
            while True:
                raw = stdout.readline(MAX_LINE_BYTES + 1)
                if not raw:
                    if not self._closed:
                        self._fail("worker_exit")
                    return
                t = self._ms()
                if not raw.endswith(b"\n"):
                    self._fail("protocol")
                    return
                value = _loads(raw.decode("utf-8"))
                if not reset:
                    if type(value) is not list or value:
                        self._fail("protocol")
                        return
                    reset = True
                    continue
                if type(value) is not list or len(value) > MAX_ACTIONS or not all(_flat_envelope(a) for a in value):
                    self._fail("protocol")
                    return
                seq = self._received
                if seq >= len(self._lines):
                    self._fail("protocol")
                    return
                self._received = seq + 1
                if self._first_response_ms is None:
                    self._first_response_ms = t
                    self._inputs_at_first_response = len(self._lines)
                self._inbox.put_nowait(("rust", seq, value))
        except queue.Full:
            self._fail("queue_full")
        except (ValueError, RecursionError):
            self._fail("protocol")
        except OSError:
            self._fail("pipe")
        except Exception:
            self._fail("internal")

    def _compare_loop(self) -> None:
        pending: dict[int, list] = {}
        while True:
            msg = self._inbox.get()
            if msg is _STOP:
                return
            if self._reason is not None:
                continue
            try:
                side, seq, payload = msg
                if side == "py":
                    if seq in self._expected:
                        self._fail("duplicate_observation")
                        continue
                    expected = _loads(payload)
                    self._expected[seq] = expected
                    if seq in pending:
                        self._check(seq, expected, pending.pop(seq))
                elif seq in self._expected:
                    self._check(seq, self._expected[seq], payload)
                else:
                    pending[seq] = payload
            except Exception:
                self._fail("internal")

    def _check(self, seq: int, expected: list, actual: list) -> None:
        self._actions += len(expected)
        left, right = [_canon(a) for a in expected], [_canon(a) for a in actual]
        if left != right:
            self._mismatches += 1
            if self._first_difference is None or seq < self._first_difference["step"]:
                index = next(
                    (i for i, (e, a) in enumerate(zip(left, right)) if e != a),
                    min(len(left), len(right)),
                )
                self._first_difference = {
                    "step": seq,
                    "index": index,
                    "expected": expected[index] if index < len(expected) else None,
                    "actual": actual[index] if index < len(actual) else None,
                }
        self._compared += 1

    def finish(self) -> dict:
        """Stop the worker within a bounded time, save the report and replay file, and return the report."""
        if self._report is not None:
            return self._report
        try:
            self._report = self._finish()
        except Exception:
            self._fail("internal")
            self._kill()
            self._report = {
                "status": "incomplete",
                "reason": self._reason,
                "steps": 0,
                "actions": 0,
                "first_difference": None,
            }
        return self._report

    def _finish(self) -> dict:
        with self._lock:
            self._closed = True
            finish_ms = self._ms()
            sent = len(self._lines)
        responses_at_finish = self._received
        compared_at_finish = self._compared
        returncode = None
        if self._proc is not None:
            deadline = time.monotonic() + self._timeout
            try:
                self._outq.put_nowait(_STOP)
            except queue.Full:
                self._fail("queue_full")
            if self._reason is None:
                self._reader.join(max(0.0, deadline - time.monotonic()))
                if self._reader.is_alive():
                    self._fail("stall")
            if self._reason is not None:
                deadline = time.monotonic()
            returncode = self._reap(deadline)
            if not self._drained(time.monotonic() + KILL_GRACE_S):
                self._fail("stall")
            if returncode is not None and returncode != 0:
                self._fail("worker_status")
            if self._received < sent:
                self._fail("missing_response")
            try:
                self._inbox.put(_STOP, timeout=KILL_GRACE_S)
            except queue.Full:
                self._fail("queue_full")
            if self._comparator is not None and self._comparator.ident is not None:
                self._comparator.join(KILL_GRACE_S)
                if self._comparator.is_alive():
                    self._fail("stall")
            for thread, pipe in ((self._reader, self._proc.stdout), (self._writer, self._proc.stdin)):
                if thread is None or not thread.is_alive():
                    try:
                        pipe.close()
                    except (OSError, ValueError):
                        pass
        if len(self._expected) < sent:
            self._fail("missing_observation")

        trace = self._trace()
        trace_name = None
        if self._output is not None:
            trace_path = self._trace_path()
            if not _remove(trace_path) or (trace["steps"] and not _write_json(trace_path, trace)):
                self._fail("trace_write")
            elif trace["steps"]:
                trace_name = trace_path.name

        if self._first_difference is not None and self._reason is None:
            status, reason = "mismatch", "action_mismatch"
        elif self._reason is None and sent > 0 and self._compared == sent:
            status, reason = "match", None
        else:
            status, reason = "incomplete", self._reason or ("no_steps" if sent == 0 else "uncompared")

        first = self._first_response_ms
        report = {
            "status": status,
            "reason": reason,
            "steps": self._compared,
            "actions": self._actions,
            "first_difference": self._first_difference,
            "mismatches": self._mismatches,
            "sent": sent,
            "received": self._received,
            "observed": len(self._expected),
            "returncode": returncode,
            "trace": trace_name,
            "trace_steps": len(trace["steps"]),
            "overlap": {
                "first_response_ms": first,
                "last_input_ms": self._last_input_ms,
                "finish_ms": finish_ms,
                "inputs_before_first_response": self._inputs_at_first_response,
                "responses_before_finish": responses_at_finish,
                "compared_before_finish": compared_at_finish,
                "first_response_before_last_input": (
                    self._inputs_at_first_response is not None and self._inputs_at_first_response < sent
                ),
                "first_response_before_finish": responses_at_finish > 0,
            },
        }
        if self._output is not None and not _write_json(self._output, report):
            if status != "incomplete":
                report["status"], report["reason"] = "incomplete", "report_write"
            if trace_name is not None and _remove(self._trace_path()):
                report["trace"] = None
        return report

    def _trace_path(self) -> Path:
        return Path(str(self._output) + ".trace.json")

    def _trace(self) -> dict:
        snapshots: dict[str, str] = {}
        steps = []
        for seq, (time_ms, line) in enumerate(self._lines):
            if seq not in self._expected:
                break
            step = _loads(line.decode("utf-8"))
            frame = step["frame"]
            digest = hashlib.sha256(frame.encode("utf-8")).hexdigest()
            snapshots[digest] = frame
            steps.append(
                {
                    "time_ms": time_ms,
                    "snapshot": digest,
                    "attached": step["attached"],
                    "event": step["event"],
                    "expected": self._expected[seq],
                }
            )
        return {
            "version": TRACE_VERSION,
            "snapshots": snapshots,
            "cursors": {"0": self._cursors[0], "1": self._cursors[1]},
            "steps": steps,
        }

    def _reap(self, deadline: float) -> int | None:
        try:
            code = self._proc.wait(max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            self._fail("stall")
            return self._kill()
        if self._drained(time.monotonic() + KILL_GRACE_S):
            return code
        self._fail("stall")
        self._kill()
        return code

    def _drained(self, end: float) -> bool:
        threads = [t for t in (self._reader, self._writer) if t is not None and t.ident is not None]
        for thread in threads:
            thread.join(max(0.0, end - time.monotonic()))
        return not any(t.is_alive() for t in threads)

    def _signal(self, kill: bool) -> None:
        proc = self._proc
        try:
            if os.name == "posix":
                os.killpg(proc.pid, signal.SIGKILL if kill else signal.SIGTERM)
            elif proc.poll() is None:
                (proc.kill if kill else proc.terminate)()
        except OSError:
            pass

    def _kill(self) -> int | None:
        """Terminate, then kill the worker's process group until the worker and the pipe threads are done."""
        proc = self._proc
        if proc is None:
            return None
        code = None
        for kill in (False, True):
            if proc.poll() is not None and self._drained(time.monotonic()):
                return proc.returncode
            end = time.monotonic() + KILL_GRACE_S
            self._signal(kill)
            try:
                code = proc.wait(KILL_GRACE_S)
            except subprocess.TimeoutExpired:
                continue
            if self._drained(end):
                break
        return proc.poll() if code is None else code
