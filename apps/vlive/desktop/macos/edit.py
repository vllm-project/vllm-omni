# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Opt-in reversible AX edits for controlled TextEdit trials. Only a local test driver may grant input."""

import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import ApplicationServices
import objc
import Quartz

from .observe import Observer, UnavailableError, attr

WATCHED_INPUT = (
    Quartz.kCGEventKeyDown,
    Quartz.kCGEventFlagsChanged,
    Quartz.kCGEventLeftMouseDown,
    Quartz.kCGEventRightMouseDown,
    Quartz.kCGEventOtherMouseDown,
    Quartz.kCGEventScrollWheel,
)


def input_counts():
    """Read counts only. No event tap, key codes or keyboard contents."""
    if not Quartz.CGPreflightListenEventAccess():
        raise UnavailableError("Input Monitoring permission required")
    return tuple(
        Quartz.CGEventSourceCounterForEventType(Quartz.kCGEventSourceStateHIDSystemState, k) for k in WATCHED_INPUT
    )


@dataclass(frozen=True)
class Source:
    layout: tuple
    generation: int
    revision: int
    value: str
    focused: bool
    captured_ns: int


def supported_text(value):
    return isinstance(value, str) and len(value) <= 256 and value.isprintable()


def outcome(status, reason, over=False):
    result = "nothing was done: " + reason if status == "blocked" else reason
    return {"status": status, "reason": reason, "result": result, "over": over}


class EditTrial:
    """A local controller grants writes separately. Never accept a target from a step."""

    def __init__(self, document: Path):
        self.observer = Observer(document)
        self._lock = threading.Lock()
        self._writer = threading.Lock()
        self._sources: dict[str, Source] = {}
        self._writing = False
        self._seen = set()
        self._baseline = None
        self._revision = 0
        self._stop = threading.Event()
        self._monitor = None
        self.revoked_ns = None
        self.stop_reason = None
        self.takeover_kind = None
        self.dispatches = []
        self._barrier_ns = 0

    @property
    def revoked(self):
        return self.revoked_ns is not None

    def grant(self, document: Path):
        """Only the local test driver may call this after open, on a temporary .txt file."""
        with self._lock:
            path = document.resolve(strict=True)
            if (
                self.revoked
                or self._baseline is not None
                or not self.observer.opened
                or path.as_uri() != self.observer.target.url
                or path.suffix != ".txt"
                or not path.is_relative_to(Path(tempfile.gettempdir()).resolve())
            ):
                raise UnavailableError("Trial requires the selected temporary plain text document")
            self.observer.target.layout()
            self._sources.clear()
            self._baseline = input_counts()
            self._monitor = threading.Thread(target=self._watch, daemon=True)
            self._monitor.start()

    def _watch(self):
        while not self._stop.wait(0.01):
            with self._lock:
                if self._interrupted():
                    break
        self.observer.revoke()

    def _interrupted(self):
        if self.revoked:
            return True
        try:
            for kind, count, original in zip(WATCHED_INPUT, input_counts(), self._baseline):
                if count != original:
                    self.takeover_kind = kind
                    self._stop_input("takeover")
                    break
        except (UnavailableError, objc.error):
            self._stop_input("monitor_unavailable")
        return self.revoked

    def _stop_input(self, reason):
        if not self.revoked:
            self.stop_reason = reason
            self.revoked_ns = time.monotonic_ns()
            self._sources.clear()
            self.observer.stop()
            self._stop.set()

    def wait_stopped(self, timeout):
        return self._stop.wait(timeout)

    def stop(self):
        with self._lock:
            self._stop_input("stopped")

    def revoke(self):
        self.stop()
        if self._monitor:
            self._monitor.join()
        self.observer.revoke()

    def advance_turn(self):
        with self._lock:
            self._sources.clear()
            self._barrier_ns = time.monotonic_ns()
            self._revision += 1
            return self._revision

    def call(self, method, arg=None):
        if method == "close":
            self.revoke()
            return {}
        if method == "act":
            if not self._writer.acquire(blocking=False):
                return outcome("blocked", "busy", self.revoked)
            try:
                with objc.autorelease_pool():
                    result = self._act(arg)
                    if isinstance(arg, dict) and isinstance(arg.get("action_id"), str):
                        result["action_id"] = arg["action_id"]
                    return result
            finally:
                self._writer.release()
        if self.revoked:
            raise ValueError(f"Trial revoked: {self.stop_reason}")
        if method != "look":
            return self.observer.call(method, arg)
        with objc.autorelease_pool():
            return self._look()

    def _look(self):
        with self._lock:
            turn = self._revision
            barrier = self._barrier_ns
            granted = self._baseline is not None
        target = self.observer.target
        before = attr(target.editor, "Value") if granted else None
        try:
            sample = self.observer.look(after_ns=time.monotonic_ns() if granted else barrier)
        except ValueError:
            with self._lock:
                self._stop_input("capture_failed")
            raise ValueError(f"Trial revoked: {self.stop_reason}") from None
        after = attr(target.editor, "Value") if granted else None
        stamp = int(sample["captured_at_ns"])
        with self._lock:
            if self.revoked:
                raise ValueError(f"Trial revoked: {self.stop_reason}")
            if turn != self._revision or stamp <= self._barrier_ns or self._writing:
                raise ValueError("Observation invalidated")
            sample["task_revision"] = turn
            if granted:
                if not supported_text(before) or before != after:
                    self._sources.clear()
                    raise ValueError(
                        "Unsupported original text" if before == after else "Document changed during capture"
                    )
                # A local grant permits editing, but the Web agent must still confirm each replacement.
                sample["controls"][0]["asks"] = True
                self._sources[sample["observation_id"]] = Source(
                    self.observer.layout,
                    sample["window_generation"],
                    turn,
                    before,
                    sample["controls"][0]["isFocused"],
                    stamp,
                )
                if len(self._sources) > 48:
                    del self._sources[next(iter(self._sources))]
            return sample

    def _act(self, step):
        with self._lock:
            if self.revoked:
                return outcome("blocked", self.stop_reason, True)
            if self._baseline is None:
                return outcome("blocked", "read_only")
            if not isinstance(step, dict):
                return outcome("blocked", "invalid_step")
            key = step.get("action_id")
            if not isinstance(key, str) or not 0 < len(key) <= 128:
                return outcome("blocked", "invalid_id")
            if key in self._seen:
                return outcome("blocked", "duplicate")
            if len(self._seen) >= 256:
                self._stop_input("trial_limit")
                return outcome("blocked", "trial_limit", True)
            self._seen.add(key)
            if type(step.get("task_revision")) is not int or step["task_revision"] != self._revision:
                return outcome("blocked", "stale_task")
            token = step.get("observation_id")
            source = self._sources.get(token) if isinstance(token, str) else None
            if (
                source is None
                or step.get("window_id") != self.observer.window_id
                or type(step.get("window_generation")) is not int
                or step["window_generation"] != source.generation
            ):
                return outcome("blocked", "stale_source")
            del self._sources[token]
            text = step.get("text")
            if (
                step.get("do") != "type"
                or type(step.get("on")) is not int
                or step.get("on") != 1
                or not supported_text(text)
            ):
                return outcome("blocked", "unsupported")
        target = self.observer.target
        try:
            same = target.layout() == source.layout and attr(target.editor, "Value") == source.value
            focused = source.focused and target.focused()
        except (UnavailableError, objc.error):
            same = focused = False
        with self._lock:
            if self._interrupted():
                return outcome("blocked", self.stop_reason, True)
            if source.revision != self._revision:
                return outcome("blocked", "stale_task")
            if source.generation != self.observer.generation:
                return outcome("blocked", "stale_source")
            if not same or not focused:
                self._stop_input("target_changed" if not same else "focus_lost")
                return outcome("blocked", self.stop_reason, True)
            if (
                source.captured_ns <= self._barrier_ns
                or not 0 <= time.monotonic_ns() - source.captured_ns <= 3_000_000_000
            ):
                return outcome("blocked", "stale_frame")
            if text == source.value:
                return outcome("unchanged", "already_applied")
            self._sources.clear()
            self._writing = True
            self.dispatches.append(time.monotonic_ns())
        reason = "dispatch_uncertain"
        verified = False
        try:
            error = ApplicationServices.AXUIElementSetAttributeValue(target.editor, "AXValue", text)
            reason = "readback_failed"
            verified = not error and target.layout() == source.layout and attr(target.editor, "Value") == text
        except (UnavailableError, ValueError, objc.error):
            verified = False
        finally:
            with self._lock:
                self._barrier_ns = time.monotonic_ns()
                self._writing = False
                if not verified:
                    self._stop_input(reason)
        if not verified:
            return outcome("uncertain", reason, True)
        return outcome("applied", "updated Document", self.revoked)
