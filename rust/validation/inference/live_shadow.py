#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Opt-in live shadow of one real local two-stage Qwen3-TTS request against omni-shadow.

Takes the capture.py arguments plus ``--binary``; ``--output`` is the shadow report. See README.md.
Admission and finished stage outputs feed the Rust core before Python acts on them. The routes,
submits, cleanup and final audio that Python actually produced are observed separately and compared.
"""

from __future__ import annotations

import argparse
import functools
import json
import sys
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "shadow")]

import capture  # noqa: E402
from capture import RID, CaptureError, alias  # noqa: E402

STEPS = ("start", "complete0", "complete1")
SUBMIT_AFTER = {0: "start", 1: "complete0"}
RELEASE_WAIT_S = 10.0


class RejectedError(Exception):
    """Python behaviour outside the shadowed path; the argument is the invalidation label."""


def check(ok: bool, label: str) -> None:
    if not ok:
        raise RejectedError(label)


class LiveShadow(capture.Recorder):
    """Recorder that feeds hook events to a shadow and observes Python's actions as they happen.

    Python must act in one order: the ``start`` input, the Stage 0 submit, the ``complete0``
    input, the Stage 1 submit, the ``complete1`` input, then cleanup and the final output.
    Selections count only inside the open submit of their stage. Anything else invalidates.
    """

    def __init__(self, shadow) -> None:
        super().__init__()
        self.shadow = shadow
        self.rid: str | None = None
        self.phase = "idle"
        self.seq: dict[str, int] = {}
        self.members: dict[str, list[tuple[int, int]]] = {}
        self.enter: int | None = None
        self.frames: list[dict] = []
        self.routes: dict[int, dict] = {}
        self.parts: dict[str, dict] = {}
        self.observed: set[str] = set()
        self.released = threading.Event()
        self.bad = False
        self._mu = threading.RLock()

    def invalidate(self, reason: str) -> None:
        self.bad = True
        self.released.set()
        try:
            self.shadow.invalidate(reason)
        except Exception:
            pass

    def guard(self, label: str, fn, *args) -> None:
        """Run observer code unless already invalid; any failure invalidates instead of raising."""
        try:
            with self._mu:
                if not self.bad:
                    fn(*args)
        except RejectedError as e:
            self.invalidate(e.args[0])
        except CaptureError:
            self.invalidate("observation_rejected")
        except Exception:
            self.invalidate(label)

    def _send(self, step: str, orch, event: dict) -> None:
        members = []
        for s, pool in enumerate(orch.stage_pools):
            live = list(pool.live_replica_ids())
            single = len(live) == 1 and pool.is_replica_available(live[0])
            check(single and not pool.is_distributed and pool.stage_id == s, "unsupported_membership")
            members.append((s, capture._replica(live[0])))
        check([s for s, _ in members] == [0, 1], "unsupported_stages")
        frame = json.dumps(
            {
                "replicas": [
                    {
                        "input_addr": alias(s, r),
                        "output_addr": alias(s, r, 1),
                        "stage_id": s,
                        "status": "up",
                        "queue_length": 0,
                        "last_heartbeat": 0.0,
                        "registered_at": 0.0,
                    }
                    for s, r in members
                ],
                "timestamp": 0.0,
            }
        )
        attached = [{"stage_id": s, "input_addr": alias(s, r), "replica_id": r} for s, r in members]
        seq = self.shadow.send(frame, attached, event)
        check(type(seq) is int and seq >= 0, "send_rejected")
        self.seq[step] = seq
        self.members[step] = members

    def _observe(self, step: str, actions: list) -> None:
        check(step in self.seq and step not in self.observed, "unexpected_observation")
        self.observed.add(step)
        try:
            self.shadow.observe(self.seq[step], actions)
        except Exception as e:
            raise RejectedError("observe_failed") from e

    def on_admission(self, orch, msg) -> None:
        check(self.rid is None, "extra_request")
        self.rid = str(msg.request_id)
        check(orch.async_chunk is False, "unsupported_async_chunk")
        check(
            msg.entry_stage_id == 0 and msg.final_stage_id == 1 and msg.requested_replica_id is None,
            "unsupported_request",
        )
        check(all(p.get_bound_replica_id(self.rid) is None for p in orch.stage_pools), "prior_binding")
        self._send("start", orch, {"kind": "start", "id": RID})
        self.phase = "start"

    def on_output(self, orch, stage_id: int, replica_id: int, output) -> None:
        check(str(output.request_id) == self.rid, "unexpected_output")
        check(self.phase == f"routed{stage_id}", "out_of_order_output")
        check(type(replica_id) is int and replica_id == self.routes[stage_id]["chosen"], "output_replica")
        if output.finished:
            step = f"complete{stage_id}"
            self._send(step, orch, {"kind": "complete", "id": RID, "stage": stage_id})
            self.phase = step

    def on_final(self, outputs: list) -> None:
        check(self.phase in ("complete1", "released"), "out_of_order_final")
        check(len(outputs) == 1 and capture.audio_nonempty(outputs[0]), "final_output")
        output = outputs[0]
        check(
            output.finished is True
            and output.request_id == self.rid
            and output.stage_id == 1
            and output.replica_id == self.routes[1]["chosen"],
            "final_identity",
        )
        self.parts["terminal"] = {"kind": "terminal", "id": RID, "status": "completed"}
        self._observe_last()

    def _observe_last(self) -> None:
        if len(self.parts) == 2:
            self._observe("complete1", [self.parts["release"], self.parts["terminal"]])

    def add(self, kind: str, **fields) -> dict:
        event = super().add(kind, **fields)
        self.guard("observer_error", self._on_event, event)
        if kind == "release":
            self.released.set()
        return event

    def _on_event(self, e: dict) -> None:
        kind, stage = e["kind"], e.get("stage")
        check(kind not in ("probe_error", "talker_outside_select"), kind)
        if kind in ("select", "submit_enter", "submit"):
            check(e["request"] == self.rid, "extra_request")
        if kind == "submit_enter":
            check(self.phase == SUBMIT_AFTER.get(stage), "out_of_order_submit")
            self.phase, self.enter, self.frames = f"submit{stage}", e["seq"], []
        elif kind == "select":
            check(self.phase == f"submit{stage}" and e["submit"] == self.enter, "select_outside_submit")
            self.frames.append(e)
        elif kind == "submit":
            check(self.phase == f"submit{stage}" and e["enter"] == self.enter, "out_of_order_submit")
            route = capture._stage_route(stage, e, self.frames, self.enter)
            step = SUBMIT_AFTER[stage]
            sent = [m for m in self.members[step] if m[0] == stage]
            check([(stage, c) for c in route["candidates"]] == sent, "membership_changed")
            self.routes[stage] = route
            self.phase = f"routed{stage}"
            self._observe(
                step,
                [
                    {
                        "kind": "route",
                        "id": RID,
                        "stage": stage,
                        "candidates": [alias(stage, c) for c in route["candidates"]],
                        "selected": alias(stage, route["chosen"]),
                    },
                    {"kind": "submit", "id": RID, "stage": stage, "replica_id": route["chosen"]},
                ],
            )
        elif kind == "release":
            check(self.phase == "complete1", "out_of_order_release")
            rid, chosen = self.rid, [self.routes[0]["chosen"], self.routes[1]["chosen"]]
            check(e["ids"] == [rid] and e["stages"] == [0, 1], "release_mismatch")
            check(e["before"][rid][1] == chosen[1] and e["before"][rid][0] in (chosen[0], None), "release_mismatch")
            check(e["after"][rid] == (None, None), "release_mismatch")
            self.phase = "released"
            self.parts["release"] = {"kind": "release", "id": RID}
            self._observe_last()

    def wait_release(self) -> None:
        if "terminal" in self.parts:
            self.released.wait(RELEASE_WAIT_S)

    def close(self) -> None:
        """Record missing inputs or observations before the shadow is finished."""
        check(not set(STEPS) - set(self.seq), "missing_step")
        check(not set(STEPS) - self.observed, "missing_observation")


def hook(live: LiveShadow, orch_cls: type, base_cls: type) -> None:
    """Wrap admission and output routing so the shadow input is sent before Python acts."""
    orig_add, orig_route = orch_cls._handle_add_request, base_cls._route_output
    for f in (orig_add, orig_route):
        capture.require(not hasattr(f, "__wrapped__"), "orchestrator hook is already wrapped")

    @functools.wraps(orig_add)
    async def handle_add_request(self, msg):
        if live.armed:
            live.guard("hook_error", live.on_admission, self, msg)
        return await orig_add(self, msg)

    @functools.wraps(orig_route)
    async def route_output(self, stage_id, replica_id, output, req_state, stage_metrics):
        if live.armed:
            live.guard("hook_error", live.on_output, self, stage_id, replica_id, output)
        return await orig_route(self, stage_id, replica_id, output, req_state, stage_metrics)

    orch_cls._handle_add_request = handle_add_request
    base_cls._route_output = route_output


class Patched:
    """Restore the named class attributes on exit, whatever happened in between."""

    def __init__(self, *targets: tuple[type, str]) -> None:
        self.saved = [(cls, name, cls.__dict__.get(name, Patched)) for cls, name in targets]

    def __enter__(self) -> Patched:
        return self

    def __exit__(self, *exc) -> None:
        for cls, name, value in self.saved:
            if value is Patched:
                if name in cls.__dict__:
                    delattr(cls, name)
            else:
                setattr(cls, name, value)


def targets(pool_cls: type, orch_cls: type, base_cls: type) -> list[tuple[type, str]]:
    return [
        (pool_cls, "select_replica_id"),
        (pool_cls, "_select_talker_replica"),
        (pool_cls, "submit_initial"),
        (base_cls, "_release_request_bindings"),
        (orch_cls, "_handle_add_request"),
        (base_cls, "_route_output"),
    ]


def load_orchestrator(base_cls: type) -> type:
    mod = sys.modules[base_cls.__module__]
    orch_cls = mod.Orchestrator
    capture.require(
        orch_cls.__module__ == mod.__name__ and issubclass(orch_cls, base_cls),
        "Orchestrator is not defined in the verified source",
    )
    return orch_cls


def run(generate, shadow, pool_cls: type, orch_cls: type, base_cls: type) -> tuple[int, dict]:
    """Run ``generate`` once with the shadow attached; return the output count and the report.

    The shadow is finished and the hooks are restored however setup or inference ends.
    Errors from inference propagate unchanged; observer failures only invalidate the shadow.
    """
    live = LiveShadow(shadow)
    outputs: list = []
    report: dict = {}
    try:
        with Patched(*targets(pool_cls, orch_cls, base_cls)):
            capture.instrument(live, pool_cls, base_cls)
            hook(live, orch_cls, base_cls)
            live.armed = True
            try:
                outputs.extend(generate())
                live.guard("final_output", live.on_final, outputs)
                live.wait_release()
            finally:
                live.armed = False
    finally:
        live.guard("observer_error", live.close)
        try:
            report = shadow.finish() or {}
        except Exception:
            report = {}
    return len(outputs), report


class NullShadow:
    def send(self, frame, attached, event) -> int:
        return -1

    def observe(self, seq, actions) -> None:
        pass

    def invalidate(self, reason) -> None:
        pass

    def finish(self) -> dict:
        return {"status": "incomplete", "reason": "shadow_unavailable"}


def open_shadow(binary: Path, output: Path):
    try:
        from observer import Shadow

        output.parent.mkdir(parents=True, exist_ok=True)
        return Shadow(binary, output, cursors=(0, 0), capacity=len(STEPS))
    except Exception:
        return NullShadow()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, help="Local Qwen3-TTS CustomVoice checkpoint directory")
    ap.add_argument("--deploy-config", required=True, help="Two-stage deploy YAML (eager, async_chunk: false)")
    ap.add_argument("--output", required=True, type=Path, help="Shadow report path; a .trace.json replay is added")
    ap.add_argument("--example", required=True, help=f"Pinned {capture.EXAMPLE_FILE}")
    ap.add_argument("--binary", required=True, type=Path, help="omni-shadow executable")
    ap.add_argument("--source-commit", choices=tuple(capture.REVISIONS), default=capture.PIN)
    args = ap.parse_args()

    pool_cls, base_cls = capture.load_pinned_classes(args.source_commit)
    orch_cls = load_orchestrator(base_cls)
    example = capture.load_example(args.example)
    from vllm_omni import Omni

    info = {k: [v] for k, v in capture.PROMPT.items()} | {"max_new_tokens": [256]}
    prompt = {"prompt_token_ids": [0] * example._estimate_prompt_len(info, args.model), "additional_information": info}
    omni = Omni(model=args.model, deploy_config=args.deploy_config, stage_init_timeout=480, init_timeout=720)
    try:
        shadow = open_shadow(args.binary, args.output)
        count, report = run(lambda: omni.generate([prompt]), shadow, pool_cls, orch_cls, base_cls)
    finally:
        omni.close()
    status = report.get("status", "incomplete")
    print(f"shadow {status}: outputs {count}, reason {report.get('reason')}")
    return 0 if status == "match" and count == 1 else 1


if __name__ == "__main__":
    try:
        code = main()
    except CaptureError as e:
        print(f"live shadow rejected: {e}", file=sys.stderr)
        code = 1
    sys.exit(code)
