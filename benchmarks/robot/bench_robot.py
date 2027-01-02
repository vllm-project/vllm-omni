#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Multi-robot benchmark for the OpenPI robot policy endpoint.

Each simulated robot holds one websocket to ``/v1/realtime/robot/openpi`` and
waits for every reply before sending again, as the protocol requires. Robots
send observations built from a per-model profile (see ``robot_workload.py``)
at a chosen pace, and the benchmark reports robot-side metrics: latency
percentiles, time robots spend with no action to execute, deadline misses, and
the largest robot count that meets the deadline.

Examples::

    # Peak load, 1/2/4/8 robots back to back
    python benchmarks/robot/bench_robot.py --profile pi05 --num-robots 1,2,4,8 --mode closed

    # 15 Hz robots executing 8 of each chunk's actions, asking again with 4 left
    python benchmarks/robot/bench_robot.py --profile dreamzero-droid --num-robots 1,2,4 \\
        --mode async --control-hz 15 --exec-steps 8 --prefetch-steps 4 --episode-length 20

    # Check that batching does not change actions: run robot 3 alone, then compare
    python benchmarks/robot/bench_robot.py --profile pi05 --num-robots 8 --seed 0 --save-actions conc.npz
    python benchmarks/robot/bench_robot.py --profile pi05 --num-robots 1 --robot-offset 3 --seed 0 \\
        --save-actions alone3.npz
    python benchmarks/robot/bench_robot.py --compare conc.npz alone3.npz
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import json
import math
import sys
import time
import uuid
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from robot_metrics import RequestRecord, capacity, format_table, summarize  # noqa: E402
from robot_workload import MODES, PROFILES, ObservationFactory, Pacing  # noqa: E402

DEFAULT_PATH = "/v1/realtime/robot/openpi"
WARMUP_ROBOT_BASE = 1_000_000_000


def _codec():
    """Imported lazily so ``--list-profiles`` and ``--compare`` work without vllm-omni."""
    from vllm_omni.protocol.numpy_msgpack import pack, unpack

    return pack, unpack


def _connect():
    """Imported lazily, like ``_codec``."""
    from websockets.asyncio.client import connect

    return connect


class SweepAbortedError(RuntimeError):
    """A robot count could not finish, e.g. the server closed a connection."""


def request_seed(base_seed: int, robot_id: int, index: int) -> int:
    """Per-request seed, the same whether a robot runs with others or alone."""
    return base_seed + robot_id * 1_000_000 + index


def is_error_reply(reply: Any) -> bool:
    """Whether the server answered with an OpenPI error message."""
    return isinstance(reply, Mapping) and reply.get("type") == "error"


def action_arrays(reply: Any) -> dict[str, np.ndarray]:
    """Actions as ``{name: array}``; a dense reply is named ``actions``."""
    if isinstance(reply, Mapping):
        return {str(key): np.asarray(value) for key, value in reply.items()}
    return {"actions": np.asarray(reply)}


def reply_problem(reply: Any, handshake: Mapping[str, Any], exec_steps: int = 0) -> str | None:
    """Why a non-error reply is unusable, or ``None`` if it holds usable actions.

    The reply must pass the server's own action contract for the handshake
    (``vllm_omni/entrypoints/openpi/action_contract.py``) and hold at least
    ``exec_steps`` actions.
    """
    from vllm_omni.entrypoints.openpi.action_contract import validate_action_output

    try:
        validate_action_output(reply, None, handshake)
    except (TypeError, ValueError) as exc:
        return f"invalid actions: {exc}"
    for array in action_arrays(reply).values():
        if exec_steps > 1 and array.ndim < 2:
            return f"actions have no time axis, --exec-steps needs {exec_steps}"
        if array.ndim >= 2 and array.shape[-2] < exec_steps:
            return f"{array.shape[-2]} actions returned, --exec-steps needs {exec_steps}"
    return None


class RobotClient:
    """One simulated robot: its socket, observation stream and pacing."""

    def __init__(self, robot_id: int, args: argparse.Namespace, pacing: Pacing, run_tag: str) -> None:
        self.robot_id = robot_id
        self.args = args
        self.pacing = pacing
        self.run_tag = run_tag
        self.records: list[RequestRecord] = []
        self.actions: dict[str, np.ndarray] = {}
        self.handshake: dict[str, Any] = {}
        self._pack, self._unpack = _codec()

    def _session_id(self, episode: int) -> str:
        """Session id, unique per run, robot and episode."""
        return f"bench-{self.run_tag}-r{self.robot_id}-e{episode}"

    async def _round_trip(self, websocket, payload: bytes) -> Any:
        """Send one message and return the decoded reply, within ``--request-timeout``."""
        await websocket.send(payload)
        timeout = self.args.request_timeout or None
        return self._unpack(await asyncio.wait_for(websocket.recv(), timeout))

    async def _reset(self, websocket) -> None:
        """Close this connection's sessions on the server."""
        reply = await self._round_trip(websocket, self._pack({"endpoint": "reset"}))
        if not (isinstance(reply, Mapping) and reply.get("status") == "reset successful"):
            raise RuntimeError(f"unexpected reset reply: {reply!r}")

    async def _warmup(self, websocket, handshake: Mapping[str, Any]) -> None:
        """Untimed requests on their own session and observation stream (robot id
        offset by ``WARMUP_ROBOT_BASE``), so the timed observations are not shifted,
        followed by a reset so the timed phase starts with a fresh session."""
        args = self.args
        factory = ObservationFactory(
            PROFILES[args.profile],
            handshake,
            robot_id=WARMUP_ROBOT_BASE + self.robot_id,
            seed=args.seed or 0,
            prompt=args.prompt,
            state_dim=args.state_dim,
            static=True,
        )
        for index in range(args.warmup):
            obs = factory.next(first=index == 0)
            obs["session_id"] = self._session_id(-1)
            reply = await self._round_trip(websocket, self._pack(obs))
            if is_error_reply(reply):
                raise RuntimeError(f"warmup failed: {reply.get('message')}")
            if problem := reply_problem(reply, handshake, self.pacing.exec_steps):
                raise RuntimeError(f"warmup failed: {problem}")
        if args.warmup:
            await self._reset(websocket)

    async def _wait_for_start(self, websocket, ready: asyncio.Barrier, start: asyncio.Future) -> float:
        """Wait until every robot has warmed up and return the shared start time.

        Robots that finish warmup early can wait for many round trips of the
        others, so they keep their connection alive meanwhile.
        """
        barrier = asyncio.ensure_future(ready.wait())
        try:
            while not barrier.done():
                await asyncio.wait({barrier}, timeout=self.args.keepalive_s or None)
                if not barrier.done():
                    await websocket.send(b"")
            barrier.result()
        finally:
            barrier.cancel()
        return await asyncio.shield(start)

    async def _sleep_until(self, websocket, when: float) -> None:
        """Sleep until loop time ``when``, sending an empty frame every
        ``--keepalive-s`` seconds so the server's idle timeout does not close the
        connection. The server skips empty frames without replying."""
        loop = asyncio.get_running_loop()
        interval = self.args.keepalive_s
        while (delay := when - loop.time()) > 0:
            if interval and delay > interval:
                await asyncio.sleep(interval)
                await websocket.send(b"")
            else:
                await asyncio.sleep(delay)

    async def run(self, url: str, num_robots: int, ready: asyncio.Barrier, start: asyncio.Future) -> None:
        """Connect, warm up, wait for the other robots, then send ``--num-requests``
        timed observations at the chosen pace, appending to ``records``."""
        args = self.args
        loop = asyncio.get_running_loop()
        connect = _connect()
        async with connect(url, max_size=None, compression=None, ping_interval=None, open_timeout=60) as websocket:
            message = await asyncio.wait_for(websocket.recv(), args.request_timeout or None)
            if isinstance(message, str):
                raise RuntimeError(f"server refused the connection: {message}")
            handshake = self._unpack(message)
            if is_error_reply(handshake) or not isinstance(handshake, Mapping):
                raise RuntimeError(f"server refused the connection: {handshake!r}")
            self.handshake = dict(handshake)
            horizon = handshake.get("action_horizon")
            if isinstance(horizon, (int, np.integer)) and self.pacing.exec_steps > horizon:
                raise RuntimeError(
                    f"--exec-steps {self.pacing.exec_steps} exceeds the server's action_horizon {horizon}"
                )
            factory = ObservationFactory(
                PROFILES[args.profile],
                handshake,
                robot_id=self.robot_id,
                seed=args.seed or 0,
                prompt=args.prompt,
                state_dim=args.state_dim,
                static=args.static_obs,
            )

            await self._warmup(websocket, handshake)
            t0 = await self._wait_for_start(websocket, ready, start)
            next_send = t0 + self.pacing.start_offset(self.robot_id - args.robot_offset, num_robots)
            episode, step = 0, 0
            runs_out: float | None = None
            if args.save_actions:
                self.actions[f"r{self.robot_id}/planned"] = np.int64(args.num_requests)
            for index in range(args.num_requests):
                if args.episode_length and index > 0 and index % args.episode_length == 0:
                    t_reset = loop.time()
                    error = None
                    try:
                        await self._reset(websocket)
                    except RuntimeError as exc:
                        error = str(exc)
                    self.records.append(
                        RequestRecord(
                            robot=self.robot_id,
                            episode=episode,
                            step=step,
                            kind="reset",
                            t_send=t_reset - t0,
                            latency_s=loop.time() - t_reset,
                            error=error,
                        )
                    )
                    episode, step = episode + 1, 0
                    next_send = max(next_send, loop.time())

                obs = factory.next(first=step == 0)
                obs["session_id"] = self._session_id(episode)
                if args.seed is not None:
                    obs["seed"] = request_seed(args.seed, self.robot_id, index)
                payload = self._pack(obs)

                await self._sleep_until(websocket, next_send)
                t_send = loop.time()
                reply = await self._round_trip(websocket, payload)
                t_recv = loop.time()

                error = str(reply.get("message")) if is_error_reply(reply) else None
                error = error or reply_problem(reply, handshake, self.pacing.exec_steps)
                arrays = {} if error else action_arrays(reply)
                if step == 0 and runs_out is not None:
                    runs_out = min(runs_out, t_send)
                stall_s, next_send, runs_out = self.pacing.after_reply(t_send, t_recv, runs_out, ok=error is None)
                self.records.append(
                    RequestRecord(
                        robot=self.robot_id,
                        episode=episode,
                        step=step,
                        kind="infer",
                        t_send=t_send - t0,
                        latency_s=t_recv - t_send,
                        stall_s=stall_s,
                        error=error,
                        action_shape=[[name, list(a.shape)] for name, a in arrays.items()] if not error else None,
                    )
                )
                if not error and args.save_actions:
                    for name, array in arrays.items():
                        self.actions[f"r{self.robot_id}/i{index}/{name}"] = array
                step += 1


async def run_once(
    args: argparse.Namespace, num_robots: int, pacing: Pacing
) -> tuple[list[RequestRecord], dict, dict[str, Any]]:
    """Run ``num_robots`` robots together; return their records, saved actions
    and the server's handshake."""
    url = args.url or f"ws://{args.host}:{args.port}{args.path}"
    run_tag = uuid.uuid4().hex[:8]
    robots = [RobotClient(args.robot_offset + i, args, pacing, run_tag) for i in range(num_robots)]
    ready = asyncio.Barrier(num_robots + 1)
    loop = asyncio.get_running_loop()
    start: asyncio.Future = loop.create_future()

    tasks = [asyncio.create_task(robot.run(url, num_robots, ready, start)) for robot in robots]

    gc_was_enabled = gc.isenabled()

    async def release() -> None:
        await ready.wait()
        # All robots share this process, so a full collection would pause every
        # one of them at once and show up as late replies. Collect now, before
        # the start time is set, and keep automatic GC off while timing.
        gc.collect()
        gc.disable()
        start.set_result(loop.time() + 0.05)

    starter = asyncio.create_task(release())
    try:
        await asyncio.gather(*tasks)
    except BaseException as exc:
        for task in (*tasks, starter):
            task.cancel()
        await asyncio.gather(*tasks, starter, return_exceptions=True)
        if isinstance(exc, Exception):
            raise SweepAbortedError(f"{type(exc).__name__}: {exc}") from exc
        raise
    finally:
        if gc_was_enabled:
            gc.enable()
    await starter

    records = [record for robot in robots for record in robot.records]
    actions = {key: value for robot in robots for key, value in robot.actions.items()}
    return records, actions, robots[0].handshake


def _saved_requests(npz) -> tuple[dict[str, int], dict[str, set[int]], list[str]]:
    """Planned request count per robot, saved request indices per robot, and
    the action keys of a ``--save-actions`` file. Action names may contain ``/``."""
    planned, saved, keys = {}, {}, []
    for key in npz.files:
        parts = key.split("/", 2)
        if len(parts) == 2 and parts[1] == "planned":
            planned[parts[0]] = int(npz[key])
        elif len(parts) == 3:
            saved.setdefault(parts[0], set()).add(int(parts[1][1:]))
            keys.append(key)
    return planned, saved, keys


def compare_actions(path_a: str, path_b: str, atol: float = 0.0) -> dict[str, Any]:
    """Compare the actions two runs saved under the same keys.

    ``a`` is the concurrent run and ``b`` the replay. Each file records how many
    requests every robot planned; a failed request leaves its key missing.
    ``match`` is true when ``b`` replays at least one robot, both runs saved
    every planned request of each replayed robot under the same action names,
    no shared key differs in shape, and every shared array is within ``atol``.
    """
    a, b = np.load(path_a), np.load(path_b)
    planned_a, saved_a, keys_a = _saved_requests(a)
    planned_b, saved_b, keys_b = _saved_requests(b)
    incomplete = [
        f"{robot} in {name}"
        for robot in sorted(planned_b)
        for name, planned, saved in (("a", planned_a, saved_a), ("b", planned_b, saved_b))
        if robot not in planned or saved.get(robot, set()) != set(range(planned[robot]))
    ]
    common = sorted(set(keys_a) & set(keys_b))
    report: dict[str, Any] = {
        "replayed": sorted(planned_b),
        "incomplete": incomplete,
        "common": len(common),
        "only_in_a": len(set(keys_a) - set(keys_b)),
        "only_in_b": len(set(keys_b) - set(keys_a)),
        "missing_in_b": len({key for key in keys_a if key.split("/", 1)[0] in planned_b} - set(keys_b)),
    }
    diffs = []
    shape_mismatch = []
    for key in common:
        x, y = a[key], b[key]
        if x.shape != y.shape:
            shape_mismatch.append(key)
            continue
        diffs.append(float(np.max(np.abs(x.astype(np.float64) - y.astype(np.float64)))) if x.size else 0.0)
    report["shape_mismatch"] = shape_mismatch
    if diffs:
        report["max_abs_diff"] = max(diffs)
        report["mean_max_abs_diff"] = float(np.mean(diffs))
        report["identical"] = sum(1 for d in diffs if d == 0.0)
    report["match"] = (
        bool(planned_b)
        and bool(common)
        and not incomplete
        and not report["only_in_b"]
        and not report["missing_in_b"]
        and not shape_mismatch
        and all(d <= atol for d in diffs)
    )
    return report


def build_pacing(args: argparse.Namespace) -> Pacing:
    """Pacing from the command line; raises ``ValueError`` on bad combinations."""
    return Pacing(
        mode=args.mode,
        control_hz=args.control_hz or 0.0,
        exec_steps=args.exec_steps or 0,
        prefetch_steps=args.prefetch_steps if args.mode == "async" else 0,
    )


def non_negative_float(text: str) -> float:
    """Argument type for durations: a finite float >= 0."""
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a number, got {text!r}") from None
    if not (math.isfinite(value) and value >= 0):
        raise argparse.ArgumentTypeError(f"expected a finite number >= 0, got {text!r}")
    return value


def non_negative_int(text: str) -> int:
    """Argument type for counts, ids and seeds: an integer >= 0."""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected an integer, got {text!r}") from None
    if value < 0:
        raise argparse.ArgumentTypeError(f"expected an integer >= 0, got {text!r}")
    return value


def positive_int(text: str) -> int:
    """Argument type for counts that must not be empty: an integer >= 1."""
    value = non_negative_int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"expected an integer >= 1, got {text!r}")
    return value


def npz_path(text: str) -> str:
    """Argument type for ``--save-actions``: a path with a name before its
    ``.npz`` suffix, so the file that is replaced is the file that is written."""
    if Path(text).suffix != ".npz":
        raise argparse.ArgumentTypeError(f"expected a path ending in .npz, got {text!r}")
    return text


def fraction(text: str) -> float:
    """Argument type for rates: a float in [0, 1]."""
    value = non_negative_float(text)
    if value > 1:
        raise argparse.ArgumentTypeError(f"expected a number in [0, 1], got {text!r}")
    return value


def parse_robot_counts(text: str) -> list[int]:
    """Parse ``1,2,4,8`` into sorted unique positive counts."""
    counts = sorted({int(part) for part in text.split(",") if part.strip()})
    if not counts or counts[0] < 1:
        raise argparse.ArgumentTypeError("--num-robots needs positive integers, e.g. 1,2,4,8")
    return counts


def make_parser() -> argparse.ArgumentParser:
    """Command-line options, grouped as server, workload, pacing and output."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    server = parser.add_argument_group("server")
    server.add_argument("--host", default="127.0.0.1")
    server.add_argument("--port", type=int, default=8000)
    server.add_argument("--path", default=DEFAULT_PATH)
    server.add_argument("--url", default=None, help="Full ws:// URL; overrides host, port and path.")
    server.add_argument(
        "--keepalive-s",
        type=non_negative_float,
        default=10.0,
        help="Send an empty frame after this many silent seconds. Keep it below the server's "
        "--robot-openpi-idle-timeout (30 s by default). 0 = off.",
    )

    workload = parser.add_argument_group("workload")
    workload.add_argument("--profile", choices=sorted(PROFILES), help="Observation profile of the served policy.")
    workload.add_argument("--list-profiles", action="store_true", help="Print the profiles and exit.")
    workload.add_argument(
        "--num-robots", type=parse_robot_counts, default=[1], help="Robot counts to sweep, e.g. 1,2,4,8."
    )
    workload.add_argument(
        "--robot-offset",
        type=non_negative_int,
        default=0,
        help="First robot id (to replay one robot's stream alone).",
    )
    workload.add_argument("--num-requests", type=positive_int, default=50, help="Timed inferences per robot.")
    workload.add_argument(
        "--warmup", type=non_negative_int, default=3, help="Untimed inferences per robot before timing. 0 = none."
    )
    workload.add_argument(
        "--episode-length",
        type=non_negative_int,
        default=0,
        help="Inferences per episode; robots reset their session in between. 0 = one episode.",
    )
    workload.add_argument(
        "--seed",
        type=non_negative_int,
        default=None,
        help="Seed observations and send a per-request seed, so runs can be compared.",
    )
    workload.add_argument("--prompt", default=None, help="Instruction text (default: the profile's).")
    workload.add_argument("--state-dim", type=positive_int, default=None, help="Override the profile's state width.")
    workload.add_argument("--static-obs", action="store_true", help="Reuse one observation per robot.")
    workload.add_argument(
        "--request-timeout",
        type=non_negative_float,
        default=300.0,
        help="Seconds to wait for one reply before aborting the robot count. 0 = wait forever.",
    )

    pace = parser.add_argument_group("pacing")
    pace.add_argument("--mode", choices=MODES, default="closed")
    pace.add_argument("--control-hz", type=float, default=None, help="Robot control rate (paced/async).")
    pace.add_argument("--exec-steps", type=int, default=None, help="Actions executed per chunk (paced/async).")
    pace.add_argument(
        "--prefetch-steps",
        type=int,
        default=0,
        help="async: send the next observation when this many actions are left.",
    )
    pace.add_argument(
        "--slo-ms",
        type=non_negative_float,
        default=None,
        help="Deadline per inference. Default in async mode: prefetch_steps / control_hz.",
    )
    pace.add_argument("--max-miss-rate", type=fraction, default=0.01, help="Allowed share of deadline misses.")
    pace.add_argument("--cooldown", type=non_negative_float, default=2.0, help="Seconds between robot counts.")

    out = parser.add_argument_group("output")
    out.add_argument(
        "--result-json", default=None, help="Write config, server handshake, per-count summaries and capacity here."
    )
    out.add_argument(
        "--metadata",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Extra fields for --result-json, e.g. model=lerobot/pi05_base or commit=<sha>. Repeatable.",
    )
    out.add_argument("--records-jsonl", default=None, help="Write every request record here.")
    out.add_argument(
        "--save-actions",
        type=npz_path,
        default=None,
        help="Save actions to this .npz; with several robot counts, one file per count (x.npz -> x_n4.npz).",
    )
    out.add_argument(
        "--compare",
        nargs=2,
        metavar=("A_NPZ", "B_NPZ"),
        help="Compare a concurrent run's actions with a replay's and exit (status 1 if they differ "
        "or the replay has requests the concurrent run lacks).",
    )
    out.add_argument("--atol", type=non_negative_float, default=0.0, help="Tolerance for --compare.")
    return parser


def _jsonable(value: Any) -> Any:
    """``json.dumps`` fallback for numpy values and other handshake fields."""
    if isinstance(value, np.ndarray | np.generic):
        return value.tolist()
    return str(value)


def parse_metadata(items: list[str]) -> dict[str, str]:
    """Parse ``KEY=VALUE`` pairs from ``--metadata``."""
    pairs = [item.split("=", 1) for item in items]
    if any(len(pair) != 2 or not pair[0] for pair in pairs):
        raise ValueError("--metadata needs KEY=VALUE")
    return dict(pairs)


def write_outputs(
    args: argparse.Namespace,
    server: dict[str, Any] | None,
    slo_s: float | None,
    summaries: list[dict[str, Any]],
    records: list[dict[str, Any]],
) -> int | None:
    """Write the requested output files and return the capacity so far.

    Called after every robot count, so the counts that finished are kept even if
    a later one aborts.
    """
    best = capacity(summaries, args.max_miss_rate) if slo_s is not None else None
    if args.result_json:
        config = {key: value for key, value in vars(args).items() if key not in ("compare", "metadata")}
        result = {
            "config": config,
            "metadata": parse_metadata(args.metadata),
            "server": server,
            "slo_s": slo_s,
            "capacity": best,
            "runs": summaries,
        }
        Path(args.result_json).write_text(json.dumps(result, indent=2, default=_jsonable))
    if args.records_jsonl:
        with open(args.records_jsonl, "w") as f:
            for row in records:
                f.write(json.dumps(row) + "\n")
    return best


def actions_path(path: str, num_robots: int, sweep: bool) -> Path:
    """Where ``--save-actions`` goes for one robot count."""
    target = Path(path)
    saved = target.with_name(f"{target.stem}_n{num_robots}{target.suffix}") if sweep else target
    if saved.suffix != ".npz":
        raise ValueError(f"--save-actions would write {saved}, which does not end in .npz")
    return saved


def main(argv: list[str] | None = None) -> int:
    """Run the sweep (or ``--compare`` / ``--list-profiles``); return the exit status."""
    parser = make_parser()
    args = parser.parse_args(argv)

    if args.compare:
        report = compare_actions(*args.compare, atol=args.atol)
        print(json.dumps(report, indent=2))
        return 0 if report["match"] else 1
    if args.list_profiles:
        for name, profile in sorted(PROFILES.items()):
            print(f"{name}: {profile.description}")
        return 0
    if args.profile is None:
        parser.error("--profile is required")
    try:
        pacing = build_pacing(args)
        parse_metadata(args.metadata)
    except ValueError as exc:
        parser.error(str(exc))
    slo_s = args.slo_ms / 1000.0 if args.slo_ms is not None else pacing.default_slo_s()

    summaries: list[dict[str, Any]] = []
    all_records: list[dict[str, Any]] = []
    best = None
    server = None
    status = 0
    for index, num_robots in enumerate(args.num_robots):
        if index:
            time.sleep(args.cooldown)
        saved = actions_path(args.save_actions, num_robots, len(args.num_robots) > 1) if args.save_actions else None
        if saved:
            saved.unlink(missing_ok=True)
        try:
            records, actions, server = asyncio.run(run_once(args, num_robots, pacing))
        except SweepAbortedError as exc:
            print(f"{num_robots} robot(s): aborted, {exc}", file=sys.stderr, flush=True)
            summaries.append({"num_robots": num_robots, "aborted": str(exc)})
            write_outputs(args, server, slo_s, summaries, all_records)
            status = 1
            break
        summary = summarize(records, num_robots=num_robots, slo_s=slo_s)
        summaries.append(summary)
        all_records.extend({"num_robots": num_robots, **asdict(record)} for record in records)
        print(format_table([summary]).splitlines()[-1] if index else format_table([summary]), flush=True)
        best = write_outputs(args, server, slo_s, summaries, all_records)
        if saved:
            np.savez(saved, **actions)
            if summary["num_errors"]:
                print(
                    f"{num_robots} robot(s): {summary['num_errors']} failed request(s), actions incomplete",
                    file=sys.stderr,
                    flush=True,
                )
                status = 1

    if slo_s is not None:
        print(
            f"\nDeadline {slo_s * 1000:.1f} ms, max miss rate {args.max_miss_rate:.1%}: "
            f"capacity = {best if best is not None else 'none'} robot(s)"
        )
    return status


if __name__ == "__main__":
    raise SystemExit(main())
