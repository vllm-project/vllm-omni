# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Tests for benchmarks/robot: profiles, pacing, metrics, and a run against a
fake OpenPI server."""

from __future__ import annotations

import asyncio
import gc
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "benchmarks" / "robot"))
import bench_robot
from robot_metrics import RequestRecord, capacity, summarize
from robot_workload import PROFILES, ObservationFactory, Pacing

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize("name", sorted(PROFILES))
def test_profile_uses_handshake_resolution(name):
    factory = ObservationFactory(PROFILES[name], {"image_resolution": [32, 48]}, robot_id=0)
    obs = factory.next()

    def images(node):
        if isinstance(node, dict):
            for value in node.values():
                yield from images(value)
        elif isinstance(node, np.ndarray) and node.dtype == np.uint8:
            yield node

    frames = list(images(obs))
    assert frames, "every profile sends at least one camera"
    assert all(frame.shape[-3:] == (32, 48, 3) for frame in frames)


def test_profile_falls_back_to_default_resolution():
    obs = ObservationFactory(PROFILES["pi05"], {}, robot_id=0).next()
    assert obs["observation.images.base_0_rgb"].shape == (224, 224, 3)


def test_bad_handshake_resolution_is_rejected():
    with pytest.raises(ValueError, match="image_resolution"):
        ObservationFactory(PROFILES["pi05"], {"image_resolution": [224]}, robot_id=0)


def test_state_dim_override_and_dtypes():
    obs = ObservationFactory(PROFILES["dreamzero-droid"], {}, robot_id=0, state_dim=9).next()
    assert obs["observation/joint_position"].shape == (9,)
    assert obs["observation/joint_position"].dtype == np.float32
    assert np.all(obs["observation/cartesian_position"] == 0)
    assert isinstance(obs["prompt"], str)


def test_dreamzero_sends_frame_history_after_the_first_request():
    factory = ObservationFactory(PROFILES["dreamzero-droid"], {"image_resolution": [8, 8]}, robot_id=0)
    assert factory.next(first=True)["observation/wrist_image_left"].shape == (8, 8, 3)
    assert factory.next(first=False)["observation/wrist_image_left"].shape == (4, 8, 8, 3)


def test_gr00t_layout():
    obs = ObservationFactory(PROFILES["gr00t-droid"], {"image_resolution": [8, 8]}, robot_id=0).next()
    assert obs["video"]["wrist_image_left"].shape == (1, 2, 8, 8, 3)
    np.testing.assert_array_equal(obs["state"]["eef_9d"][0, 0], [0, 0, 0, 1, 0, 0, 0, 1, 0])
    assert obs["language"]["annotation.language.language_instruction"] == [["pick up the object"]]


def test_streams_are_reproducible_per_robot():
    def stream(robot_id):
        factory = ObservationFactory(PROFILES["pi05"], {"image_resolution": [4, 4]}, robot_id=robot_id, seed=7)
        return [factory.next()["state"] for _ in range(3)]

    for a, b in zip(stream(3), stream(3)):
        np.testing.assert_array_equal(a, b)
    assert not np.array_equal(stream(3)[0], stream(4)[0])


def test_static_obs_repeats():
    factory = ObservationFactory(PROFILES["pi05"], {"image_resolution": [4, 4]}, robot_id=0, static=True)
    first, later, again = factory.next(first=True), factory.next(first=False), factory.next(first=False)
    np.testing.assert_array_equal(first["state"], later["state"])
    np.testing.assert_array_equal(later["state"], again["state"])


def test_static_obs_keeps_one_layout_per_history_shape():
    factory = ObservationFactory(PROFILES["dreamzero-droid"], {"image_resolution": [4, 4]}, robot_id=0, static=True)
    first, later, again = factory.next(first=True), factory.next(first=False), factory.next(first=False)
    assert first["observation/wrist_image_left"].shape == (4, 4, 3)
    np.testing.assert_array_equal(later["observation/wrist_image_left"], again["observation/wrist_image_left"])


def test_closed_mode_sends_on_reply():
    pacing = Pacing("closed")
    assert pacing.after_reply(1.0, 1.3) == (0.0, 1.3, 1.3)
    assert pacing.default_slo_s() is None
    assert pacing.start_offset(3, 8) == 0.0


def test_paced_mode_holds_still_while_waiting():
    pacing = Pacing("paced", control_hz=10, exec_steps=5)
    stall, next_send, runs_out = pacing.after_reply(0.0, 0.2, runs_out=0.0)
    assert stall == pytest.approx(0.2)
    assert next_send == runs_out == pytest.approx(0.2 + 0.5)
    assert pacing.default_slo_s() is None


def test_async_mode_hides_fast_replies():
    pacing = Pacing("async", control_hz=10, exec_steps=8, prefetch_steps=4)
    stall, next_send, runs_out = pacing.after_reply(0.0, 0.1, runs_out=0.4)
    assert stall == 0.0
    assert next_send == pytest.approx(0.4 + 0.4)
    assert runs_out == pytest.approx(0.4 + 0.8)
    assert pacing.default_slo_s() == pytest.approx(0.4)


def test_async_mode_stalls_on_slow_replies():
    pacing = Pacing("async", control_hz=10, exec_steps=8, prefetch_steps=4)
    stall, next_send, _ = pacing.after_reply(0.0, 0.7, runs_out=0.4)
    assert stall == pytest.approx(0.3)
    assert next_send == pytest.approx(0.7 + 0.4)


def test_async_first_request_of_a_session_stalls_for_the_round_trip():
    pacing = Pacing("async", control_hz=10, exec_steps=8, prefetch_steps=4)
    stall, next_send, _ = pacing.after_reply(0.0, 0.1)
    assert stall == pytest.approx(0.1)
    assert next_send == pytest.approx(0.1 + 0.4)


def test_late_send_counts_the_stall_from_when_the_chunk_ran_out():
    pacing = Pacing("async", control_hz=10, exec_steps=8, prefetch_steps=2)
    stall, next_send, runs_out = pacing.after_reply(0.95, 1.10, runs_out=1.0)
    assert stall == pytest.approx(0.10)
    assert runs_out == pytest.approx(1.10 + 0.8)
    assert next_send == pytest.approx(1.10 + 0.6)


def test_failed_request_brings_no_chunk():
    pacing = Pacing("async", control_hz=10, exec_steps=8, prefetch_steps=4)
    stall, next_send, runs_out = pacing.after_reply(0.0, 0.1, runs_out=0.4, ok=False)
    assert (stall, next_send, runs_out) == (0.0, 0.1, 0.4)
    stall, _, runs_out = pacing.after_reply(0.1, 0.6, runs_out=runs_out)
    assert stall == pytest.approx(0.2)


def test_start_offsets_spread_over_one_chunk():
    pacing = Pacing("paced", control_hz=10, exec_steps=4)
    offsets = [pacing.start_offset(i, 4) for i in range(4)]
    assert offsets == pytest.approx([0.0, 0.1, 0.2, 0.3])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mode": "bogus"},
        {"mode": "paced", "control_hz": 0, "exec_steps": 4},
        {"mode": "paced", "control_hz": 10, "exec_steps": 0},
        {"mode": "paced", "control_hz": 10, "exec_steps": 4, "prefetch_steps": 1},
        {"mode": "async", "control_hz": 10, "exec_steps": 4, "prefetch_steps": 0},
        {"mode": "async", "control_hz": 10, "exec_steps": 4, "prefetch_steps": 5},
    ],
)
def test_invalid_pacing(kwargs):
    with pytest.raises(ValueError):
        Pacing(**kwargs)


def _infer(robot, step, t_send, latency, stall=0.0, episode=0):
    return RequestRecord(robot, episode, step, "infer", t_send, latency, stall)


def test_summary_splits_first_step_and_counts_misses():
    records = [
        _infer(0, 0, 0.0, 0.50),
        _infer(0, 1, 1.0, 0.10, stall=0.05),
        _infer(0, 2, 2.0, 0.10),
        _infer(1, 0, 0.0, 0.40),
        _infer(1, 1, 1.0, 0.10),
        _infer(1, 2, 2.0, 0.90),
        RequestRecord(1, 0, 3, "reset", 3.0, 0.02),
    ]
    summary = summarize(records, num_robots=2, slo_s=0.3, spike_factor=3.0)
    assert summary["num_requests"] == 6
    assert summary["num_resets"] == 1
    assert summary["first_step"]["count"] == 2
    assert summary["first_step"]["p50_ms"] == pytest.approx(450.0)
    assert summary["steady_state"]["count"] == 4
    assert summary["slo"]["misses"] == 3
    assert summary["slo"]["miss_rate"] == pytest.approx(0.5)
    assert summary["latency_spikes"]["count"] == 1
    assert summary["latency_spikes"]["robots"] == [1]
    assert summary["duration_s"] == pytest.approx(2.9)
    robot0 = summary["per_robot"][0]
    assert robot0["stall_fraction"] == pytest.approx(0.05 / 2.1)
    assert [row["step"] for row in summary["latency_by_step"]] == [0, 1, 2]


def test_stall_includes_failed_attempts():
    records = [
        _infer(0, 0, 0.0, 0.1, stall=0.1),
        RequestRecord(0, 0, 1, "infer", 1.1, 0.5, 0.5, error="boom"),
        _infer(0, 2, 1.6, 0.1, stall=0.1),
    ]
    summary = summarize(records, num_robots=1)
    assert summary["stall"]["mean_fraction"] == pytest.approx(0.7 / 1.7)
    assert summary["per_robot"][0]["requests"] == 2


def test_robot_with_only_failures_gives_strict_json():
    records = [_infer(0, 0, 0.0, 0.1, stall=0.1), RequestRecord(1, 0, 0, "infer", 0.0, 0.2, 0.2, error="boom")]
    summary = summarize(records, num_robots=2, slo_s=1.0)
    failed = summary["per_robot"][1]
    assert (failed["requests"], failed["p50_ms"], failed["p99_ms"]) == (0, None, None)
    assert failed["stall_s"] == pytest.approx(0.2)
    json.dumps(summary, allow_nan=False)


def test_count_with_only_failures_still_reports_stall():
    summary = summarize([RequestRecord(0, 0, 0, "infer", 0.0, 0.2, 0.2, error="boom")], num_robots=1, slo_s=1.0)
    assert summary["stall"]["total_s"] == pytest.approx(0.2)
    assert summary["per_robot"][0]["requests"] == 0
    assert summary["latency"]["count"] == 0
    json.dumps(summary, allow_nan=False)


@pytest.mark.parametrize("path", ["trial", "trial.csv", ".npz"])
def test_save_actions_needs_an_npz_path(tmp_path, path, monkeypatch):
    async def fail_run_once(args, num_robots, pacing):
        pytest.fail("must not connect")

    monkeypatch.setattr(bench_robot, "run_once", fail_run_once)
    target = tmp_path / path
    sentinel = tmp_path / ".npz_n1"
    target.write_text("keep me")
    sentinel.write_text("keep me")
    with pytest.raises(SystemExit):
        bench_robot.main(["--profile", "pi05", "--num-robots", "1,2", "--save-actions", str(target)])
    assert target.read_text() == sentinel.read_text() == "keep me"


def test_summary_reports_errors():
    records = [_infer(0, 0, 0.0, 0.1), RequestRecord(0, 0, 1, "infer", 0.2, 0.01, error="Internal inference error")]
    summary = summarize(records, num_robots=1, slo_s=1.0)
    assert summary["num_errors"] == 1
    assert summary["errors"] == {"Internal inference error": 1}


def test_capacity_stops_at_first_failure():
    def run(n, miss_rate, errors=0):
        return {"num_robots": n, "num_requests": 10, "num_errors": errors, "slo": {"miss_rate": miss_rate}}

    assert capacity([run(1, 0.0), run(2, 0.0), run(4, 0.2), run(8, 0.0)], 0.01) == 2
    assert capacity([run(1, 0.5)], 0.01) is None
    assert capacity([run(1, 0.0), run(2, 0.0, errors=1)], 0.01) == 1


HORIZON, DIM = 20, 3


async def _fake_policy_server(
    handler_state: dict, delay_s: float, idle_s: float | None, slow_warmup_s: float, reset_s: float, horizon
):
    """OpenPI-like server whose actions are filled with the request seed, so
    saved actions identify the request. Like the real server it closes a
    connection that stays silent for ``idle_s`` and skips empty frames; robot 1's
    warmup requests take ``slow_warmup_s`` each and resets take ``reset_s``."""
    from websockets.asyncio.server import serve

    from vllm_omni.protocol.numpy_msgpack import pack, unpack

    async def handler(websocket):
        handler_state["connections"] += 1
        await websocket.send(pack({"image_resolution": [8, 8], "action_horizon": horizon, "action_dim": DIM}))
        while True:
            try:
                message = await asyncio.wait_for(websocket.recv(), idle_s)
            except TimeoutError:
                handler_state["idle_closes"] += 1
                await websocket.close(code=1000, reason="idle timeout")
                return
            except Exception:
                return
            if not message:
                handler_state["keepalives"] += 1
                continue
            obs = unpack(message)
            if obs.get("endpoint") == "reset":
                handler_state["resets"] += 1
                await asyncio.sleep(reset_s)
                await websocket.send(pack({"status": "reset successful"}))
                continue
            handler_state["sessions"].add(obs["session_id"])
            if obs.get("prompt") == "fail":
                await websocket.send(pack({"type": "error", "message": "Internal inference error"}))
                continue
            if obs.get("prompt") == "short":
                await websocket.send(pack(np.zeros((HORIZON - 1, DIM), dtype=np.float32)))
                continue
            slow = obs["session_id"].endswith("-r1-e-1")
            await asyncio.sleep(slow_warmup_s if slow else delay_s)
            value = float(obs.get("seed", 0))
            await websocket.send(pack(np.full((HORIZON, DIM), value, dtype=np.float32)))

    return await serve(handler, "127.0.0.1", 0)


def _run(argv, delay_s=0.0, idle_s=None, slow_warmup_s=0.0, reset_s=0.0, horizon=HORIZON):
    state = {"connections": 0, "resets": 0, "idle_closes": 0, "keepalives": 0, "sessions": set()}

    async def go():
        server = await _fake_policy_server(state, delay_s, idle_s, slow_warmup_s, reset_s, horizon)
        port = server.sockets[0].getsockname()[1]
        try:
            args = bench_robot.make_parser().parse_args([*argv, "--port", str(port)])
            pacing = bench_robot.build_pacing(args)
            return await bench_robot.run_once(args, args.num_robots[0], pacing)
        finally:
            server.close()
            await server.wait_closed()

    records, actions, handshake = asyncio.run(go())
    state["handshake"] = handshake
    return records, actions, state


def test_closed_loop_run_with_episodes():
    records, actions, state = _run(
        ["--profile", "pi05", "--num-robots", "2", "--num-requests", "4", "--episode-length", "2", "--warmup", "1",
         "--seed", "5", "--save-actions", "x.npz"]
    )  # fmt: skip
    infers = [r for r in records if r.kind == "infer"]
    resets = [r for r in records if r.kind == "reset"]
    assert len(infers) == 8
    assert len(resets) == 2, "one timed reset between the two episodes of each robot"
    assert state["resets"] == 4, "plus one untimed reset after each robot's warmup"
    assert state["connections"] == 2
    assert sorted({(r.robot, r.episode) for r in infers}) == [(0, 0), (0, 1), (1, 0), (1, 1)]
    assert [r.step for r in infers if r.robot == 0] == [0, 1, 0, 1]
    assert all(r.error is None and r.action_shape == [["actions", [HORIZON, DIM]]] for r in infers)
    assert actions["r1/i3/actions"][0, 0] == bench_robot.request_seed(5, 1, 3)
    assert len(actions) == 10
    assert actions["r0/planned"] == 4


@pytest.mark.parametrize("enabled_before", [True, False])
@pytest.mark.parametrize("aborts", [False, True])
def test_gc_is_off_only_while_timing(monkeypatch, enabled_before, aborts):
    warmup, timed = [], []
    send_warmup, after_reply = bench_robot.RobotClient._warmup, Pacing.after_reply

    async def record_warmup(self, *args):
        warmup.append(gc.isenabled())
        await send_warmup(self, *args)

    def record_reply(self, *args, **kwargs):
        timed.append(gc.isenabled())
        if aborts:
            raise RuntimeError("robot failed")
        return after_reply(self, *args, **kwargs)

    monkeypatch.setattr(bench_robot.RobotClient, "_warmup", record_warmup)
    monkeypatch.setattr(Pacing, "after_reply", record_reply)
    argv = ["--profile", "pi05", "--num-robots", "2", "--num-requests", "3", "--warmup", "1"]
    was_enabled = gc.isenabled()
    try:
        (gc.enable if enabled_before else gc.disable)()
        if aborts:
            with pytest.raises(bench_robot.SweepAbortedError, match="robot failed"):
                _run(argv)
        else:
            _run(argv)
        assert gc.isenabled() is enabled_before
    finally:
        (gc.enable if was_enabled else gc.disable)()
    assert warmup == [enabled_before] * 2
    assert timed and not any(timed)


def test_paced_run_records_stall(tmp_path):
    records, _, _ = _run(
        ["--profile", "pi05", "--num-robots", "1", "--num-requests", "3", "--warmup", "0",
         "--mode", "paced", "--control-hz", "200", "--exec-steps", "2"],
        delay_s=0.02,
    )  # fmt: skip
    infers = [r for r in records if r.kind == "infer"]
    assert len(infers) == 3
    assert all(r.stall_s >= r.latency_s for r in infers), "a paced robot stalls at least for the round trip"
    gaps = [b.t_send - (a.t_send + a.latency_s) for a, b in zip(infers, infers[1:])]
    assert all(gap >= 0.01 - 1e-3 for gap in gaps)


def test_error_replies_are_recorded():
    records, _, _ = _run(["--profile", "pi05", "--num-requests", "2", "--warmup", "0", "--prompt", "fail"])
    assert [r.error for r in records] == ["Internal inference error"] * 2


def test_misshaped_replies_count_as_errors():
    records, _, _ = _run(["--profile", "pi05", "--num-requests", "2", "--warmup", "0", "--prompt", "short"])
    assert all("declared horizon" in r.error for r in records)


def test_replaying_one_robot_alone_matches(tmp_path):
    _, together, _ = _run(["--profile", "pi05", "--num-robots", "3", "--num-requests", "2", "--seed", "1",
                           "--save-actions", "x.npz"])  # fmt: skip
    _, alone, _ = _run(["--profile", "pi05", "--num-robots", "1", "--robot-offset", "2", "--num-requests", "2",
                        "--seed", "1", "--save-actions", "x.npz"])  # fmt: skip
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    np.savez(a, **together)
    np.savez(b, **alone)
    report = bench_robot.compare_actions(str(a), str(b))
    assert report["common"] == 2
    assert report["only_in_a"] == 4
    assert report["max_abs_diff"] == 0.0
    assert report["identical"] == 2
    assert report["replayed"] == ["r2"]
    assert report["match"] is True


def test_main_writes_results(tmp_path, monkeypatch):
    calls = []

    async def fake_run_once(args, num_robots, pacing):
        calls.append(num_robots)
        records = [_infer(i, 0, 0.0, 0.05 * num_robots) for i in range(num_robots)]
        return records, {}, {"action_horizon": np.int64(HORIZON)}

    monkeypatch.setattr(bench_robot, "run_once", fake_run_once)
    result = tmp_path / "result.json"
    records = tmp_path / "records.jsonl"
    rc = bench_robot.main(
        ["--profile", "pi05", "--num-robots", "4,1,2", "--slo-ms", "120", "--cooldown", "0",
         "--result-json", str(result), "--records-jsonl", str(records), "--metadata", "model=m=1"]
    )  # fmt: skip
    assert rc == 0
    assert calls == [1, 2, 4]
    data = json.loads(result.read_text())
    assert data["server"] == {"action_horizon": HORIZON}
    assert data["metadata"] == {"model": "m=1"}
    assert data["capacity"] == 2
    assert [run["num_robots"] for run in data["runs"]] == [1, 2, 4]
    assert len(records.read_text().splitlines()) == 7


def test_list_profiles(capsys):
    assert bench_robot.main(["--list-profiles"]) == 0
    assert "dreamzero-droid" in capsys.readouterr().out


def test_early_robots_keep_their_connection_open_while_others_warm_up():
    records, _, state = _run(
        ["--profile", "pi05", "--num-robots", "2", "--num-requests", "2", "--warmup", "2", "--keepalive-s", "0.05"],
        idle_s=0.5,
        slow_warmup_s=0.8,
    )
    assert state["idle_closes"] == 0
    assert len([r for r in records if r.kind == "infer" and r.error is None]) == 4
    assert state["keepalives"] > 0
    assert state["resets"] == 2, "keepalives do not reset sessions"
    assert state["handshake"]["action_horizon"] == HORIZON


def test_paced_robots_keep_their_connection_open_between_chunks():
    records, _, state = _run(
        ["--profile", "pi05", "--num-requests", "2", "--warmup", "0", "--mode", "paced", "--control-hz", "10",
         "--exec-steps", "10", "--keepalive-s", "0.1"],
        idle_s=0.5,
    )  # fmt: skip
    assert state["idle_closes"] == 0
    assert len([r for r in records if r.kind == "infer" and r.error is None]) == 2
    assert state["keepalives"] > 0


def test_async_run_counts_the_first_request_as_stall():
    records, _, _ = _run(
        ["--profile", "pi05", "--num-requests", "3", "--warmup", "0", "--mode", "async", "--control-hz", "100",
         "--exec-steps", "20", "--prefetch-steps", "10"],
        delay_s=0.02,
    )  # fmt: skip
    infers = [r for r in records if r.kind == "infer"]
    assert infers[0].stall_s == pytest.approx(infers[0].latency_s)
    assert [r.stall_s for r in infers[1:]] == [0.0, 0.0]


def test_text_frame_refusal_aborts_with_the_message():
    from websockets.asyncio.server import serve

    async def go():
        async def handler(websocket):
            await websocket.send(json.dumps({"type": "error", "error": "Robot policy not available"}))

        server = await serve(handler, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        try:
            args = bench_robot.make_parser().parse_args(["--profile", "pi05", "--port", str(port)])
            await bench_robot.run_once(args, 1, bench_robot.build_pacing(args))
        finally:
            server.close()
            await server.wait_closed()

    with pytest.raises(bench_robot.SweepAbortedError, match="Robot policy not available"):
        asyncio.run(go())


@pytest.mark.parametrize(
    ("flag", "value"),
    [("--keepalive-s", "-1"), ("--request-timeout", "-1"), ("--cooldown", "-1"), ("--slo-ms", "nan"),
     ("--slo-ms", "-5"), ("--max-miss-rate", "1.5"), ("--seed", "-1"), ("--robot-offset", "-1"), ("--seed", "1.5"),
     ("--num-requests", "0"), ("--num-requests", "-1"), ("--warmup", "-1"), ("--episode-length", "-1"),
     ("--state-dim", "0")],
)  # fmt: skip
def test_bad_numbers_are_rejected(flag, value):
    with pytest.raises(SystemExit):
        bench_robot.make_parser().parse_args(["--profile", "pi05", flag, value])


@pytest.mark.parametrize("flag", ["--seed", "--robot-offset", "--warmup", "--episode-length"])
def test_zero_is_accepted_where_it_has_a_meaning(flag):
    args = bench_robot.make_parser().parse_args(["--profile", "pi05", flag, "0"])
    assert getattr(args, flag.strip("-").replace("-", "_")) == 0


DENSE = {"action_horizon": HORIZON, "action_dim": DIM}


@pytest.mark.parametrize(
    ("reply", "handshake", "exec_steps", "problem"),
    [
        (np.zeros((HORIZON, DIM)), DENSE, HORIZON, None),
        (np.zeros((1, HORIZON, DIM)), DENSE, HORIZON, None),
        ({"arm": np.zeros((1, 16, 7)), "gripper": np.zeros((1, 16, 1))}, {"action_horizon": 16}, 8, None),
        (np.zeros((HORIZON - 1, DIM)), DENSE, 1, "declared horizon"),
        (np.zeros((HORIZON, DIM + 1)), DENSE, 1, "declared action_dim"),
        (np.full((HORIZON, DIM), np.nan), DENSE, 1, "non-finite"),
        (np.zeros((0, DIM)), {}, 1, "non-empty"),
        (np.zeros((8, DIM)), {}, 10, "--exec-steps needs 10"),
        (np.zeros(DIM), {}, 10, "no time axis"),
        (np.zeros(DIM), {}, 0, None),
    ],
)
def test_reply_problem(reply, handshake, exec_steps, problem):
    found = bench_robot.reply_problem(reply, handshake, exec_steps)
    assert found is None if problem is None else problem in found


def test_exec_steps_beyond_the_action_horizon_is_refused():
    with pytest.raises(bench_robot.SweepAbortedError, match="exceeds the server's action_horizon"):
        _run(["--profile", "pi05", "--num-requests", "1", "--warmup", "0", "--mode", "paced", "--control-hz", "100",
              "--exec-steps", str(HORIZON + 1)])  # fmt: skip
    records, _, _ = _run(["--profile", "pi05", "--num-requests", "1", "--warmup", "0", "--mode", "paced",
                          "--control-hz", "1000", "--exec-steps", str(HORIZON)])  # fmt: skip
    assert records[0].error is None


def test_silent_handshake_times_out():
    from websockets.asyncio.server import serve

    async def go():
        async def handler(websocket):
            await asyncio.sleep(10)

        server = await serve(handler, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        try:
            args = bench_robot.make_parser().parse_args(
                ["--profile", "pi05", "--port", str(port), "--request-timeout", "0.2"]
            )
            await bench_robot.run_once(args, 1, bench_robot.build_pacing(args))
        finally:
            server.close()
            await server.wait_closed()

    with pytest.raises(bench_robot.SweepAbortedError, match="TimeoutError"):
        asyncio.run(go())


def test_saving_actions_fails_when_a_request_failed(tmp_path, monkeypatch):
    async def fake_run_once(args, num_robots, pacing):
        records = [_infer(0, 0, 0.0, 0.05), RequestRecord(0, 0, 1, "infer", 0.1, 0.05, error="boom")]
        return records, {"r0/i0/actions": np.zeros(3)}, {}

    monkeypatch.setattr(bench_robot, "run_once", fake_run_once)
    stale = tmp_path / "x_n2.npz"
    np.savez(stale, old=np.ones(1))
    rc = bench_robot.main(
        ["--profile", "pi05", "--num-robots", "1,2", "--cooldown", "0", "--save-actions", str(tmp_path / "x.npz")]
    )
    assert rc == 1
    assert sorted(np.load(tmp_path / "x_n1.npz").files) == ["r0/i0/actions"]
    assert np.load(stale).files == ["r0/i0/actions"], "stale files are replaced"


def _saved(path, planned, indices, value=0.0):
    np.savez(path, **{"r2/planned": np.int64(planned)}, **{f"r2/i{i}/actions": np.full(3, value) for i in indices})


def test_compare_fails_when_the_replay_lost_a_request(tmp_path):
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    _saved(a, 2, [0, 1])
    _saved(b, 2, [0])
    report = bench_robot.compare_actions(str(a), str(b))
    assert report["incomplete"] == ["r2 in b"]
    assert report["match"] is False


def test_compare_fails_when_the_concurrent_run_lost_a_request(tmp_path):
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    _saved(a, 2, [0])
    _saved(b, 2, [0, 1])
    report = bench_robot.compare_actions(str(a), str(b))
    assert report["incomplete"] == ["r2 in a"]
    assert report["match"] is False


def test_compare_fails_when_both_runs_lost_the_same_request(tmp_path):
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    _saved(a, 2, [0])
    _saved(b, 2, [0])
    report = bench_robot.compare_actions(str(a), str(b))
    assert report["incomplete"] == ["r2 in a", "r2 in b"]
    assert report["match"] is False


def test_compare_needs_the_planned_requests(tmp_path):
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    np.savez(a, **{"r2/i0/actions": np.zeros(3)})
    np.savez(b, **{"r2/i0/actions": np.zeros(3)})
    assert bench_robot.compare_actions(str(a), str(b))["match"] is False


def _parts(path, **arrays):
    np.savez(path, **{"r2/planned": np.int64(1)}, **arrays)


def test_compare_checks_action_names_with_slashes(tmp_path):
    a, b, c = tmp_path / "a.npz", tmp_path / "b.npz", tmp_path / "c.npz"
    same = {"r2/i0/gripper": np.zeros(3), "r2/i0/arm/joint": np.zeros(3)}
    _parts(a, **same)
    _parts(b, **same)
    _parts(c, **{"r2/i0/gripper": np.zeros(3), "r2/i0/arm/joint": np.ones(3)})
    assert bench_robot.compare_actions(str(a), str(b))["common"] == 2
    assert bench_robot.compare_actions(str(a), str(b))["match"] is True
    assert bench_robot.compare_actions(str(a), str(c))["match"] is False


def test_compare_needs_the_same_action_names_for_replayed_robots(tmp_path):
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    extra = {"r2/i0/gripper": np.zeros(1), "r1/planned": np.int64(1), "r1/i0/arm": np.zeros(3)}
    _parts(a, **{"r2/i0/arm": np.zeros(3)}, **extra)
    _parts(b, **{"r2/i0/arm": np.zeros(3)})
    report = bench_robot.compare_actions(str(a), str(b))
    assert report["missing_in_b"] == 1
    assert report["match"] is False


def test_slow_reset_counts_as_stall():
    records, _, _ = _run(
        ["--profile", "pi05", "--num-requests", "2", "--episode-length", "1", "--warmup", "0",
         "--mode", "paced", "--control-hz", "1000", "--exec-steps", "2"],
        reset_s=0.1,
    )  # fmt: skip
    second = [r for r in records if r.kind == "infer"][1]
    assert second.stall_s >= 0.09, "the robot had no actions while the reset ran"


def test_numpy_action_horizon_is_checked():
    with pytest.raises(bench_robot.SweepAbortedError, match="exceeds the server's action_horizon"):
        _run(["--profile", "pi05", "--num-requests", "1", "--warmup", "0", "--mode", "paced", "--control-hz", "100",
              "--exec-steps", str(HORIZON + 1)], horizon=np.int64(HORIZON))  # fmt: skip


def test_request_timeout_aborts_the_robot_count():
    with pytest.raises(bench_robot.SweepAbortedError, match="TimeoutError"):
        _run(["--profile", "pi05", "--num-requests", "1", "--warmup", "0", "--request-timeout", "0.05"], delay_s=0.5)


def test_aborted_count_keeps_earlier_results(tmp_path, monkeypatch):
    async def fake_run_once(args, num_robots, pacing):
        if num_robots == 4:
            raise bench_robot.SweepAbortedError("ConnectionClosedOK: idle timeout")
        return [_infer(i, 0, 0.0, 0.05) for i in range(num_robots)], {}, {}

    monkeypatch.setattr(bench_robot, "run_once", fake_run_once)
    result = tmp_path / "result.json"
    rc = bench_robot.main(
        ["--profile", "pi05", "--num-robots", "1,2,4,8", "--slo-ms", "100", "--cooldown", "0",
         "--result-json", str(result)]
    )  # fmt: skip
    assert rc == 1
    data = json.loads(result.read_text())
    assert [run["num_robots"] for run in data["runs"]] == [1, 2, 4]
    assert "idle timeout" in data["runs"][-1]["aborted"]
    assert data["capacity"] == 2


def test_compare_exit_status(tmp_path):
    a, b, c = tmp_path / "a.npz", tmp_path / "b.npz", tmp_path / "c.npz"
    _saved(a, 1, [0])
    _saved(b, 1, [0])
    _saved(c, 1, [0], value=1.0)
    assert bench_robot.main(["--compare", str(a), str(b)]) == 0
    assert bench_robot.main(["--compare", str(a), str(c)]) == 1
    assert bench_robot.main(["--compare", str(a), str(c), "--atol", "1.0"]) == 0
