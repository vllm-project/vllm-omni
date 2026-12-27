# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for the LingBot-World realtime streaming benchmark.

The arithmetic is tested against the server's own formulas rather than against
hand-copied expectations. Protocol handling uses a real WebSocket server that
replays ``/v1/realtime/video`` with scripted delays, plus deterministic sockets
for terminal races, to check event parsing and timing at the client boundary.
"""

from __future__ import annotations

# ruff: noqa: E402, I001
import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vllm_omni.benchmarks.realtime_video.client import (
    BenchmarkError,
    resolve_image_reference,
    run_session,
)
from vllm_omni.benchmarks.realtime_video.compat import (
    build_workload,
    endpoint_url,
    parse_args,
    run_benchmark,
)
from vllm_omni.benchmarks.realtime_video.workload import (
    DEFAULT_WARMUP_CHUNKS,
    FRAMES_PER_BLOCK,
    ChunkRecord,
    PromptUpdate,
    Workload,
    aggregate_metrics,
    build_camera_script,
    chunks_for_num_frames,
    compute_metrics,
    default_workload,
    load_workload,
    num_frames_for_chunks,
    percentile,
    pixel_frames_in_chunk,
    simulate_playback,
    steady_chunk_deadline_ms,
)

_IMAGE = "data:image/png;base64,Zm9v"


def _workload(num_chunks: int = 8, fps: int = 16) -> Workload:
    return default_workload(image_reference=_IMAGE, num_chunks=num_chunks, fps=fps)


# --------------------------------------------------------------------------- #
# Chunk and frame arithmetic
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("num_chunks", list(range(1, 33)))
def test_frame_count_round_trips_through_the_server_formula(num_chunks: int) -> None:
    """``num_frames`` must land on a rollout of exactly the requested chunks.

    The server derives chunk count as ``((num_frames - 1) // 4 + 1) // 3``; if
    the benchmark's inverse is off by one frame the run silently generates a
    different number of blocks than it reports.
    """
    assert chunks_for_num_frames(num_frames_for_chunks(num_chunks)) == num_chunks


def test_recipe_frame_counts_match_the_documented_chunk_counts() -> None:
    # The recipe states three chunks for num_frames 33 and seven for 81.
    assert chunks_for_num_frames(33) == 3
    assert chunks_for_num_frames(81) == 7
    assert num_frames_for_chunks(3) == 33
    assert num_frames_for_chunks(7) == 81


def test_first_chunk_is_short_because_the_decoder_expands_it_once() -> None:
    assert pixel_frames_in_chunk(0) == 9
    assert pixel_frames_in_chunk(1) == 12
    assert pixel_frames_in_chunk(7) == 12
    # A whole rollout's frames are the sum of its chunks' frames.
    assert sum(pixel_frames_in_chunk(index) for index in range(5)) == num_frames_for_chunks(5)


def test_camera_script_holds_one_three_entry_action_list_per_chunk() -> None:
    script = build_camera_script(4, "orbit")
    assert len(script) == 4
    assert all(len(actions) == FRAMES_PER_BLOCK for actions in script)
    # orbit advances through the action keys so successive chunks differ.
    assert script[0] != script[1]


def test_unknown_camera_pattern_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown camera pattern"):
        build_camera_script(2, "sideways")


# --------------------------------------------------------------------------- #
# Workload
# --------------------------------------------------------------------------- #


def test_session_start_payload_matches_the_documented_protocol() -> None:
    workload = _workload(num_chunks=3)
    payload = workload.session_start_payload("robbyant/lingbot-world-v2-14b-causal-fast-diffusers")
    assert payload["type"] == "session.start"
    assert payload["num_frames"] == 33
    assert payload["image_reference"] == {"image_url": _IMAGE}
    assert payload["extra_params"]["flow_shift"] == 5.0
    assert len(payload["extra_params"]["camera_action_script"]) == 3


def test_workload_rejects_a_camera_script_with_the_wrong_block_width() -> None:
    with pytest.raises(ValueError, match="exactly 3 action lists"):
        Workload(prompt="p", image_reference=_IMAGE, camera_script=[[["w"], ["w"]]])


def test_workload_rejects_geometry_the_cache_cannot_serve() -> None:
    with pytest.raises(ValueError, match="multiples of 16"):
        Workload(prompt="p", image_reference=_IMAGE, camera_script=build_camera_script(1, "forward"), width=831)


def test_prompt_update_beyond_the_rollout_is_rejected() -> None:
    with pytest.raises(ValueError, match="never fires"):
        Workload(
            prompt="p",
            image_reference=_IMAGE,
            camera_script=build_camera_script(2, "forward"),
            prompt_updates=(PromptUpdate(after_chunk=5, prompt="later"),),
        )


@pytest.mark.parametrize("from_file", [False, True])
def test_duplicate_prompt_update_boundaries_are_rejected(tmp_path: Path, from_file: bool) -> None:
    updates = [
        {"after_chunk": 1, "prompt": "Rain begins"},
        {"after_chunk": 0, "prompt": "Clouds gather"},
        {"after_chunk": 1, "prompt": "Rain stops"},
    ]
    with pytest.raises(ValueError, match="Duplicate prompt update after chunk 1"):
        if from_file:
            path = tmp_path / "rollout.json"
            path.write_text(json.dumps({"image": _IMAGE, "num_chunks": 3, "prompt_updates": updates}))
            build_workload(parse_args(["--workload", str(path)]))
        else:
            Workload(
                prompt="p",
                image_reference=_IMAGE,
                camera_script=build_camera_script(3, "forward"),
                prompt_updates=(
                    PromptUpdate(after_chunk=1, prompt="Rain begins"),
                    PromptUpdate(after_chunk=0, prompt="Clouds gather"),
                    PromptUpdate(after_chunk=1, prompt="Rain stops"),
                ),
            )


def test_workload_file_is_loaded_and_cli_overrides_win(tmp_path: Path) -> None:
    path = tmp_path / "rollout.json"
    path.write_text(
        json.dumps(
            {
                "prompt": "A quiet street",
                "image": "https://example.invalid/frame.png",
                "num_chunks": 4,
                "camera_pattern": "hold",
                "fps": 12,
                "seed": 7,
                "prompt_updates": [{"after_chunk": 1, "prompt": "Rain begins", "transition_chunks": 2}],
            }
        )
    )
    workload = load_workload(path, overrides={"fps": 24, "seed": None})
    assert workload.prompt == "A quiet street"
    assert workload.num_chunks == 4
    assert workload.fps == 24, "an explicit CLI value must beat the file"
    assert workload.seed == 7, "a None override must leave the file value alone"
    assert workload.prompt_updates[0].transition_chunks == 2


def test_workload_file_without_a_rollout_length_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "rollout.json"
    path.write_text(json.dumps({"image": "https://example.invalid/frame.png"}))
    with pytest.raises(ValueError, match="camera_action_script or num_chunks"):
        load_workload(path)


def test_local_image_is_inlined_as_a_data_url(tmp_path: Path) -> None:
    image = tmp_path / "frame.png"
    image.write_bytes(b"\x89PNG\r\n\x1a\n")
    reference = resolve_image_reference(str(image))
    assert reference.startswith("data:image/png;base64,")
    assert resolve_image_reference("https://example.invalid/a.png") == "https://example.invalid/a.png"
    with pytest.raises(BenchmarkError, match="neither a URL nor a readable file"):
        resolve_image_reference(str(tmp_path / "missing.png"))


# --------------------------------------------------------------------------- #
# Metric math
# --------------------------------------------------------------------------- #


def test_rtf_is_a_cost_not_a_speed() -> None:
    """RTF must match vLLM-Omni's own formula, where lower is better.

    ``vllm_omni/metrics/definitions.py::compute_audio_rtf`` is
    ``latency / duration`` with the docstring "SLO red line < 1", and
    ``benchmarks/patch/patch.py`` sets ``video_rtf = generation_s /
    video_duration``. Emitting the reciprocal under the same field name would
    silently invert every dashboard that aggregates it, so the direction is
    pinned here rather than left to a comment.
    """
    # Two chunks, 9 + 12 = 21 frames at 12 fps = 1.75 s of video, generated in 3.5 s.
    slow = compute_metrics(_records([1.0, 2.5]), fps=12, warmup_chunks=0, session_wall_s=3.5)
    assert slow["video_seconds"] == pytest.approx(1.75)
    assert slow["video_rtf"] == pytest.approx(2.0), "twice as slow as real time"
    assert slow["video_rtfx"] == pytest.approx(0.5)

    fast = compute_metrics(_records([0.4, 0.475]), fps=12, warmup_chunks=0, session_wall_s=0.875)
    assert fast["video_rtf"] == pytest.approx(0.5), "twice as fast as real time"
    assert fast["video_rtf"] < 1.0 < slow["video_rtf"]
    assert fast["video_rtf"] * fast["video_rtfx"] == pytest.approx(1.0)


def test_steady_rtf_is_the_chunk_interval_over_its_deadline() -> None:
    """A steady chunk's RTF is just its interval divided by its video duration."""
    metrics = compute_metrics(_records([1.0] + [1.357] * 15), fps=12, warmup_chunks=6)
    # 12 frames at 12 fps = 1000 ms of video per steady chunk.
    assert metrics["chunk_deadline_ms"] == pytest.approx(1000.0)
    assert metrics["steady_video_rtf"] == pytest.approx(1.357, abs=1e-3)


def test_percentile_interpolates_so_short_runs_still_report_tails() -> None:
    values = [10.0, 20.0, 30.0, 40.0]
    assert percentile(values, 0.0) == 10.0
    assert percentile(values, 1.0) == 40.0
    assert percentile(values, 0.5) == 25.0
    assert percentile([5.0], 0.99) == 5.0


def _records(intervals: list[float]) -> list[ChunkRecord]:
    """One record per entry; ``intervals[0]`` is the TTFC, the rest are gaps."""
    records: list[ChunkRecord] = []
    arrival = 0.0
    for index, interval in enumerate(intervals):
        arrival += interval
        records.append(
            ChunkRecord(
                index=index,
                arrival_s=arrival,
                inter_arrival_s=interval,
                byte_length=1000,
                num_frames=pixel_frames_in_chunk(index),
            )
        )
    return records


def test_steady_state_excludes_the_unsaturated_attention_window() -> None:
    """Warmup chunks must not drag the steady-state mean down.

    The first six chunks attend over a growing window, so they are genuinely
    cheaper. A benchmark that averages them in reports a cadence the session
    will never sustain.
    """
    intervals = [1.0] + [0.2] * (DEFAULT_WARMUP_CHUNKS - 1) + [0.8] * 4
    metrics = compute_metrics(_records(intervals), fps=16, warmup_chunks=DEFAULT_WARMUP_CHUNKS)
    assert metrics["interval_steady"]["count"] == 3
    assert metrics["interval_steady"]["mean_ms"] == pytest.approx(800.0)
    assert metrics["interval_all"]["mean_ms"] < metrics["interval_steady"]["mean_ms"]


def test_short_rollouts_report_that_steady_state_was_never_reached() -> None:
    metrics = compute_metrics(_records([1.0, 0.5, 0.5]), fps=16, warmup_chunks=DEFAULT_WARMUP_CHUNKS)
    assert metrics["steady_state_reached"] is False
    assert metrics["interval_steady"] == {}
    assert "slo_attainment" not in metrics


def test_real_time_factor_and_deadline_use_the_true_frame_counts() -> None:
    # Eight chunks: 9 + 7*12 = 93 frames at 16 fps = 5.8125 s of video.
    metrics = compute_metrics(_records([1.0] + [0.5] * 7), fps=16, warmup_chunks=0, session_wall_s=5.8125)
    assert metrics["total_frames"] == 93
    assert metrics["video_seconds"] == pytest.approx(5.8125)
    assert metrics["video_rtf"] == pytest.approx(1.0)
    assert metrics["video_rtfx"] == pytest.approx(1.0)
    # A steady chunk carries 12 frames, so real time allows 750 ms at 16 fps.
    assert metrics["chunk_deadline_ms"] == pytest.approx(750.0)
    assert steady_chunk_deadline_ms(12) == pytest.approx(1000.0)


def test_slo_attainment_counts_only_steady_chunks() -> None:
    intervals = [1.0] + [0.1] * 5 + [0.7, 0.9, 0.7, 0.9]
    metrics = compute_metrics(_records(intervals), fps=16, warmup_chunks=6, slo_ms=750.0)
    assert metrics["slo_attainment"] == pytest.approx(2 / 3)
    assert metrics["slo_violations"] == 1


def test_playback_simulation_finds_stalls_a_percentile_would_hide() -> None:
    """One late chunk behind a one-chunk buffer is a visible stall."""
    # 12 frames at 16 fps = 750 ms of playback per chunk; chunk 3 takes 2 s.
    intervals = [1.0, 0.5, 0.5, 2.0, 0.5]
    result = simulate_playback(_records(intervals), fps=16, buffer_chunks=1)
    assert result.underrun_count >= 1
    assert result.first_underrun_chunk == 3
    assert result.total_stall_s > 0.0


def test_a_deeper_buffer_absorbs_the_same_jitter() -> None:
    intervals = [1.0, 0.5, 0.5, 1.4, 0.2, 0.2]
    fast = simulate_playback(_records(intervals), fps=16, buffer_chunks=1)
    buffered = simulate_playback(_records(intervals), fps=16, buffer_chunks=3)
    assert buffered.underrun_count < fast.underrun_count


def test_playback_startup_and_steady_stalls_preserve_the_complete_total() -> None:
    records = _records([1.0, 0.9, 0.5, 2.0, 0.5])
    result = simulate_playback(records, fps=16, buffer_chunks=1, startup_chunks=2)
    assert result.startup_stall_s > 0
    assert result.steady_stall_s > 0
    assert result.total_stall_s == pytest.approx(result.startup_stall_s + result.steady_stall_s)
    later_boundary = simulate_playback(records, fps=16, buffer_chunks=1, startup_chunks=4)
    assert later_boundary.total_stall_s == result.total_stall_s
    assert later_boundary.underrun_count == result.underrun_count
    assert later_boundary.steady_stall_s == 0


def test_compute_metrics_labels_stalls_using_the_pinned_steady_window() -> None:
    records = _records([1.0, 0.9, 0.5, 2.0, 0.5, 0.5, 0.5, 2.0, 0.5])
    metrics = compute_metrics(records, fps=16, warmup_chunks=6)
    playback = metrics["playback"]
    assert playback["startup_chunks"] == 6
    assert playback["startup_stall_ms"] > 0
    assert playback["steady_stall_ms"] > 0
    assert playback["total_stall_ms"] == pytest.approx(playback["startup_stall_ms"] + playback["steady_stall_ms"])


def test_playback_rejects_a_buffer_deeper_than_the_rollout() -> None:
    with pytest.raises(ValueError, match="exceeds"):
        simulate_playback(_records([1.0, 0.5]), fps=16, buffer_chunks=9)


def test_aggregate_pools_sessions_and_reports_spread() -> None:
    fast = compute_metrics(_records([1.0] + [0.1] * 5 + [0.6] * 4), fps=16, warmup_chunks=6)
    slow = compute_metrics(_records([1.0] + [0.1] * 5 + [0.9] * 4), fps=16, warmup_chunks=6)
    aggregate = aggregate_metrics([fast, slow], fps=16)
    assert aggregate["sessions"] == 2
    assert aggregate["steady_interval_ms_mean"] == pytest.approx(750.0)
    assert aggregate["steady_interval_ms_spread"] == pytest.approx(300.0)
    assert aggregate["video_rtf_best"] <= aggregate["video_rtf_mean"] <= aggregate["video_rtf_worst"]


def test_single_session_aggregate_is_the_session_itself() -> None:
    metrics = compute_metrics(_records([1.0] + [0.5] * 3), fps=16, warmup_chunks=0)
    aggregate = aggregate_metrics([metrics], fps=16)
    assert aggregate["sessions"] == 1
    assert aggregate["video_rtf"] == metrics["video_rtf"]


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def test_endpoint_url_normalizes_http_and_appends_the_ws_path() -> None:
    assert endpoint_url(parse_args([])) == "ws://127.0.0.1:8000/v1/realtime/video"
    assert endpoint_url(parse_args(["--host", "h", "--port", "9"])) == "ws://h:9/v1/realtime/video"
    args = parse_args(["--base-url", "http://example.invalid:8099"])
    assert endpoint_url(args) == "ws://example.invalid:8099/v1/realtime/video"
    args = parse_args(["--base-url", "ws://example.invalid:8099/v1/realtime/video"])
    assert endpoint_url(args) == "ws://example.invalid:8099/v1/realtime/video"


def test_cli_rejects_a_zero_chunk_buffer() -> None:
    with pytest.raises(SystemExit):
        parse_args(["--playback-buffer-chunks", "0"])
    with pytest.raises(SystemExit):
        parse_args(["--target-fps", "0"])


def test_the_real_time_basis_is_independent_of_the_mux_label() -> None:
    """The checkpoint declares no frame rate, so the basis must be statable.

    The same measured cadence has RTF 1.809 at 16 fps and 1.357 at 12 fps;
    tying that verdict to the fps sent to the muxer would let a playback label
    silently decide whether a run passes.
    """
    records = _records([1.0] + [1.357] * 15)
    at_16 = compute_metrics(records, fps=16, warmup_chunks=6)
    at_12 = compute_metrics(records, fps=12, warmup_chunks=6)
    assert at_16["chunk_deadline_ms"] == pytest.approx(750.0)
    assert at_12["chunk_deadline_ms"] == pytest.approx(1000.0)
    # RTF is cost, so the harsher 16 fps basis scores WORSE (higher).
    assert at_16["video_rtf"] > at_12["video_rtf"]
    # Same wall clock, same bytes: only the basis moved.
    assert at_16["video_rtf"] / at_12["video_rtf"] == pytest.approx(16 / 12)
    assert parse_args([]).realtime_video_target_fps is None, "default defers to the workload fps"


# --------------------------------------------------------------------------- #
# Protocol handling against a scripted server
# --------------------------------------------------------------------------- #


def _serve(script):
    """Return an async context manager yielding a ws:// URL for ``script``."""
    from websockets.asyncio.server import Server, serve

    class _Server:
        def __init__(self) -> None:
            self.server: Server | None = None
            self.start_payloads: list[dict] = []

        async def __aenter__(self) -> str:
            async def handler(websocket) -> None:
                self.start_payloads.append(json.loads(await websocket.recv()))
                await script(websocket, self.start_payloads[-1])

            self.server = await serve(handler, "127.0.0.1", 0)
            port = next(iter(self.server.sockets)).getsockname()[1]
            return f"ws://127.0.0.1:{port}/v1/realtime/video"

        async def __aexit__(self, *exc) -> None:
            assert self.server is not None
            self.server.close()
            await self.server.wait_closed()

    return _Server()


async def _emit_rollout(websocket, payload, *, intervals=None, chunks=None, trailer=True, done=True) -> None:
    """Replay the documented event order: start, metadata+binary per chunk, done."""
    num_chunks = chunks if chunks is not None else len(payload["extra_params"]["camera_action_script"])
    await websocket.send(json.dumps({"type": "video.start", "request_id": "req-1", "format": "m4s"}))
    for index in range(num_chunks):
        if intervals is not None:
            await asyncio.sleep(intervals[index])
        frames = pixel_frames_in_chunk(index)
        body = bytes([index % 256]) * (100 + index)
        await websocket.send(
            json.dumps(
                {
                    "type": "video.chunk_metadata",
                    "request_id": "req-1",
                    "kind": "media",
                    "num_frames": frames,
                    "byte_length": len(body),
                    "generation_chunk_index": index,
                }
            )
        )
        await websocket.send(body)
    if trailer:
        tail = b"\x00" * 8
        await websocket.send(
            json.dumps(
                {
                    "type": "video.chunk_metadata",
                    "request_id": "req-1",
                    "kind": "trailer",
                    "num_frames": 0,
                    "byte_length": len(tail),
                    "generation_chunk_index": None,
                }
            )
        )
        await websocket.send(tail)
    if done:
        await websocket.send(json.dumps({"type": "session.done", "stopped": False, "chunks": num_chunks}))


def _run(coro):
    return asyncio.run(asyncio.wait_for(coro, timeout=30))


def test_session_records_one_chunk_per_block_and_ignores_the_trailer() -> None:
    workload = _workload(num_chunks=4)

    async def uncompressed_rollout(websocket, payload) -> None:
        # Encoded MP4 chunks must not negotiate transport recompression.
        assert websocket.protocol.extensions == []
        await _emit_rollout(websocket, payload)

    async def scenario() -> None:
        server = _serve(uncompressed_rollout)
        url = await server.__aenter__()
        try:
            result = await run_session(
                url,
                "model",
                workload,
                first_chunk_timeout=10,
                chunk_timeout=10,
                ping_interval=0,
                collect_media=True,
                print_chunks=False,
            )
        finally:
            await server.__aexit__(None, None, None)

        assert [record.index for record in result.records] == [0, 1, 2, 3]
        assert [record.num_frames for record in result.records] == [9, 12, 12, 12]
        assert result.request_id == "req-1"
        assert result.ttfc_s is not None and result.ttfc_s > 0
        # The trailer's bytes are kept for remuxing but carry no chunk record.
        assert len(result.media) == sum(record.byte_length for record in result.records) + 8
        assert server.start_payloads[0]["num_frames"] == workload.num_frames

    _run(scenario())


@pytest.mark.parametrize("warmup_sessions", [0, 1, 2])
def test_short_warmup_does_not_shorten_measured_rollout(tmp_path: Path, warmup_sessions: int) -> None:
    async def scenario() -> None:
        server = _serve(_emit_rollout)
        async with server as url:
            result = await run_benchmark(
                parse_args(
                    [
                        "--base-url",
                        url,
                        "--image",
                        _IMAGE,
                        "--num-chunks",
                        "10",
                        "--warmup-sessions",
                        str(warmup_sessions),
                        "--warmup-num-chunks",
                        "8",
                        "--ping-interval",
                        "0",
                        "--output-json",
                        str(tmp_path / "benchmark.json"),
                    ]
                )
            )
        assert [chunks_for_num_frames(payload["num_frames"]) for payload in server.start_payloads] == [
            *([8] * warmup_sessions),
            10,
        ]
        assert len(result["sessions"][0]["chunks"]) == 10
        assert result["config"]["warmup_num_chunks"] == 8
        assert len(result["warmups"]) == warmup_sessions
        for index, warmup in enumerate(result["warmups"]):
            assert warmup["session_index"] == index
            assert warmup["measured"] is False
            assert len(warmup["chunks"]) == 8
            assert warmup["ttfc_ms"] == warmup["chunks"][0]["arrival_s"] * 1000
            assert 0 <= warmup["video_start_ms"] <= warmup["ttfc_ms"]
            assert warmup["wall_seconds"] >= warmup["chunks"][-1]["arrival_s"]
        assert result["metrics"]["sessions"] == 1
        assert result["metrics"]["chunks_received"] == 10
        assert result["metrics"]["total_frames"] == 117
        assert result["metrics"]["ttfc_ms"] == result["sessions"][0]["metrics"]["ttfc_ms"]
        assert json.loads((tmp_path / "benchmark.json").read_text())["warmups"] == result["warmups"]
        common = json.loads((tmp_path / "benchmark-serve-result.json").read_text())
        assert common["realtime_video"] == result

    _run(scenario())


def test_measured_intervals_track_the_server_cadence() -> None:
    workload = _workload(num_chunks=3)

    async def script(websocket, payload) -> None:
        await _emit_rollout(websocket, payload, intervals=[0.05, 0.30, 0.05])

    async def scenario() -> None:
        server = _serve(script)
        url = await server.__aenter__()
        try:
            result = await run_session(
                url,
                "model",
                workload,
                first_chunk_timeout=10,
                chunk_timeout=10,
                ping_interval=0,
                collect_media=False,
                print_chunks=False,
            )
        finally:
            await server.__aexit__(None, None, None)

        intervals = [record.inter_arrival_s for record in result.records]
        assert intervals[1] == pytest.approx(0.30, abs=0.15)
        assert intervals[2] < intervals[1], "a fast chunk must not inherit the slow one's interval"
        assert result.records[0].arrival_s == pytest.approx(result.ttfc_s)

    _run(scenario())


def test_a_short_rollout_fails_loudly_instead_of_reporting_a_partial_cadence() -> None:
    workload = _workload(num_chunks=4)

    async def script(websocket, payload) -> None:
        await _emit_rollout(websocket, payload, chunks=2)

    async def scenario() -> None:
        server = _serve(script)
        url = await server.__aenter__()
        try:
            with pytest.raises(BenchmarkError, match="Expected 4 chunks"):
                await run_session(
                    url,
                    "model",
                    workload,
                    first_chunk_timeout=10,
                    chunk_timeout=10,
                    ping_interval=0,
                    collect_media=False,
                    print_chunks=False,
                )
        finally:
            await server.__aexit__(None, None, None)

    _run(scenario())


@pytest.mark.parametrize("phase", ["warmup", "session"])
@pytest.mark.parametrize("failure", ["timeout", "short", "server_error"])
def test_failed_benchmark_retains_received_chunks(tmp_path: Path, phase: str, failure: str) -> None:
    async def script(websocket, payload) -> None:
        await _emit_rollout(websocket, payload, chunks=1, trailer=False, done=failure == "short")
        if failure == "server_error":
            await websocket.send(json.dumps({"type": "error", "message": "injected engine failure"}))
        elif failure == "timeout":
            await websocket.wait_closed()

    async def scenario() -> None:
        async with _serve(script) as url:
            output = tmp_path / "benchmark.json"
            args = parse_args(
                [
                    "--base-url",
                    url,
                    "--image",
                    "data:image/png;base64,eA==",
                    "--num-chunks",
                    "4",
                    "--warmup-sessions",
                    "1" if phase == "warmup" else "0",
                    "--first-chunk-timeout",
                    "5",
                    "--chunk-timeout",
                    "0.2",
                    "--ping-interval",
                    "0",
                    "--output-json",
                    str(output),
                ]
            )
            message = {
                "timeout": "No media chunk",
                "short": "Expected 4 chunks",
                "server_error": "injected engine failure",
            }[failure]
            with pytest.raises(BenchmarkError, match=message):
                await run_benchmark(args)
        assert not output.exists(), "an incomplete run must not produce a successful benchmark"
        # The common writer retains failed raw observations; compatibility
        # must not publish that document as a successful legacy measurement.
        shared = json.loads((tmp_path / "benchmark-serve-result.json").read_text())["realtime_video"]
        assert shared["passed"] is False
        trace = shared["warmups" if phase == "warmup" else "sessions"][0]
        assert trace["success"] is False and message in trace["error"]
        assert trace["request_id"] == "req-1"
        assert shared["workload"]["num_chunks"] == 4
        assert len(trace["chunks"]) == 1
        assert trace["chunks"][0]["index"] == 0
        assert trace["chunks"][0]["byte_length"] == 100
        assert trace["ttfc_ms"] == trace["chunks"][0]["arrival_s"] * 1000
        assert 0 <= trace["video_start_ms"] <= trace["ttfc_ms"]
        assert trace["wall_seconds"] >= trace["chunks"][0]["arrival_s"]
        assert any(event["type"] == "video.start" for event in trace["events"])
        assert "metrics" not in trace

    _run(scenario())


def test_failed_trace_write_preserves_the_session_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    occupied = tmp_path / "occupied"
    occupied.write_text("existing file")

    async def script(websocket, payload) -> None:
        await _emit_rollout(websocket, payload, chunks=1, trailer=False)

    async def scenario() -> None:
        async with _serve(script) as url:
            with pytest.raises(BenchmarkError, match="Expected 4 chunks"):
                await run_session(
                    url,
                    "model",
                    _workload(num_chunks=4),
                    first_chunk_timeout=5,
                    chunk_timeout=5,
                    ping_interval=0,
                    collect_media=False,
                    print_chunks=False,
                    failure_output=occupied / "failure.json",
                )

    _run(scenario())
    assert "Could not retain failed session trace" in capsys.readouterr().err
    assert occupied.read_text() == "existing file"


def test_a_server_error_event_aborts_the_session() -> None:
    workload = _workload(num_chunks=2)

    async def script(websocket, payload) -> None:
        await websocket.send(json.dumps({"type": "error", "message": "resolution mismatch"}))

    async def scenario() -> None:
        server = _serve(script)
        url = await server.__aenter__()
        try:
            with pytest.raises(BenchmarkError, match="resolution mismatch.*requested 2 chunks"):
                await run_session(
                    url,
                    "model",
                    workload,
                    first_chunk_timeout=10,
                    chunk_timeout=10,
                    ping_interval=0,
                    collect_media=False,
                    print_chunks=False,
                )
        finally:
            await server.__aexit__(None, None, None)

    _run(scenario())


def test_a_stalled_server_times_out_rather_than_hanging() -> None:
    workload = _workload(num_chunks=2)

    async def script(websocket, payload) -> None:
        await websocket.send(json.dumps({"type": "video.start", "request_id": "req-1", "format": "m4s"}))
        await asyncio.sleep(5)

    async def scenario() -> None:
        server = _serve(script)
        url = await server.__aenter__()
        try:
            with pytest.raises(BenchmarkError, match="No media chunk for"):
                await run_session(
                    url,
                    "model",
                    workload,
                    first_chunk_timeout=0.4,
                    chunk_timeout=0.4,
                    ping_interval=0,
                    collect_media=False,
                    print_chunks=False,
                )
        finally:
            await server.__aexit__(None, None, None)

    _run(scenario())


def test_keepalive_pings_reach_the_server_during_a_slow_first_chunk() -> None:
    """A compiled first block can outlast the server's stall timeout."""
    workload = _workload(num_chunks=1)
    seen: list[str] = []

    async def script(websocket, payload) -> None:
        await websocket.send(json.dumps({"type": "video.start", "request_id": "req-1", "format": "m4s"}))

        async def drain() -> None:
            async for message in websocket:
                event = json.loads(message)
                seen.append(event["type"])
                if event["type"] == "session.ping":
                    await websocket.send(json.dumps({"type": "session.pong"}))

        drainer = asyncio.create_task(drain())
        await asyncio.sleep(0.35)
        await _emit_rollout(websocket, payload, trailer=False)
        drainer.cancel()

    async def scenario() -> None:
        server = _serve(script)
        url = await server.__aenter__()
        try:
            result = await run_session(
                url,
                "model",
                workload,
                first_chunk_timeout=10,
                chunk_timeout=10,
                ping_interval=0.1,
                collect_media=False,
                print_chunks=False,
            )
        finally:
            await server.__aexit__(None, None, None)
        assert len(result.records) == 1
        assert "session.ping" in seen

    _run(scenario())


class _ClosedPingWebSocket:
    """Deliver buffered terminal frames only after the actual ping task fails."""

    def __init__(self, messages: list[str | bytes]) -> None:
        self.messages = messages
        self.ping_sent = asyncio.Event()
        self.ping_task: asyncio.Task[None] | None = None

    async def send(self, message: str) -> None:
        from websockets.exceptions import ConnectionClosedError

        if json.loads(message)["type"] == "session.ping":
            self.ping_task = asyncio.current_task()
            self.ping_sent.set()
            raise ConnectionClosedError(None, None)

    async def recv(self) -> str | bytes:
        await self.ping_sent.wait()
        assert self.ping_task is not None
        while not self.ping_task.done():
            await asyncio.sleep(0)
        return self.messages.pop(0)

    async def __aenter__(self) -> _ClosedPingWebSocket:
        return self

    async def __aexit__(self, *exc: object) -> None:
        pass


def test_failed_keepalive_preserves_server_rejection(monkeypatch: pytest.MonkeyPatch) -> None:
    """A ping failure must not replace the server's actionable rejection."""
    socket = _ClosedPingWebSocket([json.dumps({"type": "error", "message": "resolution mismatch"})])
    monkeypatch.setattr("websockets.asyncio.client.connect", lambda *args, **kwargs: socket)

    async def scenario() -> None:
        with pytest.raises(BenchmarkError, match="resolution mismatch.*requested 2 chunks"):
            await run_session(
                "ws://scripted.invalid/v1/realtime/video",
                "model",
                _workload(num_chunks=2),
                first_chunk_timeout=5,
                chunk_timeout=5,
                ping_interval=0.001,
                collect_media=False,
                print_chunks=False,
            )

    _run(scenario())


def test_failed_keepalive_preserves_completed_session(monkeypatch: pytest.MonkeyPatch) -> None:
    """A buffered complete rollout remains successful after the socket closes."""
    socket = _ClosedPingWebSocket(
        [
            json.dumps({"type": "video.start", "request_id": "req-1"}),
            json.dumps({"type": "video.chunk_metadata", "kind": "media", "generation_chunk_index": 0, "num_frames": 9}),
            b"complete-media",
            json.dumps({"type": "session.done", "stopped": False, "chunks": 1}),
        ]
    )
    monkeypatch.setattr("websockets.asyncio.client.connect", lambda *args, **kwargs: socket)

    async def scenario() -> None:
        result = await run_session(
            "ws://scripted.invalid/v1/realtime/video",
            "model",
            _workload(num_chunks=1),
            first_chunk_timeout=5,
            chunk_timeout=5,
            ping_interval=0.001,
            collect_media=True,
            print_chunks=False,
        )
        assert result.request_id == "req-1"
        assert len(result.records) == 1
        assert result.media == b"complete-media"
        assert result.done_event["type"] == "session.done"

    _run(scenario())


def test_caller_cancellation_propagates_during_keepalive_cleanup(monkeypatch: pytest.MonkeyPatch) -> None:
    """Consuming child cancellation must not consume cancellation of the caller."""

    async def scenario() -> None:
        keepalive_started = asyncio.Event()
        cleanup_started = asyncio.Event()

        async def draining_keepalive(websocket, send_lock, interval) -> None:
            keepalive_started.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                cleanup_started.set()
                await asyncio.Future()

        monkeypatch.setattr("vllm_omni.benchmarks.realtime_video.client._keepalive", draining_keepalive)

        async def script(websocket, payload) -> None:
            await keepalive_started.wait()
            await _emit_rollout(websocket, payload, trailer=False)

        async with _serve(script) as url:
            task = asyncio.create_task(
                run_session(
                    url,
                    "model",
                    _workload(num_chunks=1),
                    first_chunk_timeout=5,
                    chunk_timeout=5,
                    ping_interval=0.001,
                    collect_media=False,
                    print_chunks=False,
                )
            )
            try:
                await asyncio.wait_for(cleanup_started.wait(), timeout=5)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            finally:
                if not task.done():
                    task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    _run(scenario())


def test_prompt_updates_are_sent_on_their_chunk_boundary() -> None:
    update = PromptUpdate(after_chunk=0, prompt="Rain begins", transition_chunks=1)
    payload = update.to_payload()
    workload = Workload(
        prompt="start",
        image_reference=_IMAGE,
        camera_script=build_camera_script(3, "forward"),
        prompt_updates=(update,),
    )
    received: list[dict] = []

    async def script(websocket, payload) -> None:
        async def drain() -> None:
            async for message in websocket:
                received.append(json.loads(message))

        drainer = asyncio.create_task(drain())
        await _emit_rollout(websocket, payload, intervals=[0.02, 0.15, 0.02], chunks=workload.num_chunks, trailer=False)
        await asyncio.sleep(0.05)
        drainer.cancel()

    async def scenario() -> None:
        server = _serve(script)
        url = await server.__aenter__()
        try:
            await run_session(
                url,
                "model",
                workload,
                first_chunk_timeout=10,
                chunk_timeout=10,
                ping_interval=0,
                collect_media=False,
                print_chunks=False,
            )
        finally:
            await server.__aexit__(None, None, None)
        interactions = [event for event in received if event.get("type") == "session.interaction"]
        assert len(interactions) == 1
        assert interactions[0] == payload

    _run(scenario())


@pytest.mark.parametrize("delivered", [0, 1])
def test_pongs_do_not_extend_media_deadlines(delivered) -> None:
    seen = []

    async def script(websocket, payload) -> None:
        if delivered:
            await websocket.send(
                json.dumps(
                    {
                        "type": "video.chunk_metadata",
                        "kind": "media",
                        "generation_chunk_index": 0,
                        "num_frames": 9,
                    }
                )
            )
            await websocket.send(b"media")
        async for message in websocket:
            seen.append(json.loads(message)["type"])
            await websocket.send(json.dumps({"type": "session.pong"}))

    async def scenario() -> None:
        async with _serve(script) as url:
            with pytest.raises(BenchmarkError, match=f"after {delivered} chunk"):
                await asyncio.wait_for(
                    run_session(
                        url,
                        "model",
                        _workload(num_chunks=2),
                        first_chunk_timeout=0.25,
                        chunk_timeout=0.25,
                        ping_interval=0.03,
                        collect_media=False,
                        print_chunks=False,
                    ),
                    timeout=2,
                )
        assert "session.ping" in seen

    _run(scenario())


def test_terminal_chunk_is_only_excluded_from_steady_metrics() -> None:
    records = _records([1.0] + [0.1] * 5 + [1.2, 0.8, 0.1])
    metrics = compute_metrics(records, fps=12, warmup_chunks=6)
    assert metrics["steady_chunks"] == 2
    assert metrics["interval_steady"]["mean_ms"] == pytest.approx(1000)
    assert metrics["steady_video_rtf"] == pytest.approx(1)
    assert metrics["slo_attainment"] == pytest.approx(0.5)
    assert metrics["interval_all"]["count"] == 8
    assert metrics["total_frames"] == 105
    assert metrics["wall_seconds"] == pytest.approx(records[-1].arrival_s)
    assert metrics["playback"]["total_stall_ms"] == pytest.approx(
        simulate_playback(records, fps=12).total_stall_s * 1000
    )


def test_terminal_chunk_alone_does_not_establish_steady_state() -> None:
    metrics = compute_metrics(_records([1.0] * 7), fps=12, warmup_chunks=6)
    assert not metrics["steady_state_reached"]
    assert "steady_video_rtf" not in metrics


def test_aggregate_preserves_custom_deadline_and_weights_intervals() -> None:
    fast = compute_metrics(_records([1.0, 0.5, 0.1]), fps=12, warmup_chunks=0, slo_ms=700)
    slow = compute_metrics(_records([1.0, 0.9, 0.9, 0.9, 0.1]), fps=12, warmup_chunks=0, slo_ms=700)
    aggregate = aggregate_metrics([fast, slow], fps=12)
    assert aggregate["chunk_deadline_ms"] == 700
    assert aggregate["steady_interval_ms_mean"] == pytest.approx(800)
    slow["chunk_deadline_ms"] = 800
    with pytest.raises(ValueError, match="different chunk deadlines"):
        aggregate_metrics([fast, slow], fps=12)


@pytest.mark.parametrize(
    "flags, expected_shift, expected_negative",
    [
        ([], 7.0, "file negative"),
        (["--flow-shift", "5", "--negative-prompt", "CLI negative"], 5.0, "CLI negative"),
        (["--negative-prompt", ""], 7.0, ""),
    ],
)
def test_cli_workload_generation_overrides(tmp_path, flags, expected_shift, expected_negative) -> None:
    path = tmp_path / "workload.json"
    path.write_text(
        json.dumps(
            {
                "image": _IMAGE,
                "num_chunks": 3,
                "flow_shift": 7.0,
                "negative_prompt": "file negative",
            }
        )
    )
    workload = build_workload(parse_args(["--workload", str(path), *flags]))
    assert workload.flow_shift == expected_shift
    assert workload.negative_prompt == expected_negative


def test_builtin_workload_keeps_default_flow_shift() -> None:
    assert build_workload(parse_args(["--image", _IMAGE])).flow_shift == 5.0


@pytest.fixture
def benchmark_git_checkout(tmp_path) -> tuple[Path, str]:
    root = tmp_path / "benchmark-source"
    empty_gitconfig = tmp_path / "empty.gitconfig"
    empty_gitconfig.write_text("", encoding="utf-8")
    environment = {
        "PATH": os.environ["PATH"],
        "HOME": str(tmp_path),
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": str(empty_gitconfig),
        "GIT_AUTHOR_NAME": "Benchmark fixture",
        "GIT_AUTHOR_EMAIL": "benchmark@example.invalid",
        "GIT_COMMITTER_NAME": "Benchmark fixture",
        "GIT_COMMITTER_EMAIL": "benchmark@example.invalid",
        "GIT_AUTHOR_DATE": "2000-01-01T00:00:00+00:00",
        "GIT_COMMITTER_DATE": "2000-01-01T00:00:00+00:00",
    }
    subprocess.run(["git", "init", "--quiet", "--initial-branch=main", str(root)], env=environment, check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "-c",
            "core.hooksPath=" + os.devnull,
            "-c",
            "commit.gpgsign=false",
            "commit",
            "--quiet",
            "--allow-empty",
            "-m",
            "Benchmark source fixture",
        ],
        env=environment,
        check=True,
    )
    revision = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], env=environment, text=True
    ).strip()
    return root, revision


def test_source_benchmark_records_its_own_git_revision(benchmark_git_checkout, tmp_path, monkeypatch) -> None:
    from vllm_omni.benchmarks.realtime_video import client as realtime

    root, revision = benchmark_git_checkout
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(realtime, "REPO_ROOT", root)
    assert realtime.git_revision() == revision


def test_finalize_omits_diagnostics_when_no_perf_events_present() -> None:
    from vllm_omni.benchmarks.realtime_video.client import SessionResult
    from vllm_omni.benchmarks.realtime_video.serving import (
        RealtimeVideoOptions,
        RealtimeVideoRequestOutput,
        RealtimeVideoSampleRequest,
        finalize_realtime_video,
    )

    workload = _workload(num_chunks=8, fps=16)
    options = RealtimeVideoOptions(warmup_chunks=6)
    records = _records([1.0] + [0.5] * 7)
    events = [
        {"type": "video.chunk_metadata", "kind": "media", "generation_chunk_index": i, "num_frames": r.num_frames}
        for i, r in enumerate(records)
    ]
    done_event = {"type": "session.done", "chunks": 8, "stopped": False}
    session_result = SessionResult(
        request_id="req-disabled",
        records=records,
        media=b"",
        ttfc_s=1.0,
        video_start_s=0.05,
        wall_s=4.5,
        done_event=done_event,
        events=[*events, done_event],
    )
    sample = RealtimeVideoSampleRequest(
        prompt="", prompt_len=0, expected_output_len=0, workload=workload, options=options
    )
    output = RealtimeVideoRequestOutput(success=True, latency=4.5, session_result=session_result)
    result = finalize_realtime_video(
        [sample],
        [output],
        [],
        duration=4.5,
        endpoint="http://127.0.0.1:8000",
        model="lingbot-world",
        selected_percentile_metrics=["video_ttfc", "video_steady_interval", "video_rtf", "video_fps", "e2el"],
        selected_percentiles=[50.0, 95.0],
    )
    doc = result["realtime_video"]
    assert doc["passed"] is True
    assert "diagnostics" not in doc
    assert "diagnostics" not in doc["sessions"][0]


def test_finalize_summarizes_perf_diagnostics_for_all_and_steady_chunks() -> None:
    from vllm_omni.benchmarks.realtime_video.client import SessionResult
    from vllm_omni.benchmarks.realtime_video.serving import (
        RealtimeVideoOptions,
        RealtimeVideoRequestOutput,
        RealtimeVideoSampleRequest,
        finalize_realtime_video,
    )

    workload = _workload(num_chunks=9, fps=16)
    options = RealtimeVideoOptions(warmup_chunks=6)
    records = _records([1.0] + [0.5] * 8)
    # Chunk indices 0..8; warmup_chunks=6 -> steady chunks are 6 and 7 (excluding terminal chunk 8).
    events: list[dict[str, object]] = []
    for i, rec in enumerate(records):
        diffuse_ms = 100.0 if i < 6 else (300.0 + 10.0 * (i - 6))
        events.append(
            {
                "type": "video.chunk_metadata",
                "kind": "media",
                "generation_chunk_index": i,
                "num_frames": rec.num_frames,
                "perf": {
                    "schema_version": 1,
                    "generation_chunk_index": i,
                    "stage_durations_ms": {
                        "LingBot.diffuse": diffuse_ms,
                        "LingBot._streaming_decode_chunk": 20.0 + i,
                    },
                    "stage_durations_inclusive": True,
                    "encode_queue_ms": 1.0 + i,
                    "media_encode_ms": 10.0 + i,
                    "peak_memory_mb": 2000.0 + i * 10.0,
                    "memory_scope": "request_peak_reserved_mib",
                    "memory_rank": 0,
                },
            }
        )
    done_event = {
        "type": "session.done",
        "chunks": 9,
        "stopped": False,
        "perf": {
            "schema_version": 1,
            "chunks_sent": 9,
            "trailer_flush_ms": 4.25,
            "send_wait_ms": [{"transport_chunk_index": i, "send_wait_ms": 2.0 + i} for i in range(9)],
            "send_wait_ms_truncated": False,
            "send_wait_ms_summary": {"count": 9, "mean": 6.0, "p50": 6.0, "p95": 9.6, "max": 10.0},
        },
    }
    session_result = SessionResult(
        request_id="req-enabled",
        records=records,
        media=b"",
        ttfc_s=1.0,
        video_start_s=0.05,
        wall_s=5.0,
        done_event=done_event,
        events=[*events, done_event],
    )
    sample = RealtimeVideoSampleRequest(
        prompt="", prompt_len=0, expected_output_len=0, workload=workload, options=options
    )
    output = RealtimeVideoRequestOutput(success=True, latency=5.0, session_result=session_result)
    result = finalize_realtime_video(
        [sample],
        [output],
        [],
        duration=5.0,
        endpoint="http://127.0.0.1:8000",
        model="lingbot-world",
        selected_percentile_metrics=["video_ttfc", "video_steady_interval", "video_rtf", "video_fps", "e2el"],
        selected_percentiles=[50.0, 95.0],
    )
    doc = result["realtime_video"]
    assert doc["passed"] is True
    session_diag = doc["sessions"][0]["diagnostics"]
    agg_diag = doc["diagnostics"]
    assert session_diag == agg_diag

    all_diffuse = agg_diag["stage_durations_ms"]["all"]["LingBot.diffuse"]
    steady_diffuse = agg_diag["stage_durations_ms"]["steady"]["LingBot.diffuse"]
    assert all_diffuse["count"] == 9
    # Steady chunks are indices 6 (300.0) and 7 (310.0); chunk 8 (320.0) is terminal and excluded.
    assert steady_diffuse["count"] == 2
    assert steady_diffuse["mean"] == pytest.approx(305.0)
    assert steady_diffuse["p50"] == pytest.approx(305.0)
    assert steady_diffuse["max"] == pytest.approx(310.0)
    assert agg_diag["encode_queue_ms"]["count"] == 9
    assert agg_diag["media_encode_ms"]["count"] == 9
    assert agg_diag["send_wait_ms"]["count"] == 9
    assert agg_diag["send_wait_ms"]["mean"] == pytest.approx(6.0)
    assert agg_diag["send_wait_ms_scope"] == "completed_sends"
    assert "cancelled_send_wait_ms" not in agg_diag
    assert agg_diag["trailer_flush_ms"]["mean"] == pytest.approx(4.25)
    assert agg_diag["max_peak_memory_mb"] == pytest.approx(2080.0)
    # Timed benchmark metrics remain intact.
    assert result["mean_video_ttfc_ms"] == pytest.approx(1000.0)
    assert result["mean_video_steady_interval_ms"] == pytest.approx(500.0)


def test_diagnostics_consumes_pending_samples_by_generation_index_and_on_done() -> None:
    """Zero-packet pending samples must keep their own generation_chunk_index and be consumed on session.done."""
    from vllm_omni.benchmarks.realtime_video.client import SessionResult
    from vllm_omni.benchmarks.realtime_video.serving import _build_session_diagnostics

    # warmup_chunks=6, num_chunks=9 -> steady chunks are 6 and 7; chunk 5 is warmup; chunk 8 is terminal.
    events = [
        {
            "type": "video.chunk_metadata",
            "kind": "media",
            "generation_chunk_index": 6,
            "perf": {
                "schema_version": 1,
                "generation_chunk_index": 6,
                "stage_durations_ms": {"LingBot.diffuse": 200.0},
                "encode_queue_ms": 1.0,
                "media_encode_ms": 10.0,
                "peak_memory_mb": 2000.0,
                "pending_samples": [
                    {
                        "generation_chunk_index": 5,
                        "stage_durations_ms": {"LingBot.diffuse": 500.0},
                        "encode_queue_ms": 0.5,
                        "media_encode_ms": 5.0,
                        "peak_memory_mb": 1900.0,
                    }
                ],
            },
        }
    ]
    done_event = {
        "type": "session.done",
        "chunks": 1,
        "stopped": False,
        "perf": {
            "schema_version": 1,
            "chunks_sent": 1,
            "trailer_flush_ms": 3.5,
            "send_wait_ms": [{"transport_chunk_index": 0, "send_wait_ms": 2.0}],
            "send_wait_ms_truncated": False,
            "send_wait_ms_summary": {"count": 1, "mean": 2.0, "p50": 2.0, "p95": 2.0, "max": 2.0},
            "pending_samples": [
                {
                    "generation_chunk_index": 7,
                    "stage_durations_ms": {"LingBot.diffuse": 220.0},
                    "encode_queue_ms": 1.5,
                    "media_encode_ms": 11.0,
                    "peak_memory_mb": 2100.0,
                },
                {
                    "generation_chunk_index": 8,
                    "stage_durations_ms": {"LingBot.diffuse": 900.0},
                    "encode_queue_ms": 2.0,
                    "media_encode_ms": 12.0,
                    "peak_memory_mb": 2200.0,
                },
            ],
        },
    }
    session_result = SessionResult(
        request_id="req-pending",
        records=[],
        media=b"",
        ttfc_s=1.0,
        video_start_s=0.05,
        wall_s=3.0,
        done_event=done_event,
        events=[*events, done_event],
    )
    diag = _build_session_diagnostics(session_result, warmup_chunks=6, num_chunks=9)
    assert diag is not None
    # All 4 samples (5, 6, 7, 8) appear in all.
    assert diag["stage_durations_ms"]["all"]["LingBot.diffuse"]["count"] == 4
    # Only steady indices 6 (200.0) and 7 (220.0) appear in steady; warmup 5 (500.0) and terminal 8 (900.0) are excluded.
    steady = diag["stage_durations_ms"]["steady"]["LingBot.diffuse"]
    assert steady["count"] == 2
    assert steady["mean"] == pytest.approx(210.0)
    assert steady["max"] == pytest.approx(220.0)
    assert diag["max_peak_memory_mb"] == pytest.approx(2200.0)


def test_diagnostics_pools_truncated_multi_session_send_waits_and_marks_partial() -> None:
    """Pooled diagnostics across truncated sessions must expose partial percentiles and exact totals."""
    from vllm_omni.benchmarks.realtime_video.client import SessionResult
    from vllm_omni.benchmarks.realtime_video.serving import (
        RealtimeVideoRequestOutput,
        _aggregate_session_diagnostics,
    )

    def _make_output(
        req_id: str,
        wire_vals: list[float],
        *,
        truncated: bool,
        summary: dict[str, object] | None,
        cancelled_ms: float | None = None,
    ):
        done_event = {
            "type": "session.done",
            "chunks": len(wire_vals),
            "stopped": False,
            "perf": {
                "schema_version": 1,
                "chunks_sent": summary["count"] if isinstance(summary, dict) else len(wire_vals),
                "trailer_flush_ms": 2.0,
                "send_wait_ms": [{"transport_chunk_index": i, "send_wait_ms": val} for i, val in enumerate(wire_vals)],
                "send_wait_ms_truncated": truncated,
                "send_wait_ms_summary": summary,
                **({"cancelled_send_wait_ms": cancelled_ms} if cancelled_ms is not None else {}),
            },
        }
        sr = SessionResult(
            request_id=req_id,
            records=[],
            media=b"",
            ttfc_s=1.0,
            video_start_s=0.05,
            wall_s=5.0,
            done_event=done_event,
            events=[done_event],
        )
        return RealtimeVideoRequestOutput(success=True, latency=5.0, session_result=sr)

    out0 = _make_output(
        "req-0",
        [1.0, 2.0, 3.0],
        truncated=True,
        summary={
            "count": 600,
            "mean": 300.5,
            "p50": 2.0,
            "p95": 2.9,
            "max": 600.0,
            "truncated": True,
            "partial_percentiles": True,
            "percentiles_sample_count": 3,
        },
    )
    out1 = _make_output(
        "req-1",
        [10.0, 20.0],
        truncated=False,
        summary={"count": 2, "mean": 15.0, "p50": 15.0, "p95": 19.5, "max": 20.0},
        cancelled_ms=2500.0,
    )
    out2 = _make_output(
        "req-2",
        [],
        truncated=False,
        summary={"count": 0, "mean": None, "p50": None, "p95": None, "max": None},
        cancelled_ms=1500.0,
    )

    pooled = _aggregate_session_diagnostics([out0, out1, out2], warmup_chunks=6, num_chunks=9)
    assert pooled is not None
    sw = pooled["send_wait_ms"]
    assert sw["count"] == 602
    assert sw["mean"] == pytest.approx((300.5 * 600 + 30.0) / 602, abs=1e-4)
    assert sw["max"] == pytest.approx(600.0)
    assert sw["truncated"] is True
    assert sw["partial_percentiles"] is True
    assert sw["percentiles_sample_count"] == 5
    assert pooled["send_wait_ms_scope"] == "completed_sends"
    assert pooled["cancelled_send_wait_ms"] == {"count": 2, "mean": 2000.0, "p50": 2000.0, "p95": 2450.0, "max": 2500.0}


def test_diagnostics_extracts_partial_perf_from_terminal_error_event() -> None:
    """Failed sessions with terminal error.perf retain send_wait and trailer_flush diagnostics."""
    from vllm_omni.benchmarks.realtime_video.client import SessionResult
    from vllm_omni.benchmarks.realtime_video.serving import _build_session_diagnostics

    error_event = {
        "type": "error",
        "message": "TimeoutError",
        "perf": {
            "schema_version": 1,
            "chunks_sent": 1,
            "trailer_flush_ms": 1.25,
            "send_wait_ms": [{"transport_chunk_index": 0, "send_wait_ms": 4.5}],
            "send_wait_ms_truncated": False,
            "send_wait_ms_summary": {"count": 1, "mean": 4.5, "p50": 4.5, "p95": 4.5, "max": 4.5},
            "cancelled_send_wait_ms": 2050.0,
        },
    }
    sr = SessionResult(
        request_id="req-err",
        records=[],
        media=b"",
        ttfc_s=1.0,
        video_start_s=0.05,
        wall_s=1.5,
        done_event={},
        events=[error_event],
    )
    diag = _build_session_diagnostics(sr, warmup_chunks=6, num_chunks=9)
    assert diag is not None
    assert diag["send_wait_ms"]["count"] == 1
    assert diag["send_wait_ms"]["mean"] == pytest.approx(4.5)
    assert diag["send_wait_ms_scope"] == "completed_sends"
    assert diag["cancelled_send_wait_ms"] == {"count": 1, "mean": 2050.0, "p50": 2050.0, "p95": 2050.0, "max": 2050.0}
    assert diag["trailer_flush_ms"]["mean"] == pytest.approx(1.25)
