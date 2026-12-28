# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Long-run lifecycle contracts; scripted transport is not model qualification."""

import asyncio
import json
import os
import subprocess
from contextlib import nullcontext
from pathlib import Path

import httpx
import pytest
from websockets.exceptions import ConnectionClosedError

from tests.benchmarks.test_lingbot_world_realtime import _serve
from tests.e2e.online_serving import test_lingbot_world_v2_stepwise as lifecycle
from tests.helpers.runtime import OmniServer

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.mark.parametrize("abrupt", [False, True])
@pytest.mark.parametrize("followup", ["valid", "truncated", "reused_id", "reordered", "stopped", "error", "disconnect"])
def test_disconnect_probe_requires_complete_distinct_followup(tmp_path, monkeypatch, mocker, abrupt, followup):
    image = tmp_path / "image.jpg"
    image.write_bytes(b"scripted image")
    image_ref = "https://example.test/boardwalk.jpg" if followup == "valid" else str(image)
    monkeypatch.setattr(lifecycle, "_IMAGE_PATH_OVERRIDE", image_ref)
    closed = []
    starts = []

    async def script(ws, payload):
        starts.append(payload)
        connection = len(starts)
        if connection == 2 and followup == "disconnect":
            ws.transport.abort()
            return
        if connection == 2 and followup == "error":
            await ws.send(json.dumps({"type": "error", "message": "follow-up failed"}))
            return
        request_id = "first" if connection == 1 or followup == "reused_id" else "fresh"
        await ws.send(json.dumps({"type": "video.start", "request_id": request_id}))
        indices = [0] if connection == 1 or followup == "truncated" else [0, 1, 2]
        if connection == 2 and followup == "reordered":
            indices = [0, 2, 1]
        for index in indices:
            await ws.send(
                json.dumps(
                    {
                        "type": "video.chunk_metadata",
                        "kind": "media",
                        "request_id": request_id,
                        "generation_chunk_index": index,
                        "num_frames": 9 if index == 0 else 12,
                        "byte_length": 1,
                    }
                )
            )
            await ws.send(b"v")
        if connection == 1:
            await ws.wait_closed()
            closed.append(ws.close_code)
        else:
            await ws.send(
                json.dumps({"type": "session.done", "stopped": followup == "stopped", "chunks": len(indices)})
            )

    async def scenario():
        async with _serve(script) as url:
            port = int(url.split(":")[2].split("/")[0])
            server = mocker.Mock(spec=OmniServer, host="127.0.0.1", port=port, model="scripted")
            await asyncio.to_thread(
                lifecycle.test_lingbot_world_v2_stepwise_disconnect_releases_session, server, abrupt
            )

    expected_error = {
        "disconnect": ConnectionClosedError,
        "error": pytest.fail.Exception,
    }.get(followup, AssertionError)
    with nullcontext() if followup == "valid" else pytest.raises(expected_error):
        asyncio.run(asyncio.wait_for(scenario(), timeout=5))
    assert len(starts) == 2
    if followup == "valid":
        assert all(payload["image_reference"]["image_url"] == image_ref for payload in starts)
    assert starts[0]["streaming_pacing"] == {"max_lead_ms": lifecycle._PACED_MAX_LEAD_MS}
    assert closed == [1006 if abrupt else 1000]


@pytest.mark.parametrize("terminal", ["error", "session.done", "empty_body"])
def test_disconnect_probe_cannot_pass_without_receiving_media(tmp_path, monkeypatch, terminal):
    image = tmp_path / "image.jpg"
    image.write_bytes(b"scripted image")
    monkeypatch.setattr(lifecycle, "_IMAGE_PATH_OVERRIDE", str(image))

    async def script(ws, payload):
        if terminal == "empty_body":
            await ws.send(json.dumps({"type": "video.chunk_metadata", "kind": "media"}))
            await ws.send(b"")
        else:
            await ws.send(json.dumps({"type": terminal}))

    async def scenario():
        async with _serve(script) as url:
            await lifecycle._paced_disconnect_session(url, "scripted", abrupt=True)

    with pytest.raises(AssertionError):
        asyncio.run(asyncio.wait_for(scenario(), timeout=5))


@pytest.mark.parametrize("failure", [None, "stop", "close", "abort", "growth", "device"])
def test_stability_probe_retains_memory_and_failure_verdicts(tmp_path, mocker, failure):
    from tests.dfx.stability import lingbot_world as probes

    image = tmp_path / "image.jpg"
    image.write_bytes(b"fixture")
    original_image = lifecycle._IMAGE_PATH_OVERRIDE
    mocker.patch.object(probes.platform, "get_device_count", return_value=2)
    mocker.patch.object(probes.platform, "device", side_effect=lambda _: nullcontext())
    samples: list[tuple[int, int] | OSError] = [
        (900, 1000),
        (900, 1000),
        (850, 1000),
        (900, 1000),
        (850, 1000),
        (900, 1000),
        (750, 1000),
        (900, 1000),
        (750, 1000),
        (900, 1000),
        (800, 1000),
        (900, 1000),
    ]
    if failure == "growth":
        samples[6] = (749, 1000)
    if failure == "device":
        samples[2] = OSError("device lost")
    mocker.patch.object(probes.platform, "get_device_memory", side_effect=samples)
    mocker.patch.object(
        lifecycle,
        "test_lingbot_world_v2_stepwise_stop_during_paced_wait_releases_session",
        side_effect=AssertionError("stop failed") if failure == "stop" else None,
    )
    mocker.patch.object(
        lifecycle,
        "test_lingbot_world_v2_stepwise_disconnect_releases_session",
        side_effect=[
            AssertionError("close failed") if failure == "close" else None,
            AssertionError("abort failed") if failure == "abort" else None,
        ],
    )
    destination = tmp_path / "lifecycle.json"
    passed = failure in {None, "growth"}
    with nullcontext() if passed else pytest.raises((AssertionError, OSError)):
        probes.run_lifecycle_checks("localhost", 8000, "model", str(image), destination, memory_threshold=100)
    report = json.loads(destination.read_text())
    assert report["passed"] is passed
    assert report["device_memory_growth_threshold_bytes"] == 100
    stop = report["cases"]["stop_and_recover"]
    close = report["cases"]["close_and_recover"]
    abort = report["cases"]["transport_loss_and_recover"]
    rows = [verdict["status"] for verdict in (stop, close, abort)]
    assert stop["baseline_bytes"] == [100, 100]
    if passed:
        assert rows == ["passed"] * 3
        assert stop["growth_bytes"] == [50, 0]
        assert close["baseline_bytes"] == [150, 100]
        assert close["growth_bytes"] == [101 if failure == "growth" else 100, 0]
        assert close["growth_above_threshold"] is (failure == "growth")
        assert abort["baseline_bytes"] == [250, 100]
        assert abort["growth_bytes"] == [-50, 0]
        assert abort["growth_above_threshold"] is False
    else:
        index = rows.index("failed")
        assert rows[:index] == ["passed"] * index
        assert rows[index + 1 :] == ["not_run"] * (2 - index)
        assert report["error"]
    assert lifecycle._IMAGE_PATH_OVERRIDE == original_image


@pytest.mark.parametrize("threshold", [-1, True, 1.5])
def test_stability_probe_rejects_invalid_threshold_before_serving(tmp_path, threshold):
    from tests.dfx.stability.lingbot_world import run_lifecycle_checks

    with pytest.raises(ValueError, match="nonnegative integer"):
        run_lifecycle_checks(
            "localhost", 1, "model", str(tmp_path / "missing.jpg"), tmp_path / "report.json", memory_threshold=threshold
        )


@pytest.mark.parametrize(
    "failure",
    [
        None,
        "process",
        "missing",
        "malformed",
        "empty",
        "lifecycle",
        "pytest_fail",
        "connection_closed",
        "bad_event",
        "timeout",
        "interrupt",
    ],
)
@pytest.mark.parametrize("enabled", [False, True])
def test_shared_stability_batch_retains_raw_results_and_gates_recovery(tmp_path, mocker, monkeypatch, failure, enabled):
    from tests.dfx.stability import helpers
    from tests.dfx.stability import lingbot_world as probes

    image = tmp_path / "image.jpg"
    image.write_bytes(b"fixture")
    outputs = []
    monkeypatch.setenv("PYTHONPATH", "/inherited/compiler/modules")

    def run(command, **kwargs):
        assert kwargs["env"]["PYTHONPATH"] == os.pathsep.join((str(helpers.REPO_ROOT), "/inherited/compiler/modules"))
        assert "--lifecycle-checks" not in command
        assert "--lifecycle-memory-growth-threshold-bytes" not in command
        output = Path(command[command.index("--output-json") + 1])
        outputs.append(output)
        output.with_name("benchmark-serve-result.json").write_text('{"realtime_video": {"passed": false}}')
        if failure != "missing":
            output.write_text(
                "invalid JSON"
                if failure == "malformed"
                else json.dumps(
                    {
                        "sessions": [] if failure == "empty" else [{"request_id": "one"}],
                        "metrics": {"wall_seconds": 12.0},
                    }
                )
            )
        return subprocess.CompletedProcess(
            command, 1 if failure == "process" else 0, "partial stdout", "partial stderr"
        )

    mocker.patch.object(helpers.subprocess, "run", side_effect=run)

    def run_probes(*args, **kwargs):
        if failure == "lifecycle":
            raise AssertionError("recovery failed")
        if failure == "pytest_fail":
            pytest.fail("server returned an error event")
        if failure == "connection_closed":
            raise ConnectionClosedError(None, None)
        if failure == "bad_event":
            raise KeyError("request_id")
        if failure == "timeout":
            raise asyncio.TimeoutError("follow-up timed out")
        if failure == "interrupt":
            raise KeyboardInterrupt

    check = mocker.patch.object(probes, "run_lifecycle_checks", side_effect=run_probes)
    with pytest.raises(KeyboardInterrupt) if enabled and failure == "interrupt" else nullcontext():
        result = helpers._run_one_lingbot_world_batch(
            "localhost",
            8000,
            "model",
            {
                "image": str(image),
                "num_chunks": 40,
                **({"lifecycle_checks": True, "lifecycle_memory_growth_threshold_bytes": 100} if enabled else {}),
            },
            1,
            None,
            1,
            str(tmp_path / "results"),
            0,
        )
    if enabled and failure == "interrupt":
        return
    probe_errors = {
        "lifecycle": "AssertionError: recovery failed",
        "pytest_fail": "Failed: server returned an error event",
        "connection_closed": "ConnectionClosedError: no close frame received or sent",
        "bad_event": "KeyError: 'request_id'",
        "timeout": f"{asyncio.TimeoutError.__name__}: follow-up timed out",
    }
    bad = failure in {"process", "missing", "malformed", "empty"} or (enabled and failure in probe_errors)
    assert result["failed"] == int(bad)
    if enabled and failure in probe_errors:
        assert result["errors"] == [f"LingBot-World batch failed: {probe_errors[failure]}"]
    assert result["completed"] == (0 if bad else 1)
    assert check.call_count == int(enabled and failure not in {"process", "missing", "malformed", "empty"})
    assert len(outputs) == 1
    output = outputs[0]
    assert output.with_name("benchmark-serve-result.json").is_file()
    assert output.with_name("client.stdout.log").read_text() == "partial stdout"
    assert output.with_name("client.stderr.log").read_text() == "partial stderr"
    assert output.exists() is (failure != "missing")


def test_stability_loop_retains_latest_batches_per_outcome(tmp_path, mocker):
    from tests.dfx.stability import helpers

    mocker.patch.object(helpers, "_LINGBOT_BATCH_ARTIFACTS_PER_OUTCOME", 2)
    mocker.patch.object(helpers.time, "perf_counter", side_effect=range(14))
    unrelated = tmp_path / "lingbot-world-batch-existing"
    unrelated.mkdir()

    def run_batch(host, port, model, params, num_prompts, rate, concurrency, result_dir, index):
        artifact_dir = Path(result_dir) / f"lingbot-world-batch-{index}"
        artifact_dir.mkdir()
        (artifact_dir / "command.json").write_text("[]", encoding="utf-8")
        failed = index % 2
        return {
            "completed": 1 - failed,
            "failed": failed,
            "errors": ["probe failed"] if failed else [],
            "artifact_dir": artifact_dir,
        }

    result = helpers.run_stability_benchmark_loop(
        "localhost",
        8000,
        "model",
        12,
        {},
        request_rate=None,
        max_concurrency=1,
        result_dir=str(tmp_path),
        num_prompts_per_batch=1,
        run_one_batch=run_batch,
    )

    assert result == {"completed": 3, "failed": 3, "duration": 13, "errors": ["probe failed"] * 3}
    assert {path.name for path in tmp_path.iterdir()} == {
        unrelated.name,
        *(f"lingbot-world-batch-{index}" for index in range(2, 6)),
    }


@pytest.mark.parametrize("status_code", [200, 500])
def test_stability_loop_downloads_image_once_for_benchmark_and_recovery(tmp_path, mocker, status_code):
    from tests.dfx.stability import helpers
    from tests.dfx.stability import lingbot_world as probes

    image_url = "https://example.test/boardwalk.jpg"
    image_bytes = b"boardwalk fixture"
    response = httpx.Response(status_code, content=image_bytes, request=httpx.Request("GET", image_url))
    download = mocker.patch.object(helpers.httpx, "get", return_value=response)
    mocker.patch.object(helpers.time, "perf_counter", side_effect=range(6))
    benchmark_images = []

    def run(command, **kwargs):
        image = Path(command[command.index("--image") + 1])
        assert image.is_absolute()
        assert image.suffix == ".jpg"
        assert image.read_bytes() == image_bytes
        benchmark_images.append(str(image))
        output = Path(command[command.index("--output-json") + 1])
        output.write_text('{"sessions": [{"request_id": "one"}]}', encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, "", "")

    benchmark = mocker.patch.object(helpers.subprocess, "run", side_effect=run)
    recovery = mocker.patch.object(probes, "run_lifecycle_checks")
    params = {"dataset": "lingbot_world_realtime", "image": image_url, "lifecycle_checks": True}
    expected = pytest.raises(httpx.HTTPStatusError) if status_code == 500 else nullcontext()
    with expected:
        result = helpers.run_stability_benchmark_loop(
            "localhost",
            8000,
            "model",
            4,
            params,
            request_rate=None,
            max_concurrency=1,
            result_dir=str(tmp_path),
            num_prompts_per_batch=1,
            run_one_batch=helpers._run_one_lingbot_world_batch,
        )
        assert result["completed"] == 2
        assert result["failed"] == 0

    download.assert_called_once_with(image_url, timeout=60, follow_redirects=True)
    assert params["image"] == image_url
    if status_code == 500:
        benchmark.assert_not_called()
        recovery.assert_not_called()
        assert not list(tmp_path.iterdir())
    else:
        assert len(benchmark_images) == 2
        assert benchmark_images[0] == benchmark_images[1]
        assert [call.args[3] for call in recovery.call_args_list] == benchmark_images


def test_lifecycle_enabled_only_in_cuda_stability_profile():
    root = Path(__file__).resolve().parents[2]
    cases = json.loads((root / "tests/dfx/stability/tests/test_lingbot_world.json").read_text())
    for case in cases:
        hardware = case["mark"][0]["hardware_marks"]["res"]
        workload = case["benchmark_params"][0]
        if "cuda" in hardware:
            assert workload["lifecycle_checks"] is True
            assert workload["lifecycle_memory_growth_threshold_bytes"] == 256 * 2**20
        else:
            assert "lifecycle_checks" not in workload


def test_sm90_stability_case_matches_fast_clean_kv_rollout(monkeypatch):
    root = Path(__file__).resolve().parents[2]
    stability = json.loads((root / "tests/dfx/stability/tests/test_lingbot_world.json").read_text())
    nightly = json.loads((root / "tests/dfx/perf/tests/test_lingbot_world_realtime.json").read_text())
    case = next(
        case for case in stability if case["test_name"] == "test_lingbot_world_realtime_stability_cuda_sm90_sp2"
    )
    fast = next(case for case in nightly if case["test_name"] == "test_lingbot_world_realtime_cuda_usp2_fast_clean_kv")
    assert case["mark"][0] == fast["mark"][0]
    assert case["server_params"] == fast["server_params"]

    workload = case["benchmark_params"][0]
    reference = fast["benchmark_params"][0]
    for key in (
        "num_chunks",
        "width",
        "height",
        "fps",
        "target_fps",
        "seed",
        "camera_pattern",
        "prompt",
        "flow_shift",
        "warmup_chunks",
        "first_chunk_timeout",
        "chunk_timeout",
    ):
        assert workload[key] == reference[f"realtime_video_{key}"]
    assert "realtime_video_image" not in reference
    assert f"workload_image={workload['image']}" in reference["metadata"]
    assert workload["num_chunks"] == 40
    monkeypatch.setattr(lifecycle, "_IMAGE_PATH_OVERRIDE", workload["image"])
    payload = lifecycle._session_start(case["server_params"]["model"], lifecycle._first_frame())
    assert payload["image_reference"]["image_url"] == workload["image"]


@pytest.mark.parametrize("failed", [False, True])
def test_shared_batch_retains_actual_client_raw_trace(tmp_path, monkeypatch, failed):
    from tests.dfx.stability import helpers
    from vllm_omni.benchmarks.realtime_video.workload import pixel_frames_in_chunk

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")

    async def script(ws, payload):
        chunks = len(payload["extra_params"]["camera_action_script"])
        await ws.send(json.dumps({"type": "video.start", "request_id": "scripted", "format": "m4s"}))
        for index in range(chunks):
            await ws.send(
                json.dumps(
                    {
                        "type": "video.chunk_metadata",
                        "kind": "media",
                        "request_id": "scripted",
                        "generation_chunk_index": index,
                        "num_frames": pixel_frames_in_chunk(index),
                        "byte_length": 1,
                    }
                )
            )
            await ws.send(b"v")
        await ws.send(
            json.dumps(
                {"type": "error", "message": "retained failure"}
                if failed
                else {"type": "session.done", "stopped": False, "chunks": chunks}
            )
        )

    async def scenario():
        async with _serve(script) as url:
            port = int(url.split(":")[2].split("/")[0])
            return await asyncio.to_thread(
                helpers._run_one_lingbot_world_batch,
                "127.0.0.1",
                port,
                "scripted",
                {"num_chunks": 8, "image": "data:image/png;base64,eA=="},
                1,
                None,
                1,
                str(tmp_path),
                0,
            )

    result = asyncio.run(asyncio.wait_for(scenario(), timeout=90))
    assert result["failed"] == int(failed)
    directories = list(tmp_path.glob("lingbot-world-batch-*"))
    assert len(directories) == 1
    raw = json.loads((directories[0] / "benchmark-serve-result.json").read_text())
    assert raw["realtime_video"]["passed"] is not failed
    assert (directories[0] / "client.stdout.log").is_file()
    assert (directories[0] / "command.json").is_file()
    assert (directories[0] / "benchmark.json").is_file() is not failed
