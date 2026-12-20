# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""SGLang realtime-video protocol: wire mapping, validation and metric parity."""

import asyncio
import copy
import json
from pathlib import Path

import msgspec.msgpack
import pytest
from websockets.asyncio.server import serve

from vllm_omni.benchmarks.realtime_video.client import BenchmarkError, SessionResult
from vllm_omni.benchmarks.realtime_video.serving import (
    RealtimeVideoOptions,
    RealtimeVideoRequestOutput,
    RealtimeVideoSampleRequest,
    build_serve_args,
    endpoint_url,
    finalize_realtime_video,
    get_realtime_video_samples,
)
from vllm_omni.benchmarks.realtime_video.sglang_client import (
    _ChunkAssembler,
    flatten_camera_script,
    run_sglang_session,
    sglang_init_payload,
    sglang_realtime_video_url,
)
from vllm_omni.benchmarks.realtime_video.workload import (
    ChunkRecord,
    PromptUpdate,
    default_workload,
    pixel_frames_in_chunk,
)
from vllm_omni.entrypoints.cli.benchmark.serve import OmniBenchmarkServingSubcommand

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.benchmark]

URL_IMAGE = "https://example.invalid/boardwalk.jpg"
SMALL = (32, 16)  # 12 frames = 18 KiB: inline frame_batch maps
LARGE = (128, 64)  # 12 frames = 288 KiB: header + separate payload


def _workload(num_chunks=3, width=SMALL[0], height=SMALL[1], image=URL_IMAGE, **kwargs):
    return default_workload(image_reference=image, num_chunks=num_chunks, width=width, height=height, **kwargs)


def test_init_maps_the_shared_workload_onto_sglang_fields():
    workload = _workload(num_chunks=4, camera_pattern="orbit", width=832, height=480, negative_prompt="blur")
    extra = {"num_inference_steps": 4, "guidance_scale": 1.0, "quality": "high"}
    payload = sglang_init_payload(workload, "robbyant/lingbot", extra)
    assert payload["type"] == "init"
    assert payload["model"] == "robbyant/lingbot"
    assert payload["first_frame"] == URL_IMAGE
    assert payload["size"] == "832x480"
    assert (payload["fps"], payload["seed"], payload["max_chunks"]) == (16, 42, 4)
    assert payload["negative_prompt"] == "blur"
    # One action list per latent frame, three per chunk, in chunk order.
    actions = payload["condition_inputs"]["camera_actions"]
    assert actions == flatten_camera_script(workload.camera_script)
    assert len(actions) == 12 and actions[:3] == [["w"]] * 3 and actions[3:6] == [["a"]] * 3
    assert payload["realtime_output_format"] == "raw" and payload["realtime_output_pacing"] is False
    # Per-chunk condition length and flow shift belong to the server; never sent.
    assert "num_frames" not in payload and "flow_shift" not in payload
    assert {key: payload[key] for key in extra} == extra
    decoded = msgspec.msgpack.decode(msgspec.msgpack.encode(payload))
    assert decoded == payload


def test_init_sends_data_url_images_as_bytes():
    payload = sglang_init_payload(_workload(image="data:image/png;base64,eA=="), "m")
    assert payload["first_frame"] == b"x"


@pytest.mark.parametrize(
    "workload_kwargs,extra,message",
    [
        ({}, {"max_chunks": 99}, "redefine"),
        ({}, {"num_frames": 477}, "redefine"),
        ({"flow_shift": 3.0}, {}, "flow_shift"),
    ],
)
def test_init_rejects_settings_sglang_cannot_honor(workload_kwargs, extra, message):
    with pytest.raises(BenchmarkError, match=message):
        sglang_init_payload(_workload(**workload_kwargs), "m", extra)


def test_init_rejects_prompt_updates():
    workload = _workload()
    workload = type(workload)(
        prompt=workload.prompt,
        image_reference=workload.image_reference,
        camera_script=workload.camera_script,
        prompt_updates=(PromptUpdate(after_chunk=0, prompt="next"),),
    )
    with pytest.raises(BenchmarkError, match="prompt update"):
        sglang_init_payload(workload, "m")


def test_endpoint_urls_follow_the_protocol():
    assert sglang_realtime_video_url("http://h:30000") == "ws://h:30000/v1/realtime_video/generate"
    assert sglang_realtime_video_url("wss://h/v1/realtime_video/generate") == "wss://h/v1/realtime_video/generate"
    assert endpoint_url("http://h:1/v1/realtime/video", "sglang") == "ws://h:1/v1/realtime_video/generate"
    assert endpoint_url("http://h:1", "vllm-omni") == "ws://h:1/v1/realtime/video"
    with pytest.raises(ValueError):
        endpoint_url("http://h:1", "other")


def _header(chunk, batch, num_batches, frames, width=SMALL[0], height=SMALL[1], **overrides):
    header = {
        "type": "frame_batch_header",
        "request_id": f"r{chunk}",
        "chunk_index": chunk,
        "content_type": "application/x-raw-rgb",
        "num_frames": frames,
        "total_size": frames * width * height * 3,
        "frame_batch_index": batch,
        "num_frame_batches": num_batches,
        "is_final_frame_batch": batch == num_batches - 1,
        "format": "rgb24",
        "width": width,
        "height": height,
        "channels": 3,
        "bytes_per_frame": width * height * 3,
        "raw_size": frames * width * height * 3,
        "encoding": "raw",
    }
    header.update(overrides)
    return header


def test_assembler_closes_a_chunk_only_on_its_final_batch():
    assembler = _ChunkAssembler(_workload())
    frame = SMALL[0] * SMALL[1] * 3
    assert assembler.add(_header(0, 0, 1, 9), b"\0" * 9 * frame) == (0, 9 * frame, 9)
    assert assembler.add(_header(1, 0, 2, 8), b"\0" * 8 * frame) is None
    assert assembler.add(_header(1, 1, 2, 4), b"\0" * 4 * frame) == (1, 12 * frame, 12)
    assert assembler.request_id == "r0"


@pytest.mark.parametrize(
    "header,payload_frames,message",
    [
        (_header(1, 0, 1, 9), 9, "expected 0"),
        (_header(0, 1, 2, 9), 9, "batch 1; expected 0"),
        (_header(0, 0, 1, 9, content_type="image/webp"), 9, "raw RGB"),
        (_header(0, 0, 1, 9, width=64), 9, "geometry"),
        (_header(0, 0, 1, 9), 8, "payload bytes"),
        (_header(0, 0, 2, 9, is_final_frame_batch=True), 9, "is_final_frame_batch"),
    ],
)
def test_assembler_rejects_out_of_order_or_malformed_batches(header, payload_frames, message):
    with pytest.raises(BenchmarkError, match=message):
        _ChunkAssembler(_workload()).add(header, b"\0" * payload_frames * SMALL[0] * SMALL[1] * 3)


def _sglang_peer(*, intervals=None, mutate=None, close=(1000, "generation complete"), received=None):
    """A protocol peer that follows SGLang v1.0.0's realtime_video_api send order."""

    async def handler(websocket):
        init = msgspec.msgpack.decode(await websocket.recv())
        if received is not None:
            received.append(init)
        width, height = (int(value) for value in init["size"].split("x"))
        for chunk in range(init["max_chunks"]):
            if intervals is not None:
                await asyncio.sleep(intervals[chunk])
            frames = pixel_frames_in_chunk(chunk)
            payload = b"\x07" * (frames * width * height * 3)
            header = _header(chunk, 0, 1, frames, width=width, height=height)
            if mutate is not None:
                header = mutate(chunk, header)
            if len(payload) >= 64 * 1024:
                await websocket.send(msgspec.msgpack.encode(header))
                await websocket.send(payload)
            else:
                await websocket.send(msgspec.msgpack.encode({**header, "type": "frame_batch", "payload": payload}))
            await websocket.send(
                msgspec.msgpack.encode(
                    {"type": "chunk_stats", "chunk_index": chunk, "num_frames": frames, "chunk_total_ms": 1}
                )
            )
        if close is not None:
            await websocket.close(code=close[0], reason=close[1])

    return handler


async def _run(handler, workload, **kwargs):
    async with serve(handler, "127.0.0.1", 0, max_size=None) as server:
        port = server.sockets[0].getsockname()[1]
        return await run_sglang_session(
            f"ws://127.0.0.1:{port}/v1/realtime_video/generate",
            "m",
            workload,
            first_chunk_timeout=5,
            chunk_timeout=5,
            **kwargs,
        )


@pytest.mark.parametrize("geometry", [SMALL, LARGE])
def test_session_records_one_chunk_per_final_batch(geometry):
    received = []
    workload = _workload(num_chunks=4, width=geometry[0], height=geometry[1])
    result = asyncio.run(_run(_sglang_peer(received=received), workload, init_extra={"quality": "high"}))
    assert received[0]["quality"] == "high" and received[0]["max_chunks"] == 4
    assert [record.index for record in result.records] == [0, 1, 2, 3]
    assert [record.num_frames for record in result.records] == [9, 12, 12, 12]
    assert result.records[1].byte_length == 12 * geometry[0] * geometry[1] * 3
    assert result.ttfc_s == result.records[0].arrival_s
    assert result.wall_s >= result.records[-1].arrival_s
    assert result.done_event == {
        "type": "websocket.close",
        "code": 1000,
        "reason": "generation complete",
        "chunk_stats": 4,
    }
    assert sum(event["type"] == "chunk_stats" for event in result.events) == 4
    assert all("payload" not in event for event in result.events)


@pytest.mark.parametrize(
    "peer,message",
    [
        (_sglang_peer(close=(1011, "internal error")), "code=1011"),
        (_sglang_peer(mutate=lambda chunk, header: {**header, "chunk_index": 5} if chunk == 1 else header), "chunk 5"),
    ],
)
def test_session_failures_retain_partial_records(peer, message):
    retained = []
    with pytest.raises(BenchmarkError, match=message):
        asyncio.run(_run(peer, _workload(num_chunks=3), on_failure=lambda result, error: retained.append(result)))
    assert retained and retained[0].records and retained[0].records[0].index == 0


def test_session_error_message_fails_the_rollout():
    async def handler(websocket):
        await websocket.recv()
        await websocket.send(msgspec.msgpack.encode({"type": "error", "content": "invalid generate request"}))
        await asyncio.sleep(1)

    with pytest.raises(BenchmarkError, match="invalid generate request"):
        asyncio.run(_run(handler, _workload()))


def test_session_requires_chunk_stats_for_every_chunk():
    async def handler(websocket):
        init = msgspec.msgpack.decode(await websocket.recv())
        for chunk in range(init["max_chunks"]):
            frames = pixel_frames_in_chunk(chunk)
            header = _header(chunk, 0, 1, frames)
            payload = b"\0" * frames * SMALL[0] * SMALL[1] * 3
            await websocket.send(msgspec.msgpack.encode({**header, "type": "frame_batch", "payload": payload}))
        await websocket.close(code=1000, reason="generation complete")

    with pytest.raises(BenchmarkError, match="chunk_stats"):
        asyncio.run(_run(handler, _workload()))


def _output(records, wall_s, latency):
    result = SessionResult(
        request_id="r",
        records=copy.deepcopy(records),
        media=b"",
        ttfc_s=records[0].arrival_s,
        video_start_s=None,
        wall_s=wall_s,
        done_event={},
    )
    output = RealtimeVideoRequestOutput(start_time=0.0)
    output.success = True
    output.latency = latency
    output.session_result = result
    return output


def test_finalizer_metrics_are_identical_for_both_protocols_on_one_timeline():
    """The protocol only changes transport; every reported number comes from the same records."""
    workload = _workload(num_chunks=10)
    intervals = [2.0, 0.9, 1.1, 1.0, 1.2, 0.8, 1.05, 0.95, 1.3, 0.7]
    records, clock = [], 0.0
    for index, interval in enumerate(intervals):
        clock += interval
        records.append(ChunkRecord(index, clock, interval, 100, pixel_frames_in_chunk(index)))
    sessions = [(records, clock + 0.05, clock + 0.2), (records, clock + 0.01, clock + 0.1)]

    def finalize(protocol):
        options = RealtimeVideoOptions(warmup_chunks=6, target_fps=12.0, protocol=protocol)
        requests = [
            RealtimeVideoSampleRequest(
                prompt="", prompt_len=0, expected_output_len=0, workload=workload, options=options
            )
            for _ in sessions
        ]
        outputs = [_output(*session) for session in sessions]
        return finalize_realtime_video(
            requests,
            outputs,
            [],
            duration=2 * clock + 0.3,
            endpoint="http://127.0.0.1:8000",
            model="m",
            selected_percentile_metrics=["e2el", "video_ttfc", "video_fps", "video_rtf", "video_steady_interval"],
            selected_percentiles=[50.0, 95.0],
        )

    vllm, sglang = finalize("vllm-omni"), finalize("sglang")
    assert sglang["realtime_video"]["endpoint"] == "ws://127.0.0.1:8000/v1/realtime_video/generate"
    assert vllm["realtime_video"]["endpoint"] == "ws://127.0.0.1:8000/v1/realtime/video"
    scalar_keys = {key for key, value in vllm.items() if isinstance(value, (int, float))}
    assert {
        "mean_video_ttfc_ms",
        "median_video_ttfc_ms",
        "p95_video_steady_interval_ms",
        "mean_video_rtf",
        "mean_e2el_ms",
        "min_video_fps",
        "request_throughput",
    } <= scalar_keys
    assert {key: sglang[key] for key in scalar_keys} == {key: vllm[key] for key in scalar_keys}
    assert sglang["realtime_video"]["metrics"] == vllm["realtime_video"]["metrics"]
    assert sglang["realtime_video"]["passed"] and vllm["realtime_video"]["passed"]
    assert sglang["mean_video_ttfc_ms"] == pytest.approx(2000.0)
    # Steady population: chunks 6..8 (attention warmup and terminal chunk excluded).
    assert sglang["mean_video_steady_interval_ms"] == pytest.approx(1000 * (1.05 + 0.95 + 1.3) / 3)


def test_finalizer_rejects_sglang_chunks_with_unexpected_frame_counts():
    workload = _workload(num_chunks=3)
    records = [ChunkRecord(i, i + 1.0, 1.0, 10, 12) for i in range(3)]
    options = RealtimeVideoOptions(protocol="sglang")
    request = RealtimeVideoSampleRequest(
        prompt="", prompt_len=0, expected_output_len=0, workload=workload, options=options
    )
    result = finalize_realtime_video(
        [request],
        [_output(records, 3.0, 3.1)],
        [],
        duration=3.1,
        endpoint="http://h:1",
        model="m",
        selected_percentile_metrics=["e2el"],
        selected_percentiles=[50.0],
    )
    assert result["realtime_video"]["passed"] is False
    assert "frame coverage" in result["realtime_video"]["finalization_errors"][0]


def test_cli_selects_the_protocol_and_rejects_unsupported_combinations():
    args = build_serve_args(
        [
            "--realtime-video-image",
            URL_IMAGE,
            "--realtime-video-protocol",
            "sglang",
            "--realtime-video-sglang-init",
            '{"quality": "high"}',
        ]
    )
    (sample,) = get_realtime_video_samples(args)
    assert sample.options.protocol == "sglang"
    assert sample.options.sglang_init_extra == {"quality": "high"}
    with pytest.raises(ValueError, match="requires --realtime-video-protocol sglang"):
        build_serve_args(["--realtime-video-image", URL_IMAGE, "--realtime-video-sglang-init", "{}"])
    with pytest.raises(ValueError, match="save-video"):
        build_serve_args(
            ["--realtime-video-image", URL_IMAGE, "--realtime-video-protocol", "sglang"]
            + ["--realtime-video-save-video", "x.mp4"]
        )


def test_serve_entry_runs_sglang_warmup_and_measured_sessions_end_to_end(tmp_path: Path):
    """The shared bench lifecycle against a SGLang peer, with the vLLM-Omni record fields."""
    received = []

    async def scenario():
        peer = _sglang_peer(intervals=[0.02] * 10, received=received)
        async with serve(peer, "127.0.0.1", 0, max_size=None) as server:
            port = server.sockets[0].getsockname()[1]
            args = build_serve_args(
                [
                    "--base-url",
                    f"http://127.0.0.1:{port}",
                    "--model",
                    "test-video",
                    "--num-prompts",
                    "2",
                    "--num-warmups",
                    "1",
                    "--realtime-video-num-chunks",
                    "10",
                    "--realtime-video-warmup-num-chunks",
                    "8",
                    "--realtime-video-width",
                    str(LARGE[0]),
                    "--realtime-video-height",
                    str(LARGE[1]),
                    "--realtime-video-image",
                    "data:image/png;base64,eA==",
                    "--realtime-video-target-fps",
                    "12",
                    "--realtime-video-protocol",
                    "sglang",
                    "--realtime-video-sglang-init",
                    '{"num_inference_steps": 4, "quality": "high"}',
                    "--percentile-metrics",
                    "e2el,video_ttfc,video_fps,video_rtf,video_steady_interval",
                    "--metric-percentiles",
                    "50,95",
                    "--disable-tqdm",
                    "--save-result",
                    "--result-dir",
                    str(tmp_path),
                    "--result-filename",
                    "sglang.json",
                ]
            )
            await asyncio.to_thread(OmniBenchmarkServingSubcommand.cmd, args)

    asyncio.run(asyncio.wait_for(scenario(), timeout=60))
    saved = json.loads((tmp_path / "sglang.json").read_text())
    video = saved["realtime_video"]
    assert video["passed"], video["errors"]
    assert [init["max_chunks"] for init in received] == [8, 10, 10]
    assert all(init["first_frame"] == b"x" and init["num_inference_steps"] == 4 for init in received)
    assert video["config"]["protocol"] == "sglang"
    assert video["endpoint"].endswith("/v1/realtime_video/generate")
    assert len(video["warmups"]) == 1 and len(video["warmups"][0]["chunks"]) == 8
    assert all(len(session["chunks"]) == 10 for session in video["sessions"])
    for key in (
        "mean_video_ttfc_ms",
        "median_video_ttfc_ms",
        "p95_video_ttfc_ms",
        "mean_video_rtf",
        "mean_video_steady_interval_ms",
        "p95_video_steady_interval_ms",
        "mean_e2el_ms",
        "min_video_fps",
        "request_throughput",
    ):
        assert key in saved and saved[key] >= 0
    assert saved["dataset_name"] == "realtime-video"
