# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""CPU coverage for Full-Duplex-Bench discovery and native replay."""

import json
import time
import wave
from pathlib import Path

import pytest

from vllm_omni.benchmarks.duplex import full_duplex_bench_serving as adapter
from vllm_omni.benchmarks.duplex import omni_duplex_eval_runner as runner
from vllm_omni.benchmarks.duplex.full_duplex_bench_dataset import discover_full_duplex_bench
from vllm_omni.benchmarks.patch import patch
from vllm_omni.entrypoints.cli.benchmark.cli_args import preprocess_serve_args
from vllm_omni.entrypoints.cli.benchmark.serve import OmniBenchmarkServingSubcommand
from vllm_omni.utils.tracking_parser import TrackingArgumentParser

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.benchmark]


def _wav(path: Path, *, seconds: float = 0.02) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(16_000)
        output.writeframes(b"\0\0" * round(16_000 * seconds))


def _v15_sample(root: Path, subset: str, name: str, *, valid_metadata: bool = True) -> None:
    sample = root / "v1.5" / subset / name
    _wav(sample / "input.wav")
    _wav(sample / "clean_input.wav")
    timestamps = [0.001, 0.01] if valid_metadata else [0.02, 0.01]
    (sample / "metadata.json").write_text(json.dumps({"timestamps": timestamps}), encoding="utf-8")


def _v10_sample(root: Path, subset: str, name: str) -> None:
    sample = root / "v1.0" / subset / name
    _wav(sample / "input.wav")
    if subset == "synthetic_pause_handling":
        (sample / "pause.json").write_text(json.dumps([{"timestamp": [0.001, 0.002]}]), encoding="utf-8")


def _args(tmp_path: Path, *extra: str):
    parser = TrackingArgumentParser()
    OmniBenchmarkServingSubcommand.add_cli_args(parser)
    return parser.parse_args(
        [
            "--model",
            "mock",
            "--backend",
            "openai-realtime-duplex",
            "--dataset-name",
            "full-duplex-bench",
            "--dataset-path",
            str(tmp_path / "dataset"),
            "--endpoint",
            "/v1/realtime",
            "--result-dir",
            str(tmp_path / "responses"),
            "--disable-shuffle",
            *extra,
        ]
    )


def test_v15_discovery_uses_natural_order_and_exact_ids(tmp_path: Path):
    for name in ("10", "2", "1"):
        _v15_sample(tmp_path, "user_interruption", name)
    samples = discover_full_duplex_bench(
        tmp_path,
        version="1.5",
        subsets=("user_interruption",),
        max_per_subset=2,
    )
    assert [sample.id for sample in samples] == ["user_interruption/1", "user_interruption/2"]
    assert [[audio.variant for audio in sample.inputs] for sample in samples] == [
        ["input", "clean_input"],
        ["input", "clean_input"],
    ]

    selected = discover_full_duplex_bench(
        tmp_path,
        version="1.5",
        subsets=("user_interruption",),
        sample_ids=("user_interruption/10",),
    )
    assert [sample.id for sample in selected] == ["user_interruption/10"]


def test_v10_discovery_accepts_parent_or_version_root(tmp_path: Path):
    _v10_sample(tmp_path, "synthetic_pause_handling", "1")
    parent = discover_full_duplex_bench(
        tmp_path,
        version="1.0",
        subsets=("synthetic_pause_handling",),
    )
    direct = discover_full_duplex_bench(
        tmp_path / "v1.0",
        version="1.0",
        subsets=("synthetic_pause_handling",),
    )
    assert parent == direct
    assert parent[0].inputs[0].variant == "input"


def test_v10_serving_replays_one_session_per_sample(tmp_path: Path):
    _v10_sample(tmp_path / "dataset", "synthetic_pause_handling", "1")
    args = _args(
        tmp_path,
        "--fdb-version",
        "1.0",
        "--fdb-subsets",
        "synthetic_pause_handling",
        "--num-prompts",
        "1",
    )
    preprocess_serve_args(args)
    requests = patch.get_samples(args, None)
    assert len(requests) == args.num_prompts == 1
    assert requests[0].source_id == "synthetic_pause_handling/1"
    assert requests[0].variant == "input"


def test_discovery_rejects_invalid_v15_metadata(tmp_path: Path):
    _v15_sample(tmp_path, "background_speech", "1", valid_metadata=False)
    with pytest.raises(ValueError, match=r"invalid Full-Duplex-Bench v1\.5 sample background_speech/1"):
        discover_full_duplex_bench(tmp_path, version="1.5", subsets=("background_speech",))


def test_v15_serving_selection_preserves_complete_pairs(tmp_path: Path):
    for name in ("1", "2", "3"):
        _v15_sample(tmp_path / "dataset", "user_interruption", name)
    args = _args(
        tmp_path,
        "--fdb-version",
        "1.5",
        "--fdb-subsets",
        "user_interruption",
        "--num-prompts",
        "4",
    )
    preprocess_serve_args(args)
    requests = patch.get_samples(args, None)
    assert len(requests) == args.num_prompts == 4
    assert [(request.source_id, request.variant) for request in requests] == [
        ("user_interruption/1", "input"),
        ("user_interruption/1", "clean_input"),
        ("user_interruption/2", "input"),
        ("user_interruption/2", "clean_input"),
    ]
    assert len({request.request_id for request in requests}) == 4
    assert requests[0].response_root.parent == tmp_path / "responses"
    assert args.max_concurrency == 1


@pytest.mark.parametrize("count", ["1", "3"])
def test_v15_rejects_odd_num_prompts(tmp_path: Path, count: str):
    args = _args(tmp_path, "--num-prompts", count)
    with pytest.raises(ValueError, match="must be even"):
        preprocess_serve_args(args)


def test_prepared_audio_has_no_video_frames(tmp_path: Path):
    _v15_sample(tmp_path / "dataset", "user_backchannel", "1")
    args = _args(tmp_path, "--fdb-subsets", "user_backchannel")
    preprocess_serve_args(args)
    request = patch.get_samples(args, None)[0]
    prepared = adapter.prepare_full_duplex_bench_sample(request)
    assert prepared.frames == ()
    assert not prepared.capture_playout
    assert prepared.duration == pytest.approx(0.02)
    assert len(prepared.pcm) == 640


@pytest.mark.asyncio
async def test_native_replay_maps_metrics_and_publishes_artifacts(tmp_path: Path, monkeypatch):
    _v15_sample(tmp_path / "dataset", "talking_to_other", "1")
    args = _args(tmp_path, "--fdb-subsets", "talking_to_other")
    preprocess_serve_args(args)
    sample = patch.get_samples(args, None)[0]
    request = patch.MixRequestFuncInput(
        model="mock",
        model_name="served-model",
        prompt="",
        api_url="http://127.0.0.1:8000/v1/realtime",
        prompt_len=0,
        output_len=0,
        request_id=sample.request_id,
    )
    adapter.attach_full_duplex_bench(sample, request)

    async def generate_sample(dataset_sample, *, prepared, defer_artifacts, **_kwargs):
        assert defer_artifacts is True
        assert prepared.frames == ()
        return runner.GenerateSampleResult(
            output=sample.response_root / dataset_sample.split / f"{dataset_sample.id}.json",
            request_metrics=[{"stage0_tokens": {"output_token_count": 2, "itls_ms": [10.0]}}],
            session_metrics={"ttft_ms": {"mean": 125.0}, "ttfp_ms": {"mean": 250.0}, "rtf": {"mean": 0.5}},
            timed_sentences=[{"sentence": "Hello", "start": 0.1, "end": 0.2}],
            metadata={"response_done": True},
            output_tokens=2,
            audio_bytes=48_000,
        )

    monkeypatch.setattr(runner, "generate_sample", generate_sample)
    # The readiness probe and warmups reuse sample 0 without a measured request ID.
    request.request_id = None
    for _ in range(2):
        probe = await patch._async_request_duplex_eval(request, pbar=None)
        assert probe.success
        assert getattr(probe, "duplex_eval_result", None) is None
    assert not list(sample.response_root.iterdir())

    request.request_id = sample.request_id
    output = await patch._async_request_duplex_eval(request, pbar=None)
    assert output.success
    assert output.ttft == pytest.approx(0.125)
    assert output.audio_ttfp == pytest.approx(0.25)
    assert output.audio_rtf == pytest.approx(0.5)
    result = output.duplex_eval_result
    assert result.metadata["dataset"] == "full-duplex-bench"
    assert result.metadata["source_id"] == "talking_to_other/1"
    assert result.metadata["variant"] == "input"

    assert not result.output.exists()
    summary = adapter.finalize_full_duplex_bench([sample], [output])
    assert summary is not None
    assert summary["published"] == summary["sessions"] == 1
    assert summary["failed_without_result"] == 0
    assert result.output.is_file()
    assert (sample.response_root / "duplex_metrics.json").is_file()


def test_failed_session_without_result_is_counted(tmp_path: Path):
    _v15_sample(tmp_path / "dataset", "user_interruption", "1")
    args = _args(tmp_path, "--fdb-subsets", "user_interruption")
    preprocess_serve_args(args)
    samples = patch.get_samples(args, None)
    outputs = [patch.MixRequestFuncOutput(success=False, error="connection failed") for _ in samples]
    summary = adapter.finalize_full_duplex_bench(samples, outputs)
    assert summary is not None
    assert summary["failed_without_result"] == summary["sessions"] == 2
    assert summary["published"] == summary["failed_diagnostics"] == 0
    assert not summary["artifact_errors"]


@pytest.mark.parametrize(
    ("version", "subset", "expected_sessions"),
    [
        ("1.5", "user_interruption", 6),
        ("1.0", "synthetic_pause_handling", 3),
    ],
)
def test_explicit_sample_ids_without_num_prompts_are_not_truncated(
    tmp_path: Path, version: str, subset: str, expected_sessions: int
):
    for name in ("1", "2", "3"):
        if version == "1.5":
            _v15_sample(tmp_path / "dataset", subset, name)
        else:
            _v10_sample(tmp_path / "dataset", subset, name)
    ids = [f"{subset}/{name}" for name in ("1", "2", "3")]
    args = _args(tmp_path, "--fdb-version", version, "--fdb-sample-ids", *ids)
    preprocess_serve_args(args)
    assert args.num_prompts == 0
    requests = patch.get_samples(args, None)
    assert len(requests) == args.num_prompts == expected_sessions
    assert sorted({request.source_id for request in requests}) == ids


@pytest.mark.parametrize("has_result", [True, False])
def test_failed_input_clock_units_and_rtf_coverage_survive_export(tmp_path: Path, has_result: bool):
    from vllm_omni.benchmarks.duplex_session_metrics import failed_unit_metrics

    _v15_sample(tmp_path / "dataset", "user_interruption", "1")
    args = _args(tmp_path, "--fdb-subsets", "user_interruption")
    preprocess_serve_args(args)
    samples = patch.get_samples(args, None)

    good_metrics = {
        "units_expected": 4,
        "units_missed": 0,
        "unit_lags_s": [0.25] * 4,
        "real_time_factor_coverage": {
            "replies": 1,
            "zero_pcm": 0,
            "one_packet": 0,
            "measured": 1,
            "excluded_failed_session": 0,
            "interrupted": 0,
            "unfinished": 0,
        },
    }
    good = patch.MixRequestFuncOutput(success=True, duplex_session_metrics=good_metrics)
    good.duplex_eval_result = runner.GenerateSampleResult(
        output=samples[0].response_root / samples[0].sample.split / f"{samples[0].sample.id}.json",
        request_metrics=[{"stage0_tokens": {"output_token_count": 2, "itls_ms": [10.0]}}],
        session_metrics=good_metrics,
        timed_sentences=[{"sentence": "Hello", "start": 0.1, "end": 0.2}],
        metadata={"response_done": True},
        output_tokens=2,
        audio_bytes=48_000,
    )

    failed_metrics = {
        **failed_unit_metrics(4),
        "split": samples[1].sample.split,
        "sample_id": samples[1].sample.id,
        "real_time_factor_coverage": {
            "replies": 1,
            "zero_pcm": 0,
            "one_packet": 0,
            "measured": 0,
            "excluded_failed_session": 1,
            "interrupted": 0,
            "unfinished": 0,
        },
    }
    failed = patch.MixRequestFuncOutput(success=False, error="timeout", duplex_session_metrics=failed_metrics)
    if has_result:
        failed.duplex_eval_result = runner.GenerateSampleResult(
            output=samples[1].response_root / samples[1].sample.split / f"{samples[1].sample.id}.json",
            request_metrics=[],
            session_metrics=failed_metrics,
            timed_sentences=[],
            metadata={"response_done": False},
            error="timeout",
        )

    summary = adapter.finalize_full_duplex_bench(samples, [good, failed])
    assert summary is not None
    assert summary["published"] == 1
    assert summary["failed_diagnostics"] == int(has_result)
    assert summary["failed_without_result"] == int(not has_result)
    report = json.loads((samples[0].response_root / "duplex_metrics.json").read_text(encoding="utf-8"))
    assert report["sessions_failed"] == 1
    assert report["units_expected"] == 8
    assert report["unit_miss_rate"] == 0.5
    assert report["real_time_factor_coverage"]["sessions_attempted"] == 2
    assert report["real_time_factor_coverage"]["sessions_successful"] == 1
    assert report["real_time_factor_coverage"]["excluded_failed_session"] == int(has_result)


def test_fdb_export_v10(tmp_path):
    from vllm_omni.benchmarks.duplex.playout import Playout

    for key in ("1", "2", "3"):
        _v10_sample(tmp_path / "dataset", "synthetic_pause_handling", key)
    args = _args(tmp_path, "--fdb-version", "1.0", "--fdb-export-eval", "--num-prompts", "0")
    preprocess_serve_args(args)
    samples = patch.get_samples(args, None)
    assert adapter.prepare_full_duplex_bench_sample(samples[0]).capture_playout
    rows = []
    for sample, metadata in zip(
        samples, [{}, {"continuation_limit": True}, {"unfinished_response_ids": ["x"]}], strict=True
    ):
        output = patch.MixRequestFuncOutput(success=True)
        output.duplex_eval_result = runner.GenerateSampleResult(
            output=tmp_path / "unused", metadata=metadata, playout=Playout(0)
        )
        rows.append((sample, output))
    result = adapter._export_recordings(rows, [0, 1, 2])
    assert result["selected_samples"] == 3 and result["exported_samples"] == 1
    folder = Path(result["root"]) / "synthetic_pause_handling/1"
    assert folder.parent.parent.name == "fdb-v1.0"
    assert {path.name for path in folder.iterdir()} == {"input.wav", "output.wav", "pause.json"}
    with wave.open(str(folder / "output.wav")) as wav:
        assert wav.getnframes() == 480


@pytest.mark.asyncio
@pytest.mark.parametrize("supports_ack", [True, False])
async def test_fdb_quality_replay_to_report(tmp_path, monkeypatch, supports_ack):
    import pybase64 as base64
    import websockets

    from vllm_omni.benchmarks.duplex import full_duplex_bench_eval as scoring

    _v15_sample(tmp_path / "dataset", "user_interruption", "1")
    _v15_sample(tmp_path / "dataset", "user_interruption", "2")
    if supports_ack:
        for filename in ("input.wav", "clean_input.wav"):
            _wav(tmp_path / "dataset/v1.5/user_interruption/1" / filename, seconds=0.65)
    args = _args(tmp_path, "--fdb-export-eval", "--num-prompts", "0")
    preprocess_serve_args(args)
    samples = patch.get_samples(args, None)
    monkeypatch.setattr(runner, "_COMPLETION_SETTLE_S", 0.05)
    appends = []
    acks: list[tuple[int, int, float]] = []
    burst = b"\x22\x00" * 72000

    async def handler(socket):
        burst_sent = None
        committed = False
        responded = False
        async for raw in socket:
            event = json.loads(raw)
            if event["type"] == "session.update":
                session = {"capabilities": {"supports_playback_ack": supports_ack}}
                await socket.send(json.dumps({"type": "session.created", "session": session}))
            elif event["type"] == "playback.ack" and event["response_id"] == "burst":
                assert burst_sent is not None
                elapsed_ms = (time.monotonic() - burst_sent) * 1000
                acks.append((event["played_ms"], event["committed_ms"], elapsed_ms))
                if event["committed_ms"] < 3000:
                    await socket.send(json.dumps({"type": "output_audio_buffer.cleared", "response_id": "burst"}))
            elif event["type"] == "input_audio_buffer.commit":
                committed = True
            elif event["type"] == "input_audio_buffer.append":
                if not committed:
                    appends.append(event["duration_ms"])
                    if supports_ack and burst_sent is None:
                        burst_sent = time.monotonic()
                        for packet in [
                            {"type": "response.created", "response": {"id": "burst"}},
                            {
                                "type": "response.output_audio.delta",
                                "response_id": "burst",
                                "sample_rate_hz": 24000,
                                "delta": base64.b64encode(burst).decode(),
                            },
                            {"type": "response.done", "response": {"id": "burst", "status": "completed"}},
                        ]:
                            await socket.send(json.dumps(packet))
                elif not responded:
                    responded = True
                    for reply in [
                        {"type": "input_audio_buffer.committed"},
                        {"type": "response.created", "response": {"id": "r"}},
                        {
                            "type": "response.output_audio.delta",
                            "response_id": "r",
                            "sample_rate_hz": 24000,
                            "delta": base64.b64encode(b"\x11\x00" * 240).decode(),
                        },
                        {"type": "response.done", "response": {"id": "r", "status": "completed"}},
                    ]:
                        await socket.send(json.dumps(reply))
            elif event["type"] == "session.close":
                await socket.send(json.dumps({"type": "session.closed"}))
                return

    outputs = []
    async with websockets.serve(handler, "127.0.0.1", 0) as server:
        url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/v1/realtime"
        for sample in samples[:2]:
            request = patch.MixRequestFuncInput(
                model="mock",
                model_name="mock",
                prompt="",
                api_url=url,
                prompt_len=0,
                output_len=0,
                request_id=sample.request_id,
            )
            adapter.attach_full_duplex_bench(sample, request)
            output = await patch._async_request_duplex_eval(request, pbar=None)
            assert output.success, output.error
            outputs.append(output)
    assert appends and max(appends) <= 20
    assert len(acks) == (2 if supports_ack else 0)
    for played_ms, committed_ms, elapsed_ms in acks:
        assert 0 <= played_ms == committed_ms <= elapsed_ms + 1
        assert committed_ms < 3000
    outputs.extend([patch.MixRequestFuncOutput(success=False, error="timeout") for _ in samples[2:]])
    root = samples[0].response_root / "fdb-v1.5"
    assert not root.exists()
    summary = adapter.finalize_full_duplex_bench(samples, outputs)
    assert summary["evaluation"]["excluded_ids"] == ["user_interruption/2"]
    assert not (root / "user_interruption/2").exists()
    for name in ("output", "clean_output"):
        with wave.open(str(root / "user_interruption/1" / f"{name}.wav"), "rb") as wav:
            assert wav.getframerate() == 24000
            audio = wav.readframes(wav.getnframes())
            assert audio.endswith(b"\x11\x00" * 240)
            if supports_ack:
                assert b"\x22\x00" in audio and burst not in audio
    report = scoring.evaluate(root, lambda path: [])
    assert report["coverage"]["exported_pairs"] == 1
    assert report["subsets"]["user_interruption"]["not_speaking_at_onset"] == 1
    assert report["samples"][0]["stop_ms"] is None
    (root / "user_interruption/1/clean_output.wav").unlink()
    with pytest.raises(ValueError, match="clean_output.wav"):
        scoring.evaluate(root, lambda _: [], asr=lambda _: pytest.fail("ASR ran on a broken pair"))
