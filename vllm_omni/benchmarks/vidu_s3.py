# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Serial offline Vidu S3 benchmark with an optional separate worker trace."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import io
import json
import os
import statistics
import time
from pathlib import Path

VARIANTS = ("avatar-mini", "editing-mini", "avatar-pro", "editing-pro")


def json_object(value: str) -> dict:
    try:
        result = json.loads(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    if not isinstance(result, dict) or "model_variant" in result:
        raise argparse.ArgumentTypeError("Expected a JSON object. Specify the model variant with --variant.")
    return result


def add_cli_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", required=True, help="Vidu S3 Hugging Face ID or local snapshot.")
    parser.add_argument("--revision", help="Hugging Face revision, or identifier to record for a local snapshot.")
    parser.add_argument("--code-revision", help="Source commit to record alongside the installed version.")
    parser.add_argument("--variant", required=True, choices=VARIANTS)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--image", type=Path, help="Avatar portrait.")
    parser.add_argument("--audio", type=Path, help="Avatar audio.")
    parser.add_argument("--video", type=Path, help="Editing source video.")
    parser.add_argument(
        "--reference", type=Path, action="append", default=[], help="One or two Editing reference images."
    )
    parser.add_argument("--frames", type=int, nargs="+", default=[121], help="Frame counts, warmed independently.")
    parser.add_argument("--resolution", default="512", help="Vidu S3 backbone resolution preset.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup", type=int, default=1, help="Warmup requests per shape (at least one).")
    parser.add_argument("--num-requests", type=int, default=5, help="Timed requests per shape.")
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--ulysses-degree", type=int, default=1)
    parser.add_argument("--attention-backend", help="Diffusion attention backend override.")
    parser.add_argument("--model-config", type=json_object, default={}, help="Additional Vidu model_config as JSON.")
    parser.add_argument("--profile", action="store_true", help="Run one extra Torch profiler request per shape.")
    parser.add_argument("--save-video", action="store_true", help="Save the first measured MP4 for each shape.")
    parser.add_argument("--output-dir", type=Path, required=True, help="New or empty result directory.")


def prepare_inputs(args: argparse.Namespace) -> tuple[str, dict, dict]:
    task = args.variant.split("-", 1)[0]
    sampling: dict[str, str | list[str]]
    if not args.prompt.strip():
        raise ValueError("--prompt must not be blank.")
    if task == "avatar":
        if not args.image or not args.audio or args.video or args.reference:
            raise ValueError("Avatar requires --image and --audio. Editing media options are only for Editing.")
        media = [args.image, args.audio]
        sampling = {"image_path": str(args.image.resolve()), "audio_path": str(args.audio.resolve())}
    else:
        if not args.video or not 1 <= len(args.reference) <= 2 or args.image or args.audio:
            raise ValueError("Editing requires --video and one or two --reference images.")
        media = [args.video, *args.reference]
        sampling = {
            "video_path": str(args.video.resolve()),
            "reference_image_paths": [str(path.resolve()) for path in args.reference],
        }

    controls = [args.warmup, args.num_requests, args.tensor_parallel_size, args.ulysses_degree, *args.frames]
    if min(controls) < 1 or len(args.frames) != len(set(args.frames)):
        raise ValueError("Counts and parallel degrees must be positive. Frame counts must be unique.")
    if task == "avatar" and any(not 25 <= f <= 1441 or (f - 1) % 12 for f in args.frames):
        raise ValueError("Avatar requires 25 to 1441 frames in increments of 12.")
    if task == "editing" and min(args.frames) < 2:
        raise ValueError("Editing requires at least two explicit frames.")
    if args.output_dir.exists() and (not args.output_dir.is_dir() or any(args.output_dir.iterdir())):
        raise ValueError("--output-dir must be a new or empty directory.")

    hashes = {}
    for path in media:
        if not path.is_file():
            raise ValueError(f"Input is not a regular file: {path}")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        hashes[str(path.resolve())] = digest.hexdigest()
    return task, {**sampling, "backbone_resolution": args.resolution}, hashes


def inspect_output(outputs, task: str, frames: int) -> tuple[bytes, dict]:
    import av

    if len(outputs) != 1 or len(outputs[0].images) != 1:
        raise RuntimeError("Expected one Vidu S3 output with one MP4.")
    data = outputs[0].images[0]
    if not isinstance(data, (bytes, bytearray)) or not data:
        raise RuntimeError("Vidu S3 returned an empty or non-MP4 output.")
    with av.open(io.BytesIO(data)) as container:
        video = next(iter(container.streams.video), None)
        if video is None or (task == "avatar" and not container.streams.audio):
            raise RuntimeError("Expected a video stream and an audio stream for Avatar.")
        decoded_frames = sum(1 for _ in container.decode(video))
        if decoded_frames != frames:
            raise RuntimeError(f"Expected {frames} decodable frames, got {decoded_frames}.")
        metadata = {
            "width": video.width,
            "height": video.height,
            "fps": float(video.average_rate) if video.average_rate else None,
            "frames": decoded_frames,
            "audio_sample_rate": container.streams.audio[0].rate if container.streams.audio else None,
        }
    return data, metadata


def summarize_trace(path: Path) -> dict:
    """Sum CPU-side annotated ranges in a single worker trace, in milliseconds."""
    with path.open(encoding="utf-8") as stream:
        events = json.load(stream)["traceEvents"]
    result: dict[str, dict] = {}
    for event in events:
        name = event.get("name", "")
        if event.get("ph") != "X" or event.get("cat") != "user_annotation" or not name.startswith("vidu_s3."):
            continue
        metric = result.setdefault(name, {"count": 0, "host_ms": 0.0})
        metric["count"] += 1
        metric["host_ms"] += event["dur"] / 1000
    return result


def run(args: argparse.Namespace) -> dict:
    task, media, hashes = prepare_inputs(args)

    import torch

    from vllm_omni.entrypoints.omni import Omni
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams
    from vllm_omni.platforms import current_omni_platform

    args.output_dir.mkdir(parents=True, exist_ok=True)
    trace_dir = (args.output_dir / "traces").resolve()
    kwargs = {
        "model": args.model,
        "task_type": task,
        "model_config": {**args.model_config, "model_variant": args.variant},
        "tensor_parallel_size": args.tensor_parallel_size,
        "ulysses_degree": args.ulysses_degree,
        "enforce_eager": True,
    }
    if args.revision and not Path(args.model).exists():
        kwargs["revision"] = args.revision
    if args.attention_backend and current_omni_platform.device_type == "npu":
        raise ValueError("Vidu S3 uses its native attention path on Ascend. --attention-backend is unavailable.")
    if args.attention_backend:
        kwargs["diffusion_attention_backend"] = args.attention_backend
    if args.profile and current_omni_platform.device_type != "cuda":
        raise ValueError("--profile requires a CUDA or ROCm worker with Torch Chrome trace support.")
    if args.profile:
        kwargs["profiler_config"] = {
            "profiler": "torch",
            "torch_profiler_dir": str(trace_dir),
            "torch_profiler_use_gzip": False,
            "torch_profiler_with_stack": False,
            "torch_profiler_dump_cuda_time_total": False,
        }
    package_versions = {name: importlib.metadata.version(name) for name in ("vllm", "vllm-omni")}
    report = {
        "schema_version": 1,
        "status": "running",
        "model_revision": args.revision,
        "code_revision": args.code_revision,
        "engine": kwargs,
        "workload": {
            "prompt": args.prompt,
            "input_sha256": hashes,
            "sampling": media,
            "seed": args.seed,
            "frames": args.frames,
            "warmup_per_shape": args.warmup,
            "requests_per_shape": args.num_requests,
            "concurrency": 1,
        },
        "environment": {
            **package_versions,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "hip": torch.version.hip,
            "visible_devices": os.environ.get(current_omni_platform.device_control_env_var),
        },
        "shapes": [],
    }
    start = time.perf_counter()
    omni = None
    try:
        omni = Omni(**kwargs)
        report["init_s"] = time.perf_counter() - start
        report["environment"]["device"] = current_omni_platform.get_device_name()

        def request(frames: int) -> tuple[dict, bytes]:
            sampling = OmniDiffusionSamplingParams(seed=args.seed, num_frames=frames, extra_args=media.copy())
            start = time.perf_counter()
            output = omni.generate(args.prompt, sampling, use_tqdm=False)
            latency = time.perf_counter() - start
            data, metadata = inspect_output(output, task, frames)
            return {
                "latency_s": latency,
                "peak_reserved_mib": output[0].peak_memory_mb or None,
                "mp4_bytes": len(data),
                **metadata,
            }, data

        for frames in args.frames:
            shape = {"requested_frames": frames, "warmup": [], "measured": []}
            report["shapes"].append(shape)
            for _ in range(args.warmup):
                sample, _ = request(frames)
                shape["warmup"].append(sample)
            for index in range(args.num_requests):
                sample, data = request(frames)
                shape["measured"].append(sample)
                if index == 0 and args.save_video:
                    name = f"frames-{frames}.mp4"
                    (args.output_dir / name).write_bytes(data)
                    shape["video"] = name
            times = [sample["latency_s"] for sample in shape["measured"]]
            shape["latency_s"] = {"p50": statistics.median(times), "min": min(times), "max": max(times)}
            print(f"{args.variant} {frames} frames: p50={statistics.median(times):.3f}s (n={len(times)})", flush=True)
            if args.profile:
                before = set(trace_dir.rglob("trace_rank*.json"))
                omni.start_profile(profile_prefix=f"vidu-s3-{frames}")
                try:
                    request(frames)
                finally:
                    omni.stop_profile()
                traces = sorted(set(trace_dir.rglob("trace_rank*.json")) - before)
                shape["profiles"] = {str(path.relative_to(trace_dir)): summarize_trace(path) for path in traces}
                expected_ranks = args.tensor_parallel_size * args.ulysses_degree
                annotated = {path.name for path in traces if shape["profiles"][str(path.relative_to(trace_dir))]}
                missing = {f"trace_rank{rank}.json" for rank in range(expected_ranks)} - annotated
                if missing:
                    raise RuntimeError(f"Missing annotated worker traces: {', '.join(sorted(missing))} in {trace_dir}.")
        report["status"] = "ok"
    except BaseException as exc:
        report["status"] = "failed"
        report["error"] = str(exc)
        raise
    finally:
        try:
            if omni is not None:
                omni.close()
        finally:
            (args.output_dir / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
