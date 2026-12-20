# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Launch Avatar Mini on one or eight Ascend 910B2C devices from this checkout."""

import argparse
import json
import os
import shlex
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
WORKSPACE = REPO.parent
BENCHMARK = REPO / "examples/offline_inference/vidu_s3/avatar_mini/benchmark_stream.py"
CLIENT = REPO / "examples/online_serving/streaming_video_generation/streaming_video_client.py"
RUNTIME = WORKSPACE / "reports/vidu_avatar_mini_910b2c/runtime/vidu-avatar-env.sh"
GUARD = WORKSPACE / "tools/npu-run"
ALL_DEVICES = "0,1,2,3,4,5,6,7"
CODEC = {"preset": "ultrafast", "tune": "zerolatency", "threads": "4"}
PROFILES = ("single-576", "single-768", "eight-576", "eight-768")


def flags(*names: str) -> dict:
    return {f"experimental_avatar_{name}": True for name in names}


def profile_config(profile: str) -> dict:
    single = profile.startswith("single-")
    small = profile.endswith("-576")
    config = {
        "model_variant": "avatar-mini",
        "text_encoder_device": "npu:0",
        "keep_video_models_resident": True,
        "allow_shared_conditioning_device": True,
        "experimental_910b2c_fast": True,
        "experimental_spatial_lightvae": not single,
        "experimental_avatar_single_card": single,
        "experimental_avatar_stage_mode": None if single else "overlap",
        **flags(
            "reuse_caption", "compact_modulation", "native_norm", "tiled_rope", "lossless_vae",
            "fused_vae_norm", "implicit_vae_padding", "image_conv2d", "async_rgb",
            "backbone_tiled_rope", "transposed_int8", "implicit_feedback_padding",
            "refiner_cache_positions", "fast_conditioning_transfer",
        ),
    }
    if single:
        config.update(
            experimental_avatar_dynamic_video_int8="backbone",
            experimental_avatar_history_frames=7 if small else 4,
            experimental_avatar_backbone_steps=3 if small else 2,
            experimental_avatar_pixel_filter="bicubic" if small else "bilinear",
            experimental_avatar_dac_batch_size=16,
        )
        config.update(flags("pixel_upscale", "precompute_caption_kv"))
        if not small:
            config.update(flags("pack_history", "reuse_sink_context"))
    else:
        config.update(flags(
            "pack_history", "compact_decode_gather", "precompute_upscale",
            "overlap_refiner_video_values", "prefetch_latents", "refiner_bsnd",
            "refiner_joint_qkv", "refiner_predequant_fc2", "sharded_feedback",
            "parallel_conditioning", "sharded_dac", "parallel_portraits", "deferred_rgb",
            "trim_decode_halo", "overlap_decode_stages", "split_media_gather",
            "precompute_refiner_noise", "device_latent_bridge", "packed_media_gather",
        ))
    return config


def frame_count(text: str) -> int:
    value = int(text)
    if not 25 <= value <= 1441 or (value - 1) % 12:
        raise argparse.ArgumentTypeError("frame count must be 1 + 12*N, between 25 and 1441")
    return value


def positive(text: str) -> int:
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return value


def port_number(text: str) -> int:
    port = positive(text)
    if port > 65535:
        raise argparse.ArgumentTypeError("port must be at most 65535")
    return port


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("benchmark", "serve", "request"):
        command = commands.add_parser(action)
        command.add_argument("profile", choices=PROFILES)
        command.add_argument("--dry-run", action="store_true", help="Print the command without taking NPU devices")
        if action != "request":
            command.add_argument("--device", choices=tuple("01234567"), help="Single-card logical device")
            command.add_argument("--run-timeout", type=positive, metavar="SECONDS", help="Bound the foreground run")
        if action != "serve":
            command.add_argument("output", type=Path)
            command.add_argument("--frames", type=frame_count, default=721)
        if action != "benchmark":
            command.add_argument("--host", default=os.getenv("VIDU_HOST", "127.0.0.1"))
            command.add_argument("--port", type=port_number, default=os.getenv("VIDU_PORT", "8000"))
        if action == "benchmark":
            command.add_argument("--repeat", type=positive, default=3)
            command.add_argument("--warmup-frames", type=frame_count, help="Defaults to the measured frame count")
            command.add_argument("--request-timeout", type=positive, default=90, metavar="SECONDS")
        elif action == "serve":
            command.add_argument("--warmup-request", type=Path, help="Optional startup warmup JSON")
    args = parser.parse_args()
    if args.action != "request" and args.profile.startswith("eight-") and args.device is not None:
        parser.error("--device applies only to single-card profiles")
    return args


def main() -> None:
    args = parse_args()
    single = args.profile.startswith("single-")
    preset = "384" if args.profile.endswith("-576") else "512"
    config = profile_config(args.profile)
    model = Path(os.getenv("VIDU_MODEL_ROOT", "/tmp/vidu-refiner-comm-model"))
    if "VIDU_MODEL_ROOT" not in os.environ and not (model / "model_index.json").is_file():
        model = WORKSPACE / "models/Vidu-S3-Avatar-Mini"
    model = model.resolve()
    assets = Path(os.getenv("VIDU_ASSETS", str(WORKSPACE / "Vidu-S3-reference/assets"))).resolve()
    python = os.getenv("VIDU_PYTHON", "/opt/vllm-v032/bin/python")
    if args.action == "request":
        prompt_path = assets / "avatar_example_prompt.json"
        prompt = json.dumps(json.loads(prompt_path.read_text(encoding="utf-8")), ensure_ascii=False)
        extra = {
            "image_path": str(assets / "avatar_example_image.png"),
            "audio_path": str(assets / "avatar_example_audio.wav"),
            "backbone_resolution": preset,
            "video_codec_options": CODEC,
        }
        argv = [
            "env", "-u", "LD_LIBRARY_PATH", python, str(CLIENT),
            "--host", args.host, "--port", str(args.port), "--model", str(model),
            "--prompt", prompt, "--num-frames", str(args.frames), "--fps", "24", "--seed", "42",
            "--extra-params", json.dumps(extra), "--output", str(args.output.resolve()),
        ]
    else:
        devices = (args.device or os.getenv("VIDU_CARD", "0")) if single else ALL_DEVICES
        if single and devices not in tuple("01234567"):
            raise SystemExit("VIDU_CARD must be one logical device from 0 to 7")
        deadline = args.run_timeout or (260 if args.action == "benchmark" else None)
        argv = ["bash", str(GUARD), "--cards", devices, "--timeout", "8", "--"]
        if deadline:
            argv += ["timeout", "-k", "8s", f"{deadline}s"]
        argv += [
            "env", f"ASCEND_RT_VISIBLE_DEVICES={devices}", "HCCL_OP_EXPANSION_MODE=AIV", "OMP_NUM_THREADS=8",
            f"VIDU_RUNTIME_ROOT={os.getenv('VIDU_RUNTIME_ROOT', '/tmp/vidu-refiner-comm-runtime')}",
            "bash", str(RUNTIME), python, "-u",
        ]
        if args.action == "benchmark":
            argv += [
                str(BENCHMARK), "--model", str(model), "--assets", str(assets),
                "--case", "official-full", "--resolution", preset, "--frames", str(args.frames),
                "--mode", "single" if single else "overlap", "--model-config-json", json.dumps(config),
                "--transport", "websocket", "--output", str(args.output.resolve()), "--repeat", str(args.repeat),
                "--warmup-frames", str(args.warmup_frames or args.frames),
                "--request-timeout", str(args.request_timeout),
            ]
        else:
            overrides = json.dumps({"0": {"model_config": config}})
            argv += [
                "-m", "vllm_omni.entrypoints.cli.main", "serve", str(model),
                "--omni", "--task-type", "avatar", "--dtype", "bfloat16", "--enforce-eager",
                "--ulysses-degree", "1" if single else "8", "--distributed-executor-backend", "mp",
                "--diffusion-streaming-output", "--disable-websocket-compression",
                "--stage-overrides", overrides, "--host", args.host, "--port", str(args.port),
            ]
            if args.warmup_request:
                path = args.warmup_request.resolve()
                warmup = json.loads(path.read_text(encoding="utf-8"))
                extra = warmup.get("extra_params") if isinstance(warmup, dict) else None
                if not isinstance(extra, dict) or extra.get("backbone_resolution") != preset:
                    raise SystemExit(f"Warmup request must use backbone resolution {preset} for {args.profile}")
                argv.extend(("--video-output-warmup", str(path)))
    if args.dry_run:
        print(shlex.join(argv))
        return
    print(f"Avatar Mini {args.action}: {args.profile} (backbone preset {preset})", flush=True)
    os.chdir(REPO)
    os.execvp(argv[0], argv)


if __name__ == "__main__":
    main()
