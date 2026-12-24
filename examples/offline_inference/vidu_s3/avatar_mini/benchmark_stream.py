# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Measure Vidu Avatar Mini request streaming on the local AsyncOmni client."""

import argparse
import asyncio
import importlib.metadata
import io
import json
import os
import socket
from contextlib import asynccontextmanager
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter

import av

from benchmark import CASES, check_inputs, git_head, verify_output
from vllm_omni.entrypoints.async_omni import AsyncOmni
from vllm_omni.entrypoints.openai.video_api_utils import create_streaming_video_encoder
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

VIDEO_CODEC_OPTIONS = {"preset": "ultrafast", "tune": "zerolatency", "threads": "4"}
AVATAR_EXAMPLE_SIZES = {"384": (576, 1024), "512": (768, 1376)}


def playable_prefix(data: bytes | bytearray) -> dict | None:
    """Require decoded video and audio from the received prefix before EOS."""
    first_pts = {}
    try:
        with av.open(io.BytesIO(data), format="mp4") as container:
            for packet in container.demux():
                kind = packet.stream.type
                if kind not in ("video", "audio") or kind in first_pts:
                    continue
                for frame in packet.decode():
                    if frame.pts is not None:
                        first_pts[kind] = float(frame.pts * frame.time_base)
                        break
                if len(first_pts) == 2:
                    return first_pts
    except (av.error.InvalidDataError, av.error.EOFError):
        pass
    return None


async def measure(engine, *, prompt, params, frames, expected_size, output, repeat):
    encoder = create_streaming_video_encoder(output_format="m4s", fps=24, video_codec_options=VIDEO_CODEC_OPTIONS)
    started = perf_counter()
    stream = bytearray()
    first_playable = first_prefix = None
    first_pts = None
    events = []
    generated = 0
    terminal_at = None
    try:
        async for item in engine.generate(prompt, params, request_id=f"avatar-{repeat}"):
            received = perf_counter() - started
            if not item.images:
                if item.finished:
                    terminal_at = received
                continue
            (video,) = item.images
            (audio,) = item.multimodal_output["audio"]
            rate = item.multimodal_output["metadata"]["audio"]["sample_rate"]
            index = item.multimodal_output["metadata"]["stream"]["generation_chunk_index"]
            if index != len(events) or rate != 48_000 or audio.shape[-1] != len(video) * 2000:
                raise ValueError(f"Invalid stream window {index}: frames={len(video)} audio={audio.shape} rate={rate}")
            generated += len(video)
            data = encoder.encode(video, audio, audio_sample_rate=rate)
            encoded = perf_counter() - started
            stream.extend(data)
            if first_playable is None and data and (first_pts := playable_prefix(stream)) is not None:
                first_playable = perf_counter() - started
                first_prefix = bytes(stream)
                print(f"First playable A/V at {first_playable:.4f}s, window {index}", flush=True)
            events.append({
                "index": index,
                "frames": len(video),
                "audio_samples": audio.shape[-1],
                "received_s": received,
                "encoded_s": encoded,
                "emitted_bytes": len(data),
                "cumulative_bytes": len(stream),
            })
            print(f"Window {index:02d}: receive {received:.4f}s, pack {encoded - received:.4f}s", flush=True)
    finally:
        stream.extend(encoder.close())
    elapsed = perf_counter() - started
    return save_result(
        started, elapsed, terminal_at, first_playable, first_prefix, first_pts,
        stream, events, generated, frames, expected_size, output,
    )


@asynccontextmanager
async def loopback_server(engine, model, *, stall_timeout=60.0):
    """Serve the existing video handler only on 127.0.0.1 and join it at exit."""
    import uvicorn
    from starlette.applications import Starlette
    from starlette.routing import WebSocketRoute

    from vllm_omni.entrypoints.openai.serving_video_output_stream import OmniStreamingVideoOutputHandler

    handler = OmniStreamingVideoOutputHandler(engine, model_name=str(model), stall_timeout=stall_timeout)
    app = Starlette(routes=[WebSocketRoute("/v1/realtime/video", handler.handle_session)])
    server = uvicorn.Server(
        uvicorn.Config(app, lifespan="off", ws_per_message_deflate=False, timeout_graceful_shutdown=5)
    )
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        task = asyncio.create_task(server.serve(sockets=[listener]))
        try:
            async with asyncio.timeout(10):
                while not server.started:
                    if task.done():
                        task.result()
                        raise RuntimeError("WebSocket server exited before listening")
                    await asyncio.sleep(0.02)
            yield f"ws://127.0.0.1:{port}/v1/realtime/video"
        finally:
            server.should_exit = True
            await task


async def measure_websocket(url, *, prompt, params, frames, expected_size, output, request_timeout=90):
    from websockets.asyncio.client import connect

    request = {
        "type": "session.start",
        "prompt": prompt,
        "format": "m4s",
        "fps": 24,
        "num_frames": frames,
        "seed": params.seed,
        "extra_params": {**params.extra_args, "video_codec_options": VIDEO_CODEC_OPTIONS},
    }
    events, stream = [], bytearray()
    first_playable = first_prefix = first_pts = None
    generated = 0
    async with connect(url, compression=None, max_size=16 * 2**20, proxy=None) as ws:
        started = perf_counter()
        await ws.send(json.dumps(request))
        async with asyncio.timeout(request_timeout):
            while True:
                message = json.loads(await ws.recv())
                if message["type"] == "error":
                    raise RuntimeError(str(message))
                if message["type"] == "session.done":
                    if message["stopped"]:
                        raise RuntimeError("The WebSocket session stopped early")
                    terminal_at = perf_counter() - started
                    break
                if message["type"] != "video.chunk_metadata":
                    continue
                byte_length = message["byte_length"]
                data = await ws.recv() if byte_length else b""
                received = perf_counter() - started
                if not isinstance(data, bytes) or len(data) != byte_length:
                    raise ValueError("WebSocket binary frame does not match its metadata")
                stream.extend(data)
                if message["kind"] != "media":
                    continue
                index, n = message["generation_chunk_index"], message["num_frames"]
                if index != len(events) or message.get("audio_sample_rate") != 48_000:
                    raise ValueError(f"Invalid WebSocket media metadata: {message}")
                generated += n
                if first_playable is None and data and (first_pts := playable_prefix(stream)) is not None:
                    first_playable = perf_counter() - started
                    first_prefix = bytes(stream)
                    print(f"First playable A/V at {first_playable:.4f}s, window {index}", flush=True)
                events.append({
                    "index": index,
                    "frames": n,
                    "audio_samples": message["num_audio_samples"],
                    "received_s": received,
                    "encoded_s": received,  # The muxer is server-side in this mode.
                    "emitted_bytes": len(data),
                    "cumulative_bytes": len(stream),
                    **({"debug_stream_clock": message["debug_stream_clock"]} if "debug_stream_clock" in message else {}),
                })
                print(f"Window {index:02d}: WebSocket receipt {received:.4f}s", flush=True)
    return save_result(
        started, terminal_at, terminal_at, first_playable, first_prefix, first_pts,
        stream, events, generated, frames, expected_size, output,
    )


def save_result(
    started, elapsed, terminal_at, first_playable, first_prefix, first_pts,
    stream, events, generated, frames, expected_size, output,
):
    if first_prefix is None or terminal_at is None or first_playable >= terminal_at or generated != frames:
        raise ValueError(f"Invalid stream: {generated=} {first_playable=} {terminal_at=} {frames=}")
    output.mkdir()
    media = output / "avatar.mp4"
    media.write_bytes(stream)
    (output / "first-playable.mp4").write_bytes(first_prefix)
    validated_streams = verify_output(media, frames)
    video = next(track for track in validated_streams if track["codec_type"] == "video")
    if (video["width"], video["height"]) != expected_size:
        raise ValueError(f"Expected {expected_size}, got {video}")
    emitted_at = [event["encoded_s"] for event in events if event["emitted_bytes"]]
    gaps = [b - a for a, b in zip(emitted_at, emitted_at[1:])]
    return {
        "client_started_monotonic_s": started,
        "e2e_s": elapsed,
        "terminal_s": terminal_at,
        "first_playable_s": first_playable,
        "first_playable_bytes": len(first_prefix),
        "first_av_pts_s": first_pts,
        "video_fps": frames / elapsed,
        "rtf": elapsed / (frames / 24),
        "media_gap_p50_s": median(gaps) if gaps else None,
        "media_gap_p95_s": quantiles(gaps, n=20, method="inclusive")[-1] if len(gaps) > 1 else None,
        "streams": validated_streams,
        "windows": events,
    }


async def main(args):
    frames, resolution = CASES[args.case]
    frames = args.frames or frames
    resolution = args.resolution or resolution
    expected_size = AVATAR_EXAMPLE_SIZES[resolution]
    model, assets = args.model.resolve(), args.assets.resolve()
    image, audio, prompt = check_inputs(model, assets, frames, variant=args.variant)
    args.output.mkdir(parents=True, exist_ok=False)
    if args.stage_timings:
        os.environ["VLLM_OMNI_VIDU_S3_STAGE_TIMINGS"] = "1"
    profiler_options = {}
    if args.profile_npu:
        os.environ["VLLM_OMNI_VIDU_S3_PROFILE"] = "1"
        profiler_options["profiler_config"] = {
            "profiler": "torch",
            "torch_profiler_dir": str((args.output / "profile").resolve()),
            "torch_profiler_with_stack": False,
            "torch_profiler_with_memory": False,
        }
    config = {
        "model_variant": f"avatar-{args.variant}",
        "text_encoder_device": "npu:0",
        "keep_video_models_resident": True,
        "allow_shared_conditioning_device": True,
        "experimental_910b2c_fast": True,
        "experimental_spatial_lightvae": True,
        "experimental_avatar_stage_mode": args.mode,
        "experimental_avatar_reuse_history": args.reuse_history,
        "experimental_avatar_reuse_caption": args.reuse_caption,
        "experimental_avatar_pack_history": args.pack_history,
        "experimental_avatar_compact_modulation": args.compact_modulation,
        "experimental_avatar_native_norm": args.native_norm,
        "experimental_avatar_tiled_rope": args.tiled_rope,
        "experimental_avatar_lossless_vae": args.lossless_vae,
        "experimental_avatar_fused_vae_norm": args.fused_vae_norm,
        "experimental_avatar_sharded_feedback": args.sharded_feedback,
        "experimental_avatar_parallel_conditioning": args.parallel_conditioning,
        "experimental_avatar_sharded_dac": args.sharded_dac,
        "experimental_avatar_parallel_portraits": args.parallel_portraits,
        "experimental_avatar_deferred_rgb": args.deferred_rgb,
        "experimental_avatar_refiner_cache_positions": args.refiner_cache_positions,
        "experimental_avatar_split_media_gather": args.split_media_gather,
        "experimental_avatar_packed_media_gather": args.packed_media_gather,
        "experimental_avatar_implicit_vae_padding": args.implicit_vae_padding,
        "experimental_avatar_image_conv2d": args.image_conv2d,
        "experimental_avatar_compact_decode_gather": args.compact_decode_gather,
        "experimental_avatar_trim_decode_halo": args.trim_decode_halo,
        "experimental_avatar_overlap_decode_stages": args.overlap_decode_stages,
        "experimental_avatar_async_rgb": args.async_rgb,
        "experimental_avatar_backbone_tiled_rope": args.backbone_tiled_rope,
        "experimental_avatar_fast_conditioning_transfer": args.fast_conditioning_transfer,
        "experimental_avatar_precompute_upscale": args.precompute_upscale,
        "experimental_avatar_precompute_refiner_noise": args.precompute_refiner_noise,
        "experimental_avatar_transposed_int8": args.transposed_int8,
        "experimental_avatar_overlap_refiner_video_values": args.refiner_overlap_v_exchange,
        "experimental_avatar_implicit_feedback_padding": args.implicit_feedback_padding,
        "experimental_avatar_prefetch_latents": args.prefetch_latents,
        "experimental_avatar_device_latent_bridge": args.device_latent_bridge,
        "experimental_avatar_refiner_bsnd": args.refiner_bsnd,
        "experimental_avatar_refiner_joint_qkv": args.refiner_joint_qkv,
        "experimental_avatar_refiner_predequant_fc2": args.refiner_predequant_fc2,
        "experimental_avatar_pro_expert_matmul": args.pro_expert_matmul,
        "experimental_avatar_pro_fused_linear": args.pro_fused_linear,
        "experimental_avatar_pro_fused_combine": args.pro_fused_combine,
        "experimental_avatar_pro_native_routes": args.pro_native_routes,
    }
    started = perf_counter()
    engine = AsyncOmni(
        model=str(model),
        dtype="bfloat16",
        model_config=config,
        enforce_eager=True,
        task_type="avatar",
        streaming_output=True,
        ulysses_degree=8,
        init_timeout=300,
        **profiler_options,
    )
    results = {
        "init_s": perf_counter() - started,
        "model_config": config,
        "omni_commit": git_head(Path(__file__).resolve().parents[4]),
        "assets_commit": git_head(assets),
        "runtime": {k: importlib.metadata.version(k) for k in ("vllm", "vllm-ascend", "torch", "torch-npu")},
        "video_codec_options": VIDEO_CODEC_OPTIONS,
        "transport": args.transport,
        "runtime_options": {
            key: os.environ.get(key) for key in (
                "HCCL_DETERMINISTIC", "HCCL_OP_EXPANSION_MODE",
                "VIDU_PRO_RECIPROCAL_SEED", "VIDU_PRO_FUSED_ROUTE_MAP", "VIDU_PRO_SHARED_FC1_QUANT",
                "VIDU_PRO_FULL_ROW_COMBINE", "VIDU_PRO_SPATIAL_HISTORY", "VIDU_PRO_STATIC_WINDOW",
                "VIDU_PRO_BSND_ATTENTION", "VIDU_PRO_VIDEO_TILED_ROPE", "VIDU_PRO_PACK_FC2",
                "VIDU_PRO_PACK_BEFORE_GATHER", "VIDU_PRO_TRANSPOSED_EXPERTS",
                "VIDU_PRO_UNROLLED_COMBINE", "VIDU_PRO_FUSED_RMS", "VIDU_PRO_CAPTION_PREPASS",
                "VIDU_PRO_FUSED_AUDIO_RMS", "VIDU_PRO_CACHE_POSITIONS", "VIDU_PRO_ASYNC_REFINE_NOISE",
                "VIDU_PRO_384_PACKED_RGB", "VIDU_PRO_ASYNC_BACKBONE_NOISE", "VIDU_PRO_EQUAL_EXCHANGE",
                "VIDU_PRO_OVERLAP_ROUTER_PACK", "VIDU_PRO_LOCAL_FC1_PACK",
                "VIDU_PRO_STREAM_CLOCK", "VIDU_PRO_TRACE_TENSORS", "VIDU_PRO_TRACE_TEXT",
            )
        },
        "stage_timings": args.stage_timings,
        "profile_npu": args.profile_npu,
        "num_frames": frames,
        "resolution_preset": resolution,
        "seed": 42,
        "model": str(model),
        "assets": str(assets),
        "requests": [],
    }
    try:
        server = (
            loopback_server(engine, model, stall_timeout=args.request_timeout)
            if args.transport == "websocket" else null_async_context()
        )
        async with server as url:
            for index in range(args.repeat):
                print(f"Starting request {index + 1}/{args.repeat}", flush=True)
                params = OmniDiffusionSamplingParams(num_frames=frames, seed=42)
                params.extra_args = {
                    "image_path": str(image), "audio_path": str(audio), "backbone_resolution": resolution
                }
                run_dir = args.output / f"r{index + 1:02d}"
                run = dict(prompt=prompt, params=params, frames=frames, expected_size=expected_size, output=run_dir)
                profile = args.profile_npu and index == args.repeat - 1
                if profile:
                    await engine.start_profile(profile_prefix=f"vidu-avatar-{args.variant}")
                try:
                    if url is None:
                        row = await measure(engine, repeat=index, **run)
                    else:
                        row = await measure_websocket(url, request_timeout=args.request_timeout, **run)
                finally:
                    if profile:
                        await engine.stop_profile()
                results["requests"].append(row)
                (args.output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
                print(json.dumps({k: v for k, v in row.items() if k != "windows"}), flush=True)
    finally:
        engine.shutdown()


@asynccontextmanager
async def null_async_context():
    yield None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("serial", "overlap"), required=True)
    parser.add_argument("--case", choices=CASES, default="long")
    parser.add_argument("--variant", choices=("mini", "pro"), default="mini")
    parser.add_argument("--frames", type=int, help="Subset of the 721-frame official example, in 12-frame windows")
    parser.add_argument("--request-timeout", type=float, default=90)
    parser.add_argument("--resolution", choices=AVATAR_EXAMPLE_SIZES, help="Override the case's backbone preset")
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--stage-timings", action="store_true")
    parser.add_argument("--profile-npu", action="store_true", help="Profile only the last request")
    parser.add_argument("--reuse-history", action="store_true")
    parser.add_argument("--reuse-caption", action="store_true")
    parser.add_argument("--pack-history", action="store_true")
    parser.add_argument("--compact-modulation", action="store_true")
    parser.add_argument("--native-norm", action="store_true")
    parser.add_argument("--tiled-rope", action="store_true")
    parser.add_argument("--lossless-vae", action="store_true")
    parser.add_argument("--fused-vae-norm", action="store_true")
    parser.add_argument("--sharded-feedback", action="store_true")
    parser.add_argument("--parallel-conditioning", action="store_true")
    parser.add_argument("--sharded-dac", action="store_true")
    parser.add_argument("--parallel-portraits", action="store_true")
    parser.add_argument("--deferred-rgb", action="store_true")
    parser.add_argument("--refiner-cache-positions", action="store_true")
    parser.add_argument("--split-media-gather", action="store_true")
    parser.add_argument("--packed-media-gather", action="store_true")
    parser.add_argument("--implicit-vae-padding", action="store_true")
    parser.add_argument("--image-conv2d", action="store_true")
    parser.add_argument("--compact-decode-gather", action="store_true")
    parser.add_argument("--trim-decode-halo", action="store_true")
    parser.add_argument("--overlap-decode-stages", action="store_true")
    parser.add_argument("--async-rgb", action="store_true")
    parser.add_argument("--backbone-tiled-rope", action="store_true")
    parser.add_argument("--fast-conditioning-transfer", action="store_true")
    parser.add_argument("--precompute-upscale", action="store_true")
    parser.add_argument("--precompute-refiner-noise", action="store_true")
    parser.add_argument("--transposed-int8", action="store_true")
    parser.add_argument("--refiner-overlap-v-exchange", action="store_true")
    parser.add_argument("--implicit-feedback-padding", action="store_true")
    parser.add_argument("--prefetch-latents", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--device-latent-bridge", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--refiner-bsnd", action="store_true")
    parser.add_argument("--refiner-joint-qkv", action="store_true")
    parser.add_argument("--refiner-predequant-fc2", action="store_true")
    parser.add_argument("--pro-expert-matmul", action="store_true")
    parser.add_argument("--pro-fused-linear", action="store_true")
    parser.add_argument("--pro-fused-combine", action="store_true")
    parser.add_argument("--pro-native-routes", action="store_true")
    parser.add_argument("--transport", choices=("async", "websocket"), default="async")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    if args.frames is not None and not (25 <= args.frames <= 721 and (args.frames - 1) % 12 == 0):
        parser.error("--frames must be 1 + 12*N, between 25 and 721")
    if not 0 < args.request_timeout < float("inf"):
        parser.error("--request-timeout must be finite and positive")
    if args.stage_timings and args.profile_npu:
        parser.error("Use separate runs for synchronized stage timings and profiling")
    if args.stage_timings and args.device_latent_bridge:
        parser.error("Synchronized stage timings require --no-device-latent-bridge --no-prefetch-latents")
    asyncio.run(main(args))
