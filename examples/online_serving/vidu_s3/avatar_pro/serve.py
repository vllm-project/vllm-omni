# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Serve the Avatar Pro video WebSocket with the measured TP4/CP4 profile."""

import argparse
import asyncio
import json
from pathlib import Path

import uvicorn
import yaml
from starlette.applications import Starlette
from starlette.routing import WebSocketRoute

from vllm_omni.entrypoints.async_omni import AsyncOmni
from vllm_omni.entrypoints.openai.serving_video_output_stream import OmniStreamingVideoOutputHandler


async def main(args: argparse.Namespace) -> None:
    model = str(args.model.resolve(strict=True))
    config = yaml.safe_load(args.model_config.read_text())
    if not isinstance(config, dict) or config.get("model_variant") != "avatar-pro":
        raise ValueError("Expected the Avatar Pro serving profile")
    engine = AsyncOmni(
        model=model,
        dtype="bfloat16",
        model_config=config,
        enforce_eager=True,
        task_type="avatar",
        streaming_output=True,
        ulysses_degree=8,
        init_timeout=300,
    )
    try:
        handler = OmniStreamingVideoOutputHandler(engine, model_name=model, stall_timeout=args.stall_timeout)
        app = Starlette(routes=[WebSocketRoute("/v1/realtime/video", handler.handle_session)])
        server = uvicorn.Server(uvicorn.Config(
            app, host="127.0.0.1", port=args.port, lifespan="off",
            ws_per_message_deflate=False, timeout_graceful_shutdown=5,
        ))
        if args.self_test_output is None:
            await server.serve()
            return
        from send_request import run_request

        task = asyncio.create_task(server.serve())
        try:
            async with asyncio.timeout(10):
                while not server.started:
                    if task.done():
                        task.result()
                        raise RuntimeError("Video WebSocket failed to start")
                    await asyncio.sleep(0.02)
            url = f"ws://127.0.0.1:{args.port}/v1/realtime/video"
            output = args.self_test_output
            if args.self_test_repeat > 1:
                output.mkdir(parents=True, exist_ok=False)
            results = []
            for i in range(args.self_test_repeat):
                target = output if args.self_test_repeat == 1 else output / f"r{i + 1:02d}"
                results.append(await run_request(
                    url, args.assets, target, args.self_test_frames, args.stall_timeout, args.self_test_resolution,
                ))
            if args.self_test_repeat > 1:
                (output / "results.json").write_text(json.dumps({
                    "num_frames": args.self_test_frames,
                    "resolution_preset": args.self_test_resolution,
                    "requests": results,
                }, indent=2) + "\n")
        finally:
            server.should_exit = True
            await task
    finally:
        engine.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--model-config", type=Path, default=Path(__file__).with_name("pro_910b2c.yaml"))
    parser.add_argument("--port", type=int, default=8091)
    parser.add_argument("--stall-timeout", type=float, default=250)
    parser.add_argument("--self-test-output", type=Path)
    parser.add_argument("--self-test-frames", type=int, choices=(25, 49, 109, 241, 721), default=25)
    parser.add_argument("--self-test-resolution", choices=("384", "512"), default="512")
    parser.add_argument("--self-test-repeat", type=int, choices=range(1, 9), default=1)
    parser.add_argument("--assets", type=Path)
    args = parser.parse_args()
    if args.self_test_output is not None and args.assets is None:
        parser.error("--self-test-output requires --assets")
    asyncio.run(main(args))
