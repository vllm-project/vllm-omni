# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Send the official Avatar Pro input to the video WebSocket and save media."""

import argparse
import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "examples/offline_inference/vidu_s3/avatar_mini"))

from benchmark_stream import AVATAR_EXAMPLE_SIZES, measure_websocket  # noqa: E402


async def run_request(url: str, assets: Path, output: Path, frames: int, timeout: float, resolution: str = "512") -> dict:
    if output.exists():
        raise FileExistsError(output)
    assets = assets.resolve(strict=True)
    image, audio, prompt = (
        (assets / f"avatar_example_{name}").resolve(strict=True)
        for name in ("image.png", "audio.wav", "prompt.json")
    )
    params = SimpleNamespace(
        seed=42,
        extra_args={"image_path": str(image), "audio_path": str(audio), "backbone_resolution": resolution},
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    result = await measure_websocket(
        url, prompt=json.dumps(json.loads(prompt.read_text()), ensure_ascii=False), params=params,
        frames=frames, expected_size=AVATAR_EXAMPLE_SIZES[resolution], output=output, request_timeout=timeout,
    )
    (output / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key not in {"windows", "streams"}}, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="ws://127.0.0.1:8091/v1/realtime/video")
    parser.add_argument("--assets", type=Path, default=REPO.parent / "Vidu-S3-reference/assets")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames", type=int, choices=(25, 49, 109, 241, 721), default=721)
    parser.add_argument("--resolution", choices=AVATAR_EXAMPLE_SIZES, default="512")
    parser.add_argument("--timeout", type=float, default=250)
    args = parser.parse_args()
    asyncio.run(run_request(args.url, args.assets, args.output, args.frames, args.timeout, args.resolution))
