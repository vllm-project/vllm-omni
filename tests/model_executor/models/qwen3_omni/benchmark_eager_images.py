# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Measure four-image Qwen3-Omni requests against a running three-stage server.

Serve each revision with --served-model-name qwen3-omni, eager vision and
prefix caching disabled. From the repository root, use a fresh output directory:

    python tests/model_executor/models/qwen3_omni/benchmark_eager_images.py results

Each burst uses distinct images. C1 serializes four requests; C8 and C32
issue one simultaneous wave. C32 can exceed the eager ViT budget across
requests. Report burst completion rate, not sustained serving throughput.
"""

import argparse
import asyncio
import json
import time
from pathlib import Path

import aiohttp
import numpy as np
from PIL import Image
from vllm.multimodal.utils import encode_image_url

from vllm_omni.benchmarks.patch.patch import (
    MixRequestFuncInput,
    MixRequestFuncOutput,
    async_request_openai_chat_omni_completions,
)

IMAGES = (
    "wan22_i2v/rabbit.png",
    "qwen_image_edit/qwen_image_edit_2511_test2.png",
    "hidream_o1/hidream_o1_baseline.png",
    "hunyuan/hunyuan_image_ref.png",
)
POSITIONS = ("first", "second", "third", "fourth")
SYSTEM = (
    "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
    "capable of perceiving auditory and visual inputs, as well as generating text and speech."
)
PROMPT = (
    "Which image shows a rabbit? Answer in English with just one sentence: The rabbit is in the "
    "first, second, third, or fourth image. Choose only the correct position."
)


def build_requests(api_url: str) -> list[MixRequestFuncInput]:
    images = []
    for path in IMAGES:
        with Image.open(Path("tests/assets") / path) as src:
            images.append(src.convert("RGB").resize((224, 224), Image.Resampling.BICUBIC))
    requests = []
    for i in range(32):
        content = []
        for j in range(4):
            image = images[(j - i) % 4].copy()
            image.putpixel((0, 0), (i + 1, j + 1, 181))
            content.append({"type": "image_url", "image_url": {"url": encode_image_url(image)}})
        content.append({"type": "text", "text": PROMPT})
        requests.append(
            MixRequestFuncInput(
                model="qwen3-omni",
                api_url=api_url,
                prompt=PROMPT,
                prompt_len=0,
                output_len=24,
                omni_chat_messages=[
                    {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
                    {"role": "user", "content": content},
                ],
                extra_body={"seed": 42, "modalities": ["text", "audio"], "stream_options": {"include_usage": True}},
                capture_output_audio=True,
            )
        )
    return requests


async def run_batch(
    session: aiohttp.ClientSession, requests: list[MixRequestFuncInput], concurrency: int
) -> list[MixRequestFuncOutput]:
    outputs = []
    for offset in range(0, len(requests), concurrency):
        batch = requests[offset : offset + concurrency]
        outputs.extend(await asyncio.gather(*(async_request_openai_chat_omni_completions(r, session) for r in batch)))
    for i, result in enumerate(outputs):
        if not result.success or not result.output_audio_bytes or not result.generated_text:
            raise RuntimeError(f"C{concurrency} request {i}: {result.error or 'missing output'}")
    return outputs


def summarize(rows: list[dict], elapsed: list[float]) -> dict:
    summary = {
        "requests": len(rows),
        "req_s": len(rows) / sum(elapsed),
        "correct": sum(row["correct"] for row in rows),
    }
    for metric in ("ttft_ms", "first_audio_ms", "e2e_ms"):
        p50, p95 = np.percentile([row[metric] for row in rows], [50, 95])
        summary[metric] = {"p50": p50, "p95": p95}
    return summary


async def benchmark(api_url: str, output_dir: Path) -> None:
    requests = build_requests(api_url)
    output_dir.mkdir(parents=True)
    rounds = {1: 3, 8: 3, 32: 6}
    async with aiohttp.ClientSession() as session:
        for concurrency in rounds:
            await run_batch(session, requests[: max(2, concurrency)], concurrency)

        for concurrency, count in rounds.items():
            rows = []
            elapsed = []
            for rep in range(count):
                start = time.perf_counter()
                outputs = await run_batch(session, requests[: max(4, concurrency)], concurrency)
                elapsed.append(time.perf_counter() - start)
                for i, result in enumerate(outputs):
                    name = f"c{concurrency}-{rep}-{i}.wav"
                    (output_dir / name).write_bytes(result.output_audio_bytes)
                    expected = f"The rabbit is in the {POSITIONS[i % 4]} image."
                    rows.append(
                        {
                            "audio": name,
                            "text": result.generated_text,
                            "correct": result.generated_text.strip() == expected,
                            "ttft_ms": result.ttft * 1000,
                            "first_audio_ms": result.audio_ttfp * 1000,
                            "e2e_ms": result.latency * 1000,
                            "tokens": result.output_tokens,
                        }
                    )
            summary = summarize(rows, elapsed)
            print(f"C{concurrency}", json.dumps(summary), flush=True)
            record = {"summary": summary, "round_seconds": elapsed, "requests": rows}
            (output_dir / f"c{concurrency}.json").write_text(json.dumps(record, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--api-url", default="http://127.0.0.1:8000/v1/chat/completions")
    args = parser.parse_args()
    asyncio.run(benchmark(args.api_url, args.output_dir))
