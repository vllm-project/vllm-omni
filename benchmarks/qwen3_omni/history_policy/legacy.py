# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Replay captured failed summary material; this is not a video accuracy set."""

from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

import pybase64

from benchmarks.qwen3_omni.history_policy.data import digest, write_json

IMAGE = "<|vision_start|><|image_pad|><|vision_end|>"


def request_messages(case: dict, root: Path, instructions: str) -> list[dict]:
    pieces = case["user"].split(IMAGE)
    if len(pieces) != len(case["images"]) + 1:
        raise ValueError("Captured summary image order does not match its prompt")
    content = []
    for index, piece in enumerate(pieces):
        if piece:
            content.append({"type": "text", "text": piece})
        if index < len(case["images"]):
            image = case["images"][index]
            path = root / image["path"]
            if digest(path) != image["sha256"]:
                raise ValueError("Captured summary image changed")
            content.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": "data:image/png;base64," + pybase64.b64encode(path.read_bytes()).decode(),
                    },
                }
            )
    return [{"role": "system", "content": instructions}, {"role": "user", "content": content}]


def run(args) -> dict:
    from benchmarks.qwen3_omni.history_policy.experiment import Server, summary_limits
    from vllm_omni.model_executor.models.qwen3_omni.duplex.history_policy import (
        CompressionImageRef,
        CompressionMessage,
        HistoryLimits,
        IncrementalHistoryPolicy,
    )

    fixture = args.legacy_fixture
    manifest = json.loads(fixture.read_text())
    if not manifest["cases"]:
        raise ValueError("Legacy regression requires at least one captured failure")
    directory = args.output / "legacy-summary-regression"
    if directory.exists():
        raise ValueError("Preserve the previous legacy attempt; choose a new output directory")
    results = []
    policy = IncrementalHistoryPolicy()
    hard_limits = summary_limits(args)
    with Server(args, directory, {}, "full_history"):
        with (directory / "results.jsonl").open("x", buffering=1) as journal:
            for variant, hard_limit, repeats in [("captured", 512, 1), *(("current", n, 3) for n in hard_limits)]:
                for repeat in range(repeats):
                    for case in manifest["cases"]:
                        batch = (
                            # Keep visual-note labels when selecting the current
                            # prompt; request_messages replays the exact body.
                            CompressionMessage(
                                "user",
                                (CompressionImageRef(0),) if case["images"] else tuple(case["user"].splitlines()),
                            ),
                        )
                        limits = HistoryLimits(
                            summary_tokens=hard_limit,
                            summary_target_tokens=getattr(args, "summary_target_tokens", 768)
                            if variant == "current"
                            else None,
                        )
                        visual = any(
                            isinstance(part, CompressionImageRef)
                            or (isinstance(part, str) and part.startswith("Visual source message"))
                            for message in batch
                            for part in message.content
                        )
                        instructions = (
                            case["system"]
                            if variant == "captured"
                            else policy.build_compression(
                                batch,
                                "",
                                limits,
                            ).instructions
                        )
                        messages = request_messages(case, fixture.parent, instructions)
                        output_limit = limits.visual_summary_tokens if variant == "current" and visual else hard_limit
                        body = {
                            "model": "qwen-history",
                            "messages": messages,
                            "modalities": ["text"],
                            "temperature": 0,
                            "max_tokens": output_limit,
                            "repetition_penalty": limits.visual_summary_repetition_penalty
                            if variant == "current" and visual
                            else 1.0,
                            "stream": False,
                        }
                        started = time.monotonic()
                        request = urllib.request.Request(
                            f"http://127.0.0.1:{args.port}/v1/chat/completions",
                            data=json.dumps(body).encode(),
                            headers={"Content-Type": "application/json"},
                        )
                        with urllib.request.urlopen(request, timeout=120) as response:
                            output = json.loads(response.read())
                        choice = output["choices"][0]
                        text = choice["message"].get("content") or ""
                        tokens = output.get("usage", {}).get("completion_tokens")
                        try:
                            valid = choice.get("finish_reason") == "stop" and bool(policy.parse_compression(text))
                        except ValueError:
                            valid = False
                        result = {
                            "case_id": case["id"],
                            "video_id": case["video_id"],
                            "variant": variant,
                            "hard_limit": hard_limit,
                            "output_limit": output_limit,
                            "repetition_penalty": body["repetition_penalty"],
                            "repeat": repeat,
                            "elapsed_s": time.monotonic() - started,
                            "finish_reason": choice.get("finish_reason"),
                            "tokens": tokens,
                            "passed": bool(valid and tokens is not None and 0 < tokens <= output_limit),
                            "text": text,
                            "response": output,
                            "instructions": instructions,
                            "captured_prompt_sha256": case["prompt_sha256"],
                        }
                        journal.write(json.dumps(result) + "\n")
                        results.append(result)
                        print(
                            json.dumps(
                                {
                                    k: result[k]
                                    for k in ("case_id", "variant", "hard_limit", "repeat", "passed", "finish_reason")
                                }
                            ),
                            flush=True,
                        )
    summary = {
        "scope": "Isolated summary generation on exact captured text/image material, not streaming accuracy",
        "fixture_sha256": digest(fixture),
        "cases": len(manifest["cases"]),
        "summary_target_tokens": getattr(args, "summary_target_tokens", 768),
        "hard_limits": list(hard_limits),
        "captured": {
            "passed": sum(r["passed"] for r in results if r["variant"] == "captured"),
            "attempts": len(manifest["cases"]),
        },
        "by_hard_limit": {
            str(n): {
                "passed": all(r["passed"] for r in results if r["variant"] == "current" and r["hard_limit"] == n),
                "attempts": sum(r["variant"] == "current" and r["hard_limit"] == n for r in results),
                "truncated": sum(
                    r["finish_reason"] == "length"
                    for r in results
                    if r["variant"] == "current" and r["hard_limit"] == n
                ),
            }
            for n in hard_limits
        },
    }
    write_json(args.output / "legacy-summary-audit.json", summary)
    return summary
