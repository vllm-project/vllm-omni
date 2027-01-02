# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Evaluate Qwen3-Omni on SocialOmni Level 1."""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import time
import uuid
from dataclasses import asdict, dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from benchmarks.socialomni.client import RequestResult, request_metrics, run_phase
from benchmarks.socialomni.dataset import (
    SOCIALOMNI_DATASET_ID,
    SOCIALOMNI_DATASET_REVISION,
    inspect_socialomni_dataset,
    load_socialomni_level1_samples,
)
from benchmarks.socialomni.metrics import (
    compute_socialomni_level1_metrics,
)
from benchmarks.socialomni.protocol import (
    LEVEL1_MAX_TOKENS,
    build_level1_result_records,
    make_level1_send_fn,
    public_endpoint,
)


@dataclass(frozen=True)
class SocialOmniEvalConfig:
    dataset_root: str
    model: str
    base_url: str
    mini: bool
    max_samples: int | None
    max_concurrency: int
    timeout_s: int
    output_dir: str
    warmup: int | None = None


def _request_failure(result: RequestResult, phase: str) -> dict[str, str] | None:
    if result.is_success:
        return None
    return {
        "phase": phase,
        "request_id": result.request_id,
        "error": result.error,
    }


async def run_socialomni(config: SocialOmniEvalConfig) -> dict[str, Any]:
    started = time.perf_counter()
    if config.max_concurrency < 1 or config.timeout_s <= 0:
        raise ValueError("max_concurrency and timeout_s must be positive")
    if config.warmup is not None and config.warmup < 0:
        raise ValueError("warmup must be >= 0")
    warmup = config.max_concurrency if config.warmup is None else config.warmup
    dataset_identity = inspect_socialomni_dataset(config.dataset_root, ("level1",))
    repository = Path(__file__).resolve().parents[2]
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repository, capture_output=True, text=True, check=False
        ).stdout.strip()
    except FileNotFoundError:
        commit = None
    versions = {}
    for package in ("vllm", "vllm-omni", "aiohttp"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    provenance = {"commit": commit or None, "client_versions": versions}
    output: dict[str, Any] = {
        "config": {
            **asdict(config),
            "base_url": public_endpoint(config.base_url),
            "dataset_root": str(Path(config.dataset_root).resolve()),
            "dataset_id": SOCIALOMNI_DATASET_ID,
            "who_media_mode": "full_clip",
            "expected_dataset_revision": SOCIALOMNI_DATASET_REVISION,
            "warmup_per_nonempty_model_phase": warmup,
            "generation": {
                "temperature": 0.0,
                "stream": False,
                "level1_max_tokens": LEVEL1_MAX_TOKENS,
            },
        },
        "dataset": dataset_identity,
        "provenance": provenance,
        "summary": {},
        "per_sample": {},
        "failures": [],
    }

    samples = load_socialomni_level1_samples(
        config.dataset_root,
        mini=config.mini,
        max_samples=config.max_samples,
    )
    request_results, wall_s = await run_phase(
        samples,
        make_level1_send_fn(config.model, config.base_url),
        max_concurrency=config.max_concurrency,
        timeout_s=config.timeout_s,
        warmup=config.warmup,
        description="level1",
    )
    records = build_level1_result_records(samples, request_results)
    for record, result in zip(records, request_results, strict=True):
        failure = _request_failure(result, "level1")
        if failure:
            output["failures"].append(failure)
        elif not record["predicted_answer"]:
            output["failures"].append(
                {
                    "phase": "level1_parse",
                    "request_id": result.request_id,
                    "error": f"unparsable response: {result.text!r}",
                }
            )
    output["per_sample"]["level1"] = records
    output["summary"]["level1"] = {
        "metrics": compute_socialomni_level1_metrics(records),
        "speed": request_metrics(request_results, wall_clock_s=wall_s),
    }

    output["summary"]["status"] = "complete" if not output["failures"] else "incomplete"
    output["summary"]["elapsed_s"] = time.perf_counter() - started
    return output


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--mini", action="store_true")
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--max-concurrency", type=int, default=1)
    parser.add_argument("--timeout-s", type=int, default=300)
    parser.add_argument("--warmup", type=int, default=None)
    parser.add_argument("--output-dir", default="benchmarks/results/socialomni")
    return parser


def main() -> None:
    args = _parser().parse_args()
    config = SocialOmniEvalConfig(**vars(args))
    output = asyncio.run(run_socialomni(config))
    commit = output["provenance"]["commit"] or "unknown"
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    directory = Path(config.output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"socialomni-{commit[:12]}-{stamp}-{uuid.uuid4().hex[:8]}.json"
    with path.open("x", encoding="utf-8") as output_file:
        json.dump(output, output_file, indent=2, allow_nan=False)
        output_file.write("\n")
    print(
        json.dumps(
            {
                "status": output["summary"]["status"],
                "result": str(path),
                "summary": output["summary"],
            }
        )
    )
    if output["summary"]["status"] != "complete":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
