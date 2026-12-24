# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import argparse
import asyncio
import contextlib
import math
import os
from pathlib import Path
from typing import Any

from vllm.benchmarks.serve import main_async as vllm_main_async

# Import patch to register daily-omni dataset and omni backends
# This monkey-patches vllm.benchmarks.datasets.get_samples before it's used
# Must be imported before any vllm.benchmarks module usage
import vllm_omni.benchmarks.patch.patch  # noqa: F401
from vllm_omni.benchmarks.c3.io import c3_output_lock
from vllm_omni.benchmarks.omniinteract import omniinteract_output_lock
from vllm_omni.benchmarks.patch.patch import (
    CAPTURE_AUDIO_STREAM_DETAILS,
    SAVE_DETAILED_STAGE_METRICS,
    maybe_enable_stage_metrics,
    set_duplex_metric_aggregation,
    set_fail_fast_on_timeout,
    set_isolate_prefix_cache,
    set_print_stage,
    set_request_timeout_s,
    should_request_stage_metrics,
)
from vllm_omni.entrypoints.cli.benchmark.cli_args import _redact_c3_api_keys

_ENDPOINT_BACKEND_KEYS = {
    "/v1/images/generations",
    "/v1/images/edits",
    "/v1/videos",
}


def _normalize_endpoint(endpoint: str | None) -> str | None:
    if endpoint is None:
        return None
    endpoint = str(endpoint).strip()
    if not endpoint:
        return None
    if not endpoint.startswith("/"):
        endpoint = f"/{endpoint}"
    return endpoint


def _use_endpoint_backend_when_implicit(args: argparse.Namespace) -> None:
    explicit_keys: frozenset[str] = getattr(args, "explicit_keys", frozenset())
    if "backend" in explicit_keys:
        return
    # Upstream vLLM defaults --backend to "openai". Treat that non-explicit
    # default the same as an empty backend so endpoint-driven omni handlers work.
    backend = getattr(args, "backend", None)
    if backend not in (None, "", "openai"):
        return
    endpoint = _normalize_endpoint(getattr(args, "endpoint", None))
    if endpoint in _ENDPOINT_BACKEND_KEYS:
        args.backend = endpoint


def _validate_fail_fast_on_timeout(args: argparse.Namespace) -> None:
    if not getattr(args, "omni_fail_fast_on_timeout", False):
        return
    backend = getattr(args, "backend", None)
    request_rate = float(getattr(args, "request_rate", math.inf))
    self_timed = bool(getattr(args, "self_timed", False))
    if backend != "openai-chat-omni" or request_rate != math.inf or self_timed:
        raise ValueError(
            "--omni-fail-fast-on-timeout requires --backend openai-chat-omni "
            "with --request-rate inf and a non-self-timed workload; "
            f"got backend={backend!r}, request_rate={request_rate!r}, self_timed={self_timed!r}"
        )


async def main_async(args: argparse.Namespace) -> dict[str, Any]:
    """Run the common serving lifecycle from async protocol/CI callers too."""
    if getattr(args, "realtime_video_evaluate", None):
        # Saved outputs are scored after the generation server has released its
        # devices; no server discovery, tokenizer or benchmark traffic is needed.
        from vllm_omni.benchmarks.realtime_video.eval import evaluate_from_args

        return await asyncio.to_thread(evaluate_from_args, args)
    if getattr(args, "seed_tts_wer_eval", False):
        os.environ["SEED_TTS_WER_EVAL"] = "1"
    if getattr(args, "seed_tts_wer_save_items", False):
        os.environ["SEED_TTS_WER_SAVE_ITEMS"] = "1"
    if getattr(args, "daily_omni_save_eval_items", False):
        os.environ["DAILY_OMNI_SAVE_EVAL_ITEMS"] = "1"
    if getattr(args, "videomme_save_eval_items", False):
        os.environ["VIDEOMME_SAVE_EVAL_ITEMS"] = "1"
    if getattr(args, "sovbench_save_eval_items", False):
        os.environ["SOVBENCH_O_SAVE_EVAL_ITEMS"] = "1"
    _redact_c3_api_keys(args)
    request_timeout_s = getattr(args, "omni_request_timeout_s", None)
    if request_timeout_s is not None:
        set_request_timeout_s(request_timeout_s)
    _use_endpoint_backend_when_implicit(args)
    _validate_fail_fast_on_timeout(args)
    set_fail_fast_on_timeout(getattr(args, "omni_fail_fast_on_timeout", False))
    set_isolate_prefix_cache(getattr(args, "omni_isolate_prefix_cache", False))
    set_print_stage(getattr(args, "print_stage", False))
    set_duplex_metric_aggregation(getattr(args, "duplex_metric_aggregation", "session"))
    args.extra_body = maybe_enable_stage_metrics(
        getattr(args, "extra_body", None),
        enabled=should_request_stage_metrics(args),
    )
    if getattr(args, "dataset_name", None) == "omniinteract":
        lock: contextlib.AbstractContextManager[Any] = omniinteract_output_lock(Path(args.omniinteract_output_dir))
    elif getattr(args, "dataset_name", None) == "c3" and getattr(args, "c3_output_dir", None) is not None:
        lock = c3_output_lock(Path(args.c3_output_dir))
    else:
        lock = contextlib.nullcontext()
    save_detailed = bool(getattr(args, "save_detailed", False))
    audio_details_token = CAPTURE_AUDIO_STREAM_DETAILS.set(save_detailed)
    stage_details_token = SAVE_DETAILED_STAGE_METRICS.set(save_detailed)
    try:
        with lock:
            result = await vllm_main_async(args)
            if getattr(args, "profile", False) and result.get("profile_stop_error"):
                raise RuntimeError(f"Failed to stop profiler: {result['profile_stop_error']}")
            return result
    finally:
        SAVE_DETAILED_STAGE_METRICS.reset(stage_details_token)
        CAPTURE_AUDIO_STREAM_DETAILS.reset(audio_details_token)


def main(args: argparse.Namespace) -> dict[str, Any]:
    return asyncio.run(main_async(args))
