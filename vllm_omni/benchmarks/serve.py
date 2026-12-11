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
from vllm_omni.benchmarks.omniinteract import omniinteract_output_lock
from vllm_omni.benchmarks.patch.patch import (
    CAPTURE_AUDIO_STREAM_DETAILS,
    maybe_enable_stage_metrics,
    set_duplex_metric_aggregation,
    set_fail_fast_on_timeout,
    set_isolate_prefix_cache,
    set_print_stage,
    set_request_timeout_s,
    should_request_stage_metrics,
)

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


_DIFFUSION_ENDPOINTS = frozenset(
    {
        "/v1/images/generations",
        "/v1/images/edits",
        "/v1/videos",
    }
)

_DIFFUSION_BACKENDS = frozenset(
    {
        "openai-image-edits-omni",
    }
)

_IMAGE_EDIT_BACKENDS = frozenset(
    {
        "/v1/images/edits",
        "openai-image-edits-omni",
    }
)


def is_diffusion_benchmark(args) -> bool:
    """Return True when the benchmark targets a diffusion/image/video endpoint."""
    endpoint = _normalize_endpoint(getattr(args, "endpoint", None)) or ""
    backend = getattr(args, "backend", None) or ""
    # Endpoint paths double as backend spellings (they are registered as
    # request adapters in ASYNC_REQUEST_FUNCS), so match both.
    return endpoint in _DIFFUSION_ENDPOINTS or backend in _DIFFUSION_ENDPOINTS or backend in _DIFFUSION_BACKENDS


def _is_image_edit_benchmark(args) -> bool:
    """Return True when the benchmark targets the image-edit endpoint/backend.

    Image edits keep the existing dataset path (e.g. ``random-mm``), whose
    sampling requires a real tokenizer, so the tokenizer bypass must not apply.
    """
    endpoint = _normalize_endpoint(getattr(args, "endpoint", None)) or ""
    backend = getattr(args, "backend", None) or ""
    return endpoint == "/v1/images/edits" or backend in _IMAGE_EDIT_BACKENDS


# Datasets whose samplers tolerate a ``None`` tokenizer (upstream's
# ``CustomDataset`` and its image/audio variants fall back to unit prompt
# lengths).  Every other sampler — ``random`` (the CLI default) included —
# dereferences the tokenizer unconditionally, so for those the tokenizer
# is auto-derived from the model instead of being skipped.
_TOKENIZER_TOLERANT_DATASETS = frozenset({"custom", "custom_image", "custom_audio"})


def _prepare_diffusion_args(args: argparse.Namespace) -> None:
    """Set ``skip_tokenizer_init`` when no explicit tokenizer was requested.

    The bypass applies only to tokenizer-tolerant datasets; with any other
    dataset a missing ``--tokenizer`` keeps the upstream behavior of
    deriving the tokenizer from the model.
    """
    tokenizer = getattr(args, "tokenizer", None)
    dataset_name = getattr(args, "dataset_name", None)
    if tokenizer is None and dataset_name in _TOKENIZER_TOLERANT_DATASETS:
        args.skip_tokenizer_init = True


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

    # Only the diffusion loader supports tokenizer-less sampling; image edits
    # keep the existing dataset path, which requires a real tokenizer.
    if is_diffusion_benchmark(args) and not _is_image_edit_benchmark(args):
        _prepare_diffusion_args(args)

    lock = (
        omniinteract_output_lock(Path(args.omniinteract_output_dir))
        if getattr(args, "dataset_name", None) == "omniinteract"
        else contextlib.nullcontext()
    )
    token = CAPTURE_AUDIO_STREAM_DETAILS.set(bool(getattr(args, "save_detailed", False)))
    try:
        with lock:
            result = await vllm_main_async(args)
            if getattr(args, "profile", False) and result.get("profile_stop_error"):
                raise RuntimeError(f"Failed to stop profiler: {result['profile_stop_error']}")
            return result
    finally:
        CAPTURE_AUDIO_STREAM_DETAILS.reset(token)


def main(args: argparse.Namespace) -> dict[str, Any]:
    return asyncio.run(main_async(args))
