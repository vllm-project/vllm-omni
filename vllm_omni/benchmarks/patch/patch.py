# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import argparse
import asyncio
import contextlib
import copy
import hashlib
import io
import itertools
import json
import mimetypes
import os
import random
import ssl
import sys
import threading
import time
import traceback
import uuid
import wave
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextvars import ContextVar
from dataclasses import dataclass, replace
from datetime import datetime
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypedDict
from urllib.parse import urlparse

import aiohttp
import numpy as np
import pybase64 as base64
from PIL import Image
from tqdm.asyncio import tqdm
from vllm.benchmarks import datasets
from vllm.benchmarks.datasets import SampleRequest
from vllm.benchmarks.lib.endpoint_request_func import (
    ASYNC_REQUEST_FUNCS,
    OPENAI_COMPATIBLE_BACKENDS,
    RequestFuncInput,
    RequestFuncOutput,
    StreamedResponseHandler,
    _get_chat_content,
    _get_headers,
    _update_headers_common,
    _update_payload_common,
    _validate_api_url,
)
from vllm.logger import init_logger
from vllm.tokenizers import TokenizerLike

from vllm_omni.benchmarks.audio_continuity import compute_continuity_stats
from vllm_omni.benchmarks.audio_utils import assemble_wav_bytes_from_pcm
from vllm_omni.benchmarks.c3.serving import (
    C3SampleRequest,
    attach_c3_sample,
    bind_c3_request_func,
    extract_flat_c3_result_fields,
    finalize_c3_eval,
    get_c3_samples,
)
from vllm_omni.benchmarks.data_modules.daily_omni_dataset import (
    DailyOmniDataset,
    DailyOmniSampleRequest,
    daily_omni_local_qa_json,
    daily_omni_local_videos_dir,
    resolve_daily_omni_local_root,
)
from vllm_omni.benchmarks.data_modules.mixed_omni_dataset import (
    MixedOmniSampleRequest,
    generate_mixed_omni_samples,
)
from vllm_omni.benchmarks.data_modules.omniinteract_dataset import (
    DEFAULT_OMNIINTERACT_REPO,
    OmniInteractCase,
    OmniInteractDataset,
    OmniInteractEvaluationOptions,
    OmniInteractPreparedInput,
    OmniInteractSampleRequest,
    OmniInteractSessionOptions,
)
from vllm_omni.benchmarks.data_modules.random_multi_modal_dataset import (
    OmniRandomMultiModalDataset,
)
from vllm_omni.benchmarks.data_modules.seed_tts_dataset import (
    SEED_TTS_DEFAULT_OMNI_SYSTEM_PROMPT,
    SeedTTSDataset,
    SeedTTSDesignDataset,
    SeedTTSSampleRequest,
    SeedTTSTextDataset,
    SeedTTSTurn,
)
from vllm_omni.benchmarks.data_modules.sound_effect_dataset import SoundEffectDataset
from vllm_omni.benchmarks.data_modules.sovbench_o_dataset import (
    SOVBenchODataset,
    SOVBenchOSampleRequest,
    build_sovbench_o_turn_messages,
)
from vllm_omni.benchmarks.data_modules.ttsd_dataset import TTSDDataset
from vllm_omni.benchmarks.data_modules.videomme_dataset import (
    VIDEOMME_DEFAULT_HF_REPO,
    VideoMMEDataset,
    VideoMMESampleRequest,
    resolve_videomme_local_root,
)
from vllm_omni.benchmarks.data_modules.wildsong_dataset import WildSongBenchDataset, WildSongSampleRequest
from vllm_omni.benchmarks.duplex.full_duplex_bench_serving import (
    FullDuplexBenchSampleRequest,
    annotate_full_duplex_bench_result,
    attach_full_duplex_bench,
    finalize_full_duplex_bench,
    get_full_duplex_bench_samples,
    prepare_full_duplex_bench_sample,
)
from vllm_omni.benchmarks.duplex.long_video_serving import (
    attach_long_video,
    finalize_long_video,
    get_long_video_samples,
    request_long_video,
)
from vllm_omni.benchmarks.duplex.omni_duplex_eval_serving import (
    OmniDuplexEvalSampleRequest,
    attach_duplex_eval,
    finalize_duplex_eval,
    get_duplex_eval_samples,
    prepare_duplex_eval_sample,
    update_delivery_rtf_coverage,
)
from vllm_omni.benchmarks.duplex_session_inputs import TURN_DETECTION_NONE
from vllm_omni.benchmarks.http_utils import build_image_generation_payload
from vllm_omni.benchmarks.omniinteract import (
    VIDEO_FPS,
    OmniInteractBenchmarkConfig,
    OmniInteractCaseResult,
    _audio_rtf_from_raw_metric,
    clear_batch_artifacts,
    clear_case_artifacts,
    prepare_media,
    publish_deferred_case_artifacts,
    run_omniinteract_case,
    write_failure_artifacts,
)
from vllm_omni.benchmarks.omniinteract import (
    benchmark_summary as omniinteract_benchmark_summary,
)
from vllm_omni.benchmarks.omniinteract import (
    write_batch_artifacts as write_omniinteract_batch_artifacts,
)
from vllm_omni.benchmarks.omniinteract_eval import (
    evaluate_batch as evaluate_omniinteract_batch,
)
from vllm_omni.benchmarks.realtime_video.serving import (
    async_request_realtime_video,
    bind_realtime_video,
    finalize_realtime_video,
    get_realtime_video_samples,
    make_realtime_video_warmup,
)
from vllm_omni.metrics import definitions as defs
from vllm_omni.metrics.utils import (
    coerce_bool,
    coerce_positive_float_scalar,
    coerce_positive_int_scalar,
)

if TYPE_CHECKING:
    from vllm_omni.clients.duplex import DuplexClient

# The duplex client library (vllm_omni.clients) is imported lazily inside the
# functions that drive Realtime sessions: this module is imported for its
# patching side effects by the CLI package (`vllm-omni serve` included), and
# the client package must stay out of that import graph
# (tests/engine/test_duplex_import_boundary.py enforces the boundary).

logger = init_logger(__name__)

_AUDIO_CONTINUITY_THRESHOLD_ENV = "VLLM_OMNI_BENCH_AUDIO_CONTINUITY_THRESHOLD_S"
RETURN_STAGE_METRICS_FIELD = "return_stage_metrics"
CAPTURE_AUDIO_STREAM_DETAILS: ContextVar[bool] = ContextVar("capture_audio_stream_details", default=False)
_IMAGE_STAGE_METRICS_BACKENDS = frozenset(
    {
        "/v1/images/generations",
        "/v1/images/edits",
        "openai-image-edits-omni",
    }
)
_PRINT_STAGE = False
_DUPLEX_METRIC_AGGREGATION = "session"
_DUPLEX_BACKEND_UNAVAILABLE_CODES = frozenset({"server_vad_unavailable", "semantic_vad_unavailable"})


def maybe_enable_stage_metrics(extra_body: dict[str, Any] | None, *, enabled: bool) -> dict[str, Any] | None:
    """Return extra_body with stage-metric opt-in when benchmark metrics need it."""
    if not enabled:
        return extra_body
    body = dict(extra_body or {})
    body.setdefault(RETURN_STAGE_METRICS_FIELD, True)
    return body


def should_request_stage_metrics(args: Any) -> bool:
    """Whether this benchmark run needs server-side stage metrics in responses."""
    if getattr(args, "print_stage", False):
        return True

    backend = getattr(args, "backend", None)
    if backend in _IMAGE_STAGE_METRICS_BACKENDS:
        return True

    percentile_metrics = getattr(args, "percentile_metrics", ()) or ()
    if isinstance(percentile_metrics, str):
        percentile_metrics = percentile_metrics.split(",")
    selected_metrics = {str(metric).strip().lower() for metric in percentile_metrics}
    if backend == "openai-chat-omni" and "icl" in selected_metrics:
        return True
    if backend == "openai-chat-omni" and selected_metrics.intersection({"tpot", "itl"}):
        # Client receive timestamps normally provide these metrics. Under
        # enough load, however, every text token can be coalesced into one
        # event-loop read, leaving no positive interval. Request the engine's
        # Stage 0 timings so that path still has an authoritative measurement.
        return True

    extra_body = getattr(args, "extra_body", None) or {}
    modalities = extra_body.get("modalities") if isinstance(extra_body, dict) else None
    return backend == "openai-chat-omni" and "image" in (modalities or [])


def set_duplex_metric_aggregation(aggregation: str) -> None:
    """Select the observation unit for duplex latency distributions."""
    if aggregation not in {"session", "response"}:
        raise ValueError(f"Unknown duplex metric aggregation: {aggregation}")
    global _DUPLEX_METRIC_AGGREGATION
    _DUPLEX_METRIC_AGGREGATION = aggregation


def set_print_stage(enabled: bool) -> None:
    """Set whether this benchmark run prints the stage benchmark section."""
    global _PRINT_STAGE
    _PRINT_STAGE = bool(enabled)


def _audio_continuity_threshold_s() -> float:
    """Return the per-request underrun budget (s).

    Read from ``VLLM_OMNI_BENCH_AUDIO_CONTINUITY_THRESHOLD_S`` so users can
    re-aim the SLO without rebuilding. Defaults to 100 ms - the standard
    "audible gap" budget for streaming TTS.
    """
    raw = os.environ.get(_AUDIO_CONTINUITY_THRESHOLD_ENV)
    if not raw:
        return defs.AUDIO_CONTINUITY_DEFAULT_THRESHOLD_S
    try:
        value = float(raw)
    except ValueError:
        logger.warning(
            "Invalid %s=%r; using default %.3fs",
            _AUDIO_CONTINUITY_THRESHOLD_ENV,
            raw,
            defs.AUDIO_CONTINUITY_DEFAULT_THRESHOLD_S,
        )
        return defs.AUDIO_CONTINUITY_DEFAULT_THRESHOLD_S
    return max(value, 0.0)


def _pcm_s16le_to_seed_tts_wer_bytes(
    pcm_bytes: bytes,
    *,
    sample_rate: int,
    channels: int,
) -> bytes:
    """Normalize streamed raw PCM to the 24 kHz mono PCM used by Seed-TTS WER."""
    if not pcm_bytes:
        return b""
    channels = max(1, int(channels))
    pcm = np.frombuffer(pcm_bytes, dtype=np.int16)
    if channels > 1:
        usable = (pcm.size // channels) * channels
        pcm = pcm[:usable].reshape(-1, channels).mean(axis=1)
    pcm_f32 = pcm.astype(np.float32) / 32767.0
    if int(sample_rate) != 24000 and pcm_f32.size:
        from vllm.multimodal.audio import AudioResampler

        resampler = AudioResampler(target_sr=24000)
        pcm_f32 = resampler.resample(pcm_f32, orig_sr=int(sample_rate))
    pcm_f32 = np.clip(pcm_f32, -1.0, 1.0)
    return (pcm_f32 * 32767).astype(np.int16).tobytes()


def _stream_pcm_format_from_headers(
    headers: Mapping[str, str],
    sample_rate: int,
    channels: int,
) -> tuple[int, int]:
    """Prefer the server's ``X-Audio-Sample-Rate``/``X-Audio-Channels`` headers.

    Raw PCM has no self-describing header; the server states the model-native
    format. ``sample_rate``/``channels`` (env-configured) remain the fallback.
    """
    resolved = []
    for name, fallback in (
        ("X-Audio-Sample-Rate", sample_rate),
        ("X-Audio-Channels", channels),
    ):
        raw = headers.get(name)
        value = fallback
        if raw:
            try:
                value = int(raw)
            except ValueError:
                logger.warning("Ignoring invalid %s header %r; using %d", name, raw, fallback)
            else:
                if value != fallback:
                    logger.debug(
                        "Streamed PCM %s=%d from server header (configured %d)",
                        name,
                        value,
                        fallback,
                    )
        resolved.append(max(value, 1))
    return resolved[0], resolved[1]


get_samples_old = datasets.get_samples

_DEFAULT_DAILY_OMNI_REPO = "liarliar/Daily-Omni"


def _seed_tts_capture_pcm_for_wer() -> bool:
    return os.environ.get("SEED_TTS_WER_EVAL", "").lower() in (
        "1",
        "true",
        "yes",
    )


#: A transport-level stall (no ``response.done``, socket left open) costs the
#: sample its artifacts, so a duplex sample is retried once.
_DUPLEX_EVAL_ATTEMPTS = 2


def _duplex_timeout_reason(metadata: dict) -> str | None:
    """The recorded transport timeout that stalled the session, if any."""
    for key in ("input_timeout", "commit_timeout", "drain_timeout", "close_timeout"):
        value = metadata.get(key)
        if value:
            return f"{key}: {value}"
    return None


def _duplex_stall_reason(result: object) -> str | None:
    """Return why a duplex session did not complete, for diagnostics."""
    metadata = getattr(result, "metadata", None) or {}
    error = getattr(result, "error", "") or ""
    reason = _duplex_timeout_reason(metadata)
    if reason is not None:
        return reason
    if metadata.get("response_done") is not True and not error:
        return "no completed response"
    return None


def _duplex_reported_error(result: object) -> str:
    """Return the part of ``result.error`` that the transport timeouts do not explain.

    ``generate_sample`` folds ``input_timeout``/``commit_timeout``/
    ``drain_timeout`` and — for a session that never finished —
    ``close_timeout`` into ``result.error``, so a merely stalled session
    reports a non-empty error too. Drop the entries that are exactly a
    recorded timeout: whatever is left is a failure the session reported
    (a server error, a response that did not complete), not the stall itself.
    """
    metadata = getattr(result, "metadata", None) or {}
    error = str(getattr(result, "error", "") or "")
    timeouts = {
        str(metadata[key])
        for key in ("input_timeout", "commit_timeout", "drain_timeout", "close_timeout")
        if metadata.get(key)
    }
    return "; ".join(part for part in error.split("; ") if part and part not in timeouts)


def _duplex_retryable_stall(result: object) -> str | None:
    """Return the stall worth retrying, if any.

    Only a client-side timeout that came alone is retried. Anything the session
    reported — a ``server_errors`` entry or any other recorded failure in
    ``result.error`` — gets exactly one attempt: it is a deterministic failure,
    and retrying it could turn a reported error into a pass. A completed reply
    does not establish that the whole input reached the server, so an input or
    commit stall under one is still a recoverable transport failure and is
    retried; only the advisory close of a finished sample is exempt.
    """
    metadata = getattr(result, "metadata", None) or {}
    if metadata.get("server_errors") or _duplex_reported_error(result):
        return None
    reason = _duplex_timeout_reason(metadata)
    if reason is None:
        return None
    if metadata.get("response_done") is True and reason.startswith("close_timeout"):
        return None
    return reason


def _duplex_retry_tally(outputs: list[RequestFuncOutput]) -> dict[str, int | float]:
    """Aggregate the Omni-DuplexEval retries a run needed.

    A retry hides the stall it recovered from: the second attempt lands after
    whatever made the first one stall, so per-sample metrics (and the CI
    ``completed == num_prompt`` guard) look clean. Count them explicitly so the
    failure mode stays visible; deciding what a non-zero count should do to the
    guard is a scoring-policy change, not something this tally assumes.
    """
    retries = [int(getattr(output, "duplex_retries", 0) or 0) for output in outputs]
    return {
        "duplex_retried_samples": sum(1 for count in retries if count),
        "duplex_retry_count": sum(retries),
        "duplex_admission_retry_count": sum(getattr(output, "duplex_admission_retries", 0) for output in outputs),
        "duplex_admission_wait_ms_total": sum(getattr(output, "duplex_admission_wait_ms", 0.0) for output in outputs),
    }


_DEFAULT_REQUEST_TIMEOUT_S = 900.0
_LEGACY_REQUEST_TIMEOUT_S = 6 * 60 * 60.0

# Set from the ``--omni-request-timeout-s`` CLI flag by ``vllm bench serve``
# before the benchmark session is built (``None`` = use the default above).
_REQUEST_TIMEOUT_OVERRIDE_S: float | None = None
_FAIL_FAST_ON_TIMEOUT = False


def set_request_timeout_s(value: float) -> None:
    """Record the explicitly requested per-request timeout (from the CLI)."""
    global _REQUEST_TIMEOUT_OVERRIDE_S
    _REQUEST_TIMEOUT_OVERRIDE_S = float(value)


def set_fail_fast_on_timeout(enabled: bool) -> None:
    """Enable cancellation of the remaining benchmark requests after a timeout."""
    global _FAIL_FAST_ON_TIMEOUT
    _FAIL_FAST_ON_TIMEOUT = bool(enabled)


def _omni_request_timeout_s() -> float:
    """Per-request total timeout for the shared benchmark ``aiohttp`` session.

    An explicit ``--omni-request-timeout-s`` value wins over the 900 s default;
    ``<= 0`` restores the legacy 6 h cap. A bounded per-request timeout makes a
    hung server surface as ``failed`` requests once the deadline fires instead
    of pinning the benchmark slot indefinitely.
    """
    value = _REQUEST_TIMEOUT_OVERRIDE_S
    if value is None:
        return _DEFAULT_REQUEST_TIMEOUT_S
    if value <= 0:
        return _LEGACY_REQUEST_TIMEOUT_S
    return value


def _build_benchmark_session(
    max_concurrency: int | None,
    ssl_setting: ssl.SSLContext | bool,
) -> aiohttp.ClientSession:
    """Build the session shared by every benchmark request.

    Connections are reused across requests to reduce TLS handshake overhead;
    the per-request total timeout comes from ``_omni_request_timeout_s()``.
    """
    connector = aiohttp.TCPConnector(
        limit=max_concurrency or 0,
        limit_per_host=max_concurrency or 0,
        ttl_dns_cache=300,
        use_dns_cache=True,
        enable_cleanup_closed=True,
        force_close=True,
        ssl=ssl_setting,
    )
    return aiohttp.ClientSession(
        connector=connector,
        trust_env=True,
        timeout=aiohttp.ClientTimeout(total=_omni_request_timeout_s()),
    )


def _merge_extra_body_mm_kwargs(base: dict | None, overlay: dict | None) -> dict | None:
    """Shallow-merge ``extra_body`` dicts; deep-merge ``mm_processor_kwargs`` if both set."""
    if not base and not overlay:
        return None
    out = dict(base or {})
    if not overlay:
        return out
    for k, v in overlay.items():
        if k == "mm_processor_kwargs" and isinstance(v, dict):
            prev = out.get("mm_processor_kwargs")
            merged_kw = {**(prev if isinstance(prev, dict) else {}), **v}
            out["mm_processor_kwargs"] = merged_kw
        else:
            out[k] = v
    return out


def _attach_omni_chat_to_request_func_input(sample: SampleRequest, rfi: RequestFuncInput) -> None:
    """Apply per-request OpenAI fields (``mm_processor_kwargs``, messages) for Daily-Omni / Video-MME / Mixed-Omni."""
    if not isinstance(sample, (DailyOmniSampleRequest, VideoMMESampleRequest, MixedOmniSampleRequest)):
        return
    rfi.extra_body = _merge_extra_body_mm_kwargs(rfi.extra_body, sample.omni_extra_body)
    if sample.omni_chat_messages is not None:
        setattr(rfi, "omni_chat_messages", sample.omni_chat_messages)
    elif isinstance(sample, DailyOmniSampleRequest):
        setattr(rfi, "mm_position", sample.omni_chat_mm_position)
    if isinstance(sample, MixedOmniSampleRequest):
        setattr(rfi, "omni_task_type", sample.omni_task_type)


def _attach_seed_tts_to_request_func_input(sample: SampleRequest, rfi: RequestFuncInput) -> None:
    """Merge Seed-TTS per-row TTS fields into ``extra_body`` and mark for PCM capture.

    Always sets ``seed_tts_row=True`` on the RequestFuncInput for any
    :class:`SeedTTSSampleRequest` subclass (including text-only and design
    variants that carry no ``ref_audio``).  This enables PCM capture for WER /
    UTMOS evaluation even when there is no reference audio.
    """
    if not isinstance(sample, SeedTTSSampleRequest):
        return
    # Mark for PCM capture (WER / UTMOS eval) regardless of extra body presence.
    setattr(rfi, "seed_tts_row", True)
    sys_prompt = (sample.seed_tts_system_prompt or "").strip() or SEED_TTS_DEFAULT_OMNI_SYSTEM_PROMPT
    setattr(rfi, "seed_tts_system_prompt", sys_prompt)
    setattr(rfi, "seed_tts_speech_extra", sample.seed_tts_speech_extra)
    setattr(rfi, "seed_tts_turns", sample.seed_tts_turns)
    setattr(rfi, "seed_tts_utterance_id", sample.seed_tts_utterance_id)
    setattr(
        rfi,
        "omni_chat_messages",
        [
            {"role": "system", "content": [{"type": "text", "text": sys_prompt}]},
            {"role": "user", "content": [{"type": "text", "text": sample.prompt}]},
        ],
    )
    if sample.seed_tts_input_audio is not None:
        # Carried as raw PCM for the Realtime backend to pace over the socket,
        # not as chat content: the reference speech is an audio turn, not a
        # message attachment.
        setattr(rfi, "seed_tts_input_audio", sample.seed_tts_input_audio)
    ex = sample.seed_tts_speech_extra
    if not ex:
        return  # voice comes from --extra-body in config; no ref_audio to merge
    base = dict(rfi.extra_body) if rfi.extra_body else {}
    base.update(ex)
    rfi.extra_body = base


def _attach_wildsong_to_request_func_input(sample: SampleRequest, rfi: RequestFuncInput) -> None:
    if not isinstance(sample, WildSongSampleRequest):
        return
    setattr(rfi, "wildsong_sample", sample)


def _attach_omniinteract_to_request_func_input(sample: SampleRequest, rfi: RequestFuncInput) -> None:
    if not isinstance(sample, OmniInteractSampleRequest):
        return
    setattr(rfi, "omniinteract_case", sample.omniinteract_case)
    setattr(rfi, "omniinteract_options", sample.omniinteract_options)
    setattr(rfi, "omniinteract_prepared_input", sample.omniinteract_prepared_input)


def _attach_sovbench_to_request_func_input(sample: SampleRequest, rfi: RequestFuncInput) -> None:
    """Carry a SOVBench-O session onto the request input for the turn-chained request function."""
    if not isinstance(sample, SOVBenchOSampleRequest):
        return
    setattr(rfi, "sovbench_session", sample.sovbench_session)
    setattr(rfi, "sovbench_reference_mode", sample.sovbench_reference_mode)
    setattr(rfi, "sovbench_use_audio", sample.sovbench_use_audio)
    setattr(rfi, "sovbench_media", sample.sovbench_media)
    setattr(rfi, "sovbench_max_frames", sample.sovbench_max_frames)
    setattr(rfi, "sovbench_output_len", sample.sovbench_output_len)


def _async_limiter(
    max_concurrency: int | None,
) -> contextlib.AbstractAsyncContextManager[object]:
    if max_concurrency:
        return asyncio.Semaphore(max_concurrency)
    return contextlib.nullcontext()


def _as_float(value: object, default: float = 0.0) -> float:
    """Coerce loosely-typed metric dict values to ``float`` for mypy.

    Strings are parsed rather than dropped: JSON-sourced session metrics such as
    ``audio_duration_ms`` may arrive quoted, and silently reporting ``0.0`` would
    corrupt the derived TTFT / RTF numbers.
    """
    if isinstance(value, bool) or value is None:
        return default
    if isinstance(value, (int, float, str)):
        try:
            return float(value)
        except ValueError:
            return default
    return default


def _append_error(existing: str, message: str) -> str:
    return f"{existing}\n{message}" if existing else message


def _finalize_omniinteract_batch(
    input_requests: list[SampleRequest],
    outputs: list[RequestFuncOutput],
) -> dict[str, object] | None:
    rows = [
        (sample, output)
        for sample, output in zip(input_requests, outputs, strict=True)
        if isinstance(sample, OmniInteractSampleRequest)
    ]
    if not rows:
        return None
    options = rows[0][0].omniinteract_options
    if not isinstance(options, OmniInteractSessionOptions):
        raise RuntimeError("OmniInteract benchmark output lost its artifact options")
    cases, results = [], []
    artifact_errors: list[str] = []
    for sample, output in rows:
        case = sample.omniinteract_case
        result = getattr(output, "omniinteract_case_result", None)
        if case is None or not isinstance(result, OmniInteractCaseResult):
            raise RuntimeError("OmniInteract benchmark output lost its dataset identity")
        cases.append(case)
        results.append(result)
        try:
            publish_deferred_case_artifacts(options.output_root, case, result)
        except Exception as exc:  # noqa: BLE001 - artifact backends raise heterogeneous errors
            result.success = result.eligible_for_official_eval = False
            if "artifact_write_failed" not in result.official_eval_ineligible_reasons:
                result.official_eval_ineligible_reasons.append("artifact_write_failed")
            artifact_error = f"Artifact publication failed: {exc}"
            result.error = _append_error(result.error, artifact_error)
            output.error = _append_error(output.error, artifact_error)
            message = f"{case.subset}/{case.video_rel}: {artifact_error}"
            artifact_errors.append(message)
            logger.exception(message)
            try:
                write_failure_artifacts(options.output_root, case, result)
            except Exception as recovery_exc:  # noqa: BLE001 - preserve benchmark metrics after I/O failure
                message = f"{case.subset}/{case.video_rel}: failure artifact publication failed: {recovery_exc}"
                artifact_errors.append(message)
                logger.exception(message)
    try:
        write_omniinteract_batch_artifacts(options.output_root, cases, results)
    except Exception as exc:  # noqa: BLE001 - preserve benchmark metrics after I/O failure
        message = f"Batch artifact publication failed: {exc}"
        artifact_errors.append(message)
        logger.exception(message)
        try:
            clear_batch_artifacts(options.output_root)
        except Exception as cleanup_exc:  # noqa: BLE001 - best-effort removal of partial batch artifacts
            message = f"Partial batch artifact cleanup failed: {cleanup_exc}"
            artifact_errors.append(message)
            logger.exception(message)
    summary = omniinteract_benchmark_summary(results)
    compact_summary = {key: value for key, value in summary.items() if key != "results"}
    compact_summary["artifacts_complete"] = not artifact_errors
    if artifact_errors:
        compact_summary["artifact_errors"] = artifact_errors
    return compact_summary


async def _evaluate_omniinteract_batch(
    input_requests: list[SampleRequest],
    outputs: list[RequestFuncOutput],
) -> dict[str, object] | None:
    rows = [
        (sample, output)
        for sample, output in zip(input_requests, outputs, strict=True)
        if isinstance(sample, OmniInteractSampleRequest)
    ]
    if not rows:
        return None
    options = rows[0][0].omniinteract_options
    if not isinstance(options, OmniInteractSessionOptions) or options.evaluation is None:
        return None
    cases, results = [], []
    for sample, output in rows:
        result = getattr(output, "omniinteract_case_result", None)
        if sample.omniinteract_case is None or not isinstance(result, OmniInteractCaseResult):
            raise RuntimeError("OmniInteract benchmark output lost its dataset identity")
        cases.append(sample.omniinteract_case)
        results.append(result)
    try:
        return await asyncio.to_thread(
            evaluate_omniinteract_batch,
            cases,
            results,
            options.evaluation,
        )
    except Exception as exc:  # noqa: BLE001 - post-hoc accuracy must not fail a finished benchmark
        logger.exception("OmniInteract evaluation failed")
        return {"status": "failed", "error": str(exc)}


def _prepare_omniinteract_batch(input_requests: list[SampleRequest]) -> None:
    roots: set[Path] = set()
    for sample in input_requests:
        if not isinstance(sample, OmniInteractSampleRequest):
            continue
        options = sample.omniinteract_options
        case = sample.omniinteract_case
        if options is None or case is None:
            raise RuntimeError("OmniInteract benchmark input lost its dataset identity")
        root = options.output_root.resolve()
        roots.add(root)
        clear_case_artifacts(options.output_root, case)
    for root in roots:
        clear_batch_artifacts(root)


def _daily_omni_repo_from_args(args) -> str | None:
    """Resolve HuggingFace repo id for Daily-Omni from CLI args.

    vLLM allows ``--dataset-path`` to be a local path while the real HF id is
    passed via ``--hf-name``. Upstream ``get_samples`` for ``hf`` only matches
    a fixed elif-chain and never discovers Omni's loader, so we must detect
    Daily-Omni here using either field.
    """
    dp = getattr(args, "dataset_path", None)
    hn = getattr(args, "hf_name", None)
    if dp in DailyOmniDataset.SUPPORTED_DATASET_PATHS:
        return dp
    if hn in DailyOmniDataset.SUPPORTED_DATASET_PATHS:
        return hn
    return None


def _looks_like_hf_dataset_id(value: str) -> bool:
    """True for Hub ids such as ``org/name``; false for local paths."""
    raw = value.strip()
    if not raw or raw.startswith((".", "~", "/")) or "\\" in raw:
        return False
    parts = raw.split("/")
    return len(parts) == 2 and all(part.strip() and part.strip() not in (".", "..") for part in parts)


def _videomme_repo_from_args(args, *, explicit: bool = False) -> str | None:
    """Resolve a Hugging Face repo id for Video-MME from CLI args.

    ``--dataset-name hf`` auto-detect only recognizes the official
    ``lmms-eval/Video-MME`` id so a custom Hub dataset is not silently treated
    as Video-MME. Explicit ``--dataset-name videomme`` accepts any ``org/name``
    Hub id (for ``--videomme-repo`` / ``VLLM_VIDEOMME_REPO`` overrides) and
    raises when ``--dataset-path`` is neither a local directory nor a Hub id.
    """
    official = {p.lower() for p in VideoMMEDataset.SUPPORTED_DATASET_PATHS}
    official.add(VIDEOMME_DEFAULT_HF_REPO.lower())
    candidates: list[str] = []
    for attr in ("dataset_path", "hf_name"):
        val = getattr(args, attr, None)
        if isinstance(val, str) and val.strip():
            candidates.append(val.strip())
    for raw in candidates:
        if resolve_videomme_local_root(raw) is not None:
            continue
        if raw.lower() in official:
            return raw
        if explicit and _looks_like_hf_dataset_id(raw):
            return raw
        if explicit:
            raise ValueError(
                f"Unsupported Video-MME --dataset-path={raw!r}. Pass an existing local "
                "directory, a Hugging Face dataset id (org/name), or omit --dataset-path "
                f"to use {VIDEOMME_DEFAULT_HF_REPO}."
            )
    return None


def _get_sovbench_o_samples(args: argparse.Namespace, tokenizer: Any, **kwargs: Any) -> list[SampleRequest]:
    """Load SOVBench-O sessions; one turn-chained request per session.

    Accepts either the plain ``openai-chat-omni`` backend (preprocess remaps it
    to the ``sovbench-o`` request function) or the explicit ``sovbench-o`` name.
    """
    if args.backend not in ("openai-chat-omni", "sovbench-o"):
        raise ValueError(
            "SOVBench-O dataset requires the omni chat backend. "
            f"Got backend={args.backend!r}. Please use '--backend openai-chat-omni'"
        )
    dataset = SOVBenchODataset(
        dataset_path=getattr(args, "dataset_path", None),
        jsonl_path=getattr(args, "sovbench_jsonl", None),
        reference_mode=getattr(args, "sovbench_reference_mode", "sample_level_multi_turn"),
        use_audio=bool(getattr(args, "sovbench_use_audio", False)),
        fps=getattr(args, "sovbench_fps", 1.0),
        media_dir=getattr(args, "sovbench_video_dir", None),
        max_frames=getattr(args, "sovbench_max_frames", None),
        random_seed=args.seed,
    )
    out_len = getattr(args, "output_len", None)
    if out_len is None:
        out_len = getattr(args, "hf_output_len", None)
    if out_len is None:
        out_len = SOVBenchODataset.DEFAULT_OUTPUT_LEN
    return dataset.sample(
        tokenizer=tokenizer,
        num_requests=args.num_prompts,
        output_len=out_len,
        request_id_prefix=args.request_id_prefix,
        no_oversample=args.no_oversample,
    )


def get_samples(args, tokenizer, **kwargs):
    """Omni override of ``vllm.benchmarks.datasets.get_samples``.

    ``**kwargs`` mirrors upstream's keyword-only arguments (today
    ``multimodal_backends``, passed by ``vllm/benchmarks/throughput.py``) so that
    any upstream caller reaching this patched replacement keeps working; they are
    forwarded to the original implementation on every delegate path.
    """
    pool_size = getattr(args, "duplex_sample_pool_size", None)
    if pool_size is not None:
        if args.dataset_name not in {"omniinteract", "omni-duplex-eval"}:
            raise ValueError("--duplex-sample-pool-size requires OmniInteract or Omni-DuplexEval")
        if getattr(args, "omniinteract_evaluate", False) or getattr(args, "duplex_eval_evaluate", False):
            raise ValueError("--duplex-sample-pool-size is for performance runs without answer evaluation")
        count = args.num_prompts or pool_size
        if count > pool_size and getattr(args, "no_oversample", False):
            raise ValueError("Repeating the duplex sample pool conflicts with --no-oversample")
        pool_count = min(count, pool_size)
        pool_args = argparse.Namespace(**vars(args))
        pool_args.duplex_sample_pool_size = None
        pool_args.num_prompts = pool_count
        # Load the source pool once, including OmniInteract's predecoded media.
        # Clear the option so this call cannot recurse again.
        pool = get_samples(pool_args, tokenizer, **kwargs)
        if len(pool) != pool_count:
            raise ValueError(f"Requested {pool_count} distinct duplex samples, but selected {len(pool)}")
        requests = []
        identities = set()
        for index in range(count):
            cycle, offset = divmod(index, len(pool))
            # Repeats can overlap: shared media/options must stay read-only.
            # Prepared media is frozen bytes/tuples; stream cursors and playback
            # state are created separately by each run_omniinteract_case call.
            request = replace(pool[offset], request_id=f"{args.request_id_prefix or ''}{index}")
            if isinstance(request, OmniInteractSampleRequest) and request.omniinteract_case is not None:
                case = request.omniinteract_case
                if cycle:
                    relative = Path(case.video_rel)
                    request.omniinteract_case = replace(
                        case,
                        video_rel=str(relative.with_name(f"{relative.stem}__repeat_{cycle}{relative.suffix}")),
                    )
                output_keys = [
                    (
                        request.omniinteract_case.subset,
                        request.omniinteract_case.video_rel,
                    )
                ]
            elif isinstance(request, OmniDuplexEvalSampleRequest) and request.sample is not None:
                if cycle:
                    request.sample = replace(request.sample, id=f"{request.sample.id}__repeat_{cycle}")
                output_keys = [
                    (request.sample.split, f"{request.sample.id}{suffix}") for suffix in (".json", ".meta.json")
                ]
            else:
                raise TypeError("Duplex sample pool lost its dataset identity")
            if any(key in identities for key in output_keys):
                raise ValueError(f"Repeated duplex output identity would collide: {output_keys}")
            identities.update(output_keys)
            requests.append(request)
        args.num_prompts = len(requests)
        return requests

    if args.dataset_name == "realtime-video":
        return get_realtime_video_samples(args)
    if args.dataset_name in {"ovo-bench", "videomme-streaming"}:
        return get_long_video_samples(args)

    # Daily-Omni: explicit dataset name, or hf + matching path/hf-name
    is_daily_omni = args.dataset_name == "daily-omni" or (
        args.dataset_name == "hf" and _daily_omni_repo_from_args(args) is not None
    )
    is_videomme = args.dataset_name == "videomme" or (
        args.dataset_name == "hf" and _videomme_repo_from_args(args) is not None
    )
    is_wildsong = args.dataset_name == "wildsongbench"
    is_seed_tts = args.dataset_name in (
        "seed-tts",
        "seed-tts-text",
        "seed-tts-design",
        "ttsd",
        "sound-effect",
    )
    is_omniinteract = args.dataset_name == "omniinteract"
    if args.dataset_name == "full-duplex-bench":
        return get_full_duplex_bench_samples(args)
    if args.dataset_name == "omni-duplex-eval":
        return get_duplex_eval_samples(args)
    if args.dataset_name == "c3":
        return get_c3_samples(args)

    if args.dataset_name == "sovbench-o":
        return _get_sovbench_o_samples(args, tokenizer, **kwargs)

    # Check if we need to handle omni-related backends/datasets
    is_omni_backend = args.backend in [
        "openai-chat-omni",
        "openai-audio-speech",
        "music",
        "openai-realtime-duplex",
        "daily-omni",
    ]
    is_omni_dataset = (
        is_daily_omni
        or is_videomme
        or is_seed_tts
        or is_wildsong
        or is_omniinteract
        or args.dataset_name in ("random-mm", "mixed-omni")
    )

    if not is_omni_backend and not is_omni_dataset:
        # Not an omni-related request, delegate to original implementation
        return get_samples_old(args, tokenizer, **kwargs)

    dataset: Any

    # Mixed-Omni: generate i2t + t2i + it2i mixed samples for DTPS evaluation.
    if args.dataset_name == "mixed-omni":
        config_str = getattr(args, "mixed_omni_config", None) or "{}"
        config = json.loads(config_str) if isinstance(config_str, str) else config_str
        seed = getattr(args, "seed", 0)
        samples = generate_mixed_omni_samples(config, seed=seed)
        args.num_prompts = len(samples)
        return samples

    if is_omniinteract:
        dataset_path = getattr(args, "dataset_path", None)
        data_root = None
        dataset_repo = DEFAULT_OMNIINTERACT_REPO
        if dataset_path:
            candidate = Path(dataset_path).expanduser()
            if candidate.exists() or candidate.is_absolute():
                data_root = str(candidate)
            else:
                dataset_repo = str(dataset_path)
        dataset = OmniInteractDataset(
            data_root=data_root,
            dataset_repo=dataset_repo,
            subsets=tuple(getattr(args, "omniinteract_subsets")),
            random_seed=args.seed,
            disable_shuffle=getattr(args, "disable_shuffle", False),
            scenario_tags=tuple(getattr(args, "omniinteract_scenario_tags", None) or ()),
            scenario_focus=bool(getattr(args, "omniinteract_scenario_focus", False)),
            video_list=getattr(args, "omniinteract_video_list", None),
        )
        output_root = Path(getattr(args, "omniinteract_output_dir"))
        evaluation = None
        if bool(getattr(args, "omniinteract_evaluate", False)):
            evaluation_output = getattr(args, "omniinteract_eval_output_dir", None)
            evaluation = OmniInteractEvaluationOptions(
                judge_base_url=str(getattr(args, "omniinteract_judge_base_url", "http://127.0.0.1:8000")),
                judge_model=str(getattr(args, "omniinteract_judge_model", "")),
                judge_api_key=str(getattr(args, "omniinteract_judge_api_key", "EMPTY")),
                judge_timeout_s=float(getattr(args, "omniinteract_judge_timeout_s", 60.0)),
                judge_max_tokens=int(getattr(args, "omniinteract_judge_max_tokens", 512)),
                workers=int(getattr(args, "omniinteract_eval_workers", 8)),
                output_dir=Path(evaluation_output) if evaluation_output else output_root / "evaluation",
                skip_existing=bool(getattr(args, "omniinteract_eval_skip_existing", False)),
            )
        options = OmniInteractSessionOptions(
            output_root=output_root,
            timeout_s=float(getattr(args, "omniinteract_timeout_s")),
            media_timeout_s=float(getattr(args, "omniinteract_media_timeout_s")),
            ref_audio=getattr(args, "omniinteract_ref_audio", None) or None,
            require_response=bool(getattr(args, "omniinteract_require_response")),
            max_video_duration_s=float(getattr(args, "omniinteract_max_video_duration_s")),
            evaluation=evaluation,
            turn_detection=str(getattr(args, "omniinteract_turn_detection", TURN_DETECTION_NONE)),
            instructions=getattr(args, "omniinteract_instructions", None) or None,
        )
        requests = dataset.sample(
            tokenizer,
            args.num_prompts,
            request_id_prefix=args.request_id_prefix,
            options=options,
        )
        if not requests:
            raise ValueError("No OmniInteract sessions were selected")
        from vllm_omni.clients.duplex import reference_audio_data_url

        encoded_ref_audio = reference_audio_data_url(options.ref_audio)
        for request in requests:
            case = request.omniinteract_case
            assert isinstance(request, OmniInteractSampleRequest) and case is not None
            duration, pcm, frames = prepare_media(
                case.video_path,
                VIDEO_FPS,
                timeout_s=options.media_timeout_s,
                max_duration_s=options.max_video_duration_s,
            )
            if not any(frames):
                raise ValueError(f"No video frames were decoded from {case.video_path}")
            request.omniinteract_prepared_input = OmniInteractPreparedInput(
                duration_s=duration,
                pcm16=pcm,
                video_frames=tuple(frames),
                ref_audio_data_url=encoded_ref_audio,
            )
        # Replace OmniInteract's ``0`` (all) with the measured request count.
        args.num_prompts = len(requests)
        return requests

    # Handle Daily-Omni dataset
    if is_daily_omni:
        # Support:
        #   --dataset-name daily-omni [--dataset-path liarliar/Daily-Omni]
        #   --dataset-name daily-omni --daily-omni-qa-json /path/to/qa.json  (offline QA)
        #   --dataset-name hf --dataset-path liarliar/Daily-Omni
        #   --dataset-name hf --hf-name liarliar/Daily-Omni  (dataset-path may be local)

        # Validate backend supports multimodal (video)
        if args.backend not in ["openai-chat-omni", "daily-omni"]:
            raise ValueError(
                f"Daily-Omni dataset requires a multimodal backend that supports video. "
                f"Got backend='{args.backend}'. Please use '--backend openai-chat-omni'"
            )

        # Determine video directory if specified (for local video files)
        video_dir = getattr(args, "daily_omni_video_dir", None)

        # Get HF split (default to "train"; unused when loading from local qa.json)
        dataset_split = getattr(args, "hf_split", None) or "train"

        qa_json = getattr(args, "daily_omni_qa_json", None)
        if isinstance(qa_json, str):
            qa_json = qa_json.strip() or None

        # A local mirror of the dataset repo (plain directory or HF hub cache dir) is used
        # directly: no Hub round-trip, so offline / air-gapped runs work without extra flags.
        local_root: Path | None = None
        if qa_json is None:
            local_root = resolve_daily_omni_local_root(getattr(args, "dataset_path", None)) or (
                resolve_daily_omni_local_root(getattr(args, "hf_name", None))
            )
            if local_root is not None:
                local_qa = daily_omni_local_qa_json(local_root)
                if local_qa is not None:
                    qa_json = str(local_qa)
                    if video_dir is None:
                        video_dir = daily_omni_local_videos_dir(local_root)
                    logger.info("Using local Daily-Omni mirror: root=%s", local_root)
                else:
                    logger.info(
                        "Local Daily-Omni path %s has no qa.json; loading it with `datasets` instead",
                        local_root,
                    )

        if qa_json is not None:
            logger.info(
                "Loading Daily-Omni dataset: qa_json=%s, video_dir=%s (Hub not used for QA)",
                qa_json,
                video_dir,
            )
            dataset = DailyOmniDataset(
                qa_json_path=qa_json,
                dataset_path=None,
                dataset_split=dataset_split,
                random_seed=args.seed,
                video_dir=video_dir,
                input_mode=getattr(args, "daily_omni_input_mode", "all"),
                pack_mode=getattr(args, "daily_omni_pack_mode", "qwen"),
                inline_local_video=getattr(args, "daily_omni_inline_local_video", False),
                trust_remote_code=getattr(args, "trust_remote_code", False),
                disable_shuffle=getattr(args, "disable_shuffle", False),
            )
        else:
            repo_id = _daily_omni_repo_from_args(args)
            if args.dataset_name == "daily-omni":
                if repo_id is None:
                    # Prefer an on-disk copy over the Hub id so offline runs keep working.
                    repo_id = str(local_root) if local_root is not None else _DEFAULT_DAILY_OMNI_REPO
            elif repo_id is None:
                raise ValueError(
                    "Daily-Omni with --dataset-name hf requires "
                    f"--dataset-path {_DEFAULT_DAILY_OMNI_REPO} or "
                    f"--hf-name {_DEFAULT_DAILY_OMNI_REPO}."
                )

            logger.info(
                "Loading Daily-Omni dataset: hf_repo=%s, split=%s, video_dir=%s",
                repo_id,
                dataset_split,
                video_dir,
            )

            dataset = DailyOmniDataset(
                dataset_path=repo_id,
                dataset_split=dataset_split,
                dataset_subset=getattr(args, "hf_subset", None),
                random_seed=args.seed,
                video_dir=video_dir,
                input_mode=getattr(args, "daily_omni_input_mode", "all"),
                pack_mode=getattr(args, "daily_omni_pack_mode", "qwen"),
                inline_local_video=getattr(args, "daily_omni_inline_local_video", False),
                trust_remote_code=getattr(args, "trust_remote_code", False),
                no_stream=getattr(args, "no_stream", False),
                disable_shuffle=getattr(args, "disable_shuffle", False),
            )

        out_len = getattr(args, "output_len", None)
        if out_len is None:
            out_len = getattr(args, "hf_output_len", None)
        if out_len is None:
            out_len = DailyOmniDataset.DEFAULT_OUTPUT_LEN

        input_requests = dataset.sample(
            tokenizer=tokenizer,
            num_requests=args.num_prompts,
            output_len=out_len,
            request_id_prefix=args.request_id_prefix,
            no_oversample=args.no_oversample,
        )
        return input_requests

    if is_videomme:
        if args.backend not in ["openai-chat-omni", "daily-omni"]:
            raise ValueError(
                f"Video-MME dataset requires a multimodal backend that supports video. "
                f"Got backend='{args.backend}'. Please use '--backend openai-chat-omni'"
            )

        # Resolve the source identity here; the dataset owns loading and extraction.
        local_root = resolve_videomme_local_root(getattr(args, "dataset_path", None)) or (
            resolve_videomme_local_root(getattr(args, "hf_name", None))
        )
        source = (
            str(local_root)
            if local_root is not None
            else (_videomme_repo_from_args(args, explicit=args.dataset_name == "videomme") or VIDEOMME_DEFAULT_HF_REPO)
        )
        dataset = VideoMMEDataset(
            parquet_path=getattr(args, "videomme_parquet", None),
            dataset_path=source,
            dataset_split=getattr(args, "hf_split", None) or "test",
            dataset_subset=getattr(args, "hf_subset", None),
            random_seed=args.seed,
            video_dir=getattr(args, "videomme_video_dir", None),
            subtitle_dir=getattr(args, "videomme_subtitle_dir", None),
            pack_mode=getattr(args, "videomme_pack_mode", "minicpm-frames"),
            max_frames=getattr(args, "videomme_max_frames", None),
            duration_filter=getattr(args, "videomme_duration", "all"),
            use_subtitle=getattr(args, "videomme_use_subtitle", False),
            inline_local_video=getattr(args, "videomme_inline_local_video", False),
            trust_remote_code=getattr(args, "trust_remote_code", False),
            no_stream=getattr(args, "no_stream", False),
            disable_shuffle=getattr(args, "disable_shuffle", False),
        )

        out_len = getattr(args, "output_len", None)
        if out_len is None:
            out_len = getattr(args, "hf_output_len", None)
        if out_len is None:
            out_len = VideoMMEDataset.DEFAULT_OUTPUT_LEN

        return dataset.sample(
            tokenizer=tokenizer,
            num_requests=args.num_prompts,
            output_len=out_len,
            request_id_prefix=args.request_id_prefix,
            no_oversample=args.no_oversample,
        )

    if is_seed_tts:
        if args.backend not in (
            "openai-audio-speech",
            "openai-chat-omni",
            "openai-realtime-duplex",
            "openai-realtime-tts",
            "openai-realtime-chat",
        ):
            raise ValueError(
                "Seed-TTS requires --backend openai-audio-speech (POST /v1/audio/speech) or "
                "--backend openai-chat-omni (POST /v1/chat/completions with ref_audio/ref_text), or "
                "--backend openai-realtime-duplex, openai-realtime-tts or openai-realtime-chat "
                "(WebSocket /v1/realtime). "
                f"Got backend={args.backend!r}."
            )
        repo_id = getattr(args, "dataset_path", None) or getattr(args, "hf_name", None)
        if not repo_id:
            raise ValueError(
                "Seed-TTS requires --dataset-path (HF dataset repo id or local directory) or "
                "--hf-name for the Hub dataset id."
            )
        reference_as_input = bool(getattr(args, "seed_tts_reference_as_input", False))
        if reference_as_input and (args.dataset_name != "seed-tts" or args.backend != "openai-realtime-chat"):
            raise ValueError("--seed-tts-reference-as-input requires seed-tts with --backend openai-realtime-chat")
        if args.backend == "openai-realtime-chat" and not reference_as_input:
            raise ValueError("openai-realtime-chat requires --seed-tts-reference-as-input")
        turns_per_session = int(getattr(args, "seed_tts_turns_per_session", 1))
        if turns_per_session > 1 and args.backend not in {
            "openai-realtime-duplex",
            "openai-realtime-tts",
        }:
            raise ValueError(
                f"--seed-tts-turns-per-session > 1 requires a Realtime Seed-TTS backend. Got backend={args.backend!r}."
            )

        _cls_map = {
            "seed-tts": SeedTTSDataset,
            "seed-tts-text": SeedTTSTextDataset,
            "seed-tts-design": SeedTTSDesignDataset,
            "ttsd": TTSDDataset,
            "sound-effect": SoundEffectDataset,
        }
        DatasetCls = _cls_map[args.dataset_name]
        dataset = DatasetCls(
            dataset_path=repo_id,
            random_seed=args.seed,
            locale=getattr(args, "seed_tts_locale", "en"),
            inline_ref_audio=not getattr(args, "seed_tts_file_ref_audio", False),
            seed_tts_root=getattr(args, "seed_tts_root", None),
            system_prompt=getattr(args, "seed_tts_system_prompt", None),
            disable_shuffle=getattr(args, "disable_shuffle", False),
        )
        out_len = getattr(args, "output_len", None)
        if out_len is None:
            out_len = getattr(args, "hf_output_len", None)
        if out_len is None:
            out_len = SeedTTSDataset.DEFAULT_OUTPUT_LEN
        return dataset.sample(
            tokenizer=tokenizer,
            num_requests=args.num_prompts,
            output_len=out_len,
            request_id_prefix=args.request_id_prefix,
            no_oversample=args.no_oversample,
            turns_per_session=turns_per_session,
            reference_as_input=reference_as_input,
        )

    if is_wildsong:
        if args.backend != "music":
            raise ValueError("WildSongBench requires --backend music")
        dataset = WildSongBenchDataset(
            dataset_path=getattr(args, "dataset_path", None),
            dataset_revision=getattr(args, "wildsong_dataset_revision", None),
            candidates_per_prompt=getattr(args, "wildsong_candidates_per_prompt", 1),
            asr_repeats=getattr(args, "wildsong_asr_repeats", 1),
            per_eval=getattr(args, "wildsong_per_eval", False),
            extra_params=getattr(args, "wildsong_extra_params", {}),
            workload_metadata={
                "model": args.model,
                "dataset": str(getattr(args, "dataset_path", None) or "m-a-p/WildSongBench"),
                "dataset_revision": getattr(args, "wildsong_dataset_revision", None),
                "request_seed": (getattr(args, "extra_body", None) or {}).get("seed"),
                "extra_params": getattr(args, "wildsong_extra_params", {}),
                "max_concurrency": args.max_concurrency,
                "num_warmups": args.num_warmups,
            },
            output_dir=getattr(args, "wildsong_output_dir", None),
            random_seed=args.seed,
        )
        if "num_prompts" not in getattr(args, "explicit_keys", ()) or args.num_prompts == 0:
            args.num_prompts = len(dataset.rows)
        return dataset.sample(
            tokenizer=tokenizer,
            num_requests=args.num_prompts,
            request_id_prefix=args.request_id_prefix,
            no_oversample=args.no_oversample,
        )

    # Handle random-mm dataset (Omni's synthetic multimodal dataset)
    if args.dataset_name == "random-mm":
        dataset = OmniRandomMultiModalDataset(random_seed=args.seed, dataset_path=args.dataset_path)
        video_options = {}
        if (video_encode_fps := getattr(args, "random_mm_video_encode_fps", None)) is not None:
            video_options["video_encode_fps"] = video_encode_fps
        input_requests = dataset.sample(
            tokenizer=tokenizer,
            num_requests=args.num_prompts,
            prefix_len=args.random_prefix_len,
            range_ratio=args.random_range_ratio,
            input_len=args.random_input_len,
            output_len=args.random_output_len,
            base_items_per_request=args.random_mm_base_items_per_request,
            limit_mm_per_prompt=args.random_mm_limit_mm_per_prompt,
            num_mm_items_range_ratio=args.random_mm_num_mm_items_range_ratio,
            bucket_config=args.random_mm_bucket_config,
            request_id_prefix=args.request_id_prefix,
            no_oversample=args.no_oversample,
            **video_options,
        )
        return input_requests
    else:
        return get_samples_old(args, tokenizer, **kwargs)


datasets.get_samples = get_samples

_serve_mod = sys.modules.get("vllm.benchmarks.serve")
if _serve_mod is not None:
    setattr(_serve_mod, "get_samples", get_samples)


class AudioStreamDetails(TypedDict):
    sample_rate: int
    channels: int
    sample_width: int
    chunk_arrival_times_s: list[float]
    chunk_sizes_bytes: list[int]
    response_end_s: float | None


@dataclass
class MixRequestFuncInput(RequestFuncInput):
    """Non-slots request input carrying vLLM-Omni per-request metadata.

    ``video_sample`` and ``measured`` stay undeclared: tests branch on ``hasattr``.
    """

    omni_chat_messages: list[dict[str, Any]] | None = None
    mm_position: Literal["first", "last"] | None = None
    seed_tts_row: bool = False
    seed_tts_system_prompt: str | None = None
    seed_tts_speech_extra: dict[str, Any] | None = None
    seed_tts_turns: tuple[SeedTTSTurn, ...] = ()
    seed_tts_utterance_id: str | None = None
    seed_tts_input_audio: str | None = None
    omniinteract_case: OmniInteractCase | None = None
    omniinteract_options: OmniInteractSessionOptions | None = None
    omniinteract_prepared_input: OmniInteractPreparedInput | None = None
    duplex_eval_sample: OmniDuplexEvalSampleRequest | None = None
    c3_sample: C3SampleRequest | None = None
    capture_output_audio: bool = False


@dataclass
class MixRequestFuncOutput(RequestFuncOutput):
    cached_tokens: int | None = None
    timed_out: bool = False
    cancelled_after_timeout: bool = False
    audio_ttfp: float = 0.0
    audio_duration: float = 0.0
    # Request start to receipt of the last non-empty audio payload; None for
    # backends without this request-level clock (e.g. multi-turn duplex).
    audio_latency: float | None = None
    # Client-side arrival gaps between non-empty audio payloads, in seconds.
    audio_chunk_intervals_s: list[float] | None = None
    audio_frames: int = 0
    audio_rtf: float = 0.0
    audio_stream_details: AudioStreamDetails | None = None
    image_count: int = 0
    image_generation_time_ms: float = 0.0
    image_pixels: int = 0
    denoise_step_latency_ms: float = 0.0
    video_duration: float = 0.0
    video_rtf: float = 0.0
    video_frames: int = 0
    video_generation_time_ms: float = 0.0
    peak_memory_mb: float = 0.0
    text_latency: float = 0.0
    tpot_measured: bool = True
    #: Worst-case streaming-audio underrun (wall-clock seconds the player
    #: would have been starved). Populated by the audio-speech backend; ``0.0``
    #: for backends that do not run continuity analysis.
    audio_underrun_s: float = 0.0
    #: Whether the request stayed under the continuity threshold (default
    #: 100 ms). Mirrors ``audio_underrun_s <= threshold``.
    audio_continuity_ok: bool = True
    #: Number of inter-chunk intervals during which the player buffer went
    #: negative.
    audio_underrun_event_count: int = 0
    #: Raw PCM s16le mono at 24 kHz for Seed-TTS WER: from ``/v1/audio/speech`` stream or
    #: resampled export after ``openai-chat-omni`` audio deltas.
    tts_output_pcm_bytes: bytes | None = None
    #: Per-turn 24 kHz mono PCM for grouped Realtime Seed-TTS WER.
    tts_turn_pcm_bytes: list[bytes] | None = None
    #: Per-stage snapshot merged across SSE chunks.
    stage_metrics: dict[str, dict] | None = None
    #: Final duplex snapshots keyed by response key, then stage_id. A response
    #: key may include its request index when response IDs are session-scoped.
    stage_metrics_by_response: dict[str, dict[str, dict[str, object]]] | None = None
    #: Diffusion pipeline profiler timings from response ``stage_durations``
    #: (e.g. diffuse / text_encoder.forward / vae.decode), when present.
    stage_durations: dict[str, float] | None = None
    stage_id: int | None = None
    final_output_type: str | None = None
    duplex_request_metrics: list[dict[str, object]] | None = None
    duplex_session_metrics: dict[str, object] | None = None
    #: Retries before the reported attempt. Diagnostic only: excluded from the
    #: measured latency, but a run that needed them is not silently clean.
    duplex_retries: int = 0
    duplex_admission_retries: int = 0
    duplex_admission_wait_ms: float = 0.0
    #: A rejected duplex backend configuration cannot recover by sending more prompts.
    duplex_fatal_error_code: str | None = None
    #: Terminal OpenAI streaming finish_reason ('stop', 'length', etc.) when reported.
    finish_reason: str | None = None
    #: Assembled audio container bytes captured when ``request_func_input.capture_output_audio`` is set.
    output_audio_bytes: bytes | None = None


_IMAGE_EDITS_EXTRA_BODY_FORM_FIELDS = (
    "negative_prompt",
    "num_inference_steps",
    "guidance_scale",
    "guidance_scale_2",
    "strength",
    "true_cfg_scale",
    "seed",
    "generator_device",
    "lora",
    "layers",
    "resolution",
    "bot_task",
    "sys_type",
    "system_prompt",
    RETURN_STAGE_METRICS_FIELD,
)


def _guess_mime_type(path: str) -> str:
    mime, _ = mimetypes.guess_type(path)
    return mime or "application/octet-stream"


_IMAGE_REFERENCE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".heic", ".heif"})
_VIDEO_REFERENCE_SUFFIXES = frozenset({".mp4", ".mov", ".webm", ".mkv", ".m4v"})


def _string_reference_kind(reference: str) -> str | None:
    """Classify a bare reference string as image, video, or file.

    ``data:image`` / ``data:video`` carry their type in the URL. Bare http(s)
    URLs use the path extension. An existing local path is a file upload, not
    an image or a video URL.
    """
    if reference.startswith("data:image"):
        return "image"
    if reference.startswith("data:video"):
        return "video"
    if reference.startswith(("http://", "https://")):
        suffix = Path(urlparse(reference).path).suffix.lower()
        if suffix in _VIDEO_REFERENCE_SUFFIXES:
            return "video"
        if suffix in _IMAGE_REFERENCE_SUFFIXES:
            return "image"
        return None
    local_path = reference.removeprefix("file://")
    if local_path and os.path.exists(local_path):
        return "file"
    return None


def _iter_image_reference_inputs(value: Any) -> Iterable[Any]:
    """Yield image references from benchmark multimodal content.

    ``random-mm`` image buckets arrive as OpenAI chat parts
    ``{"type": "image_url", "image_url": {"url": ...}}``. Yield
    ``{"image_url": url}`` so the form helper keeps an explicit image type.
    Bare video strings are left for ``_iter_video_reference_inputs``.
    """
    if value is None:
        return
    if isinstance(value, list):
        for item in value:
            yield from _iter_image_reference_inputs(item)
        return
    if not isinstance(value, dict):
        if isinstance(value, str) and _string_reference_kind(value) == "video":
            return
        yield value
        return

    content_type = value.get("type")
    if content_type == "image_url":
        image_url = value.get("image_url")
        if isinstance(image_url, dict):
            url = image_url.get("url")
            if isinstance(url, str) and url:
                yield {"image_url": url}
        elif isinstance(image_url, str) and image_url:
            yield {"image_url": image_url}
        return

    for key in ("image", "images"):
        if key in value:
            yield from _iter_image_reference_inputs(value[key])


def _iter_video_reference_inputs(value: Any) -> Iterable[dict[str, str]]:
    """Yield structured video references from benchmark multimodal content.

    ``random-mm`` video buckets arrive as OpenAI chat parts
    ``{"type": "video_url", "video_url": {"url": ...}}``, or as a bare
    ``data:video`` / video http(s) string. Yield ``{"video_url": url}`` so the
    form helper keeps the video branch.
    """
    if value is None:
        return
    if isinstance(value, list):
        for item in value:
            yield from _iter_video_reference_inputs(item)
        return
    if not isinstance(value, dict):
        if isinstance(value, str) and _string_reference_kind(value) == "video":
            yield {"video_url": value}
        return

    if value.get("type") == "video_url":
        video_url = value.get("video_url")
        if isinstance(video_url, dict):
            url = video_url.get("url")
            if isinstance(url, str) and url:
                yield {"video_url": url}
        elif isinstance(video_url, str) and video_url:
            yield {"video_url": video_url}
        return

    for key in ("video", "videos"):
        if key in value:
            yield from _iter_video_reference_inputs(value[key])


def _add_image_edit_input_to_form(form: aiohttp.FormData, image_input: Any, *, inline_as_file: bool = True) -> None:
    if isinstance(image_input, dict) and "bytes" in image_input:
        form.add_field(
            "image",
            image_input["bytes"],
            filename="benchmark.png",
            content_type="image/png",
        )
        return

    if isinstance(image_input, Mapping) and _is_structured_image_reference(image_input):
        image_url = image_input.get("image_url")
        if isinstance(image_url, str) and image_url:
            _add_image_edit_input_to_form(form, image_url, inline_as_file=inline_as_file)
            return

    if isinstance(image_input, str):
        if inline_as_file and image_input.startswith("data:image"):
            header, separator, payload = image_input.partition(",")
            if not separator or not header.lower().endswith(";base64"):
                raise ValueError("Image edit data URL must be base64 encoded")
            mime = header.removeprefix("data:").split(";", 1)[0]
            suffix = mimetypes.guess_extension(mime) or ".bin"
            form.add_field(
                "image",
                base64.b64decode(payload, validate=True),
                filename=f"benchmark{suffix}",
                content_type=mime,
            )
            return
        if image_input.startswith(("data:image", "http://", "https://")):
            form.add_field("url", image_input)
            return
        local_path = image_input.removeprefix("file://")
        if os.path.exists(local_path):
            with open(local_path, "rb") as f:
                image_bytes = f.read()
            form.add_field(
                "image",
                image_bytes,
                filename=os.path.basename(local_path),
                content_type=_guess_mime_type(local_path),
            )
            return

    raise ValueError(f"Unsupported image edit input: {type(image_input).__name__}")


def _add_image_edit_extra_body_to_form(form: aiohttp.FormData, extra_body: dict[str, Any]) -> None:
    for key in _IMAGE_EDITS_EXTRA_BODY_FORM_FIELDS:
        value = extra_body.get(key)
        if value is None:
            continue
        if isinstance(value, (dict, list)):
            form.add_field(key, json.dumps(value))
        else:
            form.add_field(key, str(value))


def _extract_output_tokens_from_metrics(metrics: dict[str, Any]) -> int | None:
    top_level_tokens = coerce_positive_int_scalar(metrics.get(defs.NUM_TOKENS_OUT))
    if top_level_tokens is not None:
        return top_level_tokens

    stage_snapshot = metrics.get("stage_metrics")
    if not isinstance(stage_snapshot, dict):
        return None

    fallback_tokens: list[int] = []
    for info in stage_snapshot.values():
        if not isinstance(info, dict):
            continue
        num_tokens_out = coerce_positive_int_scalar(info.get(defs.NUM_TOKENS_OUT))
        if num_tokens_out is None:
            continue
        if info.get("final_output_type") == "text" or info.get("output_unit_type") == "token":
            return num_tokens_out
        fallback_tokens.append(num_tokens_out)
    return max(fallback_tokens, default=None)


def _apply_usage_to_output(output: MixRequestFuncOutput, usage: dict[str, Any]) -> int | None:
    """Apply OpenAI ``usage`` fields to the benchmark output."""
    prompt_details = usage.get("prompt_tokens_details")
    if isinstance(prompt_details, dict):
        cached_tokens = prompt_details.get("cached_tokens")
        if isinstance(cached_tokens, int) and cached_tokens >= 0:
            output.cached_tokens = cached_tokens
    if (pt := coerce_positive_int_scalar(usage.get("prompt_tokens"))) is not None:
        output.prompt_len = pt
    completion_tokens = coerce_positive_int_scalar(usage.get("completion_tokens"))
    if completion_tokens is not None:
        output.output_tokens = max(int(output.output_tokens or 0), completion_tokens)
    return completion_tokens


def _resolve_token_delta_from_usage(
    completion_tokens: int | None,
    completion_tokens_seen: int,
) -> tuple[int, int]:
    if completion_tokens is None or completion_tokens <= completion_tokens_seen:
        return 0, completion_tokens_seen
    delta = completion_tokens - completion_tokens_seen
    return delta, completion_tokens


def _record_text_token_stream_intervals(
    output: MixRequestFuncOutput,
    *,
    timestamp: float,
    start_time: float,
    token_delta: int,
    most_recent_timestamp: float,
) -> float:
    """Record TTFT/ITL for ``token_delta`` newly generated text tokens."""
    if token_delta <= 0:
        return most_recent_timestamp

    if output.ttft == 0.0:
        output.ttft = timestamp - start_time
        output.text_latency = timestamp - start_time
        most_recent_timestamp = timestamp
        if token_delta > 1:
            output.itl.extend([0.0] * (token_delta - 1))
        return most_recent_timestamp

    interval = max(timestamp - most_recent_timestamp, 0.0)
    per_token = interval / token_delta
    output.itl.extend([per_token] * token_delta)
    output.text_latency = timestamp - start_time
    return timestamp


def _update_output_stage_metrics_from_payload(
    output: MixRequestFuncOutput,
    data: Mapping[str, object],
    *,
    update_output_tokens: bool = True,
) -> None:
    metrics = data.get("metrics")
    if not isinstance(metrics, dict):
        return
    if update_output_tokens:
        if (num_tokens_out := _extract_output_tokens_from_metrics(metrics)) is not None:
            output.output_tokens = max(int(output.output_tokens or 0), num_tokens_out)
    if isinstance(sid := metrics.get("stage_id"), int):
        output.stage_id = sid
    if isinstance(final_output_type := metrics.get("final_output_type"), str):
        output.final_output_type = final_output_type
    stage_snapshot = metrics.get("stage_metrics")
    if isinstance(stage_snapshot, dict):
        if output.stage_metrics is None:
            output.stage_metrics = {}
        output.stage_metrics.update(stage_snapshot)


# Per-request stage fields persisted in benchmark results. Full snapshots carry
# per-token latency lists, which would inflate every chat-omni result file.
_REQUEST_STAGE_METRIC_FIELDS = (
    defs.NUM_TOKENS_OUT,
    "finish_reason",
    defs.AUDIO_FRAMES,
    f"{defs.AUDIO_DURATION}_s",
    defs.STAGE_GEN_TIME_MS,
    "rx_transfer_bytes",
    "rx_decode_time_ms",
    "rx_in_flight_time_ms",
    defs.SCHEDULER_QUEUE_WAIT_MS,
    defs.VLLM_QUEUED_MS,
    defs.VLLM_PREFILL_MS,
    defs.VLLM_DECODE_MS,
    defs.VLLM_NUM_PREEMPTIONS,
    defs.ORCHESTRATOR_DISPATCH_WAIT_MS,
    defs.ORCHESTRATOR_DISPATCH_WAIT_MAX_MS,
    defs.ORCHESTRATOR_DISPATCH_BATCHES,
    "pipeline_timings",
    defs.ORCHESTRATOR_SNAPSHOT,
)


def _compact_request_stage_metrics(snapshot: object) -> dict[str, dict] | None:
    """Keep bounded workload and latency diagnostics; empty snapshots become None."""
    if not isinstance(snapshot, dict) or not snapshot:
        return None
    compacted = {}
    for stage, metrics in snapshot.items():
        if not isinstance(metrics, dict):
            continue
        stage_metrics = {field: metrics[field] for field in _REQUEST_STAGE_METRIC_FIELDS if field in metrics}
        if stage_metrics:
            compacted[stage] = stage_metrics
    return compacted or None


def _apply_chat_stage0_token_timings(output: MixRequestFuncOutput) -> bool:
    """Apply native Stage 0 timings from a chat response snapshot."""
    stage_metrics = output.stage_metrics
    if not isinstance(stage_metrics, dict):
        return False
    stage0 = stage_metrics.get("0")
    if not isinstance(stage0, dict):
        return False

    output_tokens = coerce_positive_int_scalar(stage0.get(defs.NUM_TOKENS_OUT))
    expected_output_tokens = coerce_positive_int_scalar(output.output_tokens)
    if output_tokens is None or expected_output_tokens is None or output_tokens != expected_output_tokens:
        return False

    return _apply_stage0_token_timings(
        output,
        [
            {
                "output_token_count": output_tokens,
                "itls_ms": stage0.get(defs.VLLM_ITLS_MS),
                "tpot_ms": stage0.get(defs.VLLM_TPOT_MS),
            }
        ],
        expected_output_tokens=expected_output_tokens,
    )


def _peak_memory_mb_from_payload(data: Mapping[str, object]) -> float:
    peak_memory_mb = coerce_positive_float_scalar(data.get(defs.PEAK_MEMORY_MB))
    if peak_memory_mb is not None:
        return peak_memory_mb

    for key in ("metrics", "usage"):
        nested = data.get(key)
        if isinstance(nested, dict):
            peak_memory_mb = coerce_positive_float_scalar(nested.get(defs.PEAK_MEMORY_MB))
            if peak_memory_mb is not None:
                return peak_memory_mb

    response_data = data.get("data")
    if isinstance(response_data, list):
        for item in response_data:
            if isinstance(item, dict):
                peak_memory_mb = coerce_positive_float_scalar(item.get(defs.PEAK_MEMORY_MB))
                if peak_memory_mb is not None:
                    return peak_memory_mb

    choices = data.get("choices")
    if isinstance(choices, list):
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            contents = []
            message = choice.get("message")
            if isinstance(message, dict):
                contents.append(message.get("content"))
            delta = choice.get("delta")
            if isinstance(delta, dict):
                contents.append(delta.get("content"))
            for content in contents:
                if isinstance(content, list):
                    for item in content:
                        if isinstance(item, dict):
                            peak_memory_mb = coerce_positive_float_scalar(item.get(defs.PEAK_MEMORY_MB))
                            if peak_memory_mb is not None:
                                return peak_memory_mb
    return 0.0


def _update_output_peak_memory_from_payload(output: MixRequestFuncOutput, data: Mapping[str, object]) -> None:
    peak_memory_mb = _peak_memory_mb_from_payload(data)
    if peak_memory_mb > output.peak_memory_mb:
        output.peak_memory_mb = peak_memory_mb


def _coerce_stage_durations_dict(raw: object) -> dict[str, float] | None:
    """Normalize a stage_durations mapping to ``dict[str, float]``."""
    if not isinstance(raw, dict) or not raw:
        return None
    coerced: dict[str, float] = {}
    for key, value in raw.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
            continue
        coerced[str(key)] = float(value)
    return coerced or None


def _extract_stage_durations_from_payload(
    data: Mapping[str, object],
) -> dict[str, float] | None:
    """Pull pipeline profiler timings from video/image/chat response shapes."""
    found = _coerce_stage_durations_dict(data.get("stage_durations"))
    if found:
        return found

    metrics = data.get("metrics")
    if isinstance(metrics, dict):
        found = _coerce_stage_durations_dict(metrics.get("stage_durations"))
        if found:
            return found

    response_data = data.get("data")
    if isinstance(response_data, list):
        for item in response_data:
            if isinstance(item, dict):
                found = _coerce_stage_durations_dict(item.get("stage_durations"))
                if found:
                    return found

    choices = data.get("choices")
    if isinstance(choices, list):
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            for message_key in ("message", "delta"):
                message = choice.get(message_key)
                if not isinstance(message, dict):
                    continue
                content = message.get("content")
                if isinstance(content, list):
                    for item in content:
                        if isinstance(item, dict):
                            found = _coerce_stage_durations_dict(item.get("stage_durations"))
                            if found:
                                return found
                elif isinstance(content, dict):
                    found = _coerce_stage_durations_dict(content.get("stage_durations"))
                    if found:
                        return found
    return None


def _update_output_stage_durations_from_payload(output: MixRequestFuncOutput, data: Mapping[str, object]) -> None:
    """Persist the full profiler ``stage_durations`` map when the response has one."""
    found = _extract_stage_durations_from_payload(data)
    if found:
        output.stage_durations = found


def _image_metrics_from_stage_metrics(metrics: object) -> tuple[int, float, int, float]:
    if not isinstance(metrics, dict):
        return 0, 0.0, 0, 0.0
    stage_snapshot = metrics.get("stage_metrics")
    if not isinstance(stage_snapshot, dict):
        return 0, 0.0, 0, 0.0
    image_count = 0
    image_generation_ms = 0.0
    image_pixels = 0
    denoise_step_latency_ms = 0.0
    for info in stage_snapshot.values():
        if not isinstance(info, dict):
            continue
        final_output_type = info.get("final_output_type")
        output_unit_type = info.get("output_unit_type")
        if final_output_type not in {"image", "images"} and output_unit_type != "image":
            continue
        image_count += int(info.get(defs.OUTPUT_UNIT_COUNT) or 0)
        image_generation_ms += float(info.get(defs.STAGE_GEN_TIME_MS) or 0.0)
        image_pixels += int(info.get(defs.IMAGE_PIXELS) or 0)
        denoise_step_latency_ms = max(
            denoise_step_latency_ms,
            float(info.get(defs.DENOISE_STEP_LATENCY_MS) or 0.0),
        )
    return image_count, image_generation_ms, image_pixels, denoise_step_latency_ms


def _image_generation_ms_from_content(content: object) -> float:
    if not isinstance(content, list):
        return 0.0
    for item in content:
        if not isinstance(item, dict):
            continue
        stage_durations = item.get("stage_durations")
        if not isinstance(stage_durations, dict):
            continue
        gen_values = [
            float(value)
            for key, value in stage_durations.items()
            if str(key).endswith("_gen_ms") and isinstance(value, (int, float))
        ]
        if gen_values:
            return max(gen_values)
    return 0.0


def _image_info_from_response_data(content: object) -> tuple[int, int]:
    if not isinstance(content, list):
        return 0, 0
    image_count = 0
    total_pixels = 0
    for item in content:
        if not isinstance(item, dict):
            continue
        b64_json = item.get("b64_json")
        if not isinstance(b64_json, str) or not b64_json:
            continue
        try:
            with Image.open(io.BytesIO(base64.b64decode(b64_json, validate=True))) as img:
                width, height = img.size
                img.verify()
                image_count += 1
                total_pixels += int(width) * int(height)
        except Exception:
            logger.debug("Failed to decode generated image payload", exc_info=True)
    return image_count, total_pixels


def _apply_image_metrics_from_payload(output: MixRequestFuncOutput, data: Mapping[str, object]) -> int:
    """Populate image benchmark fields from an OpenAI-compatible image payload."""
    _update_output_stage_metrics_from_payload(output, data, update_output_tokens=False)
    _update_output_peak_memory_from_payload(output, data)
    _update_output_stage_durations_from_payload(output, data)

    payload_image_count = 0
    response_data = data.get("data")
    if isinstance(response_data, list):
        payload_image_count, content_image_pixels = _image_info_from_response_data(response_data)
        output.image_count = max(output.image_count, payload_image_count)
        content_image_ms = _image_generation_ms_from_content(response_data)
        if content_image_ms > 0:
            output.image_generation_time_ms = max(output.image_generation_time_ms, content_image_ms)
        if content_image_pixels > 0:
            output.image_pixels = max(output.image_pixels, content_image_pixels)

    (
        metrics_image_count,
        metrics_image_ms,
        metrics_image_pixels,
        metrics_denoise_step_ms,
    ) = _image_metrics_from_stage_metrics(data.get("metrics"))
    if metrics_image_count > output.image_count:
        output.image_count = metrics_image_count
    if metrics_image_ms > output.image_generation_time_ms:
        output.image_generation_time_ms = metrics_image_ms
    if metrics_image_pixels > output.image_pixels:
        output.image_pixels = metrics_image_pixels
    if metrics_denoise_step_ms > output.denoise_step_latency_ms:
        output.denoise_step_latency_ms = metrics_denoise_step_ms
    return payload_image_count


_VIDEO_FORM_FIELDS = (
    "seconds",
    "num_frames",
    "fps",
    "num_inference_steps",
    "seed",
    "negative_prompt",
    "guidance_scale",
    "guidance_scale_2",
    "boundary_ratio",
    "flow_shift",
    "true_cfg_scale",
    "generate_sound",
    "sound_duration",
    "enable_frame_interpolation",
    "frame_interpolation_exp",
    "frame_interpolation_scale",
    "frame_interpolation_model_path",
    "lora",
    "extra_params",
)


def _video_generation_ms_from_stage_durations(stage_durations: object) -> float:
    if not isinstance(stage_durations, dict):
        return 0.0
    gen_values = [
        float(value)
        for key, value in stage_durations.items()
        if str(key).endswith("_gen_ms") and isinstance(value, (int, float))
    ]
    return max(gen_values) if gen_values else 0.0


def _video_duration_from_payload(data: Mapping[str, object], request_body: Mapping[str, object]) -> float:
    duration_s = coerce_positive_float_scalar(data.get("duration_s"))
    if duration_s is not None and duration_s > 0:
        return duration_s

    num_frames = coerce_positive_float_scalar(data.get("num_frames"))
    fps = coerce_positive_float_scalar(data.get("fps"))
    if num_frames is not None and fps is not None and num_frames > 0 and fps > 0:
        return num_frames / fps

    seconds = coerce_positive_float_scalar(request_body.get("seconds"))
    if seconds is not None and seconds > 0:
        return seconds

    num_frames = coerce_positive_float_scalar(request_body.get("num_frames"))
    fps = coerce_positive_float_scalar(request_body.get("fps"))
    if num_frames is not None and fps is not None and num_frames > 0 and fps > 0:
        return num_frames / fps

    return 0.0


def _video_frames_from_payload(data: Mapping[str, object], request_body: Mapping[str, object]) -> int:
    for key in ("num_frames", "video_frames", "frames"):
        value = data.get(key)
        if isinstance(value, list):
            return len(value)
        num_frames = coerce_positive_int_scalar(value)
        if num_frames is not None:
            return num_frames

    duration_s = coerce_positive_float_scalar(data.get("duration_s"))
    fps = coerce_positive_float_scalar(data.get("fps"))
    if duration_s is not None and fps is not None and duration_s > 0 and fps > 0:
        return int(round(duration_s * fps))

    num_frames = coerce_positive_int_scalar(request_body.get("num_frames"))
    if num_frames is not None:
        return num_frames

    seconds = coerce_positive_float_scalar(request_body.get("seconds"))
    fps = coerce_positive_float_scalar(request_body.get("fps"))
    if seconds is not None and fps is not None and seconds > 0 and fps > 0:
        return int(round(seconds * fps))

    return 0


def _is_structured_image_reference(reference: Mapping[str, object]) -> bool:
    """True for API image_reference objects ({"image_url": "..."})."""
    image_url = reference.get("image_url")
    return isinstance(image_url, str) and bool(image_url)


def _is_structured_video_reference(reference: Mapping[str, object]) -> bool:
    """True for API video_reference objects ({"video_url": "..."})."""
    video_url = reference.get("video_url")
    return isinstance(video_url, str) and bool(video_url)


_VIDEO_REFERENCE_JSON_MAX_BYTES = 1024 * 1024


def _data_video_json_exceeds_text_limit(video_url: str) -> bool:
    """True when a data:video URL would exceed the ~1MB multipart text-part limit."""
    if not video_url.startswith("data:video"):
        return False
    encoded = json.dumps({"video_url": video_url}).encode("utf-8")
    return len(encoded) > _VIDEO_REFERENCE_JSON_MAX_BYTES


def _add_data_video_upload(form: aiohttp.FormData, video_url: str) -> bool:
    """Upload one inline video as ``input_references`` instead of a JSON text part."""
    header, _, payload = video_url.partition(",")
    if not payload:
        raise ValueError(f"Unsupported video data URL: {video_url[:64]!r}")
    try:
        video_bytes = base64.b64decode(payload)
    except (ValueError, TypeError) as exc:
        raise ValueError("video data URL is not valid base64") from exc
    mime = header[len("data:") :].split(";", 1)[0] or "video/mp4"
    suffix = ".mp4" if mime.endswith("mp4") else ".bin"
    form.add_field(
        "input_references",
        video_bytes,
        filename=f"benchmark-reference{suffix}",
        content_type=mime,
    )
    return True


def _file_bytes_as_data_url(raw: bytes, mime: str) -> str:
    encoded = base64.b64encode(raw).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def _image_reference_json_value(reference: object) -> object:
    """Turn an image file into a JSON ``image_reference`` when it must share a form.

    ``input_reference`` cannot be combined with ``video_reference``. Image URLs
    stay URLs. Upload bytes and local image files become ``data:image`` URLs.
    """
    if isinstance(reference, Mapping) and "bytes" in reference and not _is_structured_image_reference(reference):
        raw = reference["bytes"]
        if not isinstance(raw, (bytes, bytearray)):
            raise ValueError(f"image reference bytes must be bytes (got {type(raw).__name__}).")
        content_type = reference.get("content_type", "image/png")
        if not isinstance(content_type, str) or not content_type.startswith("image/"):
            content_type = "image/png"
        return {"image_url": _file_bytes_as_data_url(bytes(raw), content_type.split(";", 1)[0])}
    if isinstance(reference, str):
        kind = _string_reference_kind(reference)
        if kind == "image":
            return {"image_url": reference}
        if kind == "file":
            local_path = reference.removeprefix("file://")
            mime = _guess_mime_type(local_path)
            if not mime.startswith("image/"):
                mime = "image/png"
            with open(local_path, "rb") as handle:
                return {"image_url": _file_bytes_as_data_url(handle.read(), mime)}
    return reference


def _video_reference_json_value(reference: object) -> object:
    """Turn a video file into a JSON ``video_reference`` when it must share a form.

    ``input_reference`` cannot be combined with ``image_reference``. Video URLs
    stay URLs. Local video files become ``data:video`` URLs.
    """
    if isinstance(reference, Mapping) and "bytes" in reference and not _is_structured_video_reference(reference):
        raw = reference["bytes"]
        if not isinstance(raw, (bytes, bytearray)):
            raise ValueError(f"video reference bytes must be bytes (got {type(raw).__name__}).")
        content_type = reference.get("content_type", "video/mp4")
        if not isinstance(content_type, str) or not content_type.startswith("video/"):
            content_type = "video/mp4"
        return {"video_url": _file_bytes_as_data_url(bytes(raw), content_type.split(";", 1)[0])}
    if isinstance(reference, str):
        kind = _string_reference_kind(reference)
        if kind == "video":
            return {"video_url": reference}
        if kind == "file":
            local_path = reference.removeprefix("file://")
            mime = _guess_mime_type(local_path)
            if not mime.startswith("video/"):
                mime = "video/mp4"
            with open(local_path, "rb") as handle:
                return {"video_url": _file_bytes_as_data_url(handle.read(), mime)}
    return reference


def _add_video_reference_to_form(
    form: aiohttp.FormData,
    reference: object,
    *,
    upload_inline_video: bool = True,
) -> bool:
    """Encode one reference: image URL, video URL, or file upload.

    Image URLs use ``image_reference``. Video URLs use ``video_reference``.
    A lone ``data:video`` whose JSON text exceeds 1MB is uploaded as
    ``input_references``. Local paths and raw bytes use ``input_reference``.
    ``upload_inline_video`` must be false when an image is on the same form:
    ``input_references`` cannot be combined with ``image_reference``.
    """
    candidates = reference if isinstance(reference, list) else [reference]
    for item in candidates:
        if isinstance(item, Mapping):
            file_id = item.get("file_id")
            if isinstance(file_id, str) and file_id:
                raise ValueError("file_id is not supported yet")
    if isinstance(reference, dict) and "bytes" in reference:
        form.add_field(
            "input_reference",
            reference["bytes"],
            filename="benchmark-reference",
            content_type=reference.get("content_type", "application/octet-stream"),
        )
        return True

    if isinstance(reference, Mapping) and _is_structured_image_reference(reference):
        form.add_field("image_reference", json.dumps(dict(reference)))
        return True

    if isinstance(reference, Mapping) and _is_structured_video_reference(reference):
        video_url = reference.get("video_url")
        if upload_inline_video and isinstance(video_url, str) and _data_video_json_exceeds_text_limit(video_url):
            return _add_data_video_upload(form, video_url)
        form.add_field("video_reference", json.dumps(dict(reference)))
        return True

    if isinstance(reference, list):
        if reference and all(isinstance(item, Mapping) and _is_structured_image_reference(item) for item in reference):
            form.add_field("image_reference", json.dumps([dict(item) for item in reference]))
            return True
        if reference and all(isinstance(item, Mapping) and _is_structured_video_reference(item) for item in reference):
            form.add_field("video_reference", json.dumps([dict(item) for item in reference]))
            return True
        raise ValueError(
            "Unsupported reference list; expected non-empty list of "
            '{"image_url": "..."} or {"video_url": "..."} objects.'
        )

    if isinstance(reference, str):
        kind = _string_reference_kind(reference)
        if kind == "image":
            form.add_field("image_reference", json.dumps({"image_url": reference}))
            return True
        if kind == "video":
            if upload_inline_video and _data_video_json_exceeds_text_limit(reference):
                return _add_data_video_upload(form, reference)
            form.add_field("video_reference", json.dumps({"video_url": reference}))
            return True
        if kind == "file":
            local_path = reference.removeprefix("file://")
            with open(local_path, "rb") as handle:
                reference_bytes = handle.read()
            form.add_field(
                "input_reference",
                reference_bytes,
                filename=os.path.basename(local_path),
                content_type=_guess_mime_type(local_path),
            )
            return True
        if reference.startswith(("http://", "https://")):
            raise ValueError(
                "Bare http(s) reference needs an image or video extension "
                f"({', '.join(sorted(_IMAGE_REFERENCE_SUFFIXES | _VIDEO_REFERENCE_SUFFIXES))}); "
                f"got {reference!r}."
            )
        raise ValueError(f"Unsupported reference path or URL: {reference!r}")

    raise ValueError(
        "Unsupported reference; expected image URL, video URL, upload bytes, or a local file "
        f"(got {type(reference).__name__})."
    )


def _add_combined_video_form_references(
    form: aiohttp.FormData,
    multi_modal_content: Any,
    extra_body: Mapping[str, Any] | None = None,
) -> None:
    """Serialize image and video refs using a server-accepted field pair.

    Alone, each reference uses its own field: image URL → ``image_reference``,
    video URL → ``video_reference``, file → ``input_reference``. A lone inline
    video whose JSON text exceeds 1MB is uploaded as ``input_references``.
    Together, that upload cannot be combined with ``image_reference``, so both
    sides stay on the JSON fields. A file paired with the other media is rewritten
    as a data URL of the matching type.
    """
    extra_body = extra_body or {}
    image_refs = list(_iter_image_reference_inputs(multi_modal_content))
    video_refs = list(_iter_video_reference_inputs(multi_modal_content))
    if not image_refs and extra_body.get("image_reference") is not None:
        image_refs = [extra_body["image_reference"]]
    if not video_refs and extra_body.get("video_reference") is not None:
        video_refs = [extra_body["video_reference"]]

    if image_refs and video_refs:
        for raw in (image_refs[0], video_refs[0]):
            candidates = raw if isinstance(raw, list) else [raw]
            for item in candidates:
                if isinstance(item, Mapping):
                    file_id = item.get("file_id")
                    if isinstance(file_id, str) and file_id:
                        raise ValueError("file_id is not supported yet")
        _add_video_reference_to_form(form, _image_reference_json_value(image_refs[0]))
        _add_video_reference_to_form(
            form,
            _video_reference_json_value(video_refs[0]),
            upload_inline_video=False,
        )
        return

    if image_refs:
        _add_video_reference_to_form(form, image_refs[0])
    if video_refs:
        _add_video_reference_to_form(form, video_refs[0])


def _add_video_extra_body_to_form(
    form: aiohttp.FormData,
    extra_body: Mapping[str, object],
    request_body: Mapping[str, object],
) -> None:
    for key in _VIDEO_FORM_FIELDS:
        value = request_body.get(key)
        if value is None:
            continue
        if isinstance(value, (dict, list)):
            form.add_field(key, json.dumps(value))
        else:
            form.add_field(key, str(value))

    reserved = {
        "model",
        "prompt",
        "size",
        "width",
        "height",
        "poll_interval_s",
        "poll_timeout_s",
        # Handled only by _add_video_reference_to_form (upload / JSON image_url / video_url).
        "image_reference",
        "video_reference",
        "input_reference",
        "input_references",
        *_VIDEO_FORM_FIELDS,
    }
    for key, value in extra_body.items():
        if key in reserved or value is None:
            continue
        if isinstance(value, (dict, list)):
            form.add_field(key, json.dumps(value))
        else:
            form.add_field(key, str(value))


def _apply_video_metrics_from_payload(
    output: MixRequestFuncOutput,
    data: Mapping[str, object],
    request_body: Mapping[str, object],
) -> None:
    output.video_duration = _video_duration_from_payload(data, request_body)
    output.video_frames = _video_frames_from_payload(data, request_body)
    _update_output_stage_metrics_from_payload(output, data, update_output_tokens=False)
    _update_output_peak_memory_from_payload(output, data)
    _update_output_stage_durations_from_payload(output, data)

    stage_durations = output.stage_durations if output.stage_durations is not None else data.get("stage_durations")
    stage_gen_ms = _video_generation_ms_from_stage_durations(stage_durations)
    if stage_gen_ms <= 0:
        inference_time_s = coerce_positive_float_scalar(data.get("inference_time_s"))
        if inference_time_s is not None and inference_time_s > 0:
            stage_gen_ms = inference_time_s * 1000.0
    output.video_generation_time_ms = max(output.video_generation_time_ms, stage_gen_ms)
    if output.video_duration <= 0:
        return
    # Prefer server-reported generation time so RTF is independent of client
    # poll_interval_s sleep/overshoot baked into output.latency.
    generation_s = output.video_generation_time_ms / 1000.0
    if generation_s > 0:
        output.video_rtf = generation_s / output.video_duration
    elif output.latency > 0:
        output.video_rtf = output.latency / output.video_duration


def _is_retryable_omni_error(error: object) -> bool:
    return isinstance(error, dict) and error.get("type") == "ServiceUnavailableError" and error.get("code") == 503


def _read_chat_wav_chunk(data: bytes) -> tuple[tuple[int, int, int], bytes]:
    with wave.open(io.BytesIO(data), "rb") as reader:
        params = reader.getnchannels(), reader.getsampwidth(), reader.getframerate()
        return params, reader.readframes(reader.getnframes())


async def async_request_openai_chat_omni_completions(
    request_func_input: RequestFuncInput,
    session: aiohttp.ClientSession,
    pbar: tqdm | None = None,
    mm_position: Literal["first", "last"] = "last",
) -> MixRequestFuncOutput:
    api_url = request_func_input.api_url
    _validate_api_url(api_url, "OpenAI Chat Completions API", "chat/completions")

    omni_messages = getattr(request_func_input, "omni_chat_messages", None)
    if omni_messages is not None:
        messages_payload = omni_messages
    else:
        effective_mm_position = getattr(request_func_input, "mm_position", mm_position)
        content = _get_chat_content(request_func_input, mm_position=effective_mm_position)
        messages_payload = [{"role": "user", "content": content}]

    payload = {
        "model": request_func_input.model_name if request_func_input.model_name else request_func_input.model,
        "messages": messages_payload,
        "temperature": 0.0,
        "max_tokens": request_func_input.output_len,
        "stream": True,
        "stream_options": {
            "include_usage": True,
            # Per-chunk completion_tokens lets _resolve_token_delta_from_usage
            # compute the exact token count for each SSE flush.  Without this,
            # one SSE chunk can carry multiple tokens (asyncio coalescing), so
            # len(itl)+1 < actual_tokens and ITL measures per-chunk latency
            # (~1.74× tokens_per_chunk) rather than true per-token latency.
            # NOTE: the vLLM StreamOptions field is "continuous_usage_stats",
            # NOT "include_continuous_usage".
            "continuous_usage_stats": True,
        },
    }
    _update_payload_common(payload, request_func_input)
    # Seed-TTS via chat: voice-clone fields live on the body; ensure audio is streamed.
    if getattr(request_func_input, "seed_tts_row", False):
        if payload.get("modalities") is None:
            payload["modalities"] = ["text", "audio"]

    response_format = payload.get("response_format", "wav")
    if response_format == "pcm":
        raise ValueError(
            "pcm response format is not supported yet. \
        Please use other formats like wav, mp3, etc. instead."
        )

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}",
    }
    _update_headers_common(headers, request_func_input)

    output = MixRequestFuncOutput()
    output.prompt_len = request_func_input.prompt_len
    max_retries = 3
    retry_delay = 0.1
    st = time.perf_counter()
    output.start_time = st
    for attempt in range(max_retries + 1):
        # Reset per-attempt state so that retries do not mix partial
        # outputs or metrics from previous attempts.
        generated_text = ""
        # For wav responses, accumulate decoded PCM bytes per chunk
        # to avoid repeated decode/concat.
        wav_pcm_buffer = bytearray()
        capture_packets = CAPTURE_AUDIO_STREAM_DETAILS.get()
        packet_times: list[float] = []
        packet_sizes: list[int] = []
        output.audio_stream_details = None
        output.cached_tokens = None
        wav_audio_params: tuple[int, int, int] | None = None
        streaming_wav = False
        wav_inconsistent_chunk_count = 0
        first_inconsistent_wav_params: tuple[int, int, int] | None = None
        # For non-wav responses, accumulate encoded bytes then decode once.
        audio_bytes_buffer = bytearray()
        most_recent_timestamp = st
        timestamp = st
        output.itl = []
        output.generated_text = ""
        output.ttft = 0.0
        output.audio_ttfp = 0.0
        output.audio_duration = 0.0
        output.audio_latency = None
        output.audio_chunk_intervals_s = None
        output.audio_frames = 0
        output.audio_rtf = 0.0
        output.text_latency = 0.0
        output.output_tokens = 0
        output.error = ""
        output.success = False
        output.timed_out = False
        output.cancelled_after_timeout = False
        output.stage_metrics = {}
        output.stage_id = None
        output.final_output_type = None
        output.image_count = 0
        output.image_generation_time_ms = 0.0
        output.image_pixels = 0
        output.denoise_step_latency_ms = 0.0
        output.peak_memory_mb = 0.0
        output.stage_durations = None
        output.finish_reason = None
        output.output_audio_bytes = None
        completion_tokens_seen = 0
        streaming_error_received = False
        streaming_errors_retryable = True
        retryable_response = False
        response_output_received = False
        try:
            async with session.post(url=api_url, json=payload, headers=headers) as response:
                if response.status == 200:
                    handler = StreamedResponseHandler()
                    async for chunk_bytes in response.content.iter_any():
                        # NOTE: Do NOT strip() here; TCP may fragment the SSE messages,
                        # so stripping here can cause problems depending on how it is split.
                        #
                        # Simple example: [b'data: ',  b'{json}\n\n'] <- stripping the first
                        # chunk will break SSE parsing because the space after 'data:' is required.
                        if not chunk_bytes:
                            continue

                        chunk_received_at = time.perf_counter()
                        messages = handler.add_chunk(chunk_bytes)
                        for message in messages:
                            if type(message) is bytes:
                                message = message.decode("utf-8")
                            # NOTE: SSE comments (often used as pings) start with
                            # a colon. These are not JSON data payload and should
                            # be skipped.
                            if message.startswith(":"):
                                continue

                            chunk = message.removeprefix("data: ")
                            if chunk != "[DONE]":
                                timestamp = time.perf_counter()
                                data = json.loads(chunk)
                                if (streaming_error := data.get("error")) is not None:
                                    streaming_error_received = True
                                    streaming_errors_retryable &= _is_retryable_omni_error(streaming_error)
                                    if isinstance(streaming_error, dict):
                                        output.error = str(streaming_error.get("message") or streaming_error)
                                    else:
                                        output.error = str(streaming_error)
                                    continue
                                # Any visible choice makes replay unsafe, including
                                # tool/reasoning/audio/image deltas and n > 1.
                                for streamed_choice in data.get("choices") or []:
                                    streamed_delta = streamed_choice.get("delta") or {}
                                    if (
                                        streamed_choice.get("token_ids")
                                        or streamed_choice.get("text")
                                        or streamed_choice.get("message")
                                        or any(value for key, value in streamed_delta.items() if key != "role")
                                    ):
                                        response_output_received = True
                                _update_output_stage_metrics_from_payload(output, data)
                                _update_output_peak_memory_from_payload(output, data)
                                _update_output_stage_durations_from_payload(output, data)
                                usage = data.get("usage")
                                completion_tokens = None
                                if isinstance(usage, dict):
                                    completion_tokens = _apply_usage_to_output(output, usage)

                                if choices := data.get("choices"):
                                    modality = data.get("modality")
                                    choice = choices[0]
                                    if (choice_finish_reason := choice.get("finish_reason")) is not None:
                                        output.finish_reason = str(choice_finish_reason)
                                    delta = choice.get("delta") or {}
                                    content = delta.get("content")
                                    audio = delta.get("audio")
                                    audio_data = audio.get("data") if isinstance(audio, dict) else None
                                    if modality is None:
                                        # Untagged SSE events need a nonempty payload.
                                        if isinstance(content, str) and content:
                                            modality = "text"
                                        elif isinstance(audio_data, str) and audio_data:
                                            modality = "audio"
                                        elif choice.get("token_ids"):
                                            modality = "text"
                                    if modality == "text":
                                        token_delta, completion_tokens_seen = _resolve_token_delta_from_usage(
                                            completion_tokens,
                                            completion_tokens_seen,
                                        )
                                        token_ids = choice.get("token_ids")
                                        if token_delta == 0 and token_ids:
                                            token_delta = len(token_ids)
                                            if completion_tokens is not None:
                                                completion_tokens_seen = max(
                                                    completion_tokens_seen,
                                                    completion_tokens,
                                                )
                                        has_text_content = bool(content)
                                        if token_delta == 0 and has_text_content and completion_tokens is None:
                                            token_delta = 1
                                        if token_delta > 0:
                                            most_recent_timestamp = _record_text_token_stream_intervals(
                                                output,
                                                timestamp=timestamp,
                                                start_time=st,
                                                token_delta=token_delta,
                                                most_recent_timestamp=most_recent_timestamp,
                                            )
                                        if has_text_content:
                                            generated_text += content
                                    elif modality == "audio":
                                        audio_payload = audio_data or content
                                        if audio_payload:
                                            # Events delivered in one read share an arrival time.
                                            audio_arrival = chunk_received_at - st
                                            if output.audio_latency is not None:
                                                if output.audio_chunk_intervals_s is None:
                                                    output.audio_chunk_intervals_s = []
                                                output.audio_chunk_intervals_s.append(
                                                    audio_arrival - output.audio_latency
                                                )
                                            if output.audio_ttfp == 0.0:
                                                output.audio_ttfp = audio_arrival
                                            output.audio_latency = audio_arrival
                                            audio_bytes = base64.b64decode(audio_payload)
                                            if response_format == "wav":
                                                if wav_audio_params is None or (
                                                    not streaming_wav and audio_bytes.startswith(b"RIFF")
                                                ):
                                                    try:
                                                        params, chunk_pcm = _read_chat_wav_chunk(audio_bytes)
                                                    except (wave.Error, EOFError) as ex:
                                                        logger.warning("Failed to parse wav audio chunk: %s", ex)
                                                        continue
                                                    if wav_audio_params is None:
                                                        wav_audio_params = params
                                                        streaming_wav = audio_bytes[4:8] == b"\xff" * 4
                                                    elif wav_audio_params != params:
                                                        wav_inconsistent_chunk_count += 1
                                                        if first_inconsistent_wav_params is None:
                                                            first_inconsistent_wav_params = params
                                                        continue
                                                else:
                                                    chunk_pcm = audio_bytes
                                                wav_pcm_buffer.extend(chunk_pcm)
                                                if capture_packets and chunk_pcm:
                                                    packet_times.append(audio_arrival)
                                                    packet_sizes.append(len(chunk_pcm))
                                            else:
                                                audio_bytes_buffer.extend(audio_bytes)
                                    elif modality == "image":
                                        output.image_count += 1
                                        content_image_ms = _image_generation_ms_from_content(content)
                                        if content_image_ms > 0:
                                            output.image_generation_time_ms += content_image_ms

                                (
                                    metrics_image_count,
                                    metrics_image_ms,
                                    metrics_image_pixels,
                                    metrics_denoise_step_ms,
                                ) = _image_metrics_from_stage_metrics(data.get("metrics"))
                                if metrics_image_count > output.image_count:
                                    output.image_count = metrics_image_count
                                if metrics_image_ms > output.image_generation_time_ms:
                                    output.image_generation_time_ms = metrics_image_ms
                                if metrics_image_pixels > output.image_pixels:
                                    output.image_pixels = metrics_image_pixels
                                if metrics_denoise_step_ms > output.denoise_step_latency_ms:
                                    output.denoise_step_latency_ms = metrics_denoise_step_ms

                    if wav_inconsistent_chunk_count > 0:
                        logger.warning(
                            "Dropped %d wav chunks with inconsistent params during benchmark "
                            "(expected=%s, first_inconsistent=%s). "
                            "Audio frames/duration may be undercounted.",
                            wav_inconsistent_chunk_count,
                            wav_audio_params,
                            first_inconsistent_wav_params,
                        )

                    output.latency = timestamp - st
                    output.generated_text = generated_text
                    if output.output_tokens > 1 and not any(
                        isinstance(value, int | float)
                        and not isinstance(value, bool)
                        and np.isfinite(value)
                        and value > 0
                        for value in output.itl
                    ):
                        _apply_chat_stage0_token_timings(output)
                    if output.itl:
                        # Align text_latency with ITL so TPOT formula and
                        # mean(ITL) are consistent.  Do NOT infer output_tokens
                        # from len(itl)+1: one SSE chunk may carry multiple
                        # tokens, so the ITL count understates the real count.
                        output.text_latency = output.ttft + sum(output.itl)
                    audio_duration_sec = 0.0
                    audio_frames = 0
                    if response_format == "wav" and wav_pcm_buffer and wav_audio_params is not None:
                        if capture_packets:
                            channels, width, rate = wav_audio_params
                            output.audio_stream_details = AudioStreamDetails(
                                sample_rate=rate,
                                channels=channels,
                                sample_width=width,
                                chunk_arrival_times_s=packet_times,
                                chunk_sizes_bytes=packet_sizes,
                                response_end_s=time.perf_counter() - st,
                            )
                        channels, sample_width, frame_rate = wav_audio_params
                        audio_frames = defs.compute_audio_frames(
                            len(wav_pcm_buffer),
                            sample_width=sample_width,
                            channels=channels,
                        )
                        if audio_frames > 0 and frame_rate > 0:
                            audio_duration_sec = audio_frames / float(frame_rate)
                        else:
                            logger.warning(
                                "Unable to derive audio frames/duration from wav pcm "
                                "(pcm_nbytes=%d, sample_width=%d, channels=%d, sample_rate=%d)",
                                len(wav_pcm_buffer),
                                sample_width,
                                channels,
                                frame_rate,
                            )
                    elif audio_bytes_buffer:
                        try:
                            from vllm.multimodal.audio import get_audio_duration
                            from vllm.multimodal.media.audio import load_audio

                            waveform, sr = load_audio(
                                io.BytesIO(bytes(audio_bytes_buffer)),
                                sr=None,
                                mono=False,
                            )
                            audio_duration_sec = get_audio_duration(y=waveform, sr=sr)
                            audio_frames = int(audio_duration_sec * sr)
                        except Exception as ex:
                            logger.warning("Failed to decode accumulated audio bytes: %s", ex)
                    if audio_duration_sec > 0 or audio_frames > 0:
                        output.audio_duration = audio_duration_sec
                        output.audio_frames = audio_frames
                        audio_duration = output.audio_duration
                        output.audio_rtf = defs.compute_audio_rtf(output.audio_latency or 0.0, audio_duration)
                        if audio_duration <= 0:
                            logger.warning("Audio duration is zero")
                        if _seed_tts_capture_pcm_for_wer() and getattr(request_func_input, "seed_tts_row", False):
                            try:
                                if response_format == "wav" and wav_pcm_buffer and wav_audio_params is not None:
                                    from vllm.multimodal.audio import AudioResampler

                                    pcm_channels, pcm_sw, pcm_rate = wav_audio_params
                                    pcm = np.frombuffer(
                                        bytes(wav_pcm_buffer),
                                        dtype=np.int16 if pcm_sw == 2 else np.float32,
                                    )
                                    if pcm_channels > 1:
                                        pcm = pcm.reshape(-1, pcm_channels).mean(axis=1).astype(pcm.dtype)
                                    pcm_f32 = pcm.astype(np.float32) / 32767.0 if pcm.dtype == np.int16 else pcm
                                    if pcm_rate != 24000:
                                        resampler = AudioResampler(target_sr=24000)
                                        pcm_f32 = resampler.resample(pcm_f32, orig_sr=pcm_rate)
                                    output.tts_output_pcm_bytes = (pcm_f32 * 32767).astype(np.int16).tobytes()
                                elif audio_bytes_buffer:
                                    from vllm.multimodal.media.audio import load_audio

                                    waveform, _ = load_audio(
                                        io.BytesIO(bytes(audio_bytes_buffer)),
                                        sr=24000,
                                        mono=True,
                                    )
                                    output.tts_output_pcm_bytes = (waveform * 32767).astype(np.int16).tobytes()
                            except Exception as ex:
                                logger.warning("seed_tts WER PCM export failed: %s", ex)
                    if getattr(request_func_input, "capture_output_audio", False):
                        if response_format == "wav" and wav_pcm_buffer and wav_audio_params is not None:
                            output.output_audio_bytes = assemble_wav_bytes_from_pcm(
                                bytes(wav_pcm_buffer),
                                channels=wav_audio_params[0],
                                sample_width=wav_audio_params[1],
                                frame_rate=wav_audio_params[2],
                            )
                        elif audio_bytes_buffer:
                            output.output_audio_bytes = bytes(audio_bytes_buffer)
                    output.success = not streaming_error_received
                    retryable_response = streaming_error_received and streaming_errors_retryable
                else:
                    output.error = response.reason or ""
                    output.success = False
                    if response.status == 503:
                        try:
                            error_payload = await response.json(content_type=None)
                        except ValueError:
                            error_payload = None
                        if isinstance(error_payload, dict):
                            error = error_payload.get("error")
                            retryable_response = _is_retryable_omni_error(error)
                            if isinstance(error, dict):
                                output.error = str(error.get("message") or error)
                    output.latency = time.perf_counter() - st
            if retryable_response and not response_output_received and attempt < max_retries:
                logger.warning(
                    "Retryable omni request error before output: attempt=%d/%d",
                    attempt + 1,
                    max_retries + 1,
                )
                await asyncio.sleep(retry_delay)
                continue
            break
        except (asyncio.TimeoutError, TimeoutError, aiohttp.ServerTimeoutError):
            output.success = False
            output.timed_out = True
            output.error = traceback.format_exc()
            output.latency = time.perf_counter() - st
            logger.error("Omni benchmark request timed out after %.1fs", output.latency)
            break
        except aiohttp.ClientError as e:
            # transient transport error: may retry
            output.success = False
            output.error = traceback.format_exc()
            output.latency = time.perf_counter() - st
            if attempt < max_retries and not response_output_received:
                logger.warning(
                    "ClientError in omni benchmark request (will retry): attempt=%d/%d delay=%.2fs: %s",
                    attempt + 1,
                    max_retries + 1,
                    retry_delay,
                    str(e),
                )
                await asyncio.sleep(retry_delay)
                continue
            logger.error(
                "ClientError in omni benchmark request (giving up):\n%s",
                output.error,
            )
            break
        except Exception:
            output.success = False
            output.error = traceback.format_exc()
            output.latency = time.perf_counter() - st
            logger.error(f"ERROR: send request failed, reason is: {output.error}")
            break

    if pbar:
        pbar.update(1)
    return output


async def async_request_sovbench_o_completions(
    request_func_input: RequestFuncInput,
    session: aiohttp.ClientSession,
    pbar: tqdm | None = None,
    mm_position: Literal["first", "last"] = "last",
) -> RequestFuncOutput:
    """Run one SOVBench-O session: turn by turn, feeding each prediction back as history.

    Every turn is a fresh chat-completions request over the accumulated clips
    (the reference replay protocol); the request returns when the last turn's
    answer arrives. Per-turn predictions land on the shared session object so
    the post-run accuracy hook can score them.
    """
    sovbench = getattr(request_func_input, "sovbench_session", None)
    if sovbench is None:
        return await async_request_openai_chat_omni_completions(
            request_func_input, session, pbar=pbar, mm_position=mm_position
        )

    per_turn_output_len = int(getattr(request_func_input, "sovbench_output_len", 0) or 0) or 64
    predictions: list[str] = []
    finish_reasons: list[str] = []
    turn_outputs: list[RequestFuncOutput] = []
    started = time.perf_counter()
    for turn_index in range(len(sovbench.turns)):
        messages = build_sovbench_o_turn_messages(
            sovbench,
            turn_index,
            predictions,
            reference_mode=getattr(request_func_input, "sovbench_reference_mode", "sample_level_multi_turn"),
            media=getattr(request_func_input, "sovbench_media", None),
            use_audio=bool(getattr(request_func_input, "sovbench_use_audio", False)),
            max_frames=getattr(request_func_input, "sovbench_max_frames", None),
            prior_finish_reasons=finish_reasons,
        )
        turn_input = copy.copy(request_func_input)
        setattr(turn_input, "omni_chat_messages", messages)
        turn_input.output_len = per_turn_output_len
        turn_output = await async_request_openai_chat_omni_completions(turn_input, session)
        turn_outputs.append(turn_output)
        predictions.append(turn_output.generated_text if turn_output.success else "")
        finish_reasons.append(turn_output.finish_reason or "")
        sovbench.turn_finish_reasons = finish_reasons

    output = RequestFuncOutput()
    # Per-turn prompt_len carries the server's usage.prompt_tokens (set by
    # the omni chat request function); sum them like output_tokens instead of
    # the sample-level placeholder, which is the first session's first stem.
    output.prompt_len = sum(int(t.prompt_len or 0) for t in turn_outputs)
    output.start_time = started
    output.generated_text = "\n".join(predictions)
    output.output_tokens = sum(int(t.output_tokens or 0) for t in turn_outputs)
    output.success = bool(turn_outputs) and all(t.success for t in turn_outputs)
    output.error = next((t.error for t in turn_outputs if not t.success), "")
    output.latency = time.perf_counter() - started
    if turn_outputs:
        output.ttft = turn_outputs[0].ttft
    sovbench.turn_predictions = predictions
    if pbar:
        pbar.update(1)
    return output


def _finalize_image_json_http_response(
    output: MixRequestFuncOutput,
    *,
    start_time: float,
    status: int,
    data: Mapping[str, object] | None,
    error_text: str | None,
) -> None:
    """Set e2el after the image JSON body has been fully read and validated."""
    output.latency = time.perf_counter() - start_time
    if status != 200:
        output.error = f"HTTP {status}: {error_text or ''}"
        output.success = False
        return
    if not isinstance(data, Mapping):
        output.error = "HTTP 200 response did not contain a JSON object"
        output.success = False
        return
    payload_image_count = _apply_image_metrics_from_payload(output, data)
    if payload_image_count <= 0:
        output.error = "HTTP 200 response did not contain a valid image payload"
        output.success = False
        return
    output.success = True


async def async_request_openai_image_generations_omni(
    request_func_input: RequestFuncInput,
    session: aiohttp.ClientSession,
    pbar: tqdm | None = None,
) -> MixRequestFuncOutput:
    """JSON request to /v1/images/generations for image generation benchmarks."""
    api_url = request_func_input.api_url
    _validate_api_url(api_url, "OpenAI Image Generations API", "images/generations")

    model = request_func_input.model_name if request_func_input.model_name else request_func_input.model
    output = MixRequestFuncOutput()
    output.prompt_len = request_func_input.prompt_len
    output.itl = []
    output.stage_metrics = {}
    output.output_tokens = 0
    output.image_count = 0
    output.image_generation_time_ms = 0.0
    output.image_pixels = 0
    output.denoise_step_latency_ms = 0.0

    payload = build_image_generation_payload(model, request_func_input.prompt, request_func_input.extra_body)
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}",
    }
    _update_headers_common(headers, request_func_input)

    st = time.perf_counter()
    output.start_time = st
    try:
        async with session.post(url=api_url, json=payload, headers=headers) as response:
            if response.status == 200:
                data = await response.json()
                _finalize_image_json_http_response(
                    output,
                    start_time=st,
                    status=response.status,
                    data=data if isinstance(data, Mapping) else None,
                    error_text=None,
                )
            else:
                error_text = await response.text()
                _finalize_image_json_http_response(
                    output,
                    start_time=st,
                    status=response.status,
                    data=None,
                    error_text=error_text,
                )
    except Exception:
        output.latency = time.perf_counter() - st
        output.success = False
        output.error = traceback.format_exc()
        logger.error(f"ERROR: send image generation request failed, reason is: {output.error}")

    if pbar:
        pbar.update(1)
    return output


async def async_request_openai_videos_omni(
    request_func_input: RequestFuncInput,
    session: aiohttp.ClientSession,
    pbar: tqdm | None = None,
) -> MixRequestFuncOutput:
    """Multipart request to async /v1/videos, polling metadata until completion."""
    api_url = request_func_input.api_url
    _validate_api_url(api_url, "OpenAI Videos API", "videos")

    extra_body = dict(request_func_input.extra_body or {})
    model = request_func_input.model_name if request_func_input.model_name else request_func_input.model
    output = MixRequestFuncOutput()
    output.prompt_len = request_func_input.prompt_len
    output.itl = []
    output.stage_metrics = {}
    output.output_tokens = 0
    output.video_duration = 0.0
    output.video_generation_time_ms = 0.0

    request_body: dict[str, object] = {
        "model": model,
        "prompt": request_func_input.prompt,
    }
    request_body.update(extra_body)

    size = request_body.get("size")
    if size is None:
        width, height = request_body.get("width"), request_body.get("height")
        if width is not None and height is not None:
            size = f"{width}x{height}"
    if size is not None:
        request_body["size"] = str(size)

    form = aiohttp.FormData()
    form.add_field("model", str(model))
    form.add_field("prompt", str(request_func_input.prompt))
    if request_body.get("size") is not None:
        form.add_field("size", str(request_body["size"]))
    _add_video_extra_body_to_form(form, extra_body, request_body)

    _add_combined_video_form_references(form, request_func_input.multi_modal_content, extra_body)

    headers = {
        "Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}",
    }
    _update_headers_common(headers, request_func_input)

    poll_interval_s = float(extra_body.get("poll_interval_s", 2.0) or 2.0)
    timeout_s = float(extra_body.get("poll_timeout_s", 6 * 60 * 60) or (6 * 60 * 60))
    st = time.perf_counter()
    output.start_time = st
    try:
        async with session.post(url=api_url, data=form, headers=headers) as response:
            if response.status != 200:
                output.latency = time.perf_counter() - st
                output.error = f"HTTP {response.status}: {await response.text()}"
                output.success = False
                return output
            create_payload = await response.json()

        job_id = create_payload.get("id")
        job_status = create_payload.get("status")
        if not isinstance(job_id, str) or not job_id:
            output.latency = time.perf_counter() - st
            output.error = "Video creation response missing job id."
            output.success = False
            return output

        job_url = f"{api_url.rstrip('/')}/{job_id}"
        poll_payload = create_payload
        deadline = time.perf_counter() + timeout_s
        while job_status not in {"completed", "failed"}:
            if time.perf_counter() >= deadline:
                output.latency = time.perf_counter() - st
                output.error = f"Timed out waiting for video job {job_id} to complete."
                output.success = False
                return output
            await asyncio.sleep(poll_interval_s)
            async with session.get(job_url, headers=headers) as poll_response:
                if poll_response.status != 200:
                    output.latency = time.perf_counter() - st
                    output.error = f"Polling failed HTTP {poll_response.status}: {await poll_response.text()}"
                    output.success = False
                    return output
                poll_payload = await poll_response.json()
                job_status = poll_payload.get("status")

        output.latency = time.perf_counter() - st
        if job_status == "failed":
            output.error = f"Video job failed: {poll_payload}"
            output.success = False
            return output

        _apply_video_metrics_from_payload(output, poll_payload, request_body)
        output.success = True
    except Exception:
        output.latency = time.perf_counter() - st
        output.success = False
        output.error = traceback.format_exc()
        logger.error(f"ERROR: send video request failed, reason is: {output.error}")
    finally:
        if pbar:
            pbar.update(1)
    return output


async def async_request_openai_image_edits_omni(
    request_func_input: RequestFuncInput,
    session: aiohttp.ClientSession,
    pbar: tqdm | None = None,
) -> MixRequestFuncOutput:
    """Multipart request to /v1/images/edits.

    Defaults to non-streaming JSON so single-stage edit models work. The server
    rejects ``stream=true`` when ``len(stage_configs) <= 1``. Pass
    ``stream: true`` in ``--extra-body`` for multi-stage SSE (AR TTFT / image
    chunks).
    """
    api_url = request_func_input.api_url
    _validate_api_url(api_url, "OpenAI Image Edits API", "images/edits")

    extra_body = dict(request_func_input.extra_body or {})
    want_stream = coerce_bool(extra_body.pop("stream", None), default=False)
    model = request_func_input.model_name if request_func_input.model_name else request_func_input.model
    output = MixRequestFuncOutput()
    output.prompt_len = request_func_input.prompt_len
    output.itl = []
    output.stage_metrics = {}
    output.output_tokens = 0
    output.image_count = 0
    output.image_generation_time_ms = 0.0
    output.image_pixels = 0
    output.denoise_step_latency_ms = 0.0

    form = aiohttp.FormData()
    form.add_field("model", model)
    form.add_field("prompt", request_func_input.prompt)
    form.add_field("response_format", "b64_json")
    form.add_field("output_format", str(extra_body.get("output_format", "png")))
    form.add_field("stream", "true" if want_stream else "false")

    size = extra_body.get("size")
    if size is None:
        width, height = extra_body.get("width"), extra_body.get("height")
        size = f"{width}x{height}" if width is not None and height is not None else "auto"
    form.add_field("size", str(size))

    _add_image_edit_extra_body_to_form(form, extra_body)

    try:
        image_inputs = list(_iter_image_reference_inputs(request_func_input.multi_modal_content))
        if not image_inputs:
            raise ValueError(
                "openai-image-edits-omni requires image multimodal content. "
                "For synthetic inputs, use --dataset-name random-mm with an image bucket."
            )
        image_urls = (image.get("image_url") if isinstance(image, Mapping) else image for image in image_inputs)
        inline_as_file = not any(isinstance(url, str) and url.startswith(("http://", "https://")) for url in image_urls)
        for image_input in image_inputs:
            _add_image_edit_input_to_form(form, image_input, inline_as_file=inline_as_file)
    except Exception:
        output.success = False
        output.error = traceback.format_exc()
        if pbar:
            pbar.update(1)
        return output

    headers = {
        "Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}",
    }
    _update_headers_common(headers, request_func_input)

    st = time.perf_counter()
    output.start_time = st
    try:
        async with session.post(url=api_url, data=form, headers=headers) as response:
            if response.status != 200:
                error_text = await response.text()
                _finalize_image_json_http_response(
                    output,
                    start_time=st,
                    status=response.status,
                    data=None,
                    error_text=error_text,
                )
            elif want_stream:
                timestamp = st
                most_recent_text_timestamp = st
                generated_text = ""
                streaming_error_received = False
                handler = StreamedResponseHandler()
                async for chunk_bytes in response.content.iter_any():
                    if not chunk_bytes:
                        continue
                    for message in handler.add_chunk(chunk_bytes):
                        if type(message) is bytes:
                            message = message.decode("utf-8")
                        if message.startswith(":"):
                            continue
                        chunk = message.removeprefix("data: ")
                        if chunk == "[DONE]":
                            continue

                        timestamp = time.perf_counter()
                        data = json.loads(chunk)
                        if (streaming_error := data.get("error")) is not None:
                            streaming_error_received = True
                            if isinstance(streaming_error, dict):
                                output.error = str(streaming_error.get("message") or streaming_error)
                            else:
                                output.error = str(streaming_error)
                            continue
                        _update_output_stage_metrics_from_payload(
                            output,
                            data,
                            update_output_tokens=(data.get("type") == "ar_delta"),
                        )
                        _update_output_peak_memory_from_payload(output, data)
                        _update_output_stage_durations_from_payload(output, data)

                        chunk_type = data.get("type")
                        if chunk_type == "ar_delta":
                            if output.ttft == 0.0:
                                output.ttft = timestamp - st
                            else:
                                output.itl.append(timestamp - most_recent_text_timestamp)
                            delta = data.get("delta") or ""
                            generated_text += delta
                            most_recent_text_timestamp = timestamp
                            output.text_latency = timestamp - st
                        elif chunk_type == "image":
                            image_data = data.get("data")
                            output.image_count += len(image_data) if isinstance(image_data, list) else 1
                            content_image_ms = _image_generation_ms_from_content(data.get("data"))
                            if content_image_ms > 0:
                                output.image_generation_time_ms += content_image_ms
                        (
                            metrics_image_count,
                            metrics_image_ms,
                            metrics_image_pixels,
                            metrics_denoise_step_ms,
                        ) = _image_metrics_from_stage_metrics(data.get("metrics"))
                        if metrics_image_count > output.image_count:
                            output.image_count = metrics_image_count
                        if metrics_image_ms > output.image_generation_time_ms:
                            output.image_generation_time_ms = metrics_image_ms
                        if metrics_image_pixels > output.image_pixels:
                            output.image_pixels = metrics_image_pixels
                        if metrics_denoise_step_ms > output.denoise_step_latency_ms:
                            output.denoise_step_latency_ms = metrics_denoise_step_ms
                output.latency = timestamp - st
                output.generated_text = generated_text
                output.success = not streaming_error_received
            else:
                data = await response.json()
                _finalize_image_json_http_response(
                    output,
                    start_time=st,
                    status=response.status,
                    data=data if isinstance(data, Mapping) else None,
                    error_text=None,
                )
    except Exception:
        output.latency = time.perf_counter() - st
        output.success = False
        output.error = traceback.format_exc()
        logger.error(f"ERROR: send image edit request failed, reason is: {output.error}")

    if pbar:
        pbar.update(1)
    return output


_BENCH_AUDIO_SAVE_INDEX = itertools.count(1)
_BENCH_AUDIO_MANIFEST_OPENED: set[str] = set()
_BENCH_AUDIO_MANIFEST_LOCK = threading.Lock()
_BENCH_AUDIO_SAVE_TASKS: set[asyncio.Task[str]] = set()
_BENCH_AUDIO_RUN_DIRS: dict[str, str] = {}


def _resolve_audio_save_run_dir(base_dir: str) -> str:
    """Nest one subfolder per bench run inside the configured save directory.

    A reused directory would otherwise keep stale bench_NNNN.wav files from a
    longer earlier run: the per-process index restarts at 0001 and the manifest
    is truncated, so those leftovers stay unlisted on disk. One folder per run
    keeps each manifest describing exactly the wav set next to it.
    """
    run_dir = _BENCH_AUDIO_RUN_DIRS.get(base_dir)
    if run_dir is None:
        run_dir = os.path.join(base_dir, "run_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        _BENCH_AUDIO_RUN_DIRS[base_dir] = run_dir
    return run_dir


def _save_streamed_pcm_as_wav(
    save_dir: str,
    pcm: bytes,
    *,
    sample_rate: int,
    channels: int,
    sample_width: int,
    request_tag: str | None,
    prompt: str = "",
    ttfp_ms: float = 0.0,
    rtf: float = 0.0,
    raw_wav: bool = False,
    frames: int | None = None,
) -> str:
    """Dump one streamed raw-PCM response as a self-describing WAV for QA.

    Called after the request's latency/RTF are already measured, and off the
    event loop, so saving never perturbs the metrics it documents.

    ``raw_wav`` marks a response the server already delivered as a complete
    WAV (e.g. response_format=wav via --extra-body): the bytes are written
    as-is instead of being re-wrapped or loudness-normalized, and ``frames``
    carries the clip's real sample count read from the RIFF header.

    QA copies are loudness-normalized to a uniform RMS (generated clip loudness
    varies up to ~17x on VoxCPM2, which reads as "too quiet"/"noisy" when
    auditioning a mixed set) and gain-clipped at 0.95 peak. Normalization only
    ever GAINS up quiet clips; loud clips pass through untouched, so this never
    masks a clipping defect.
    """
    os.makedirs(save_dir, exist_ok=True)
    if not raw_wav and sample_width == 2 and channels >= 1 and pcm:
        try:
            samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
            rms = float(np.sqrt(np.mean(samples * samples))) if samples.size else 0.0
            if 0.0 < rms < 0.09:
                peak = float(np.abs(samples).max()) or 1.0
                gain = min(0.09 / rms, 0.95 / peak)
                if gain > 1.01:
                    gained = np.clip(samples * gain, -0.99, 0.99)
                    pcm = (gained * 32767.0).astype(np.int16).tobytes()
        except Exception:
            pass
    index = next(_BENCH_AUDIO_SAVE_INDEX)
    is_probe = bool(request_tag) and str(request_tag).startswith("probe")
    filename = f"{'probe_' if is_probe else 'bench_'}{index:04d}.wav"
    path = os.path.join(save_dir, filename)
    if raw_wav:
        with open(path, "wb") as wav_file:
            wav_file.write(_finalize_riff_sizes(pcm))
    else:
        with wave.open(path, "wb") as wav_file:
            wav_file.setnchannels(channels)
            wav_file.setsampwidth(sample_width)
            wav_file.setframerate(sample_rate)
            wav_file.writeframes(pcm)
    if frames is None:
        frames = len(pcm) // max(sample_width * channels, 1)
    duration_s = frames / sample_rate if sample_rate > 0 else 0.0
    with _BENCH_AUDIO_MANIFEST_LOCK:
        mode = "a" if save_dir in _BENCH_AUDIO_MANIFEST_OPENED else "w"
        _BENCH_AUDIO_MANIFEST_OPENED.add(save_dir)
        with open(os.path.join(save_dir, "manifest.jsonl"), mode, encoding="utf-8") as manifest:
            manifest.write(
                json.dumps(
                    {
                        "file": filename,
                        "request_id": request_tag,
                        "probe": is_probe,
                        "prompt": prompt,
                        "sample_rate": sample_rate,
                        "channels": channels,
                        "frames": frames,
                        "duration_s": round(duration_s, 4),
                        "ttfp_ms": round(ttfp_ms, 2),
                        "rtf": round(rtf, 4),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    return path


_BENCH_AUDIO_PENDING_BYTE_CAP = 1 << 30
_BENCH_AUDIO_PENDING_BYTES = 0
_BENCH_AUDIO_SAVE_TASK_BYTES: dict[asyncio.Task[str], int] = {}


def _release_audio_capture(audio_dump: bytearray) -> None:
    """Return a capture's bytes to the shared audio budget immediately."""
    global _BENCH_AUDIO_PENDING_BYTES
    _BENCH_AUDIO_PENDING_BYTES -= len(audio_dump)
    audio_dump.clear()


def _schedule_streamed_pcm_save(save_dir: str, pcm: bytes, **kwargs) -> None:
    """Queue one WAV dump as a background task instead of awaiting it inline.

    The request's latency/RTF are already recorded when this is called, so
    saving never perturbs the metrics it documents; scheduling (instead of
    awaiting) also means disk I/O holds no benchmark concurrency slot and
    does not extend the timed window. The timed run flushes the queue right
    after the request gather, so dumps always complete before the run ends.
    Pending audio is bounded: a dump that would push queued bytes past the
    cap is dropped with a warning naming the request, so a disk that lags
    synthesis cannot grow the benchmark's memory with the run.
    """
    global _BENCH_AUDIO_PENDING_BYTES
    if _BENCH_AUDIO_PENDING_BYTES + len(pcm) > _BENCH_AUDIO_PENDING_BYTE_CAP:
        logger.warning(
            "Streamed PCM dump dropped: %d bytes pending at the %d byte cap (disk I/O lagging synthesis); "
            "request %s audio is not exported",
            _BENCH_AUDIO_PENDING_BYTES,
            _BENCH_AUDIO_PENDING_BYTE_CAP,
            kwargs.get("request_tag"),
        )
        return
    _BENCH_AUDIO_PENDING_BYTES += len(pcm)
    task = asyncio.get_running_loop().create_task(asyncio.to_thread(_save_streamed_pcm_as_wav, save_dir, pcm, **kwargs))
    _BENCH_AUDIO_SAVE_TASKS.add(task)
    _BENCH_AUDIO_SAVE_TASK_BYTES[task] = len(pcm)
    task.add_done_callback(_bench_audio_save_done)


def _bench_audio_save_done(task: asyncio.Task[str]) -> None:
    global _BENCH_AUDIO_PENDING_BYTES
    _BENCH_AUDIO_SAVE_TASKS.discard(task)
    _BENCH_AUDIO_PENDING_BYTES -= _BENCH_AUDIO_SAVE_TASK_BYTES.pop(task, 0)
    exc = task.exception()
    if exc is not None:
        logger.warning("Streamed PCM dump failed: %s", exc)


async def _await_pending_audio_saves() -> None:
    """Wait for every scheduled WAV dump to land before the run is reported."""
    if _BENCH_AUDIO_SAVE_TASKS:
        await asyncio.gather(*list(_BENCH_AUDIO_SAVE_TASKS), return_exceptions=True)


_WAV_STREAM_SIZE_PLACEHOLDER = 0xFFFFFFFF


class _StreamingRiffAccountant:
    """Incremental RIFF walk for a streamed WAV response.

    Tracks the format and the data-chunk byte count as bytes arrive, so
    metrics never depend on retaining the response; only the QA export,
    which rewrites the clip, buffers bytes. Chunk headers that straddle
    network chunks are handled through an internal byte queue.
    """

    __slots__ = (
        "sample_rate",
        "channels",
        "sample_width",
        "block_align",
        "data_offset",
        "data_declared",
        "data_bytes",
        "_fmt_left",
        "_mode",
        "_need",
        "_pos",
        "_queue",
    )

    def __init__(self) -> None:
        self.sample_rate = 0
        self.channels = 0
        self.sample_width = 0
        self.block_align = 0
        self.data_offset = 0
        self.data_declared = 0
        self.data_bytes = 0
        self._queue = bytearray()
        self._mode = "skip"
        self._need = 12
        self._fmt_left = 0
        self._pos = 0

    def feed(self, chunk: bytes) -> None:
        self._queue.extend(chunk)
        while True:
            if self._mode == "data":
                if self.data_declared == _WAV_STREAM_SIZE_PLACEHOLDER:
                    n = len(self._queue)
                else:
                    n = min(len(self._queue), self.data_declared - self.data_bytes)
                self.data_bytes += n
                self._pos += n
                del self._queue[:n]
                if self.data_declared != _WAV_STREAM_SIZE_PLACEHOLDER and self.data_bytes >= self.data_declared:
                    self._mode = "header"
                    self._need = 8
                    continue
                return
            if len(self._queue) < self._need:
                return
            take = bytes(self._queue[: self._need])
            del self._queue[: self._need]
            self._pos += self._need
            if self._mode == "skip":
                self._mode = "header"
                self._need = 8
            elif self._mode == "header":
                chunk_id = take[:4]
                declared = int.from_bytes(take[4:8], "little")
                if chunk_id == b"fmt ":
                    self._fmt_left = declared
                    self._mode = "fmt"
                    self._need = declared
                elif chunk_id == b"data":
                    self.data_offset = self._pos
                    self.data_declared = declared
                    self._mode = "data"
                else:
                    self._mode = "skip"
                    self._need = declared + (declared & 1)
            elif self._mode == "fmt":
                if len(take) >= 16:
                    self.channels = int.from_bytes(take[2:4], "little")
                    self.sample_rate = int.from_bytes(take[4:8], "little")
                    self.block_align = int.from_bytes(take[12:14], "little")
                    self.sample_width = int.from_bytes(take[14:16], "little") // 8
                self._mode = "skip"
                self._need = 0


def _wav_data_chunk_extent(buf: bytes) -> tuple[int, int] | None:
    """Walk the RIFF chunk list; return ``(data_offset, declared_size)``.

    The declared size is untrusted (streaming headers use a 0xFFFFFFFF
    placeholder). ``None`` when no ``data`` chunk is found."""
    pos = 12
    while pos + 8 <= len(buf):
        chunk_id = buf[pos : pos + 4]
        declared = int.from_bytes(buf[pos + 4 : pos + 8], "little")
        if chunk_id == b"data":
            return pos + 8, declared
        pos += 8 + declared + (declared & 1)
    return None


def _wav_data_payload(buf: bytes | bytearray) -> bytes | None:
    """Playable bytes of a captured WAV stream (``min(declared, received)``
    from the data offset) — the one view shared by metrics, WER capture,
    and QA export. ``None`` when no ``data`` chunk is found."""

    extent = _wav_data_chunk_extent(bytes(buf))
    if extent is None:
        return None
    data_offset, declared = extent
    usable = min(declared, max(len(buf) - data_offset, 0))
    return bytes(buf[data_offset : data_offset + usable])


def _finalize_riff_sizes(buf: bytes) -> bytes:
    """Finalize RIFF/data sizes to real byte counts so a QA copy reopens
    with the length its manifest row reports. Sample bytes untouched."""

    extent = _wav_data_chunk_extent(buf)
    if extent is None:
        return buf
    data_offset, declared = extent
    data_size = min(declared, max(len(buf) - data_offset, 0))
    out = bytearray(buf)
    out[4:8] = (len(out) - 8).to_bytes(4, "little")
    out[data_offset - 4 : data_offset] = data_size.to_bytes(4, "little")
    return bytes(out)


async def async_request_openai_audio_speech(
    request_func_input: RequestFuncInput,
    session: aiohttp.ClientSession,
    pbar: tqdm | None = None,
) -> MixRequestFuncOutput:
    """Streaming request to /v1/audio/speech endpoint.

    Sends ``stream=true`` with ``stream_format=audio`` and ``response_format=pcm``
    so the server returns raw PCM chunks as they are decoded. This allows measuring
    TTFP (time to first audio packet) separately from E2EL.
    """
    api_url = request_func_input.api_url
    _validate_api_url(api_url, "OpenAI Audio Speech API", "audio/speech")

    payload = {
        "model": request_func_input.model_name if request_func_input.model_name else request_func_input.model,
        "input": request_func_input.prompt,
        "stream": True,
        "stream_format": "audio",
        "response_format": "pcm",
    }
    _update_payload_common(payload, request_func_input)
    # Seed-TTS + WER: ``--extra-body`` may set stream=false / other formats; speech must stream PCM.
    if getattr(request_func_input, "seed_tts_row", False) and _seed_tts_capture_pcm_for_wer():
        payload["stream"] = True
        payload["stream_format"] = "audio"
        payload["response_format"] = "pcm"

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}",
    }
    _update_headers_common(headers, request_func_input)

    output = MixRequestFuncOutput()
    output.prompt_len = request_func_input.prompt_len

    # PCM format: 16-bit signed; sample_rate/channels are model-dependent.
    # The env vars are a fallback for servers that do not send format headers.
    sample_rate, channels = defs.stream_pcm_format_from_env()
    sample_width = defs.DEFAULT_AUDIO_SAMPLE_WIDTH

    env_save_dir = os.environ.get("VLLM_OMNI_BENCH_SAVE_AUDIO_DIR", "").strip()
    audio_save_dir = _resolve_audio_save_run_dir(env_save_dir) if env_save_dir else ""

    st = time.perf_counter()
    output.start_time = st
    total_pcm_bytes = 0
    capture_wer_pcm = _seed_tts_capture_pcm_for_wer() and getattr(request_func_input, "seed_tts_row", False)
    pcm_capture = bytearray() if capture_wer_pcm else None
    audio_dump = bytearray() if audio_save_dir else None
    audio_dump_overflow = False
    global _BENCH_AUDIO_PENDING_BYTES
    wav_accounting: _StreamingRiffAccountant | None = None
    _WAV_PROBE_BYTES = 12
    wav_prefix = bytearray()
    wav_format_decided = False
    chunk_arrival_times_s: list[float] = []
    chunk_sizes: list[int] = []
    response_end_s: float | None = None
    try:
        async with session.post(url=api_url, json=payload, headers=headers) as response:
            if response.status == 200:
                sample_rate, channels = _stream_pcm_format_from_headers(response.headers, sample_rate, channels)
                async for chunk in response.content.iter_any():
                    if not chunk:
                        continue
                    timestamp = time.perf_counter()
                    output.audio_latency = timestamp - st
                    if output.audio_ttfp == 0.0:
                        # TTS speech endpoint emits no text tokens, so TTFT is
                        # not defined here; only audio TTFP is meaningful.
                        output.audio_ttfp = timestamp - st
                    total_pcm_bytes += len(chunk)
                    chunk_arrival_times_s.append(timestamp - st)
                    chunk_sizes.append(len(chunk))
                    if audio_dump is not None and not audio_dump_overflow:
                        if _BENCH_AUDIO_PENDING_BYTES + len(chunk) > _BENCH_AUDIO_PENDING_BYTE_CAP:
                            audio_dump_overflow = True
                            _release_audio_capture(audio_dump)
                            logger.warning(
                                "Streamed PCM capture dropped: the shared audio budget is at %d of %d bytes "
                                "(disk I/O lagging synthesis); request %s audio is not exported, metrics unaffected",
                                _BENCH_AUDIO_PENDING_BYTES,
                                _BENCH_AUDIO_PENDING_BYTE_CAP,
                                getattr(request_func_input, "request_id", None),
                            )
                        else:
                            _BENCH_AUDIO_PENDING_BYTES += len(chunk)
                            audio_dump.extend(chunk)
                    if not wav_format_decided:
                        wav_prefix.extend(chunk)
                        if len(wav_prefix) >= _WAV_PROBE_BYTES:
                            if wav_prefix[:4] == b"RIFF" and wav_prefix[8:12] == b"WAVE":
                                wav_accounting = _StreamingRiffAccountant()
                                wav_accounting.feed(bytes(wav_prefix))
                            wav_prefix.clear()
                            wav_format_decided = True
                    elif wav_accounting is not None:
                        wav_accounting.feed(chunk)
                    if pcm_capture is not None:
                        pcm_capture.extend(chunk)

                end_time = time.perf_counter()
                output.latency = end_time - st
                response_end_s = output.latency

                if not total_pcm_bytes:
                    raise ValueError(
                        f"Audio stream returned no PCM data (Content-Type={response.headers.get('Content-Type')!r})"
                    )
                total_samples = 0
                if wav_accounting is not None:
                    if wav_accounting.sample_rate <= 0 or wav_accounting.block_align <= 0:
                        raise ValueError(
                            "Audio stream returned an unparsable WAV header "
                            f"(Content-Type={response.headers.get('Content-Type')!r})"
                        )
                    if (
                        wav_accounting.data_declared != _WAV_STREAM_SIZE_PLACEHOLDER
                        and wav_accounting.data_bytes != wav_accounting.data_declared
                    ):
                        raise ValueError(
                            "Audio stream ended before delivering the declared data size "
                            f"(declared {wav_accounting.data_declared} bytes, received "
                            f"{wav_accounting.data_bytes}; Content-Type={response.headers.get('Content-Type')!r})"
                        )
                    sample_rate = wav_accounting.sample_rate
                    channels = wav_accounting.channels
                    sample_width = wav_accounting.sample_width
                    total_samples = wav_accounting.data_bytes // wav_accounting.block_align
                else:
                    if total_pcm_bytes % (sample_width * channels):
                        raise ValueError(
                            "Audio stream ended with an incomplete PCM frame "
                            f"(Content-Type={response.headers.get('Content-Type')!r})"
                        )
                    total_samples = defs.compute_audio_frames(
                        total_pcm_bytes,
                        sample_width=sample_width,
                        channels=channels,
                    )
                if wav_accounting is not None and total_samples <= 0:
                    raise ValueError(
                        "Audio stream returned no complete PCM frame "
                        f"(Content-Type={response.headers.get('Content-Type')!r})"
                    )
                trailing_partial = wav_accounting is not None and wav_accounting.data_bytes % wav_accounting.block_align
                if trailing_partial:
                    raise ValueError(
                        "Audio stream ended with an incomplete final PCM frame "
                        f"(Content-Type={response.headers.get('Content-Type')!r})"
                    )
                output.audio_frames = total_samples
                output.audio_duration = (
                    float(total_samples) / float(sample_rate) if total_samples > 0 and sample_rate > 0 else 0.0
                )
                output.audio_rtf = defs.compute_audio_rtf(output.audio_latency or 0.0, output.audio_duration)
                output.audio_chunk_intervals_s = [
                    current - previous for previous, current in pairwise(chunk_arrival_times_s)
                ]
                if output.audio_duration <= 0:
                    logger.warning("Audio duration is zero")

                continuity_arrival_times_s = chunk_arrival_times_s
                continuity_chunk_sizes = chunk_sizes
                if wav_accounting is not None:
                    data_offset = wav_accounting.data_offset
                    data_end = data_offset + min(wav_accounting.data_declared, wav_accounting.data_bytes)
                    arrivals, sizes = [], []
                    pos = 0
                    playable = 0
                    bytes_per_frame = max(sample_width * channels, 1)
                    for _ts, _size in zip(chunk_arrival_times_s, chunk_sizes):
                        overlap = min(pos + _size, data_end) - max(pos, data_offset)
                        pos += _size
                        if overlap <= 0:
                            continue
                        prev = playable
                        playable += overlap
                        if prev >= bytes_per_frame:
                            arrivals.append(_ts)
                            sizes.append(overlap)
                        elif playable >= bytes_per_frame:
                            arrivals.append(_ts)
                            sizes.append(playable)
                    if arrivals:
                        continuity_arrival_times_s = arrivals
                        continuity_chunk_sizes = sizes
                        output.audio_ttfp = arrivals[0]
                continuity = compute_continuity_stats(
                    chunk_arrival_times_s=continuity_arrival_times_s,
                    chunk_bytes=continuity_chunk_sizes,
                    sample_rate=sample_rate,
                    sample_width=sample_width,
                    channels=channels,
                    threshold_s=_audio_continuity_threshold_s(),
                )
                output.audio_underrun_s = continuity.max_underrun_s
                output.audio_continuity_ok = continuity.is_continuous
                output.audio_underrun_event_count = continuity.underrun_event_count
                if pcm_capture is not None and pcm_capture:
                    try:
                        wer_pcm = bytes(pcm_capture)
                        if wav_accounting is not None:
                            data_payload = _wav_data_payload(pcm_capture)
                            if data_payload is not None:
                                wer_pcm = data_payload
                        output.tts_output_pcm_bytes = _pcm_s16le_to_seed_tts_wer_bytes(
                            wer_pcm,
                            sample_rate=sample_rate,
                            channels=channels,
                        )
                    except Exception as ex:
                        logger.warning("Seed-TTS WER PCM normalization failed: %s", ex)
                        output.tts_output_pcm_bytes = bytes(pcm_capture)
                if audio_dump is not None and not audio_dump_overflow:
                    pcm_out = bytes(audio_dump)
                    _release_audio_capture(audio_dump)
                    _schedule_streamed_pcm_save(
                        audio_save_dir,
                        pcm_out,
                        sample_rate=sample_rate,
                        channels=channels,
                        sample_width=sample_width,
                        request_tag=getattr(request_func_input, "request_id", None),
                        prompt=str(payload.get("input", request_func_input.prompt) or ""),
                        ttfp_ms=output.audio_ttfp * 1000.0,
                        rtf=output.audio_rtf,
                        raw_wav=wav_accounting is not None,
                        frames=total_samples if wav_accounting is not None else None,
                    )
                output.success = True
            else:
                output.error = response.reason or ""
                output.success = False
    except Exception:
        output.success = False
        output.error = traceback.format_exc()
        logger.error(f"ERROR: send request failed, reason is: {output.error}")
    finally:
        if audio_dump is not None:
            _release_audio_capture(audio_dump)
        if CAPTURE_AUDIO_STREAM_DETAILS.get():
            output.audio_stream_details = AudioStreamDetails(
                sample_rate=sample_rate,
                channels=channels,
                sample_width=sample_width,
                chunk_arrival_times_s=chunk_arrival_times_s,
                chunk_sizes_bytes=chunk_sizes,
                response_end_s=response_end_s,
            )

    if pbar:
        pbar.update(1)
    return output


async def async_request_music(
    request_func_input: RequestFuncInput, session: aiohttp.ClientSession, pbar: tqdm | None = None
) -> MixRequestFuncOutput:
    """Request one complete, non-streaming WAV from /v1/audio/speech."""
    api_url = request_func_input.api_url
    _validate_api_url(api_url, "OpenAI Audio Speech API", "audio/speech")
    payload = {
        "model": request_func_input.model_name or request_func_input.model,
        "input": request_func_input.prompt,
        "stream": False,
        "response_format": "wav",
    }
    _update_payload_common(payload, request_func_input)
    payload.update(stream=False, response_format="wav")
    payload.pop("stream_format", None)
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}"}
    _update_headers_common(headers, request_func_input)
    output = MixRequestFuncOutput(prompt_len=request_func_input.prompt_len)
    start = time.perf_counter()
    output.start_time = start
    try:
        async with session.post(api_url, json=payload, headers=headers) as response:
            audio = await response.read()
            if response.status != 200:
                raise ValueError(f"HTTP {response.status}: {audio[:500].decode(errors='replace')}")
            truncated = response.headers.get("X-Audio-Truncated", "").lower() == "true"
        with wave.open(io.BytesIO(audio), "rb") as wav:
            channels = wav.getnchannels()
            sample_width = wav.getsampwidth()
            sample_rate = wav.getframerate()
            frames = wav.getnframes()
            if channels <= 0 or sample_width <= 0 or sample_rate <= 0 or frames <= 0:
                raise ValueError("Expected a non-empty WAV response")
        elapsed = time.perf_counter() - start
        output.latency = elapsed
        output.audio_latency = elapsed
        output.audio_frames = frames
        output.audio_duration = frames / sample_rate
        output.audio_rtf = defs.compute_audio_rtf(elapsed, output.audio_duration)
        setattr(output, "wildsong_truncated", truncated)
        sample: WildSongSampleRequest | None = getattr(request_func_input, "wildsong_sample", None)
        if sample is not None and sample.audio_path:
            path = Path(sample.audio_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            await asyncio.to_thread(path.write_bytes, audio)
        output.success = True
    except (aiohttp.ClientError, OSError, ValueError, RuntimeError, wave.Error, EOFError):
        output.success = False
        output.error = traceback.format_exc()
    finally:
        if pbar:
            pbar.update(1)
    return output


#: Silence budget per Seed-TTS turn: a model-native duplex session generates
#: per audio unit, and the target text rides the session context, so the
#: silence only advances the clock. It stops at the turn's response.done --
#: a native model that keeps hearing silence after its turn may decide to
#: speak again, and the benchmark measures one response per utterance -- so
#: the budget is only spent on a turn the model is slow to take: it may
#: choose to listen on a few units first, and a turn that has not settled
#: when the budget runs out is reported with what the model did.
_SEED_TTS_SILENCE_SECONDS = 30.0
#: A native model normally answers the seeded text within this much silence;
#: a turn that needs more is logged so a slow-to-speak model shows in the run.
_SEED_TTS_PROMPT_RESPONSE_S = 12.0
#: MiniCPM-o emits 24 kHz mono; used to report audio_frames after the session closed.
_SEED_TTS_OUTPUT_SAMPLE_RATE_HZ = 24_000


def _seed_tts_turn_stall_report(events: object, response_offset: int, request_index: int, silence_s: float) -> str:
    """Explain a Seed-TTS turn that never settled: what the model did with the silence."""
    response_ids = list(getattr(events, "response_ids")[response_offset:])
    if not response_ids:
        return (
            f"Seed-TTS Realtime TTS turn {request_index} never started a response: the model listened "
            f"through {silence_s:.1f}s of silence and the wait that followed"
        )
    audio_bytes = getattr(events, "audio_bytes")
    response_text = getattr(events, "response_text")
    started = ", ".join(
        f"{response_id} ({len(audio_bytes(response_id))} audio bytes, text {response_text(response_id)!r})"
        for response_id in response_ids
    )
    return (
        f"Seed-TTS Realtime TTS turn {request_index} started {len(response_ids)} response(s) after "
        f"{silence_s:.1f}s of silence but none reached response.done: {started}"
    )


def _seed_tts_turn_response_id(events: object, response_offset: int, request_index: int) -> str:
    """The response id the Seed-TTS turn is measured on: the first one with audio.

    A model-native session answers the seeded text once, but nothing in the
    protocol stops it from speaking again on silence it hears afterwards, so
    a later audio response is the model's own and not a failed turn.
    """
    response_ids = getattr(events, "response_ids")
    audio_bytes = getattr(events, "audio_bytes")
    audio_response_ids = [response_id for response_id in response_ids[response_offset:] if audio_bytes(response_id)]
    if not audio_response_ids:
        raise RuntimeError(f"Seed-TTS Realtime TTS turn {request_index} produced no audio response")
    if len(audio_response_ids) > 1:
        logger.warning(
            "Seed-TTS Realtime TTS turn %d: model spoke again after its response (%d audio responses); "
            "measuring the first",
            request_index,
            len(audio_response_ids),
        )
    return audio_response_ids[0]


def _realtime_websocket_url(api_url: str) -> str:
    from vllm_omni.clients.duplex import build_realtime_url

    return build_realtime_url(api_url, None)


def _nonnegative_number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and np.isfinite(value) and value >= 0


def _apply_stage0_token_timings(
    output: MixRequestFuncOutput,
    raw_stages: list[object],
    *,
    expected_output_tokens: int,
) -> bool:
    """Populate aggregate token timing from complete per-response Stage 0 metrics."""
    output.itl = []
    output.text_latency = output.ttft
    output.tpot_measured = False

    stages: list[tuple[int, dict[str, object]]] = []
    for stage in raw_stages:
        if not isinstance(stage, dict):
            return False
        token_count = stage.get("output_token_count")
        if not isinstance(token_count, int) or isinstance(token_count, bool) or token_count < 0:
            return False
        stages.append((token_count, stage))

    if not stages or sum(count for count, _ in stages) != expected_output_tokens:
        return False

    timed = [(count - 1, stage) for count, stage in stages if count > 1]
    if not timed:
        return False

    measured_itls: list[float] = []
    exact_itls = True
    for intervals, stage in timed:
        values = stage.get("itls_ms")
        if (
            not isinstance(values, list)
            or len(values) != intervals
            or not all(_nonnegative_number(value) for value in values)
        ):
            exact_itls = False
            break
        measured_itls.extend(float(value) / 1000.0 for value in values if isinstance(value, int | float))
    if exact_itls:
        if sum(measured_itls) > 0:
            output.itl = measured_itls
            output.text_latency = output.ttft + sum(output.itl)
            output.tpot_measured = True
            return True

    weighted_tpot_ms = 0.0
    for intervals, stage in timed:
        tpot_ms = stage.get("tpot_ms")
        if not _nonnegative_number(tpot_ms) or not isinstance(tpot_ms, int | float) or tpot_ms <= 0:
            break
        weighted_tpot_ms += float(tpot_ms) * intervals
    else:
        decode_intervals = sum(intervals for intervals, _ in timed)
        weighted_tpot = weighted_tpot_ms / decode_intervals / 1000.0
        # ``calculate_metrics`` consumes a request-shaped latency. Preserve
        # the weighted per-response TPOT when projecting it onto the combined
        # output token count; gaps and TTFTs between turns are intentionally
        # excluded.
        output.text_latency = output.ttft + weighted_tpot * (expected_output_tokens - 1)
        output.tpot_measured = True
        return True

    return False


async def _async_request_omniinteract(
    request_func_input: RequestFuncInput,
    *,
    pbar: tqdm | None,
) -> MixRequestFuncOutput:
    from vllm_omni.clients.duplex import DuplexProtocolError

    case = getattr(request_func_input, "omniinteract_case", None)
    options = getattr(request_func_input, "omniinteract_options", None)
    output = MixRequestFuncOutput()
    output.prompt_len = request_func_input.prompt_len
    output.start_time = time.perf_counter()
    try:
        if case is None or not isinstance(options, OmniInteractSessionOptions):
            raise ValueError("OmniInteract RequestFuncInput is missing its dataset session layout")
        prepared_input = getattr(request_func_input, "omniinteract_prepared_input", None)
        if not isinstance(prepared_input, OmniInteractPreparedInput):
            raise ValueError("OmniInteract media must be prepared before benchmark request timing")
        headers = _get_headers()
        _update_headers_common(headers, request_func_input)
        config = OmniInteractBenchmarkConfig(
            endpoint=request_func_input.api_url,
            model=request_func_input.model_name or request_func_input.model,
            output_root=options.output_root,
            timeout_s=options.timeout_s,
            media_timeout_s=options.media_timeout_s,
            max_video_duration_s=options.max_video_duration_s,
            ref_audio=options.ref_audio,
            require_response=options.require_response,
            extra_headers=headers or None,
            extra_body=dict(request_func_input.extra_body or {}) or None,
            turn_detection=options.turn_detection,
            instructions=options.instructions,
        )
        case_result = await run_omniinteract_case(
            case,
            config,
            request_index=request_func_input.request_id or uuid.uuid4().hex,
            capture_artifacts=request_func_input.request_id is not None,
            prepared_input=prepared_input,
        )
        output.latency = case_result.latency_s
        output.generated_text = case_result.transcript
        output.output_tokens = case_result.output_tokens
        output.audio_duration = case_result.audio_bytes / (24_000 * 2)
        output.audio_frames = case_result.audio_bytes // 2
        session_metrics = case_result.duplex_session_metrics
        from vllm_omni.clients.duplex import metric_mean

        output.ttft = (metric_mean(session_metrics.get("ttft_ms")) or 0.0) / 1000.0
        output.audio_ttfp = (metric_mean(session_metrics.get("ttfp_ms")) or 0.0) / 1000.0
        output.audio_rtf = metric_mean(session_metrics.get("rtf")) or 0.0
        token_timing_measured = _apply_stage0_token_timings(
            output,
            [request_metric.get("stage0_tokens") for request_metric in case_result.duplex_request_metrics],
            expected_output_tokens=output.output_tokens,
        )
        if not token_timing_measured:
            if output.output_tokens > 1 or (output.output_tokens == 0 and output.generated_text):
                logger.warning(
                    "OmniInteract session %s omitted complete engine token timing; standard TPOT/ITL are unavailable",
                    case_result.session_id,
                )
        output.duplex_request_metrics = case_result.duplex_request_metrics
        output.stage_metrics_by_response = {
            response_id: snapshots
            for metric in case_result.duplex_request_metrics
            if isinstance((response_id := metric.get("response_id")), str)
            and isinstance((snapshots := metric.get("stage_metrics")), dict)
        }
        output.duplex_session_metrics = session_metrics
        output.success = case_result.success
        output.error = case_result.error
        if case_result.error_code in _DUPLEX_BACKEND_UNAVAILABLE_CODES:
            output.duplex_fatal_error_code = case_result.error_code
        if output.error:
            logger.error("OmniInteract Realtime request failed: %s", output.error)
        setattr(output, "omniinteract_case", case)
        setattr(output, "omniinteract_case_result", case_result)
    except Exception as exc:
        output.success = False
        if isinstance(exc, DuplexProtocolError):
            if exc.code in _DUPLEX_BACKEND_UNAVAILABLE_CODES:
                output.duplex_fatal_error_code = exc.code
            output.error = f"{exc.code}: {exc}"
        else:
            output.error = traceback.format_exc()
        logger.error("OmniInteract Realtime request failed: %s", output.error)
        if case is not None:
            case_result = OmniInteractCaseResult(
                subset=case.subset,
                video=str(case.video_path),
                output_dir="",
                error=output.error,
                error_code=exc.code if isinstance(exc, DuplexProtocolError) else None,
            )
            setattr(output, "omniinteract_case", case)
            setattr(output, "omniinteract_case_result", case_result)
    if pbar:
        pbar.update(1)
    return output


async def _async_request_duplex_eval(
    request: RequestFuncInput,
    *,
    pbar: tqdm | None,
    backend: str = "openai-realtime-duplex",
) -> MixRequestFuncOutput:
    from vllm_omni.benchmarks.duplex.omni_duplex_eval_runner import (
        AdmissionMetrics,
        generate_sample,
    )
    from vllm_omni.clients.duplex import DuplexProtocolError, metric_mean

    admission = AdmissionMetrics()
    output = MixRequestFuncOutput()
    output.prompt_len = request.prompt_len
    output.start_time = time.perf_counter()
    output.tpot_measured = False
    benchmark_name = "Duplex dataset"
    try:
        sample = getattr(request, "duplex_eval_sample", None)
        if not isinstance(sample, OmniDuplexEvalSampleRequest | FullDuplexBenchSampleRequest) or sample.sample is None:
            raise ValueError("Duplex dataset replay requires a dataset sample")
        benchmark_name = "Full-Duplex-Bench" if isinstance(sample, FullDuplexBenchSampleRequest) else "Omni-DuplexEval"
        # The benchmark's concurrency slot bounds live decoded inputs. Keep
        # preparation off the event loop and outside this session's latency;
        # throughput still includes any client preparation stalls.
        if isinstance(sample, FullDuplexBenchSampleRequest):
            prepared = await asyncio.to_thread(prepare_full_duplex_bench_sample, sample)
        else:
            prepared = await asyncio.to_thread(prepare_duplex_eval_sample, sample)
        headers = _get_headers()
        _update_headers_common(headers, request)
        result = None
        for attempt in range(_DUPLEX_EVAL_ATTEMPTS):
            # Restart the latency baseline every attempt: the sample measures
            # the session that produced its artifacts, not the discarded one.
            output.start_time = time.perf_counter()
            try:
                deadline = _omni_request_timeout_s()
                result = await asyncio.wait_for(
                    generate_sample(
                        sample.sample,
                        url=request.api_url,
                        model=request.model_name or request.model,
                        ref_audio=sample.ref_audio,
                        output_root=sample.response_root,
                        fps=sample.fps,
                        mix=sample.mix,
                        prepared=prepared,
                        admission=admission,
                        defer_artifacts=True,
                        request_deadline=time.monotonic() + deadline,
                        turn_detection=sample.turn_detection,
                        instructions=sample.instructions,
                        additional_headers=headers or None,
                        extra_body=dict(request.extra_body or {}),
                        backend=backend,
                    ),
                    timeout=deadline,
                )
            except asyncio.TimeoutError:
                # A timed-out attempt leaves no result to inspect, so it is
                # always retried once: worst case ~2x the per-request timeout.
                # ``generate_sample`` records its own timeouts in metadata
                # instead of raising, so one raised well before the deadline
                # is an inner ``wait_for`` (e.g. the configure handshake)
                # leaking, not this benchmark's timeout: log it as what it is.
                elapsed = time.perf_counter() - output.start_time
                inner_timeout = elapsed + 0.001 < deadline
                if attempt + 1 >= _DUPLEX_EVAL_ATTEMPTS:
                    raise
                output.duplex_retries += 1
                logger.warning(
                    "%s sample %s %s; retrying (%d/%d)",
                    benchmark_name,
                    sample.sample.id,
                    "timed out on an inner wait before the per-request timeout"
                    if inner_timeout
                    else "hit the per-request timeout",
                    attempt + 1,
                    _DUPLEX_EVAL_ATTEMPTS,
                )
                continue
            retryable = _duplex_retryable_stall(result)
            if retryable is not None and attempt + 1 < _DUPLEX_EVAL_ATTEMPTS:
                output.duplex_retries += 1
                logger.warning(
                    "%s sample %s stalled at the transport level (%s); retrying (%d/%d)",
                    benchmark_name,
                    sample.sample.id,
                    retryable,
                    attempt + 1,
                    _DUPLEX_EVAL_ATTEMPTS,
                )
                continue
            break
        if result is None:  # pragma: no cover - the loop either returns or raises
            raise RuntimeError("Duplex dataset replay produced no session result")
        # Next to ``*.meta.json`` so CI can tell a retried sample from a clean one.
        result.metadata["retry_count"] = output.duplex_retries
        if isinstance(sample, FullDuplexBenchSampleRequest):
            annotate_full_duplex_bench_result(sample, result)
        output.generated_text = " ".join(str(row["sentence"]) for row in result.timed_sentences)
        output.output_tokens = result.output_tokens
        output.audio_frames = result.audio_bytes // 2
        output.audio_duration = output.audio_frames / result.audio_sample_rate
        # calculate_metrics uses duplex_session_metrics to exclude missing
        # measurements; these typed defaults are not zero-valued samples.
        output.ttft = (metric_mean(result.session_metrics.get("ttft_ms")) or 0.0) / 1000
        output.audio_ttfp = (metric_mean(result.session_metrics.get("ttfp_ms")) or 0.0) / 1000
        output.audio_rtf = metric_mean(result.session_metrics.get("rtf")) or 0.0
        output.duplex_request_metrics = result.request_metrics
        output.duplex_session_metrics = result.session_metrics
        output.stage_metrics_by_response = {
            str(metric["response_id"]): snapshots
            for metric in result.request_metrics
            if metric.get("response_id") is not None and isinstance((snapshots := metric.get("stage_metrics")), dict)
        }
        _apply_stage0_token_timings(
            output,
            [row.get("stage0_tokens") for row in result.request_metrics],
            expected_output_tokens=result.output_tokens,
        )
        output.success = result.metadata.get("response_done") is True and not result.error
        # Name the stall reason: an unsuccessful sample with an empty error was
        # indistinguishable from one that never ran. A completed sample keeps
        # its advisory timeouts (a stalled close or ack) in metadata only.
        output.error = (result.error or (_duplex_stall_reason(result) or "")) if not output.success else ""
        if output.error:
            logger.error("%s sample %s failed: %s", benchmark_name, sample.sample.id, output.error)
        # Readiness/warmups run the identical session but retain no judge files.
        if request.request_id is not None:
            setattr(output, "duplex_eval_result", result)
    except DuplexProtocolError as exc:
        if exc.code in _DUPLEX_BACKEND_UNAVAILABLE_CODES:
            output.duplex_fatal_error_code = exc.code
        output.error = f"{exc.code}: {exc}"
        logger.error("%s Realtime request failed: %s", benchmark_name, output.error)
    except Exception:
        output.error = traceback.format_exc()
        logger.error("%s %s request failed: %s", benchmark_name, backend, output.error)
    if not output.success and admission.units_expected and output.duplex_session_metrics is None:
        from vllm_omni.benchmarks.duplex_session_metrics import failed_unit_metrics

        output.duplex_session_metrics = failed_unit_metrics(admission.units_expected)
    output.duplex_admission_retries = admission.retry_count
    output.duplex_admission_wait_ms = admission.wait_ms
    output.latency = time.perf_counter() - output.start_time
    if pbar:
        pbar.update(1)
    return output


class _RealtimeTTSProbe:
    """Explicit-session Realtime TTS driver over the public duplex client.

    Owns an :class:`EventCollector` (``.events``) so turn metrics can be read
    with controlled timestamps; the session handshake happens in
    :meth:`configure` because the benchmark decides the session shape at
    request time.
    """

    #: How long ``configure`` waits for a free duplex session. Every Seed-TTS
    #: utterance is one session and the deploy config admits ``max_sessions``
    #: of them, so a benchmark run above that concurrency queues for a slot
    #: rather than counting the server's (retryable) refusal as a failed
    #: request.
    _SESSION_SLOT_WAIT_S = 120.0

    def __init__(self, url: str) -> None:
        from vllm_omni.clients.duplex import EventCollector

        self._url = url
        self.events: EventCollector = EventCollector()
        self._client: DuplexClient | None = None
        self._consume_task: asyncio.Task[None] | None = None

    async def __aenter__(self) -> "_RealtimeTTSProbe":
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        if self._client is not None:
            await self._client.__aexit__(exc_type, exc, tb)
        if self._consume_task is not None:
            try:
                await asyncio.wait_for(self._consume_task, timeout=5.0)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                self._consume_task.cancel()

    async def configure(
        self,
        model: str,
        *,
        output_audio_format: str = "pcm16",
        instructions: str | None = None,
        auto_response: bool = False,
        extra_body: dict[str, object] | None = None,
        timeout_s: float = 120.0,
    ) -> None:
        from vllm_omni.clients.duplex import (
            AudioFormat,
            DuplexClient,
            DuplexProtocolError,
            SessionConfig,
        )

        session_extra_body: dict[str, object] = dict(extra_body or {})
        config = SessionConfig(
            output_audio=AudioFormat(output_audio_format, 24_000),
            instructions=instructions,
            auto_response=auto_response,
            overlap_policy="listen_only",
            playback_commit_policy="ack_only",
            extra_body=session_extra_body,
        )
        deadline = time.monotonic() + self._SESSION_SLOT_WAIT_S
        delay_s = 0.25
        waited = False
        while True:
            # A failed handshake closes the socket on the client's side, so
            # a refused attempt leaves nothing behind to clean up.
            client = DuplexClient(
                self._url,
                model=model,
                config=config,
                reconnect=None,
                heartbeat_interval_s=None,
                handshake_timeout_s=timeout_s,
            )
            try:
                await client.__aenter__()
            except DuplexProtocolError as exc:
                if exc.code != "resource_exhausted" or time.monotonic() >= deadline:
                    raise
                if not waited:
                    logger.info(
                        "Seed-TTS Realtime TTS: no free duplex session (%s); waiting for a slot",
                        exc,
                    )
                    waited = True
                await asyncio.sleep(delay_s)
                delay_s = min(delay_s * 2.0, 2.0)
                continue
            self._client = client
            break
        self._client.attach_event_collector(self.events)
        self._consume_task = asyncio.create_task(self.events.consume(self._client))

    async def send(self, event: dict[str, object]) -> None:
        assert self._client is not None
        await self._client.send(event)

    async def acknowledge_playback(self) -> None:
        from vllm_omni.clients.duplex import acknowledge_collected_playback

        assert self._client is not None
        await acknowledge_collected_playback(self._client, self.events)

    async def stream_silence(
        self,
        *,
        seconds: float,
        chunk_ms: int = 200,
        until: Callable[[], bool] | None = None,
    ) -> float:
        """Append silent PCM16 units so a model-native session has units to speak on.

        A duplex model generates per audio unit. The target text rides the
        session context (``duplex_initial_user_text``), so the audio only has
        to advance the clock; silence keeps it from adding content of its own.
        Streams in real time for at most ``seconds``, stopping as soon as
        ``until`` holds, and returns the seconds actually appended.
        """
        assert self._client is not None
        input_format = self._client.config.input_audio
        chunk = bytes(max(input_format.byte_count(chunk_ms), input_format.bytes_per_sample))
        chunk_s = input_format.duration_ms(len(chunk)) / 1000.0
        streamed_s = 0.0
        while streamed_s < seconds and not (until is not None and until()):
            await self._client.append_audio(chunk, is_speech=False)
            streamed_s += chunk_s
            await asyncio.sleep(chunk_s)
        return streamed_s

    async def close_session(self, *, timeout_s: float = 20.0) -> None:
        assert self._client is not None
        await self._client.close(timeout_s=timeout_s)

    async def turn_session_stats(self, response_id: str, *, timeout_s: float = 5.0) -> dict[str, object]:
        """Server-side busy RTF and stall ratio of the turn that produced ``response_id`` (RFC #8325).

        Empty when the server does not collect session stats. Polls until the
        turn's metrics are final, within one overall ``timeout_s``. The stats are
        auxiliary: a query that times out, a closed session or a server error
        leaves the turn's client metrics intact and reports ``server_stats_final:
        False``, never a number.
        """
        from vllm_omni.benchmarks.duplex_session_metrics import (
            session_stats_turn_metrics,
        )
        from vllm_omni.clients.duplex import DuplexClientError

        assert self._client is not None
        capabilities = (self._client.session_info or {}).get("capabilities")
        if not isinstance(capabilities, Mapping) or capabilities.get("supports_session_stats") is not True:
            return {}
        deadline = time.monotonic() + timeout_s
        metrics: dict[str, object] = {"final": False}
        turn: Mapping[str, object] | None = None
        while (remaining := deadline - time.monotonic()) > 0:
            try:
                stats = await self._client.get_session_stats(timeout_s=remaining)
            except (asyncio.TimeoutError, DuplexClientError) as exc:
                logger.warning("Seed-TTS session stats unavailable for %s: %s", response_id, exc)
                break
            turns = stats.get("turns")
            turn = next(
                (
                    candidate
                    for candidate in (turns if isinstance(turns, list) else ())
                    if isinstance(candidate, Mapping) and response_id in (candidate.get("response_ids") or ())
                ),
                None,
            )
            stages = stats.get("stages")
            stage_ids = (
                [stage["stage_id"] for stage in stages if isinstance(stage, Mapping)]
                if isinstance(stages, list)
                else None
            )
            metrics = session_stats_turn_metrics(turn, stage_ids=stage_ids) if turn is not None else {"final": False}
            if metrics.get("final") or metrics.get("missing_stage_ids"):
                # Missing stages will not report later: the turn is already final.
                break
            await asyncio.sleep(min(0.1, max(0.0, deadline - time.monotonic())))
        chunks = turn.get("chunks") if turn is not None else None
        stage_ids = sorted(
            {
                work["stage_id"]
                for chunk in (chunks if isinstance(chunks, list) else ())
                for work in chunk.get("stage_work") or ()
                if work.get("spans")
            }
        )
        return {
            "busy_rtf": metrics.get("busy_rtf"),
            "stall_ratio": metrics.get("stall_ratio"),
            "server_generation_ms": metrics.get("generation_ms"),
            "server_turn_span_ms": metrics.get("turn_span_ms"),
            "server_stall_ms": metrics.get("stall_ms"),
            "server_audio_ms": metrics.get("audio_ms"),
            "server_stats_final": bool(metrics.get("final")),
            "server_missing_stage_ids": metrics.get("missing_stage_ids", []),
            # Stages that reported work for the turn: shows the chunk id reached each stage.
            "server_stage_ids": stage_ids,
        }


async def async_request_openai_realtime_duplex(
    request_func_input: RequestFuncInput,
    session: aiohttp.ClientSession,
    pbar: tqdm | None = None,
) -> MixRequestFuncOutput:
    from vllm_omni.clients.duplex import (
        summarize_session_request_metrics,
        wait_for_condition,
    )

    del session
    if getattr(request_func_input, "long_video_sample", None) is not None:
        headers = _get_headers()
        _update_headers_common(headers, request_func_input)
        return await request_long_video(
            request_func_input,
            MixRequestFuncOutput(),
            headers=headers,
            pbar=pbar,
            total_timeout_s=_omni_request_timeout_s(),
        )
    if getattr(request_func_input, "omniinteract_case", None) is not None:
        return await _async_request_omniinteract(request_func_input, pbar=pbar)
    if getattr(request_func_input, "duplex_eval_sample", None) is not None:
        return await _async_request_duplex_eval(request_func_input, pbar=pbar)
    output = MixRequestFuncOutput()
    output.prompt_len = request_func_input.prompt_len
    output.start_time = time.perf_counter()
    speech_extra = getattr(request_func_input, "seed_tts_speech_extra", None)
    if not isinstance(speech_extra, dict):
        speech_extra = {}
    else:
        speech_extra = dict(speech_extra)
    speech_extra["return_stage_metrics"] = True
    configured_turns = getattr(request_func_input, "seed_tts_turns", ())
    turn_prompts = [
        (
            str(getattr(turn, "utterance_id", "") or ""),
            str(getattr(turn, "target_text", "") or ""),
        )
        for turn in configured_turns
        if str(getattr(turn, "target_text", "") or "").strip()
    ]
    if not turn_prompts:
        turn_prompts = [("", request_func_input.prompt)]
    session_id = f"seed-tts-{request_func_input.request_id or uuid.uuid4().hex}"
    silence_seconds = float(getattr(request_func_input, "seed_tts_silence_seconds", 0.0) or _SEED_TTS_SILENCE_SECONDS)
    turn_metrics: list[dict[str, object]] = []
    turn_timings: list[dict[str, object]] = []
    turn_pcm_bytes: list[bytes] = []
    turn_transcripts: list[str] = []
    output.stage_metrics_by_response = {}
    measurement_origin = {
        "ttft": "first silence append client send to first non-empty text delta",
        "ttfp": "first silence append client send to first audio packet",
        "rtf": "request-start-to-last-audio receive time divided by emitted audio duration",
    }
    try:
        # One session per utterance. A model-native duplex session takes its
        # text once, in the session context (``duplex_initial_user_text``), so
        # a session cannot be re-seeded for a second target text.
        for request_index, (utterance_id, target_text) in enumerate(turn_prompts):
            async with _RealtimeTTSProbe(_realtime_websocket_url(request_func_input.api_url)) as client:
                await client.configure(
                    request_func_input.model_name or request_func_input.model,
                    output_audio_format="pcm16",
                    instructions=getattr(
                        request_func_input,
                        "seed_tts_system_prompt",
                        SEED_TTS_DEFAULT_OMNI_SYSTEM_PROMPT,
                    ),
                    auto_response=True,
                    extra_body={
                        **speech_extra,
                        "duplex_initial_user_text": target_text,
                        "force_listen_count": 0,
                    },
                    timeout_s=120.0,
                )
                response_offset = len(client.events.response_ids)
                done_before = client.events.count("response.done")
                errors_before = len(client.events.errors())

                def turn_settled() -> bool:
                    return (
                        client.events.count("response.done") > done_before
                        or len(client.events.errors()) > errors_before
                    )

                turn_started_at_s = time.monotonic()
                silence_s = await client.stream_silence(seconds=silence_seconds, until=turn_settled)
                if silence_s > _SEED_TTS_PROMPT_RESPONSE_S:
                    logger.warning(
                        "Seed-TTS Realtime TTS turn %d: the model took %.1fs of silence to settle its response",
                        request_index,
                        silence_s,
                    )
                try:
                    await wait_for_condition(
                        turn_settled,
                        timeout_s=180.0,
                        label=f"Seed-TTS Realtime TTS turn {request_index} response.done",
                    )
                except TimeoutError as exc:
                    raise RuntimeError(
                        _seed_tts_turn_stall_report(client.events, response_offset, request_index, silence_s)
                    ) from exc
                errors = client.events.errors()
                if len(errors) > errors_before:
                    raise RuntimeError(f"Seed-TTS Realtime TTS server error: {errors[-1]}")
                response_id = _seed_tts_turn_response_id(client.events, response_offset, request_index)
                timing = client.events.timing_summary(
                    after_s=turn_started_at_s,
                    input_committed_at_s=turn_started_at_s,
                    response_id=response_id,
                    measurement_origin=measurement_origin,
                )
                request_metrics = timing.get("request_metrics")
                if not isinstance(request_metrics, dict):
                    raise RuntimeError(f"Seed-TTS duplex audio turn {response_id} omitted per-request metrics")
                turn_timings.append(timing)
                if isinstance((snapshots := timing.get("stage_metrics")), dict):
                    # Response IDs are scoped to each per-utterance session.
                    output.stage_metrics_by_response[f"{request_index}:{response_id}"] = snapshots
                metric = {
                    "session_id": session_id,
                    "request_index": request_index,
                    "utterance_id": utterance_id or None,
                    "response_id": response_id,
                    **request_metrics,
                    # The client reports raw data only; the RTF is derived
                    # here with the canonical server-side definition.
                    "rtf": _audio_rtf_from_raw_metric(request_metrics),
                }
                client_rtf = _audio_rtf_from_raw_metric(
                    {
                        "audio_generation_ms": request_metrics.get("client_audio_generation_ms"),
                        "audio_duration_ms": request_metrics.get("audio_duration_ms"),
                    }
                )
                if client_rtf is not None:
                    metric["client_rtf"] = client_rtf
                metric.update(await client.turn_session_stats(response_id))
                turn_metrics.append(metric)
                response_audio = client.events.audio_bytes(response_id)
                turn_pcm_bytes.append(
                    _pcm_s16le_to_seed_tts_wer_bytes(
                        response_audio,
                        sample_rate=client.events.output_sample_rate_hz,
                        channels=1,
                    )
                )
                turn_transcripts.append(client.events.response_text(response_id))
                await client.acknowledge_playback()
                await client.close_session(timeout_s=30.0)
        request_finished_at = time.perf_counter()
        session_metrics = summarize_session_request_metrics(
            turn_metrics,
            session_id=session_id,
        )

        output.generated_text = " ".join(filter(None, turn_transcripts))
        from vllm_omni.clients.duplex import metric_mean

        output.ttft = (metric_mean(session_metrics.get("ttft_ms")) or 0.0) / 1000.0
        output.audio_ttfp = (metric_mean(session_metrics.get("ttfp_ms")) or 0.0) / 1000.0
        output.audio_rtf = metric_mean(session_metrics.get("rtf")) or 0.0
        output.audio_duration = (
            sum(
                (_as_float(metric.get("audio_duration_ms")) for metric in turn_metrics),
                start=0.0,
            )
            / 1000.0
        )
        output.audio_frames = int(output.audio_duration * _SEED_TTS_OUTPUT_SAMPLE_RATE_HZ)
        output.latency = request_finished_at - output.start_time
        output.tts_turn_pcm_bytes = turn_pcm_bytes
        output.tts_output_pcm_bytes = b"".join(turn_pcm_bytes)
        if _DUPLEX_METRIC_AGGREGATION == "response" or bool(
            (request_func_input.extra_body or {}).get("save_duplex_request_metrics")
        ):
            output.duplex_request_metrics = turn_metrics
            output.duplex_session_metrics = session_metrics
        output.output_tokens = sum(
            int(stage0.get("output_token_count") or 0)
            for timing in turn_timings
            if isinstance((stage0 := timing.get("stage0_tokens")), dict)
        )
        token_timing_measured = _apply_stage0_token_timings(
            output,
            [timing.get("stage0_tokens") for timing in turn_timings],
            expected_output_tokens=output.output_tokens,
        )
        if not token_timing_measured and output.output_tokens > 1:
            logger.warning(
                "Realtime TTS session %s omitted complete engine token timing; standard TPOT/ITL are unavailable",
                session_id,
            )
        output.success = True
    except Exception:
        output.success = False
        output.error = traceback.format_exc()
        logger.error(
            "Seed-TTS Realtime TTS request failed: %s",
            output.error,
        )
    if pbar:
        pbar.update(1)
    return output


async def async_request_openai_live(
    request_func_input: RequestFuncInput,
    session: aiohttp.ClientSession,
    pbar: tqdm | None = None,
) -> MixRequestFuncOutput:
    """OpenAI Live ``/v1/live/sessions`` sessions; Omni-DuplexEval samples only."""
    del session
    if getattr(request_func_input, "duplex_eval_sample", None) is not None:
        return await _async_request_duplex_eval(request_func_input, pbar=pbar, backend="openai-live")
    output = MixRequestFuncOutput()
    output.prompt_len = request_func_input.prompt_len
    output.error = "--backend openai-live requires --dataset-name omni-duplex-eval"
    if pbar:
        pbar.update(1)
    return output


async def async_request_openai_realtime_chat(
    request_func_input: RequestFuncInput,
    session: aiohttp.ClientSession,
    pbar: tqdm | None = None,
) -> MixRequestFuncOutput:
    from vllm_omni.benchmarks.realtime_seed_tts import run_realtime_seed_tts

    del session
    output = MixRequestFuncOutput()
    # This backend observes client response timings, not engine token timings.
    # Tokenizer fallback must not turn those timings into TPOT samples.
    output.tpot_measured = False
    output.output_tokens = 0
    output.prompt_len = request_func_input.prompt_len
    output.start_time = time.perf_counter()
    try:
        metrics = await run_realtime_seed_tts(request_func_input)
        for key, value in metrics.items():
            setattr(output, key, value)
        output.success = True
    except Exception:
        output.success = False
        output.error = traceback.format_exc()
        logger.error("Seed-TTS Realtime chat request failed: %s", output.error)
    if pbar:
        pbar.update(1)
    return output


ASYNC_REQUEST_FUNCS["openai-realtime-chat"] = async_request_openai_realtime_chat
ASYNC_REQUEST_FUNCS["realtime-video"] = async_request_realtime_video
if "openai-realtime-chat" not in OPENAI_COMPATIBLE_BACKENDS:
    OPENAI_COMPATIBLE_BACKENDS.append("openai-realtime-chat")


ASYNC_REQUEST_FUNCS["openai-chat-omni"] = async_request_openai_chat_omni_completions
if "openai-chat-omni" not in OPENAI_COMPATIBLE_BACKENDS:
    OPENAI_COMPATIBLE_BACKENDS.append("openai-chat-omni")

ASYNC_REQUEST_FUNCS["/v1/images/edits"] = async_request_openai_image_edits_omni
if "/v1/images/edits" not in OPENAI_COMPATIBLE_BACKENDS:
    OPENAI_COMPATIBLE_BACKENDS.append("/v1/images/edits")

ASYNC_REQUEST_FUNCS["/v1/images/generations"] = async_request_openai_image_generations_omni
if "/v1/images/generations" not in OPENAI_COMPATIBLE_BACKENDS:
    OPENAI_COMPATIBLE_BACKENDS.append("/v1/images/generations")

ASYNC_REQUEST_FUNCS["/v1/videos"] = async_request_openai_videos_omni
if "/v1/videos" not in OPENAI_COMPATIBLE_BACKENDS:
    OPENAI_COMPATIBLE_BACKENDS.append("/v1/videos")

ASYNC_REQUEST_FUNCS["openai-audio-speech"] = async_request_openai_audio_speech
ASYNC_REQUEST_FUNCS["music"] = async_request_music
if "music" not in OPENAI_COMPATIBLE_BACKENDS:
    OPENAI_COMPATIBLE_BACKENDS.append("music")
if "openai-audio-speech" not in OPENAI_COMPATIBLE_BACKENDS:
    OPENAI_COMPATIBLE_BACKENDS.append("openai-audio-speech")

ASYNC_REQUEST_FUNCS["openai-realtime-duplex"] = async_request_openai_realtime_duplex
if "openai-realtime-duplex" not in OPENAI_COMPATIBLE_BACKENDS:
    OPENAI_COMPATIBLE_BACKENDS.append("openai-realtime-duplex")
ASYNC_REQUEST_FUNCS["openai-live"] = async_request_openai_live
if "openai-live" not in OPENAI_COMPATIBLE_BACKENDS:
    OPENAI_COMPATIBLE_BACKENDS.append("openai-live")
ASYNC_REQUEST_FUNCS["openai-realtime-tts"] = async_request_openai_realtime_duplex
if "openai-realtime-tts" not in OPENAI_COMPATIBLE_BACKENDS:
    OPENAI_COMPATIBLE_BACKENDS.append("openai-realtime-tts")

ASYNC_REQUEST_FUNCS["openai-image-edits-omni"] = async_request_openai_image_edits_omni
if "openai-image-edits-omni" not in OPENAI_COMPATIBLE_BACKENDS:
    OPENAI_COMPATIBLE_BACKENDS.append("openai-image-edits-omni")

# Daily-Omni backend for audio-visual reasoning benchmark
# Reuses openai-chat-omni completions for video+text understanding
ASYNC_REQUEST_FUNCS["daily-omni"] = async_request_openai_chat_omni_completions
if "daily-omni" not in OPENAI_COMPATIBLE_BACKENDS:
    OPENAI_COMPATIBLE_BACKENDS.append("daily-omni")

# SOVBench-O backend: one chat-completions request per turn, chained in session order
# so each turn's history can use the model's own previous predictions (issue #10954).
ASYNC_REQUEST_FUNCS["sovbench-o"] = async_request_sovbench_o_completions
if "sovbench-o" not in OPENAI_COMPATIBLE_BACKENDS:
    OPENAI_COMPATIBLE_BACKENDS.append("sovbench-o")

# Backends whose request body is a completions / chat completions request, the
# protocols that accept ``cache_salt``. Speech derives its own server-side salt
# and drops unknown fields; multimodal processor caches are not keyed by it.
CACHE_SALT_BACKENDS = frozenset({"openai", "openai-chat", "openai-chat-omni", "daily-omni", "sovbench-o"})

_ISOLATE_PREFIX_CACHE = False


def set_isolate_prefix_cache(enabled: bool) -> None:
    global _ISOLATE_PREFIX_CACHE
    _ISOLATE_PREFIX_CACHE = enabled


# ruff: noqa: E402
# Prevent import order from causing patch failures
from vllm.benchmarks import serve
from vllm.benchmarks.lib.ready_checker import wait_for_endpoint
from vllm.benchmarks.serve import (
    TaskType,
    calculate_metrics_for_embeddings,
    get_request,
)

from vllm_omni.benchmarks.metrics.metrics import (
    MultiModalsBenchmarkMetrics,
    calculate_metrics,
    has_metric_samples,
    measured_audio_ttfp,
    metric_result_fields,
    validate_goodput_config,
)

# ruff: noqa: E402

benchmark_old = serve.benchmark


def check_goodput_args(args: argparse.Namespace) -> dict[str, float]:
    """Parse goodput SLOs with vLLM-Omni request-level metrics."""
    if not args.goodput:
        return {}

    goodput_config_dict = serve.parse_goodput(args.goodput)
    validate_goodput_config(goodput_config_dict)
    return goodput_config_dict


def _merge_overrides(base: dict | None, overrides: dict | None) -> dict | None:
    """Merge benchmark extra_body with per-request overrides.

    vLLM 0.24 removed the private helper from ``vllm.benchmarks.serve``.
    Keep the same shallow-merge behavior here, with request overrides winning.
    """
    if not base and not overrides:
        return None
    merged = dict(base or {})
    merged.update(overrides or {})
    return merged


def _salted_copy(rfi: RequestFuncInput, salt: str | None) -> RequestFuncInput:
    """Copy with a default ``cache_salt``; an explicit one wins.

    ``copy``, not ``dataclasses.replace``: the ``_attach_*`` helpers add
    attributes outside the dataclass fields, which ``replace`` would drop.
    """
    out = copy.copy(rfi)
    if salt is not None:
        out.extra_body = {"cache_salt": salt, **(rfi.extra_body or {})}
    return out


def _cancelled_after_timeout_output(request: RequestFuncInput) -> MixRequestFuncOutput:
    output = MixRequestFuncOutput(
        success=False,
        prompt_len=request.prompt_len,
        error="Cancelled after another benchmark request timed out.",
        cancelled_after_timeout=True,
    )
    output.start_time = time.perf_counter()
    return output


def _finalize_wildsong(
    input_requests: list[SampleRequest],
    outputs: list[MixRequestFuncOutput],
    elapsed: float,
) -> dict[str, Any] | None:
    samples = [request for request in input_requests if isinstance(request, WildSongSampleRequest)]
    if not samples:
        return None
    from vllm_omni.benchmarks.data_modules.wildsong_eval import score as score_wildsong
    from vllm_omni.benchmarks.data_modules.wildsong_eval import summarize as summarize_wildsong
    from vllm_omni.benchmarks.data_modules.wildsong_eval import write_results

    rows: list[dict[str, Any]] = []
    for sample, output in zip(samples, outputs, strict=True):
        row = {
            "id": sample.prompt_id * sample.candidates_per_prompt + sample.candidate_index,
            "prompt_id": sample.prompt_id,
            "candidate_index": sample.candidate_index,
            "input": sample.prompt,
            "instructions": (sample.request_overrides or {}).get("instructions", ""),
            "language": sample.language,
            "truncated": bool(getattr(output, "wildsong_truncated", False)),
            "generated": bool(output.success),
        }
        if output.success:
            row.update(e2el_s=output.latency, audio_s=output.audio_duration, rtf=output.audio_rtf)
            if sample.audio_path:
                row["audio"] = Path(sample.audio_path).name
        else:
            row["generation_error"] = output.error
        rows.append(row)

    output_dir = Path(samples[0].output_dir) if samples[0].output_dir else None
    scoring_start = time.perf_counter()
    if samples[0].per_eval:
        if output_dir is None:
            raise ValueError("--wildsong-per-eval requires --wildsong-output-dir")
        score_wildsong(rows, output_dir, samples[0].asr_repeats)
    summary = summarize_wildsong(rows, elapsed)
    summary.update(
        **(samples[0].workload_metadata or {}),
        candidates_per_prompt=samples[0].candidates_per_prompt,
        asr_repeats=samples[0].asr_repeats if samples[0].per_eval else 0,
        num_prompts=len({sample.prompt_id for sample in samples}),
        scoring_wall_s=time.perf_counter() - scoring_start if samples[0].per_eval else None,
    )
    summary["workload_sha256"] = hashlib.sha256(
        json.dumps(
            [
                {
                    "prompt_id": sample.prompt_id,
                    "candidate_index": sample.candidate_index,
                    "input": sample.prompt,
                    "instructions": (sample.request_overrides or {}).get("instructions", ""),
                    "extra_params": (sample.request_overrides or {}).get("extra_params", {}),
                }
                for sample in samples
            ],
            ensure_ascii=False,
            sort_keys=True,
        ).encode()
    ).hexdigest()
    if samples[0].per_eval:
        from vllm_omni.benchmarks.data_modules.seed_tts_eval import (
            OFFICIAL_WHISPER_HF_ID,
            PARAFORMER_MODEL_ID,
        )

        summary["asr_models"] = {
            "en": os.getenv("SEED_TTS_HF_WHISPER_MODEL", "").strip() or OFFICIAL_WHISPER_HF_ID,
            "zh": PARAFORMER_MODEL_ID,
        }
    if output_dir is not None:
        write_results(output_dir, rows, summary)
    generated = summary["generated"]
    if generated != summary["requested"]:
        raise RuntimeError(f"WildSongBench generated {generated}/{summary['requested']} candidates")
    if samples[0].per_eval and summary["scored"] != generated:
        raise RuntimeError(f"WildSongBench scored {summary['scored']}/{generated} generated candidates")
    return summary


async def _gather_request_outputs(
    tasks: list[asyncio.Task[MixRequestFuncOutput]],
    request_inputs: list[RequestFuncInput],
    *,
    pbar: tqdm | None = None,
) -> list[MixRequestFuncOutput]:
    """Gather in request order and cancel unfinished work after the first timeout."""
    if len(tasks) != len(request_inputs):
        raise ValueError("request task and input counts must match")
    outputs: list[MixRequestFuncOutput | None] = [None] * len(tasks)
    task_indexes = {task: index for index, task in enumerate(tasks)}
    pending = set(tasks)
    try:
        while pending:
            done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            timed_out = False
            for task in done:
                output = task.result()
                outputs[task_indexes[task]] = output
                timed_out |= bool(getattr(output, "timed_out", False))
            if not timed_out:
                continue

            ordered_pending = [task for task in tasks if task in pending]
            logger.error(
                "Benchmark request timed out; cancelling %d queued or in-flight requests",
                len(ordered_pending),
            )
            for task in ordered_pending:
                task.cancel()
            settled = await asyncio.gather(*ordered_pending, return_exceptions=True)
            unexpected: BaseException | None = None
            for task, result in zip(ordered_pending, settled, strict=True):
                index = task_indexes[task]
                if isinstance(result, asyncio.CancelledError):
                    outputs[index] = _cancelled_after_timeout_output(request_inputs[index])
                    if pbar is not None:
                        pbar.update(1)
                elif isinstance(result, BaseException):
                    unexpected = unexpected or result
                else:
                    outputs[index] = result
            pending.clear()
            if unexpected is not None:
                raise unexpected
    finally:
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

    if any(output is None for output in outputs):
        raise RuntimeError("benchmark request gathering produced incomplete outputs")
    return [output for output in outputs if output is not None]


_PROFILE_CLEANUP_TIMEOUT_S = 120


async def _request_profile(url: str, session: aiohttp.ClientSession, extra_headers: dict | None) -> str | None:
    """Return a rejection reason when the server confirms the request failed."""
    async with session.post(url, headers=_get_headers() | (extra_headers or {})) as response:
        if response.status >= 500 or response.status == 408:
            response.raise_for_status()
        return None if response.status == 200 else f"{response.status} {response.reason or ''}".strip()


@contextlib.asynccontextmanager
async def _profile_replay(enabled, base_url, session, extra_headers):
    if not enabled:
        yield {}
        return
    profile_status: dict[str, str | None] = {"profile_stop_error": None}
    print("Starting profiler...")
    start = asyncio.create_task(_request_profile(base_url + "/start_profile", session, extra_headers))

    async def stop_after_start():
        # Cancellation can arrive after the server enabled profiling but before its reply.
        try:
            rejection = await asyncio.wait_for(start, _PROFILE_CLEANUP_TIMEOUT_S)
        except (TimeoutError, aiohttp.ClientError) as exc:
            logger.warning(
                "Profiler start acknowledgement unavailable (%r), attempting to stop profiling",
                exc,
            )
        else:
            if rejection is not None:
                return
        print("Stopping profiler...")
        stop = _request_profile(base_url + "/stop_profile", session, extra_headers)
        # Let normal trace exports use the HTTP session timeout.
        rejection = await stop if replay_completed else await asyncio.wait_for(stop, _PROFILE_CLEANUP_TIMEOUT_S)
        if rejection is not None:
            raise RuntimeError(rejection)

    replay_completed = False
    try:
        rejection = await asyncio.shield(start)
        if rejection is not None:
            raise RuntimeError(f"Failed to start profiler: {rejection}")
        yield profile_status
        replay_completed = True
    finally:
        cleanup = asyncio.create_task(stop_after_start())
        try:
            await asyncio.shield(cleanup)
        except asyncio.CancelledError:
            # A cancellation during trace export must also keep the session open for the stop request.
            try:
                await asyncio.wait_for(cleanup, _PROFILE_CLEANUP_TIMEOUT_S)
            except Exception as exc:
                logger.error("Profiler cleanup failed after cancellation: %r", exc)
            raise
        except Exception as exc:
            detail = str(exc) or type(exc).__name__
            if isinstance(exc, aiohttp.ClientResponseError):
                detail = f"{exc.status} {exc.message}".strip()
            if replay_completed:
                # Return the failure with the measurements so the serving entry point can save both.
                profile_status["profile_stop_error"] = detail
            logger.error("Failed to stop profiler: %s", detail)


async def benchmark(
    task_type: TaskType,
    endpoint_type: str,
    api_url: str,
    base_url: str,
    model_id: str,
    model_name: str,
    tokenizer: TokenizerLike | None,
    input_requests: list[SampleRequest],
    logprobs: int | None,
    request_rate: float,
    burstiness: float,
    disable_tqdm: bool,
    num_warmups: int,
    profile: bool,
    selected_percentile_metrics: list[str],
    selected_percentiles: list[float],
    ignore_eos: bool,
    goodput_config_dict: dict[str, float],
    max_concurrency: int | None,
    lora_modules: Iterable[str] | None,
    extra_headers: dict | None,
    extra_body: dict | None,
    lora_assignment: Literal["random", "round-robin"] = "random",
    ramp_up_strategy: Literal["linear", "exponential"] | None = None,
    ramp_up_start_rps: int | None = None,
    ramp_up_end_rps: int | None = None,
    ready_check_timeout_sec: int = 600,
    ssl_context: ssl.SSLContext | bool | None = None,
    self_timed: bool = False,
    probe_request_rate: float = 0.0,
):
    try:
        request_func = ASYNC_REQUEST_FUNCS[endpoint_type]
    except KeyError:
        raise ValueError(f"Unknown backend: {endpoint_type}") from None
    request_func = bind_c3_request_func(input_requests, request_func, output_factory=MixRequestFuncOutput)

    if _ISOLATE_PREFIX_CACHE:
        if endpoint_type not in CACHE_SALT_BACKENDS:
            raise ValueError("--omni-isolate-prefix-cache requires a chat/completions backend")
        if (extra_body or {}).get("cache_salt") is not None or any(
            (request.request_overrides or {}).get("cache_salt") is not None for request in input_requests
        ):
            raise ValueError("--omni-isolate-prefix-cache cannot be combined with an explicit cache_salt")
    measurement_salt = uuid.uuid4().hex if _ISOLATE_PREFIX_CACHE else None

    # Reuses connections across requests to reduce TLS handshake overhead.
    ssl_setting = ssl_context if ssl_context is not None else ("https://" in api_url)
    session = _build_benchmark_session(max_concurrency, ssl_setting)
    print(f"Per-request timeout: {_omni_request_timeout_s():g}s")

    print("Starting initial single prompt test run...")
    test_prompt, test_prompt_len, test_output_len, test_mm_content = (
        input_requests[0].prompt,
        input_requests[0].prompt_len,
        input_requests[0].expected_output_len,
        input_requests[0].multi_modal_data,
    )
    # The ready check and each warmup get a private salt, so their AR prefix-KV
    # blocks neither hit each other (warmup then runs the measured run's prefill
    # shapes) nor serve the measured requests. Only those blocks are isolated.
    warmup_scope = uuid.uuid4().hex if endpoint_type in CACHE_SALT_BACKENDS else None
    test_extra_body = _merge_overrides(extra_body, input_requests[0].request_overrides)
    test_chat_messages = input_requests[0].chat_messages

    assert (
        test_mm_content is None
        or isinstance(test_mm_content, dict)
        or (isinstance(test_mm_content, list) and all(isinstance(item, dict) for item in test_mm_content))
    ), "multi_modal_data must be a dict or list[dict]"
    test_input: RequestFuncInput = MixRequestFuncInput(
        model=model_id,
        model_name=model_name,
        prompt=test_prompt,
        api_url=api_url,
        prompt_len=test_prompt_len,
        output_len=test_output_len,
        logprobs=logprobs,
        multi_modal_content=test_mm_content,
        ignore_eos=ignore_eos,
        extra_headers=extra_headers,
        extra_body=test_extra_body,
        chat_messages=test_chat_messages,
    )
    _attach_omni_chat_to_request_func_input(input_requests[0], test_input)
    _attach_seed_tts_to_request_func_input(input_requests[0], test_input)
    _attach_wildsong_to_request_func_input(input_requests[0], test_input)
    _attach_omniinteract_to_request_func_input(input_requests[0], test_input)
    _attach_sovbench_to_request_func_input(input_requests[0], test_input)
    attach_duplex_eval(input_requests[0], test_input)
    attach_full_duplex_bench(input_requests[0], test_input)
    attach_c3_sample(input_requests[0], test_input)
    test_input = bind_realtime_video(input_requests[0], test_input)
    attach_long_video(input_requests[0], test_input)

    if ready_check_timeout_sec > 0:

        async def ready_request_func(
            request_func_input: RequestFuncInput, session: aiohttp.ClientSession
        ) -> RequestFuncOutput:
            output = await request_func(request_func_input=request_func_input, session=session)
            if getattr(output, "duplex_fatal_error_code", None):
                await session.close()
                raise ValueError(
                    f"Duplex readiness probe rejected the server configuration; "
                    f"measured requests were not sent: {output.error}"
                )
            return output

        test_output = await wait_for_endpoint(
            ready_request_func,
            _salted_copy(test_input, warmup_scope and f"{warmup_scope}-ready"),
            session,
            timeout_seconds=ready_check_timeout_sec,
        )
        if not test_output.success:
            raise ValueError(
                "Initial test run failed - Please make sure benchmark "
                "arguments are correctly specified. "
                f"Error: {test_output.error}"
            )
        else:
            print("Initial test run completed.")
    else:
        print("Skipping endpoint ready check.")

    warmup_outputs: list[RequestFuncOutput] = []
    if num_warmups > 0:
        print(f"Warming up with {num_warmups} requests...")
        warmup_pbar = None if disable_tqdm else tqdm(total=num_warmups)
        warmup_semaphore = _async_limiter(max_concurrency)
        warmup_tasks = []

        async def warmup_limited_request_func(warmup_input: RequestFuncInput):
            async with warmup_semaphore:
                return await request_func(request_func_input=warmup_input, session=session, pbar=warmup_pbar)

        for i in range(num_warmups):
            warmup_input = _salted_copy(test_input, warmup_scope and f"{warmup_scope}-{i}")
            warmup_input = make_realtime_video_warmup(warmup_input)
            request_task = asyncio.create_task(warmup_limited_request_func(warmup_input))
            warmup_tasks.append(request_task)
        warmup_outputs = await asyncio.gather(*warmup_tasks)
        if _ISOLATE_PREFIX_CACHE and not all(output.success for output in warmup_outputs):
            await session.close()
            raise ValueError("Warmup requests failed; refusing to measure an unprepared workload")
        await _await_pending_audio_saves()

        if warmup_pbar is not None:
            warmup_pbar.close()
        print("Warmup run completed.")

    failed_warmups = [output for output in warmup_outputs if not output.success]
    if failed_warmups:
        await session.close()
        if endpoint_type == "realtime-video":
            return await asyncio.to_thread(
                finalize_realtime_video,
                input_requests,
                [],
                warmup_outputs,
                duration=0.0,
                endpoint=api_url,
                model=model_id,
                selected_percentile_metrics=selected_percentile_metrics,
                selected_percentiles=selected_percentiles,
            )
        first_error = next(
            (output.error for output in failed_warmups if output.error),
            "No request error recorded",
        )
        raise ValueError(
            f"{len(failed_warmups)}/{len(warmup_outputs)} warmup requests failed; "
            f"measured requests were not sent: {first_error}"
        )

    print("Starting main benchmark run...")

    lora_iter: Iterator[str] | None = None
    if lora_modules:
        lora_modules_list = list(lora_modules)
        if lora_assignment == "round-robin":
            lora_iter = iter([lora_modules_list[i % len(lora_modules_list)] for i in range(len(input_requests))])
        else:
            lora_iter = iter([random.choice(lora_modules_list) for _ in range(len(input_requests))])

    distribution = "Poisson process" if burstiness == 1.0 else "Gamma distribution"

    if ramp_up_strategy is not None:
        print(f"Traffic ramp-up strategy: {ramp_up_strategy}.")
        print(
            f"Will increase RPS from {ramp_up_start_rps} to {ramp_up_end_rps} RPS over the duration of the benchmark."
        )
    else:
        print(f"Traffic request rate: {request_rate}")

    print(f"Burstiness factor: {burstiness} ({distribution})")
    print(f"Maximum request concurrency: {max_concurrency}")

    pbar = None if disable_tqdm else tqdm(total=len(input_requests))

    semaphore = _async_limiter(max_concurrency)

    async def limited_request_func(request_func_input, session, pbar):
        async with semaphore:
            return await request_func(request_func_input=request_func_input, session=session, pbar=pbar)

    probe_outputs: list[MixRequestFuncOutput] = []
    probe_stop = asyncio.Event()

    async def probe_loop():
        probe_input = replace(
            test_input,
            prompt="Hi",
            prompt_len=1,
            output_len=1,
            multi_modal_content=None,
            chat_messages=None,
        )
        probe_input.request_id = "probe-health"
        interval = 1 / probe_request_rate
        while not probe_stop.is_set():
            probe_outputs.append(await request_func(request_func_input=probe_input, session=session))
            await asyncio.sleep(interval)

    async with (
        session,
        _profile_replay(profile, base_url, session, extra_headers) as profile_status,
    ):
        probe_task: asyncio.Task | None = None
        tasks: list[asyncio.Task] = []
        try:
            if probe_request_rate > 0:
                print(f"Probe request rate: {probe_request_rate} req/s")
                probe_task = asyncio.create_task(probe_loop())

            _prepare_omniinteract_batch(input_requests)
            await _await_pending_audio_saves()
            _BENCH_AUDIO_RUN_DIRS.clear()
            benchmark_start_time = time.perf_counter()
            request_func_inputs: list[RequestFuncInput] = []

            rps_change_events = []
            last_int_rps = -1
            if ramp_up_strategy is not None and ramp_up_start_rps is not None:
                last_int_rps = ramp_up_start_rps
                rps_change_events.append(
                    {
                        "rps": last_int_rps,
                        "timestamp": datetime.now().isoformat(),
                    }
                )

            async for request, current_request_rate in get_request(
                input_requests,
                request_rate,
                burstiness,
                ramp_up_strategy,
                ramp_up_start_rps,
                ramp_up_end_rps,
                self_timed,
            ):
                if ramp_up_strategy is not None:
                    current_int_rps = int(current_request_rate)
                    if current_int_rps > last_int_rps:
                        timestamp = datetime.now().isoformat()
                        for rps_val in range(last_int_rps + 1, current_int_rps + 1):
                            rps_change_events.append({"rps": rps_val, "timestamp": timestamp})
                        last_int_rps = current_int_rps
                prompt, prompt_len, output_len, mm_content, request_id = (
                    request.prompt,
                    request.prompt_len,
                    request.expected_output_len,
                    request.multi_modal_data,
                    request.request_id,
                )
                per_request_extra_body = _merge_overrides(extra_body, request.request_overrides)
                if measurement_salt is not None:
                    per_request_extra_body = {
                        **(per_request_extra_body or {}),
                        "cache_salt": measurement_salt,
                    }
                req_model_id, req_model_name = model_id, model_name
                if lora_iter is not None:
                    req_lora_module = next(lora_iter)
                    req_model_id, req_model_name = req_lora_module, req_lora_module

                request_func_input = MixRequestFuncInput(
                    model=req_model_id,
                    model_name=req_model_name,
                    prompt=prompt,
                    api_url=api_url,
                    prompt_len=prompt_len,
                    output_len=output_len,
                    logprobs=logprobs,
                    multi_modal_content=mm_content,
                    ignore_eos=ignore_eos,
                    extra_headers=extra_headers,
                    extra_body=per_request_extra_body,
                    request_id=request_id,
                    chat_messages=request.chat_messages,
                )
                _attach_omni_chat_to_request_func_input(request, request_func_input)
                _attach_seed_tts_to_request_func_input(request, request_func_input)
                _attach_wildsong_to_request_func_input(request, request_func_input)
                _attach_omniinteract_to_request_func_input(request, request_func_input)
                _attach_sovbench_to_request_func_input(request, request_func_input)
                attach_duplex_eval(request, request_func_input)
                attach_full_duplex_bench(request, request_func_input)
                attach_c3_sample(request, request_func_input)
                request_func_input = bind_realtime_video(request, request_func_input)
                attach_long_video(request, request_func_input)
                request_func_inputs.append(request_func_input)
                tasks.append(
                    asyncio.create_task(
                        limited_request_func(
                            request_func_input=request_func_input,
                            session=session,
                            pbar=pbar,
                        )
                    )
                )
            if _FAIL_FAST_ON_TIMEOUT:
                outputs = await _gather_request_outputs(tasks, request_func_inputs, pbar=pbar)
            else:
                outputs = await asyncio.gather(*tasks)
            fail_fast_triggered = any(getattr(output, "timed_out", False) for output in outputs)

            if probe_task is not None:
                probe_stop.set()
                if _FAIL_FAST_ON_TIMEOUT and fail_fast_triggered:
                    probe_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await probe_task
                else:
                    await probe_task
        except BaseException:
            # Dispatch can fail or be cancelled before gather takes ownership.
            if probe_task is not None:
                tasks.append(probe_task)
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
        finally:
            if pbar is not None:
                pbar.close()

        benchmark_duration = time.perf_counter() - benchmark_start_time
        benchmark_end_time = datetime.now().isoformat()

    await _await_pending_audio_saves()

    if endpoint_type == "realtime-video":
        video_result = await asyncio.to_thread(
            finalize_realtime_video,
            input_requests,
            outputs,
            warmup_outputs,
            duration=benchmark_duration,
            endpoint=api_url,
            model=model_id,
            selected_percentile_metrics=selected_percentile_metrics,
            selected_percentiles=selected_percentiles,
        )
        return {**video_result, **profile_status}

    long_video_summary = await asyncio.to_thread(finalize_long_video, input_requests, outputs)
    duplex_eval_summary = await asyncio.to_thread(finalize_duplex_eval, input_requests, outputs)
    if duplex_eval_summary is not None:
        duplex_eval_summary.update(_duplex_retry_tally(outputs))
        if duplex_eval_summary["duplex_retry_count"]:
            logger.warning(
                "Omni-DuplexEval retried %d sample(s) for %d attempt(s); their reported latency "
                "covers the successful attempt only, and each count is persisted per sample as "
                "``retry_count``. The scoring decision is unchanged.",
                duplex_eval_summary["duplex_retried_samples"],
                duplex_eval_summary["duplex_retry_count"],
            )
    full_duplex_bench_summary = await asyncio.to_thread(finalize_full_duplex_bench, input_requests, outputs)
    if full_duplex_bench_summary is not None:
        full_duplex_bench_summary.update(_duplex_retry_tally(outputs))
    omniinteract_summary = _finalize_omniinteract_batch(input_requests, outputs)
    omniinteract_evaluation = await _evaluate_omniinteract_batch(input_requests, outputs)
    if omniinteract_summary is not None and omniinteract_evaluation is not None:
        omniinteract_summary["accuracy"] = omniinteract_evaluation
    c3_summary = await finalize_c3_eval(input_requests, outputs)

    metrics: Any
    actual_output_lens: list[int] | int
    if task_type == TaskType.GENERATION:
        metrics, actual_output_lens = calculate_metrics(
            input_requests=input_requests,
            outputs=outputs,
            dur_s=benchmark_duration,
            tokenizer=tokenizer,
            selected_percentiles=selected_percentiles,
            goodput_config_dict=goodput_config_dict,
            task_type=task_type,
            selected_percentile_metrics=selected_percentile_metrics,
            max_concurrency=max_concurrency,
            request_rate=request_rate,
            benchmark_duration=benchmark_duration,
            print_stage=_PRINT_STAGE,
            duplex_metric_aggregation=_DUPLEX_METRIC_AGGREGATION,
        )
    else:
        metrics = calculate_metrics_for_embeddings(
            outputs=outputs,
            dur_s=benchmark_duration,
            selected_percentiles=selected_percentiles,
        )
        actual_output_lens = 0

    if isinstance(metrics, MultiModalsBenchmarkMetrics):
        # ``make_dataclass`` types this class as ``type``, so isinstance()
        # narrows to ``object`` and attribute access fails. Keep the runtime
        # check and read fields through ``Any``.
        mm_metrics: Any = metrics

        def measured_ttft(output: RequestFuncOutput) -> float | None:
            session_metrics = getattr(output, "duplex_session_metrics", None)
            if isinstance(session_metrics, dict) and session_metrics.get("ttft_ms") is None:
                return None
            return output.ttft

        result = {
            "duration": benchmark_duration,
            "completed": mm_metrics.completed,
            "failed": mm_metrics.failed,
            "total_input_tokens": mm_metrics.total_input,
            "total_output_tokens": mm_metrics.total_output,
            "request_throughput": mm_metrics.request_throughput,
            "request_goodput": mm_metrics.request_goodput if goodput_config_dict else None,
            "output_throughput": mm_metrics.output_throughput,
            "total_token_throughput": mm_metrics.total_token_throughput,
            defs.TOTAL_AUDIO_DURATION_S: getattr(mm_metrics, defs.TOTAL_AUDIO_DURATION_S),
            defs.TOTAL_AUDIO_FRAMES: getattr(mm_metrics, defs.TOTAL_AUDIO_FRAMES),
            defs.AUDIO_THROUGHPUT: getattr(mm_metrics, defs.AUDIO_THROUGHPUT),
            defs.TOTAL_IMAGES: getattr(mm_metrics, defs.TOTAL_IMAGES),
            defs.IMAGE_THROUGHPUT: getattr(mm_metrics, defs.IMAGE_THROUGHPUT),
            defs.AVERAGE_PIXELS_PER_IMAGE: getattr(mm_metrics, defs.AVERAGE_PIXELS_PER_IMAGE),
            defs.MEAN_DENOISE_STEP_LATENCY_MS: getattr(mm_metrics, defs.MEAN_DENOISE_STEP_LATENCY_MS),
            defs.TOTAL_VIDEO_DURATION_S: getattr(mm_metrics, defs.TOTAL_VIDEO_DURATION_S),
            defs.TOTAL_VIDEO_FRAMES: getattr(mm_metrics, defs.TOTAL_VIDEO_FRAMES),
            defs.VIDEO_THROUGHPUT: getattr(mm_metrics, defs.VIDEO_THROUGHPUT),
            defs.MEAN_VIDEO_RTF: getattr(mm_metrics, defs.MEAN_VIDEO_RTF),
            defs.MEDIAN_VIDEO_RTF: getattr(mm_metrics, defs.MEDIAN_VIDEO_RTF),
            defs.PERCENTILES_VIDEO_RTF: getattr(mm_metrics, defs.PERCENTILES_VIDEO_RTF),
            defs.MEAN_VIDEO_GENERATION_MS: getattr(mm_metrics, defs.MEAN_VIDEO_GENERATION_MS),
            defs.MEDIAN_VIDEO_GENERATION_MS: getattr(mm_metrics, defs.MEDIAN_VIDEO_GENERATION_MS),
            defs.PERCENTILES_VIDEO_GENERATION_MS: getattr(mm_metrics, defs.PERCENTILES_VIDEO_GENERATION_MS),
            defs.MEAN_PEAK_MEMORY_MB: getattr(mm_metrics, defs.MEAN_PEAK_MEMORY_MB),
            defs.MEDIAN_PEAK_MEMORY_MB: getattr(mm_metrics, defs.MEDIAN_PEAK_MEMORY_MB),
            defs.PERCENTILES_PEAK_MEMORY_MB: getattr(mm_metrics, defs.PERCENTILES_PEAK_MEMORY_MB),
            defs.STAGE_DURATIONS_MEAN: getattr(mm_metrics, defs.STAGE_DURATIONS_MEAN) or {},
            defs.STAGE_DURATIONS_P50: getattr(mm_metrics, defs.STAGE_DURATIONS_P50) or {},
            defs.STAGE_DURATIONS_P99: getattr(mm_metrics, defs.STAGE_DURATIONS_P99) or {},
            "input_lens": [output.prompt_len for output in outputs],
            "start_times": [output.start_time for output in outputs],
            "output_lens": actual_output_lens,
            "ttfts": [measured_ttft(output) for output in outputs],
            "itls": [output.itl for output in outputs],
            "generated_texts": [output.generated_text for output in outputs],
            "errors": [output.error for output in outputs],
            # Missing duplex token timelines remain unmeasured in JSON.
            "max_output_tokens_per_s": (
                mm_metrics.max_output_tokens_per_s if np.isfinite(mm_metrics.max_output_tokens_per_s) else None
            ),
            "max_concurrent_requests": mm_metrics.max_concurrent_requests,
            "rtfx": mm_metrics.rtfx,
        }
        if "icl" in selected_percentile_metrics:
            result[defs.STAGE_ICL_MS] = getattr(mm_metrics, defs.STAGE_ICL_MS)
        if getattr(mm_metrics, defs.TOTAL_VIDEO_DURATION_S) > 0:
            result["video_metric_scopes"] = {defs.VIDEO_RTF: defs.VIDEO_RTF_SERVER_SCOPE}
        for sample_count in (
            "num_ttft_samples",
            "num_tpot_samples",
            "num_itl_samples",
            "num_audio_ttfp_samples",
            "num_audio_rtf_samples",
        ):
            result[sample_count] = getattr(metrics, sample_count)
    else:
        result = {
            "duration": benchmark_duration,
            "completed": metrics.completed,
            "total_input_tokens": metrics.total_input,
            "total_input_sequences": metrics.total_input_sequences,
            "request_throughput": metrics.request_throughput,
            "input_sequence_throughput": metrics.input_sequence_throughput,
            "total_token_throughput": metrics.total_token_throughput,
            "input_lens": [output.prompt_len for output in outputs],
            "errors": [output.error for output in outputs],
        }
    result["benchmark_end_time"] = benchmark_end_time
    result.update(profile_status)
    result["request_cached_tokens"] = [getattr(output, "cached_tokens", None) for output in outputs]
    result["request_latencies_s"] = [output.latency for output in outputs]
    result["request_audio_ttfp_s"] = [measured_audio_ttfp(output) for output in outputs]
    result["timed_out_requests"] = sum(bool(getattr(output, "timed_out", False)) for output in outputs)
    result["cancelled_after_timeout_requests"] = sum(
        bool(getattr(output, "cancelled_after_timeout", False)) for output in outputs
    )
    if CAPTURE_AUDIO_STREAM_DETAILS.get() and (
        endpoint_type == "openai-audio-speech" or any(getattr(o, "audio_stream_details", None) for o in outputs)
    ):
        result["audio_stream_details"] = [getattr(output, "audio_stream_details", None) for output in outputs]
    # Preserve request order, including missing snapshots, so CI can verify
    # fixed stage workloads without parsing logs or storing audio payloads.
    request_stage_metrics = [
        _compact_request_stage_metrics(getattr(output, "stage_metrics", None)) for output in outputs
    ]
    if any(request_stage_metrics):
        result["request_stage_metrics"] = request_stage_metrics

    # Client audio completion is independent of server stage snapshots and
    # trailing usage/EOF. Keep request order and explicit holes for unavailable
    # or failed requests; duplex session-mean RTF cannot recover this clock.
    result["request_audio_metrics"] = [
        {
            "audio_duration_s": output.audio_duration,
            "audio_latency_s": output.audio_latency,
        }
        if output.success and getattr(output, "audio_latency", None) is not None and output.audio_duration > 0
        else None
        for output in outputs
    ]

    # Plain-vLLM backends (e.g. the vLLM-text perf config) return upstream
    # RequestFuncOutput objects without the Mix duplex fields; read them
    # tolerantly or the whole benchmark result is discarded ("fallback to
    # template", completed=0) after every request already succeeded.
    duplex_request_metrics = [
        metric for output in outputs for metric in (getattr(output, "duplex_request_metrics", None) or [])
    ]
    if duplex_request_metrics:
        result["duplex_request_metrics"] = duplex_request_metrics
        from vllm_omni.benchmarks.duplex_session_metrics import (
            duplex_response_latency_metrics,
            print_duplex_response_latency_metrics,
        )

        response_latency = duplex_response_latency_metrics(duplex_request_metrics)
        result.update(response_latency)
        print_duplex_response_latency_metrics(response_latency)
    duplex_session_metrics = [
        session_metrics
        for output in outputs
        if (session_metrics := getattr(output, "duplex_session_metrics", None)) is not None
    ]
    if duplex_session_metrics:
        result["duplex_session_metrics"] = duplex_session_metrics
        from vllm_omni.benchmarks.duplex_session_metrics import duplex_stream_metrics

        result.update(duplex_stream_metrics(duplex_session_metrics))
    if duplex_eval_summary is not None:
        update_delivery_rtf_coverage(result, input_requests, outputs)
    if long_video_summary is not None:
        from vllm_omni.clients.duplex import distribution_summary

        result["long_video_qa"] = long_video_summary
        print(
            "\nVisual-session QA accuracy: "
            f"{long_video_summary['correct']}/{long_video_summary['samples']} "
            f"({long_video_summary['accuracy']:.2%})"
        )
        for key, label in (
            ("query_ttft_ms", "Question-to-first-text (ms)"),
            ("query_completion_ms", "Question-to-completion (ms)"),
            ("pacing_max_lag_s", "Per-session max pacing lag (s)"),
        ):
            values = [row[key] for row in long_video_summary["items"] if row.get(key) is not None]
            if values:
                result[f"long_video_{key}"] = distribution_summary(values, digits=3)
                print(f"Mean {label}: {sum(values) / len(values):.3f}")
    if omniinteract_summary is not None:
        result["omniinteract"] = omniinteract_summary
    if duplex_eval_summary is not None:
        result["omni_duplex_eval"] = duplex_eval_summary
        if "unit_lag_s" in result:
            print(f"unit_lag_s.p90: {result['unit_lag_s']['p90']} ({result['units_completed']} measured units)")
            print(
                f"unit_miss_rate: {result['unit_miss_rate']} "
                f"({result['units_on_time']}/{result['units_expected']} on time, "
                f"{result['sessions_failed']} failed sessions)"
            )
        if (accuracy := duplex_eval_summary.get("accuracy")) is not None:
            print("\nOmni-DuplexEval accuracy:")
            print(json.dumps(accuracy, indent=2))
    if full_duplex_bench_summary is not None:
        result["full_duplex_bench"] = full_duplex_bench_summary
    if c3_summary is not None:
        result["c3"] = c3_summary
        result.update(extract_flat_c3_result_fields(c3_summary))
        if (c3_markdown := c3_summary.get("markdown_table")) is not None:
            print(f"\nC3 Spoken Dialogue Accuracy:\n{c3_markdown}")

    from vllm_omni.benchmarks.validation import request_coverage

    result.update(request_coverage(outputs))

    from vllm_omni.benchmarks.data_modules.daily_omni_eval import (
        compute_daily_omni_accuracy_metrics,
        print_daily_omni_accuracy_summary,
    )

    _save_items = os.environ.get("DAILY_OMNI_SAVE_EVAL_ITEMS", "").lower() in (
        "1",
        "true",
        "yes",
    )
    _daily_acc = compute_daily_omni_accuracy_metrics(input_requests, outputs, include_per_item=_save_items)
    if _daily_acc is not None:
        result.update(_daily_acc)
        print_daily_omni_accuracy_summary(_daily_acc)

    from vllm_omni.benchmarks.data_modules.videomme_eval import (
        compute_videomme_accuracy_metrics,
        print_videomme_accuracy_summary,
    )

    _save_vm = os.environ.get("VIDEOMME_SAVE_EVAL_ITEMS", "").lower() in (
        "1",
        "true",
        "yes",
    )
    _vm_acc = compute_videomme_accuracy_metrics(input_requests, outputs, include_per_item=_save_vm)
    if _vm_acc is not None:
        result.update(_vm_acc)
        print_videomme_accuracy_summary(_vm_acc)

    from vllm_omni.benchmarks.data_modules.sovbench_o_eval import (
        compute_sovbench_o_accuracy_metrics,
        print_sovbench_o_accuracy_summary,
    )

    _save_sov = os.environ.get("SOVBENCH_O_SAVE_EVAL_ITEMS", "").lower() in (
        "1",
        "true",
        "yes",
    )
    _sov_acc = compute_sovbench_o_accuracy_metrics(input_requests, outputs, include_per_item=_save_sov)
    if _sov_acc is not None:
        result.update(_sov_acc)
        print_sovbench_o_accuracy_summary(_sov_acc)

    if _seed_tts_capture_pcm_for_wer():
        from vllm_omni.benchmarks.data_modules.seed_tts_eval import (
            compute_seed_tts_wer_metrics,
            print_seed_tts_wer_summary,
        )

        _save_wer = os.environ.get("SEED_TTS_WER_SAVE_ITEMS", "").lower() in (
            "1",
            "true",
            "yes",
        )
        _wer_m = compute_seed_tts_wer_metrics(input_requests, outputs, include_per_item=_save_wer)
        if _wer_m is not None:
            result.update(_wer_m)
            print_seed_tts_wer_summary(_wer_m)

    if rps_change_events:
        result["rps_change_events"] = rps_change_events

    result_percentile_metrics: list[str] = []
    if "ttft" in selected_percentile_metrics:
        result_percentile_metrics.append("ttft")
    if "tpot" in selected_percentile_metrics or "tpop" in selected_percentile_metrics:
        result_percentile_metrics.append("tpot")
    if "itl" in selected_percentile_metrics:
        result_percentile_metrics.append("itl")
    if "e2el" in selected_percentile_metrics:
        result_percentile_metrics.append("e2el")
    for metric in selected_percentile_metrics:
        if metric.startswith("audio") and metric not in result_percentile_metrics:
            result_percentile_metrics.append(metric)

    def process_one_metric(
        # E.g., "ttft"
        metric_attribute_name: str,
    ):
        # This function prints and adds statistics of the specified
        # metric.
        if metric_attribute_name not in result_percentile_metrics:
            return
        if not has_metric_samples(metrics, metric_attribute_name):
            return
        # No text tokens generated (e.g. pure TTS speech endpoint): per-token
        # latency metrics (ttft/tpot/itl) are undefined, so skip them.
        is_text_token_metric = not (metric_attribute_name == "e2el" or metric_attribute_name.startswith("audio"))
        if is_text_token_metric and getattr(metrics, "total_output", 0) == 0:
            return
        result.update(metric_result_fields(metrics, metric_attribute_name))

    if any(isinstance(getattr(output, "duplex_session_metrics", None), dict) for output in outputs):
        result["duplex_metric_aggregation"] = _DUPLEX_METRIC_AGGREGATION

    if task_type == TaskType.GENERATION:
        if defs.AUDIO_ICL in result_percentile_metrics:
            result["num_audio_icl_samples"] = metrics.num_audio_icl_samples
        for metric in result_percentile_metrics:
            process_one_metric(metric)
    else:
        result_percentile_metrics.append("e2el")
        process_one_metric("e2el")

    if wildsong_summary := _finalize_wildsong(input_requests, outputs, benchmark_duration):
        result["wildsongbench"] = wildsong_summary

    return result


serve.benchmark = benchmark
serve.check_goodput_args = check_goodput_args
