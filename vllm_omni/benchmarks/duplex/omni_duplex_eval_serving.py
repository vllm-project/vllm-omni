# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Serving-benchmark adapter for the existing Omni-DuplexEval loader/runner.

Dataset selection and post-timing publication stay here; the session lifecycle
and media-clock semantics are shared with the standalone generate command.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import tempfile
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from vllm.benchmarks.datasets import SampleRequest
from vllm.benchmarks.lib.endpoint_request_func import RequestFuncInput, RequestFuncOutput

from vllm_omni.benchmarks.duplex.omni_duplex_eval_dataset import DEFAULT_DATASET, DuplexSample, load_samples
from vllm_omni.benchmarks.duplex.omni_duplex_eval_eval import (
    DEFAULT_JUDGE_FRAME_MAX_SIDE,
    evaluate_sample,
    summarize_scores,
)
from vllm_omni.benchmarks.duplex.omni_duplex_eval_judge import DuplexJudge
from vllm_omni.benchmarks.duplex.omni_duplex_eval_runner import (
    BACKEND_LIVE,
    DEFAULT_INSTRUCTIONS,
    MIX_QUESTION,
    GenerateSampleResult,
    PreparedReferenceAudio,
    PreparedSample,
    prepare_sample,
    write_failed_sample_diagnostics,
    write_sample_result,
)
from vllm_omni.benchmarks.duplex_session_inputs import TURN_DETECTION_NONE
from vllm_omni.benchmarks.duplex_session_metrics import build_duplex_metrics_report, failed_unit_metrics

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DuplexEvalEvaluation:
    base_url: str
    model: str
    api_key: str = field(default="EMPTY", repr=False)
    timeout_s: float = 600.0
    video_mode: str = "video_url"
    fps: int = 2
    window_size: float = 10.0
    workers: int = 1
    judge_samples: int = 1
    frame_max_side: int | None = DEFAULT_JUDGE_FRAME_MAX_SIDE


@dataclass
class OmniDuplexEvalSampleRequest(SampleRequest):
    sample: DuplexSample | None = None
    response_root: Path = Path("omni-duplex-eval-output")
    ref_audio: PreparedReferenceAudio | None = field(default=None, repr=False)
    fps: float = 1.0
    mix: str = MIX_QUESTION
    turn_detection: str = TURN_DETECTION_NONE
    instructions: str | None = DEFAULT_INSTRUCTIONS
    evaluation: DuplexEvalEvaluation | None = field(default=None, repr=False)


def get_duplex_eval_samples(args: argparse.Namespace) -> list[SampleRequest]:
    samples = load_samples(
        args.dataset_path or DEFAULT_DATASET,
        split=args.duplex_eval_split,
        family=args.duplex_eval_family,
        media_root=args.duplex_eval_media_root,
        ids=args.duplex_eval_ids,
    )
    if not args.disable_shuffle:
        random.Random(args.seed).shuffle(samples)
    if args.num_prompts:
        samples = samples[: args.num_prompts]
    if not samples:
        raise ValueError("No Omni-DuplexEval sessions were selected")
    identities = [(sample.split, sample.id) for sample in samples]
    if len(set(identities)) != len(identities):
        raise ValueError("Omni-DuplexEval samples must have unique (split, id) identities")
    for split, sample_id in identities:
        if any(not value or value in {".", ".."} or Path(value).name != value for value in (split, sample_id)):
            raise ValueError("Omni-DuplexEval split/id must be single path components")
    artifact_paths = [
        Path(split) / f"{sample_id}{suffix}" for split, sample_id in identities for suffix in (".json", ".meta.json")
    ]
    if len(set(artifact_paths)) != len(artifact_paths):
        raise ValueError("Omni-DuplexEval response and metadata paths must not collide")
    root = Path(args.duplex_eval_response_root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    # Isolate judge inputs for every invocation, including concurrency/QPS
    # sweeps that reuse the same dataset arguments and parent directory.
    root = Path(tempfile.mkdtemp(prefix="run-", dir=root))
    logger.info("Omni-DuplexEval response directory: %s", root)
    evaluation = None
    if args.duplex_eval_evaluate:
        evaluation = DuplexEvalEvaluation(
            base_url=args.duplex_eval_judge_base_url,
            model=args.duplex_eval_judge_model,
            api_key=args.duplex_eval_judge_api_key,
            timeout_s=args.duplex_eval_judge_timeout_s,
            video_mode=args.duplex_eval_judge_video_mode,
            fps=args.duplex_eval_judge_fps,
            window_size=args.duplex_eval_window_size,
            workers=args.duplex_eval_eval_workers,
            judge_samples=args.duplex_eval_judge_samples,
            frame_max_side=args.duplex_eval_judge_frame_max_side or None,
        )
    requests: list[SampleRequest] = []
    reference = PreparedReferenceAudio.from_path(args.duplex_eval_ref_audio) if args.duplex_eval_ref_audio else None
    # Live sessions keep the model's own default prompt unless one is given.
    default_instructions = None if getattr(args, "backend", None) == BACKEND_LIVE else DEFAULT_INSTRUCTIONS
    for index, sample in enumerate(samples):
        requests.append(
            OmniDuplexEvalSampleRequest(
                prompt="",
                prompt_len=0,
                expected_output_len=0,
                request_id=f"{args.request_id_prefix or ''}{index}",
                sample=sample,
                response_root=root,
                ref_audio=reference,
                fps=args.duplex_eval_fps,
                mix=args.duplex_eval_mix,
                turn_detection=args.duplex_eval_turn_detection,
                instructions=(
                    default_instructions
                    if args.duplex_eval_instructions is None
                    else args.duplex_eval_instructions or None
                ),
                evaluation=evaluation,
            )
        )
    args.num_prompts = len(requests)
    return requests


def prepare_duplex_eval_sample(request: OmniDuplexEvalSampleRequest) -> PreparedSample:
    if request.sample is None:
        raise ValueError("Omni-DuplexEval requires a dataset sample")
    return prepare_sample(
        request.sample,
        media_dir=request.response_root / request.sample.split / ".media" / request.sample.id,
        ref_audio=request.ref_audio,
        fps=request.fps,
        mix=request.mix,
    )


def attach_duplex_eval(sample: SampleRequest, request: RequestFuncInput) -> None:
    if isinstance(sample, OmniDuplexEvalSampleRequest):
        setattr(request, "duplex_eval_sample", sample)


def _evaluate_published_samples(
    samples: list[OmniDuplexEvalSampleRequest], root: Path, options: DuplexEvalEvaluation, *, total: int
) -> dict[str, object]:
    score_root = root / "evaluation"
    score_root.mkdir()
    judge = DuplexJudge(options.base_url, options.model, api_key=options.api_key, timeout=options.timeout_s)

    def evaluate_one(request: OmniDuplexEvalSampleRequest) -> str | None:
        sample = request.sample
        assert sample is not None
        relative = Path(sample.split) / f"{sample.id}.json"
        try:
            evaluate_sample(
                sample,
                root / relative,
                score_root / relative,
                judge,
                judge_fps=options.fps,
                judge_video_mode=options.video_mode,
                judge_frame_max_side=options.frame_max_side,
                window_size=options.window_size,
                judge_samples=options.judge_samples,
            )
        except Exception as exc:  # noqa: BLE001 - preserve other cases and completed service measurements
            logger.exception("Omni-DuplexEval judge failed for %s", relative)
            return f"{relative}: {exc}"
        return None

    with ThreadPoolExecutor(max_workers=options.workers) as executor:
        errors = [error for error in executor.map(evaluate_one, samples) if error is not None]
    evaluated = len(samples) - len(errors)
    summary = summarize_scores(score_root)
    summary.update(
        status="completed" if evaluated == total else "partial" if evaluated else "failed",
        total=total,
        evaluated=evaluated,
        skipped=total - len(samples),
        failed=len(errors),
        errors=errors,
        judge_model=options.model,
        judge_samples=options.judge_samples,
        score_root=str(score_root),
    )
    (score_root / "evaluation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def update_delivery_rtf_coverage(
    report: dict[str, object], samples: Sequence[SampleRequest], outputs: Sequence[RequestFuncOutput]
) -> None:
    """Include measured sessions that timed out before producing any metrics."""
    coverage = report.get("real_time_factor_coverage")
    if not isinstance(coverage, dict):
        from vllm_omni.benchmarks.duplex_session_inputs import TURN_DETECTION_SERVER_VAD

        if not any(
            isinstance(sample, OmniDuplexEvalSampleRequest) and sample.turn_detection == TURN_DETECTION_SERVER_VAD
            for sample in samples
        ):
            return
        coverage = dict.fromkeys(
            ("replies", "zero_pcm", "one_packet", "measured", "excluded_failed_session", "interrupted", "unfinished"), 0
        )
        report["real_time_factor_coverage"] = coverage
        report["real_time_factor"] = {"count": 0, "p50": None, "p90": None, "p99": None, "max": None}
    coverage["sessions_attempted"] = len(outputs)
    coverage["sessions_successful"] = sum(output.success for output in outputs)


def publish_duplex_results(
    root: Path,
    samples: Sequence[SampleRequest],
    outputs: Sequence[RequestFuncOutput],
    *,
    coverage_samples: Sequence[SampleRequest] | None = None,
    coverage_outputs: Sequence[RequestFuncOutput] | None = None,
) -> tuple[dict[str, object], list[int]]:
    """Publish measured sessions and return their summary and successfully written indices."""
    request_metrics: list[dict[str, object]] = []
    session_metrics: list[dict[str, object]] = []
    errors: list[str] = []
    published: list[int] = []
    published_with_unfinished_responses = 0
    failed_diagnostics = 0
    failed_without_result = 0
    for index, (sample, output) in enumerate(zip(samples, outputs, strict=True)):
        result = getattr(output, "duplex_eval_result", None)
        if not output.success:
            # A timeout can leave a known input-clock budget without a sample result.
            metrics = (
                result.session_metrics
                if isinstance(result, GenerateSampleResult)
                else getattr(output, "duplex_session_metrics", None)
            )
            if metrics and isinstance(expected := metrics.get("units_expected"), int):
                units = failed_unit_metrics(expected)
                dataset_sample = getattr(sample, "sample", None)
                if dataset_sample is not None:
                    units.update(split=dataset_sample.split, sample_id=dataset_sample.id)
                session_metrics.append(units)
        if not isinstance(result, GenerateSampleResult):
            failed_without_result += 1
            continue
        if not output.success:
            # Keep coverage without publishing failed replies or their timings.
            if "real_time_factor_coverage" in result.session_metrics:
                session_metrics.append(
                    {
                        key: result.session_metrics[key]
                        for key in ("split", "sample_id", "real_time_factor_coverage")
                        if key in result.session_metrics
                    }
                )
            try:
                write_failed_sample_diagnostics(result)
                failed_diagnostics += 1
            except OSError as exc:
                message = f"Cannot publish failed-session diagnostics for {result.output}: {exc}"
                errors.append(message)
                logger.exception(message)
            continue
        request_metrics.extend(result.request_metrics)
        session_metrics.append(result.session_metrics)
        try:
            write_sample_result(result)
            published.append(index)
            if result.metadata.get("unfinished_response_ids"):
                published_with_unfinished_responses += 1
        except OSError as exc:
            message = f"Cannot publish {result.output}: {exc}"
            errors.append(message)
            logger.exception(message)
    report = build_duplex_metrics_report(request_metrics=request_metrics, session_metrics=session_metrics)
    update_delivery_rtf_coverage(
        report,
        samples if coverage_samples is None else coverage_samples,
        outputs if coverage_outputs is None else coverage_outputs,
    )
    try:
        (root / "duplex_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    except OSError as exc:
        errors.append(f"Cannot publish duplex metrics: {exc}")
        logger.exception("Cannot publish duplex metrics")
    summary: dict[str, object] = {
        "response_root": str(root),
        "published": len(published),
        "published_with_unfinished_responses": published_with_unfinished_responses,
        "failed_diagnostics": failed_diagnostics,
        "failed_without_result": failed_without_result,
        "artifact_errors": errors,
    }
    return summary, published


def finalize_duplex_eval(samples: list[SampleRequest], outputs: list[RequestFuncOutput]) -> dict[str, object] | None:
    """Publish and optionally score measured sessions, off the timed event-loop path."""
    rows = [
        (sample, output)
        for sample, output in zip(samples, outputs, strict=True)
        if isinstance(sample, OmniDuplexEvalSampleRequest)
    ]
    if not rows:
        return None
    root = rows[0][0].response_root
    summary, indices = publish_duplex_results(
        root,
        [sample for sample, _ in rows],
        [output for _, output in rows],
        coverage_samples=samples,
        coverage_outputs=outputs,
    )
    published = [rows[index][0] for index in indices]
    admission_without_result = []
    for sample, output in rows:
        if not isinstance(getattr(output, "duplex_eval_result", None), GenerateSampleResult):
            if sample.sample is None:
                continue
            admission_without_result.append(
                {
                    "split": sample.sample.split,
                    "id": sample.sample.id,
                    "admission_retry_count": getattr(output, "duplex_admission_retries", 0),
                    "admission_wait_ms": getattr(output, "duplex_admission_wait_ms", 0.0),
                }
            )
    summary["admission_without_result"] = admission_without_result
    published_with_unfinished_responses = summary["published_with_unfinished_responses"]
    if published_with_unfinished_responses:
        logger.warning(
            "Published Omni-DuplexEval samples with unfinished responses: %d/%d; "
            "their collected text remains eligible for scoring.",
            published_with_unfinished_responses,
            len(published),
        )
    if (options := rows[0][0].evaluation) is not None:
        try:
            summary["accuracy"] = _evaluate_published_samples(published, root, options, total=len(rows))
        except Exception as exc:  # noqa: BLE001 - post-hoc accuracy must not discard service measurements
            logger.exception("Omni-DuplexEval evaluation failed")
            summary["accuracy"] = {"status": "failed", "error": str(exc)}
    return summary
