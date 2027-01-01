# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""CLI for Omni-DuplexEval generate / evaluate / summarize.

``generate`` still writes per-sample timed sentences and ``*.meta.json``.
Duplex performance metrics are written to ``<response-root>/duplex_metrics.json``.
Skipped samples keep previously recorded rows; incoming ``(split, sample_id)``
rows replace the matching ones, then ``duplex_stream_*`` is recomputed.
"""

import argparse
import asyncio
import concurrent.futures
import json
import sys
from pathlib import Path

from vllm.benchmarks.serve import TaskType

from vllm_omni.benchmarks.duplex.omni_duplex_eval_dataset import DEFAULT_DATASET, DuplexSample, load_samples
from vllm_omni.benchmarks.duplex.omni_duplex_eval_eval import (
    DEFAULT_JUDGE_FRAME_MAX_SIDE,
    evaluate_sample,
    pr_score_needs_validation,
    reuse_pr_score_if_inputs_match,
    summarize_scores,
)
from vllm_omni.benchmarks.duplex.omni_duplex_eval_judge import DuplexJudge
from vllm_omni.benchmarks.duplex.omni_duplex_eval_runner import (
    BACKEND_LIVE,
    BACKEND_REALTIME,
    BACKENDS,
    DEFAULT_INSTRUCTIONS,
    MIX_MODES,
    MIX_QUESTION,
    GenerateSampleResult,
    generate_sample,
)
from vllm_omni.benchmarks.duplex_session_inputs import TURN_DETECTION_MODES, TURN_DETECTION_NONE
from vllm_omni.benchmarks.duplex_session_metrics import (
    DUPLEX_METRICS_FILENAME,
    merge_duplex_metrics_report,
    read_duplex_metrics_report,
)
from vllm_omni.benchmarks.metrics.metrics import build_stage_metrics_from_snapshots, print_stage_metrics
from vllm_omni.entrypoints.cli.benchmark.base import OmniBenchmarkSubcommandBase

_STAGE_PERCENTILE_METRICS = ["ttft", "tpot", "itl", "audio_ttfp", "audio_duration"]
_STAGE_PERCENTILES = [99.0]


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--dataset",
        default=DEFAULT_DATASET,
        help=(
            "Hugging Face dataset id, a JSON/JSONL manifest, or a local Hugging Face "
            "dataset mirror. A local directory must use a single configuration whose "
            "data files are named after the RTD_*/PR_* splits "
            "(data/<SPLIT>-00000-of-00001.parquet); a single .parquet file is also "
            "accepted. --split filters the rows by their preserved split identity, so "
            "rows without identity fail loudly."
        ),
    )
    parser.add_argument(
        "--split",
        default="all",
        help=(
            "Restrict to one split (e.g. RTD_OCR) or 'all'. A mistyped split name "
            "raises a clear error listing the splits actually observed in the data. "
            "Rows from a manifest or an iterable without split/subset/config identity "
            "keep the requested split as an override rather than being rejected."
        ),
    )
    parser.add_argument("--family", choices=("all", "rtd", "pr"), default="all")
    parser.add_argument("--media-root")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--ids", nargs="*")


def add_cli_args(parser: argparse.ArgumentParser) -> None:
    actions = parser.add_subparsers(dest="action", required=True)
    generate = actions.add_parser("generate")
    _common(generate)
    generate.add_argument(
        "--backend",
        choices=BACKENDS,
        default=BACKEND_REALTIME,
        help=(
            "'openai-realtime-duplex' drives /v1/realtime?duplex=1; 'openai-live' drives the OpenAI Live "
            "/v1/live/sessions endpoint (native full-duplex models, audio only: the clip's video is not sent). "
            "Live scoring needs the model's output transcripts; PersonaPlex Live is audio-only and is rejected."
        ),
    )
    generate.add_argument(
        "--url",
        help=(
            "Server WebSocket URL. Defaults to ws://localhost:8099/v1/realtime?duplex=1, or "
            "ws://localhost:8099/v1/live/sessions with --backend openai-live."
        ),
    )
    generate.add_argument("--model", required=True)
    generate.add_argument(
        "--ref-audio",
        help="Reference voice WAV for models that clone it (MiniCPM-o). Omit for models that refuse one (Qwen3-Omni).",
    )
    generate.add_argument(
        "--voice",
        help="Live output voice id (--backend openai-live), e.g. a PersonaPlex bundled voice. Omit for the default.",
    )
    generate.add_argument(
        "--instructions",
        help=(
            "Session system prompt. With openai-realtime-duplex the default is MiniCPM-o's duplex prompt; "
            "with openai-live it is the server's model default. Pass '' to send none."
        ),
    )
    generate.add_argument(
        "--turn-detection",
        choices=TURN_DETECTION_MODES,
        default=TURN_DETECTION_NONE,
        help=(
            "'none' streams each sample and commits once, for model-native duplex models (MiniCPM-o). "
            "'server_vad' lets the server cut the question audio into turns, for turn-based duplex models "
            "(Qwen3-Omni); the client then never commits and waits for observed speech/responses to settle."
        ),
    )
    generate.add_argument("--response-root", required=True)
    generate.add_argument("--fps", type=float, default=1.0)
    generate.add_argument(
        "--mix",
        choices=MIX_MODES,
        default=MIX_QUESTION,
        help="Session audio: 'question' streams only the instruction; 'soundtrack' overlays it on the clip's audio.",
    )
    generate.add_argument(
        "--pace",
        choices=("realtime", "as-fast-as-possible"),
        default="realtime",
        help="Input pacing; server_vad requires realtime to preserve turn and playback timing.",
    )
    generate.add_argument("--clock", choices=("media",), default="media")
    generate.add_argument("--concurrency", type=int, default=1)
    generate.add_argument("--overwrite", action="store_true")
    generate.add_argument(
        "--print-stage",
        action="store_true",
        help=(
            "Print aggregated per-stage metrics from successful samples generated in this run "
            "(mean, median and P99; fixed metric selection)."
        ),
    )
    evaluate = actions.add_parser("evaluate")
    _common(evaluate)
    evaluate.add_argument("--response-root", required=True)
    evaluate.add_argument("--score-root", required=True)
    evaluate.add_argument("--judge-base-url", default="http://127.0.0.1:8000")
    evaluate.add_argument("--judge-model", required=True)
    evaluate.add_argument("--judge-api-key", default="EMPTY")
    evaluate.add_argument("--judge-video-mode", choices=("video_url", "frame-sample"), default="video_url")
    evaluate.add_argument("--judge-fps", type=int, default=2)
    evaluate.add_argument(
        "--judge-frame-max-side",
        type=int,
        default=DEFAULT_JUDGE_FRAME_MAX_SIDE,
        help="Scale judge frames down so the longer side is at most this many pixels (0 keeps source resolution).",
    )
    evaluate.add_argument(
        "--judge-frame-overflow",
        choices=("error", "reduce"),
        default="error",
        help="On explicit judge context overflow, fail or retry with fewer uniformly sampled frames.",
    )
    evaluate.add_argument("--window-size", type=float, default=10.0)
    evaluate.add_argument("--allow-invalid-clock", action="store_true")
    evaluate.add_argument("--eval-workers", type=int, default=1)
    evaluate.add_argument("--overwrite", action="store_true")
    summarize = actions.add_parser("summarize")
    summarize.add_argument("--score-root", required=True)


def _write_duplex_metrics(response_root: str | Path, results: list[GenerateSampleResult]) -> Path:
    request_metrics = [metric for result in results for metric in result.request_metrics]
    session_metrics = [result.session_metrics for result in results if result.session_metrics]
    path = Path(response_root) / DUPLEX_METRICS_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            merge_duplex_metrics_report(
                read_duplex_metrics_report(path),
                request_metrics=request_metrics,
                session_metrics=session_metrics,
            ),
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return path


def run(args: argparse.Namespace) -> int:
    if args.action == "summarize":
        print(json.dumps(summarize_scores(args.score_root), ensure_ascii=False, indent=2))
        return 0

    samples = load_samples(
        args.dataset,
        split=args.split,
        family=args.family,
        media_root=args.media_root,
        limit=args.limit,
        ids=args.ids,
    )
    if not samples:
        raise ValueError("no samples selected; check --dataset/--split/--family/--ids/--limit")
    if args.action == "generate":
        if args.concurrency < 1:
            raise ValueError("--concurrency must be at least 1")
        live = args.backend == BACKEND_LIVE
        url = args.url or (
            "ws://localhost:8099/v1/live/sessions" if live else "ws://localhost:8099/v1/realtime?duplex=1"
        )
        if args.instructions is None:
            instructions = None if live else DEFAULT_INSTRUCTIONS
        else:
            instructions = args.instructions or None

        async def generate() -> list[GenerateSampleResult]:
            semaphore = asyncio.Semaphore(args.concurrency)

            async def generate_one(sample: DuplexSample) -> GenerateSampleResult:
                async with semaphore:
                    return await generate_sample(
                        sample,
                        url=url,
                        model=args.model,
                        ref_audio=args.ref_audio,
                        output_root=args.response_root,
                        fps=args.fps,
                        mix=args.mix,
                        pace=args.pace,
                        clock=args.clock,
                        overwrite=args.overwrite,
                        collect_stage_metrics=args.print_stage,
                        instructions=instructions,
                        turn_detection=args.turn_detection,
                        backend=args.backend,
                        voice=args.voice,
                    )

            return list(await asyncio.gather(*(generate_one(sample) for sample in samples)))

        results = asyncio.run(generate())
        _write_duplex_metrics(args.response_root, results)
        if args.print_stage:
            skipped = sum(not result.generated for result in results)
            if skipped:
                print(
                    f"Stage metrics are unavailable for {skipped} skipped sample(s); "
                    "use --overwrite to regenerate them.",
                    file=sys.stderr,
                )
            successful_results = [
                result
                for result in results
                if result.generated and result.metadata.get("response_done") is True and not result.error
            ]
            failed = sum(result.generated for result in results) - len(successful_results)
            if failed:
                print(f"Excluded {failed} failed sample(s) from stage metrics.", file=sys.stderr)
            snapshots = [
                stage_metrics
                for result in successful_results
                for metric in result.request_metrics
                if isinstance((stage_metrics := metric.get("stage_metrics")), dict)
            ]
            stages = build_stage_metrics_from_snapshots(snapshots)
            if not stages and successful_results:
                print("No stage metrics were returned for successful samples generated in this run.", file=sys.stderr)
            for stage in stages:
                print_stage_metrics(
                    TaskType.GENERATION,
                    _STAGE_PERCENTILE_METRICS,
                    _STAGE_PERCENTILES,
                    stage,
                )
        return 0

    if args.eval_workers < 1:
        raise ValueError("--eval-workers must be at least 1")
    if args.judge_frame_max_side < 0:
        raise ValueError("--judge-frame-max-side must be 0 or positive")
    frame_max_side = args.judge_frame_max_side or None
    response_root = Path(args.response_root)
    score_root = Path(args.score_root)

    def needs_evaluation(sample: DuplexSample, score_path: Path, *, verify_pr_inputs: bool = False) -> bool:
        if args.overwrite or not score_path.exists():
            return True
        cached = json.loads(score_path.read_text(encoding="utf-8"))
        if sample.family == "pr":
            if not pr_score_needs_validation(cached):
                return False
            if not verify_pr_inputs:
                return True
            response_path = response_root / sample.split / f"{sample.id}.json"
            return not reuse_pr_score_if_inputs_match(sample, response_path, score_path, cached, args.window_size)
        if sample.family == "rtd":
            cached_cap = cached.get("judge_frame_max_side")
            if cached_cap != frame_max_side:
                raise ValueError(
                    f"Cached RTD score {score_path} has judge_frame_max_side={cached_cap!r}, "
                    f"but the requested setting is {frame_max_side!r} (None means source resolution). "
                    "Rerun with --overwrite or use a fresh --score-root."
                )
            cached_policy = cached.get("judge_frame_overflow", "error")
            if cached_policy != args.judge_frame_overflow:
                raise ValueError(
                    f"Cached RTD score {score_path} has judge_frame_overflow={cached_policy!r}, "
                    f"but the requested setting is {args.judge_frame_overflow!r}. "
                    "Rerun with --overwrite or use a fresh --score-root."
                )
        return False

    # Check all selected cached scores before any worker can write a new one.
    pending: list[tuple[DuplexSample, Path]] = []
    for sample in samples:
        score_path = score_root / sample.split / f"{sample.id}.json"
        if needs_evaluation(sample, score_path):
            pending.append((sample, score_path))
    if not pending:
        return 0

    judge = DuplexJudge(args.judge_base_url, args.judge_model, api_key=args.judge_api_key)

    def evaluate_one(work: tuple[DuplexSample, Path]) -> None:
        sample, score_path = work
        if not needs_evaluation(sample, score_path, verify_pr_inputs=True):
            return
        evaluate_sample(
            sample,
            response_root / sample.split / f"{sample.id}.json",
            score_path,
            judge,
            judge_fps=args.judge_fps,
            judge_video_mode=args.judge_video_mode,
            judge_frame_max_side=frame_max_side,
            judge_frame_overflow=args.judge_frame_overflow,
            window_size=args.window_size,
            allow_invalid_clock=args.allow_invalid_clock,
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.eval_workers) as executor:
        list(executor.map(evaluate_one, pending))
    return 0


class OmniDuplexEvalSubcommand(OmniBenchmarkSubcommandBase):
    """Run the Omni-DuplexEval generation or scoring workflow."""

    name = "omni-duplex-eval"
    help = "Generate, evaluate, or summarize Omni-DuplexEval artifacts."

    @classmethod
    def add_cli_args(cls, parser: argparse.ArgumentParser) -> None:
        add_cli_args(parser)

    @staticmethod
    def cmd(args: argparse.Namespace) -> None:
        run(args)
