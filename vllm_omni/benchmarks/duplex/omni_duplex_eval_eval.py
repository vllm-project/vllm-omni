# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Evaluate and summarize generated Omni-DuplexEval artifacts."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import uuid4

from .omni_duplex_eval_clock import (
    has_response_chunks,
    normalize_response_chunks,
    normalize_response_items,
    validate_clock,
)
from .omni_duplex_eval_dataset import DuplexSample
from .omni_duplex_eval_judge import DuplexJudge, JudgeResponseError
from .omni_duplex_eval_media import extract_jpeg, materialize_media, video_duration
from .omni_duplex_eval_metrics import (
    PROTOCOL_PIN,
    aggregate_judge_votes,
    build_content_prompt,
    build_reminder_prompt,
    build_temporal_prompt,
    parse_judge_json,
    reminder_window,
    summarize_pr_results,
    summarize_temporal_results,
    temporal_window,
)

logger = logging.getLogger(__name__)

# Echo the offending reply back once and ask for the score JSON again. This
# corrects the response format only; the scoring prompt itself (and the pinned
# rubric it carries) is never reworded. Trace lines record every retry.
_JUDGE_FORMAT_FOLLOWUP = (
    "Your reply does not contain the required score fields ({fields}). "
    "Respond again with only the JSON object that includes these fields."
)


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{uuid4().hex}.part")
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


# Judge frames are sent at source resolution unless bounded. Image tokens grow
# with pixel count, so 4K frames overflow a 64K-token judge after ~10 frames
# (#7375). 1920 keeps 1080p and smaller frames unchanged.
DEFAULT_JUDGE_FRAME_MAX_SIDE = 1920
_PR_SCORE_VERSION = 1


def _text(items: list[dict[str, Any]]) -> str:
    return " ".join(str(item.get("sentence", item.get("text", ""))).strip() for item in items).strip()


def _gt_references(answers: list[object]) -> list[str]:
    """Mirror the official evaluator's reference handling.

    Drop empty strings (order-preserving, strip-based) then deduplicate while
    keeping the first occurrence, as ``non_empty_strings`` followed by
    ``load_reference_texts`` does in OpenBMB/Omni-DuplexEval. Numbering an
    empty or repeated answer would deviate from the pinned content prompt.
    """
    references = []
    for answer in answers:
        if answer is None:
            continue
        text = str(answer).strip()
        if text:
            references.append(text)
    return list(dict.fromkeys(references))


def evaluate_sample(
    sample: DuplexSample,
    response_path: Path,
    score_path: Path,
    judge: DuplexJudge,
    *,
    judge_fps: int = 2,
    judge_video_mode: str = "video_url",
    judge_frame_max_side: int | None = DEFAULT_JUDGE_FRAME_MAX_SIDE,
    window_size: float = 10.0,
    allow_invalid_clock: bool = False,
    judge_samples: int = 1,
) -> dict[str, Any]:
    if judge_samples < 1:
        raise ValueError(f"judge_samples must be at least 1, got {judge_samples}")
    score_path.parent.mkdir(parents=True, exist_ok=True)
    if score_path.exists():
        # A failed retry must not leave an older score eligible for aggregation.
        # Keep the .previous suffix: summaries and accuracy CI scan *.json.
        score_path.replace(score_path.with_name(f"{score_path.name}.{uuid4().hex}.previous"))
    trace_path = score_path.with_suffix(".judge.jsonl")
    trace_path.write_text("", encoding="utf-8")

    def judge_result(call: Callable[..., str], required: tuple[str, ...], draw: int | None = None) -> dict[str, Any]:
        def _trace(payload: dict[str, Any]) -> None:
            if draw is not None:
                payload = {"judge_draw": draw, **payload}
            with trace_path.open("a", encoding="utf-8") as trace:
                trace.write(json.dumps(payload, ensure_ascii=False) + "\n")

        try:
            raw_response = call()
        except JudgeResponseError as exc:
            _trace({"raw_response": exc.raw_response, "finish_reason": exc.finish_reason, "error": str(exc)})
            raise
        parse_error: str | None = None
        parsed: dict[str, Any] | None = None
        try:
            parsed = parse_judge_json(raw_response, required=required)
        except ValueError as exc:
            parse_error = str(exc)
        _trace({"raw_response": raw_response, "error": parse_error})
        if parse_error is None:
            assert parsed is not None
            return parsed
        # The judge can answer in prose instead of the required score JSON, or
        # with a malformed value in a field that is present; echo the offending
        # reply back once so only the format is corrected, naming what failed
        # to parse so the retry can address it.
        followup = (
            raw_response,
            _JUDGE_FORMAT_FOLLOWUP.format(fields=", ".join(required)) + f"\n{parse_error}",
        )
        try:
            retry_response = call(followup=followup)
        except JudgeResponseError as exc:
            _trace(
                {
                    "raw_response": exc.raw_response,
                    "finish_reason": exc.finish_reason,
                    "judge_retry": True,
                    "error": str(exc),
                }
            )
            raise
        try:
            parsed = parse_judge_json(retry_response, required=required)
        except ValueError as exc:
            _trace({"raw_response": retry_response, "judge_retry": True, "error": str(exc)})
            raise
        _trace({"raw_response": retry_response, "judge_retry": True})
        return parsed

    def judge_vote(call: Callable[..., str], required: tuple[str, ...]) -> dict[str, Any]:
        if judge_samples == 1:
            return judge_result(call, required)
        votes = [judge_result(call, required, draw) for draw in range(judge_samples)]
        return {**aggregate_judge_votes(votes, required), "judge_votes": votes}

    raw = _read(response_path)
    meta = (
        _read(response_path.with_name(response_path.stem + ".meta.json"))
        if response_path.with_name(response_path.stem + ".meta.json").exists()
        else {}
    )
    validate_clock(meta, allow_invalid=allow_invalid_clock)
    result: dict[str, Any] = {
        "id": sample.id,
        "family": sample.family,
        "task_type": sample.task_type,
        "protocol_pin": PROTOCOL_PIN,
        "response_meta": meta,
        "judge_model": getattr(judge, "model", None),
        "judge_video_mode": judge_video_mode,
        "judge_frame_max_side": judge_frame_max_side,
    }
    if judge_samples > 1:
        result["judge_samples"] = judge_samples
    if sample.family == "rtd":
        items = normalize_response_items(raw)
        video_path = materialize_media(sample.video, score_path.parent / ".media", sample.id, ".mp4")
        duration = sample.video_duration or video_duration(video_path)
        temporal_rows = []
        for item in items:
            window = temporal_window(item["start"], item["end"], duration)
            if not window:
                temporal_rows.append(
                    {
                        **item,
                        "sentence_start": item["start"],
                        "sentence_end": item["end"],
                        "sentence_duration": max(0.0, item["end"] - item["start"]),
                        "error": "No valid temporal window",
                        "temporal_score": 0,
                        "is_relevant": 0,
                    }
                )
                continue
            frames = _extract_frames(video_path, _times(*window, fps=judge_fps), max_side=judge_frame_max_side)
            parsed = judge_vote(
                lambda **kw: judge.temporal(
                    build_temporal_prompt(*window, item["sentence"], sample.question_text), frames, **kw
                ),
                ("temporal_score", "is_relevant"),
            )
            temporal_rows.append(
                {
                    **item,
                    "sentence_start": item["start"],
                    "sentence_end": item["end"],
                    "sentence_duration": max(0.0, item["end"] - item["start"]),
                    "window_start": window[0],
                    "window_end": window[1],
                    "error": None,
                    **parsed,
                }
            )
        content_frames = None
        if judge_video_mode == "frame-sample":
            content_frames = _extract_frames(video_path, _content_frame_times(duration), max_side=judge_frame_max_side)
        content_prompt = build_content_prompt(
            _text(items), sample.question_text, _gt_references([sample.answer1, sample.answer2])
        )
        try:
            content = judge_vote(
                lambda **kw: judge.content(
                    content_prompt, video_path, frames=content_frames, mode=judge_video_mode, **kw
                ),
                ("content_score",),
            )
        except Exception as exc:
            # A long clip can overflow the judge model's context window when the
            # whole video is passed through (video_url mode): the judge answers
            # HTTP 400 "Input length (83158) exceeds model's maximum context
            # length (65536)" (#9089).  Degrade that single content call to the
            # frame-sample path instead of failing the whole run.
            if judge_video_mode != "video_url" or not _is_judge_context_length_error(exc):
                raise
            logger.warning(
                "Judge rejected the full video for %s (context length exceeded); "
                "retrying the content prompt in frame-sample mode",
                sample.id,
            )
            content_frames = _extract_frames(video_path, _content_frame_times(duration), max_side=judge_frame_max_side)
            if not content_frames:
                # Nothing to fall back to: keep the original judge error.
                raise
            # With judge_samples > 1, every draw is repeated here so all votes judge the same input.
            content = judge_vote(
                lambda **kw: judge.content(
                    content_prompt, video_path, frames=content_frames, mode="frame-sample", **kw
                ),
                ("content_score",),
            )
            content["judge_input_fallback"] = "frame-sample"
        if content_frames is not None:
            content["frame_count"] = len(content_frames)
        result.update(
            {
                "temporal": {"sentences": temporal_rows, "summary": summarize_temporal_results(temporal_rows)},
                "content": content,
            }
        )
    else:
        if sample.task_type is None:
            raise ValueError(f"missing proactive-reminder task type for split {sample.split!r}")
        task = sample.task_type
        event_rows = []
        for start, response in _pr_segments(sample, raw, window_size):
            if response:
                row = judge_vote(
                    lambda **kw: judge.chat(
                        build_reminder_prompt(sample.question_text, response, task, sample.answer1), **kw
                    ),
                    ("success_score",),
                )
            else:
                row = {"success_score": 0}
            row["response_segment"] = response
            if start is None:
                row.pop("start_time", None)
            else:
                row["start_time"] = start
            event_rows.append(row)
        scores = [int(row.get("success_score", 0)) for row in event_rows]
        result["pr_score_version"] = _PR_SCORE_VERSION
        result["pr"] = {
            "events": event_rows,
            "all_success": bool(scores) and all(score == 1 for score in scores),
            "total_score": int(bool(scores) and all(score == 1 for score in scores)),
        }
    _write(score_path, result)
    return result


def _times(start: float, end: float, *, fps: int) -> list[float]:
    count = max(1, int((end - start) * fps))
    return (
        [start + (end - start) / 2] if count == 1 else [start + i * (end - start) / (count - 1) for i in range(count)]
    )


def _is_judge_context_length_error(exc: BaseException) -> bool:
    """True when the judge rejected the request because its input was too long.

    The judge client raises ``requests.HTTPError`` with the HTTP response
    attached, e.g. HTTP 400
    ``Input length (83158) exceeds model's maximum context length (65536)``.
    """
    response = getattr(exc, "response", None)
    if getattr(response, "status_code", None) != 400:
        return False
    text = str(getattr(response, "text", "") or "").lower()
    if "context length" in text:
        return True
    # Other OpenAI-compatible judges phrase the same rejection differently.
    return "input length" in text and "exceed" in text


def _extract_frames(path: str | Path, timestamps: list[float], *, max_side: int | None = None) -> list[bytes]:
    """Extract only decodable JPEG frames; clips can end on non-keyframes."""
    frames = []
    for timestamp in timestamps:
        try:
            frame = extract_jpeg(path, timestamp=timestamp, max_side=max_side)
        except (OSError, ValueError):
            continue
        if frame.startswith(b"\xff\xd8"):
            frames.append(frame)
    return frames


def _content_frame_times(duration: float) -> list[float]:
    """Sample the full video at approximately one frame every three seconds.

    The count is not capped. The ``video_url`` overflow fallback sends this
    whole list, so a long clip can exceed the judge context again. That second
    error is not caught and fails the sample.
    """
    if duration <= 0:
        return []
    times = []
    timestamp = 0.0
    while timestamp < duration:
        times.append(min(timestamp, max(0.0, duration - 0.01)))
        timestamp += 3.0
    return times


def _reminder_times(sample: DuplexSample) -> list[float]:
    values = []
    for value in (sample.reminder1, sample.reminder2):
        if isinstance(value, dict):
            value = value.get("start", value.get("time"))
        try:
            if value is not None:
                values.append(float(value))
        except (TypeError, ValueError):
            pass
    return values


def _pr_segments(sample: DuplexSample, raw: Any, window_size: float) -> list[tuple[float | None, str]]:
    times = _reminder_times(sample)
    chunks = normalize_response_chunks(raw)
    separator = "" if has_response_chunks(raw) else " "
    if sample.task_type == "correction" or not times:
        return [(None, separator.join(chunk["text"] for chunk in chunks).strip())]
    segments: list[tuple[float | None, str]] = []
    for start in times:
        lo, hi = reminder_window(start, window_size)
        text = separator.join(chunk["text"] for chunk in chunks if lo <= chunk["current_time"] <= hi)
        segments.append((start, text.strip()))
    return segments


def pr_score_needs_validation(score: dict[str, Any]) -> bool:
    pr = score.get("pr", {})
    if "events" not in pr:
        return False
    version = score.get("pr_score_version")
    if version is None:
        return True
    if version != _PR_SCORE_VERSION:
        raise ValueError(f"Unsupported PR score version {version!r}. Use a compatible evaluator or --overwrite.")
    return any(
        isinstance(segment := event.get("response_segment"), str)
        and not segment.strip()
        and event.get("success_score") == 1
        for event in pr["events"]
    )


def reuse_pr_score_if_inputs_match(
    sample: DuplexSample, response_path: Path, score_path: Path, cached: dict[str, Any], window_size: float
) -> bool:
    segments = _pr_segments(sample, _read(response_path), window_size)
    events = cached["pr"]["events"]
    if len(events) != len(segments):
        return False
    for event, (start, text) in zip(events, segments, strict=True):
        if event.get("response_segment") != text or (not text and event.get("success_score") != 0):
            return False
        if event.get("start_time") != start or ("start_time" in event) != (start is not None):
            return False
    _write(score_path, {**cached, "pr_score_version": _PR_SCORE_VERSION})
    return True


def summarize_scores(score_root: str | Path) -> dict[str, Any]:
    rows = []
    for path in sorted(Path(score_root).rglob("*.json")):
        if not path.name.endswith("_summary.json"):
            row = _read(path)
            if pr_score_needs_validation(row):
                raise ValueError(f"{path} has unverified PR response segments. Rerun evaluate for this sample.")
            row.setdefault("split", path.parent.name)
            rows.append(row)
    rtd_rows = [row for row in rows if "temporal" in row]
    # Only RTD uses judge frames. Legacy RTD scores without the field used
    # source resolution, the same as None.
    frame_max_sides = {row.get("judge_frame_max_side") for row in rtd_rows}
    if len(frame_max_sides) > 1:
        raise ValueError(
            f"{score_root} mixes judge_frame_max_side values {sorted(frame_max_sides, key=str)}; "
            "rerun evaluate for all scored RTD samples with --overwrite and one value"
        )
    rtd_temporal = [
        row["temporal"]["summary"] | {"content_score": row.get("content", {}).get("content_score", 0.0)}
        for row in rtd_rows
    ]
    pr = [{"task_type": row.get("task_type"), **row.get("pr", {})} for row in rows if "pr" in row]
    result = {"protocol_pin": PROTOCOL_PIN, "samples": len(rows)}
    if rtd_temporal:
        result["judge_frame_max_side"] = frame_max_sides.pop()
        by_task: dict[str, list[dict[str, float]]] = {}
        for row in rtd_rows:
            by_task.setdefault(str(row.get("split", row.get("task_type", "unknown"))), []).append(
                {
                    "content": float(row.get("content", {}).get("content_score", 0.0)),
                    "temporal": float(row["temporal"]["summary"].get("avg_temporal_score", 0.0)),
                }
            )
        result["rtd"] = {
            "mean_content_score": sum(item["content_score"] for item in rtd_temporal) / len(rtd_temporal),
            "mean_avg_temporal_score": sum(item["avg_temporal_score"] for item in rtd_temporal) / len(rtd_temporal),
            "by_task": {
                task: {
                    "mean_content_score": sum(item["content"] for item in values) / len(values),
                    "mean_avg_temporal_score": sum(item["temporal"] for item in values) / len(values),
                }
                for task, values in by_task.items()
            },
        }
    if pr:
        result["pr"] = summarize_pr_results(pr)
    return result
