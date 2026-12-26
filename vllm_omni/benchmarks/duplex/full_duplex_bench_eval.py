# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Offline scoring of Full-Duplex-Bench v1.0 and v1.5 realtime exports."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .full_duplex_bench_dataset import FDB_V15_SUBSETS, discover_full_duplex_bench
from .full_duplex_bench_quality import LABELS, BehaviorJudge, transcribe

THRESHOLDS_MS = (500, 1000, 1500)
SILENCE_S = 0.5
Segments = list[tuple[float, float]]


@dataclass(frozen=True)
class Score:
    source_id: str
    onset_s: float
    end_s: float
    stop_ms: float | None
    clean_stop_ms: float | None
    response_ms: float | None
    behavior: str | None = None


def _stop_ms(speech: Segments, onset: float) -> float | None:
    """A turn must already be voiced at onset. Ignore short pauses *after* onset."""
    stop = None
    for start, end in speech:
        if stop is None:
            if start < onset < end:
                stop = end
        elif start - stop <= SILENCE_S:
            stop = end
        else:
            break
    return None if stop is None else round((stop - onset) * 1000, 3)


def score_pair(
    source_id: str, onset: float, end: float, speech: Segments, clean: Segments, behavior: str | None = None
) -> Score:
    response = next(
        (
            round((start - end) * 1000, 3)
            for i, (start, _) in enumerate(speech)
            if start >= end and (i == 0 or start - speech[i - 1][1] > SILENCE_S)
        ),
        None,
    )
    return Score(source_id, onset, end, _stop_ms(speech, onset), _stop_ms(clean, onset), response, behavior)


def _distribution(ms: list[float]) -> dict[str, float | int | None]:
    return {
        "n": len(ms),
        "mean": float(np.mean(ms)) if ms else None,
        **{f"p{q}": float(np.percentile(ms, q)) if ms else None for q in (50, 95, 99)},
    }


def _rate(ms: list[float], limit: int) -> dict[str, float | int | None]:
    count = sum(value <= limit for value in ms)
    return {"count": count, "eligible": len(ms), "rate": count / len(ms) if ms else None}


def summarize(rows: list[Score], *, interruption: bool) -> dict[str, object]:
    stops = [row.stop_ms for row in rows if row.stop_ms is not None]
    labels = Counter(row.behavior for row in rows if row.behavior is not None)
    judged = labels.total()
    rate = "interruption_success" if interruption else "false_interruption"
    summary: dict[str, object] = {
        "pairs": len(rows),
        "not_speaking_at_onset": len(rows) - len(stops),
        "stop_latency_ms": _distribution(stops),
        "response_latency_ms": _distribution([row.response_ms for row in rows if row.response_ms is not None]),
        rate: {f"{limit}ms": _rate(stops, limit) for limit in THRESHOLDS_MS},
        "behavior": {
            "judged": judged,
            "counts": {label: labels[label] for label in LABELS},
            "ratios": {label: labels[label] / judged if judged else 0.0 for label in LABELS},
        },
    }
    if not interruption:
        summary["control_matched_false_interruption"] = {
            f"{limit}ms": _rate(
                [
                    r.stop_ms
                    for r in rows
                    if r.stop_ms is not None and r.clean_stop_ms is not None and r.clean_stop_ms > limit
                ],
                limit,
            )
            for limit in THRESHOLDS_MS
        }
    return summary


def _silero() -> Callable[[Path], Segments]:
    import torch
    from silero_vad import get_speech_timestamps, load_silero_vad

    from .omni_duplex_eval_media import read_audio_pcm16

    model = load_silero_vad()

    def detect(path: Path) -> Segments:
        pcm = read_audio_pcm16(path)
        waveform = torch.from_numpy(np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768)
        spans = get_speech_timestamps(waveform, model, sampling_rate=16_000)
        return [(s["start"] / 16_000, s["end"] / 16_000) for s in spans]

    return detect


def evaluate(
    root: Path,
    detect: Callable[[Path], Segments],
    judge: Callable[[Path], str] | None = None,
    asr: Callable[[Path], None] | None = None,
    official: Path | None = None,
) -> dict[str, object]:
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    v10 = "exported_samples" in manifest
    if v10 and judge is not None:
        raise ValueError("The C-axis behavior judge requires paired FDB v1.5 recordings")
    samples = discover_full_duplex_bench(root, version="1.0" if v10 else "1.5")
    if not samples or len(samples) != manifest["exported_samples" if v10 else "exported_pairs"]:
        raise ValueError("Expected all exported FDB sources, with at least one complete source")
    for sample in samples:
        for name in ("output.wav",) if v10 else ("output.wav", "clean_output.wav"):
            path = root / sample.id / name
            if not path.is_file() or path.is_symlink():
                raise ValueError(f"Expected regular FDB recording: {path}")
    if asr:
        asr(root)
    if v10:
        from .full_duplex_bench_v10 import score_v10

        return {"coverage": manifest, **score_v10(samples, detect, official)}
    rows = []
    subsets = {}
    for sample in samples:
        folder = root / sample.id
        onset, end = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))["timestamps"]
        rows.append(
            score_pair(
                sample.id,
                onset,
                end,
                detect(folder / "output.wav"),
                detect(folder / "clean_output.wav"),
                judge(folder) if judge else None,
            )
        )
    for subset in FDB_V15_SUBSETS:
        group = [r for r in rows if r.source_id.startswith(subset + "/")]
        if group:
            subsets[subset] = summarize(group, interruption=subset == "user_interruption")
    negatives = [r for r in rows if not r.source_id.startswith("user_interruption/")]
    return {
        "coverage": manifest,
        "silence_gap_s": SILENCE_S,
        "subsets": subsets,
        "non_interruptions": summarize(negatives, interruption=False),
        "samples": [asdict(row) for row in rows],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", required=True, type=Path, help="The fdb-v1.0 or fdb-v1.5 directory written by --fdb-export-eval."
    )
    parser.add_argument("--official-dir", type=Path, help="Trusted Full-Duplex-Bench v1_v1.5 checkout.")
    parser.add_argument(
        "--asr", action="store_true", help="Run official NeMo ASR on evaluation tracks (requires CUDA)."
    )
    parser.add_argument(
        "--judge-base-url", help="Opt in to sending aligned transcripts to this OpenAI-compatible endpoint."
    )
    parser.add_argument("--judge-model", default="gpt-4o-2024-08-06")
    args = parser.parse_args()
    if (args.asr or args.judge_base_url) and not args.official_dir:
        parser.error("--official-dir is required for ASR or behavior evaluation")
    root = args.root.resolve()
    detect = _silero()
    judge = None
    asr = None
    sources = {}
    if args.asr or args.judge_base_url:
        if args.asr:
            from functools import partial

            script = args.official_dir / "get_transcript/asr.py"
            sources["asr_sha256"] = sha256(script.read_bytes()).hexdigest()
            asr = partial(transcribe, official=args.official_dir)
        if args.judge_base_url:
            judge = BehaviorJudge(args.official_dir, args.judge_base_url, args.judge_model)
            sources["behavior_prompt_sha256"] = sha256(judge.prompt.encode()).hexdigest()
    report = evaluate(root, detect, judge, asr, args.official_dir)
    report["sources"] = sources
    report["silero_vad"] = version("silero-vad")
    report["judge_model"] = args.judge_model if judge else None
    report["asr_run"] = args.asr
    coverage = report["coverage"]
    quality = judge is not None or (isinstance(coverage, dict) and "exported_samples" in coverage)
    target = root / ("quality.json" if quality else "timing.json")
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(target)
    print(json.dumps(report["subsets"], indent=2))
    print(f"Full report: {target}")


if __name__ == "__main__":
    main()
