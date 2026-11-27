# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""YuE2-compatible WildSongBench lyric PER evaluation and result projection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import regex

SECTION_TAG = regex.compile(r"\[[^\]\n]+\]")


def phonemes(text: str, language: str, english_g2p: Any) -> list[str]:
    text = SECTION_TAG.sub(" ", text)
    if language == "zh":
        from pypinyin import Style, lazy_pinyin
        from zhconv import convert

        return lazy_pinyin(convert(text, "zh-cn"), style=Style.TONE3, neutral_tone_with_five=True, errors="ignore")
    return [phone for phone in english_g2p(text) if phone.isalnum()]


def score(results: list[dict[str, Any]], directory: Path, asr_repeats: int) -> None:
    import jiwer

    from vllm_omni.benchmarks.data_modules import seed_tts_eval

    english_g2p = None
    if any(row["language"] == "en" and "audio" in row for row in results):
        from g2p_en import G2p

        english_g2p = G2p()
    for row in results:
        if "audio" not in row:
            continue
        reference = phonemes(row["input"], row["language"], english_g2p)
        if not reference:
            row["scoring_error"] = "No scored units in reference lyrics"
            continue
        passes = row["asr_passes"] = []
        for pass_index in range(asr_repeats):
            attempt: dict[str, Any] = {"pass_index": pass_index}
            passes.append(attempt)
            try:
                transcript = seed_tts_eval.transcribe_wav(directory / row["audio"], row["language"])
                prediction = phonemes(transcript, row["language"], english_g2p)
                alignment = jiwer.process_words(" ".join(reference), " ".join(prediction))
                attempt.update(
                    transcript=transcript,
                    per=alignment.wer,
                    per_errors=alignment.substitutions + alignment.deletions + alignment.insertions,
                    reference_units=len(reference),
                )
            except (RuntimeError, ValueError, LookupError, OSError) as exc:
                attempt["error"] = str(exc) or type(exc).__name__
        if any("error" in attempt for attempt in passes):
            row["scoring_error"] = "One or more ASR passes failed"
        else:
            best = min(passes, key=lambda attempt: attempt["per"])
            row.update({key: best[key] for key in ("transcript", "per", "per_errors", "reference_units")})
            row["best_asr_pass_index"] = best["pass_index"]

    by_prompt: dict[int, list[dict[str, Any]]] = {}
    for row in results:
        by_prompt.setdefault(row["prompt_id"], []).append(row)
    for candidates in by_prompt.values():
        if all("per" in row for row in candidates):
            min(candidates, key=lambda row: row["per"])["selected"] = True


def summarize(results: list[dict[str, Any]], elapsed: float) -> dict[str, Any]:
    generated = [row for row in results if row.get("generated", "audio" in row)]
    scored = [row for row in generated if "per" in row]
    selected = [row for row in scored if row.get("selected")]
    summary: dict[str, Any] = {
        "requested": len(results),
        "generated": len(generated),
        "scored": len(scored),
        "selected_prompts": len(selected),
        "truncated": sum(row["truncated"] for row in generated),
        "generation_wall_s": elapsed,
        "audio_seconds_per_wall_second": sum(row["audio_s"] for row in generated) / elapsed if elapsed else 0.0,
        "songs_per_second": len(generated) / elapsed if elapsed else 0.0,
    }
    for metric in ("e2el_s", "audio_s", "rtf"):
        for percentile in (50, 95):
            summary[f"{metric}_p{percentile}"] = (
                float(np.percentile([row[metric] for row in generated], percentile)) if generated else None
            )
    for language in ("en", "zh"):
        rows = [row for row in selected if row["language"] == language]
        summary[f"micro_per_{language}"] = (
            sum(row["per_errors"] for row in rows) / sum(row["reference_units"] for row in rows) if rows else None
        )
    return summary


def write_results(directory: Path, rows: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "results.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    (directory / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
