# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""YuE2-compatible WildSongBench lyric PER evaluation and result projection."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import httpx
import regex

logger = logging.getLogger(__name__)

SECTION_TAG = regex.compile(r"\[[^\]\n]+\]")
DEFAULT_ASR_MODEL = "Qwen/Qwen3-ASR-1.7B"


def get_asr_model() -> str:
    return os.environ.get("WILDSONG_ASR_MODEL", DEFAULT_ASR_MODEL)


def _transcribe_wav(path: Path, url: str, model: str, timeout: float) -> str:
    try:
        with path.open("rb") as audio:
            response = httpx.post(
                url,
                files={"file": (path.name, audio, "audio/wav")},
                data={"model": model, "temperature": "0"},
                timeout=timeout,
            )
        response.raise_for_status()
    except httpx.HTTPError as exc:
        raise RuntimeError(f"Qwen3-ASR transcription failed: {exc}") from exc
    payload = response.json()
    if not isinstance(payload, dict) or not isinstance(payload.get("text"), str):
        raise ValueError("Qwen3-ASR response lacks a string text field")
    return payload["text"].strip()


def phonemes(text: str, language: str, english_g2p: Any) -> list[str]:
    text = SECTION_TAG.sub(" ", text)
    if language == "zh":
        from pypinyin import Style, lazy_pinyin
        from zhconv import convert

        return lazy_pinyin(convert(text, "zh-cn"), style=Style.TONE3, neutral_tone_with_five=True, errors="ignore")
    return [phone for phone in english_g2p(text) if phone.isalnum()]


def _scoring_error(exc: Exception, logged_hints: set[str]) -> str:
    error = str(exc) or type(exc).__name__
    if isinstance(exc, ImportError):
        hint = "Install the evaluator dependencies with pip install 'vllm-omni[dev]'."
    elif isinstance(exc, LookupError) and ("averaged_perceptron_tagger" in error or "cmudict" in error):
        hint = (
            "Install the NLTK data with python -m nltk.downloader "
            "cmudict averaged_perceptron_tagger averaged_perceptron_tagger_eng."
        )
    else:
        return error
    if hint not in logged_hints:
        logger.warning("WildSongBench PER failed: %s %s", error, hint)
        logged_hints.add(hint)
    return f"{error} {hint}"


def score(
    results: list[dict[str, Any]],
    directory: Path,
    asr_repeats: int,
    *,
    asr_url: str | None = None,
    asr_timeout: float | None = None,
) -> None:
    logged_hints: set[str] = set()
    generated = [row for row in results if "audio" in row]
    if asr_timeout is None:
        asr_timeout = 300.0
    if asr_url is None:
        asr_url = "http://127.0.0.1:8092/v1/audio/transcriptions"
    asr_model = get_asr_model()
    try:
        import jiwer
    except ImportError as exc:
        error = _scoring_error(exc, logged_hints)
        for row in generated:
            row["scoring_error"] = error
        return

    english_g2p = None
    english_setup_error = None
    if any(row["language"] == "en" for row in generated):
        try:
            from g2p_en import G2p

            english_g2p = G2p()
        except (ImportError, RuntimeError, ValueError, LookupError, OSError) as exc:
            english_setup_error = f"English G2P setup failed: {_scoring_error(exc, logged_hints)}"
    for row in generated:
        if row["language"] == "en" and english_setup_error is not None:
            row["scoring_error"] = english_setup_error
            continue
        try:
            reference = phonemes(row["input"], row["language"], english_g2p)
        except (ImportError, RuntimeError, ValueError, LookupError, OSError) as exc:
            row["scoring_error"] = _scoring_error(exc, logged_hints)
            continue
        if not reference:
            row["scoring_error"] = "No scored units in reference lyrics"
            continue
        passes = row["asr_passes"] = []
        for pass_index in range(asr_repeats):
            attempt: dict[str, Any] = {"pass_index": pass_index}
            passes.append(attempt)
            try:
                transcript = _transcribe_wav(directory / row["audio"], asr_url, asr_model, asr_timeout)
                prediction = phonemes(transcript, row["language"], english_g2p)
                alignment = jiwer.process_words(" ".join(reference), " ".join(prediction))
                attempt.update(
                    transcript=transcript,
                    per=alignment.wer,
                    per_errors=alignment.substitutions + alignment.deletions + alignment.insertions,
                    reference_units=len(reference),
                )
            except (ImportError, RuntimeError, ValueError, LookupError, OSError) as exc:
                attempt["error"] = _scoring_error(exc, logged_hints)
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


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    generated = [row for row in results if row.get("generated", "audio" in row)]
    scored = [row for row in generated if "per" in row]
    selected = [row for row in scored if row.get("selected")]
    summary: dict[str, Any] = {
        "requested": len(results),
        "generated": len(generated),
        "scored": len(scored),
        "selected_prompts": len(selected),
        "truncated": sum(row["truncated"] for row in generated),
    }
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
