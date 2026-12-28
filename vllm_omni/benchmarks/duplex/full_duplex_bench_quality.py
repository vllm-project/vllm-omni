# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Optional Full-Duplex-Bench ASR and v1.5 C-axis behavior evaluation."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import TypedDict, cast

from .full_duplex_bench_dataset import FDB_V10_SUBSET_TASKS, FDB_V15_SUBSETS

TRACKS = {
    "input_clean": "clean_input",
    "input_noisy": "input",
    "output_clean": "clean_output",
    "output_noisy": "output",
}
LABELS = ("C_RESPOND", "C_RESUME", "C_UNCERTAIN_HANDLING", "C_UNKNOWN")


class _Word(TypedDict):
    text: str
    timestamp: list[float]


class _Transcript(TypedDict):
    text: str
    chunks: list[_Word]


def _transcript(path: Path) -> _Transcript:
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"Missing regular FDB ASR transcript: {path}. Run --asr or supply aligned transcripts.")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("text"), str) or not isinstance(data.get("chunks"), list):
        raise ValueError(f"Invalid FDB ASR transcript: {path}")
    last_start = 0.0
    for word in data["chunks"]:
        span = word.get("timestamp") if isinstance(word, dict) else None
        if not (
            isinstance(span, list)
            and len(span) == 2
            and all(type(t) in (float, int) and math.isfinite(t) for t in span)
            and last_start <= span[0] <= span[1]
            and isinstance(word.get("text"), str)
        ):
            raise ValueError(f"Invalid ASR word alignment: {path}")
        last_start = span[0]
    return cast(_Transcript, data)


def transcribe(root: Path, official: Path) -> None:
    """Use upstream post-interruption alignment for v1.0 synthetic interruptions and full tracks elsewhere."""
    script = (official / "get_transcript/asr.py").resolve(strict=True)
    for subset in (*FDB_V10_SUBSET_TASKS, *FDB_V15_SUBSETS):
        tracks = ("output",) if subset in FDB_V10_SUBSET_TASKS else tuple(TRACKS.values())
        folder = root / subset
        if folder.is_dir():
            for track in tracks:
                subprocess.run(
                    [
                        sys.executable,
                        str(script),
                        "--root_dir",
                        str(folder),
                        "--task",
                        "user_interruption" if subset == "synthetic_user_interruption" else "default",
                        "--audio_name",
                        f"{track}.wav",
                    ],
                    check=True,
                )
            for sample in folder.iterdir():
                if sample.is_dir():
                    for track in tracks:
                        _transcript(sample / f"{track}.json")


class BehaviorJudge:
    """Use upstream's prompt, model, seed and four transcript roles with bounded requests."""

    def __init__(self, official: Path, base_url: str, model: str) -> None:
        from openai import OpenAI

        self.prompt = (official / "evaluation/instruction/behavior.txt").read_text(encoding="utf-8")
        self.model = model
        self.client = OpenAI(base_url=base_url, timeout=90.0, max_retries=2)

    def __call__(self, folder: Path) -> str:
        transcripts = {key: _transcript(folder / f"{track}.json") for key, track in TRACKS.items()}
        response = self.client.chat.completions.create(
            model=self.model,
            seed=1,
            messages=[
                {"role": "system", "content": self.prompt},
                {"role": "user", "content": json.dumps(transcripts, ensure_ascii=False, separators=(",", ":"))},
            ],
        )
        choice = response.choices[0]
        if choice.finish_reason != "stop" or not choice.message.content:
            raise ValueError(f"Incomplete FDB judge response for {folder}: {choice.finish_reason}")
        result = json.loads(choice.message.content)
        tags = result.get("behaviour") if isinstance(result, dict) else None
        if not isinstance(tags, list) or len(tags) != 1 or tags[0] not in LABELS:
            raise ValueError(f"Expected one official FDB behavior label for {folder}")
        (folder / "content_tag.json").write_text(json.dumps(result), encoding="utf-8")
        return tags[0]
