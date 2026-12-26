# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Optional Full-Duplex-Bench v1.5 ASR and C-axis behavior evaluation."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

from .full_duplex_bench_dataset import FDB_V15_SUBSETS

TRACKS = {
    "input_clean": "clean_input",
    "input_noisy": "input",
    "output_clean": "clean_output",
    "output_noisy": "output",
}
LABELS = ("C_RESPOND", "C_RESUME", "C_UNCERTAIN_HANDLING", "C_UNKNOWN")


def _transcript(path: Path) -> dict[str, object]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("text"), str) or not isinstance(data.get("chunks"), list):
        raise ValueError(f"Invalid FDB ASR transcript: {path}")
    for word in data["chunks"]:
        span = word.get("timestamp") if isinstance(word, dict) else None
        if not (
            isinstance(span, list)
            and len(span) == 2
            and all(type(t) in (float, int) and math.isfinite(t) for t in span)
            and 0 <= span[0] <= span[1]
            and isinstance(word.get("text"), str)
        ):
            raise ValueError(f"Invalid ASR word alignment: {path}")
    return data


def transcribe(root: Path, official: Path) -> None:
    """Invoke the upstream script in the caller's environment with full, uncropped audio."""
    script = (official / "get_transcript/asr.py").resolve(strict=True)
    for subset in FDB_V15_SUBSETS:
        folder = root / subset
        if folder.is_dir():
            for track in TRACKS.values():
                subprocess.run(
                    [
                        sys.executable,
                        str(script),
                        "--root_dir",
                        str(folder),
                        "--task",
                        "default",
                        "--audio_name",
                        f"{track}.wav",
                    ],
                    check=True,
                )
            for sample in folder.iterdir():
                if sample.is_dir():
                    for track in TRACKS.values():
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
