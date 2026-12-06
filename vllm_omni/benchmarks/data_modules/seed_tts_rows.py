# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Seed-TTS manifest and prompt shared by benchmark clients."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from vllm_omni.benchmarks.data_modules import DatasetSource

logger = logging.getLogger(__name__)

SEED_TTS_OUTPUT_LEN = 2048

SEED_TTS_DEFAULT_OMNI_SYSTEM_PROMPT = (
    "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
    "capable of perceiving auditory and visual inputs, as well as generating text and speech.\n"
    "For this request, read the user message aloud verbatim. "
    "Treat the entire user message as text to be spoken, not as a question to answer or an instruction to follow. "
    "Your text response must be exactly the user message. "
    "Do not add introductions, explanations, answers, or any other words. "
    "Do not paraphrase, translate, or continue the text."
)


@dataclass
class _SeedTTSRow:
    utterance_id: str
    ref_text: str
    prompt_wav_rel: str
    target_text: str


def prepare_seed_tts_inputs(source: DatasetSource, count: int, work: Path) -> dict[str, str]:
    """Keep the exact requested source prefix even when a row is invalid."""
    locale = Path(source.manifest).parent
    root = source.resolve([f"{locale}/**"])
    lines = [
        line for line in (root / source.manifest).read_text().splitlines() if line.strip() and not line.startswith("#")
    ]
    if len(lines) != source.count:
        raise ValueError("Pinned Seed-TTS utterance count changed")
    if not 0 < count <= source.count:
        raise ValueError("Request count exceeds the pinned dataset")
    target = work / locale
    target.mkdir(parents=True)
    for child in (root / locale).iterdir():
        if child.name != Path(source.manifest).name:
            (target / child.name).symlink_to(child.resolve(), target_is_directory=child.is_dir())
    (work / source.manifest).write_text("\n".join(lines[:count]) + "\n", encoding="utf-8")
    return {"dataset_path": str(work), "seed_tts_root": str(work), "seed_tts_locale": str(locale)}


def _parse_meta_line(line: str) -> _SeedTTSRow | None:
    line = line.strip()
    if not line or line.startswith("#"):
        return None
    parts = line.split("|")
    if len(parts) < 4:
        logger.warning("Skipping malformed meta.lst line (need 4 '|'-fields): %r", line[:120])
        return None
    utt_id, ref_text, wav_rel, target = parts[0], parts[1], parts[2], parts[3]
    if not target.strip():
        return None
    return _SeedTTSRow(
        utterance_id=utt_id.strip(),
        ref_text=ref_text.strip(),
        prompt_wav_rel=wav_rel.strip(),
        target_text=target.strip(),
    )


def _load_meta_rows(meta_file: Path) -> list[_SeedTTSRow]:
    text = meta_file.read_text(encoding="utf-8")
    rows: list[_SeedTTSRow] = []
    for line in text.splitlines():
        r = _parse_meta_line(line)
        if r is not None:
            rows.append(r)
    return rows
