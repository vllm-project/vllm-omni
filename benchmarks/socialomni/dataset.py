# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Dataset loading for the SocialOmni benchmark."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

SOCIALOMNI_DATASET_ID = "alexisty/SocialOmni"
SOCIALOMNI_DATASET_REVISION = "3b76009b45090eaa54007454c93a831f3cc8e1e6"
SOCIALOMNI_METADATA_SHA256 = {
    "level1": "051f2e7ca0618de6e78843c64a3800606904be819f47c1e5c771f1c6a49faa23",
}


@dataclass(frozen=True)
class SocialOmniLevel1Sample:
    sample_id: str
    video_path: str
    question: str
    options: tuple[str, str, str, str]
    gold_answer: str
    visibility: str


def _level_dir(root: Path, level: str, metadata: str) -> Path:
    candidates = [root / "data" / level, root / level]
    if root.name == level:
        candidates.insert(0, root)
    for candidate in candidates:
        if (candidate / metadata).is_file():
            resolved = candidate.resolve()
            if not resolved.is_relative_to(root):
                raise ValueError(f"SocialOmni {level} directory escapes dataset root")
            return resolved
    raise FileNotFoundError(f"SocialOmni metadata not found: {candidates[0] / metadata}")


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid SocialOmni metadata {path}: {exc}") from exc


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def inspect_socialomni_dataset(dataset_root: str | Path, levels: Sequence[str]) -> dict[str, Any]:
    """Identify local metadata against the pinned public dataset revision."""
    root = Path(dataset_root).expanduser().resolve()
    metadata_names = {
        "level1": ("level_1", "dataset.json"),
    }
    level_dirs = {level: _level_dir(root, *metadata_names[level]) for level in levels}
    observed = {level: _sha256(level_dirs[level] / metadata_names[level][1]) for level in levels}
    metadata_matches_expected_revision = all(observed[level] == SOCIALOMNI_METADATA_SHA256[level] for level in levels)
    return {
        "expected_huggingface_revision": SOCIALOMNI_DATASET_REVISION,
        "verification_scope": "metadata_only",
        "metadata_sha256": observed,
        "metadata_matches_expected_revision": metadata_matches_expected_revision,
    }


def _object(value: Any, description: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"{description} must be a JSON object")
    return value


def _text(row: dict[str, Any], key: str, description: str) -> str:
    value = str(row.get(key) or "").strip()
    if not value:
        raise ValueError(f"{description} has no non-empty {key!r}")
    return value


def _video_path(level_dir: Path, raw: str, level: str, description: str) -> str:
    if "\\" in raw or "\x00" in raw:
        raise ValueError(f"{description} uses an unsafe media path: {raw!r}")
    relative = PurePosixPath(raw)
    if relative.is_absolute() or any(part in {"", ".", ".."} for part in relative.parts):
        raise ValueError(f"{description} uses an unsafe media path: {raw!r}")
    parts = list(relative.parts)
    if parts[:2] == ["data", level]:
        parts = parts[2:]
    elif parts[:1] == [level]:
        parts = parts[1:]
    elif parts[:1] in (["data"], ["level_1"], ["level_2"]):
        raise ValueError(f"{description} references the wrong dataset level")
    if parts[:1] == ["videos"]:
        parts = parts[1:]
    if not parts:
        raise ValueError(f"{description} uses an empty media path")
    videos = (level_dir / "videos").resolve()
    path = videos.joinpath(*parts).resolve()
    if not videos.is_relative_to(level_dir) or not path.is_relative_to(videos):
        raise ValueError(f"{description} media path escapes videos/")
    return str(path)


def _mini(
    samples: Sequence[SocialOmniLevel1Sample], groups: tuple[str, str], group: Callable[[SocialOmniLevel1Sample], str]
) -> list[SocialOmniLevel1Sample]:
    selected: dict[str, SocialOmniLevel1Sample] = {}
    for sample in samples:
        selected.setdefault(group(sample), sample)
        if all(name in selected for name in groups):
            return [selected[name] for name in groups]
    raise ValueError(f"SocialOmni mini set is missing groups: {set(groups) - set(selected)}")


def _limit(samples: list[SocialOmniLevel1Sample], max_samples: int | None) -> list[SocialOmniLevel1Sample]:
    if max_samples is not None and max_samples < 0:
        raise ValueError("max_samples must be non-negative")
    selected = samples if max_samples is None else samples[:max_samples]
    for sample in selected:
        if not Path(sample.video_path).is_file():
            raise FileNotFoundError(f"SocialOmni sample {sample.sample_id} video is missing: {sample.video_path}")
    return selected


def load_socialomni_level1_samples(
    dataset_root: str | Path,
    *,
    max_samples: int | None = None,
    mini: bool = False,
) -> list[SocialOmniLevel1Sample]:
    """Load speaker-attribution items while preserving nested media paths."""
    root = Path(dataset_root).expanduser().resolve()
    level_dir = _level_dir(root, "level_1", "dataset.json")
    payload = _read_json(level_dir / "dataset.json")
    if not isinstance(payload, list):
        raise TypeError("SocialOmni Level 1 dataset.json must contain an array")
    samples: list[SocialOmniLevel1Sample] = []
    seen: set[str] = set()
    for index, raw_row in enumerate(payload):
        description = f"SocialOmni Level 1 row {index}"
        row = _object(raw_row, description)
        sample_id = _text(row, "id", description)
        if sample_id in seen:
            raise ValueError(f"Duplicate SocialOmni Level 1 sample id: {sample_id}")
        seen.add(sample_id)
        raw_options = row.get("options")
        if not isinstance(raw_options, list) or len(raw_options) != 4:
            raise ValueError(f"{description} must contain exactly four options")
        options = tuple(
            re.sub(r"^[A-D][.)]\s*", "", str(option).strip(), flags=re.IGNORECASE) for option in raw_options
        )
        answer = _text(row, "correct_answer", description).upper()
        if answer not in {"A", "B", "C", "D"}:
            raise ValueError(f"{description} has invalid correct_answer {answer!r}")
        metadata = _object(row.get("metadata"), f"{description} metadata")
        consistency = _text(metadata, "consistency", description).lower()
        visibility = {
            "consistent": "speaker_visible",
            "inconsistent": "visibility_mismatch",
        }.get(consistency)
        if visibility is None:
            raise ValueError(f"{description} has invalid consistency {consistency!r}")
        samples.append(
            SocialOmniLevel1Sample(
                sample_id=sample_id,
                video_path=_video_path(
                    level_dir,
                    _text(row, "video_path", description),
                    "level_1",
                    description,
                ),
                question=_text(row, "question", description),
                options=options,  # type: ignore[arg-type]
                gold_answer=answer,
                visibility=visibility,
            )
        )
    if mini:
        samples = _mini(
            samples,
            ("speaker_visible", "visibility_mismatch"),
            lambda sample: sample.visibility,
        )
    selected = _limit(samples, max_samples)
    if not selected:
        raise ValueError("SocialOmni Level 1 has an empty selection. Check the annotations and --max-samples.")
    return selected
