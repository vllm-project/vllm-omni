# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Portions derived from https://github.com/step-out/C3
# (Copyright (c) 2025-2026 C3 Benchmark Authors, MIT License; see vllm_omni/benchmarks/c3/LICENSE).
"""Dataset loader, Hugging Face snapshot resolver, and pinned SHA256SUMS validator for C3."""

from __future__ import annotations

import os
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Literal

import regex as re
import soundfile
from pydantic import JsonValue

from vllm_omni.benchmarks.c3.io import compute_file_sha256, read_json_file

C3_DATASET_ID = "ChengqianMa/C3"
C3_DATASET_REVISION = "451b53144ab4276a6a020609c16e324bf91e8410"
C3_SHA256SUMS_FILENAME = "SHA256SUMS"
C3_PINNED_SHA256SUMS_DIGEST = "e46f1861760bd0c70c0a8d5204493b302e1b4ba33eeddbe9840097a3b5db51f3"
C3_EXPECTED_JSON_COUNT = 21
C3_EXPECTED_AUDIO_COUNT = 1586
C3_EXPECTED_SAMPLE_RATE_HZ = 24000
C3_EXPECTED_CHANNELS = 1
C3_MINI_PER_SUBTASK = 2

LanguageCode = Literal["english", "chinese"]
LanguageSelection = Literal["all", "english", "chinese"]
EvaluationScope = Literal["automatic", "single_turn", "full", "partial"]
PhenomenonName = Literal["phonological", "semantic", "omission", "coreference", "multi-turn"]

PHENOMENA_ORDER: tuple[PhenomenonName, ...] = (
    "phonological",
    "semantic",
    "omission",
    "coreference",
    "multi-turn",
)

SAFE_TASK_KEY_RE = re.compile(r"^[a-z0-9][a-z0-9_/-]{0,127}$")
SHA256SUM_LINE_RE = re.compile(r"^([0-9a-f]{64}) [ *]([^\r\n]+)$")
_HF_REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")

__all__ = [
    "C3_DATASET_ID",
    "C3_DATASET_REVISION",
    "C3_EXPECTED_AUDIO_COUNT",
    "C3_EXPECTED_CHANNELS",
    "C3_EXPECTED_JSON_COUNT",
    "C3_EXPECTED_SAMPLE_RATE_HZ",
    "C3_MINI_PER_SUBTASK",
    "C3_PINNED_SHA256SUMS_DIGEST",
    "C3_SHA256SUMS_FILENAME",
    "C3_SUBTASK_SPECS",
    "PHENOMENA_ORDER",
    "SAFE_TASK_KEY_RE",
    "C3DatasetIdentity",
    "C3InstanceRecord",
    "C3PinnedInventory",
    "C3SubtaskSpec",
    "EvaluationScope",
    "LanguageCode",
    "LanguageSelection",
    "PhenomenonName",
    "classify_c3_instance_key",
    "download_c3_dataset",
    "load_c3_instances",
    "parse_c3_sha256sums_manifest",
    "resolve_c3_dataset_root",
    "resolve_safe_dataset_file",
    "select_subtask_specs",
    "validate_safe_task_key",
    "verify_c3_dataset_against_inventory",
]


@dataclass(frozen=True, kw_only=True)
class C3SubtaskSpec:
    language: LanguageCode
    category: str
    phenomenon: PhenomenonName
    source_json_relpath: str
    speech_dir_relpath: str
    judge_template_key: str | None
    is_multiturn: bool = False
    requires_manual_audio_judgment: bool = False
    expected_count: int


C3_SUBTASK_SPECS: tuple[C3SubtaskSpec, ...] = (
    # English (12 subtasks: 11 automatic = 744, 1 manual generation = 12, total = 756)
    C3SubtaskSpec(
        language="english",
        category="/ambiguity/phonological/generation",
        phenomenon="phonological",
        source_json_relpath="english/text/ambiguity/phonological/generation.json",
        speech_dir_relpath="english/speech/ambiguity/phonological/generation",
        judge_template_key=None,
        requires_manual_audio_judgment=True,
        expected_count=12,
    ),
    C3SubtaskSpec(
        language="english",
        category="/ambiguity/phonological/heterograph",
        phenomenon="phonological",
        source_json_relpath="english/text/ambiguity/phonological/heterograph.json",
        speech_dir_relpath="english/speech/ambiguity/phonological/heterograph",
        judge_template_key="ambiguity_phonological_heterograph",
        expected_count=5,
    ),
    C3SubtaskSpec(
        language="english",
        category="/ambiguity/phonological/pause",
        phenomenon="phonological",
        source_json_relpath="english/text/ambiguity/phonological/pause.json",
        speech_dir_relpath="english/speech/ambiguity/phonological/pause",
        judge_template_key="ambiguity_phonological_pause",
        expected_count=2,
    ),
    C3SubtaskSpec(
        language="english",
        category="/ambiguity/phonological/stress",
        phenomenon="phonological",
        source_json_relpath="english/text/ambiguity/phonological/stress.json",
        speech_dir_relpath="english/speech/ambiguity/phonological/stress",
        judge_template_key="ambiguity_phonological_stress",
        expected_count=6,
    ),
    C3SubtaskSpec(
        language="english",
        category="/ambiguity/phonological/intonation",
        phenomenon="phonological",
        source_json_relpath="english/text/ambiguity/phonological/intonation.json",
        speech_dir_relpath="english/speech/ambiguity/phonological/intonation",
        judge_template_key="ambiguity_phonological_intonation",
        expected_count=4,
    ),
    C3SubtaskSpec(
        language="english",
        category="/ambiguity/semantic/lexical",
        phenomenon="semantic",
        source_json_relpath="english/text/ambiguity/semantic/lexical.json",
        speech_dir_relpath="english/speech/ambiguity/semantic/lexical",
        judge_template_key="ambiguity_semantic_lexical",
        expected_count=13,
    ),
    C3SubtaskSpec(
        language="english",
        category="/ambiguity/semantic/syntactic",
        phenomenon="semantic",
        source_json_relpath="english/text/ambiguity/semantic/syntactic.json",
        speech_dir_relpath="english/speech/ambiguity/semantic/syntactic",
        judge_template_key="ambiguity_semantic_syntactic",
        expected_count=38,
    ),
    C3SubtaskSpec(
        language="english",
        category="/context-dependency/omission-detection",
        phenomenon="omission",
        source_json_relpath="english/text/context-dependency/omission.json",
        speech_dir_relpath="english/speech/context-dependency/omission-detection",
        judge_template_key="context_dependency_omission_detection",
        expected_count=51,
    ),
    C3SubtaskSpec(
        language="english",
        category="/context-dependency/omission-completion",
        phenomenon="omission",
        source_json_relpath="english/text/context-dependency/omission.json",
        speech_dir_relpath="english/speech/context-dependency/omission-completion",
        judge_template_key="context_dependency_omission_completion",
        expected_count=51,
    ),
    C3SubtaskSpec(
        language="english",
        category="/context-dependency/coreference-detection",
        phenomenon="coreference",
        source_json_relpath="english/text/context-dependency/coreference.json",
        speech_dir_relpath="english/speech/context-dependency/coreference-detection",
        judge_template_key="context_dependency_coreference_detection",
        expected_count=270,
    ),
    C3SubtaskSpec(
        language="english",
        category="/context-dependency/coreference-resolution",
        phenomenon="coreference",
        source_json_relpath="english/text/context-dependency/coreference.json",
        speech_dir_relpath="english/speech/context-dependency/coreference-resolution",
        judge_template_key="context_dependency_coreference_resolution",
        expected_count=270,
    ),
    C3SubtaskSpec(
        language="english",
        category="/context-dependency/multi-turn",
        phenomenon="multi-turn",
        source_json_relpath="english/text/context-dependency/multi-turn.json",
        speech_dir_relpath="english/speech/context-dependency/multi-turn",
        judge_template_key="context_dependency_multi_turn",
        is_multiturn=True,
        expected_count=34,
    ),
    # Chinese (13 subtasks: 10 automatic = 301, 3 manual generation = 22, total = 323)
    C3SubtaskSpec(
        language="chinese",
        category="/ambiguity/phonological/generation/pause",
        phenomenon="phonological",
        source_json_relpath="chinese/text/ambiguity/phonological/generation/pause.json",
        speech_dir_relpath="chinese/speech/ambiguity/phonological/generation/pause",
        judge_template_key=None,
        requires_manual_audio_judgment=True,
        expected_count=10,
    ),
    C3SubtaskSpec(
        language="chinese",
        category="/ambiguity/phonological/generation/heteronym",
        phenomenon="phonological",
        source_json_relpath="chinese/text/ambiguity/phonological/generation/heteronym.json",
        speech_dir_relpath="chinese/speech/ambiguity/phonological/generation/heteronym",
        judge_template_key=None,
        requires_manual_audio_judgment=True,
        expected_count=4,
    ),
    C3SubtaskSpec(
        language="chinese",
        category="/ambiguity/phonological/generation/tone",
        phenomenon="phonological",
        source_json_relpath="chinese/text/ambiguity/phonological/generation/tone.json",
        speech_dir_relpath="chinese/speech/ambiguity/phonological/generation/tone",
        judge_template_key=None,
        requires_manual_audio_judgment=True,
        expected_count=8,
    ),
    C3SubtaskSpec(
        language="chinese",
        category="/ambiguity/phonological/pause",
        phenomenon="phonological",
        source_json_relpath="chinese/text/ambiguity/phonological/pause.json",
        speech_dir_relpath="chinese/speech/ambiguity/phonological/pause",
        judge_template_key="ambiguity_phonological",
        expected_count=5,
    ),
    C3SubtaskSpec(
        language="chinese",
        category="/ambiguity/phonological/heteronym",
        phenomenon="phonological",
        source_json_relpath="chinese/text/ambiguity/phonological/heteronym.json",
        speech_dir_relpath="chinese/speech/ambiguity/phonological/heteronym",
        judge_template_key="ambiguity_phonological",
        expected_count=2,
    ),
    C3SubtaskSpec(
        language="chinese",
        category="/ambiguity/phonological/heterograph",
        phenomenon="phonological",
        source_json_relpath="chinese/text/ambiguity/phonological/heterograph.json",
        speech_dir_relpath="chinese/speech/ambiguity/phonological/heterograph",
        judge_template_key="ambiguity_phonological",
        expected_count=3,
    ),
    C3SubtaskSpec(
        language="chinese",
        category="/ambiguity/phonological/tone",
        phenomenon="phonological",
        source_json_relpath="chinese/text/ambiguity/phonological/tone.json",
        speech_dir_relpath="chinese/speech/ambiguity/phonological/tone",
        judge_template_key="ambiguity_phonological",
        expected_count=5,
    ),
    C3SubtaskSpec(
        language="chinese",
        category="/ambiguity/semantic",
        phenomenon="semantic",
        source_json_relpath="chinese/text/ambiguity/semantic.json",
        speech_dir_relpath="chinese/speech/ambiguity/semantic",
        judge_template_key="ambiguity_semantic",
        expected_count=118,
    ),
    C3SubtaskSpec(
        language="chinese",
        category="/context-dependency/omission-detection",
        phenomenon="omission",
        source_json_relpath="chinese/text/context-dependency/omission.json",
        speech_dir_relpath="chinese/speech/context-dependency/omission-detection",
        judge_template_key="context_dependency_omission_detection",
        expected_count=35,
    ),
    C3SubtaskSpec(
        language="chinese",
        category="/context-dependency/omission-completion",
        phenomenon="omission",
        source_json_relpath="chinese/text/context-dependency/omission.json",
        speech_dir_relpath="chinese/speech/context-dependency/omission-completion",
        judge_template_key="context_dependency_omission_completion",
        expected_count=35,
    ),
    C3SubtaskSpec(
        language="chinese",
        category="/context-dependency/coreference-detection",
        phenomenon="coreference",
        source_json_relpath="chinese/text/context-dependency/coreference.json",
        speech_dir_relpath="chinese/speech/context-dependency/coreference-detection",
        judge_template_key="context_dependency_coreference_detection",
        expected_count=30,
    ),
    C3SubtaskSpec(
        language="chinese",
        category="/context-dependency/coreference-resolution",
        phenomenon="coreference",
        source_json_relpath="chinese/text/context-dependency/coreference.json",
        speech_dir_relpath="chinese/speech/context-dependency/coreference-resolution",
        judge_template_key="context_dependency_coreference_resolution",
        expected_count=30,
    ),
    C3SubtaskSpec(
        language="chinese",
        category="/context-dependency/multi-turn",
        phenomenon="multi-turn",
        source_json_relpath="chinese/text/context-dependency/multi-turn.json",
        speech_dir_relpath="chinese/speech/context-dependency/multi-turn",
        judge_template_key="context_dependency_multi_turn",
        is_multiturn=True,
        expected_count=38,
    ),
)

_SUBTASK_BY_PREFIX: dict[str, C3SubtaskSpec] = {f"{spec.language}{spec.category}": spec for spec in C3_SUBTASK_SPECS}


@dataclass(frozen=True, kw_only=True)
class C3PinnedInventory:
    dataset_id: str
    dataset_revision: str
    manifest_sha256: str
    json_sha256: dict[str, str]
    audio_sha256: dict[str, str]


@dataclass(frozen=True, kw_only=True)
class C3InstanceRecord:
    key: str
    language: LanguageCode
    category: str
    data_id: str
    phenomenon: PhenomenonName
    instance_index: int
    audio_relpaths: tuple[str, ...]
    user_turn_texts: tuple[str, ...]
    reference: dict[str, JsonValue]
    judge_template_key: str | None
    is_multiturn: bool
    requires_manual_audio_judgment: bool


@dataclass(frozen=True, kw_only=True)
class C3DatasetIdentity:
    dataset_root: Path
    manifest_present: bool = False
    manifest_matches_pinned: bool = False
    json_digests_match_pinned: bool = False
    verified_audio_count: int = 0
    expected_audio_count: int = 0
    audio_sha256_by_relpath: dict[str, str] = field(default_factory=dict)

    @property
    def matches_pinned_revision(self) -> bool:
        return (
            self.manifest_matches_pinned
            and self.json_digests_match_pinned
            and self.verified_audio_count == self.expected_audio_count
        )


def validate_safe_task_key(value: str, label: str = "instance_key") -> str:
    if (
        not isinstance(value, str)
        or not SAFE_TASK_KEY_RE.fullmatch(value)
        or ".." in value
        or "//" in value
        or value.startswith("/")
        or value.endswith("/")
    ):
        raise ValueError(f"Unsafe or malformed {label}: {value!r}")
    return value


def classify_c3_instance_key(key: str) -> C3SubtaskSpec:
    """Validate an instance key (``<language>/<category>/<index>``) and return its matching ``C3SubtaskSpec``."""
    validate_safe_task_key(key)
    prefix, sep, idx_str = key.rpartition("/")
    if sep != "/" or not idx_str.isdigit() or (len(idx_str) > 1 and idx_str.startswith("0")):
        raise ValueError(f"Malformed C3 instance key index in {key!r}")
    spec = _SUBTASK_BY_PREFIX.get(prefix)
    if spec is None:
        raise ValueError(f"Unknown C3 subtask category in instance key {key!r}")
    item_index = int(idx_str)
    if item_index < 0 or item_index >= spec.expected_count:
        raise ValueError(
            f"C3 instance index {item_index} in {key!r} is out of bounds for {spec.category} "
            f"(expected 0..{spec.expected_count - 1})"
        )
    return spec


_HF_REVISION_TOKEN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def _hf_cache_blobs_dir(resolved_root: Path) -> Path | None:
    """Return the resolved ``blobs/`` sibling directory for a standard HF Hub ``snapshots/<rev>`` dir."""
    snapshots_dir = resolved_root.parent
    if snapshots_dir.name != "snapshots" or snapshots_dir.is_symlink():
        return None
    repo_cache_dir = snapshots_dir.parent
    if repo_cache_dir == snapshots_dir or repo_cache_dir.is_symlink():
        return None
    blobs_dir = repo_cache_dir / "blobs"
    if blobs_dir.is_symlink() or not blobs_dir.is_dir():
        return None
    return blobs_dir.resolve()


def resolve_safe_dataset_file(
    dataset_root: Path,
    relative_posix_path: str,
    *,
    must_exist: bool = False,
) -> Path:
    if not relative_posix_path or relative_posix_path.startswith(("/", "\\")) or "\\" in relative_posix_path:
        raise ValueError(f"Invalid relative dataset path: {relative_posix_path!r}")
    pure = PurePosixPath(relative_posix_path)
    if any(part in ("", ".", "..") for part in pure.parts):
        raise ValueError(f"Path traversal segment rejected in {relative_posix_path!r}")
    resolved_root = dataset_root.expanduser().resolve()
    hf_blobs_root = _hf_cache_blobs_dir(resolved_root)
    cursor = resolved_root
    for part in pure.parts[:-1]:
        cursor = cursor / part
        if cursor.is_symlink():
            raise ValueError(f"Symlink path rejected inside dataset root: {relative_posix_path!r}")
    leaf = cursor / pure.parts[-1]
    if leaf.is_symlink():
        if hf_blobs_root is None:
            raise ValueError(f"Symlink path rejected inside dataset root: {relative_posix_path!r}")
        resolved_candidate = leaf.resolve()
        if not resolved_candidate.is_relative_to(hf_blobs_root):
            raise ValueError(f"Symlink path escapes Hugging Face blobs cache: {relative_posix_path!r}")
    else:
        resolved_candidate = leaf.resolve()
        if not resolved_candidate.is_relative_to(resolved_root):
            raise ValueError(f"Path escapes dataset root: {relative_posix_path!r}")
    if must_exist and not resolved_candidate.is_file():
        raise FileNotFoundError(f"Dataset file not found: {resolved_candidate}")
    return resolved_candidate


def _validate_manifest_relative_path(relative_posix_path: str, source_label: str) -> str:
    if not relative_posix_path or relative_posix_path.startswith(("/", "\\")) or "\\" in relative_posix_path:
        raise ValueError(f"Invalid relative path {relative_posix_path!r} in {source_label}")
    pure = PurePosixPath(relative_posix_path)
    if any(part in ("", ".", "..") for part in pure.parts):
        raise ValueError(f"Path traversal segment in {relative_posix_path!r} inside {source_label}")
    return relative_posix_path


def parse_c3_sha256sums_manifest(
    manifest_path: Path,
    *,
    verify_pinned_digest: bool = True,
) -> C3PinnedInventory:
    """Parse and validate a dataset-hosted ``SHA256SUMS`` manifest against pinned digest and subtask bijection."""
    expanded_manifest = manifest_path.expanduser()
    if expanded_manifest.is_symlink():
        hf_blobs = _hf_cache_blobs_dir(expanded_manifest.parent.resolve())
        resolved_manifest = expanded_manifest.resolve()
        if hf_blobs is None or not resolved_manifest.is_relative_to(hf_blobs):
            raise ValueError(f"C3 SHA256SUMS manifest path must not be a symlink: {manifest_path}")
        manifest_path = resolved_manifest
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing C3 SHA256SUMS manifest: {manifest_path}")
    manifest_sha256 = compute_file_sha256(manifest_path)
    if verify_pinned_digest and manifest_sha256 != C3_PINNED_SHA256SUMS_DIGEST:
        raise ValueError(
            f"C3 SHA256SUMS digest mismatch in {manifest_path}: "
            f"got {manifest_sha256}, expected pinned {C3_PINNED_SHA256SUMS_DIGEST}"
        )

    json_sha256: dict[str, str] = {}
    audio_sha256: dict[str, str] = {}
    seen_paths: set[str] = set()
    raw_text = manifest_path.read_text(encoding="utf-8")
    for line_no, raw_line in enumerate(raw_text.splitlines(), start=1):
        if not raw_line.strip():
            continue
        match = SHA256SUM_LINE_RE.fullmatch(raw_line)
        if match is None:
            raise ValueError(f"Malformed SHA256SUMS entry at {manifest_path}:{line_no}")
        digest, rel_path = match.group(1), _validate_manifest_relative_path(match.group(2), str(manifest_path))
        if rel_path in seen_paths:
            raise ValueError(f"Duplicate path {rel_path!r} in {manifest_path}")
        seen_paths.add(rel_path)
        if rel_path.endswith(".json"):
            json_sha256[rel_path] = digest
        elif rel_path.endswith(".mp3"):
            audio_sha256[rel_path] = digest
        else:
            raise ValueError(f"Unexpected file entry {rel_path!r} in {manifest_path}")

    declared_json_paths = {spec.source_json_relpath for spec in C3_SUBTASK_SPECS}
    if set(json_sha256) != declared_json_paths:
        missing = sorted(declared_json_paths - set(json_sha256))
        extra = sorted(set(json_sha256) - declared_json_paths)
        raise ValueError(f"C3 SHA256SUMS JSON inventory mismatch in {manifest_path}: missing={missing}, extra={extra}")

    matched_subtasks: set[tuple[str, str]] = set()
    counts_by_subtask: dict[tuple[str, str], int] = {}
    for audio_rel in audio_sha256:
        owners = [spec for spec in C3_SUBTASK_SPECS if audio_rel.startswith(f"{spec.speech_dir_relpath}/")]
        if len(owners) != 1:
            raise ValueError(f"Audio entry {audio_rel!r} in {manifest_path} did not map uniquely to a C3 subtask")
        owner = owners[0]
        owner_id = (owner.language, owner.category)
        matched_subtasks.add(owner_id)
        counts_by_subtask[owner_id] = counts_by_subtask.get(owner_id, 0) + 1

    if verify_pinned_digest:
        if len(audio_sha256) != C3_EXPECTED_AUDIO_COUNT:
            raise ValueError(
                f"C3 SHA256SUMS audio count mismatch in {manifest_path}: "
                f"expected {C3_EXPECTED_AUDIO_COUNT}, got {len(audio_sha256)}"
            )
        if len(matched_subtasks) != len(C3_SUBTASK_SPECS):
            raise ValueError(f"C3 SHA256SUMS in {manifest_path} does not cover all {len(C3_SUBTASK_SPECS)} subtasks")
        for spec in C3_SUBTASK_SPECS:
            if not spec.is_multiturn:
                observed = counts_by_subtask.get((spec.language, spec.category), 0)
                if observed != spec.expected_count:
                    raise ValueError(
                        f"C3 SHA256SUMS audio count mismatch for {spec.language}{spec.category}: "
                        f"expected {spec.expected_count}, got {observed}"
                    )

    return C3PinnedInventory(
        dataset_id=C3_DATASET_ID,
        dataset_revision=C3_DATASET_REVISION,
        manifest_sha256=manifest_sha256,
        json_sha256=json_sha256,
        audio_sha256=audio_sha256,
    )


def select_subtask_specs(
    *,
    language: LanguageSelection = "all",
    scope: EvaluationScope = "automatic",
    categories_filter: tuple[str, ...] | None = None,
) -> list[C3SubtaskSpec]:
    selected: list[C3SubtaskSpec] = []
    allowed_langs: set[LanguageCode] = {"english", "chinese"} if language == "all" else {language}
    normalized_filter: set[str] | None = None
    if categories_filter:
        normalized_filter = {cat if cat.startswith("/") else f"/{cat}" for cat in categories_filter}

    for spec in C3_SUBTASK_SPECS:
        if spec.language not in allowed_langs:
            continue
        if scope in ("automatic", "single_turn") and spec.requires_manual_audio_judgment:
            continue
        if scope == "single_turn" and spec.is_multiturn:
            continue
        if normalized_filter is not None and spec.category not in normalized_filter:
            continue
        selected.append(spec)

    if normalized_filter is not None:
        matched_categories = {spec.category for spec in selected}
        unknown = sorted(normalized_filter - matched_categories)
        if unknown:
            raise ValueError(f"Unknown or out-of-scope C3 subtask categories: {unknown}")
    if not selected:
        raise ValueError(f"No C3 subtasks matched language={language!r}, scope={scope!r}")
    return selected


def _validate_and_normalize_source_item(
    spec: C3SubtaskSpec,
    index: int,
    raw_item: JsonValue,
) -> tuple[tuple[str, ...], dict[str, JsonValue]]:
    loc = f"{spec.source_json_relpath}[{index}]"
    if spec.is_multiturn and spec.language == "english":
        if (
            not isinstance(raw_item, list)
            or len(raw_item) < 2
            or not all(isinstance(turn, str) and turn.strip() for turn in raw_item)
        ):
            raise ValueError(f"Expected list of >=2 non-empty turn strings at {loc}")
        turns = tuple(str(turn) for turn in raw_item)
        turns_json: list[JsonValue] = [str(turn) for turn in turns]
        return turns, {"turns": turns_json}

    if not isinstance(raw_item, dict):
        raise ValueError(f"Expected JSON object at {loc}")

    if spec.is_multiturn and spec.language == "chinese":
        raw_history = raw_item.get("history")
        raw_question = raw_item.get("question")
        if (
            not isinstance(raw_history, list)
            or not raw_history
            or not all(isinstance(turn, str) and turn.strip() for turn in raw_history)
            or not isinstance(raw_question, str)
            or not raw_question.strip()
        ):
            raise ValueError(f"Malformed Chinese multi-turn record at {loc}")
        zh_turns = tuple([*(str(t) for t in raw_history), raw_question])
        return zh_turns, dict(raw_item)

    if spec.language == "chinese" and spec.phenomenon in ("omission", "coreference"):
        raw_hist = raw_item.get("history")
        if (
            not isinstance(raw_hist, list)
            or not raw_hist
            or not all(isinstance(line, str) and line.strip() for line in raw_hist)
        ):
            raise ValueError(f"Malformed Chinese dialogue history at {loc}")
        if spec.category.endswith("omission-completion") and (
            not isinstance(raw_item.get("omission_complete"), str) or not str(raw_item["omission_complete"]).strip()
        ):
            raise ValueError(f"Missing omission_complete at {loc}")
        if spec.category.endswith("coreference-resolution") and (
            not isinstance(raw_item.get("coreference_complete"), str)
            or not str(raw_item["coreference_complete"]).strip()
        ):
            raise ValueError(f"Missing coreference_complete at {loc}")
        joined = "\n".join(str(line) for line in raw_hist)
        return (joined,), dict(raw_item)

    raw_content = raw_item.get("content")
    if not isinstance(raw_content, str) or not raw_content.strip():
        raise ValueError(f"Missing non-empty content field at {loc}")

    if spec.language == "chinese":
        raw_annotation = raw_item.get("annotation")
        if not isinstance(raw_annotation, str) or not raw_annotation.strip():
            raise ValueError(f"Missing non-empty annotation field at {loc}")
    else:
        if spec.category == "/ambiguity/semantic/syntactic":
            notation_obj = raw_item.get("notation")
            if not isinstance(notation_obj, dict) or not isinstance(notation_obj.get("ambiguity"), str):
                raise ValueError(f"Malformed syntactic notation object at {loc}")
            interp_val = notation_obj.get("interpretations")
            if (
                not isinstance(interp_val, list)
                or not interp_val
                or not all(isinstance(s, str) and s.strip() for s in interp_val)
            ):
                raise ValueError(f"Malformed syntactic notation object at {loc}")
        elif spec.category in (
            "/ambiguity/phonological/generation",
            "/ambiguity/phonological/heterograph",
            "/ambiguity/phonological/pause",
            "/ambiguity/phonological/stress",
            "/ambiguity/phonological/intonation",
            "/ambiguity/semantic/lexical",
            "/context-dependency/omission-detection",
            "/context-dependency/omission-completion",
        ):
            if not isinstance(raw_item.get("notation"), str) or not str(raw_item["notation"]).strip():
                raise ValueError(f"Missing non-empty notation string at {loc}")
            if spec.category == "/ambiguity/phonological/heterograph" and (
                not isinstance(raw_item.get("problem"), str) or not str(raw_item["problem"]).strip()
            ):
                raise ValueError(f"Missing problem field at {loc}")
        elif spec.category == "/context-dependency/coreference-resolution":
            if (
                not isinstance(raw_item.get("problem"), str)
                or not str(raw_item["problem"]).strip()
                or not isinstance(raw_item.get("answer"), str)
                or not str(raw_item["answer"]).strip()
            ):
                raise ValueError(f"Missing problem/answer fields at {loc}")

    return (raw_content,), dict(raw_item)


def load_c3_instances(
    dataset_root: Path,
    *,
    language: LanguageSelection = "all",
    scope: EvaluationScope = "automatic",
    mini: bool = False,
    max_instances_per_subtask: int | None = None,
    categories_filter: tuple[str, ...] | None = None,
    selected_indices_by_subtask: Mapping[tuple[LanguageCode, str], Collection[int]] | None = None,
    enforce_expected_counts: bool = False,
) -> list[C3InstanceRecord]:
    if max_instances_per_subtask is not None and max_instances_per_subtask < 1:
        raise ValueError("max_instances_per_subtask must be >= 1 when provided")
    resolved_root = dataset_root.expanduser().resolve()
    specs = select_subtask_specs(
        language=language,
        scope=scope,
        categories_filter=categories_filter,
    )

    json_cache: dict[str, list[JsonValue]] = {}
    instances: list[C3InstanceRecord] = []
    for spec in specs:
        allowed_indices: set[int] | None = None
        if selected_indices_by_subtask is not None:
            subtask_indices = selected_indices_by_subtask.get((spec.language, spec.category))
            if not subtask_indices:
                continue
            allowed_indices = set(subtask_indices)

        if spec.source_json_relpath not in json_cache:
            json_path = resolve_safe_dataset_file(resolved_root, spec.source_json_relpath, must_exist=True)
            raw_list = read_json_file(json_path)
            if not isinstance(raw_list, list) or not raw_list:
                raise ValueError(f"Expected non-empty JSON array in {json_path}")
            json_cache[spec.source_json_relpath] = raw_list

        records = json_cache[spec.source_json_relpath]
        if enforce_expected_counts and len(records) != spec.expected_count:
            raise ValueError(
                f"Record count mismatch in {spec.source_json_relpath}: "
                f"expected {spec.expected_count}, got {len(records)}"
            )

        index_limit = min(len(records), C3_MINI_PER_SUBTASK) if mini else len(records)
        loaded_count = 0
        for index in range(index_limit):
            if allowed_indices is not None and index not in allowed_indices:
                continue
            if max_instances_per_subtask is not None and loaded_count >= max_instances_per_subtask:
                break
            turn_texts, reference_dict = _validate_and_normalize_source_item(spec, index, records[index])
            if spec.is_multiturn:
                audio_relpaths = tuple(
                    f"{spec.speech_dir_relpath}/{index}/{turn_idx}.mp3" for turn_idx in range(len(turn_texts))
                )
            else:
                audio_relpaths = (f"{spec.speech_dir_relpath}/{index}.mp3",)

            for audio_rel in audio_relpaths:
                resolve_safe_dataset_file(resolved_root, audio_rel, must_exist=True)

            data_id = f"{spec.category}/{index}"
            instance_key = validate_safe_task_key(f"{spec.language}{data_id}")
            instances.append(
                C3InstanceRecord(
                    key=instance_key,
                    language=spec.language,
                    category=spec.category,
                    data_id=data_id,
                    phenomenon=spec.phenomenon,
                    instance_index=index,
                    audio_relpaths=audio_relpaths,
                    user_turn_texts=turn_texts,
                    reference=reference_dict,
                    judge_template_key=spec.judge_template_key,
                    is_multiturn=spec.is_multiturn,
                    requires_manual_audio_judgment=spec.requires_manual_audio_judgment,
                )
            )
            loaded_count += 1
    return instances


def verify_c3_dataset_against_inventory(
    dataset_root: Path,
    *,
    instances: list[C3InstanceRecord] | None = None,
    verify_audio_headers: bool = True,
    inventory: C3PinnedInventory | None = None,
    audio_sha_cache: dict[str, str] | None = None,
) -> C3DatasetIdentity:
    """Verify selected C3 JSON and audio files against cached ``SHA256SUMS`` and 24 kHz mono audio headers."""
    resolved_root = dataset_root.expanduser().resolve()
    pinned: C3PinnedInventory | None = inventory
    manifest_present = inventory is not None
    manifest_matches_pinned = inventory is not None and inventory.manifest_sha256 == C3_PINNED_SHA256SUMS_DIGEST

    if pinned is None:
        manifest_candidate = resolve_safe_dataset_file(resolved_root, C3_SHA256SUMS_FILENAME, must_exist=False)
        if manifest_candidate.is_file():
            manifest_present = True
            observed_manifest_sha = compute_file_sha256(manifest_candidate)
            if observed_manifest_sha == C3_PINNED_SHA256SUMS_DIGEST:
                pinned = parse_c3_sha256sums_manifest(manifest_candidate, verify_pinned_digest=True)
                manifest_matches_pinned = True

    if instances is None:
        if pinned is None:
            if manifest_present:
                raise ValueError(
                    f"C3 SHA256SUMS at {resolved_root / C3_SHA256SUMS_FILENAME} does not match pinned digest "
                    f"{C3_PINNED_SHA256SUMS_DIGEST}"
                )
            raise FileNotFoundError(
                f"Cannot verify full C3 inventory without {resolved_root / C3_SHA256SUMS_FILENAME}; "
                "run `vllm bench c3 --omni prepare` or pass selected `instances`"
            )
        json_paths_to_check = set(pinned.json_sha256.keys())
        audio_paths_to_check = set(pinned.audio_sha256.keys())
    else:
        selected_categories = {(inst.language, inst.category) for inst in instances}
        json_paths_to_check = {
            spec.source_json_relpath
            for spec in C3_SUBTASK_SPECS
            if (spec.language, spec.category) in selected_categories
        }
        audio_paths_to_check = {audio_rel for inst in instances for audio_rel in inst.audio_relpaths}

    json_match = pinned is not None
    for json_rel in sorted(json_paths_to_check):
        json_file = resolve_safe_dataset_file(resolved_root, json_rel, must_exist=True)
        digest = compute_file_sha256(json_file)
        if pinned is None or pinned.json_sha256.get(json_rel) != digest:
            json_match = False

    verified_audio = 0
    sha_by_rel: dict[str, str] = {}
    for audio_rel in sorted(audio_paths_to_check):
        audio_file = resolve_safe_dataset_file(resolved_root, audio_rel, must_exist=True)
        if audio_sha_cache is not None and audio_rel in audio_sha_cache:
            digest = audio_sha_cache[audio_rel]
        else:
            digest = compute_file_sha256(audio_file)
            if audio_sha_cache is not None:
                audio_sha_cache[audio_rel] = digest
        sha_by_rel[audio_rel] = digest

        if verify_audio_headers:
            info = soundfile.info(str(audio_file))
            if (
                info.frames <= 0
                or info.samplerate != C3_EXPECTED_SAMPLE_RATE_HZ
                or info.channels != C3_EXPECTED_CHANNELS
            ):
                raise ValueError(
                    f"C3 audio clip {audio_file} must be non-empty {C3_EXPECTED_SAMPLE_RATE_HZ} Hz "
                    f"{C3_EXPECTED_CHANNELS}-channel audio (got frames={info.frames}, "
                    f"samplerate={info.samplerate}, channels={info.channels})"
                )

        if pinned is not None and pinned.audio_sha256.get(audio_rel) == digest:
            verified_audio += 1

    return C3DatasetIdentity(
        dataset_root=resolved_root,
        manifest_present=manifest_present,
        manifest_matches_pinned=manifest_matches_pinned,
        json_digests_match_pinned=json_match,
        verified_audio_count=verified_audio,
        expected_audio_count=len(audio_paths_to_check),
        audio_sha256_by_relpath=sha_by_rel,
    )


def _resolve_hf_cache_snapshot(path: Path) -> Path:
    snapshots = path / "snapshots"
    if snapshots.is_symlink() or not snapshots.is_dir():
        return path
    pinned_snap = snapshots / C3_DATASET_REVISION
    if not pinned_snap.is_symlink() and pinned_snap.is_dir():
        return pinned_snap
    ref = path / "refs" / "main"
    if not ref.is_symlink() and ref.is_file():
        try:
            revision = ref.read_text(encoding="utf-8").strip()
        except OSError:
            revision = ""
        if _HF_REVISION_TOKEN_RE.fullmatch(revision):
            candidate_snap = snapshots / revision
            if not candidate_snap.is_symlink() and candidate_snap.is_dir():
                return candidate_snap
    revisions = [p for p in snapshots.iterdir() if not p.is_symlink() and p.is_dir()]
    if revisions:
        return max(revisions, key=lambda p: p.stat().st_mtime)
    return path


def download_c3_dataset(
    output_dir: Path | None = None,
    *,
    dataset_id: str = C3_DATASET_ID,
    revision: str = C3_DATASET_REVISION,
    language: LanguageSelection = "all",
    strict_checksums: bool = True,
) -> Path:
    """Download ``ChengqianMa/C3`` (including ``SHA256SUMS``) via ``hf_api().snapshot_download``."""
    from vllm_omni.transformers_utils.repo_utils import hf_api

    allow_patterns: list[str] = [C3_SHA256SUMS_FILENAME, "README.md", "LICENSE*"]
    if language in ("all", "english"):
        allow_patterns.append("english/**")
    if language in ("all", "chinese"):
        allow_patterns.append("chinese/**")

    local_dir_str: str | None = None
    if output_dir is not None:
        expanded_out = output_dir.expanduser()
        if expanded_out.is_symlink():
            raise ValueError(f"C3 dataset output_dir must not be a symlink: {output_dir}")
        local_dir_str = str(expanded_out.resolve())
    snapshot_path = Path(
        hf_api().snapshot_download(
            repo_id=dataset_id,
            repo_type="dataset",
            revision=revision,
            local_dir=local_dir_str,
            allow_patterns=allow_patterns,
        )
    )
    instances = load_c3_instances(
        snapshot_path,
        language=language,
        scope="full",
        enforce_expected_counts=strict_checksums,
    )
    identity = verify_c3_dataset_against_inventory(snapshot_path, instances=instances, verify_audio_headers=True)
    if strict_checksums and not identity.matches_pinned_revision:
        raise ValueError(
            f"Downloaded C3 dataset at {snapshot_path} failed pinned SHA256SUMS verification "
            f"(manifest_matches_pinned={identity.manifest_matches_pinned}, "
            f"json_digests_match_pinned={identity.json_digests_match_pinned}, "
            f"verified_audio={identity.verified_audio_count}/{identity.expected_audio_count})"
        )
    return snapshot_path


def resolve_c3_dataset_root(
    dataset_path: str | Path | None,
    *,
    language: LanguageSelection = "all",
    strict_checksums: bool = True,
) -> Path:
    """Resolve ``--dataset-path`` from a local C3 directory, HF hub cache dir, or ``org/repo[@revision]``."""
    raw = str(dataset_path).strip() if dataset_path is not None else ""
    if not raw:
        raw = C3_DATASET_ID

    candidate = Path(raw).expanduser()
    if candidate.exists():
        if candidate.is_symlink():
            raise ValueError(f"C3 dataset path must not be a symlink: {candidate}")
        resolved_local = _resolve_hf_cache_snapshot(candidate.resolve())
        if not resolved_local.is_dir():
            raise ValueError(f"C3 dataset path must be a directory: {candidate}")
        return resolved_local

    # Treat explicit filesystem paths that do not exist as missing local paths instead of Hub IDs:
    if os.path.isabs(raw) or raw.startswith((".", "~")) or "\\" in raw:
        raise FileNotFoundError(f"C3 local dataset directory does not exist: {raw}")

    repo_id = raw
    revision = C3_DATASET_REVISION
    if "@" in raw:
        repo_id, revision = raw.split("@", 1)
        repo_id = repo_id.strip()
        revision = revision.strip()
        if not revision:
            raise ValueError(f"Empty dataset revision in --dataset-path {raw!r}")
    if not _HF_REPO_RE.fullmatch(repo_id):
        raise FileNotFoundError(
            f"C3 dataset path {raw!r} is neither an existing local directory nor a valid Hugging Face dataset ID"
        )
    return download_c3_dataset(
        output_dir=None,
        dataset_id=repo_id,
        revision=revision,
        language=language,
        strict_checksums=strict_checksums,
    )
