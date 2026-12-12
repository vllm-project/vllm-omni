# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Portions derived from https://github.com/step-out/C3
# (Copyright (c) 2025-2026 C3 Benchmark Authors, MIT License; see benchmarks/c3/LICENSE).
"""Dataset loader, downloader, and SHA-256 validator for the C3 bilingual spoken dialogue benchmark."""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Literal
from uuid import uuid4

import soundfile
from pydantic import JsonValue

C3_DATASET_ID = "ChengqianMa/C3"
C3_DATASET_REVISION = "451b53144ab4276a6a020609c16e324bf91e8410"
C3_EXPECTED_SAMPLE_RATE_HZ = 24000
C3_EXPECTED_CHANNELS = 1
C3_MINI_PER_SUBTASK = 2
C3_INVENTORY_FILE = Path(__file__).resolve().parent / "audio_inventory.json"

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


@dataclass(frozen=True, kw_only=True)
class C3AudioInventoryEntry:
    relative_path: str
    bytes_size: int
    sha256: str


@dataclass(frozen=True, kw_only=True)
class C3PinnedInventory:
    dataset_id: str
    dataset_revision: str
    json_sha256: dict[str, str]
    audio_inventory_sha256: str
    audio_files: dict[str, C3AudioInventoryEntry]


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
    json_digests_match_pinned: bool
    verified_audio_count: int
    expected_audio_count: int

    @property
    def matches_pinned_revision(self) -> bool:
        return self.json_digests_match_pinned and self.verified_audio_count == self.expected_audio_count


def compute_file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json_file(path: Path) -> JsonValue:
    with path.open("r", encoding="utf-8") as handle:
        loaded: JsonValue = json.load(handle)
    return loaded


def resolve_safe_output_path(output_root: Path, relative_posix_path: str) -> Path:
    """Resolve a descendant path inside `output_root`, rejecting traversal and symlinks in every component."""
    if not relative_posix_path or relative_posix_path.startswith(("/", "\\")) or "\\" in relative_posix_path:
        raise ValueError(f"Invalid relative output path: {relative_posix_path!r}")
    pure = PurePosixPath(relative_posix_path)
    if any(part in ("", ".", "..") for part in pure.parts):
        raise ValueError(f"Path traversal segment rejected in output path: {relative_posix_path!r}")
    expanded_root = output_root.expanduser()
    if expanded_root.is_symlink():
        raise ValueError(f"Output directory itself must not be a symlink: {output_root}")
    resolved_root = expanded_root.resolve()
    cursor = resolved_root
    for part in pure.parts:
        cursor = cursor / part
        if cursor.is_symlink():
            raise ValueError(f"Symlink component rejected inside output directory: {relative_posix_path!r}")
    resolved_target = resolved_root.joinpath(*pure.parts).resolve()
    if not resolved_target.is_relative_to(resolved_root):
        raise ValueError(f"Output path escapes output_dir: {relative_posix_path!r}")
    return resolved_target


def _open_nofollow_subdir_chain(output_root: Path, dir_parts: tuple[str, ...]) -> int:
    """Open `output_root` and walk/mkdir `dir_parts` using `O_DIRECTORY | O_NOFOLLOW` descriptor-relative syscalls."""
    expanded_root = output_root.expanduser()
    if expanded_root.is_symlink():
        raise ValueError(f"Output directory itself must not be a symlink: {output_root}")
    expanded_root.mkdir(parents=True, exist_ok=True)
    dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        current_fd = os.open(str(expanded_root), dir_flags)
    except OSError as exc:
        raise ValueError(f"Cannot safely open output root {output_root}: {exc}") from exc

    try:
        for part in dir_parts:
            try:
                os.mkdir(part, 0o755, dir_fd=current_fd)
            except FileExistsError:
                pass
            try:
                next_fd = os.open(part, dir_flags, dir_fd=current_fd)
            except OSError as exc:
                raise ValueError(
                    f"Symlink or non-directory component rejected inside output tree at {part!r}: {exc}"
                ) from exc
            os.close(current_fd)
            current_fd = next_fd
        return current_fd
    except BaseException:
        os.close(current_fd)
        raise


def write_bytes_atomic(output_root: Path, relative_posix_path: str, data: bytes) -> Path:
    """Atomically write `data` inside `output_root` using descriptor-anchored `O_NOFOLLOW` traversal & replacement."""
    target = resolve_safe_output_path(output_root, relative_posix_path)
    pure = PurePosixPath(relative_posix_path)
    parent_fd = _open_nofollow_subdir_chain(output_root, pure.parts[:-1])
    leaf_name = pure.parts[-1]
    temp_name = f".{leaf_name}.{os.getpid()}.{uuid4().hex}.tmp"
    file_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    try:
        # Reject replacing an existing symlink leaf (os.replace overwrites symlink leaves without following,
        # so check lstat via follow_symlinks=False on parent_fd explicitly!).
        try:
            st = os.stat(leaf_name, dir_fd=parent_fd, follow_symlinks=False)
            import stat as stat_mod

            if stat_mod.S_ISLNK(st.st_mode):
                raise ValueError(f"Symlink component rejected inside output directory: {relative_posix_path!r}")
        except FileNotFoundError:
            pass

        tmp_fd = os.open(temp_name, file_flags, 0o644, dir_fd=parent_fd)
        try:
            view = memoryview(data)
            written = 0
            while written < len(view):
                written += os.write(tmp_fd, view[written:])
        finally:
            os.close(tmp_fd)
        os.replace(temp_name, leaf_name, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
    finally:
        try:
            os.unlink(temp_name, dir_fd=parent_fd)
        except OSError:
            pass
        os.close(parent_fd)
    return target


def write_text_atomic(output_root: Path, relative_posix_path: str, content: str) -> Path:
    return write_bytes_atomic(output_root, relative_posix_path, content.encode("utf-8"))


def write_json_safe(output_root: Path, relative_posix_path: str, payload: JsonValue) -> Path:
    encoded = (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    return write_bytes_atomic(output_root, relative_posix_path, encoded)


def write_json_atomic(path: Path, payload: JsonValue) -> None:
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError(f"Refusing to write JSON through symlink path: {path}")
    write_json_safe(path.parent, path.name, payload)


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
    candidate = resolved_root.joinpath(*pure.parts)
    # Reject symlinks anywhere along the relative path inside dataset_root.
    cursor = resolved_root
    for part in pure.parts:
        cursor = cursor / part
        if cursor.is_symlink():
            raise ValueError(f"Symlink path rejected inside dataset root: {relative_posix_path!r}")
    resolved_candidate = candidate.resolve()
    if not resolved_candidate.is_relative_to(resolved_root):
        raise ValueError(f"Path escapes dataset root: {relative_posix_path!r}")
    if must_exist and not resolved_candidate.is_file():
        raise FileNotFoundError(f"Dataset file not found: {resolved_candidate}")
    return resolved_candidate


def load_pinned_c3_inventory(inventory_path: Path | None = None) -> C3PinnedInventory:
    target = inventory_path if inventory_path is not None else C3_INVENTORY_FILE
    raw = read_json_file(target)
    if not isinstance(raw, dict):
        raise ValueError(f"Malformed C3 inventory in {target}")
    dataset_id = raw.get("dataset_id")
    dataset_revision = raw.get("dataset_revision")
    raw_json_sha = raw.get("json_sha256")
    raw_audio_count = raw.get("audio_count")
    raw_audio_sha = raw.get("audio_inventory_sha256")
    raw_audio_files = raw.get("audio_files")
    if (
        not isinstance(dataset_id, str)
        or not isinstance(dataset_revision, str)
        or not isinstance(raw_json_sha, dict)
        or type(raw_audio_count) is not int
        or raw_audio_count <= 0
        or not isinstance(raw_audio_sha, str)
        or len(raw_audio_sha) != 64
        or not isinstance(raw_audio_files, dict)
    ):
        raise ValueError(f"Incomplete C3 inventory metadata in {target}")

    json_sha256: dict[str, str] = {}
    for rel, digest in raw_json_sha.items():
        if not isinstance(rel, str) or not isinstance(digest, str) or len(digest) != 64:
            raise ValueError(f"Invalid json_sha256 entry for {rel!r}")
        json_sha256[rel] = digest

    audio_files: dict[str, C3AudioInventoryEntry] = {}
    canonical_audio_manifest: dict[str, dict[str, int | str]] = {}
    for rel, meta in raw_audio_files.items():
        if not isinstance(rel, str) or not isinstance(meta, dict):
            raise ValueError(f"Invalid audio_files entry for {rel!r}")
        size_val = meta.get("bytes")
        sha_val = meta.get("sha256")
        if type(size_val) is not int or size_val <= 0 or not isinstance(sha_val, str) or len(sha_val) != 64:
            raise ValueError(f"Invalid audio metadata for {rel!r}")
        audio_files[rel] = C3AudioInventoryEntry(relative_path=rel, bytes_size=size_val, sha256=sha_val)
        canonical_audio_manifest[rel] = {"bytes": size_val, "sha256": sha_val}

    if len(audio_files) != raw_audio_count:
        raise ValueError(
            f"C3 inventory audio_count mismatch in {target}: declared {raw_audio_count}, got {len(audio_files)} entries"
        )
    recomputed_audio_sha = hashlib.sha256(
        json.dumps(canonical_audio_manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if recomputed_audio_sha != raw_audio_sha:
        raise ValueError(
            f"C3 inventory audio_inventory_sha256 mismatch in {target}: "
            f"recomputed {recomputed_audio_sha} != declared {raw_audio_sha}"
        )

    return C3PinnedInventory(
        dataset_id=dataset_id,
        dataset_revision=dataset_revision,
        json_sha256=json_sha256,
        audio_inventory_sha256=raw_audio_sha,
        audio_files=audio_files,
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

    # Single-turn English or Chinese ambiguity / English context-dependency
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

    per_subtask_cap: int | None = C3_MINI_PER_SUBTASK if mini else None
    if max_instances_per_subtask is not None:
        per_subtask_cap = (
            min(per_subtask_cap, max_instances_per_subtask)
            if per_subtask_cap is not None
            else max_instances_per_subtask
        )

    json_cache: dict[str, list[JsonValue]] = {}
    instances: list[C3InstanceRecord] = []
    for spec in specs:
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

        limit = min(len(records), per_subtask_cap) if per_subtask_cap is not None else len(records)
        for index in range(limit):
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
    return instances


def verify_c3_dataset_against_inventory(
    dataset_root: Path,
    *,
    instances: list[C3InstanceRecord] | None = None,
    verify_audio_headers: bool = True,
    inventory: C3PinnedInventory | None = None,
) -> C3DatasetIdentity:
    resolved_root = dataset_root.expanduser().resolve()
    pinned = inventory if inventory is not None else load_pinned_c3_inventory()

    if instances is None:
        json_paths_to_check = set(pinned.json_sha256.keys())
        audio_paths_to_check = set(pinned.audio_files.keys())
    else:
        selected_categories = {(inst.language, inst.category) for inst in instances}
        json_paths_to_check = {
            spec.source_json_relpath
            for spec in C3_SUBTASK_SPECS
            if (spec.language, spec.category) in selected_categories
        }
        audio_paths_to_check = {rel for inst in instances for rel in inst.audio_relpaths}

    json_all_match = bool(json_paths_to_check)
    for json_rel in sorted(json_paths_to_check):
        json_file = resolve_safe_dataset_file(resolved_root, json_rel, must_exist=True)
        expected_json_sha = pinned.json_sha256.get(json_rel)
        if expected_json_sha is None or compute_file_sha256(json_file) != expected_json_sha:
            json_all_match = False

    verified_audio = 0
    for audio_rel in sorted(audio_paths_to_check):
        audio_file = resolve_safe_dataset_file(resolved_root, audio_rel, must_exist=True)
        if verify_audio_headers:
            header = soundfile.info(str(audio_file))
            if (
                header.frames <= 0
                or header.samplerate != C3_EXPECTED_SAMPLE_RATE_HZ
                or header.channels != C3_EXPECTED_CHANNELS
            ):
                raise ValueError(
                    f"Audio {audio_file} must be non-empty {C3_EXPECTED_SAMPLE_RATE_HZ} Hz "
                    f"{C3_EXPECTED_CHANNELS}-channel (got frames={header.frames}, "
                    f"{header.samplerate} Hz x {header.channels} ch)"
                )
        pinned_entry = pinned.audio_files.get(audio_rel)
        if (
            pinned_entry is not None
            and audio_file.stat().st_size == pinned_entry.bytes_size
            and compute_file_sha256(audio_file) == pinned_entry.sha256
        ):
            verified_audio += 1

    return C3DatasetIdentity(
        dataset_root=resolved_root,
        json_digests_match_pinned=json_all_match,
        verified_audio_count=verified_audio,
        expected_audio_count=len(audio_paths_to_check),
    )


def validate_c3_dataset(
    dataset_root: Path,
    *,
    language: LanguageSelection = "all",
    scope: EvaluationScope = "full",
    mini: bool = False,
    strict_checksums: bool = True,
    verify_audio_headers: bool = True,
) -> C3DatasetIdentity:
    instances = load_c3_instances(
        dataset_root,
        language=language,
        scope=scope,
        mini=mini,
        enforce_expected_counts=(not mini and scope in ("automatic", "single_turn", "full")),
    )
    identity = verify_c3_dataset_against_inventory(
        dataset_root,
        instances=instances,
        verify_audio_headers=verify_audio_headers,
    )
    if strict_checksums and not identity.matches_pinned_revision:
        raise ValueError(
            f"C3 dataset at {dataset_root} does not match pinned revision {C3_DATASET_REVISION}: "
            f"json_match={identity.json_digests_match_pinned}, "
            f"verified_audio={identity.verified_audio_count}/{identity.expected_audio_count}"
        )
    return identity


def download_c3_dataset(
    dataset_root: Path,
    *,
    language: LanguageSelection = "all",
    scope: EvaluationScope = "automatic",
    mini: bool = False,
    hf_token_env: str | None = None,
) -> C3DatasetIdentity:
    from huggingface_hub import snapshot_download

    resolved_root = dataset_root.expanduser().resolve()
    resolved_root.mkdir(parents=True, exist_ok=True)
    specs = select_subtask_specs(language=language, scope=scope)

    allow_patterns: list[str] = ["README.md"]
    seen_patterns: set[str] = {"README.md"}
    for spec in specs:
        if spec.source_json_relpath not in seen_patterns:
            allow_patterns.append(spec.source_json_relpath)
            seen_patterns.add(spec.source_json_relpath)
        if mini:
            for idx in range(min(C3_MINI_PER_SUBTASK, spec.expected_count)):
                pattern = (
                    f"{spec.speech_dir_relpath}/{idx}/*.mp3"
                    if spec.is_multiturn
                    else f"{spec.speech_dir_relpath}/{idx}.mp3"
                )
                if pattern not in seen_patterns:
                    allow_patterns.append(pattern)
                    seen_patterns.add(pattern)
        else:
            pattern = f"{spec.speech_dir_relpath}/**" if spec.is_multiturn else f"{spec.speech_dir_relpath}/*.mp3"
            if pattern not in seen_patterns:
                allow_patterns.append(pattern)
                seen_patterns.add(pattern)

    token_value: str | None = None
    if hf_token_env is not None:
        env_name = hf_token_env.strip()
        if not env_name:
            raise ValueError("hf_token_env must be non-empty when provided")
        token_value = os.environ.get(env_name)
        if not token_value:
            raise ValueError(f"Environment variable {env_name!r} is not set or empty")

    snapshot_download(
        repo_id=C3_DATASET_ID,
        repo_type="dataset",
        revision=C3_DATASET_REVISION,
        local_dir=str(resolved_root),
        allow_patterns=allow_patterns,
        token=token_value,
    )
    return validate_c3_dataset(
        resolved_root,
        language=language,
        scope=scope,
        mini=mini,
        strict_checksums=True,
        verify_audio_headers=True,
    )
