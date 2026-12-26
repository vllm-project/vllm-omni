#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Render and optionally upload Buildkite pipeline YAML with diff-aware logic.

Bootstrap mode (``bootstrap-upload-steps.yml``):
  - Hook uploads the entry YAML (``pipeline.yml`` / ``pipeline-npu.yml``) with one step that runs
    ``upload_pipeline.py --upload <platform>/bootstrap-upload-steps.yml``.
  - Injects ``if`` by step ``key`` from skip-ci and uploads child steps (image build, L2–L5 upload).
  - Detect docs-only, pytest skip-mark-only, or combined skip-ci from git diff.
  - When only CI level YAML changes, enable **L2/L3** upload steps for affected levels only.

Test pipeline mode (e.g. test-merge.yml, test-nightly.yml, test-weekly.yml):
  - Drop steps whose ``source_file_dependencies`` do not match changed files
    (string/list keys from ci_source_file_dependencies.yml, or inline path
    prefixes). Filtering applies on **PR label** uploads and on post-merge
    release-line L3 uploads (``main`` or a ``release/vX.Y.Z`` branch). Scheduled
    release-line uploads that pass ``--all`` (NIGHTLY/WEEKLY) or ``--e2e``
    keep every selected job and still strip
    the field. A diff limited to the pipeline YAML being uploaded or to paths
    under ``source_filter_fallback`` keeps every job, even if a job lists a
    shared path. For mixed diffs, narrow coverage only when a non-fallback file
    matches a job-key prefix; unrelated files must not reduce fallback coverage.
    List used shared helpers in job dependencies so mixed diffs retain their consumers.
  - Expand uploader-only ``mirror_hardwares`` into ``agents`` (+ optional ``image``
    for NPU) + ``plugins`` + ``retry`` (see ci_mirror_hardwares.yml).
  - ``automatic_shard: true`` is uploader-only. Before planning, the uploader
    tries to build a per-step profile from recent passed ``timings/jobs``
    artifacts (or ``VLLM_OMNI_SHARD_TIMINGS``). Ready excludes ``main`` and uses
    pull-request builds; merge stays on ``main``. That profile packs measured
    files into bins that fit ``timeout_in_minutes``. Each bin is uploaded as a
    file list and the shard runs only that list. With no profile the step stays
    one job and still records ``timings/jobs/*.json``.
  - Omit ``mirror_hardwares`` to compose ``{chip}_{n}`` from pytest ``-m`` SKU
    markers plus ``cards_n`` (max of several positives; ``not cards_1`` with no
    positive ``cards_*`` uses that chip's highest existing preset). An explicit
    preset string (``h100_2``) is used as-is (marks are ignored). Names that
    are not keys in ``ci_mirror_hardwares.yml`` fail the upload.

    Inferred chip: unset ``MIRROR_HW`` matches ``H100`` or ``L4`` in ``-m``
    (both → H100); no match skips the step. ``MIRROR_HW=b200`` matches
    ``B200`` in ``-m`` (otherwise skipped). ``-m`` is not rewritten.
    ``MIRROR_HW`` must be empty or ``b200``; unknown values fail the upload.
    A CUDA preset string such as ``h100_4`` is omitted when ``MIRROR_HW=b200``.

Usage:
  python3 upload_pipeline.py [--upload] [--all | --e2e] <pipeline.yml>

Requires PyYAML (``pip install pyyaml``); installs it automatically when missing.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import subprocess
import sys
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path
from time import sleep
from typing import Any, Literal
from urllib.error import HTTPError
from urllib.request import Request, urlopen

try:
    import yaml
except ModuleNotFoundError:
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "pyyaml"],
        check=True,
    )
    import yaml

from ci_conditions import (
    BOOTSTRAP_DISABLED_IF,
    BOOTSTRAP_ENABLED_IF,
    BOOTSTRAP_IMAGE_BUILD_KEYS,
    BOOTSTRAP_STEPS_FILENAME,
    BOOTSTRAP_UPLOAD_IF_KEYS,
    CI_MIRROR_HARDWARES_PATH,
    CI_SOURCE_FILE_DEPENDENCIES_PATH,
    CUDA_HF_TOKEN_EXPORT,
    E2E_GROUP_MARKER,
    MERGE_UPLOAD_IF,
    NIGHTLY_MAIN_IF,
    READY_LABEL_IF,
    READY_UPLOAD_IF,
    ROOT,
    SOURCE_FILTER_FALLBACK_KEY,
    WEEKLY_E2E_IF,
    WEEKLY_MAIN_IF,
)
from skip_ci import resolve_ci_context_from_git

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers.mark import (  # noqa: E402
    get_skus_for_platform,
    get_supported_card_counts,
)

# --- Constants ---

LOG = "upload_pipeline"
CUDA_RUNTIME_SETUP = ". .buildkite/cuda/scripts/setup_cuda_compat.sh"
CUDA_RUNTIME_CHECK = "python3 .buildkite/cuda/scripts/check_vllm_runtime.py"

# --- Logging ---


def _log(message: str) -> None:
    print(f"{LOG}: {message}", file=sys.stderr)


# --- Bootstrap pipeline (bootstrap-upload-steps.yml) ---


def _get_bootstrap_platform(path: Path) -> str:
    parts = path.as_posix().split("/")
    return "npu" if "npu" in parts else "cuda"


def _load_bootstrap_steps(path: Path) -> str:
    if path.name != BOOTSTRAP_STEPS_FILENAME:
        raise ValueError(f"expected {BOOTSTRAP_STEPS_FILENAME}, got {path.name}")
    return path.read_text(encoding="utf-8")


def _format_bootstrap_if(expr: str) -> str:
    """Return a Buildkite ``if`` string. Buildkite rejects YAML bool ``if`` values."""
    if expr in ("true", "false"):
        return expr
    return f"({expr})"


def _compute_bootstrap_if_exprs(*, decision, platform: str) -> dict[str, str]:
    if platform == "npu":
        ready_upload = READY_LABEL_IF
        merge_upload = BOOTSTRAP_DISABLED_IF
        weekly_main_if = BOOTSTRAP_DISABLED_IF
    else:
        ready_upload = READY_UPLOAD_IF
        merge_upload = MERGE_UPLOAD_IF
        weekly_main_if = WEEKLY_MAIN_IF

    if decision.skip_all:
        # Docs / skip-mark only: no PR-label escape hatch. Main scheduled
        # NIGHTLY=1 still runs L4; WEEKLY=1 / NON_CRITICAL=1 still run L5.
        # main+WEEKLY=1 also uploads L2/L3 (those steps then pass --e2e).
        image_expr = f"({NIGHTLY_MAIN_IF}) || ({WEEKLY_MAIN_IF})" if platform == "cuda" else NIGHTLY_MAIN_IF
        ready_expr = WEEKLY_E2E_IF if platform == "cuda" else BOOTSTRAP_DISABLED_IF
        merge_expr = WEEKLY_E2E_IF if platform == "cuda" else BOOTSTRAP_DISABLED_IF
        nightly_expr = NIGHTLY_MAIN_IF
        weekly_expr = WEEKLY_MAIN_IF if platform == "cuda" else BOOTSTRAP_DISABLED_IF
    elif decision.skip_l2_l3:
        l2_enabled = decision.is_run("npu", "l2") if platform == "npu" else decision.is_run("cuda", "l2")
        l3_enabled = platform == "cuda" and decision.is_run("cuda", "l3")

        ready_expr = ready_upload if l2_enabled else BOOTSTRAP_DISABLED_IF
        merge_expr = merge_upload if l3_enabled else BOOTSTRAP_DISABLED_IF
        nightly_expr = NIGHTLY_MAIN_IF
        weekly_expr = weekly_main_if if platform == "cuda" else BOOTSTRAP_DISABLED_IF

        image_parts = [f"({NIGHTLY_MAIN_IF})"]
        if platform == "cuda":
            image_parts.append(f"({weekly_main_if})")
        if l2_enabled:
            image_parts.insert(0, f"({ready_upload})")
        if l3_enabled:
            image_parts.insert(1 if l2_enabled else 0, f"({merge_upload})")
        image_expr = " || ".join(image_parts)
    else:
        image_expr = BOOTSTRAP_ENABLED_IF
        ready_expr = ready_upload
        merge_expr = merge_upload if platform == "cuda" else BOOTSTRAP_DISABLED_IF
        nightly_expr = NIGHTLY_MAIN_IF
        weekly_expr = weekly_main_if if platform == "cuda" else BOOTSTRAP_DISABLED_IF

    return {
        "image": _format_bootstrap_if(image_expr),
        "ready": _format_bootstrap_if(ready_expr),
        "merge": _format_bootstrap_if(merge_expr),
        "nightly": _format_bootstrap_if(nightly_expr),
        "weekly": _format_bootstrap_if(weekly_expr),
    }


def _apply_bootstrap_if(steps: list[Any], if_exprs: dict[str, str]) -> list[Any]:
    """Inject ``if`` by step key; drop steps that are unconditionally disabled."""
    kept: list[Any] = []
    for step in steps:
        if not isinstance(step, dict):
            kept.append(step)
            continue
        nested = step.get("steps")
        if isinstance(nested, list):
            nested_kept = _apply_bootstrap_if(nested, if_exprs)
            if nested_kept:
                kept.append({**step, "steps": nested_kept})
            continue
        key = step.get("key")
        if key in BOOTSTRAP_IMAGE_BUILD_KEYS:
            step["if"] = if_exprs["image"]
        elif key in BOOTSTRAP_UPLOAD_IF_KEYS:
            step["if"] = if_exprs[BOOTSTRAP_UPLOAD_IF_KEYS[key]]
        if_expr = step.get("if")
        if if_expr == "false":
            _log(f"omit disabled bootstrap step {key!r}")
            continue
        if if_expr == "true":
            # Unconditional step: omit ``if`` (Buildkite requires string ``if``, not YAML bool).
            step.pop("if", None)
        kept.append(step)
    return kept


def _render_bootstrap_pipeline(
    steps_yaml: str,
    *,
    decision,
    path: Path,
) -> str:
    """Load bootstrap steps YAML and inject ``if`` expressions from skip-ci decision."""
    doc = yaml.safe_load(steps_yaml)
    if not isinstance(doc, dict):
        raise ValueError(f"invalid bootstrap steps YAML for {path}")
    steps = doc.get("steps")
    if not isinstance(steps, list):
        raise ValueError(f"bootstrap steps YAML must contain steps: list in {path}")

    platform = _get_bootstrap_platform(path)
    if_exprs = _compute_bootstrap_if_exprs(decision=decision, platform=platform)
    doc["steps"] = _apply_bootstrap_if(steps, if_exprs)
    return yaml.safe_dump(doc, sort_keys=False, width=4096)


# --- Test pipeline (test-ready.yml, test-merge.yml, test-nightly.yml) ---


@lru_cache(maxsize=1)
def _load_mirror_hardwares() -> dict[str, dict[str, Any]]:
    if not CI_MIRROR_HARDWARES_PATH.is_file():
        raise FileNotFoundError(f"missing CI mirror_hardwares registry: {CI_MIRROR_HARDWARES_PATH}")
    doc = yaml.safe_load(CI_MIRROR_HARDWARES_PATH.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise ValueError(f"invalid CI mirror_hardwares registry: {CI_MIRROR_HARDWARES_PATH}")
    presets = doc.get("mirror_hardwares")
    if not isinstance(presets, dict):
        raise ValueError(f"mirror_hardwares must be a mapping in {CI_MIRROR_HARDWARES_PATH}")
    return presets


@lru_cache(maxsize=1)
def _load_source_file_dependencies() -> dict[str, list[str]]:
    def flatten(value: Any, *, key: str) -> list[str]:
        """Flatten YAML-anchor nested lists into a de-duplicated prefix list."""
        if isinstance(value, str):
            if not value.strip():
                raise ValueError(f"empty path in source_file_dependencies[{key!r}]")
            return [value]
        if isinstance(value, list):
            flattened: list[str] = []
            seen: set[str] = set()
            for item in value:
                for path in flatten(item, key=key):
                    if path not in seen:
                        seen.add(path)
                        flattened.append(path)
            return flattened
        raise ValueError(
            f"source_file_dependencies[{key!r}] must be a list of path prefixes, got {type(value).__name__}",
        )

    if not CI_SOURCE_FILE_DEPENDENCIES_PATH.is_file():
        raise FileNotFoundError(
            f"missing CI source_file_dependencies registry: {CI_SOURCE_FILE_DEPENDENCIES_PATH}",
        )
    doc = yaml.safe_load(CI_SOURCE_FILE_DEPENDENCIES_PATH.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise ValueError(f"invalid CI source_file_dependencies registry: {CI_SOURCE_FILE_DEPENDENCIES_PATH}")
    presets = doc.get("source_file_dependencies")
    if not isinstance(presets, dict):
        raise ValueError(f"source_file_dependencies must be a mapping in {CI_SOURCE_FILE_DEPENDENCIES_PATH}")
    loaded: dict[str, list[str]] = {}
    for key, value in presets.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError(
                f"source_file_dependencies keys must be non-empty strings in {CI_SOURCE_FILE_DEPENDENCIES_PATH}",
            )
        loaded[key] = flatten(value, key=key)
    return loaded


_REGISTRY_KEY_RE = re.compile(r"^[a-z][a-z0-9_]*$")


def _parse_command_text(step: dict[str, Any]) -> str:
    """Parse step ``commands`` / ``command`` into a single string."""
    raw = step.get("commands", step.get("command"))
    if raw is None:
        return ""
    if isinstance(raw, str):
        return raw
    if isinstance(raw, list):
        return "\n".join(str(item) for item in raw if item is not None)
    return str(raw)


def _resolve_source_file_dependencies(step: dict[str, Any]) -> list[str] | None:
    """Expand a registry key (or list of keys / inline path prefixes)."""
    deps = step.get("source_file_dependencies")
    if deps is None:
        return None

    def dedupe(*groups: list[str]) -> list[str]:
        merged: list[str] = []
        seen: set[str] = set()
        for group in groups:
            for path in group:
                if path not in seen:
                    seen.add(path)
                    merged.append(path)
        return merged

    def lookup(key: str) -> list[str]:
        if key == SOURCE_FILTER_FALLBACK_KEY:
            raise ValueError(
                f"source_file_dependencies {key!r} bypasses filtering and cannot be attached to a step "
                f"({_get_step_label(step)!r})",
            )
        registry = _load_source_file_dependencies()
        paths = registry.get(key)
        if paths is None:
            known = ", ".join(sorted(registry))
            raise ValueError(
                f"unknown source_file_dependencies {key!r} in step {_get_step_label(step)!r}; known: {known}",
            )
        return list(paths)

    prefixes: list[str]
    if isinstance(deps, str):
        prefixes = lookup(deps) if _REGISTRY_KEY_RE.fullmatch(deps) else [deps]
    elif isinstance(deps, list):
        if not all(isinstance(item, str) for item in deps):
            raise ValueError(
                f"source_file_dependencies must be a string key or list of strings in step {_get_step_label(step)!r}",
            )
        keyish = [bool(_REGISTRY_KEY_RE.fullmatch(item)) for item in deps]
        if deps and all(keyish):
            prefixes = dedupe(*(lookup(key) for key in deps))
        elif any(keyish):
            raise ValueError(
                f"source_file_dependencies in step {_get_step_label(step)!r} mixes registry keys and path prefixes",
            )
        else:
            prefixes = list(deps)
    else:
        raise ValueError(
            f"source_file_dependencies must be a string key or list in step {_get_step_label(step)!r}",
        )
    return prefixes


@lru_cache(maxsize=1)
def _cuda_mirror_chips() -> tuple[str, ...]:
    """Lowercase CUDA SKUs that have at least one ``{chip}_{n}`` preset.

    Longer tokens first so ``h100`` is not matched as a prefix of ``h200``.
    """
    skus = get_skus_for_platform("cuda")
    known = _load_mirror_hardwares()
    chips = {
        sku.lower() for sku in skus if any(name == sku.lower() or name.startswith(f"{sku.lower()}_") for name in known)
    }
    return tuple(sorted(chips, key=lambda chip: (-len(chip), chip)))


def _parse_cards_marks(expr: str) -> tuple[set[int], bool]:
    """Parse registered ``cards_n`` / ``not cards_n`` from a pytest ``-m`` expr.

    Returns positive card counts and whether any ``not cards_*`` is present.
    """
    counts = get_supported_card_counts()
    alt = "|".join(str(n) for n in sorted(counts, key=lambda n: (-len(str(n)), -n))) if counts else "(?!)"
    positives: set[int] = set()
    has_not_cards = False
    for match in re.finditer(rf"\b(?:(not)\s+)?cards_({alt})\b", expr):
        if match.group(1):
            has_not_cards = True
        else:
            positives.add(int(match.group(2)))
    return positives, has_not_cards


def _parse_hardware_marks(expr: str) -> set[str]:
    """Parse lowercase positive CUDA SKUs that have a mirror preset.

    ``not H100`` is ignored. SKUs with no ``{chip}_*`` preset (e.g. H200) are dropped.
    """
    skus = sorted(get_skus_for_platform("cuda"), key=lambda s: (-len(s), s))
    if not skus:
        return set()
    alt = "|".join(re.escape(sku) for sku in skus)
    mirror = set(_cuda_mirror_chips())
    chips: set[str] = set()
    for match in re.finditer(rf"\b(?:(not)\s+)?({alt})\b", expr):
        if match.group(1):
            continue
        chip = match.group(2).lower()
        if chip in mirror:
            chips.add(chip)
    return chips


# CI policy: not pytest-mark registry.
_SUPPORTED_MIRROR_HW_SELECTORS = frozenset({"b200"})
# Unset MIRROR_HW: match H100 then L4 in -m (skip if neither).
_DEFAULT_INFER_CHIPS = ("h100", "l4")
_PYTEST_MARKER_ARG = re.compile(r"-m\s+(?:\"([^\"]*)\"|'([^']*)'|(\S+))")
_CARDS_CHIP_MAX: Literal["max"] = "max"


def _get_mirror_hw_selector() -> str:
    """Return lowercase ``MIRROR_HW``, or empty to keep string presets / marker chips.

    A set value must be ``b200`` (case-insensitive). Unknown values fail closed
    so a typo cannot silently drop the CUDA pipeline.
    """
    selector = os.environ.get("MIRROR_HW", "").strip().lower()
    if not selector:
        return ""
    if selector not in _SUPPORTED_MIRROR_HW_SELECTORS:
        allowed = " or ".join(repr(s) for s in sorted(_SUPPORTED_MIRROR_HW_SELECTORS))
        raise ValueError(f"unsupported MIRROR_HW={selector!r}; expected empty or {allowed}")
    return selector


def _parse_pytest_marks(step: dict[str, Any]) -> tuple[set[str], int | Literal["max"] | None]:
    """Parse pytest ``-m`` from step commands: CUDA SKU chips and cards count.

    *chips* are lowercase SKUs from positive markers (``not H100`` is ignored).
    *cards* is the max positive ``cards_n``, ``"max"`` when only ``not cards_*``
    is present, or ``None``.
    """
    text = _parse_command_text(step)

    chips: set[str] = set()
    positives: set[int] = set()
    has_not_cards = False
    for match in _PYTEST_MARKER_ARG.finditer(text):
        expr = match.group(1) or match.group(2) or match.group(3) or ""
        chips |= _parse_hardware_marks(expr)
        card_counts, not_cards = _parse_cards_marks(expr)
        positives.update(card_counts)
        has_not_cards = has_not_cards or not_cards

    if positives:
        cards: int | Literal["max"] | None = max(positives)
    elif has_not_cards:
        cards = _CARDS_CHIP_MAX
    else:
        cards = None
    return chips, cards


def _compose_mirror_hardware_name(
    chips: set[str],
    cards: int | Literal["max"] | None,
    *,
    step_label: str,
) -> str | None:
    """Assemble ``{chip}_{n}`` from pytest ``-m`` chips/cards, or None to skip.

    Unset ``MIRROR_HW``: ``H100`` if in ``-m``, else ``L4``, else skip.
    Set ``MIRROR_HW``: that chip if in ``-m``, else skip.
    ``cards`` is a registered ``cards_n``, ``"max"`` for that chip's highest
    existing preset, or None (error after a chip matched — no ``cards_*``).
    """
    selector = _get_mirror_hw_selector()
    if selector:
        chip = selector if selector in chips else None
        skip_reason = f"MIRROR_HW={selector!r} not in -m SKUs {sorted(chips)}"
    else:
        chip = next((c for c in _DEFAULT_INFER_CHIPS if c in chips), None)
        skip_reason = f"no H100 or L4 in -m SKUs {sorted(chips)}"
    if chip is None:
        _log(f"skip {step_label}: {skip_reason}")
        return None
    if cards is None:
        raise ValueError(
            f"step {step_label!r} has a pytest -m SKU marker but no cards_* "
            f"(or not cards_*); add cards_n or set mirror_hardwares to force a preset",
        )

    count_source = "not cards_*" if cards == _CARDS_CHIP_MAX else f"cards_{cards}"
    count = None if cards == _CARDS_CHIP_MAX else cards
    registered = get_supported_card_counts()
    if count is not None and count not in registered:
        supported = ", ".join(f"cards_{n}" for n in sorted(registered)) or "(none)"
        raise ValueError(
            f"{count_source} in step {step_label!r} is not a registered cards_* mark; supported: {supported}",
        )
    known = _load_mirror_hardwares()
    if count is None:
        available = [n for n in sorted(registered) if f"{chip}_{n}" in known]
        if not available:
            raise ValueError(
                f"{count_source} in step {step_label!r} has no CUDA count presets for {chip}",
            )
        count = max(available)
    chosen = f"{chip}_{count}"
    if chosen not in known:
        raise ValueError(
            f"{count_source} in step {step_label!r} has no preset {chosen!r}",
        )
    _log(f"{step_label}: {count_source} → {chosen!r}")
    return chosen


def _resolve_mirror_hardware_name(hardware: Any, *, step_label: str) -> str | None:
    """Map ``mirror_hardwares`` to a ``ci_mirror_hardwares.yml`` preset, or None to skip.

    The value is a preset name (``h100_2``). Unknown names fail later when the
    registry is loaded. CUDA names are omitted when ``MIRROR_HW`` names a
    different chip; NPU strings ignore ``MIRROR_HW``.
    """
    if isinstance(hardware, bool):
        raise ValueError(f"mirror_hardwares must not be a boolean in step {step_label!r}")
    if isinstance(hardware, str):
        name = hardware.strip()
    elif isinstance(hardware, int):
        name = str(hardware)
    else:
        raise ValueError(
            f"mirror_hardwares must be a preset string in step {step_label!r}",
        )
    if not name:
        raise ValueError(f"mirror_hardwares must be a non-empty string in step {step_label!r}")

    selector = _get_mirror_hw_selector()
    token = name.lower()
    chip = next(
        (c for c in _cuda_mirror_chips() if token == c or token.startswith(f"{c}_")),
        None,
    )
    if selector and chip is not None and chip != selector:
        _log(
            f"skip {step_label}: preset {name!r} is {chip} hardware; MIRROR_HW={selector!r}",
        )
        return None
    return name


def _expand_mirror_hardwares(step: dict[str, Any]) -> dict[str, Any] | None:
    """Replace ``mirror_hardwares`` (or infer it from ``-m``) with preset agents/plugins.

    Explicit preset string: used as-is; pytest marks are ignored.
    Omitted key: match H100/L4 (or ``MIRROR_HW``) in ``-m``, then compose
    ``{chip}_{n}`` from ``cards_n``. No match skips the step. Steps with no
    SKU/cards and no ``mirror_hardwares`` are left unchanged (CPU jobs).

    Returns None when the current ``MIRROR_HW`` selector does not apply.
    """
    step_label = _get_step_label(step)
    has_pool = step.get("agents") is not None or step.get("plugins") is not None or step.get("image") is not None

    if "mirror_hardwares" not in step:
        if has_pool:
            return step
        chips, cards = _parse_pytest_marks(step)
        if not chips and cards is None:
            return step
        preset_name = _compose_mirror_hardware_name(chips, cards, step_label=step_label)
    else:
        if has_pool:
            raise ValueError(
                f"step {step_label!r} sets mirror_hardwares together with agents/plugins/image; "
                f"use mirror_hardwares only",
            )
        preset_name = _resolve_mirror_hardware_name(
            step.get("mirror_hardwares"),
            step_label=step_label,
        )

    if preset_name is None:
        return None

    preset = _load_mirror_hardwares().get(preset_name)
    if preset is None:
        known = ", ".join(sorted(_load_mirror_hardwares()))
        raise ValueError(
            f"unknown mirror_hardwares {preset_name!r} in step {step_label!r}; known: {known}",
        )

    expanded = copy.deepcopy(preset)
    merged = {key: value for key, value in step.items() if key != "mirror_hardwares"} | expanded
    # A scheduled build's HF_TOKEN may override a pod env entry with the same
    # name. The preset injects the Kubernetes secret under a collision-proof
    # alias; restore the conventional name after Buildkite has merged env.
    if any(preset_name == chip or preset_name.startswith(f"{chip}_") for chip in _cuda_mirror_chips()):
        commands = merged.get("commands")
        setup = [CUDA_HF_TOKEN_EXPORT, CUDA_RUNTIME_SETUP, CUDA_RUNTIME_CHECK]
        if isinstance(commands, list):
            merged["commands"] = [*setup, *commands]
        elif commands is None:
            merged["commands"] = setup
        else:
            merged["commands"] = [*setup, commands]
    # A step-level retry fully replaces the preset retry. It is not merged, so a
    # step that sets only automatic drops manual.permit_on_passed.
    if "retry" in step:
        merged["retry"] = step["retry"]
    return merged


def _match_source_file(changed_files: list[str], prefixes: list[str]) -> bool:
    for path in changed_files:
        for prefix in prefixes:
            normalized = prefix.rstrip("/")
            if path == normalized or path.startswith(f"{normalized}/"):
                return True
    return False


def _get_step_label(step: dict[str, Any]) -> str:
    return str(step.get("group") or step.get("label") or "<step>")


_shard_timings_prepared = False
_shard_timings_pipeline: Path | None = None


def _history_selection(pipeline_path: Path | None) -> tuple[str, frozenset[str]]:
    """Ready uses non-main PR builds; merge keeps main."""
    if pipeline_path is not None and pipeline_path.name == "test-ready.yml":
        return "", frozenset({"main"})
    return "main", frozenset()


def _ensure_shard_timings_env() -> None:
    """Populate ``VLLM_OMNI_SHARD_TIMINGS`` from recent Buildkite artifacts when unset."""
    global _shard_timings_prepared
    if _shard_timings_prepared:
        return
    _shard_timings_prepared = True
    if os.environ.get("VLLM_OMNI_SHARD_TIMINGS", "").strip():
        return
    if os.environ.get("VLLM_OMNI_SKIP_SHARD_TIMINGS_DOWNLOAD", "").strip() in {"1", "true", "yes"}:
        return
    # Local import: AMD source filtering loads this module and must not require
    # the shard planner. Only the CUDA uploader reaches a download.
    from merge_shard_timings import prepare_profile_from_history

    output = ROOT / "timings" / "upload-profile.json"
    branch, exclude_branches = _history_selection(_shard_timings_pipeline)
    try:
        path = prepare_profile_from_history(
            output,
            branch=branch,
            exclude_branches=exclude_branches,
        )
    except Exception as exc:  # noqa: BLE001 - planning must not fail the upload
        _log(f"automatic-shard: timing download skipped ({exc})")
        return
    if path is None:
        _log("automatic-shard: no historical timings; enrolled steps use the no-profile fallback")
        return
    os.environ["VLLM_OMNI_SHARD_TIMINGS"] = str(path)
    _log(f"automatic-shard: using timing profile {path}")


def _shard_timings() -> dict[str, float] | None:
    from runtime_shard import load_shard_timings

    _ensure_shard_timings_env()
    raw = os.environ.get("VLLM_OMNI_SHARD_TIMINGS", "").strip()
    timings = load_shard_timings()
    if raw and timings is None and not Path(raw).is_file() and getattr(_shard_timings, "warned", None) != raw:
        _shard_timings.warned = raw  # type: ignore[attr-defined]
        _log(f"automatic-shard: {raw!r} is not a file; steps use the no-profile fallback")
    return timings


def _plan_automatic_shard(step: dict[str, Any]) -> dict[str, Any]:
    if "automatic_shard" not in step:
        return step

    from runtime_shard import apply_automatic_shard

    return apply_automatic_shard(step, timings=_shard_timings(), root=ROOT, log=_log)


def _process_test_steps(
    steps: list[Any],
    changed_files: list[str] | None,
    *,
    expand_mirror_hardwares: bool = True,
) -> list[Any]:
    """Drop steps by ``source_file_dependencies`` when *changed_files* is set; always strip that field."""
    processed: list[Any] = []
    for step in steps:
        if not isinstance(step, dict):
            processed.append(step)
            continue
        if "wait" in step:
            processed.append(step)
            continue

        deps = _resolve_source_file_dependencies(step)
        if changed_files is not None and deps is not None and not _match_source_file(changed_files, deps):
            _log(f"skip {_get_step_label(step)!r} (no changes under {deps})")
            continue

        nested = step.get("steps")
        if nested is not None:
            kept_nested = _process_test_steps(
                nested,
                changed_files,
                expand_mirror_hardwares=expand_mirror_hardwares,
            )
            if not kept_nested:
                _log(f"omit empty group {_get_step_label(step)!r}")
                continue
            new_step = {key: value for key, value in step.items() if key != "source_file_dependencies"}
            new_step["steps"] = kept_nested
            processed.append(new_step)
            continue

        leaf = {key: value for key, value in step.items() if key != "source_file_dependencies"}
        # AMD nightly filtering uses this mode. It must not plan CUDA shards or
        # download timing artifacts; the CUDA uploader does that while rendering.
        if not expand_mirror_hardwares:
            processed.append(leaf)
            continue
        expanded = _expand_mirror_hardwares(leaf)
        if expanded is None:
            continue
        processed.append(_plan_automatic_shard(expanded))

    return processed


def _select_e2e_group_steps(steps: list[Any]) -> list[Any]:
    """Keep only top-level groups whose name contains ``E2E_GROUP_MARKER``."""
    selected = [
        step
        for step in steps
        if isinstance(step, dict) and isinstance(step.get("group"), str) and E2E_GROUP_MARKER in step["group"]
    ]
    if not selected:
        _log(f"no group matching {E2E_GROUP_MARKER!r} found")
    else:
        _log(f"keep {len(selected)} group(s) matching {E2E_GROUP_MARKER!r}")
    return selected


def _any_source_dependency_match(steps: list[Any], changed_files: list[str]) -> bool:
    """True when any step with ``source_file_dependencies`` matches *changed_files*."""
    for step in steps:
        if not isinstance(step, dict):
            continue
        deps = _resolve_source_file_dependencies(step)
        if deps is not None and _match_source_file(changed_files, deps):
            return True
        nested = step.get("steps")
        if isinstance(nested, list) and _any_source_dependency_match(nested, changed_files):
            return True
    return False


def _render_test_pipeline(
    doc: dict[str, Any],
    changed_files: list[str] | None,
    *,
    pipeline_path: Path | None = None,
    e2e_only: bool = False,
) -> dict[str, Any]:
    """Filter steps by PR diff and strip uploader-only ``source_file_dependencies`` metadata."""
    # Validate MIRROR_HW once up front. Per-step skip must not run for typos
    # (e.g. b20o), or a pipeline can shrink to leftover CPU-only steps and
    # still upload successfully.
    global _shard_timings_pipeline
    _shard_timings_pipeline = pipeline_path
    _get_mirror_hw_selector()
    steps = doc.get("steps")
    if not isinstance(steps, list):
        return doc
    if e2e_only:
        steps = _select_e2e_group_steps(steps)
    changed_files = _apply_source_filter_fallback(
        steps,
        changed_files,
        pipeline_path=pipeline_path,
    )
    steps = _process_test_steps(steps, changed_files)
    return {**doc, "steps": steps}


# --- Entry (read file → bootstrap or test render → YAML string) ---


def _repo_relative_posix(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix().replace("\\", "/")


def _source_filter_fallback_prefixes() -> list[str]:
    """Shared uploader/registry prefixes from ``source_filter_fallback``. Not a job key."""
    registry = _load_source_file_dependencies()
    prefixes = registry.get(SOURCE_FILTER_FALLBACK_KEY)
    if not prefixes:
        raise ValueError(
            f"source_file_dependencies[{SOURCE_FILTER_FALLBACK_KEY!r}] must list shared uploader paths "
            f"in {CI_SOURCE_FILE_DEPENDENCIES_PATH}",
        )
    return prefixes


def _source_filter_fallback_reason(
    changed_files: list[str] | None,
    pipeline_path: Path,
    *,
    extra_fallback_prefixes: tuple[str, ...] = (),
) -> str | None:
    """Return the changed path that should disable source filtering, if any."""
    if not changed_files:
        return None
    changed = set(changed_files)
    pipeline_rel = _repo_relative_posix(pipeline_path)
    if pipeline_rel in changed:
        return pipeline_rel
    prefixes = [*_source_filter_fallback_prefixes(), *extra_fallback_prefixes]
    for path in changed_files:
        if _match_source_file([path], prefixes):
            return path
    return None


def _apply_source_filter_fallback(
    steps: list[Any],
    changed_files: list[str] | None,
    *,
    pipeline_path: Path | None,
    extra_fallback_prefixes: tuple[str, ...] = (),
) -> list[str] | None:
    """Keep all jobs for routing-only diffs unless another changed path selects a job."""
    if changed_files is None or pipeline_path is None:
        return changed_files

    bypass = _source_filter_fallback_reason(
        changed_files,
        pipeline_path,
        extra_fallback_prefixes=extra_fallback_prefixes,
    )
    if bypass is None:
        return changed_files

    pipeline_rel = _repo_relative_posix(pipeline_path)
    fallback_prefixes = [*_source_filter_fallback_prefixes(), *extra_fallback_prefixes]
    non_fallback_files = [
        path for path in changed_files if path != pipeline_rel and not _match_source_file([path], fallback_prefixes)
    ]
    if _any_source_dependency_match(steps, non_fallback_files):
        return changed_files

    _log(f"keep all jobs (no non-fallback source_file_dependencies match; bypassed by {bypass})")
    return None


def filter_pipeline_by_source_dependencies(
    doc: dict[str, Any],
    changed_files: list[str] | None,
    *,
    pipeline_path: Path | None = None,
    extra_fallback_prefixes: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Filter and strip source dependency metadata without expanding hardware presets."""
    steps = doc.get("steps")
    if not isinstance(steps, list):
        return doc
    changed_files = _apply_source_filter_fallback(
        steps,
        changed_files,
        pipeline_path=pipeline_path,
        extra_fallback_prefixes=extra_fallback_prefixes,
    )
    return {
        **doc,
        "steps": _process_test_steps(
            steps,
            changed_files,
            expand_mirror_hardwares=False,
        ),
    }


def _changed_files_for_source_filter(
    ctx,
    *,
    force_all: bool,
    e2e_only: bool,
) -> list[str] | None:
    """Return the diff to filter against, or None to keep every step.

    ``--all`` / ``--e2e`` disable filtering (scheduled NIGHTLY/WEEKLY full
    uploads and weekly E2E sweeps). Post-merge release-line L3 (``main`` or
    ``release/vX.Y.Z``) and PR-label uploads filter against the commit/PR diff. Pipeline YAML /
    ``source_filter_fallback`` matches are applied later in
    ``_render_test_pipeline`` when no non-fallback file matches a job-key prefix.
    Otherwise, normal filtering uses all changed files, including shared helpers.
    """
    if force_all or e2e_only:
        return None
    return ctx.changed_files


def _render_pipeline(
    path: Path,
    *,
    force_all: bool = False,
    e2e_only: bool = False,
) -> str:
    if path.name == BOOTSTRAP_STEPS_FILENAME:
        ctx = resolve_ci_context_from_git()
        continuation = _load_bootstrap_steps(path)
        return _render_bootstrap_pipeline(
            continuation,
            decision=ctx.decision,
            path=path,
        )

    text = path.read_text(encoding="utf-8")
    ctx = resolve_ci_context_from_git()
    changed_files = _changed_files_for_source_filter(ctx, force_all=force_all, e2e_only=e2e_only)

    doc = yaml.safe_load(text)
    if not isinstance(doc, dict):
        raise ValueError(f"invalid pipeline YAML: {path}")

    doc = _render_test_pipeline(
        doc,
        changed_files,
        pipeline_path=path,
        e2e_only=e2e_only,
    )
    return yaml.safe_dump(doc, sort_keys=False, width=4096)


def _upload_to_buildkite(content: str) -> None:
    subprocess.run(
        ["buildkite-agent", "pipeline", "upload"],
        input=content,
        text=True,
        check=True,
    )


SGLANG_COMPARISON_PIPELINE = ROOT / ".buildkite" / "cuda" / "test-sglang-omni.yml"
SGLANG_IMAGE_KEYS = frozenset(
    {
        "image-build-sglang-omni",
        "image-build-sglang-diffusion",
        "image-build-sglang-omni-npu",
        "image-build-sglang-diffusion-npu",
    }
)
_COMMENT_TIERS = ("ready", "merge", "nightly", "weekly")


def _comment_platform_tiers(platform: str) -> tuple[str, ...]:
    return ("ready", "nightly") if platform == "npu" else _COMMENT_TIERS


def _comment_test_yaml(bootstrap_path: Path, platform: str, tier: str) -> Path:
    prefix = "test-npu" if platform == "npu" else "test"
    return bootstrap_path.with_name(f"{prefix}-{tier}.yml")


def _comment_group_dependency(platform: str, tier: str) -> str | None:
    return None if platform == "npu" else f"upload-{tier}-pipeline"


def _github_webhook_payload() -> dict[str, Any]:
    webhook = subprocess.check_output(
        ["buildkite-agent", "meta-data", "get", "buildkite:webhook"], text=True, encoding="utf-8"
    )
    return json.loads(webhook)


def _comment_job_selector(platform: str, payload: dict[str, Any]) -> str:
    if not os.environ.get("BUILDKITE_PULL_REQUEST", "").isdigit():
        raise ValueError("comment builds require a GitHub PR conversation comment")
    body = payload["comment"]["body"].strip()
    command = f"/ci-{platform}"
    if payload.get("action") == "created" and body == command:
        return ""
    match = re.fullmatch(rf"{command}[ \t]+([^\r\n]+)", body)
    if payload.get("action") != "created" or not match:
        raise ValueError(f"expected a new PR comment of the form {command} <step key|exact YAML label>")
    if match[1] == "ready":
        return ""
    if match[1] in {"merge", "merge-test", "nightly", "nightly-test", "weekly", "weekly-test"}:
        raise ValueError("only Ready supports a tier command")
    return match[1]


def _ready_declaration(body: str, platform: str, head: str) -> str | None:
    """Return the last standalone declaration for this platform and PR head."""
    for line in reversed(body.splitlines()):
        match = re.fullmatch(r"ci-(cuda|npu)[ \t]+([0-9a-fA-F]{40})[ \t]+(.+)", line.strip())
        if match and match[1] == platform and match[2].lower() == head:
            return match[3]
    return None


def _fetch_comment_page(request: Request) -> list[dict[str, Any]]:
    retries = 0
    while True:
        try:
            with urlopen(request, timeout=15) as response:
                return json.load(response)
        except OSError as exc:
            if retries >= 2:
                raise
            delay = 2**retries
            if isinstance(exc, HTTPError):
                if exc.code not in (408, 429) and not 500 <= exc.code < 600:
                    raise
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                if retry_after:
                    if not retry_after.isdecimal() or int(retry_after) > 15:
                        raise
                    delay = max(delay, int(retry_after))
            retries += 1
            _log(f"GitHub declaration lookup failed ({exc}), retry {retries}/2 in {delay}s")
            sleep(delay)


def _iter_github_items(url: str, headers: dict[str, str]) -> Iterator[dict[str, Any]]:
    page = 1
    while True:
        request = Request(f"{url}?per_page=100&page={page}", headers=headers)
        items = _fetch_comment_page(request)
        yield from items
        if len(items) < 100:
            return
        page += 1


def _declared_ready_jobs(platform: str, payload: dict[str, Any], allowed_ids: set[str]) -> str | None:
    """Find the latest Ready declaration by an allowed GitHub user for this platform and commit."""
    if not allowed_ids:
        return None

    repository = payload["repository"]["full_name"]
    pull_request = payload.get("pull_request") or payload["issue"]
    number = str(pull_request["number"])
    head = (os.environ.get("BUILDKITE_PULL_REQUEST_HEAD_COMMIT") or os.environ.get("BUILDKITE_COMMIT", "")).lower()
    if (
        not re.fullmatch(r"[\w.-]+/[\w.-]+", repository)
        or not re.fullmatch(r"[0-9]+", number)
        or number != os.environ.get("BUILDKITE_PULL_REQUEST")
        or not re.fullmatch(r"[0-9a-f]{40}", head)
        or ("head" in pull_request and pull_request["head"]["sha"].lower() != head)
    ):
        raise ValueError("webhook does not match the build's PR and head commit")

    headers = {"Accept": "application/vnd.github+json"}
    if token := os.environ.get("GITHUB_TOKEN"):
        headers["Authorization"] = f"Bearer {token}"
    base = f"https://api.github.com/repos/{repository}"
    sources = (
        (f"{base}/pulls/{number}/reviews", "submitted_at"),
        (f"{base}/issues/{number}/comments", "created_at"),
    )
    latest = ""
    selector = None
    for url, timestamp in sources:
        for item in _iter_github_items(url, headers):
            if str((item.get("user") or {}).get("id")) not in allowed_ids:
                continue
            if timestamp == "submitted_at" and item.get("state") not in {"COMMENTED", "APPROVED", "CHANGES_REQUESTED"}:
                continue
            published = item.get(timestamp)
            if not published or published < latest:
                continue
            if declared := _ready_declaration(item.get("body") or "", platform, head):
                latest = published
                selector = declared
    return selector


def _render_comment_ready_bootstrap(path: Path) -> str:
    """A Ready command supplies the trigger without requiring a PR label."""
    doc = yaml.safe_load(_load_bootstrap_steps(path))
    keys = BOOTSTRAP_IMAGE_BUILD_KEYS | {"upload-ready-pipeline"}
    doc["steps"] = [step for step in doc["steps"] if isinstance(step, dict) and step.get("key") in keys]
    return yaml.safe_dump(doc, sort_keys=False, width=4096)


class _MissingJobError(ValueError):
    """A job name or key was not found in the checked-out pipeline."""


def _render_declared_ready_jobs(selector: str | None, path: Path) -> str | None:
    if selector is None:
        return None
    try:
        return _render_selected_comment_jobs(selector, path, required_tier="ready")
    except _MissingJobError as exc:
        # A review may use names from the PR head that changed in the test merge commit.
        _log(f"{exc}; ignoring the entire declaration and using regular Ready filtering")
        return None


def _render_selected_comment_jobs(selector: str, bootstrap_path: Path, *, required_tier: str | None = None) -> str:
    selectors = [part.strip() for part in selector.split(" | ")]
    if any(not part for part in selectors) or len(set(selectors)) != len(selectors):
        raise ValueError("select distinct, non-empty job names separated by ' | '")

    if required_tier is not None:
        for part in selectors:
            prefix, separator, _ = part.partition("/")
            if separator and prefix in _COMMENT_TIERS and prefix != required_tier:
                raise ValueError(f"job {part!r} must belong to the {required_tier} CI tier")

    # A stale name must not hide a later ambiguous match or leave partial shard files.
    resolved = []
    missing = None
    for part in selectors:
        try:
            resolved.append(_resolve_comment_job(part, bootstrap_path, required_tier=required_tier))
        except _MissingJobError as exc:
            if required_tier is None:
                raise
            missing = missing or exc
    if missing is not None:
        raise missing

    rendered = [_render_comment_job(bootstrap_path, *job) for job in resolved]

    from runtime_shard import _shard_slug

    images = {}
    jobs = []
    job_keys = set()
    shard_slugs = set()
    models = []
    for pipeline in rendered:
        if model := pipeline.pop("comparison_model", None):
            if model in models:
                raise ValueError(f"multiple selectors resolve to the same comparison model: {model!r}")
            models.append(model)
            (image,) = pipeline["steps"]
            images[image["key"]] = image
            continue
        image, job = pipeline["steps"]
        key = job.get("key")
        label = job.get("label") or key or "<step>"
        if job in jobs or (key is not None and key in job_keys):
            raise ValueError(f"multiple selectors resolve to the same job or step key: {label!r}")
        if key is not None:
            job_keys.add(key)
        if job.get("parallelism", 1) > 1:
            slug = _shard_slug(label)
            if slug in shard_slugs:
                raise ValueError(f"selected jobs share a shard file name: {label!r}")
            shard_slugs.add(slug)
        images[image["key"]] = image
        jobs.append(job)

    if models:
        # The weekly image builder uploads these jobs after it freezes the upstream revision.
        images["image-build-sglang-omni"]["command"] += " --only-models " + ",".join(models)

    metadata = [{key: value for key, value in pipeline.items() if key != "steps"} for pipeline in rendered]
    if any(entry != metadata[0] for entry in metadata[1:]):
        raise ValueError("selected jobs use different pipeline settings; select them in separate comments")
    return yaml.safe_dump({**metadata[0], "steps": [*images.values(), *jobs]}, sort_keys=False, width=4096)


def _comparison_step_platform(step: dict[str, Any]) -> str:
    """NPU comparison steps name only the npu platform. CUDA steps also allow an empty platform."""
    condition = str(step.get("if") or "")
    if '== "npu"' in condition and "== null" not in condition:
        return "npu"
    return "cuda"


def _sglang_comment_matches(platform: str, selector: str) -> tuple[dict, list[dict]]:
    if not SGLANG_COMPARISON_PIPELINE.is_file():
        return {}, []
    doc = yaml.safe_load(SGLANG_COMPARISON_PIPELINE.read_text(encoding="utf-8"))
    # GPU and A3 comparison steps both live in the CUDA comparison YAML and
    # are uploaded by the CUDA pipeline. A CUDA comment must be able to select
    # an A3 step even when that step's if names BACKEND_COMPARISON_PLATFORM=npu.
    # The NPU bootstrap still selects only steps classified as npu.
    matches = [
        step
        for step in doc["steps"]
        if isinstance(step, dict)
        and step.get("key") not in SGLANG_IMAGE_KEYS
        and (platform == "cuda" or _comparison_step_platform(step) == platform)
        and selector
        in (
            step.get("key"),
            step.get("label"),
            (step.get("label") or "").replace(":speaker: ", "🔈 ", 1)
            if (step.get("label") or "").startswith(":speaker: ")
            else None,
        )
    ]
    return doc, matches


def _resolve_comment_job(
    selector: str, bootstrap_path: Path, *, required_tier: str | None = None
) -> tuple[str, dict[str, Any], Path, dict[str, Any]]:
    platform = _get_bootstrap_platform(bootstrap_path)
    tiers = (required_tier,) if required_tier is not None else _comment_platform_tiers(platform)
    prefix, separator, name = selector.partition("/")
    tier_selected = bool(separator) and prefix in tiers
    if tier_selected:
        tiers = (prefix,)
        selector = name

    matches = []
    for tier in tiers:
        path = _comment_test_yaml(bootstrap_path, platform, tier)
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        group_dependency = _comment_group_dependency(platform, tier)
        for entry in doc["steps"]:
            if not isinstance(entry, dict) or entry.get("depends_on") != group_dependency:
                continue
            if "group" not in entry:
                # A standalone CUDA test can omit its usual tier uploader edge.
                # The selected step will instead depend on the image build.
                if platform == "cuda" and selector in (entry.get("key"), entry.get("label")):
                    step = dict(entry)
                    step.pop("depends_on")
                    matches.append((doc, path, step))
                continue
            for step in entry.get("steps", []):
                if isinstance(step, dict) and selector in (step.get("key"), step.get("label")):
                    matches.append((doc, path, step))

    if required_tier is None and not tier_selected:
        comparison_doc, comparison_matches = _sglang_comment_matches(platform, selector)
        matches.extend((comparison_doc, SGLANG_COMPARISON_PIPELINE, step) for step in comparison_matches)
    if not matches:
        raise _MissingJobError(f"no {platform.upper()} PR step matches {selector!r}")
    if len(matches) > 1:
        raise ValueError(
            f"multiple {platform.upper()} PR steps match {selector!r}; "
            "use a unique step key or prefix the label with its tier/"
        )
    return selector, *matches[0]


def _render_comment_job(
    bootstrap_path: Path, selector: str, doc: dict[str, Any], path: Path, step: dict[str, Any]
) -> dict[str, Any]:
    """Upload one command step plus its image prerequisite, independent of PR labels."""
    if path == SGLANG_COMPARISON_PIPELINE:
        return _render_sglang_comment_job(selector, doc, step)
    platform = _get_bootstrap_platform(bootstrap_path)
    dependency = step.get("depends_on")
    if (
        not (step.get("command") or step.get("commands"))
        or {"if", "skip"}.intersection(step)
        or (
            dependency is not None
            and (platform != "npu" or not isinstance(dependency, str) or dependency not in BOOTSTRAP_IMAGE_BUILD_KEYS)
        )
        or step.get("parallelism", 1) != 1
    ):
        raise ValueError(f"step {selector!r} cannot run as an independent job")

    selected = _render_test_pipeline({**doc, "steps": [step]}, None, pipeline_path=path)
    if not selected["steps"]:
        raise ValueError(f"step {selector!r} is unavailable with the configured CUDA hardware selector")
    job = selected["steps"][0]
    bootstrap = yaml.safe_load(_load_bootstrap_steps(bootstrap_path))
    image_steps = [step for step in bootstrap["steps"] if step.get("key") in BOOTSTRAP_IMAGE_BUILD_KEYS]
    if platform == "npu":
        # Match the rendered preset's image to the image actually published by
        # each bootstrap step. This also covers A2/B3, whose tag has no suffix.
        image_steps = [
            step
            for step in image_steps
            if "{IMAGE_REGISTRY}/{IMAGE_NAME}:{VLLM_IMAGE_TAG}".format_map(step["env"]) == job.get("image")
        ]
    if len(image_steps) != 1:
        raise ValueError(f"could not identify a unique CI image build for step {selector!r}")
    (image,) = image_steps
    if dependency is not None and dependency != image["key"]:
        raise ValueError(f"step {selector!r} declares a dependency that does not match its CI image")
    job["depends_on"] = image["key"]
    selected["steps"].insert(0, image)
    return selected


def _render_sglang_comment_job(selector: str, doc: dict, step: dict) -> dict[str, Any]:
    """Upload one comparison case and the image build that case already names."""
    if not (step.get("command") or step.get("commands")) or step.get("skip") or step.get("parallelism", 1) != 1:
        raise ValueError(f"step {selector!r} cannot run as an independent comparison job")
    scripts = ROOT / ".buildkite" / "cuda" / "scripts"
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    import comparison_smoke_pipeline as comparison

    dependency = step.get("depends_on")
    images = [item for item in doc["steps"] if isinstance(item, dict) and item.get("key") == dependency]
    if len(images) != 1 or dependency not in SGLANG_IMAGE_KEYS:
        raise ValueError(f"step {selector!r} does not depend on a comparison image build")
    image = copy.deepcopy(images[0])
    image.pop("if", None)
    comparison._normalize_step(image)
    preset = step.get("mirror_hardwares")
    if not isinstance(preset, str):
        raise ValueError(f"step {selector!r} has no hardware preset")
    expanded = _expand_mirror_hardwares(copy.deepcopy(step))
    if expanded is None:
        raise ValueError(f"step {selector!r} is unavailable with the configured CUDA hardware selector")
    if dependency == "image-build-sglang-omni":
        model = step["key"].removeprefix("perf-sglang-")
        if (comparison.WEEKLY_MODEL_KEYS | comparison.OPT_IN_MODEL_KEYS).get(model) != step["key"]:
            raise ValueError(f"unknown comparison model for {selector!r}")
        selected: dict[str, Any] = {"steps": [image], "comparison_model": model}
    else:
        comparison._retarget_comparison_image(expanded, preset)
        if preset.startswith("h100_"):
            comparison._use_benchmark_client_check(expanded)
        expanded.pop("if", None)
        expanded["depends_on"] = dependency
        comparison._normalize_step(expanded)
        selected = {"steps": [image, expanded]}
    if isinstance(doc.get("env"), dict):
        selected["env"] = copy.deepcopy(doc["env"])
    return selected


# --- CLI ---


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "pipeline",
        nargs="?",
        default=".buildkite/cuda/bootstrap-upload-steps.yml",
        help="Pipeline YAML path (default: .buildkite/cuda/bootstrap-upload-steps.yml)",
    )
    parser.add_argument(
        "--upload",
        action="store_true",
        help="Pipe rendered YAML to buildkite-agent pipeline upload",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--all",
        action="store_true",
        help="Keep all steps (disable diff-aware skipping)",
    )
    mode.add_argument(
        "--e2e",
        action="store_true",
        help="Keep only the E2E Test group",
    )
    args = parser.parse_args()

    path = Path(args.pipeline)
    if not path.is_absolute():
        path = ROOT / path
    if not path.is_file():
        _log(f"missing pipeline file: {path}")
        return 1

    comment_event = os.environ.get("BUILDKITE_GITHUB_EVENT") == "issue_comment"
    platform_dir = path.resolve().parent in (ROOT / ".buildkite/cuda", ROOT / ".buildkite/npu")
    configured_ids = os.environ.get("OMNI_CI_DECLARATION_USER_IDS", "").split(",")
    allowed_ids = {value.strip() for value in configured_ids if value.strip().isdecimal()}
    if comment_event and platform_dir and path.name == BOOTSTRAP_STEPS_FILENAME:
        try:
            platform = _get_bootstrap_platform(path)
            payload = _github_webhook_payload()
            selector = _comment_job_selector(platform, payload)
            if selector:
                rendered = _render_selected_comment_jobs(selector, path)
            else:
                declared = _declared_ready_jobs(platform, payload, allowed_ids)
                rendered = _render_declared_ready_jobs(declared, path)
                if rendered is None:
                    if not resolve_ci_context_from_git().decision.is_run(platform, "l2"):
                        _log(f"skip {platform} Ready for this PR diff")
                        return 0
                    rendered = _render_comment_ready_bootstrap(path)
        except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
            _log(str(exc))
            return 1
    elif (
        allowed_ids
        and platform_dir
        and path.name == BOOTSTRAP_STEPS_FILENAME
        and os.environ.get("BUILDKITE_GITHUB_EVENT") == "pull_request"
        and os.environ.get("BUILDKITE_GITHUB_ACTION") == "labeled"
    ):
        try:
            payload = _github_webhook_payload()
            platform = _get_bootstrap_platform(path)
            label = payload.get("label", {}).get("name")
            labels = {entry["name"] for entry in payload.get("pull_request", {}).get("labels", [])}
            ready_trigger = label == "ready" or (
                "ready" in labels and label in {"cuda-test", "npu-test", "amd-test", "intel-test"}
            )
            selector = _declared_ready_jobs(platform, payload, allowed_ids) if ready_trigger else None
            _log(f"{platform} label={label!r}, ready_trigger={ready_trigger}, matched={selector is not None}")
            rendered = _render_declared_ready_jobs(selector, path)
            if rendered is None:
                rendered = _render_pipeline(path, force_all=args.all, e2e_only=args.e2e)
        except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
            _log(str(exc))
            return 1
    elif comment_event and platform_dir:
        ready = _comment_test_yaml(path, _get_bootstrap_platform(path), "ready")
        if os.environ.get("BUILDKITE_STEP_KEY") != "upload-ready-pipeline" or path != ready:
            _log("comment builds must select jobs through the bootstrap pipeline")
            return 1
        rendered = _render_pipeline(path)
    else:
        rendered = _render_pipeline(path, force_all=args.all, e2e_only=args.e2e)
    if args.upload:
        _upload_shard_file_lists()
        _upload_to_buildkite(rendered)
    else:
        sys.stdout.write(rendered)
    return 0


def _upload_shard_file_lists() -> None:
    """Publish packed file lists before shard jobs start."""
    root = ROOT / "timings" / "file-shards"
    if not root.is_dir() or not any(root.rglob("*.txt")):
        return
    _log(f"automatic-shard: uploading file lists from {root}")
    subprocess.run(
        ["buildkite-agent", "artifact", "upload", "timings/file-shards/**/*.txt"],
        cwd=ROOT,
        check=True,
    )


if __name__ == "__main__":
    raise SystemExit(main())
