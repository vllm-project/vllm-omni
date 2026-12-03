#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Validate .buildkite YAML against the official Buildkite schema.

Test pipelines (test-ready.yml, etc.) use Omni-only keys such as
``mirror_hardwares`` and ``source_file_dependencies``. Those are expanded or
stripped the same way ``upload_pipeline.py`` does before upload, then the
rendered YAML is checked with check-jsonschema.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / ".buildkite" / "common" / "scripts"
sys.path.insert(0, str(SCRIPTS))

from upload_pipeline import _load_mirror_hardwares, _render_test_pipeline  # noqa: E402

SKIP_FILES = {
    ".buildkite/common/ci_mirror_hardwares.yml",
    ".buildkite/common/ci_source_file_dependencies.yml",
    ".buildkite/npu/pipeline-npu-a3.yml",
}

# AMD pipelines are uploaded by a different path and use list-valued
# mirror_hardwares plus agent_pool/grade, which CUDA's expander rejects.
AMD_STRIP_KEYS = frozenset({"mirror_hardwares", "agent_pool", "grade", "source_file_dependencies"})


def _normalize(path: str) -> str:
    return path.replace("\\", "/")


def _strip_keys(obj: Any, keys: frozenset[str]) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_keys(v, keys) for k, v in obj.items() if k not in keys}
    if isinstance(obj, list):
        return [_strip_keys(item, keys) for item in obj]
    return obj


def _prepare_pipeline(path: Path) -> dict[str, Any]:
    rel = _normalize(str(path.relative_to(ROOT) if path.is_absolute() else path))
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise ValueError(f"{rel}: expected a mapping (pipeline YAML), got {type(doc).__name__}")

    is_cuda_test_pipeline = rel.startswith(".buildkite/cuda/") and path.name.startswith("test-")
    if is_cuda_test_pipeline:
        _check_card_limits(doc)
    if "/amd/" in f"/{rel}":
        return _strip_keys(doc, AMD_STRIP_KEYS)

    # Rendering plans automatic shards. Skip the history download and the
    # timings/file-shards files; this hook only checks the rendered YAML.
    os.environ["VLLM_OMNI_SKIP_SHARD_TIMINGS_DOWNLOAD"] = "1"
    os.environ["VLLM_OMNI_SKIP_SHARD_FILE_WRITE"] = "1"
    rendered = _render_test_pipeline(doc, changed_files=None)
    if is_cuda_test_pipeline:
        _check_card_limits(rendered)
    return rendered


def _steps(doc: dict[str, Any]):
    for step in doc.get("steps", []):
        if isinstance(step, dict):
            yield step
            yield from _steps(step)


def _allocated_cards(step: dict[str, Any]) -> int:
    totals = {"requests": 0, "limits": 0}
    plugins = step.get("plugins") or []
    for plugin in [plugins] if isinstance(plugins, dict) else plugins:
        if not isinstance(plugin, dict) or not isinstance(kubernetes := plugin.get("kubernetes"), dict):
            continue
        for field, container_field in (
            ("podSpec", "containers"),
            ("podSpec", "initContainers"),
            ("podSpecPatch", "containers"),
            ("podSpecPatch", "initContainers"),
        ):
            for container in (kubernetes.get(field) or {}).get(container_field, []):
                resources = container.get("resources") or {}
                for kind in totals:
                    quantities = resources.get(kind) or {}
                    if "nvidia.com/gpu" not in quantities:
                        continue
                    if field == "podSpecPatch":
                        raise ValueError("Specify CUDA CI GPU counts in podSpec instead of podSpecPatch.")
                    if container_field == "initContainers":
                        raise ValueError("Specify CUDA CI GPU counts in podSpec containers instead of initContainers.")
                    count = str(quantities["nvidia.com/gpu"])
                    if not count.isascii() or not count.isdecimal():
                        raise ValueError(f"Use a nonnegative whole number for nvidia.com/gpu, got {count!r}.")
                    totals[kind] += int(count)
    return max(totals.values())


def _check_card_limits(doc: dict[str, Any]) -> None:
    for step in _steps(doc):
        mirror = step.get("mirror_hardwares")
        preset = _load_mirror_hardwares().get(mirror, {}) if isinstance(mirror, str) else {}
        label = step.get("key") or step.get("label") or "<unnamed>"
        try:
            cards = max(_allocated_cards(step), _allocated_cards(preset))
        except ValueError as exc:
            raise ValueError(f"CUDA CI test step {label!r}: {exc}") from exc
        if cards > 4:
            raise ValueError(f"CUDA CI test step {label!r} requests {cards} GPUs. The maximum is four.")


def _dependency_errors(path: Path, doc: dict[str, Any]) -> list[str]:
    if path.resolve().parent != ROOT / ".buildkite/cuda":
        return []
    steps = list(_steps(doc))
    bootstrap = ROOT / ".buildkite/cuda/bootstrap-upload-steps.yml"
    if path.name in {"test-ready.yml", "test-merge.yml", "test-nightly.yml", "test-weekly.yml"}:
        steps += list(_steps(yaml.safe_load(bootstrap.read_text(encoding="utf-8"))))
    graph: dict[str, set[str]] = {}
    dependencies: set[str] = set()
    errors = []
    for step in steps:
        raw = step.get("depends_on") or []
        targets = (
            value.get("step") if isinstance(value, dict) else value
            for value in (raw if isinstance(raw, list) else [raw])
        )
        deps = {target for target in targets if isinstance(target, str)}
        dependencies.update(deps)
        key = step.get("key") or step.get("identifier") or step.get("id")
        if not isinstance(key, str):
            continue
        if key in graph:
            errors.append(f"duplicate step key {key!r}")
        graph[key] = deps
    errors.extend(f"unknown dependency {dep!r}" for dep in sorted(dependencies - graph.keys()))

    remaining = set(graph)
    while remaining:
        ready = {key for key in remaining if not graph[key] & remaining}
        if not ready:
            errors.append(f"dependency cycle blocks: {', '.join(sorted(remaining))}")
            break
        remaining -= ready
    return errors


def _validate(path: Path, doc: dict[str, Any]) -> int:
    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".yml",
        encoding="utf-8",
        delete=False,
    ) as handle:
        yaml.safe_dump(doc, handle, sort_keys=False)
        tmp = Path(handle.name)

    try:
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "check_jsonschema",
                "--builtin-schema",
                "vendor.buildkite",
                str(tmp),
            ],
            capture_output=True,
            text=True,
        )
    finally:
        tmp.unlink(missing_ok=True)

    if result.returncode == 0:
        return 0

    rel = _normalize(str(path))
    sys.stderr.write(f"{rel}: Buildkite schema validation failed\n")
    sys.stderr.write(result.stdout or "")
    sys.stderr.write(result.stderr or "")
    return 1


def main(argv: list[str]) -> int:
    rc = 0
    for raw in argv:
        path = Path(raw)
        rel = _normalize(str(path))
        if rel in SKIP_FILES:
            continue
        if not path.is_file():
            path = ROOT / path
        try:
            doc = _prepare_pipeline(path)
        except Exception as exc:  # noqa: BLE001 - surface expander errors as hook failures
            sys.stderr.write(f"{rel}: {exc}\n")
            rc = 1
            continue
        schema_error = _validate(path, doc)
        rc |= schema_error
        if not schema_error:
            for error in _dependency_errors(path, doc):
                sys.stderr.write(f"{rel}: {error}\n")
                rc = 1
    return rc


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
