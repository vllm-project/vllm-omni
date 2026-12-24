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
import re
import shlex
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import yaml

if __package__:
    from .git_baseline import check_new_findings
else:
    from git_baseline import check_new_findings

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / ".buildkite" / "common" / "scripts"
sys.path.insert(0, str(SCRIPTS))

from upload_pipeline import (  # noqa: E402
    SOURCE_FILTER_FALLBACK_KEY,
    _cuda_mirror_chips,
    _load_source_file_dependencies,
    _parse_command_text,
    _parse_pytest_marks,
    _render_test_pipeline,
)

SKIP_FILES = {
    ".buildkite/common/ci_mirror_hardwares.yml",
    ".buildkite/common/ci_source_file_dependencies.yml",
    ".buildkite/npu/pipeline-npu-a3.yml",
}

# AMD pipelines are uploaded by a different path and use list-valued
# mirror_hardwares plus agent_pool/grade, which CUDA's expander rejects.
AMD_STRIP_KEYS = frozenset({"mirror_hardwares", "agent_pool", "grade", "source_file_dependencies"})

_CUDA_READY_MERGE = {".buildkite/cuda/test-ready.yml", ".buildkite/cuda/test-merge.yml"}
_E2E_MODELS = re.compile(
    r"^(?:qwen3_omni|qwen3_tts_(?:base|custom(?:voice)?)|hunyuan_image(?:3)?|"
    r"minimax_h3(?:_image)?|qwen_image_(?:2_1|21)|wan_?2_?2|lingbot_world|"
    r"minicpm(?:o|v)?(?:\d+)?)($|_)"
)
_E2E_RUNNER = re.compile(
    r"^\s*(?:uv\s+run\s+)?(?:(?:python3?\s+-m\s+)?pytest|"
    r"(?:bash\s+)?(?:\./)?\.buildkite/common/scripts/run_cov_split\.sh)(?:\s|$)"
)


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

    if rel.startswith(".buildkite/cuda/") and path.name.startswith("test-"):
        _check_cuda_presets(doc)
    if "/amd/" in f"/{rel}":
        return _strip_keys(doc, AMD_STRIP_KEYS)

    # Rendering plans automatic shards. Skip the history download and the
    # timings/file-shards files; this hook only checks the rendered YAML.
    os.environ["VLLM_OMNI_SKIP_SHARD_TIMINGS_DOWNLOAD"] = "1"
    os.environ["VLLM_OMNI_SKIP_SHARD_FILE_WRITE"] = "1"
    return _render_test_pipeline(doc, changed_files=None)


def _steps(doc: dict[str, Any]):
    for step in doc.get("steps", []):
        if isinstance(step, dict):
            yield step
            yield from _steps(step)


def _check_cuda_presets(doc: dict[str, Any]) -> None:
    for step in _steps(doc):
        preset = step.get("mirror_hardwares")
        if not isinstance(preset, str):
            continue
        chip, _, count = preset.strip().lower().rpartition("_")
        if chip in _cuda_mirror_chips() and count.isascii() and count.isdecimal() and int(count) > 4:
            label = step.get("key") or step.get("label") or "<unnamed>"
            raise ValueError(
                f"CUDA CI test step {label!r} selects preset {preset!r} for {count} GPUs. "
                "Choose a mirror_hardwares preset with at most four GPUs."
            )


def _pipeline_policy_findings(path: str, source: bytes) -> Iterator[tuple[int, str, str]]:
    if not _policy_pipeline(path):
        return
    try:
        doc = yaml.safe_load(source)
    except yaml.YAMLError as exc:
        raise ValueError(str(exc)) from exc
    if not isinstance(doc, dict):
        return

    if path in _CUDA_READY_MERGE or path == ".buildkite/npu/test-npu-ready.yml":
        yield from _e2e_model_findings(path, doc)

    registry = _load_source_file_dependencies()
    for step in _steps(doc):
        label = step.get("key") or step.get("identifier") or step.get("id") or step.get("label") or "<unnamed>"
        if path in _CUDA_READY_MERGE and _targets_b200(step):
            yield (
                1,
                f"{path}:{label}:b200",
                f"Step {label!r} targets B200. Use a non-B200 preset in CUDA Ready and Merge.",
            )
        deps = step.get("source_file_dependencies")
        if deps is None:
            continue
        keys = deps if isinstance(deps, list) else [deps]
        for key in keys:
            if not isinstance(key, str) or key == SOURCE_FILTER_FALLBACK_KEY or key not in registry:
                yield (
                    1,
                    f"{label}:{key!r}",
                    f"Step {label!r} must reference a registered source_file_dependencies key for {key!r}. "
                    "Define path prefixes in .buildkite/common/ci_source_file_dependencies.yml.",
                )


def _policy_pipeline(path: str) -> bool:
    return path.startswith(".buildkite/") and not path.startswith(".buildkite/amd/") and path not in SKIP_FILES


def _strip_shell_prefix(command: list[str]) -> list[str]:
    for index, token in enumerate(command):
        if token in {"if", "elif", "then", "else", "env"} or re.match(r"[A-Za-z_][A-Za-z0-9_]*=", token):
            continue
        if token == "timeout":
            return command[index + 2 :]
        return command[index:]
    return []


def _e2e_targets(step: dict[str, Any]) -> Iterator[str]:
    command_text = re.sub(r"\\\r?\n", " ", _parse_command_text(step))
    for line in command_text.splitlines():
        try:
            lexer = shlex.shlex(line, posix=True, punctuation_chars=";&|")
            lexer.whitespace_split = True
            tokens = list(lexer)
        except ValueError:
            continue
        command = []
        for token in [*tokens, ";"]:
            if token and all(char in ";&|" for char in token):
                command = _strip_shell_prefix(command)
                if len(command) >= 3 and command[:2] == ["bash", "-c"]:
                    yield from _e2e_targets({"command": command[2]})
                elif runner := _E2E_RUNNER.match(" ".join(command)):
                    arguments = command[len(runner[0].split()) :]
                    targets = [
                        arg.removeprefix("./")
                        for index, arg in enumerate(arguments)
                        if (arg.removeprefix("./").startswith("tests/") or ("$" in arg and not arg.startswith("-")))
                        and (
                            index == 0
                            or arguments[index - 1]
                            not in {
                                "--ignore",
                                "--deselect",
                                "--ignore-glob",
                                "--junitxml",
                                "--junit-xml",
                                "--basetemp",
                                "-m",
                                "-k",
                                "--run-level",
                            }
                        )
                    ]
                    yield from targets or ("<no explicit test target>",)
                command.clear()
            else:
                command.append(token)


def _e2e_model_findings(path: str, doc: dict[str, Any]) -> Iterator[tuple[int, str, str]]:
    for group in _steps(doc):
        name = group.get("group")
        if not isinstance(name, str) or name.removeprefix(":card_index_dividers:").strip() != "E2E Test":
            continue
        for step in _steps(group):
            label = step.get("key") or step.get("identifier") or step.get("id") or step.get("label") or "<unnamed>"
            for target in _e2e_targets(step):
                filename = target.partition("::")[0]
                # This live client test runs MiniCPM-o 4.5 despite its model-neutral filename.
                if filename == "tests/e2e/online_serving/test_duplex_client_live.py":
                    continue
                parts = Path(filename).parts
                if (
                    not re.search(r"[*?\[\]$]", filename)
                    and ".." not in parts
                    and any(
                        _E2E_MODELS.match(Path(part).stem.removeprefix("test_").lower().replace("-", "_"))
                        for part in parts[1:]
                    )
                ):
                    continue
                yield (
                    1,
                    f"{path}:{label}:{target}",
                    f"E2E step {label!r} selects {target!r}. Use an explicit Ready/Merge E2E model test "
                    "listed in docs/contributing/README.md.",
                )


def _targets_b200(step: dict[str, Any]) -> bool:
    if "mirror_hardwares" in step:
        preset = step["mirror_hardwares"]
        return isinstance(preset, str) and preset.strip().lower().partition("_")[0] == "b200"
    if any(step.get(field) is not None for field in ("agents", "plugins", "image")):
        return False
    chips, _ = _parse_pytest_marks(step)
    return "b200" in chips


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
    policy_paths = (
        rel for raw in argv if _policy_pipeline(rel := _normalize(os.path.relpath(Path(raw).resolve(), ROOT)))
    )
    rc = check_new_findings(policy_paths, _pipeline_policy_findings)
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
