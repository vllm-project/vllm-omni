# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Record the comparison image inventory during the build, before any registry push."""

from __future__ import annotations

import hashlib
import importlib.metadata as metadata
import importlib.util
import json
import os
import subprocess
from pathlib import Path

from patch_qwen_session_payload import apply_qwen_session_payload_pruning

EVIDENCE_PATH = Path("/opt/vllm-omni-comparison-evidence.json")
INTERPRETERS = {
    "sglang": "/opt/sglang/bin/python3",
    "benchmark": "/opt/vllm-omni-benchmark/bin/python",
}
REQUIRED = {"sglang", "sglang-omni", "torch", "diffusers"}
RUNTIME_FILES = (
    ("sglang", "multimodal_gen/runtime/pipelines/diffusers_pipeline.py"),
    ("diffusers", "pipelines/hunyuan_video1_5/pipeline_hunyuan_video1_5.py"),
)


def _inventory(interpreter: str) -> dict[str, str]:
    raw = subprocess.check_output(
        [
            interpreter,
            "-c",
            "import importlib.metadata as m,json; "
            "print(json.dumps({d.metadata['Name'].lower().replace('_','-'):d.version for d in m.distributions()}))",
        ],
        text=True,
    )
    loaded = json.loads(raw)
    if not isinstance(loaded, dict):
        raise RuntimeError(f"Package inventory from {interpreter} is not an object")
    return {str(name): str(version) for name, version in loaded.items()}


def _sglang_installation() -> dict:
    source = Path(importlib.util.find_spec("sglang").origin).resolve()
    tracked = subprocess.run(
        ["git", "-C", str(source.parent), "ls-files", "--error-unmatch", source.name],
        capture_output=True,
        text=True,
        check=False,
    )
    commit = None
    if tracked.returncode == 0:
        commit = subprocess.check_output(["git", "-C", str(source.parent), "rev-parse", "HEAD"], text=True).strip()
    raw = metadata.distribution("sglang").read_text("direct_url.json")
    return {"direct_url": json.loads(raw) if raw else None, "source_commit": commit}


def _runtime_sources() -> list[dict[str, str]]:
    rows = []
    for package, path in RUNTIME_FILES:
        file = Path(importlib.util.find_spec(package).origin).parent / path
        rows.append({"package": package, "path": path, "sha256": hashlib.sha256(file.read_bytes()).hexdigest()})
    return rows


def main() -> None:
    expected_version = os.environ["SGLANG_VERSION"]
    expected_commit = os.environ["SGLANG_OMNI_COMMIT"]
    packages = {name: _inventory(interpreter) for name, interpreter in INTERPRETERS.items()}
    missing = REQUIRED - packages["sglang"].keys()
    if missing:
        raise SystemExit(f"Backend package inventory lacks {sorted(missing)}")
    if packages["sglang"]["sglang"] != expected_version:
        raise SystemExit("Installed SGLang version does not match the upstream dependency declaration")
    installation = json.loads(metadata.distribution("sglang-omni").read_text("direct_url.json"))
    if installation.get("vcs_info", {}).get("commit_id") != expected_commit:
        raise SystemExit("Installed SGLang-Omni commit does not match the frozen upstream snapshot")
    package = Path(importlib.util.find_spec("sglang_omni").origin).parent
    patch = apply_qwen_session_payload_pruning(package)
    evidence = {
        "installed_packages": packages,
        "sglang_omni_installation": installation,
        "sglang_installation": _sglang_installation(),
        "runtime_source_files": _runtime_sources(),
        "compatibility_patches": {"schema_version": 1, "patches": [patch]},
    }
    EVIDENCE_PATH.write_text(json.dumps(evidence, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
