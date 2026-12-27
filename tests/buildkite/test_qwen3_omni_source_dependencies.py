# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Source-filter fallback behavior, using a synthetic pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / ".buildkite" / "common" / "scripts"))

import upload_pipeline  # noqa: E402
from upload_pipeline import filter_pipeline_by_source_dependencies  # noqa: E402

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_PIPELINE = Path(".buildkite/synthetic/test-nightly.yml")
_NIGHTLY_FILE = _PIPELINE.as_posix()
_REGISTRY = {
    "source_filter_fallback": ["pkg/shared/helpers/"],
    "platform_npu": ["pkg/platform/npu.py"],
    "model_alpha": ["pkg/alpha/model.py"],
}
_DOC = {
    "steps": [
        {"label": "Ungated", "commands": ["true"]},
        {
            "label": "Alpha",
            "source_file_dependencies": ["model_alpha", "platform_npu"],
            "commands": ["true"],
        },
        {
            "label": "Platform",
            "source_file_dependencies": "platform_npu",
            "commands": ["true"],
        },
    ],
}


def _labels(changed_files: list[str] | None) -> set[str]:
    filtered = filter_pipeline_by_source_dependencies(
        _DOC,
        changed_files,
        pipeline_path=_PIPELINE,
    )
    return {step["label"] for step in filtered["steps"]}


@pytest.fixture
def registry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(upload_pipeline, "_load_source_file_dependencies", lambda: _REGISTRY)


def test_uploaded_nightly_yaml_keeps_jobs_via_fallback(registry: None) -> None:
    """Changing the pipeline file being uploaded keeps every job."""
    assert _labels([_NIGHTLY_FILE]) == {"Ungated", "Alpha", "Platform"}


def test_nightly_yaml_mixed_with_another_model_does_not_select_platform_jobs(registry: None) -> None:
    """A model match turns fallback off, so the nightly file does not select platform jobs."""
    assert _labels([_NIGHTLY_FILE, "pkg/alpha/model.py"]) == {"Ungated", "Alpha"}


def test_full_nightly_keeps_all_jobs(registry: None) -> None:
    assert _labels(None) == {"Ungated", "Alpha", "Platform"}
