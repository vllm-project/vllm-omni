# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
from __future__ import annotations

import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / ".buildkite" / "common" / "scripts"))

from ci_conditions import (  # noqa: E402
    MERGE_MAIN_IF,
    RELEASE_LINE_BUILDKITE_PATTERN,
    RELEASE_LINE_VERSION_PATTERN,
    is_release_line_branch,
    is_release_line_push,
)
from skip_ci import (  # noqa: E402
    CiDecision,
    _changed_files_for_diff_range,
    _diff_only_contains_skip_mark_changes,
    _resolve_diff_range,
    resolve_ci_decision,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _decision(changed_files: list[str]) -> CiDecision:
    return resolve_ci_decision(changed_files)


def _is_yaml_gated(decision: CiDecision) -> bool:
    return decision.skip_l2_l3 and not decision.skip_all


def _all_l23_skipped(decision: CiDecision) -> bool:
    checks = (
        ("cuda", "l2"),
        ("cuda", "l3"),
        ("amd", "l2"),
        ("amd", "l3"),
        ("intel", "l2"),
        ("npu", "l2"),
    )
    return all(not decision.is_run(platform, level) for platform, level in checks)


def test_docs_only_change() -> None:
    assert _decision(["docs/foo.md", "README.md", "mkdocs.yml"]).skip_all


def test_recipe_docs_only_skip_ci() -> None:
    files = [
        "recipes/SandAI/MAGI-2/README.md",
        "recipes/SandAI/MAGI-2/magi-2-architecture.svg",
        "recipes/models/sand-ai/MAGI-2.yaml",
        "recipes/manifest.yaml",
    ]
    assert _decision(files).skip_all


@pytest.mark.parametrize("extension", ["png", "jpg", "jpeg", "gif", "webp"])
def test_recipe_images_skip_ci(extension: str) -> None:
    assert _decision([f"recipes/vendor/model/example.{extension}"]).skip_all


@pytest.mark.parametrize(
    "path",
    [
        "recipes/attention/fa4-subblock.json",
        "recipes/FastVideo/fasth3-8step-8gpu.yaml",
        "recipes/models/vendor/loader.py",
        "recipes/models-extra/model.yaml",
        "examples/architecture.svg",
        "vllm_omni/foo.py",
    ],
)
def test_recipe_docs_mixed_with_other_files_run_normal_ci(path: str) -> None:
    decision = _decision(["recipes/manifest.yaml", path])
    assert not decision.skip_all
    assert not decision.skip_l2_l3


def test_rename_into_recipe_docs_keeps_source_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)

    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], text=True).strip()

    git("init", "-q")
    git("config", "diff.renames", "true")
    source = "tests/assets/rabbit.png"
    target = "recipes/vendor/rabbit.png"
    Path(source).parent.mkdir(parents=True)
    Path(source).write_bytes(b"test image")
    git("add", source)
    before = git("write-tree")
    Path(target).parent.mkdir(parents=True)
    git("mv", source, target)
    after = git("write-tree")

    changed = _changed_files_for_diff_range(f"{before}..{after}")
    assert changed is not None
    assert set(changed) == {source, target}
    assert not _decision(changed).skip_all


def test_docs_only_rejects_product_code() -> None:
    assert not _decision(["docs/foo.md", "vllm_omni/foo.py"]).skip_all


def test_skip_mark_diff_only() -> None:
    diff = """\
diff --git a/tests/foo/test_bar.py b/tests/foo/test_bar.py
--- a/tests/foo/test_bar.py
+++ b/tests/foo/test_bar.py
@@ -1,3 +1,4 @@
 import pytest
+
+@pytest.mark.skip(reason="temp")
 def test_x():
"""
    assert _diff_only_contains_skip_mark_changes(diff)


def test_skip_mark_removal_does_not_qualify() -> None:
    """Removing a skip decorator re-enables the test; must not suppress CI."""
    diff = """\
diff --git a/tests/foo/test_bar.py b/tests/foo/test_bar.py
--- a/tests/foo/test_bar.py
+++ b/tests/foo/test_bar.py
@@ -1,5 +1,4 @@
 import pytest
-
-@pytest.mark.skip(reason="temp")
 def test_x():
     assert True
"""
    assert not _diff_only_contains_skip_mark_changes(diff)


def test_skip_mark_reason_edit_still_qualifies() -> None:
    diff = """\
diff --git a/tests/foo/test_bar.py b/tests/foo/test_bar.py
--- a/tests/foo/test_bar.py
+++ b/tests/foo/test_bar.py
@@ -1,4 +1,4 @@
 import pytest
-@pytest.mark.skip(reason="old")
+@pytest.mark.skip(reason="new")
 def test_x():
"""
    assert _diff_only_contains_skip_mark_changes(diff)


def test_skip_mark_diff_rejects_assertion_change() -> None:
    diff = """\
diff --git a/tests/foo/test_bar.py b/tests/foo/test_bar.py
--- a/tests/foo/test_bar.py
+++ b/tests/foo/test_bar.py
@@ -1,3 +1,3 @@
 def test_x():
-    assert 1 == 1
+    assert 2 == 2
"""
    assert not _diff_only_contains_skip_mark_changes(diff)


def test_cuda_ready_only_runs_cuda_l2() -> None:
    decision = _decision([".buildkite/cuda/test-ready.yml"])
    assert _is_yaml_gated(decision)
    assert decision.is_run("cuda", "l2")
    assert not decision.is_run("cuda", "l3")
    assert _all_l23_skipped(decision) is False


def test_cuda_merge_only_runs_cuda_l3() -> None:
    decision = _decision([".buildkite/cuda/test-merge.yml"])
    assert _is_yaml_gated(decision)
    assert not decision.is_run("cuda", "l2")
    assert decision.is_run("cuda", "l3")
    assert not decision.is_run("amd", "l3")


def test_l4_only_skips_all_l23() -> None:
    decision = _decision([".buildkite/cuda/test-nightly.yml"])
    assert _is_yaml_gated(decision)
    assert _all_l23_skipped(decision)
    assert not decision.is_run("cuda", "l2")
    assert not decision.is_run("cuda", "l3")


def test_weekly_only_skips_all_l23() -> None:
    decision = _decision([".buildkite/cuda/test-weekly.yml"])
    assert _is_yaml_gated(decision)
    assert _all_l23_skipped(decision)
    assert not decision.is_run("cuda", "l2")
    assert not decision.is_run("cuda", "l3")


def test_npu_nightly_only_skips_all_l23() -> None:
    decision = _decision([".buildkite/npu/test-npu-nightly.yml"])
    assert _is_yaml_gated(decision)
    assert _all_l23_skipped(decision)
    assert not decision.is_run("npu", "l2")
    assert not decision.is_run("npu", "l3")


def test_amd_weekly_only_skips_all_l23() -> None:
    decision = _decision([".buildkite/amd/test-amd-weekly.yml"])
    assert _is_yaml_gated(decision)
    assert _all_l23_skipped(decision)
    assert not decision.is_run("amd", "l2")
    assert not decision.is_run("amd", "l3")


def test_amd_nightly_only_skips_all_l23() -> None:
    decision = _decision([".buildkite/amd/test-amd-nightly.yml"])
    assert _is_yaml_gated(decision)
    assert _all_l23_skipped(decision)
    assert not decision.is_run("amd", "l2")
    assert not decision.is_run("amd", "l3")


def test_nightly_and_weekly_skips_all_l23() -> None:
    decision = _decision(
        [
            ".buildkite/cuda/test-nightly.yml",
            ".buildkite/cuda/test-weekly.yml",
        ],
    )
    assert _is_yaml_gated(decision)
    assert _all_l23_skipped(decision)
    assert not decision.is_run("cuda", "l2")
    assert not decision.is_run("cuda", "l3")


def test_l2_and_l4_skips_l3() -> None:
    files = [
        ".buildkite/cuda/test-ready.yml",
        ".buildkite/cuda/test-nightly.yml",
    ]
    decision = _decision(files)
    assert _is_yaml_gated(decision)
    assert decision.is_run("cuda", "l2")
    assert not decision.is_run("cuda", "l3")


def test_l3_and_l4_skips_l2() -> None:
    files = [
        ".buildkite/cuda/test-merge.yml",
        ".buildkite/cuda/test-nightly.yml",
    ]
    decision = _decision(files)
    assert _is_yaml_gated(decision)
    assert not decision.is_run("cuda", "l2")
    assert decision.is_run("cuda", "l3")


def test_ready_and_merge_runs_cuda_l2_l3() -> None:
    decision = _decision(
        [
            ".buildkite/cuda/test-ready.yml",
            ".buildkite/cuda/test-merge.yml",
        ],
    )
    assert _is_yaml_gated(decision)
    assert decision.is_run("cuda", "l2")
    assert decision.is_run("cuda", "l3")


def test_cross_platform_cuda_l2_and_amd_l3_preserves_both() -> None:
    """CUDA ready + AMD merge must keep cuda/l2 and amd/l3 (not wipe L2 outside L3 platforms)."""
    decision = _decision(
        [
            ".buildkite/cuda/test-ready.yml",
            ".buildkite/amd/test-amd-merge.yml",
        ],
    )
    assert _is_yaml_gated(decision)
    assert decision.is_run("cuda", "l2")
    assert not decision.is_run("cuda", "l3")
    assert not decision.is_run("amd", "l2")
    assert decision.is_run("amd", "l3")
    assert not decision.is_run("intel", "l2")
    assert not decision.is_run("npu", "l2")
    assert not decision.device.skip_cuda_l2
    assert decision.device.skip_cuda_l3
    assert decision.device.skip_amd_l2
    assert not decision.device.skip_amd_l3


def test_amd_ready_only_runs_amd_l2() -> None:
    decision = _decision([".buildkite/amd/test-amd-ready.yml"])
    assert _is_yaml_gated(decision)
    assert decision.is_run("amd", "l2")
    assert not decision.is_run("cuda", "l2")


def test_npu_ready_only_runs_npu_l2() -> None:
    decision = _decision([".buildkite/npu/test-npu-ready.yml"])
    assert _is_yaml_gated(decision)
    assert decision.is_run("npu", "l2")
    assert not decision.is_run("cuda", "l2")
    assert not decision.is_run("npu", "l3")


def test_amd_merge_only_runs_amd_l3() -> None:
    decision = _decision([".buildkite/amd/test-amd-merge.yml"])
    assert _is_yaml_gated(decision)
    assert decision.is_run("amd", "l3")
    assert not decision.is_run("amd", "l2")
    assert not decision.is_run("cuda", "l3")


def test_intel_pipeline_runs_intel_l2() -> None:
    decision = _decision([".buildkite/intel/pipeline-intel.yml"])
    assert _is_yaml_gated(decision)
    assert decision.is_run("intel", "l2")
    assert not decision.is_run("cuda", "l2")


def test_cuda_and_amd_ready_runs_both_l2() -> None:
    decision = _decision(
        [
            ".buildkite/cuda/test-ready.yml",
            ".buildkite/amd/test-amd-ready.yml",
        ],
    )
    assert _is_yaml_gated(decision)
    assert decision.is_run("cuda", "l2")
    assert decision.is_run("amd", "l2")
    assert not decision.is_run("cuda", "l3")
    assert not decision.is_run("amd", "l3")
    assert not decision.is_run("intel", "l2")
    assert not decision.is_run("npu", "l2")


def test_cuda_and_amd_merge_runs_both_l3() -> None:
    decision = _decision(
        [
            ".buildkite/cuda/test-merge.yml",
            ".buildkite/amd/test-amd-merge.yml",
        ],
    )
    assert _is_yaml_gated(decision)
    assert decision.is_run("cuda", "l3")
    assert decision.is_run("amd", "l3")
    assert not decision.is_run("cuda", "l2")
    assert not decision.is_run("amd", "l2")


def test_ready_merge_and_nightly_runs_cuda_l2_l3() -> None:
    """G7: L2+L3+L45 → same matrix as ready+merge (L45 rescued by L2/L3 YAML)."""
    decision = _decision(
        [
            ".buildkite/cuda/test-ready.yml",
            ".buildkite/cuda/test-merge.yml",
            ".buildkite/cuda/test-nightly.yml",
        ],
    )
    assert _is_yaml_gated(decision)
    assert decision.is_run("cuda", "l2")
    assert decision.is_run("cuda", "l3")
    assert not decision.is_run("amd", "l2")
    assert not decision.is_run("amd", "l3")


def test_non_whitelist_buildkite_runs_normal_ci() -> None:
    assert not _is_yaml_gated(_decision([".buildkite/common/scripts/skip_ci.py"]))
    assert not _is_yaml_gated(_decision([".buildkite/cuda/pipeline.yml"]))


def test_whitelist_plus_non_whitelist_buildkite_runs_normal_ci() -> None:
    assert not _is_yaml_gated(
        _decision(
            [
                ".buildkite/cuda/test-ready.yml",
                ".buildkite/cuda/pipeline.yml",
            ],
        ),
    )


def test_mixed_product_code_disables_targeting() -> None:
    assert not _is_yaml_gated(
        _decision([".buildkite/cuda/test-ready.yml", "vllm_omni/x.py"]),
    )


def test_docs_mixed_with_ci_yaml_follows_yaml_gating() -> None:
    decision = _decision(["docs/a.md", "recipes/models/vendor/model.yml", ".buildkite/cuda/test-ready.yml"])
    assert _is_yaml_gated(decision)
    assert not decision.skip_all
    assert decision.is_run("cuda", "l2")
    assert not decision.is_run("cuda", "l3")
    assert not decision.is_run("amd", "l2")
    assert "follow CI YAML gating" in decision.message


def test_docs_mixed_with_l45_yaml_skips_all_l23() -> None:
    decision = _decision(["docs/a.md", ".buildkite/cuda/test-nightly.yml"])
    assert _is_yaml_gated(decision)
    assert not decision.skip_all
    assert not decision.is_run("cuda", "l2")
    assert not decision.is_run("cuda", "l3")
    assert not decision.is_run("amd", "l2")


def test_non_whitelist_path_disables_targeting() -> None:
    assert not _is_yaml_gated(_decision([".buildkite/unknown/foo.yml"]))
    assert not _is_yaml_gated(_decision(["vllm_omni/x.py"]))


def test_is_run_l23_when_not_yaml_gated() -> None:
    decision = _decision(["vllm_omni/x.py"])
    assert decision.is_run("cuda", "l2")
    assert decision.is_run("amd", "l3")


def test_is_run_l23_respects_decision() -> None:
    decision = _decision([".buildkite/cuda/test-ready.yml"])
    assert _is_yaml_gated(decision)
    assert decision.is_run("cuda", "l2")
    assert not decision.is_run("cuda", "l3")
    assert not decision.is_run("amd", "l2")


def test_docs_or_skip_mark_only_without_diff_range_helper() -> None:
    assert _decision(["docs/a.md"]).skip_all
    assert not _decision(["vllm_omni/a.py"]).skip_all


def test_decision_serializes_to_dict() -> None:
    decision = _decision([".buildkite/cuda/test-ready.yml"])
    assert _is_yaml_gated(decision)
    payload = asdict(decision)
    assert payload["skip_l2_l3"] is True
    assert payload["device"]["skip_cuda_l2"] is False
    assert payload["device"]["skip_cuda_l3"] is True


def test_yaml_gated_message_lists_changed_and_targets() -> None:
    decision = _decision([".buildkite/cuda/test-ready.yml"])
    assert decision.message.startswith("only CI config YAML changed")
    assert "changed: L2=[.buildkite/cuda/test-ready.yml]" in decision.message
    assert "run: cuda/l2" in decision.message
    assert "skip: cuda/l3" in decision.message
    assert "amd/l2" in decision.message


@pytest.mark.parametrize(
    ("branch", "expected"),
    [
        ("main", True),
        ("release/v0.30.0", True),
        ("release/v10.2.3", True),
        ("release/v0.35.0rc1", True),
        ("release/v10.2.3rc12", True),
        ("0.30.0", False),
        ("v0.30.0", False),
        ("release/v0.30", False),
        ("release/v0.30.0-rc1", False),
        ("release/v0.35.0rc", False),
        ("release/v0.35.0RC1", False),
        ("release/v0.35.0rc-1", False),
        ("release/v0.35.0rc1-extra", False),
        ("release/v0.35.0rc1/extra", False),
        ("release/v0.35.0rc1.1", False),
        ("release/v0.35.0.post1", False),
        ("release/0.30.0", False),
        ("feature", False),
        ("", False),
    ],
)
def test_is_release_line_branch(branch: str, expected: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    assert is_release_line_branch(branch) is expected
    monkeypatch.delenv("BUILDKITE_BRANCH", raising=False)
    result = subprocess.run(
        [
            "bash",
            "-c",
            'source "$1"; is_release_line_branch "$2"',
            "test-release-line",
            str(Path(".buildkite/common/scripts/release_line_branch.sh").resolve()),
            branch,
        ],
        check=False,
    )
    assert result.returncode == (0 if expected else 1)


@pytest.mark.parametrize("branch", ["release/v0.30.0", "release/v0.35.0rc1"])
def test_version_branch_push_requires_a_non_pr_build(branch: str, monkeypatch: pytest.MonkeyPatch) -> None:
    assert is_release_line_push("main", "99")
    assert is_release_line_push("main", "false")
    assert is_release_line_push(branch, "false")
    assert is_release_line_push(branch, "")
    assert not is_release_line_push(branch, "99")
    assert not is_release_line_push("feature", "false")
    assert "build.pull_request.id == null" in MERGE_MAIN_IF
    assert RELEASE_LINE_BUILDKITE_PATTERN == r"/^release\/v[0-9]+\.[0-9]+\.[0-9]+(rc[0-9]+)?$$/"
    assert RELEASE_LINE_BUILDKITE_PATTERN in MERGE_MAIN_IF
    assert "%r{" not in MERGE_MAIN_IF
    for pull_request, expected in (("false", True), ("99", False)):
        monkeypatch.setenv("BUILDKITE_PULL_REQUEST", pull_request)
        result = subprocess.run(
            [
                "bash",
                "-c",
                'source "$1"; is_release_line_push "$2"',
                "test-release-line",
                str(Path(".buildkite/common/scripts/release_line_branch.sh").resolve()),
                branch,
            ],
            check=False,
        )
        assert result.returncode == (0 if expected else 1)


def test_release_line_version_pattern_is_shared() -> None:
    """Python callers import ci_conditions; shell callers source release_line_branch.sh."""
    helper = Path(".buildkite/common/scripts/release_line_branch.sh").read_text(encoding="utf-8")
    assert RELEASE_LINE_VERSION_PATTERN in helper
    assert RELEASE_LINE_VERSION_PATTERN in Path(".buildkite/common/scripts/ci_conditions.py").read_text(
        encoding="utf-8"
    )
    for relative in (
        ".buildkite/common/scripts/skip_ci.py",
        ".buildkite/common/scripts/upload_pipeline.py",
        ".buildkite/amd/scripts/select_test_suites.py",
    ):
        text = Path(relative).read_text(encoding="utf-8")
        assert "ci_conditions" in text, relative
        assert RELEASE_LINE_VERSION_PATTERN not in text, relative
    for relative in (
        ".buildkite/common/scripts/resolve_skip_ci.sh",
        ".buildkite/common/scripts/run_cov_split.sh",
        ".buildkite/cuda/bootstrap-upload-steps.yml",
        ".buildkite/npu/bootstrap-upload-steps.yml",
    ):
        text = Path(relative).read_text(encoding="utf-8")
        assert "release_line_branch.sh" in text, relative
        assert RELEASE_LINE_VERSION_PATTERN not in text, relative


@pytest.mark.parametrize("branch", ["release/v0.30.0", "release/v0.35.0rc1"])
def test_version_branch_diff_uses_parent_commit(monkeypatch: pytest.MonkeyPatch, branch: str) -> None:
    monkeypatch.setenv("BUILDKITE_PULL_REQUEST", "false")
    monkeypatch.setenv("BUILDKITE_BRANCH", branch)
    monkeypatch.setenv("BUILDKITE_COMMIT", "abc123")

    class _GitResult:
        returncode = 0
        stdout = ""

    monkeypatch.setattr("skip_ci._git", lambda *_args: _GitResult())
    assert _resolve_diff_range() == "abc123^..abc123"


@pytest.mark.parametrize("branch", ["release/v0.30.0", "release/v0.35.0rc1"])
def test_version_branch_pull_request_uses_pr_range(monkeypatch: pytest.MonkeyPatch, branch: str) -> None:
    monkeypatch.setenv("BUILDKITE_PULL_REQUEST", "99")
    monkeypatch.setenv("BUILDKITE_BRANCH", branch)
    monkeypatch.setenv("BUILDKITE_COMMIT", "abc123")
    monkeypatch.setenv("BUILDKITE_PULL_REQUEST_BASE_BRANCH", "main")

    class _GitResult:
        returncode = 0
        stdout = ""

    monkeypatch.setattr("skip_ci._git", lambda *_args: _GitResult())
    assert _resolve_diff_range() == "origin/main...abc123"


def test_feature_branch_diff_is_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BUILDKITE_PULL_REQUEST", "false")
    monkeypatch.setenv("BUILDKITE_BRANCH", "feature")
    monkeypatch.setenv("BUILDKITE_COMMIT", "abc123")
    assert _resolve_diff_range() is None
