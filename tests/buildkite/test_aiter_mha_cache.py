# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Behavior tests for the build-scoped BF16 AITER MHA artifact."""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
import urllib.error
from pathlib import Path

import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_SCRIPT = Path(".buildkite/amd/scripts/aiter_mha_cache.py")
HEAD = "1" * 40
BASE = "2" * 40
CHECKOUT = "3" * 40


def _load_cache():
    spec = importlib.util.spec_from_file_location("aiter_mha_cache", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


cache = _load_cache()


def _write_module(path: Path, payload: bytes) -> None:
    path.write_bytes(payload + cache.ARCH_MARKER + b"\n")


def _identity() -> dict[str, str]:
    identity = {field: f"value-{field}" for field in cache.KEY_FIELDS}
    identity["schema"] = cache.SCHEMA
    identity["module"] = cache.MODULE_NAME
    identity["arch"] = cache.ARCH
    return identity


def _env(**updates: str) -> dict[str, str]:
    values = {
        "BUILDKITE_BUILD_ID": "build-pr-8848",
        "BUILDKITE_BUILD_NUMBER": "14000",
        "BUILDKITE_JOB_ID": "job-z-image",
        "BUILDKITE_COMMIT": CHECKOUT,
        "BUILDKITE_BRANCH": "haic0:ci/amd-aiter-mha-cache",
        "BUILDKITE_PULL_REQUEST": "8848",
        "BUILDKITE_PULL_REQUEST_HEAD_COMMIT": HEAD,
        "BUILDKITE_PULL_REQUEST_USING_MERGE_REFSPEC": "true",
        "BUILDKITE_REPO": "https://github.com/vllm-project/vllm-omni.git",
        "VLLM_OMNI_AITER_MHA_TRUSTED_COMMIT": BASE,
    }
    values.update(updates)
    return values


def _provenance(identity: dict[str, str], **updates: str) -> dict[str, str]:
    value = cache.provenance_from_env(identity, _env(**updates), checkout=CHECKOUT)
    assert value is not None
    return value


def _details(
    *,
    build_id: str = "build-pr-8848",
    number: int = 14000,
    commit: str = HEAD,
    branch: str = "haic0:ci/amd-aiter-mha-cache",
    pull_request: str = "8848",
) -> dict:
    return {
        "id": build_id,
        "number": number,
        "commit_id": commit,
        "branch_name": branch,
        "pull_request": {"id": pull_request} if pull_request else None,
        "project": {
            "slug": cache.BUILDKITE_PIPELINE_SLUG,
            "provider": {"url": "https://github.com/vllm-project/vllm-omni"},
        },
    }


def test_cache_key_changes_when_the_runtime_identity_changes() -> None:
    original = cache.cache_key(_identity())
    changed = _identity()
    changed["hip"] = "6.5.0"
    changed_abi = _identity()
    changed_abi["python_cache_tag"] = "cpython-313"
    changed_core = _identity()
    changed_core["core"] = "different-core"

    assert cache.cache_key(_identity()) == original
    assert cache.cache_key(changed) != original
    assert cache.cache_key(changed_abi) != original
    assert cache.cache_key(changed_core) != original
    with pytest.raises(ValueError, match="missing"):
        cache.cache_key({**_identity(), "aiter": ""})


def test_pr_source_head_is_distinct_from_the_test_merge_checkout() -> None:
    env = _env()

    assert cache.source_commit(env) == HEAD
    assert cache.checkout_commit(env) == CHECKOUT
    provenance = cache.provenance_from_env(_identity(), env)
    assert provenance is not None
    assert provenance["commit"] == HEAD
    assert provenance["checkout_commit"] == CHECKOUT


def test_ldd_uses_runtime_library_paths_and_rejects_missing_dependencies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = tmp_path / cache.module_filename()
    module.touch()
    monkeypatch.setenv("LD_LIBRARY_PATH", "/existing/lib")
    calls: list[tuple[list[str], dict[str, str]]] = []

    def resolved_runner(command: list[str], **kwargs) -> subprocess.CompletedProcess[str]:
        calls.append((command, kwargs["env"]))
        return subprocess.CompletedProcess(command, 0, "libtorch_cpu.so => /torch/lib/libtorch_cpu.so\n", "")

    assert cache.ldd_resolves(
        module,
        runner=resolved_runner,
        library_paths=[Path("/torch/lib"), Path("/opt/rocm/lib")],
    )
    command, environment = calls[0]
    assert command == ["ldd", str(module)]
    assert environment["LD_LIBRARY_PATH"] == "/torch/lib:/opt/rocm/lib:/existing/lib"

    def missing_runner(command: list[str], **_kwargs) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(command, 0, "libtorch_hip.so => not found\n", "")

    assert not cache.ldd_resolves(module, runner=missing_runner, library_paths=[])


def test_dynamic_library_paths_include_therock_openblas_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    site_packages = tmp_path / "site-packages"
    torch_lib = site_packages / "torch/lib"
    therock_lib = site_packages / "_rocm_sdk_libraries/lib/rocm_sysdeps/lib"
    therock_runtime_lib = site_packages / "_rocm_sdk_runtime/lib/rocm_sysdeps/lib"
    torch_lib.mkdir(parents=True)
    therock_lib.mkdir(parents=True)
    therock_runtime_lib.mkdir(parents=True)
    (therock_lib / "librocm-openblas.so.0").touch()
    (therock_lib / "librocm-openblas.so.0.3").touch()
    (therock_runtime_lib / "librocm-openblas.so.0").touch()

    class TorchDistribution:
        def locate_file(self, path: str) -> Path:
            return site_packages / path

    def distribution(name: str) -> TorchDistribution:
        assert name == "torch"
        return TorchDistribution()

    monkeypatch.setattr(cache.importlib.metadata, "distribution", distribution)

    assert cache.dynamic_library_paths()[:3] == [torch_lib, therock_lib, therock_runtime_lib]


def test_image_dependency_identity_tracks_the_rocm_image_inputs(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    for relative in cache._IMAGE_DEPENDENCY_PATHS:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(relative, encoding="utf-8")
    requirements = root / "requirements"
    requirements.mkdir()
    (requirements / "rocm.txt").write_text("torch\n", encoding="utf-8")
    backport = root / "tools/gradio_pillow13"
    backport.mkdir()
    for filename in ("manifest.json", "backport.patch", "build-constraints.txt", "NOTICE.md"):
        (backport / filename).write_text(filename, encoding="utf-8")

    original = cache.dependency_identity(root)
    assert len(original) == 64
    assert cache.dependency_identity(root) == original
    (requirements / "rocm.txt").write_text("torch==2\n", encoding="utf-8")
    assert cache.dependency_identity(root) != original
    (requirements / "rocm.txt").write_text("torch\n", encoding="utf-8")
    for path in (root / "tools/build_gradio_pillow13.py", *backport.iterdir()):
        content = path.read_bytes()
        path.write_bytes(content + b"changed\n")
        assert cache.dependency_identity(root) != original, path
        path.write_bytes(content)
        assert cache.dependency_identity(root) == original
    shutil.rmtree(backport)
    assert cache.dependency_identity(root) == ""


def test_stage_and_restore_verify_module_identity_and_provenance(tmp_path: Path) -> None:
    identity = _identity()
    job_dir = tmp_path / "job"
    restore_dir = tmp_path / "restore"
    job_dir.mkdir()
    restore_dir.mkdir()
    _write_module(job_dir / cache.module_filename(), b"compiled-module")

    published = cache.stage_publication(job_dir, tmp_path / "stage", identity, _provenance(identity))
    assert published is not None
    assert cache.publication_matches(published, identity, ldd_ok=lambda _path: True)

    source = cache.BuildSource(
        "build-pr-8848",
        14000,
        HEAD,
        "haic0:ci/amd-aiter-mha-cache",
        "8848",
        True,
    )
    assert cache.provenance_matches_source(
        published,
        source,
        identity,
        _env(),
        current_checkout=CHECKOUT,
    )
    assert cache.restore_module(published, restore_dir)
    assert (restore_dir / cache.module_filename()).read_bytes().startswith(b"compiled-module")

    module = published / cache.module_filename()
    module.write_bytes(module.read_bytes() + b"tampered")
    rejected = tmp_path / "rejected"
    rejected.mkdir()
    assert not cache.restore_module(published, rejected)
    assert not (rejected / cache.module_filename()).exists()


def test_invalid_module_is_not_staged(tmp_path: Path) -> None:
    identity = _identity()
    job_dir = tmp_path / "job"
    job_dir.mkdir()
    (job_dir / cache.module_filename()).write_bytes(b"host-only-object")

    assert cache.stage_publication(job_dir, tmp_path / "stage", identity, _provenance(identity)) is None


def test_same_pr_artifact_cannot_cross_head_base_or_pr_identity(tmp_path: Path) -> None:
    identity = _identity()
    job_dir = tmp_path / "job"
    job_dir.mkdir()
    _write_module(job_dir / cache.module_filename(), b"compiled-module")
    published = cache.stage_publication(job_dir, tmp_path / "stage", identity, _provenance(identity))
    assert published is not None
    source = cache.BuildSource(
        "build-pr-8848",
        14000,
        HEAD,
        "haic0:ci/amd-aiter-mha-cache",
        "8848",
        True,
    )

    assert not cache.provenance_matches_source(
        published,
        source,
        identity,
        _env(BUILDKITE_PULL_REQUEST_HEAD_COMMIT="4" * 40),
        current_checkout=CHECKOUT,
    )
    assert not cache.provenance_matches_source(
        published,
        source,
        identity,
        _env(BUILDKITE_PULL_REQUEST="8849"),
        current_checkout=CHECKOUT,
    )
    assert not cache.provenance_matches_source(
        published,
        source,
        identity,
        _env(VLLM_OMNI_AITER_MHA_TRUSTED_COMMIT="5" * 40),
        current_checkout=CHECKOUT,
    )
    assert not cache.provenance_matches_source(
        published,
        source,
        identity,
        _env(),
        current_checkout="6" * 40,
    )


def test_main_artifact_accepts_exact_trusted_or_abi_compatible_commit(tmp_path: Path) -> None:
    identity = _identity()
    job_dir = tmp_path / "job"
    job_dir.mkdir()
    _write_module(job_dir / cache.module_filename(), b"main-module")
    trusted = "7" * 40
    recent = "a" * 40
    exact_env = _env(
        BUILDKITE_BUILD_ID="build-main",
        BUILDKITE_BUILD_NUMBER="13999",
        BUILDKITE_COMMIT=trusted,
        BUILDKITE_BRANCH="main",
        BUILDKITE_PULL_REQUEST="false",
        VLLM_OMNI_AITER_MHA_TRUSTED_COMMIT="9" * 40,
    )
    exact_provenance = cache.provenance_from_env(identity, exact_env, checkout=trusted)
    assert exact_provenance is not None
    exact_published = cache.stage_publication(job_dir, tmp_path / "exact", identity, exact_provenance)
    assert exact_published is not None
    exact_source = cache.BuildSource("build-main", 13999, trusted, "main", "", False)
    consumer = _env(VLLM_OMNI_AITER_MHA_TRUSTED_COMMIT=trusted)

    assert cache.provenance_matches_source(exact_published, exact_source, identity, consumer)

    recent_env = _env(
        BUILDKITE_BUILD_ID="build-recent",
        BUILDKITE_BUILD_NUMBER="14010",
        BUILDKITE_COMMIT=recent,
        BUILDKITE_BRANCH="main",
        BUILDKITE_PULL_REQUEST="false",
        VLLM_OMNI_AITER_MHA_TRUSTED_COMMIT="9" * 40,
    )
    recent_provenance = cache.provenance_from_env(identity, recent_env, checkout=recent)
    assert recent_provenance is not None
    _write_module(job_dir / cache.module_filename(), b"recent-module")
    recent_published = cache.stage_publication(job_dir, tmp_path / "recent", identity, recent_provenance)
    assert recent_published is not None
    recent_source = cache.BuildSource("build-recent", 14010, recent, "main", "", False)
    incompatible_identity = {**identity, "python_cache_tag": "cpython-313"}

    # ABI identity is the compatibility gate; the Omni merge-base need not match.
    assert cache.provenance_matches_source(recent_published, recent_source, identity, consumer)
    assert not cache.publication_matches(
        recent_published,
        incompatible_identity,
        ldd_ok=lambda _path: True,
    )
    assert not cache.provenance_matches_source(
        recent_published,
        recent_source,
        identity,
        _env(VLLM_OMNI_AITER_MHA_TRUSTED_COMMIT="not-a-sha"),
    )
    assert not cache.provenance_matches_source(
        recent_published,
        cache.BuildSource("build-pr", 14011, recent, "main", "99", False),
        identity,
        consumer,
    )


@pytest.mark.parametrize("release", ["release/v0.30.0", "release/v0.35.0rc1"])
def test_release_line_accepts_same_line_or_main_and_rejects_other_lines(tmp_path: Path, release: str) -> None:
    identity = _identity()
    trusted = "7" * 40
    job_dir = tmp_path / "job"
    job_dir.mkdir()
    _write_module(job_dir / cache.module_filename(), b"release-module")
    release_env = _env(
        BUILDKITE_BUILD_ID="build-release",
        BUILDKITE_BUILD_NUMBER="15000",
        BUILDKITE_COMMIT=trusted,
        BUILDKITE_BRANCH=release,
        BUILDKITE_PULL_REQUEST="false",
        VLLM_OMNI_AITER_MHA_TRUSTED_COMMIT="9" * 40,
    )
    provenance = cache.provenance_from_env(identity, release_env, checkout=trusted)
    assert provenance is not None
    published = cache.stage_publication(job_dir, tmp_path / "stage", identity, provenance)
    assert published is not None
    consumer = _env(
        BUILDKITE_BRANCH=release,
        BUILDKITE_PULL_REQUEST="false",
        BUILDKITE_COMMIT=HEAD,
        VLLM_OMNI_AITER_MHA_TRUSTED_COMMIT=trusted,
    )
    same_line = cache.BuildSource("build-release", 15000, trusted, release, "", False)
    other_line = cache.BuildSource("build-other", 15001, trusted, "release/v0.31.0", "", False)
    pull_request = cache.BuildSource("build-pr", 15002, trusted, release, "99", False)

    assert cache.provenance_matches_source(published, same_line, identity, consumer)
    assert not cache.provenance_matches_source(published, other_line, identity, consumer)
    assert not cache.provenance_matches_source(published, pull_request, identity, consumer)

    main_env = _env(
        BUILDKITE_BUILD_ID="build-main",
        BUILDKITE_BUILD_NUMBER="13999",
        BUILDKITE_COMMIT=trusted,
        BUILDKITE_BRANCH="main",
        BUILDKITE_PULL_REQUEST="false",
        VLLM_OMNI_AITER_MHA_TRUSTED_COMMIT="9" * 40,
    )
    main_provenance = cache.provenance_from_env(identity, main_env, checkout=trusted)
    assert main_provenance is not None
    main_published = cache.stage_publication(job_dir, tmp_path / "main-stage", identity, main_provenance)
    assert main_published is not None
    main_source = cache.BuildSource("build-main", 13999, trusted, "main", "", False)
    assert cache.provenance_matches_source(main_published, main_source, identity, consumer)


@pytest.mark.parametrize("release", ["release/v0.30.0", "release/v0.35.0rc1"])
def test_release_line_candidate_sources_query_release_line_then_main(release: str) -> None:
    trusted = "7" * 40
    requested: list[str] = []

    def fetch(url: str) -> str:
        requested.append(url)
        return ""

    cache.candidate_sources(
        _env(
            BUILDKITE_BRANCH=release,
            BUILDKITE_PULL_REQUEST="false",
            BUILDKITE_COMMIT=HEAD,
            VLLM_OMNI_AITER_MHA_TRUSTED_COMMIT=trusted,
        ),
        fetch=fetch,
    )

    def _exact_index(branch: str, commit: str) -> int:
        needle_branch = f"branch={branch.replace('/', '%2F')}"
        return next(i for i, url in enumerate(requested) if needle_branch in url and f"commit={commit}" in url)

    def _recent_index(branch: str) -> int:
        needle_branch = f"branch={branch.replace('/', '%2F')}"
        return next(i for i, url in enumerate(requested) if needle_branch in url and "commit=" not in url)

    assert _exact_index(release, trusted) < _exact_index("main", trusted)
    assert _exact_index("main", trusted) < _recent_index(release)
    assert _recent_index(release) < _recent_index("main")


@pytest.mark.parametrize("release", ["release/v0.30.0", "release/v0.35.0rc1"])
def test_release_line_pull_request_trusts_only_main(release: str) -> None:
    trusted = "7" * 40
    requested: list[str] = []

    def fetch(url: str) -> str:
        requested.append(url)
        return ""

    cache.candidate_sources(
        _env(
            BUILDKITE_BRANCH=release,
            BUILDKITE_PULL_REQUEST="123",
            BUILDKITE_COMMIT=HEAD,
            VLLM_OMNI_AITER_MHA_TRUSTED_COMMIT=trusted,
        ),
        fetch=fetch,
    )

    assert any("branch=main" in url and f"commit={trusted}" in url for url in requested)
    assert any("branch=main" in url and "commit=" not in url for url in requested)
    # Same-PR exact-checkout may still query the release-line head branch;
    # trusted and recent fallbacks must not.
    assert not any(f"branch={release.replace('/', '%2F')}" in url and f"commit={trusted}" in url for url in requested)
    assert not any(f"branch={release.replace('/', '%2F')}" in url and "commit=" not in url for url in requested)


def test_discovery_uses_server_metadata_and_excludes_the_current_build() -> None:
    listing = (
        '<a href="/vllm/vllm-omni-amd-ci/builds/14001">current</a>'
        '<a href="/vllm/vllm-omni-amd-ci/builds/14000">previous</a>'
    )

    def fetch(url: str) -> str:
        if "?" in url:
            return listing
        if url.endswith("/14001.json"):
            return json.dumps(_details(build_id="current", number=14001))
        if url.endswith("/14000.json"):
            return json.dumps(_details())
        raise AssertionError(url)

    sources = cache.discover_build_sources(
        branch="haic0:ci/amd-aiter-mha-cache",
        commit=HEAD,
        pull_request="8848",
        current_build_id="current",
        exact_checkout=True,
        fetch=fetch,
    )

    assert sources == [
        cache.BuildSource(
            "build-pr-8848",
            14000,
            HEAD,
            "haic0:ci/amd-aiter-mha-cache",
            "8848",
            True,
        )
    ]


def _publisher_job(**updates: object) -> dict[str, object]:
    job: dict[str, object] = {
        "id": "job-fa",
        "type": "script",
        "step_key": "amd-fa-aiter",
        "state": "finished",
        "exit_status": 0,
        "passed": True,
        "soft_failed": False,
        "retried_at": None,
    }
    job.update(updates)
    return job


def _same_build_fetch(
    jobs: dict[str, object],
    *,
    details: dict | None = None,
    listing: str | None = None,
):
    requested: list[str] = []
    build_details = details if details is not None else _details(build_id="current", number=14001)
    build_listing = listing
    if build_listing is None:
        build_listing = (
            '<a href="/vllm/vllm-omni-amd-ci/builds/14001">current</a>'
            '<a href="/vllm/vllm-omni-amd-ci/builds/14000">previous</a>'
        )

    def fetch(url: str) -> str:
        requested.append(url)
        if url.endswith("/14001/data/jobs"):
            return json.dumps(jobs)
        if url.endswith("/14001.json"):
            return json.dumps(build_details)
        if url.endswith("/14000.json"):
            return json.dumps(_details())
        if "?" in url:
            return build_listing
        return ""

    return requested, fetch


def test_candidate_sources_ignore_the_current_build_without_an_explicit_publisher() -> None:
    requested, fetch = _same_build_fetch({"has_next_page": False, "records": [_publisher_job()]})

    sources = cache.candidate_sources(
        _env(BUILDKITE_BUILD_ID="current", BUILDKITE_BUILD_NUMBER="14001"),
        fetch=fetch,
    )

    assert [source.build_id for source in sources] == ["build-pr-8848"]
    assert all(not source.job_id for source in sources)
    assert not any(url.endswith("/data/jobs") for url in requested)


def test_verified_same_build_publisher_is_tried_before_older_builds() -> None:
    requested, fetch = _same_build_fetch({"has_next_page": False, "records": [_publisher_job()]})

    sources = cache.candidate_sources(
        _env(
            BUILDKITE_BUILD_ID="current",
            BUILDKITE_BUILD_NUMBER="14001",
            VLLM_OMNI_AITER_MHA_SAME_BUILD_STEP="amd-fa-aiter",
        ),
        fetch=fetch,
    )

    assert sources[0] == cache.BuildSource(
        "current",
        14001,
        HEAD,
        "haic0:ci/amd-aiter-mha-cache",
        "8848",
        True,
        "job-fa",
    )
    assert [source.build_id for source in sources] == ["current", "build-pr-8848"]
    assert any(url.endswith("/14001/data/jobs") for url in requested)


@pytest.mark.parametrize(
    "jobs",
    [
        {"has_next_page": False, "records": [_publisher_job(state="running", exit_status=None, passed=False)]},
        {"has_next_page": False, "records": [_publisher_job(exit_status=1, passed=False)]},
        {"has_next_page": False, "records": [_publisher_job(soft_failed=True, passed=True, exit_status=1)]},
        {"has_next_page": False, "records": [_publisher_job(step_key="amd-build")]},
        {"has_next_page": False, "records": [_publisher_job(), _publisher_job(id="job-fa-retry")]},
        {"has_next_page": False, "records": [_publisher_job(retried_at="2026-10-26T00:00:00Z")]},
        {"has_next_page": True, "records": [_publisher_job()]},
        {"records": [_publisher_job()]},
    ],
)
def test_same_build_publisher_is_ignored_unless_one_job_passed(jobs: dict[str, object]) -> None:
    _requested, fetch = _same_build_fetch(jobs)

    sources = cache.candidate_sources(
        _env(
            BUILDKITE_BUILD_ID="current",
            BUILDKITE_BUILD_NUMBER="14001",
            VLLM_OMNI_AITER_MHA_SAME_BUILD_STEP="amd-fa-aiter",
        ),
        fetch=fetch,
    )

    assert [source.build_id for source in sources] == ["build-pr-8848"]


def test_same_build_source_rejects_a_forged_build_identity() -> None:
    forged = _details(build_id="current", number=14001)
    forged["project"]["provider"]["url"] = "https://github.com/example/vllm-omni"
    _requested, fetch = _same_build_fetch(
        {"has_next_page": False, "records": [_publisher_job()]},
        details=forged,
    )

    sources = cache.candidate_sources(
        _env(
            BUILDKITE_BUILD_ID="current",
            BUILDKITE_BUILD_NUMBER="14001",
            VLLM_OMNI_AITER_MHA_SAME_BUILD_STEP="amd-fa-aiter",
        ),
        fetch=fetch,
    )

    assert [source.build_id for source in sources] == ["build-pr-8848"]


def test_discover_recent_branch_sources_skips_prs_and_current_build() -> None:
    recent = "a" * 40
    listing = (
        '<a href="/vllm/vllm-omni-amd-ci/builds/14021">current</a>'
        '<a href="/vllm/vllm-omni-amd-ci/builds/14020">pr</a>'
        '<a href="/vllm/vllm-omni-amd-ci/builds/14019">main</a>'
    )

    def fetch(url: str) -> str:
        if "?" in url:
            assert "branch=main" in url
            assert "commit=" not in url
            return listing
        if url.endswith("/14021.json"):
            return json.dumps(_details(build_id="current", number=14021, commit=recent, branch="main", pull_request=""))
        if url.endswith("/14020.json"):
            return json.dumps(
                _details(build_id="build-pr", number=14020, commit=HEAD, branch="main", pull_request="99")
            )
        if url.endswith("/14019.json"):
            return json.dumps(
                _details(build_id="build-main", number=14019, commit=recent, branch="main", pull_request="")
            )
        raise AssertionError(url)

    sources = cache.discover_recent_branch_sources(
        branch="main",
        current_build_id="current",
        fetch=fetch,
    )

    assert sources == [cache.BuildSource("build-main", 14019, recent, "main", "", False)]


def test_query_failure_does_not_log_request_url_or_parent_commit(
    capsys: pytest.CaptureFixture[str],
) -> None:
    marker = "a" * 40
    secret = "secret-token"
    branch = f"main-{secret}"

    def fetch(url: str) -> str:
        raise urllib.error.URLError(f"http://user:{secret}@{url}")

    recent = cache.discover_recent_branch_sources(
        branch=branch,
        current_build_id="current",
        fetch=fetch,
    )
    sources = cache.candidate_sources(
        _env(VLLM_OMNI_AITER_MHA_TRUSTED_COMMIT=marker),
        fetch=fetch,
    )

    assert recent == []
    assert sources == []
    captured = capsys.readouterr()
    assert marker not in captured.err
    assert secret not in captured.err
    assert "http://" not in captured.err
    assert "could not query exact Buildkite artifact candidates" in captured.err
    assert "could not query recent trusted-branch Buildkite builds" in captured.err


def test_candidate_sources_queries_the_pr_head_not_the_test_merge_commit() -> None:
    requested: list[str] = []

    def fetch(url: str) -> str:
        requested.append(url)
        if url.endswith("/14000.json"):
            return json.dumps(_details())
        if f"commit={HEAD}" in url:
            return '<a href="/vllm/vllm-omni-amd-ci/builds/14000">previous</a>'
        return ""

    sources = cache.candidate_sources(_env(BUILDKITE_BUILD_ID="current"), fetch=fetch)

    assert [source.number for source in sources] == [14000]
    assert any(f"commit={HEAD}" in url for url in requested)
    assert not any(f"commit={CHECKOUT}" in url for url in requested)


def test_discovery_rejects_forged_branch_pr_and_provider_metadata() -> None:
    listing = "".join(f'<a href="/vllm/vllm-omni-amd-ci/builds/{number}">build</a>' for number in (1, 2, 3))
    details = {
        1: _details(number=1, branch="main"),
        2: _details(number=2, pull_request="9999"),
        3: _details(number=3),
    }
    details[3]["project"]["provider"]["url"] = "https://github.com/example/vllm-omni"

    def fetch(url: str) -> str:
        if "?" in url:
            return listing
        number = int(url.removesuffix(".json").rsplit("/", 1)[-1])
        return json.dumps(details[number])

    assert not cache.discover_build_sources(
        branch="haic0:ci/amd-aiter-mha-cache",
        commit=HEAD,
        pull_request="8848",
        current_build_id="current",
        exact_checkout=True,
        fetch=fetch,
    )


def test_download_restores_only_the_verified_build_artifact(tmp_path: Path) -> None:
    identity = _identity()
    compiled = tmp_path / "compiled"
    compiled.mkdir()
    _write_module(compiled / cache.module_filename(), b"compiled-module")
    source_root = tmp_path / "source"
    assert cache.stage_publication(compiled, source_root, identity, _provenance(identity)) is not None

    def runner(command: list[str], **_kwargs) -> subprocess.CompletedProcess[str]:
        destination = Path(command[4])
        shutil.copytree(source_root / cache.CACHE_DIRNAME, destination / cache.CACHE_DIRNAME)
        return subprocess.CompletedProcess(command, 0, "", "")

    source = cache.BuildSource(
        "build-pr-8848",
        14000,
        HEAD,
        "haic0:ci/amd-aiter-mha-cache",
        "8848",
        True,
    )
    restored = tmp_path / "restored"
    restored.mkdir()

    assert cache.download_from_source(
        source,
        restored,
        identity,
        _env(),
        runner=runner,
        current_checkout=CHECKOUT,
        ldd_ok=lambda _path: True,
    )
    assert (restored / cache.module_filename()).read_bytes().startswith(b"compiled-module")


def test_same_build_download_requires_the_publisher_job(tmp_path: Path) -> None:
    identity = _identity()
    compiled = tmp_path / "compiled"
    compiled.mkdir()
    _write_module(compiled / cache.module_filename(), b"same-build-module")
    source_root = tmp_path / "source"
    provenance = _provenance(
        identity,
        BUILDKITE_BUILD_ID="current",
        BUILDKITE_BUILD_NUMBER="14001",
        BUILDKITE_JOB_ID="job-fa",
    )
    assert cache.stage_publication(compiled, source_root, identity, provenance) is not None
    commands: list[list[str]] = []

    def runner(command: list[str], **_kwargs) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        destination = Path(command[4])
        shutil.copytree(source_root / cache.CACHE_DIRNAME, destination / cache.CACHE_DIRNAME)
        return subprocess.CompletedProcess(command, 0, "", "")

    consumer = _env(BUILDKITE_BUILD_ID="current", BUILDKITE_BUILD_NUMBER="14001")
    publisher = cache.BuildSource(
        "current",
        14001,
        HEAD,
        "haic0:ci/amd-aiter-mha-cache",
        "8848",
        True,
        "job-fa",
    )
    restored = tmp_path / "restored"
    restored.mkdir()

    assert cache.download_from_source(
        publisher,
        restored,
        identity,
        consumer,
        runner=runner,
        current_checkout=CHECKOUT,
        ldd_ok=lambda _path: True,
    )
    assert commands[0][-4:] == ["--build", "current", "--step", "job-fa"]
    assert (restored / cache.module_filename()).read_bytes().startswith(b"same-build-module")

    other_job = cache.BuildSource(
        "current",
        14001,
        HEAD,
        "haic0:ci/amd-aiter-mha-cache",
        "8848",
        True,
        "job-other",
    )
    rejected = tmp_path / "rejected"
    rejected.mkdir()
    assert not cache.download_from_source(
        other_job,
        rejected,
        identity,
        consumer,
        runner=runner,
        current_checkout=CHECKOUT,
        ldd_ok=lambda _path: True,
    )
    assert commands[1][-2:] == ["--step", "job-other"]
    assert not (rejected / cache.module_filename()).exists()


def test_upload_targets_only_the_current_build_scoped_artifact(tmp_path: Path) -> None:
    calls: list[tuple[list[str], Path]] = []

    def runner(command: list[str], **kwargs) -> subprocess.CompletedProcess[str]:
        calls.append((command, kwargs["cwd"]))
        return subprocess.CompletedProcess(command, 0, "", "")

    assert cache.upload_publication(tmp_path, _identity(), runner=runner)
    command, cwd = calls[0]
    assert command[:3] == ["buildkite-agent", "artifact", "upload"]
    assert command[3] == f"{cache.artifact_prefix(_identity()).as_posix()}/*"
    assert "--step" not in command
    assert "--build" not in command
    assert cwd == tmp_path


def test_seed_skips_the_cached_mha_module(tmp_path: Path) -> None:
    jit_dir = tmp_path / "jit"
    job_dir = tmp_path / "job"
    jit_dir.mkdir()
    job_dir.mkdir()
    (jit_dir / "module_aiter_core.so").write_bytes(b"core")
    _write_module(jit_dir / cache.module_filename(), b"image-copy")

    cache.seed_prebuilt_modules(job_dir, jit_dir)

    assert (job_dir / "module_aiter_core.so").read_bytes() == b"core"
    assert not (job_dir / cache.module_filename()).exists()


def test_prepare_exports_only_a_job_local_directory(monkeypatch, capsys) -> None:
    monkeypatch.setenv("BUILDKITE_JOB_ID", "unit.job/1")
    monkeypatch.setattr(cache, "installed_jit_dir", lambda: None)
    monkeypatch.setattr(cache, "collect_identity", lambda: None)

    assert cache.prepare() == 0
    captured = capsys.readouterr()
    assert "export AITER_JIT_DIR=/tmp/vllm-omni-aiter-mha-unit.job_1\n" in captured.out
    assert "export GPU_ARCHS=gfx942\n" in captured.out
    assert "VLLM_OMNI_AITER_MHA_JOB_DIR" in captured.out
    assert "HF_HOME" not in captured.out
    assert "STORE" not in captured.out
