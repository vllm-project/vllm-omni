# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU-only NPU image source, package and Buildkite handoff checks."""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

ROOT = Path(__file__).resolve().parents[2]
RUNNER = "a" * 40
DIGEST = "sha256:" + "b" * 64
BASE = "lmsysorg/sglang:v0.5.23-cann9.1.0-a3@" + DIGEST


@pytest.fixture
def builder():
    path = ROOT / ".buildkite/npu/scripts/comparison_image.py"
    spec = importlib.util.spec_from_file_location("npu_builder", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def upstream(builder, tmp_path):
    checkout = tmp_path / "upstream-repository"
    for name in (*builder.RECIPES, *builder.SOURCE_FILES):
        path = checkout / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name + "\n")
    (checkout / "docker/npu.Dockerfile").write_text("ARG SGLANG_IMAGE\nFROM ${SGLANG_IMAGE}\n")
    (checkout / "pyproject_npu.toml").write_text(
        f'[tool.sglang-omni.npu]\nsglang-version = "0.5.23"\nbase-image-a3 = "{BASE}"\n'
    )
    return checkout


def test_native_manifest_and_installed_source(builder, upstream, tmp_path, monkeypatch):
    source = builder.source_lock(
        upstream, {"build_id": "id", "runner_commit": RUNNER, "sglang_omni_revision": "c" * 40}
    )
    assert (source["sglang_base_image"], source["sglang_version"], source["cann_version"]) == (BASE, "0.5.23", "9.1.0")
    assert set(source["upstream_recipe_sha256"]) == set(builder.RECIPES)
    versions = {
        "sglang": "0.5.23.post1",
        "sglang-omni": "0.2.0",
        "torch": "2.11.0+cpu",
        "torch_npu": "2.11.0",
        "triton-ascend": "1",
        "sgl-kernel-npu": "1",
    }
    monkeypatch.setattr(
        builder.metadata,
        "distributions",
        lambda: [SimpleNamespace(metadata={"Name": name}, version=version) for name, version in versions.items()],
    )
    site = tmp_path / "site-packages"
    shutil.copytree(upstream / "sglang_omni", site / "sglang_omni")
    info = site / "sglang_omni-0.2.0.dist-info"
    info.mkdir()
    (info / "RECORD").write_text("".join(f"{name},,\n" for name in builder.SOURCE_FILES))
    omni = builder.metadata.PathDistribution(info)
    monkeypatch.setattr(builder.metadata, "distribution", lambda name: omni)
    evidence = builder.installation(source, upstream)
    assert evidence["installed_packages"]["torch-npu"] == "2.11.0"
    assert evidence["installed_source_files"] == source["source_files_sha256"]
    assert evidence["verified_python_module_count"] == len(builder.SOURCE_FILES)
    (site / builder.SOURCE_FILES[-1]).write_text("different\n")
    with pytest.raises(ValueError, match="module differs from upstream"):
        builder.installation(source, upstream)
    versions["sglang"] = "0.5.24"
    with pytest.raises(ValueError, match="declared NPU release"):
        builder.installation(source, upstream)


def test_append_layer_installs_formal_client_packages():
    text = (ROOT / "docker/Dockerfile.comparison-npu").read_text()
    installed = text.index("python -I /run/comparison/comparison_image.py --installed")
    install = text.index("python -m pip install --upgrade-strategy only-if-needed")
    assert installed < install
    for package in ("watchfiles", "pydantic-settings", "ijson", "pytest-asyncio", "pytest-timeout"):
        assert package in text
    assert "prometheus-fastapi-instrumentator" not in text
    assert "numpy>=1.26,<1.27" in text
    assert "scipy>=1.13,<1.14" in text


@pytest.mark.parametrize(
    "replacement",
    ["lmsysorg/sglang:latest", BASE.replace("-a3", "-950"), BASE[:-1], BASE.replace("v0.5.23", "v0.5.22")],
)
def test_reject_base_with_wrong_identity(builder, upstream, replacement):
    manifest = upstream / "pyproject_npu.toml"
    manifest.write_text(manifest.read_text().replace(BASE, replacement))
    with pytest.raises(ValueError):
        builder.source_lock(upstream, {})


def test_retry_frozen_source_native_recipe_and_digest_handoff(builder, upstream, tmp_path, monkeypatch):
    subprocess.run(["git", "init", "-qb", "main", str(upstream)], check=True)
    git = ["git", "-C", str(upstream)]
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run(
        [*git, "-c", "user.name=CI", "-c", "user.email=ci@example.invalid", "commit", "-qm", "fixture"], check=True
    )
    revision = builder.output(*git, "rev-parse", "HEAD")
    monkeypatch.setenv("BUILDKITE_BUILD_ID", "build-id")
    monkeypatch.setenv("BACKEND_COMPARISON_COMMIT", RUNNER)
    monkeypatch.setattr(builder, "REPO", upstream.as_uri())
    monkeypatch.setattr(builder, "RESULTS", tmp_path / "results")
    original_run = builder.run
    original_output = builder.output
    stored: dict[str, dict] = {}
    resolutions, builds, handoffs = [], [], []
    monkeypatch.setattr(builder, "get_record", stored.get)
    monkeypatch.setattr(builder, "set_record", stored.__setitem__)

    def output(*args):
        if args == ("git", "rev-parse", "HEAD"):
            return RUNNER
        if args[:2] == ("git", "ls-remote"):
            resolutions.append(args)
        return original_output(*args)

    def run(*args):
        if args[0] == "git":
            return original_run(*args)
        if args[0] == "buildctl":
            builds.append(args)
            assert f"build-arg:SGLANG_IMAGE={BASE}" in args
            assert f"type=registry,ref={builder.IMAGE}:build-cache-a3" in args
            assert f"type=image,name={builder.IMAGE}:a3-build-id-{RUNNER[:12]}-{revision[:12]},push=true" in args
            recipe = (
                Path(next(a.removeprefix("dockerfile=") for a in args if a.startswith("dockerfile="))) / "Dockerfile"
            )
            assert recipe.read_bytes().startswith((upstream / "docker/npu.Dockerfile").read_bytes())
            evidence = Path(next(a.removeprefix("evidence=") for a in args if a.startswith("evidence=")))
            assert json.loads((evidence / "source.json").read_text())["sglang_omni_revision"] == revision
            assert b"python -I /run/comparison/comparison_image.py --installed" in recipe.read_bytes()
            if len(builds) == 1:
                raise subprocess.CalledProcessError(1, "buildctl")
            Path(args[args.index("--metadata-file") + 1]).write_text(json.dumps({"containerimage.digest": DIGEST}))
        elif args[:3] == ("buildkite-agent", "meta-data", "set"):
            handoffs.append(args[-1])

    monkeypatch.setattr(builder, "output", output)
    monkeypatch.setattr(builder, "run", run)
    with pytest.raises(subprocess.CalledProcessError):
        builder.main()
    subprocess.run(
        [
            *git,
            "-c",
            "user.name=CI",
            "-c",
            "user.email=ci@example.invalid",
            "commit",
            "--allow-empty",
            "-qm",
            "new main",
        ],
        check=True,
    )
    builder.main()
    builder.main()
    assert len(resolutions) == 1 and len(builds) == 2
    assert handoffs == [f"{builder.IMAGE}@{DIGEST}"] * 2
    lock = json.loads((builder.RESULTS / "comparison-npu-image.json").read_text())
    assert lock["image_reference"] == handoffs[-1] and lock["sglang_omni_revision"] == revision
    stored["comparison-npu-image"]["image_reference"] = "registry/image:latest"
    with pytest.raises(ValueError, match="immutable comparison image"):
        builder.main()
