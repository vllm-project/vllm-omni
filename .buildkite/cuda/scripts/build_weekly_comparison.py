# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Freeze one upstream main snapshot, build it on CPU, then upload weekly GPU jobs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
import urllib.request
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

REPOSITORY = "https://github.com/sgl-project/sglang-omni.git"
IMAGE_REPOSITORY = "public.ecr.aws/q9t5s3a7/vllm-ci-test-repo"
# Distinct from official CUDA CI's deps-cache-<hash> on the same registry.
WEEKLY_CACHE_TAG = "weekly-sglang-omni-build-cache"
BUILDER_NAME = "vllm-omni-weekly-comparison-builder"
RESOLUTION_KEY = "comparison-upstream-revision"
SOURCE_KEY = "comparison-source-lock"
ENVIRONMENT_KEY = "comparison-environment-lock"
LOCK_PATH = Path("tests/dfx/perf/results/comparison-environment.json")
SOURCE_PATH = Path("tests/dfx/perf/results/comparison-source.json")


def output(*command: str) -> str:
    return subprocess.check_output(command, text=True).strip()


def run(*command: str) -> None:
    subprocess.run(command, check=True)


def metadata(key: str) -> dict | None:
    result = subprocess.run(["buildkite-agent", "meta-data", "exists", key], check=False)
    if result.returncode == 100:
        return None
    result.check_returncode()
    return json.loads(output("buildkite-agent", "meta-data", "get", key))


def save_metadata(key: str, value: dict) -> None:
    run("buildkite-agent", "meta-data", "set", key, json.dumps(value, sort_keys=True))


def write_artifact(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    run("buildkite-agent", "artifact", "upload", str(path))


def snapshot_file(revision: str, path: str) -> str:
    url = f"https://raw.githubusercontent.com/sgl-project/sglang-omni/{revision}/{path}"
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read().decode()


def resolve_main() -> str:
    revision, ref = output("git", "ls-remote", REPOSITORY, "refs/heads/main").split()
    if ref != "refs/heads/main" or len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
        raise ValueError("Upstream main did not resolve to a full commit SHA")
    return revision


def source_lock(build_id: str, runner_commit: str, revision: str) -> dict:
    pyproject = snapshot_file(revision, "pyproject.toml")
    project = tomllib.loads(pyproject)
    dockerfile = snapshot_file(revision, "docker/Dockerfile")
    arguments = dict(
        line.removeprefix("ARG ").split("=", 1)
        for line in dockerfile.splitlines()
        if line.startswith("ARG ") and "=" in line
    )
    base = arguments["SGLANG_IMAGE"]
    if "@sha256:" not in base or len(base.rsplit("@sha256:", 1)[1]) != 64:
        raise ValueError("Upstream Dockerfile must declare an immutable SGLang base image")
    dependencies = project["project"]["dependencies"]
    (sglang_requirement,) = [requirement for requirement in dependencies if requirement.startswith("sglang==")]
    return {
        "schema_version": 1,
        "build_id": build_id,
        "source_identity": {
            "pipeline_slug": os.environ["BUILDKITE_PIPELINE_SLUG"],
            "build_number": os.environ["BUILDKITE_BUILD_NUMBER"],
        },
        "upstream_pyproject_sha256": hashlib.sha256(pyproject.encode()).hexdigest(),
        "upstream_dockerfile_sha256": hashlib.sha256(dockerfile.encode()).hexdigest(),
        "runner_commit": runner_commit,
        "sglang_omni_revision": revision,
        "upstream_dependencies": dependencies,
        "sglang_requirement": sglang_requirement,
        "sglang_base_image": base,
        "ucx_commit": arguments["UCX_COMMIT"],
        "upstream_uv_overrides": project.get("tool", {}).get("uv", {}).get("override-dependencies", []),
        "image_tag": f"{IMAGE_REPOSITORY}:weekly-{build_id}-{runner_commit[:12]}-{revision[:12]}",
    }


def ensure_builder() -> None:
    """Use a container builder so registry cache export works. The login already happened."""
    inspected = subprocess.run(
        ["docker", "buildx", "inspect", BUILDER_NAME],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if inspected.returncode != 0:
        run("docker", "buildx", "create", "--name", BUILDER_NAME, "--driver", "docker-container")
    run("docker", "buildx", "use", BUILDER_NAME)


def declared_sglang_version(source: dict) -> str:
    return source["sglang_requirement"].split(";", 1)[0].removeprefix("sglang==").strip()


def _image_build_command(
    source: dict, *, output_spec: str, target: str, metadata_file: Path | None, export_cache: bool
) -> tuple[str, ...]:
    """Build with the container builder. The image output pushes; it does not --load."""
    cache = f"{IMAGE_REPOSITORY}:{WEEKLY_CACHE_TAG}"
    command = [
        "docker",
        "buildx",
        "build",
        "--progress=plain",
        "--file",
        "docker/Dockerfile.other",
        "--target",
        target,
        "--build-arg",
        f"SGLANG_OMNI_COMMIT={source['sglang_omni_revision']}",
        "--build-arg",
        f"SGLANG_BASE_IMAGE={source['sglang_base_image']}",
        "--build-arg",
        f"UCX_COMMIT={source['ucx_commit']}",
        "--build-arg",
        f"SGLANG_VERSION={declared_sglang_version(source)}",
        "--cache-from",
        f"type=registry,ref={cache}",
    ]
    if export_cache:
        # mode=min on comparison-deps records that stage's image layers only.
        # The runtime image's post-COPY client venv is not part of this stage,
        # so it is pushed with the image and not written again as registry cache.
        command.extend(
            [
                "--cache-to",
                f"type=registry,ref={cache},mode=min,compression=zstd,ignore-error=true",
            ]
        )
    if metadata_file is not None:
        command.extend(["--metadata-file", str(metadata_file)])
    command.extend(["--output", output_spec, "."])
    return tuple(command)


def _validate_evidence(source: dict, evidence: dict) -> None:
    packages = evidence["installed_packages"]
    required = {"sglang", "sglang-omni", "torch", "diffusers"}
    if not required <= packages["sglang"].keys():
        raise ValueError(f"Backend package inventory lacks {sorted(required - packages['sglang'].keys())}")
    if packages["sglang"]["sglang"] != declared_sglang_version(source):
        raise ValueError("Installed SGLang version does not match the upstream dependency declaration")
    installation = evidence["sglang_omni_installation"]
    if installation.get("vcs_info", {}).get("commit_id") != source["sglang_omni_revision"]:
        raise ValueError("Installed SGLang-Omni commit does not match the frozen upstream snapshot")


def _image_digest(metadata_path: Path) -> str:
    digest = json.loads(metadata_path.read_text())["containerimage.digest"]
    if not isinstance(digest, str) or not digest.startswith("sha256:"):
        raise ValueError("Missing BuildKit SHA-256 image digest")
    hex_digest = digest.removeprefix("sha256:")
    if len(hex_digest) != 64 or any(character not in "0123456789abcdef" for character in hex_digest):
        raise ValueError("Missing BuildKit SHA-256 image digest")
    return digest


def build_environment(source: dict) -> dict:
    tag = source["image_tag"]
    ensure_builder()
    # Export one JSON file from the builder cache, validate it, then push.
    # A full docker pull of the pushed image is not required for the digest or the inventory.
    with tempfile.TemporaryDirectory(prefix="weekly-comparison-") as temporary:
        root = Path(temporary)
        evidence_dir = root / "evidence"
        metadata_path = root / "metadata.json"
        run(
            *_image_build_command(
                source,
                output_spec=f"type=local,dest={evidence_dir}",
                target="comparison-evidence",
                metadata_file=None,
                export_cache=False,
            )
        )
        evidence = json.loads((evidence_dir / "evidence.json").read_text())
        _validate_evidence(source, evidence)
        run(
            *_image_build_command(
                source,
                output_spec=f"type=image,name={tag},push=true",
                target="runtime",
                metadata_file=metadata_path,
                export_cache=False,
            )
        )
        # The runtime build already ran these layers in this builder. Exporting
        # them here overwrites the weekly cache ref with the reusable prefix.
        run(
            *_image_build_command(
                source,
                output_spec="type=cacheonly",
                target="comparison-deps",
                metadata_file=None,
                export_cache=True,
            )
        )
        digest = _image_digest(metadata_path)
    reference = f"{IMAGE_REPOSITORY}@{digest}"
    return {
        **source,
        "image_reference": reference,
        "image_digest": digest,
        "installed_packages": evidence["installed_packages"],
        "sglang_omni_installation": evidence["sglang_omni_installation"],
        "sglang_installation": evidence["sglang_installation"],
        "runtime_source_files": evidence["runtime_source_files"],
        "compatibility_patches": evidence["compatibility_patches"],
    }


def main(only_models: str | None = None) -> None:
    build_id = os.environ["BUILDKITE_BUILD_ID"]
    runner_commit = os.environ["BACKEND_COMPARISON_COMMIT"]
    if output("git", "rev-parse", "HEAD") != runner_commit:
        raise ValueError("Checkout does not match the comparison runner commit")
    source = metadata(SOURCE_KEY)
    if source is None:
        resolution = metadata(RESOLUTION_KEY)
        if resolution is None:
            resolution = {
                "build_id": build_id,
                "runner_commit": runner_commit,
                "sglang_omni_revision": resolve_main(),
            }
            # Freeze the successful main lookup before HTTP reads: a transient
            # snapshot download failure must not select a newer SHA on retry.
            save_metadata(RESOLUTION_KEY, resolution)
        if (resolution["build_id"], resolution["runner_commit"]) != (build_id, runner_commit):
            raise ValueError("Resolved upstream revision does not belong to this build and checkout")
        source = source_lock(build_id, runner_commit, resolution["sglang_omni_revision"])
        save_metadata(SOURCE_KEY, source)
    if (source["build_id"], source["runner_commit"]) != (build_id, runner_commit):
        raise ValueError("Source lock does not belong to this build and checkout")
    write_artifact(SOURCE_PATH, source)
    environment = metadata(ENVIRONMENT_KEY)
    if environment is None:
        environment = build_environment(source)
        save_metadata(ENVIRONMENT_KEY, environment)
    if any(environment[key] != value for key, value in source.items()):
        raise ValueError("Environment lock does not match the frozen source")
    write_artifact(LOCK_PATH, environment)
    command = [
        "python3",
        ".buildkite/cuda/scripts/comparison_smoke_pipeline.py",
        "--weekly",
        "--environment-lock",
        str(LOCK_PATH),
    ]
    if only_models is not None:
        command.extend(["--only-models", only_models])
    pipeline = output(*command)
    subprocess.run(["buildkite-agent", "pipeline", "upload"], input=pipeline, text=True, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only-models", help="Validated weekly model subset from the upload step")
    main(parser.parse_args().only_models)
