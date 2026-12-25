# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Build the Ascend A3 smoke image from a build-scoped SGLang-Omni snapshot."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from importlib import metadata
from pathlib import Path

REPO = "https://github.com/sgl-project/sglang-omni.git"
IMAGE = "swr.cn-southwest-2.myhuaweicloud.com/modelfoundry/sglang-omni-comparison-npu"
OFFICIAL_SGLANG_IMAGE = "lmsysorg/sglang"
NJU_SGLANG_MIRROR = "quay.nju.edu.cn/ascend/sglang"
# Same indexes as the NPU CI recipe: Huawei Cloud for PyPI, Ascend CANN for extras.
PYPI_INDEX_URL = "https://mirrors.huaweicloud.com/repository/pypi/simple"
PYPI_EXTRA_INDEX_URL = "https://ascend.devcloud.huaweicloud.com/cann/pypi/simple"
PYPI_ENV = (f"ENV PIP_EXTRA_INDEX_URL={PYPI_EXTRA_INDEX_URL} \\\n    PIP_DEFAULT_TIMEOUT=60\n").encode()
# Jammy removed libsndfile1 1.0.31-2ubuntu0.3 on 2026-12-08.
# install_npu.sh still defaults to it and reads LIBSNDFILE_VERSION.
# Its ffmpeg and sox defaults still match jammy-updates and jammy-security.
LIBSNDFILE_VERSION = "1.0.31-2ubuntu0.4"
LIBSNDFILE_ENV = f"ENV LIBSNDFILE_VERSION={LIBSNDFILE_VERSION}\n".encode()
# SWR cache on the comparison repository. Official NPU CI uses
# vllm-omni-ci-npu:build-cache-a3 and must not be written here.
CACHE_TAG = "comparison-build-cache-a3"
_SYNTAX_DIRECTIVE = re.compile(rb"^[ \t]*#[ \t]*syntax[ \t]*=", re.IGNORECASE)
RESULTS = Path("tests/dfx/perf/results")
INSTALLATION = Path("/opt/comparison-npu-installation.json")
RECIPES = ("pyproject_npu.toml", "docker/npu.Dockerfile", "scripts/npu/config.py", "scripts/npu/install_npu.sh")
SOURCE_FILES = (
    "sglang_omni/__init__.py",
    "sglang_omni/models/minicpm_o/native_config.py",
    "sglang_omni/models/minicpm_o/bootstrap.py",
    "sglang_omni/models/minicpm_o/talker_model_runner.py",
    "sglang_omni/models/minicpm_o/talker_session.py",
)


def vllm_omni_root() -> Path:
    """Checkout root for the host build.

    The image runs this file from ``/run/comparison/comparison_image.py``.
    That mount is only three levels deep, so this walk must not run at import.
    ``--installed`` does not need the checkout; only the host ``buildctl``
    context does.
    """
    return Path(__file__).resolve().parents[3]


def output(*args: str) -> str:
    return subprocess.check_output(args, text=True).strip()


def run(*args: str) -> None:
    if args[0] != "buildctl":
        subprocess.run(args, check=True)
        return

    # Keep build progress visible. Only the final push error can trigger a retry,
    # even if a cache upload or an earlier Dockerfile step logged network errors.
    metadata_file = Path(args[args.index("--metadata-file") + 1])
    for delay in (0, 10, 30):
        if delay:
            if "--export-cache" in args:
                index = args.index("--export-cache")
                args = args[:index] + args[index + 2 :]
            print(f"Retrying SWR image push in {delay}s without cache export", file=sys.stderr, flush=True)
            time.sleep(delay)
            metadata_file.unlink(missing_ok=True)

        push_error = ""
        with subprocess.Popen(args, stderr=subprocess.PIPE, text=True, errors="replace") as process:
            assert process.stderr is not None
            for line in process.stderr:
                print(line, end="", file=sys.stderr, flush=True)
                if line.startswith("error: failed to solve: "):
                    push_error = line.removeprefix("error: failed to solve: ").lower()
            status = process.wait()
        if status == 0:
            return
        if not push_error.startswith(f"failed to push {IMAGE}:") or not any(
            reason in push_error
            for reason in (
                "invalid digest",
                "use of closed network connection",
                "connection reset by peer",
                "i/o timeout",
            )
        ):
            break
    raise subprocess.CalledProcessError(status, args)


def upload(name: str, data: dict) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / name
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    run("buildkite-agent", "artifact", "upload", str(path))


def check_hex(value: str, length: int) -> str:
    if len(value) != length or any(c not in "0123456789abcdef" for c in value):
        raise ValueError(f"Expected a lowercase {length}-character hex identifier")
    return value


def checksum(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_lock(checkout: Path, resolution: dict) -> dict:
    if sys.version_info >= (3, 11):
        import tomllib
    else:
        import tomli as tomllib

    dockerfile = (checkout / "docker/npu.Dockerfile").read_text().splitlines()
    stages = [line.strip() for line in dockerfile if line.lstrip().upper().startswith("FROM ")]
    if stages != ["FROM ${SGLANG_IMAGE}"] or "ARG SGLANG_IMAGE" not in dockerfile:
        raise ValueError("The upstream NPU recipe must build from the selected SGLANG_IMAGE")
    project = tomllib.loads((checkout / "pyproject_npu.toml").read_text())
    stack = project["tool"]["sglang-omni"]["npu"]
    version = stack["sglang-version"]
    base = stack["base-image-a3"]
    image, separator, digest = base.partition("@sha256:")
    tag = image.rsplit(":", 1)[-1]
    prefix = f"v{version}-cann"
    if not separator or not tag.startswith(prefix) or not tag.endswith("-a3"):
        raise ValueError("Expected the declared SGLang release and a digest-pinned A3 base image")
    check_hex(digest, 64)
    cann_version = tag.removeprefix(prefix).removesuffix("-a3")
    if len(cann_version.split(".")) != 3 or not all(part.isdigit() for part in cann_version.split(".")):
        raise ValueError("Expected a CANN release in the A3 base image tag")
    return {
        **resolution,
        "sglang_version": version,
        "cann_version": cann_version,
        "sglang_base_image": base,
        "upstream_recipe_sha256": {name: checksum(checkout / name) for name in RECIPES},
        "source_files_sha256": {name: checksum(checkout / name) for name in SOURCE_FILES},
        "image_tag": f"{IMAGE}:a3-{resolution['build_id']}-{resolution['runner_commit'][:12]}-"
        f"{resolution['sglang_omni_revision'][:12]}",
    }


def installation(source: dict, checkout: Path) -> dict:
    from packaging.version import Version

    packages = {d.metadata["Name"].lower().replace("_", "-"): d.version for d in metadata.distributions()}
    required = {"sglang", "sglang-omni", "torch", "torch-npu", "triton-ascend", "sgl-kernel-npu"}
    if missing := required - packages.keys():
        raise ValueError(f"Incomplete installed NPU stack: {sorted(missing)}")
    if Version(packages["sglang"]).release[:3] != Version(source["sglang_version"]).release:
        raise ValueError("Installed SGLang differs from the declared NPU release")
    if Version(packages["torch"]).release[:2] != Version(packages["torch-npu"]).release[:2]:
        raise ValueError("Installed torch and torch-npu major/minor releases differ")
    omni = metadata.distribution("sglang-omni")
    verified = {}
    for path in omni.files or ():
        if path.parts[0] == "sglang_omni" and path.suffix == ".py":
            digest = hashlib.sha256(path.read_binary()).hexdigest()
            if digest != checksum(checkout / path):
                raise ValueError(f"Installed SGLang-Omni module differs from upstream: {path}")
            verified[str(path)] = digest
    actual = {name: verified.get(name) for name in source["source_files_sha256"]}
    if actual != source["source_files_sha256"]:
        raise ValueError("Installed SGLang-Omni files differ from the frozen Git source")
    return {
        **source,
        "installed_packages": packages,
        "installed_source_files": actual,
        "verified_python_module_count": len(verified),
        "verified_python_modules_sha256": hashlib.sha256(json.dumps(verified, sort_keys=True).encode()).hexdigest(),
    }


def nju_sglang_pull(pin: str) -> str:
    """Pull the official A3 pin from the NJU quay mirror. The lock stays on Docker Hub."""
    image, separator, digest = pin.partition("@sha256:")
    name, colon, tag = image.rpartition(":")
    if separator != "@sha256:" or colon != ":" or name != OFFICIAL_SGLANG_IMAGE or not tag.endswith("-a3"):
        raise ValueError("Refusing to rewrite a base image that is not a digest-pinned lmsysorg/sglang A3 pin")
    check_hex(digest, 64)
    return f"{NJU_SGLANG_MIRROR}:{tag}@sha256:{digest}"


def strip_frontend_syntax(dockerfile: bytes) -> bytes:
    """Drop syntax directives so remote BuildKit keeps --frontend dockerfile.v0."""
    return b"".join(line for line in dockerfile.splitlines(keepends=True) if not _SYNTAX_DIRECTIVE.match(line))


def with_comparison_pypi_env(dockerfile: bytes) -> bytes:
    """Insert pip indexes and the jammy libsndfile pin immediately after FROM.

    Both apply to every later RUN, including install_npu.sh.
    """
    lines = dockerfile.splitlines(keepends=True)
    for index, line in enumerate(lines):
        if line.lstrip().upper().startswith(b"FROM "):
            injected = PYPI_ENV + LIBSNDFILE_ENV
            return b"".join(lines[: index + 1]) + injected + b"".join(lines[index + 1 :])
    raise ValueError("Comparison NPU Dockerfile has no FROM line for the PyPI mirror")


def assemble_dockerfile(upstream: bytes, extra: bytes | None = None) -> bytes:
    if extra is None:
        extra = Path("docker/Dockerfile.comparison-npu").read_bytes()
    body = with_comparison_pypi_env(strip_frontend_syntax(upstream)).rstrip(b"\n")
    return body + b"\n" + extra.lstrip(b"\n")


def build_image(directory: Path, checkout: Path, source: dict) -> str:
    from comparison_diffusion_image import resolve_release_files

    source["release_files_image"] = resolve_release_files(directory / "release")
    recipe = directory / "recipe"
    recipe.mkdir()
    (recipe / "Dockerfile").write_bytes(assemble_dockerfile((checkout / "docker/npu.Dockerfile").read_bytes()))
    evidence = directory / "evidence"
    evidence.mkdir()
    shutil.copyfile(__file__, evidence / "comparison_image.py")
    (evidence / "source.json").write_text(json.dumps(source))
    result = directory / "buildkit.json"
    credentials = Path("/home/user/.docker")
    os.environ["DOCKER_CONFIG"] = str(credentials)
    run(
        "buildctl",
        "--addr=" + os.environ.get("BUILDKITD_ADDR", "tcp://buildkitd-service.buildkitd:1234"),
        f"--tlscacert={credentials}/ca.pem",
        f"--tlscert={credentials}/cert.pem",
        f"--tlskey={credentials}/key.pem",
        "build",
        "--frontend=dockerfile.v0",
        "--local",
        f"context={checkout}",
        "--local",
        f"dockerfile={recipe}",
        "--local",
        f"evidence={evidence}",
        "--local",
        f"vllm-omni={vllm_omni_root()}",
        "--opt",
        "context:comparison-evidence=local:evidence",
        "--opt",
        "context:vllm-omni=local:vllm-omni",
        "--opt",
        f"context:release-files=docker-image://{source['release_files_image']}",
        "--opt",
        "platform=linux/arm64",
        "--opt",
        f"build-arg:SGLANG_IMAGE={nju_sglang_pull(source['sglang_base_image'])}",
        "--opt",
        f"build-arg:PIP_INDEX_URL={PYPI_INDEX_URL}",
        "--import-cache",
        f"type=registry,ref={IMAGE}:{CACHE_TAG}",
        "--export-cache",
        f"type=registry,ref={IMAGE}:{CACHE_TAG},mode=max,ignore-error=true",
        "--output",
        f"type=image,name={source['image_tag']},push=true",
        "--metadata-file",
        str(result),
        "--progress=plain",
    )
    digest = json.loads(result.read_text())["containerimage.digest"]
    if not digest.startswith("sha256:"):
        raise ValueError("Missing BuildKit SHA-256 image digest")
    check_hex(digest.removeprefix("sha256:"), 64)
    return digest


def main() -> None:
    runner = check_hex(os.environ["BACKEND_COMPARISON_COMMIT"], 40)
    if output("git", "rev-parse", "HEAD") != runner:
        raise ValueError("Checkout differs from the frozen comparison runner")
    identity = {"build_id": os.environ["BUILDKITE_BUILD_ID"], "runner_commit": runner}
    revision, ref = output("git", "ls-remote", REPO, "refs/heads/main").split()
    if ref != "refs/heads/main":
        raise ValueError("Expected upstream main")
    resolution = {**identity, "sglang_omni_revision": check_hex(revision, 40)}
    with tempfile.TemporaryDirectory() as scratch:
        directory = Path(scratch)
        checkout = directory / "upstream"
        run("git", "init", "--quiet", str(checkout))
        run("git", "-C", str(checkout), "fetch", "--depth=1", REPO, revision)
        run("git", "-C", str(checkout), "checkout", "--quiet", "--detach", revision)
        source = source_lock(checkout, resolution)
        upload("comparison-npu-source.json", source)
        digest = build_image(directory, checkout, source)
    image = {**source, "image_digest": digest, "image_reference": f"{IMAGE}@{digest}"}
    check_hex(digest.removeprefix("sha256:"), 64)
    if not digest.startswith("sha256:") or image["image_reference"] != f"{IMAGE}@{digest}":
        raise ValueError("Stored image reference must match the immutable comparison image digest")
    upload("comparison-npu-image.json", image)


if __name__ == "__main__":
    if sys.argv[1:] == ["--installed"]:
        source = json.loads(Path("/run/comparison/source.json").read_text())
        INSTALLATION.write_text(
            json.dumps(installation(source, Path("/workspace/sglang-omni")), indent=2, sort_keys=True) + "\n"
        )
    elif not sys.argv[1:]:
        main()
    else:
        raise SystemExit("Usage: comparison_image.py [--installed]")
