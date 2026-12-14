# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Build the Ascend A3 SGLang Diffusion comparison image.

The base is official SGLang ``v1.0.0-cann9.1.0-a3``. That tag's
``docker/npu.Dockerfile`` installs ``.[all_npu]``, and ``pyproject_npu.toml``
sets ``all_npu = ["sglang[diffusion]"]``. This builder does not install
sglang-omni and does not read the sglang-omni checkout.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from comparison_image import (  # noqa: E402
    IMAGE,
    PYPI_EXTRA_INDEX_URL,
    PYPI_INDEX_URL,
    RESULTS,
    check_hex,
    nju_sglang_pull,
    vllm_omni_root,
)

OFFICIAL_A3_TAG = "v1.0.0-cann9.1.0-a3"
OFFICIAL_A3_DIGEST = "549deeb92f366645e9b86d536389695fa0f717c697708e0763d3ecf11554eb4b"
OFFICIAL_A3 = f"lmsysorg/sglang:{OFFICIAL_A3_TAG}@sha256:{OFFICIAL_A3_DIGEST}"
DOCKERFILE = Path("docker/Dockerfile.sglang-diffusion-npu")
CACHE_TAG = "comparison-diffusion-build-cache-a3"
COMMIT_TAG_SUFFIX = "-a3-sglang-diffusion"
RESULT_NAME = "comparison-npu-diffusion-image.json"


def upload(name: str, data: dict) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / name
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    run("buildkite-agent", "artifact", "upload", str(path))


def output(*args: str) -> str:
    from comparison_image import output as comparison_output

    return comparison_output(*args)


def run(*args: str) -> None:
    from comparison_image import run as comparison_run

    comparison_run(*args)


def dockerfile_text() -> str:
    return DOCKERFILE.read_text()


DOCKERFILE_INSTRUCTIONS = {
    "FROM",
    "RUN",
    "CMD",
    "LABEL",
    "MAINTAINER",
    "EXPOSE",
    "ENV",
    "ADD",
    "COPY",
    "ENTRYPOINT",
    "VOLUME",
    "USER",
    "WORKDIR",
    "ARG",
    "ONBUILD",
    "STOPSIGNAL",
    "HEALTHCHECK",
    "SHELL",
}
_HEREDOC = re.compile(r"<<-?\s*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\1")


def dockerfile_instruction_tokens(text: str) -> list[tuple[int, str]]:
    """Return (line number, instruction) for each Dockerfile instruction.

    A heredoc body is not an instruction. Lines after the heredoc terminator
    start a new instruction, so a shell ``&&`` left there is reported.
    """
    lines = text.splitlines()
    i = 0
    found: list[tuple[int, str]] = []
    while i < len(lines):
        raw = lines[i]
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            i += 1
            continue
        start = i + 1
        logical = raw
        while (
            logical.rstrip().endswith("\\")
            and not _HEREDOC.search(logical)
            and i + 1 < len(lines)
        ):
            i += 1
            logical += "\n" + lines[i]
        token = stripped.split()[0]
        for match in _HEREDOC.finditer(logical):
            delim = match.group(2)
            i += 1
            while i < len(lines) and lines[i] != delim and lines[i].strip() != delim:
                i += 1
        found.append((start, token))
        i += 1
    return found


def reject_unknown_dockerfile_instructions(text: str) -> None:
    unknown = [
        (line, token)
        for line, token in dockerfile_instruction_tokens(text)
        if token.upper() not in DOCKERFILE_INSTRUCTIONS
    ]
    if unknown:
        detail = ", ".join(f"line {line}: {token}" for line, token in unknown)
        raise ValueError(f"SGLang Diffusion NPU Dockerfile has unknown instruction: {detail}")


def validate_dockerfile(text: str) -> str:
    """Return the Docker Hub lock. The BuildKit pull uses the NJU mirror of it."""
    pin = ""
    for line in text.splitlines():
        if line.startswith("ARG SGLANG_IMAGE="):
            pin = line.split("=", 1)[1]
            break
    if pin != OFFICIAL_A3:
        raise ValueError("SGLang Diffusion NPU Dockerfile must lock the official A3 SGLang 1.0.0 image")
    required = (
        "import sglang.multimodal_gen",
        "sgl-omni must not be present",
        'find_spec("sglang_omni")',
        "sglang-omni must not be installed",
        PYPI_INDEX_URL,
        PYPI_EXTRA_INDEX_URL,
        "COPY --from=vllm-omni",
        "--force-reinstall --no-deps",
        "torchvision==0.29.0+cpu",
        "torchaudio==2.11.0+cpu",
        "attentions-0.2-cp312-cp312-linux_aarch64.whl",
        "python3 -m pip install --no-deps",
        "importlib.metadata.version('attentions')",
        "sgl-kernel-npu-2026.11.0.post8-torch2.10.0-py312-cann9.1.0-a3-aarch64.zip",
        "20232fdd9d9c0a8e5e319096093e14cd543f414b800321beb5a30d202b187e9d",
    )
    missing = [item for item in required if item not in text]
    if missing:
        raise ValueError(f"SGLang Diffusion NPU Dockerfile is missing {missing}")
    forbidden = ("comparison_image.py", "sglang-omni.git", "quay.io/ascend/sglang", "python -m pip install")
    present = [item for item in forbidden if item in text]
    if present or "910" in text:
        raise ValueError("SGLang Diffusion NPU Dockerfile pulls the wrong base or installs sglang-omni")
    reject_unknown_dockerfile_instructions(text)
    return pin


def image_digest(value: str) -> str:
    if not value.startswith("sha256:"):
        raise ValueError("Missing image SHA-256 digest")
    check_hex(value.removeprefix("sha256:"), 64)
    return value


def release_build(directory: Path, dockerfile: str, pin: str) -> tuple[str, ...]:
    recipe = directory / "recipe"
    recipe.mkdir(parents=True)
    (recipe / "Dockerfile").write_text(dockerfile)
    (directory / "empty").mkdir()
    credentials = Path("/home/user/.docker")
    os.environ["DOCKER_CONFIG"] = str(credentials)
    mirror = nju_sglang_pull(pin)
    if mirror == pin or "lmsysorg/sglang" in mirror:
        raise ValueError("A3 BuildKit must pull the NJU mirror, not Docker Hub")
    return (
        "buildctl",
        "--addr=" + os.environ.get("BUILDKITD_ADDR", "tcp://buildkitd-service.buildkitd:1234"),
        f"--tlscacert={credentials}/ca.pem",
        f"--tlscert={credentials}/cert.pem",
        f"--tlskey={credentials}/key.pem",
        "build",
        "--frontend=dockerfile.v0",
        "--local",
        f"context={directory / 'empty'}",
        "--local",
        f"dockerfile={recipe}",
        "--local",
        f"vllm-omni={vllm_omni_root()}",
        "--opt",
        "context:vllm-omni=local:vllm-omni",
        "--opt",
        "platform=linux/arm64",
        "--opt",
        f"build-arg:SGLANG_IMAGE={mirror}",
        "--opt",
        f"build-arg:PIP_INDEX_URL={PYPI_INDEX_URL}",
        "--progress=plain",
    )


def resolve_release_files(directory: Path, dockerfile: str | None = None) -> str:
    if dockerfile is None:
        dockerfile = dockerfile_text()
    pin = validate_dockerfile(dockerfile)
    os.environ["DOCKER_CONFIG"] = "/home/user/.docker"
    release_recipe = dockerfile.split("FROM ${RELEASE_FILES_IMAGE}", 1)[0]
    recipe_key = hashlib.sha256(release_recipe.encode()).hexdigest()
    release_tag = f"{IMAGE}:a3-diffusion-release-files-{recipe_key}"
    lookup = subprocess.run(["crane", "digest", release_tag], text=True, capture_output=True)
    if lookup.returncode == 0:
        release_digest = image_digest(lookup.stdout.strip())
    elif any(code in lookup.stderr for code in ("MANIFEST_UNKNOWN", "NAME_UNKNOWN")):
        build = release_build(directory, dockerfile, pin)
        result = directory / "buildkit.json"
        run(
            *build,
            "--opt",
            "target=release-artifacts",
            "--output",
            f"type=image,name={release_tag},push=true",
            "--metadata-file",
            str(result),
        )
        release_digest = image_digest(json.loads(result.read_text())["containerimage.digest"])
    else:
        raise RuntimeError(f"Could not look up {release_tag}: {lookup.stderr.strip()}")

    return f"{IMAGE}@{release_digest}"


def build_image(directory: Path, source: dict) -> str:
    dockerfile = dockerfile_text()
    source["release_files_image"] = resolve_release_files(directory / "release", dockerfile)
    build = release_build(directory, dockerfile, source["sglang_base_image"])
    result = directory / "buildkit.json"
    run(
        *build,
        "--opt",
        f"build-arg:RELEASE_FILES_IMAGE={source['release_files_image']}",
        "--import-cache",
        f"type=registry,ref={IMAGE}:{CACHE_TAG}",
        "--export-cache",
        f"type=registry,ref={IMAGE}:{CACHE_TAG},mode=max,ignore-error=true",
        "--output",
        f"type=image,name={source['image_tag']},push=true",
        "--metadata-file",
        str(result),
    )
    return image_digest(json.loads(result.read_text())["containerimage.digest"])


def main() -> None:
    runner = check_hex(os.environ["BACKEND_COMPARISON_COMMIT"], 40)
    if output("git", "rev-parse", "HEAD") != runner:
        raise ValueError("Checkout differs from the frozen comparison runner")
    pin = validate_dockerfile(dockerfile_text())
    source = {
        "build_id": os.environ["BUILDKITE_BUILD_ID"],
        "runner_commit": runner,
        "sglang_base_image": pin,
        "sglang_base_pull": nju_sglang_pull(pin),
        "image_tag": f"{IMAGE}:a3-diffusion-{os.environ['BUILDKITE_BUILD_ID']}-{runner[:12]}",
        "commit_tag": f"{IMAGE}:{runner}{COMMIT_TAG_SUFFIX}",
    }
    with tempfile.TemporaryDirectory() as scratch:
        digest = build_image(Path(scratch), source)
    image = {**source, "image_digest": digest, "image_reference": f"{IMAGE}@{digest}"}
    if image["image_reference"] != f"{IMAGE}@{digest}" or not image["commit_tag"].endswith(COMMIT_TAG_SUFFIX):
        raise ValueError("Stored diffusion image reference must match the immutable digest and commit tag")
    upload(RESULT_NAME, image)


if __name__ == "__main__":
    main()
