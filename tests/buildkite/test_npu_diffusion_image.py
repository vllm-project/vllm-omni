# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU checks for the A3 SGLang Diffusion comparison image recipe."""

from __future__ import annotations

import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

ROOT = Path(__file__).resolve().parents[2]
RUNNER = "a" * 40
DIGEST = "sha256:" + "b" * 64
OFFICIAL = (
    "lmsysorg/sglang:v1.0.0-cann9.1.0-a3@sha256:549deeb92f366645e9b86d536389695fa0f717c697708e0763d3ecf11554eb4b"
)
MIRROR = (
    "quay.nju.edu.cn/ascend/sglang:v1.0.0-cann9.1.0-a3@sha256:"
    "549deeb92f366645e9b86d536389695fa0f717c697708e0763d3ecf11554eb4b"
)


@pytest.fixture
def builder():
    path = ROOT / ".buildkite/npu/scripts/comparison_diffusion_image.py"
    spec = importlib.util.spec_from_file_location("npu_diffusion_builder", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_dockerfile_locks_official_a3_and_checks_diffusion(builder):
    text = (ROOT / "docker/Dockerfile.sglang-diffusion-npu").read_text()
    assert builder.validate_dockerfile(text) == OFFICIAL
    assert "import sglang.multimodal_gen" in text
    assert "sgl-omni must not be present" in text
    assert "sglang-omni.git" not in text
    assert "comparison_image.py" not in text
    assert "python -m pip install" not in text
    assert "--force-reinstall --no-deps" in text
    attentions = (
        "python3 -m pip install --no-deps \\\n"
        "        /tmp/sgl-kernel-npu/attentions-0.2-cp312-cp312-linux_aarch64.whl"
    )
    assert attentions in text
    assert "importlib.metadata.version('attentions')" in text
    assert 'python3 -c "import attentions"' not in text
    modelscope = text.index("importlib.metadata.version('modelscope')")
    assert text.index("pip install --no-deps modelscope==1.35.3") < modelscope
    assert modelscope < text.index('ENV PATH="${VLLM_OMNI_VENV}/bin:${PATH}"')
    assert "from modelscope import" not in text
    assert text.index("importlib.metadata.version('attentions')") < text.index('python -m venv "${VLLM_OMNI_VENV}"')
    assert "laser_attn" in (ROOT / "tests/dfx/perf/deploy/sgl_minimax_h3_t2va_npu_4.yaml").read_text()
    assert 'device=device if device.type in {"cuda", "npu"} else "cpu",' in text
    assert "source.count(old) != 1" in text
    assert 'start = source.index("    def _fuses_gate_norm2(")' in text
    assert 'not current_platform.is_npu()\\n            and not self.preserve_input_for_cache_dit' in text
    assert "ca-certificates ffmpeg libjemalloc2" in text
    client_extra = "vllm[bench] @ file:///tmp/vllm-0.34.0+cpu-cp38-abi3-linux_aarch64.whl"
    client_check = "import pandas; from vllm.benchmarks.datasets import CustomDataset"
    assert text.index(client_extra) < text.index(client_check)
    checkout = text.index("COPY --from=vllm-omni . /opt/vllm-omni")
    package_metadata = text.index("COPY --from=vllm-omni /pyproject.toml")
    assert text.index("--size 61141401") < text.index("--size 78561625") < package_metadata
    assert package_metadata < text.index(client_check) < checkout
    assert checkout < text.index("--no-deps --force-reinstall -e /opt/vllm-omni")
    broken = text.replace("import sglang.multimodal_gen", "import sglang.srt")
    with pytest.raises(ValueError, match="missing"):
        builder.validate_dockerfile(broken)
    # BuildKit ends the RUN at the heredoc terminator. A following shell "&&"
    # is then parsed as a new instruction.
    after_heredoc = text.replace(
        "PY\nRUN python3 -m pip install --no-deps",
        "PY\n    && python3 -m pip install --no-deps",
        1,
    )
    assert after_heredoc != text
    with pytest.raises(ValueError, match="unknown instruction"):
        builder.validate_dockerfile(after_heredoc)


@pytest.mark.parametrize("release_files_exist", [True, False])
def test_build_pulls_the_nju_mirror_and_skips_sglang_omni(builder, tmp_path, monkeypatch, release_files_exist):
    monkeypatch.setenv("BUILDKITE_BUILD_ID", "build-id")
    monkeypatch.setenv("BACKEND_COMPARISON_COMMIT", RUNNER)
    monkeypatch.setattr(builder, "RESULTS", tmp_path / "results")

    def output(*args):
        if args == ("git", "rev-parse", "HEAD"):
            return RUNNER
        raise AssertionError(args)

    release_digest = "sha256:" + "c" * 64
    builds = []

    def lookup(args, **kwargs):
        assert args[:2] == ["crane", "digest"]
        assert args[2].startswith(f"{builder.IMAGE}:a3-diffusion-release-files-")
        if release_files_exist:
            return subprocess.CompletedProcess(args, 0, release_digest + "\n", "")
        return subprocess.CompletedProcess(args, 1, "", "MANIFEST_UNKNOWN: manifest unknown")

    def run(*args):
        if args[0] == "buildctl":
            builds.append(args)
            metadata = Path(args[args.index("--metadata-file") + 1])
            if "target=release-artifacts" in args:
                assert not release_files_exist
                assert f"type=image,name={builder.IMAGE}:a3-diffusion-release-files-" in " ".join(args)
                metadata.write_text(json.dumps({"containerimage.digest": release_digest}))
                return
            assert f"build-arg:RELEASE_FILES_IMAGE={builder.IMAGE}@{release_digest}" in args
            mirror = builder.nju_sglang_pull(OFFICIAL)
            assert mirror == MIRROR
            assert f"build-arg:SGLANG_IMAGE={mirror}" in args
            joined = " ".join(args)
            assert "lmsysorg/sglang" not in joined
            assert "quay.io/ascend/sglang" not in joined
            assert "910" not in joined
            assert f"build-arg:PIP_INDEX_URL={builder.PYPI_INDEX_URL}" in args
            assert "--frontend=dockerfile.v0" in args
            assert "platform=linux/arm64" in args
            assert f"vllm-omni={builder.vllm_omni_root()}" in args
            assert f"{builder.IMAGE}:{builder.CACHE_TAG}" in joined
            assert builder.CACHE_TAG == "comparison-diffusion-build-cache-a3"
            assert "comparison-build-cache-a3" not in joined
            tag = f"{builder.IMAGE}:a3-diffusion-build-id-{RUNNER[:12]}"
            assert f"type=image,name={tag},push=true" in args
            recipe = Path(next(item.removeprefix("dockerfile=") for item in args if item.startswith("dockerfile=")))
            recipe_text = (recipe / "Dockerfile").read_text()
            assert f"ARG SGLANG_IMAGE={OFFICIAL}" in recipe_text
            assert "import sglang.multimodal_gen" in recipe_text
            Path(args[args.index("--metadata-file") + 1]).write_text(json.dumps({"containerimage.digest": DIGEST}))
        elif args[0] == "buildkite-agent":
            assert args[1:] == ("artifact", "upload", str(builder.RESULTS / builder.RESULT_NAME))
        else:
            raise AssertionError(args)

    monkeypatch.setattr(builder, "output", output)
    monkeypatch.setattr(builder, "run", run)
    with monkeypatch.context() as registry:
        registry.setattr(builder.subprocess, "run", lookup)
        builder.main()
    assert len(builds) == (1 if release_files_exist else 2)
    lock = json.loads((builder.RESULTS / builder.RESULT_NAME).read_text())
    assert lock["release_files_image"] == f"{builder.IMAGE}@{release_digest}"
    assert lock["sglang_base_image"] == OFFICIAL
    assert lock["sglang_base_pull"] == MIRROR
    assert lock["image_reference"] == f"{builder.IMAGE}@{DIGEST}"
    assert lock["commit_tag"] == f"{builder.IMAGE}:{RUNNER}-a3-sglang-diffusion"
    assert "sglang_omni_revision" not in lock
    script = (ROOT / ".buildkite/npu/scripts/build-comparison-diffusion-image.sh").read_text()
    assert "comparison_diffusion_image.py" in script
    assert "comparison_image.py" not in script
    assert "-a3-sglang-diffusion" in script
    assert "crane copy" in script
    omni_script = (ROOT / ".buildkite/npu/scripts/build-comparison-image.sh").read_text()
    assert "comparison_image.py" in omni_script
    assert "comparison_diffusion_image.py" not in omni_script
    assert "${BUILDKITE_COMMIT}-a3\n" in omni_script or ':${BUILDKITE_COMMIT}-a3"' in omni_script


def test_shell_alias_matches_the_commit_tag(builder):
    script = (ROOT / ".buildkite/npu/scripts/build-comparison-diffusion-image.sh").read_text()
    assert f"${{BUILDKITE_COMMIT}}{builder.COMMIT_TAG_SUFFIX}" in script
    completed = subprocess.run(["bash", "-n", str(ROOT / ".buildkite/npu/scripts/build-comparison-diffusion-image.sh")])
    assert completed.returncode == 0
