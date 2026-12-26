# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU-only NPU image source, package and Buildkite handoff checks."""

from __future__ import annotations

import hashlib
import http.server
import importlib.util
import io
import json
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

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


@pytest.mark.parametrize(
    "errors",
    [
        ["unknown: Invalid digest", None],
        ["use of closed network connection", "unknown: Invalid digest", None],
        ["unknown: Invalid digest"] * 3,
        ["unauthorized: authentication required"],
        ["build failed"],
        [None],
    ],
)
def test_buildctl_push_retry(builder, tmp_path, monkeypatch, errors, capsys):
    tag = f"{builder.IMAGE}:a3-build-id"
    result = tmp_path / "buildkit.json"
    cache = f"type=registry,ref={builder.IMAGE}:{builder.CACHE_TAG}"
    args = (
        "buildctl",
        "build",
        "--import-cache",
        cache,
        "--export-cache",
        f"{cache},mode=max,ignore-error=true",
        "--output",
        f"type=image,name={tag},push=true",
        "--metadata-file",
        str(result),
    )
    commands = []
    sleeps = []

    def start(command, **kwargs):
        assert not result.exists()
        error = errors[len(commands)]
        commands.append(tuple(command))
        result.write_text("stale" if error else DIGEST)
        if error == "build failed":
            message = 'process "vllm bench serve --omni --help" did not complete successfully: exit code: 1'
        else:
            message = f"failed to push {tag}: {error}"
        process = MagicMock()
        process.__enter__.return_value = process
        process.stderr = io.StringIO(f"error: failed to solve: {message}\n" if error else "done\n")
        process.wait.return_value = int(error is not None)
        return process

    monkeypatch.setattr(builder.subprocess, "Popen", start)
    monkeypatch.setattr(builder.time, "sleep", sleeps.append)
    if errors[-1]:
        with pytest.raises(subprocess.CalledProcessError):
            builder.run(*args)
    else:
        builder.run(*args)
        assert result.read_text() == DIGEST
    assert commands == [args] + [args[:4] + args[6:]] * (len(errors) - 1)
    assert sleeps == [10, 30][: len(errors) - 1]
    assert ("failed to solve" if errors[0] else "done") in capsys.readouterr().err


@pytest.fixture
def upstream(builder, tmp_path):
    checkout = tmp_path / "upstream-repository"
    for name in (*builder.RECIPES, *builder.SOURCE_FILES):
        path = checkout / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name + "\n")
    (checkout / "docker/npu.Dockerfile").write_text(
        "# syntax=docker/dockerfile:1.7\nARG SGLANG_IMAGE\nFROM ${SGLANG_IMAGE}\n"
    )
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


def test_checkout_root_is_resolved_only_for_the_host_build(builder):
    assert builder.vllm_omni_root() == ROOT
    assert (
        "VLLM_OMNI_ROOT = Path(__file__).resolve().parents[3]"
        not in (ROOT / ".buildkite/npu/scripts/comparison_image.py").read_text()
    )


def test_installed_entrypoint_imports_from_a_short_mount_path():
    """``/run/comparison/comparison_image.py`` has no parents[3]. Import must not walk it."""
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="npu-cmp-") as scratch:
        script = Path(scratch) / "comparison_image.py"
        script.write_bytes((ROOT / ".buildkite/npu/scripts/comparison_image.py").read_bytes())
        with pytest.raises(IndexError):
            script.resolve().parents[3]
        spec = importlib.util.spec_from_file_location("mounted_comparison_image", script)
        assert spec and spec.loader
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with pytest.raises(IndexError):
            module.vllm_omni_root()
        proc = subprocess.run(
            [sys.executable, "-I", str(script), "--installed"],
            capture_output=True,
            text=True,
            check=False,
        )
    assert "IndexError" not in proc.stderr
    assert "parents[3]" not in proc.stderr
    assert proc.returncode != 0
    assert "source.json" in proc.stderr


def test_frontend_syntax_directives_are_removed(builder):
    upstream = (
        b"# syntax=docker/dockerfile:1.7\n"
        b"#syntax = docker/dockerfile:1\n"
        b"# keep this comment\n"
        b"ARG SGLANG_IMAGE\n"
        b"FROM ${SGLANG_IMAGE}\n"
    )
    text = builder.assemble_dockerfile(upstream, b"RUN echo kept\n").decode()
    assert "syntax" not in text
    assert "https://mirrors.huaweicloud.com/repository/pypi/simple" not in text
    assert "https://ascend.devcloud.huaweicloud.com/cann/pypi/simple" in text
    assert "PIP_DEFAULT_TIMEOUT=60" in text
    assert text.index("FROM ${SGLANG_IMAGE}\n") < text.index("PIP_EXTRA_INDEX_URL=")
    assert text.index("PIP_DEFAULT_TIMEOUT=60") < text.index("RUN echo kept\n")
    assert text.index("PIP_DEFAULT_TIMEOUT=60") < text.index("ENV LIBSNDFILE_VERSION=")
    assert text.index("ENV LIBSNDFILE_VERSION=") < text.index("RUN echo kept\n")


def test_assembled_dockerfile_overrides_libsndfile_before_install(builder):
    upstream = (
        b"ARG SGLANG_IMAGE\n"
        b"FROM ${SGLANG_IMAGE}\n"
        b"ARG PIP_INDEX_URL=https://pypi.org/simple\n"
        b"RUN bash scripts/npu/install_npu.sh \\\n"
        b"        --install-system-deps --with-qwen-tts --no-editable --skip-device-check\n"
    )
    text = builder.assemble_dockerfile(upstream, b"RUN echo client\n").decode()
    pin = f"ENV LIBSNDFILE_VERSION={builder.LIBSNDFILE_VERSION}"
    assert builder.LIBSNDFILE_VERSION == "1.0.31-2ubuntu0.4"
    assert "1.0.31-2ubuntu0.3" not in text
    install = text.index("bash scripts/npu/install_npu.sh")
    assert text.index("FROM ${SGLANG_IMAGE}\n") < text.index(pin) < install
    assert install < text.index("RUN echo client\n")
    injected = builder.with_comparison_pypi_env(upstream).decode()
    assert injected.index(pin) < injected.index("bash scripts/npu/install_npu.sh")


def test_append_layer_installs_formal_client_packages():
    text = (ROOT / "docker/Dockerfile.comparison-npu").read_text()
    installed = text.index("python -I /run/comparison/comparison_image.py --installed")
    assert installed < text.index("python -I /opt/vllm-omni/docker/scripts/add_minicpm_session_diagnostics.py")
    server_install = text.index("python -m pip install --upgrade-strategy only-if-needed")
    client_install = text.index('"${VLLM_OMNI_VENV}/bin/python" -m pip install --upgrade-strategy only-if-needed')
    assert server_install < client_install < installed
    assert "VLLM_OMNI_VENV=/opt/vllm-omni-benchmark" in text
    assert 'python -m venv "${VLLM_OMNI_VENV}"' in text
    assert "--system-site-packages" not in text
    assert "COPY --from=vllm-omni . /opt/vllm-omni" in text
    assert 'ENV PATH="${VLLM_OMNI_VENV}/bin:${PATH}"' in text
    assert "ca-certificates" in text
    assert "update-ca-certificates" in text
    assert "libjemalloc2" in text
    assert "ENV LD_PRELOAD=libjemalloc.so.2" in text
    assert text.index("apt-get install") < text.index("update-ca-certificates")
    for package in (
        "watchfiles",
        "pydantic-settings==2.14.2",
        "ijson",
        "pytest==9.1.0",
        "pytest-asyncio==1.4.0",
        "pytest-timeout",
        "openai-whisper==20250625",
        "aenum==3.1.16",
        "einops==0.8.1",
        "einops>=0.8.1",
    ):
        assert package in text
    server_block = text[server_install:client_install]
    client_block = text[client_install:]
    assert "onnx>=1.16.0" in server_block
    assert 'python -c "import onnx"' in server_block
    assert "VLLM_OMNI_VENV" not in server_block.split('python -c "import onnx"', 1)[0][-80:]
    assert "audioread>=3.1.0" in server_block
    assert 'python -c "import audioread"' in server_block
    assert "audioread" not in client_block
    official = "vllm-0.35.0+cpu-cp38-abi3-manylinux_2_39_aarch64.whl"
    renamed = "vllm-0.35.0+cpu-cp38-abi3-linux_aarch64.whl"
    venv_create = text.index('python -m venv "${VLLM_OMNI_VENV}"')
    server_pip = text[server_install : text.index("COPY --from=vllm-omni")]
    assert "vllm" not in server_pip
    assert official not in server_pip
    assert renamed not in server_pip
    rename = f"cp /artifacts/{official} /tmp/{renamed}"
    assert "urlretrieve" not in text
    checkout_copy = text.index("COPY --from=vllm-omni . /opt/vllm-omni")
    assert text.index("--mount=from=release-files") < client_install < checkout_copy
    assert checkout_copy < text.index("--no-deps --force-reinstall -e /opt/vllm-omni") < installed
    assert "a7259f16009f8bb4a0008508500afa6525cbe52b56c2c11085f2dc5e4c7a1f86" in text
    assert text.index(official) < text.index(rename) < client_install
    assert f"/tmp/{renamed}" in client_block
    assert "github.com/vllm-project/vllm/releases" not in client_block
    assert "torch==2.14.0+cpu" in client_block
    assert "-e /opt/vllm-omni" in client_block
    force = text.index('"torchvision==0.29.0+cpu"')
    assert client_install < text.index("-e /opt/vllm-omni") < force
    assert "torchaudio==2.11.0+cpu" in text[force : force + 80]
    assert "--force-reinstall --no-deps" in text[client_install:force]
    assert text[client_install:force].count("--index-url https://download.pytorch.org/whl/cpu") == 1
    assert "--extra-index-url https://download.pytorch.org/whl/cpu" not in client_block
    assert text[venv_create:client_install].count("--index-url https://download.pytorch.org/whl/cpu") == 1
    help_gate = '"${VLLM_OMNI_VENV}/bin/vllm" bench serve --omni --help'
    assert force < text.index(help_gate)
    assert venv_create < text.index("VLLM_OMNI_TARGET_DEVICE=cpu") < client_install
    assert help_gate in client_block
    for mirror in ("tuna.tsinghua", "aliyun", "mirrors.huaweicloud"):
        assert mirror not in text
    assert "cuda-runtime.txt" not in text
    assert "nvidia-nccl" not in text
    assert "mooncake" not in text
    assert text.index("openai-whisper==20250625") < client_install
    assert text.index("aenum==3.1.16") > client_install
    assert "prometheus-fastapi-instrumentator" not in text
    assert "numpy>=1.26,<1.27" not in text
    assert "scipy>=1.13,<1.14" not in text
    assert "numpy>=2" in text
    assert "scipy>=1.18" in text


@pytest.mark.parametrize(
    "pin",
    [
        "quay.io/ascend/sglang:v0.5.23-cann9.1.0-a3@" + DIGEST,
        "lmsysorg/sglang:v0.5.23-cann9.1.0-a3",
        "lmsysorg/sglang-extra:v0.5.23-cann9.1.0-a3@" + DIGEST,
        BASE.replace("-a3@", "-950@"),
    ],
)
def test_nju_rewrite_rejects_unofficial_pins(builder, pin):
    with pytest.raises(ValueError, match="digest-pinned lmsysorg/sglang A3"):
        builder.nju_sglang_pull(pin)


@pytest.mark.parametrize(
    "replacement",
    ["lmsysorg/sglang:latest", BASE.replace("-a3", "-950"), BASE[:-1], BASE.replace("v0.5.23", "v0.5.22")],
)
def test_reject_base_with_wrong_identity(builder, upstream, replacement):
    manifest = upstream / "pyproject_npu.toml"
    manifest.write_text(manifest.read_text().replace(BASE, replacement))
    with pytest.raises(ValueError):
        builder.source_lock(upstream, {})


def test_image_build_freezes_main_in_process_and_writes_json(builder, upstream, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / ".buildkite/npu/scripts"))
    import comparison_diffusion_image

    release_image = f"{builder.IMAGE}@sha256:{'c' * 64}"
    monkeypatch.setattr(comparison_diffusion_image, "resolve_release_files", lambda directory: release_image)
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
    resolutions, builds, metadata = [], [], []

    def output(*args):
        if args == ("git", "rev-parse", "HEAD"):
            return RUNNER
        if args[:2] == ("git", "ls-remote"):
            resolutions.append(args)
        return original_output(*args)

    def run(*args):
        if args[:3] == ("buildkite-agent", "meta-data", "set"):
            metadata.append(args)
        if args[0] == "git":
            return original_run(*args)
        if args[0] == "buildctl":
            assert f"context:release-files=docker-image://{release_image}" in args
            builds.append(args)
            mirror = builder.nju_sglang_pull(BASE)
            assert mirror == "quay.nju.edu.cn/ascend/sglang:v0.5.23-cann9.1.0-a3@" + DIGEST
            assert f"build-arg:SGLANG_IMAGE={mirror}" in args
            assert f"build-arg:SGLANG_IMAGE={BASE}" not in args
            assert f"build-arg:PIP_INDEX_URL={builder.PYPI_INDEX_URL}" in args
            assert builder.PYPI_INDEX_URL == "https://mirrors.huaweicloud.com/repository/pypi/simple"
            assert "https://pypi.org/simple" not in " ".join(args)
            cache = f"type=registry,ref={builder.IMAGE}:{builder.CACHE_TAG}"
            assert "--import-cache" in args and cache in args
            assert "--export-cache" in args and f"{cache},mode=max,ignore-error=true" in args
            assert builder.CACHE_TAG == "comparison-build-cache-a3"
            joined = " ".join(args)
            assert "vllm-omni-ci-npu" not in joined
            assert "public.ecr.aws" not in joined
            assert "deps-cache" not in joined
            assert "weekly-sglang-omni-build-cache" not in joined
            assert "--frontend=dockerfile.v0" in args
            assert f"vllm-omni={builder.vllm_omni_root()}" in args
            assert "context:vllm-omni=local:vllm-omni" in args
            assert f"type=image,name={builder.IMAGE}:a3-build-id-{RUNNER[:12]}-{revision[:12]},push=true" in args
            recipe = (
                Path(next(a.removeprefix("dockerfile=") for a in args if a.startswith("dockerfile="))) / "Dockerfile"
            )
            recipe_text = recipe.read_text()
            assert "syntax=" not in recipe_text
            assert "ARG SGLANG_IMAGE" in recipe_text and "FROM ${SGLANG_IMAGE}" in recipe_text
            assert builder.PYPI_EXTRA_INDEX_URL in recipe_text
            assert "PIP_DEFAULT_TIMEOUT=60" in recipe_text
            assert f"ENV LIBSNDFILE_VERSION={builder.LIBSNDFILE_VERSION}" in recipe_text
            assert recipe_text.index("FROM ${SGLANG_IMAGE}") < recipe_text.index("ENV LIBSNDFILE_VERSION=")
            assert "python -I /run/comparison/comparison_image.py --installed" in recipe_text
            evidence = Path(next(a.removeprefix("evidence=") for a in args if a.startswith("evidence=")))
            recorded = json.loads((evidence / "source.json").read_text())
            assert recorded["sglang_omni_revision"] == revision
            assert recorded["sglang_base_image"] == BASE
            assert b"python -I /run/comparison/comparison_image.py --installed" in recipe.read_bytes()
            if len(builds) == 1:
                raise subprocess.CalledProcessError(1, "buildctl")
            Path(args[args.index("--metadata-file") + 1]).write_text(json.dumps({"containerimage.digest": DIGEST}))
        elif args[0] == "buildkite-agent":
            assert args[1] == "artifact"

    monkeypatch.setattr(builder, "output", output)
    monkeypatch.setattr(builder, "run", run)
    with pytest.raises(subprocess.CalledProcessError):
        builder.main()
    builder.main()
    assert metadata == []
    assert len(resolutions) == 2 and len(builds) == 2
    lock = json.loads((builder.RESULTS / "comparison-npu-image.json").read_text())
    assert lock["image_reference"] == f"{builder.IMAGE}@{DIGEST}"
    assert lock["sglang_omni_revision"] == revision
    script = (ROOT / ".buildkite/npu/scripts/build-comparison-image.sh").read_text()
    assert "buildkite-agent meta-data" not in script
    assert "comparison-npu-image.json" in script
    assert "docker/scripts/resume_download.py" in script
    assert script.count("--url https://github.com/") == 2
    assert "curl " not in script
    assert "gh-proxy" not in script
    assert "buildkit-v0.29.0.linux-arm64.tar.gz" in script
    assert "go-containerregistry_Linux_arm64.tar.gz" in script


def _resume_download():
    spec = importlib.util.spec_from_file_location("resume_download", ROOT / "docker/scripts/resume_download.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _serve(payload: bytes, *, short_reads: int):
    ranges: list[str] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            return

        def do_GET(self):
            start = 0
            requested = self.headers.get("Range")
            if requested:
                ranges.append(requested)
                start = int(requested.removeprefix("bytes=").split("-", 1)[0])
            if short_reads and len(ranges) <= short_reads and start == 0:
                body = payload[: max(1, len(payload) // 3)]
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(body)
                self.close_connection = True
                return
            body = payload[start:]
            if requested:
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{len(payload) - 1}/{len(payload)}")
            else:
                self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, ranges


def test_wheel_download_resumes_after_a_short_read(monkeypatch, tmp_path):
    module = _resume_download()
    monkeypatch.setattr(module.time, "sleep", lambda _seconds: None)
    payload = b"published-wheel-bytes-that-must-survive-a-dropped-transfer"
    server, ranges = _serve(payload, short_reads=1)
    dest = tmp_path / "wheel.bin"
    try:
        module.download(
            f"http://127.0.0.1:{server.server_address[1]}/wheel",
            dest,
            sha256=hashlib.sha256(payload).hexdigest(),
            size=len(payload),
            attempts=4,
            timeout=5,
        )
    finally:
        server.shutdown()
    assert dest.read_bytes() == payload
    assert ranges == [f"bytes={max(1, len(payload) // 3)}-"]


def test_ignored_range_replaces_a_partial_file(monkeypatch, tmp_path):
    module = _resume_download()
    monkeypatch.setattr(module.time, "sleep", lambda _seconds: None)
    payload = b"complete-body"

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            return

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    dest = tmp_path / "wheel.bin"
    dest.write_bytes(b"short")
    try:
        module.download(
            f"http://127.0.0.1:{server.server_address[1]}/wheel",
            dest,
            sha256=hashlib.sha256(payload).hexdigest(),
            size=len(payload),
            attempts=2,
            timeout=5,
        )
    finally:
        server.shutdown()
    assert dest.read_bytes() == payload


def test_checksum_mismatch_rejects_the_file(monkeypatch, tmp_path):
    module = _resume_download()
    monkeypatch.setattr(module.time, "sleep", lambda _seconds: None)
    payload = b"wrong-bytes"
    server, _ranges = _serve(payload, short_reads=0)
    dest = tmp_path / "wheel.bin"
    try:
        with pytest.raises(module.DownloadError, match="sha256 mismatch"):
            module.download(
                f"http://127.0.0.1:{server.server_address[1]}/wheel",
                dest,
                sha256="0" * 64,
                size=len(payload),
                attempts=2,
                timeout=5,
            )
    finally:
        server.shutdown()
    assert not dest.exists()


def test_generated_npu_recipe_verifies_the_mirrored_cpu_wheel(builder):
    text = builder.assemble_dockerfile(b"ARG SGLANG_IMAGE\nFROM ${SGLANG_IMAGE}\n").decode()
    assert "--mount=from=release-files" in text
    assert "sha256sum -c -" in text
    assert "a7259f16009f8bb4a0008508500afa6525cbe52b56c2c11085f2dc5e4c7a1f86" in text
    assert "urlretrieve" not in text
