# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exercise snapshot freezing and the CPU-to-GPU handoff without network or Docker."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

ROOT = Path(__file__).resolve().parents[2]
SHA = "a" * 40
RUNNER = "b" * 40
BASE = "lmsysorg/sglang@sha256:" + "c" * 64
PROJECT = """[project]
dependencies = ["sglang==0.5.23; sys_platform != 'darwin'", "torch==2.14.1"]
[tool.uv]
override-dependencies = ["protobuf>=6.31.1,<7.0.0"]
"""
DOCKERFILE = f"ARG SGLANG_IMAGE={BASE}\nFROM ${{SGLANG_IMAGE}}\nARG UCX_COMMIT={'d' * 40}\n"


@pytest.fixture
def producer(monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "weekly_builder", ROOT / ".buildkite/cuda/scripts/build_weekly_comparison.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setenv("BUILDKITE_PIPELINE_SLUG", "vllm-omni")
    monkeypatch.setenv("BUILDKITE_BUILD_NUMBER", "123")
    return module


def test_resolve_main_once_and_read_only_the_frozen_snapshot(producer, monkeypatch):
    calls = []
    snapshots = []

    def output(*command):
        calls.append(command)
        return f"{SHA}\trefs/heads/main"

    def snapshot_file(revision, path):
        snapshots.append((revision, path))
        return {"pyproject.toml": PROJECT, "docker/Dockerfile": DOCKERFILE}[path]

    monkeypatch.setattr(producer, "output", output)
    monkeypatch.setattr(producer, "snapshot_file", snapshot_file)
    lock = producer.source_lock("build-id", RUNNER, producer.resolve_main())
    assert calls == [("git", "ls-remote", producer.REPOSITORY, "refs/heads/main")]
    assert snapshots == [(SHA, "pyproject.toml"), (SHA, "docker/Dockerfile")]
    assert lock["sglang_omni_revision"] == SHA
    assert lock["sglang_base_image"] == BASE
    assert lock["sglang_requirement"].startswith("sglang==0.5.23")
    assert lock["upstream_pyproject_sha256"] == hashlib.sha256(PROJECT.encode()).hexdigest()
    assert lock["upstream_dockerfile_sha256"] == hashlib.sha256(DOCKERFILE.encode()).hexdigest()
    assert lock["source_identity"] == {"pipeline_slug": "vllm-omni", "build_number": "123"}
    assert "build-id" in lock["image_tag"] and SHA[:12] in lock["image_tag"]


@pytest.mark.parametrize("base", ["lmsysorg/sglang:latest", "lmsysorg/sglang@sha256:123"])
def test_reject_mutable_or_incomplete_upstream_base(producer, monkeypatch, base):
    monkeypatch.setattr(producer, "output", lambda *args: f"{SHA}\trefs/heads/main")
    monkeypatch.setattr(
        producer,
        "snapshot_file",
        lambda revision, path: PROJECT if path == "pyproject.toml" else DOCKERFILE.replace(BASE, base),
    )
    with pytest.raises(ValueError, match="immutable"):
        producer.source_lock("build-id", RUNNER, SHA)


def test_missing_metadata_is_distinct_from_agent_failure(producer, monkeypatch):
    monkeypatch.setattr(producer.subprocess, "run", lambda command, **kwargs: subprocess.CompletedProcess(command, 100))
    assert producer.metadata("key") is None
    monkeypatch.setattr(producer.subprocess, "run", lambda command, **kwargs: subprocess.CompletedProcess(command, 1))
    with pytest.raises(subprocess.CalledProcessError):
        producer.metadata("key")


@pytest.mark.parametrize("only_models", [None, "qwen3-omni-duplex-eval-c1"])
def test_retry_reuses_source_and_completed_image_before_uploading_jobs(producer, monkeypatch, tmp_path, only_models):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BUILDKITE_BUILD_ID", "build-id")
    monkeypatch.setenv("BACKEND_COMPARISON_COMMIT", RUNNER)
    records: dict[str, dict] = {}
    events = []
    source = {"build_id": "build-id", "runner_commit": RUNNER, "sglang_omni_revision": SHA}
    environment = {**source, "image_reference": "image@sha256:" + "c" * 64}
    monkeypatch.setattr(producer, "metadata", records.get)
    monkeypatch.setattr(producer, "save_metadata", lambda key, value: records.update({key: value}))

    def resolve_main():
        events.append("resolve")
        return SHA

    monkeypatch.setattr(producer, "resolve_main", resolve_main)
    monkeypatch.setattr(producer, "source_lock", lambda *args: source)

    def build_environment(lock):
        assert records[producer.SOURCE_KEY] == source  # persisted before any Docker work
        events.append("build")
        return environment

    monkeypatch.setattr(producer, "build_environment", build_environment)
    monkeypatch.setattr(producer, "run", lambda *args: events.append(args))
    render_calls = []

    def output(*args):
        if args[0] == "git":
            return RUNNER
        render_calls.append(args)
        return '{"steps": []}'

    monkeypatch.setattr(producer, "output", output)
    monkeypatch.setattr(producer.subprocess, "run", lambda *args, **kwargs: events.append("upload"))
    producer.main(only_models)
    producer.main(only_models)
    assert events.count("resolve") == events.count("build") == 1
    assert json.loads(producer.LOCK_PATH.read_text()) == environment
    assert events.index("build") < events.index("upload")
    expected: tuple[str, ...] = (
        "python3",
        ".buildkite/cuda/scripts/comparison_smoke_pipeline.py",
        "--weekly",
        "--environment-lock",
        str(producer.LOCK_PATH),
    )
    if only_models is not None:
        expected += ("--only-models", only_models)
    assert render_calls == [expected, expected]


def test_build_records_packages_and_digest_and_checks_installed_commit(producer, monkeypatch):
    commands = []
    source = {
        "image_tag": producer.IMAGE_REPOSITORY + ":unique-build",
        "sglang_omni_revision": SHA,
        "sglang_base_image": BASE,
        "ucx_commit": "d" * 40,
        "sglang_requirement": "sglang==0.5.23; sys_platform != 'darwin'",
    }
    packages = {"sglang": "0.5.23", "sglang-omni": "0.1", "torch": "2.14.1", "diffusers": "0.37.0"}
    state = {"commit": SHA}

    def run(*command):
        commands.append(command)
        if command[:3] != ("docker", "buildx", "build"):
            return
        output_spec = command[command.index("--output") + 1]
        if output_spec.startswith("type=local,dest="):
            dest = Path(output_spec.removeprefix("type=local,dest="))
            dest.mkdir(parents=True, exist_ok=True)
            (dest / "evidence.json").write_text(
                json.dumps(
                    {
                        "installed_packages": {"sglang": packages, "benchmark": packages},
                        "sglang_omni_installation": {"vcs_info": {"commit_id": state["commit"]}},
                        "sglang_installation": {"direct_url": None, "source_commit": "f" * 40},
                        "runtime_source_files": [],
                        "compatibility_patches": {"schema_version": 1, "patches": []},
                    }
                )
            )
        elif "push=true" in output_spec:
            metadata = Path(command[command.index("--metadata-file") + 1])
            metadata.write_text(json.dumps({"containerimage.digest": "sha256:" + "e" * 64}))

    monkeypatch.setattr(producer, "run", run)
    monkeypatch.setattr(producer.subprocess, "run", lambda command, **kwargs: subprocess.CompletedProcess(command, 0))
    environment = producer.build_environment(source)
    assert environment["installed_packages"]["sglang"] == packages
    assert environment["installed_packages"]["benchmark"] == packages
    assert environment["sglang_installation"] == {"direct_url": None, "source_commit": "f" * 40}
    assert environment["runtime_source_files"] == []
    assert environment["compatibility_patches"] == {"schema_version": 1, "patches": []}
    assert environment["image_reference"] == producer.IMAGE_REPOSITORY + "@sha256:" + "e" * 64
    assert environment["image_digest"] == "sha256:" + "e" * 64
    assert environment["sglang_omni_installation"]["vcs_info"]["commit_id"] == SHA
    builds = [command for command in commands if command[:3] == ("docker", "buildx", "build")]
    evidence, pushed, cached = builds
    assert "--target" in evidence and evidence[evidence.index("--target") + 1] == "comparison-evidence"
    assert evidence[evidence.index("--output") + 1].startswith("type=local,dest=")
    assert "push=true" not in evidence[evidence.index("--output") + 1]
    assert pushed[pushed.index("--target") + 1] == "runtime"
    assert pushed[pushed.index("--output") + 1] == f"type=image,name={source['image_tag']},push=true"
    assert cached[cached.index("--target") + 1] == "comparison-client-deps"
    assert cached[cached.index("--output") + 1] == "type=cacheonly"
    for build in builds:
        assert "--load" not in build
        assert f"SGLANG_OMNI_COMMIT={SHA}" in build
        assert f"SGLANG_BASE_IMAGE={BASE}" in build
        assert "SGLANG_VERSION=0.5.23" in build
        assert "docker/Dockerfile.other" in build
    cache = f"type=registry,ref={producer.IMAGE_REPOSITORY}:{producer.WEEKLY_CACHE_TAG}"
    cache_to = f"{cache},mode=min,compression=zstd,ignore-error=true"
    assert cache in pushed
    assert "--cache-to" not in pushed
    assert "mode=max" not in " ".join(pushed)
    assert cache_to in cached
    assert "mode=max" not in " ".join(cached)
    assert cache_to not in evidence
    assert "--cache-to" not in evidence
    assert commands.index(evidence) < commands.index(pushed) < commands.index(cached)
    assert producer.WEEKLY_CACHE_TAG == "weekly-sglang-omni-build-cache"
    assert "deps-cache" not in " ".join(pushed)
    assert commands[0] == ("docker", "buildx", "use", producer.BUILDER_NAME)
    assert ("docker", "push", source["image_tag"]) not in commands
    assert not any(command[:2] == ("docker", "run") for command in commands)
    assert not any(command[:3] == ("docker", "image", "inspect") for command in commands)
    assert all("--gpus" not in command for command in commands)
    assert commands.index(evidence) < commands.index(pushed)
    state["commit"] = "f" * 40
    commands.clear()
    with pytest.raises(ValueError, match="Installed SGLang-Omni commit"):
        producer.build_environment(source)
    assert not any("push=true" in arg for command in commands for arg in command)


def test_snapshot_download_failure_retries_the_original_resolved_main(producer, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BUILDKITE_BUILD_ID", "build-id")
    monkeypatch.setenv("BACKEND_COMPARISON_COMMIT", RUNNER)
    records: dict[str, dict] = {}
    resolutions = []
    snapshots = []
    monkeypatch.setattr(producer, "metadata", records.get)
    monkeypatch.setattr(producer, "save_metadata", lambda key, value: records.update({key: value}))

    def resolve_main():
        resolutions.append(SHA)
        return SHA

    monkeypatch.setattr(producer, "resolve_main", resolve_main)
    monkeypatch.setattr(producer, "output", lambda *args: RUNNER if args[0] == "git" else '{"steps": []}')
    monkeypatch.setattr(producer, "run", lambda *args: None)
    monkeypatch.setattr(producer.subprocess, "run", lambda *args, **kwargs: None)
    monkeypatch.setattr(producer, "build_environment", lambda source: source)

    def snapshot_file(revision, path):
        assert records[producer.RESOLUTION_KEY]["sglang_omni_revision"] == SHA
        snapshots.append((revision, path))
        if len(snapshots) == 1:
            raise OSError("transient snapshot download failure")
        return {"pyproject.toml": PROJECT, "docker/Dockerfile": DOCKERFILE}[path]

    monkeypatch.setattr(producer, "snapshot_file", snapshot_file)
    with pytest.raises(OSError, match="transient"):
        producer.main()
    producer.main()
    assert resolutions == [SHA]
    assert snapshots == [(SHA, "pyproject.toml"), (SHA, "pyproject.toml"), (SHA, "docker/Dockerfile")]


def _dockerfile_instructions(text: str) -> list[tuple[str, str]]:
    """Logical Dockerfile instructions, with heredoc bodies kept on the RUN."""
    instructions = []
    pending = ""
    heredoc = None
    for raw in text.splitlines():
        if heredoc is not None:
            pending += "\n" + raw
            if raw.strip() == heredoc:
                op, _, body = pending.partition(" ")
                instructions.append((op, body))
                pending = ""
                heredoc = None
            continue
        if pending:
            pending += " " + raw.strip().removesuffix("\\").strip()
            if not raw.rstrip().endswith("\\"):
                op, _, body = pending.partition(" ")
                instructions.append((op, body))
                pending = ""
            continue
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("RUN ") and "<<" in stripped:
            marker = stripped.split("<<", 1)[1].strip().strip("'\"")
            heredoc = marker
            pending = stripped
            continue
        if raw.rstrip().endswith("\\"):
            pending = stripped.removesuffix("\\").strip()
            continue
        op, _, body = stripped.partition(" ")
        instructions.append((op, body))
    if pending or heredoc is not None:
        raise AssertionError("Unterminated Dockerfile instruction")
    return instructions


def _stages(text: str) -> dict[str, list[tuple[str, str]]]:
    stages: dict[str, list[tuple[str, str]]] = {}
    name = ""
    for op, body in _dockerfile_instructions(text):
        if op == "FROM":
            label = body.rsplit(" AS ", 1)[-1] if " AS " in body else body
            name = label if label not in stages else f"{label}#{len(stages)}"
            stages[name] = []
            continue
        stages.setdefault(name, []).append((op, body))
    return stages


def _run_indexes_seeing(stage: list[tuple[str, str]], arg: str) -> list[int]:
    """RUN indexes whose environment includes arg. BuildKit does this for every later RUN."""
    declared = False
    seen = []
    for index, (op, body) in enumerate(stage):
        if op == "ARG" and body.split("=", 1)[0].strip() == arg:
            declared = True
        elif op == "RUN" and declared:
            seen.append(index)
    return seen


@pytest.mark.parametrize(
    "filename,stage",
    [("Dockerfile.other", "runtime"), ("Dockerfile.sglang-diffusion", "${SGLANG_IMAGE}")],
)
def test_comparison_runtime_includes_cuda_compat(filename, stage):
    standard = (ROOT / "docker/Dockerfile.ci").read_text().splitlines()
    source = next(line for line in standard if line.endswith(" AS cuda-compat"))
    copies = [line for line in standard if line.startswith("COPY --from=cuda-compat ")]
    assert any(line.endswith(" /opt/vllm-omni-cuda-compat/") for line in copies)
    recipe = (ROOT / "docker" / filename).read_text()
    assert source in recipe.splitlines()
    runtime = _stages(recipe)[stage]
    for line in copies:
        assert ("COPY", line.removeprefix("COPY ")) in runtime


def test_weekly_pins_are_declared_at_first_use():
    other = (ROOT / "docker/Dockerfile.other").read_text()
    stages = _stages(other)
    deps = stages["comparison-deps"]
    client_deps = stages["comparison-client-deps"]
    runtime = stages["runtime"]
    apt = next(i for i, (op, body) in enumerate(deps) if op == "RUN" and "apt-get install" in body)
    ucx = next(i for i, (op, body) in enumerate(deps) if op == "RUN" and "openucx/ucx.git" in body)
    checkout = next(
        i for i, (op, body) in enumerate(deps) if op == "RUN" and "sglang-omni.git" in body and "checkout" in body
    )
    audit = next(i for i, (op, body) in enumerate(deps) if op == "RUN" and "SGLANG_BASE_IMAGE" in body)
    install = next(i for i, (op, body) in enumerate(deps) if op == "RUN" and "qwen-tts==0.1.1" in body)
    assert apt < ucx < checkout < audit < install
    assert _run_indexes_seeing(deps, "SGLANG_OMNI_COMMIT") == [checkout, audit, install]
    assert _run_indexes_seeing(deps, "UCX_COMMIT") == [ucx, checkout, audit, install]
    assert _run_indexes_seeing(deps, "SGLANG_BASE_IMAGE") == [audit, install]
    assert not any(op == "ARG" and body.startswith("VLLM_") for op, body in deps)
    standard = (ROOT / "docker/Dockerfile.ci").read_text().splitlines()
    pin = next(line for line in standard if line.startswith("ARG VLLM_PRECOMPILED_WHEEL_COMMIT="))
    assert ("ARG", pin.removeprefix("ARG ")) in client_deps
    client = next(i for i, (op, body) in enumerate(client_deps) if op == "RUN" and "vllm==${VLLM_VERSION}" in body)
    evidence = next(i for i, (op, body) in enumerate(runtime) if op == "RUN" and "emit_comparison_evidence.py" in body)
    assert ("COPY", ". .") not in client_deps
    checkout_copy = runtime.index(("COPY", ". ."))
    reinstall = next(i for i, (op, body) in enumerate(runtime) if op == "RUN" and "--no-deps" in body)
    assert checkout_copy < reinstall < evidence
    assert _run_indexes_seeing(runtime, "SGLANG_OMNI_COMMIT") == [evidence]
    assert _run_indexes_seeing(client_deps, "VLLM_VERSION") == [
        i for i, (op, _) in enumerate(client_deps) if op == "RUN" and i >= client
    ]
    # Pins in the other comparison images. The diffusion client installs the bench extra.
    diffusion = (ROOT / "docker/Dockerfile.sglang-diffusion").read_text()
    assert "SGLANG_OMNI_COMMIT" not in diffusion and "UCX_COMMIT" not in diffusion
    assert "sha256:e48aa4d5616bcd0c6e817a91625b0664148b389be8d542fc987021ac8a0a2475" in diffusion
    diffusion_stage = _stages(diffusion)
    (diffusion_body,) = [body for body in diffusion_stage.values() if any(op == "RUN" for op, _ in body)]
    version_checks = [
        i for i, (op, body) in enumerate(diffusion_body) if op == "RUN" and "sglang" in body and "vllm==" not in body
    ]
    vllm_arg = next(
        i for i, (op, body) in enumerate(diffusion_body) if op == "ARG" and body.startswith("VLLM_VERSION=")
    )
    assert version_checks and max(version_checks) < vllm_arg
    # Custom JSONL needs the bench extra inside the isolated client venv.
    assert '"vllm[bench]==${VLLM_VERSION}"' in diffusion
    assert '"vllm==${VLLM_VERSION}"' not in diffusion
    assert "--system-site-packages" not in diffusion
    client_install = next(
        i for i, (op, body) in enumerate(diffusion_body) if op == "RUN" and "vllm[bench]==${VLLM_VERSION}" in body
    )
    client_check = next(
        i
        for i, (op, body) in enumerate(diffusion_body)
        if op == "RUN" and "check_vllm_runtime.py --benchmark-client" in body
    )
    diffusion_checkout = diffusion_body.index(("COPY", ". ."))
    diffusion_reinstall = next(
        i for i, (op, body) in enumerate(diffusion_body) if op == "RUN" and "--no-deps --force-reinstall" in body
    )
    assert vllm_arg < client_install < diffusion_checkout < diffusion_reinstall < client_check
    assert '"${VLLM_OMNI_VENV}/bin/python" -m pip install' in diffusion_body[client_install][1]
    assert '"${VLLM_OMNI_VENV}/bin/python"' in diffusion_body[client_check][1]
    npu = (ROOT / "docker/Dockerfile.comparison-npu").read_text()
    assert "\nARG " not in "\n" + npu and "SGLANG_OMNI_COMMIT" not in npu
    assert "build_weekly_comparison.py" in (ROOT / ".buildkite/cuda/test-sglang-omni.yml").read_text()
