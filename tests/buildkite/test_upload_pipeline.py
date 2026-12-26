# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
from __future__ import annotations

import json
import os
import subprocess
import sys
from email.message import Message
from io import StringIO
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / ".buildkite" / "common" / "scripts"))

import runtime_shard  # noqa: E402
import upload_pipeline  # noqa: E402
from ci_conditions import NIGHTLY_MAIN_IF, RELEASE_LINE_BUILDKITE_PATTERN  # noqa: E402
from skip_ci import CiContext, resolve_ci_decision  # noqa: E402
from upload_pipeline import (  # noqa: E402
    CUDA_HF_TOKEN_EXPORT,
    _changed_files_for_source_filter,
    _expand_mirror_hardwares,
    _get_mirror_hw_selector,
    _load_bootstrap_steps,
    _load_mirror_hardwares,
    _load_source_file_dependencies,
    _render_bootstrap_pipeline,
    _render_test_pipeline,
    _resolve_source_file_dependencies,
    filter_pipeline_by_source_dependencies,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

CUDA_BOOTSTRAP_STEPS = Path(".buildkite/cuda/bootstrap-upload-steps.yml")
NPU_BOOTSTRAP_STEPS = Path(".buildkite/npu/bootstrap-upload-steps.yml")
CUDA_READY_YAML = Path(".buildkite/cuda/test-ready.yml")
NIGHTLY_YAML = Path(".buildkite/cuda/test-nightly.yml")
BOOTSTRAP_STEPS_TEMPLATE = """steps:
  - key: image-build
  - key: upload-ready-pipeline
  - key: upload-merge-pipeline
  - key: upload-nightly-pipeline
  - key: upload-weekly-pipeline
"""


def _render(changed_files: list[str]) -> str:
    decision = resolve_ci_decision(changed_files)
    return _render_bootstrap_pipeline(
        BOOTSTRAP_STEPS_TEMPLATE,
        decision=decision,
        path=CUDA_BOOTSTRAP_STEPS,
    )


@pytest.mark.parametrize(
    ("bootstrap", "body", "expected", "image_key"),
    [
        (CUDA_BOOTSTRAP_STEPS, "/ci-cuda Simple Test", "Simple Test", "image-build"),
        (CUDA_BOOTSTRAP_STEPS, "/ci-cuda Entrypoints Test", "Entrypoints Test", "image-build"),
        (CUDA_BOOTSTRAP_STEPS, "/ci-cuda Distributed Test", "Distributed Test", "image-build"),
        (CUDA_BOOTSTRAP_STEPS, "/ci-cuda :email: Nightly Collection & Email", None, None),
        (
            CUDA_BOOTSTRAP_STEPS,
            "/ci-cuda nightly-omni-minicpmo-4-5-turn-seed-tts",
            "nightly-omni-minicpmo-4-5-turn-seed-tts",
            "image-build",
        ),
        (CUDA_BOOTSTRAP_STEPS, "/ci-cuda unknown-job", None, None),
        (CUDA_BOOTSTRAP_STEPS, "/ci-cuda image-build-sglang-omni", None, None),
        (CUDA_BOOTSTRAP_STEPS, "/ci-cuda :docker: Build SGLang-Omni comparison image", None, None),
        (CUDA_BOOTSTRAP_STEPS, "/ci-cuda image-build-sglang-diffusion", None, None),
        (CUDA_BOOTSTRAP_STEPS, "/ci-cuda image-build-sglang-omni-npu", None, None),
        (NPU_BOOTSTRAP_STEPS, "/ci-npu image-build-sglang-diffusion-npu", None, None),
        (CUDA_BOOTSTRAP_STEPS, "/ci-cuda Omni · Qwen3-Omni Test", "Omni · Qwen3-Omni Test", "image-build"),
        (
            CUDA_BOOTSTRAP_STEPS,
            "/ci-cuda Omni · Qwen3-Omni E2E Test",
            "Omni · Qwen3-Omni E2E Test",
            "image-build",
        ),
        (CUDA_BOOTSTRAP_STEPS, "/ci-cuda Simple Test\n/ci-npu ready-platforms-test", None, None),
        (CUDA_BOOTSTRAP_STEPS, "/ci-npu Simple Test", None, None),
        (NPU_BOOTSTRAP_STEPS, "/ci-npu ready-platforms-test", "ready-platforms-test", "image-build-a3"),
        (NPU_BOOTSTRAP_STEPS, "/ci-npu ready-npu-ipc-weight-sharing", "ready-npu-ipc-weight-sharing", "image-build-a2"),
        (NPU_BOOTSTRAP_STEPS, "/ci-npu ready-platforms-test-310p", "ready-platforms-test-310p", "image-build-310p"),
        (
            NPU_BOOTSTRAP_STEPS,
            "/ci-npu nightly-omni-performance-async-chunk",
            "nightly-omni-performance-async-chunk",
            "image-build-a3",
        ),
        (NPU_BOOTSTRAP_STEPS, "/ci-npu lingbot-npu-nightly-accuracy", None, None),
        (NPU_BOOTSTRAP_STEPS, "/ci-cuda ready-platforms-test", None, None),
        (
            CUDA_BOOTSTRAP_STEPS,
            "/ci-cuda perf-sglang-qwen3-omni-seed-tts",
            "perf-sglang-qwen3-omni-seed-tts",
            "image-build-sglang-omni",
        ),
        (
            CUDA_BOOTSTRAP_STEPS,
            "/ci-cuda 🔈 SGLang-Omni · Qwen3-Omni audiovisual DuplexEval · 3 H100 · C1",
            "perf-sglang-qwen3-omni-duplex-eval-c1",
            "image-build-sglang-omni",
        ),
        (
            CUDA_BOOTSTRAP_STEPS,
            "/ci-cuda perf-sglang-qwen-image-21-turbo-t2i",
            "perf-sglang-qwen-image-21-turbo-t2i",
            "image-build-sglang-diffusion",
        ),
        (
            CUDA_BOOTSTRAP_STEPS,
            "/ci-cuda perf-sglang-minimax-h3-t2va-h100-4",
            "perf-sglang-minimax-h3-t2va-h100-4",
            "image-build-sglang-diffusion",
        ),
        (
            CUDA_BOOTSTRAP_STEPS,
            "/ci-cuda perf-sglang-lingbot-world-realtime-h100-4",
            "perf-sglang-lingbot-world-realtime-h100-4",
            "image-build-sglang-diffusion",
        ),
        (
            CUDA_BOOTSTRAP_STEPS,
            "/ci-cuda perf-sglang-wan22-ti2v-5b-h100",
            "perf-sglang-wan22-ti2v-5b-h100",
            "image-build-sglang-diffusion",
        ),
        (
            CUDA_BOOTSTRAP_STEPS,
            "/ci-cuda perf-sglang-npu-wan22-t2v-a14b-w8a8",
            "perf-sglang-npu-wan22-t2v-a14b-w8a8",
            "image-build-sglang-diffusion-npu",
        ),
        (
            CUDA_BOOTSTRAP_STEPS,
            "/ci-cuda perf-sglang-npu-minicpm-o-seed-tts",
            "perf-sglang-npu-minicpm-o-seed-tts",
            "image-build-sglang-omni-npu",
        ),
        (
            CUDA_BOOTSTRAP_STEPS,
            "/ci-cuda perf-sglang-npu-qwen3-tts-base-c64",
            "perf-sglang-npu-qwen3-tts-base-c64",
            "image-build-sglang-omni-npu",
        ),
        (
            CUDA_BOOTSTRAP_STEPS,
            "/ci-cuda :frame_with_picture: SGLang Diffusion · MiniMax-H3 T2VA · 4 A3 · 50 steps",
            "perf-sglang-npu-minimax-h3-t2va-4",
            "image-build-sglang-diffusion-npu",
        ),
        (
            NPU_BOOTSTRAP_STEPS,
            "/ci-npu perf-sglang-npu-minicpm-o-duplex-eval-c1",
            "perf-sglang-npu-minicpm-o-duplex-eval-c1",
            "image-build-sglang-omni-npu",
        ),
        (
            NPU_BOOTSTRAP_STEPS,
            "/ci-npu perf-sglang-npu-minicpm-o-seed-tts",
            "perf-sglang-npu-minicpm-o-seed-tts",
            "image-build-sglang-omni-npu",
        ),
        (
            NPU_BOOTSTRAP_STEPS,
            "/ci-npu perf-sglang-npu-minimax-h3-t2va-4",
            "perf-sglang-npu-minimax-h3-t2va-4",
            "image-build-sglang-diffusion-npu",
        ),
        (NPU_BOOTSTRAP_STEPS, "/ci-npu perf-sglang-qwen3-omni-seed-tts", None, None),
    ],
)
def test_comment_job_upload(monkeypatch, capsys, bootstrap, body, expected, image_key):
    monkeypatch.setenv("BUILDKITE_GITHUB_EVENT", "issue_comment")
    monkeypatch.setenv("BUILDKITE_PULL_REQUEST", "123")
    monkeypatch.delenv("BUILDKITE_PULL_REQUEST_LABELS", raising=False)
    monkeypatch.delenv("MIRROR_HW", raising=False)
    monkeypatch.setattr(sys, "argv", ["upload_pipeline.py", "--upload", str(bootstrap)])
    monkeypatch.delenv("OMNI_CI_DECLARATION_USER_IDS", raising=False)

    def read_webhook(args, **kwargs):
        assert args == ["buildkite-agent", "meta-data", "get", "buildkite:webhook"]
        return json.dumps({"action": "created", "comment": {"body": body}})

    uploads: list[str] = []
    artifact_uploads = []
    monkeypatch.setattr(upload_pipeline, "_upload_shard_file_lists", lambda: artifact_uploads.append(len(uploads)))
    monkeypatch.setattr(runtime_shard, "_write_file_shards", lambda root, slug, bins: None)
    timings = None
    if expected == "Simple Test":
        files = ["tests/test_first.py", "tests/test_second.py"]
        monkeypatch.setattr(runtime_shard, "discover_test_files", lambda command, root: files)
        monkeypatch.setattr(runtime_shard, "load_step_queues", dict)
        timings = {"Simple Test": dict.fromkeys(files, 900.0)}
    monkeypatch.setattr(upload_pipeline, "_shard_timings", lambda: timings)
    monkeypatch.setattr(upload_pipeline.subprocess, "check_output", read_webhook)
    monkeypatch.setattr(upload_pipeline, "_upload_to_buildkite", uploads.append)

    assert upload_pipeline.main() == (1 if expected is None else 0)
    if expected is None:
        assert not uploads
        assert not artifact_uploads
        assert capsys.readouterr().err
        return

    assert len(uploads) == 1
    assert artifact_uploads == [0]
    uploaded = yaml.safe_load(uploads[0])
    if image_key == "image-build-sglang-omni":
        (image,) = uploaded["steps"]
        assert image["key"] == image_key
        assert "if" not in image
        assert uploaded["env"]["BACKEND_COMPARISON_COMMIT"] == "${BUILDKITE_COMMIT}"
        assert image["command"].endswith(
            "build_weekly_comparison.py --only-models " + expected.removeprefix("perf-sglang-")
        )
        return
    image, job = uploaded["steps"]
    assert expected in (job.get("key"), job["label"].removesuffix(" · Shard %N/%t"))
    assert image["key"] == job["depends_on"] == image_key
    assert "if" not in job and "if" not in image
    assert "automatic_shard" not in job
    if str(expected).startswith("perf-sglang-"):
        assert job["artifact_paths"] == [
            "tests/dfx/perf/results/**/*.json",
            "tests/dfx/perf/results/**/*.jsonl",
            "tests/dfx/perf/results/**/*.yaml",
            "tests/dfx/perf/results/**/*.yml",
            "tests/dfx/perf/results/**/*.log",
            "tests/dfx/perf/results/**/*.txt",
        ]
        assert uploaded["env"]["BACKEND_COMPARISON_COMMIT"] == "${BUILDKITE_COMMIT}"
        command = str(job.get("command", ""))
        assert "BACKEND_COMPARISON_COMMIT" in command
        if image_key == "image-build-sglang-omni-npu":
            assert job["image"] == (
                "swr.cn-southwest-2.myhuaweicloud.com/modelfoundry/sglang-omni-comparison-npu:${BUILDKITE_COMMIT}-a3"
            )
            assert "build-comparison-image.sh --image-only" in image["command"]
        elif image_key == "image-build-sglang-diffusion-npu":
            assert job["image"] == (
                "swr.cn-southwest-2.myhuaweicloud.com/modelfoundry/"
                "sglang-omni-comparison-npu:${BUILDKITE_COMMIT}-a3-sglang-diffusion"
            )
            is_wan = expected == "perf-sglang-npu-wan22-t2v-a14b-w8a8"
            assert job["agents"] == {"queue": "ascend-a3", "resource_class": "npu-2" if is_wan else "npu-4"}
            assert "build-comparison-diffusion-image.sh --image-only" in image["command"]
            config = "test_wan22_t2v_a14b_w8a8_npu_sglang.json" if is_wan else "minimax_h3_t2va_npu_4.json"
            assert config in command
            assert "run_benchmark.py" in command
        else:
            plugin = next(iter(job["plugins"][0].values()))
            container_image = plugin["podSpec"]["containers"][0]["image"]
            suffix = "-sglang-diffusion" if image_key == "image-build-sglang-diffusion" else "-sglang-omni"
            assert container_image.endswith(f"$BUILDKITE_COMMIT{suffix}")
            recipe = (
                "docker/Dockerfile.sglang-diffusion" if suffix == "-sglang-diffusion" else "docker/Dockerfile.other"
            )
            assert recipe in image["command"]
            assert "check_vllm_runtime.py --benchmark-client" in command
    if expected == "Simple Test":
        ready = yaml.safe_load(CUDA_READY_YAML.read_text(encoding="utf-8"))
        source = next(step for step in _leaf_steps(ready["steps"]) if step.get("label") == expected)
        ordinary = _render_test_pipeline({"steps": [source]}, None, pipeline_path=CUDA_READY_YAML)["steps"][0]
        assert job == {**ordinary, "depends_on": image_key}
        assert job["parallelism"] == 2
        assert job["timeout_in_minutes"] == source["timeout_in_minutes"]


@pytest.mark.parametrize(
    ("bootstrap", "body", "expected"),
    [
        (
            CUDA_BOOTSTRAP_STEPS,
            "/ci-cuda Simple Test | merge/Distributed Test",
            ["image-build", "Simple Test", "Distributed Test"],
        ),
        (
            NPU_BOOTSTRAP_STEPS,
            "/ci-npu ready-platforms-test | ready-npu-ipc-weight-sharing",
            ["image-build-a3", "image-build-a2", "ready-platforms-test", "ready-npu-ipc-weight-sharing"],
        ),
        (
            CUDA_BOOTSTRAP_STEPS,
            "/ci-cuda perf-sglang-qwen-image-21-turbo-t2i | perf-sglang-qwen-image-21-turbo-edit",
            [
                "image-build-sglang-diffusion",
                "perf-sglang-qwen-image-21-turbo-t2i",
                "perf-sglang-qwen-image-21-turbo-edit",
            ],
        ),
        (CUDA_BOOTSTRAP_STEPS, "/ci-cuda ready/perf-sglang-qwen3-omni-seed-tts", []),
        (CUDA_BOOTSTRAP_STEPS, "/ci-cuda Simple Test | perf-sglang-qwen3-omni-seed-tts", []),
        (
            CUDA_BOOTSTRAP_STEPS,
            "/ci-cuda perf-sglang-qwen3-omni-duplex-eval-c1 | ?? SGLang-Omni ? Qwen3-Omni audiovisual DuplexEval ? 3 H100 ? C1",
            [],
        ),
        (CUDA_BOOTSTRAP_STEPS, "/ci-cuda Simple Test | unknown-job", []),
        (CUDA_BOOTSTRAP_STEPS, "/ci-cuda Simple Test | ready/Simple Test", []),
        (CUDA_BOOTSTRAP_STEPS, "/ci-cuda ready | Simple Test", []),
    ],
)
def test_comment_selects_multiple_jobs(monkeypatch, bootstrap, body, expected):
    code, uploads, _ = _comment_upload(monkeypatch, bootstrap, body)
    if not expected:
        assert code == 1
        assert uploads == []
        return

    assert code == 0
    (upload,) = uploads
    steps = yaml.safe_load(upload)["steps"]
    assert [step.get("key") or step["label"].removesuffix(" · Shard %N/%t") for step in steps] == expected
    image_count = 2 if bootstrap == NPU_BOOTSTRAP_STEPS else 1
    assert [step["depends_on"] for step in steps[image_count:]] == [expected[index % image_count] for index in range(2)]


def test_comment_combines_weekly_comparison_models(monkeypatch):
    code, uploads, _ = _comment_upload(
        monkeypatch, CUDA_BOOTSTRAP_STEPS, "/ci-cuda perf-sglang-qwen3-omni-seed-tts | perf-sglang-qwen3-tts-base-c1"
    )
    assert code == 0
    (upload,) = uploads
    (image,) = yaml.safe_load(upload)["steps"]
    assert image["key"] == "image-build-sglang-omni"
    assert image["command"].endswith("--only-models qwen3-omni-seed-tts,qwen3-tts-base-c1")


def test_ready_declaration_excludes_comparison_jobs():
    with pytest.raises(ValueError, match="no CUDA PR step"):
        upload_pipeline._render_selected_comment_jobs(
            "perf-sglang-qwen3-omni-seed-tts", CUDA_BOOTSTRAP_STEPS, required_tier="ready"
        )


def _comment_upload(
    monkeypatch,
    bootstrap: Path,
    body: str,
    *,
    changed_files: list[str] | None = None,
    pipeline: Path | None = None,
    declaration_ids: str = "",
) -> tuple[int, list[str], str]:
    monkeypatch.setenv("BUILDKITE_GITHUB_EVENT", "issue_comment")
    monkeypatch.setenv("BUILDKITE_PULL_REQUEST", "123")
    monkeypatch.setenv("OMNI_CI_DECLARATION_USER_IDS", declaration_ids)
    monkeypatch.setattr(
        upload_pipeline,
        "resolve_ci_context_from_git",
        lambda: CiContext(decision=resolve_ci_decision(changed_files), changed_files=changed_files),
    )
    monkeypatch.delenv("BUILDKITE_PULL_REQUEST_LABELS", raising=False)
    monkeypatch.delenv("MIRROR_HW", raising=False)
    target = bootstrap if pipeline is None else pipeline
    monkeypatch.setattr(sys, "argv", ["upload_pipeline.py", "--upload", str(target)])

    def read_webhook(args, **kwargs):
        assert args == ["buildkite-agent", "meta-data", "get", "buildkite:webhook"]
        return json.dumps({"action": "created", "comment": {"body": body}})

    uploads: list[str] = []
    monkeypatch.setattr(upload_pipeline, "_upload_shard_file_lists", lambda: None)
    monkeypatch.setattr(runtime_shard, "_write_file_shards", lambda root, slug, bins: None)
    monkeypatch.setattr(upload_pipeline, "_shard_timings", lambda: None)
    monkeypatch.setattr(upload_pipeline.subprocess, "check_output", read_webhook)
    monkeypatch.setattr(upload_pipeline, "_upload_to_buildkite", uploads.append)
    code = upload_pipeline.main()
    return code, uploads, ""


@pytest.mark.parametrize(
    ("bootstrap", "body"),
    [
        (NPU_BOOTSTRAP_STEPS, "/ci-npu merge"),
        (NPU_BOOTSTRAP_STEPS, "/ci-npu merge-test"),
        (NPU_BOOTSTRAP_STEPS, "/ci-npu weekly"),
        (NPU_BOOTSTRAP_STEPS, "/ci-npu weekly-test"),
        (CUDA_BOOTSTRAP_STEPS, "/ci-cuda retry"),
        (CUDA_BOOTSTRAP_STEPS, "/ci-cuda retry fail"),
    ],
)
def test_comment_tier_rejects_unsupported(monkeypatch, capsys, bootstrap, body):
    code, uploads, _ = _comment_upload(monkeypatch, bootstrap, body)
    assert code == 1
    assert not uploads
    err = capsys.readouterr().err
    assert err


@pytest.mark.parametrize("bootstrap", [CUDA_BOOTSTRAP_STEPS, NPU_BOOTSTRAP_STEPS])
@pytest.mark.parametrize(
    "selector", ["ready-test", "merge", "merge-test", "nightly", "nightly-test", "weekly", "weekly-test"]
)
def test_comment_unsupported_tier_is_rejected(monkeypatch, bootstrap, selector):
    platform = "npu" if bootstrap == NPU_BOOTSTRAP_STEPS else "cuda"
    code, uploads, _ = _comment_upload(monkeypatch, bootstrap, f"/ci-{platform} {selector}")
    assert code == 1
    assert not uploads


@pytest.mark.parametrize("bootstrap", [CUDA_BOOTSTRAP_STEPS, NPU_BOOTSTRAP_STEPS])
@pytest.mark.parametrize("suffix", ["", " ready"])
def test_ready_comment_runs_filtered_ready_without_declarations(monkeypatch, bootstrap, suffix):
    platform = bootstrap.parent.name
    body = f"/ci-{platform}{suffix}"
    changed = ["tests/e2e/online_serving/test_minicpmo_4_5_duplex_client_live.py"]
    monkeypatch.setattr(runtime_shard, "discover_test_files", lambda *args: [])
    code, uploads, _ = _comment_upload(monkeypatch, bootstrap, body, changed_files=changed)
    assert code == 0
    (upload,) = uploads
    steps = yaml.safe_load(upload)["steps"]
    keys = {step["key"] for step in steps}
    assert keys == {"upload-ready-pipeline"} | {
        step["key"]
        for step in yaml.safe_load(bootstrap.read_text())["steps"]
        if step["key"] in upload_pipeline.BOOTSTRAP_IMAGE_BUILD_KEYS
    }
    assert all("if" not in step for step in steps)

    ready = upload_pipeline._comment_test_yaml(bootstrap, platform, "ready")
    monkeypatch.setenv("BUILDKITE_STEP_KEY", "upload-ready-pipeline")
    code, uploads, _ = _comment_upload(monkeypatch, bootstrap, body, changed_files=changed, pipeline=ready)
    assert code == 0
    (upload,) = uploads
    monkeypatch.setenv("BUILDKITE_GITHUB_EVENT", "pull_request")
    assert upload == upload_pipeline._render_pipeline(ready.resolve())
    assert "Duplex" in upload
    assert "Wan22" not in upload


@pytest.mark.parametrize("bootstrap", [CUDA_BOOTSTRAP_STEPS, NPU_BOOTSTRAP_STEPS])
@pytest.mark.parametrize("suffix", ["", " ready"])
@pytest.mark.parametrize("declaration", [None, "missing-job"])
def test_ready_comment_respects_ready_skip(monkeypatch, bootstrap, suffix, declaration):
    monkeypatch.setattr(upload_pipeline, "_declared_ready_jobs", lambda *args: declaration)
    code, uploads, _ = _comment_upload(
        monkeypatch, bootstrap, f"/ci-{bootstrap.parent.name}{suffix}", changed_files=["docs/a.md"]
    )
    assert code == 0
    assert not uploads


@pytest.mark.parametrize(
    ("pipeline", "step_key"),
    [
        (CUDA_READY_YAML, "upload-ci-pipeline"),
        (NIGHTLY_YAML, "upload-ci-pipeline"),
        (NIGHTLY_YAML, "upload-ready-pipeline"),
    ],
)
def test_comment_cannot_upload_a_test_pipeline_directly(monkeypatch, pipeline, step_key):
    monkeypatch.setenv("BUILDKITE_STEP_KEY", step_key)
    code, uploads, _ = _comment_upload(monkeypatch, CUDA_BOOTSTRAP_STEPS, "/ci-cuda nightly", pipeline=pipeline)
    assert code == 1
    assert not uploads


@pytest.mark.parametrize(
    "bootstrap,tier",
    [(CUDA_BOOTSTRAP_STEPS, tier) for tier in ("ready", "merge", "nightly", "weekly")]
    + [(NPU_BOOTSTRAP_STEPS, tier) for tier in ("ready", "nightly")],
)
def test_comment_single_job_remains_available_in_each_tier(monkeypatch, bootstrap, tier):
    platform = "npu" if bootstrap == NPU_BOOTSTRAP_STEPS else "cuda"
    path = upload_pipeline._comment_test_yaml(bootstrap, platform, tier)
    source = yaml.safe_load(path.read_text(encoding="utf-8"))
    job = next(
        step
        for group in source["steps"]
        for step in group.get("steps", [])
        if (step.get("command") or step.get("commands")) and not {"if", "skip"}.intersection(step)
    )
    selector = job.get("key") or job["label"]
    code, uploads, _ = _comment_upload(monkeypatch, bootstrap, f"/ci-{platform} {tier}/{selector}")
    assert code == 0
    assert len(uploads) == 1
    steps = yaml.safe_load(uploads[0])["steps"]
    assert len(steps) == 2
    assert steps[0]["key"] in upload_pipeline.BOOTSTRAP_IMAGE_BUILD_KEYS
    assert steps[1]["depends_on"] == steps[0]["key"]


@pytest.mark.parametrize("bootstrap", [CUDA_BOOTSTRAP_STEPS, NPU_BOOTSTRAP_STEPS])
@pytest.mark.parametrize(
    ("label", "labels"),
    [("npu-test", ["npu-test"]), ("nightly-test", ["ready", "nightly-test"]), ("docs", ["ready", "docs"])],
)
def test_label_event_uses_regular_bootstrap(monkeypatch, bootstrap, label, labels):
    monkeypatch.setenv("OMNI_CI_DECLARATION_USER_IDS", "101")
    monkeypatch.setenv("BUILDKITE_GITHUB_EVENT", "pull_request")
    monkeypatch.setenv("BUILDKITE_GITHUB_ACTION", "labeled")
    payload = {"label": {"name": label}, "pull_request": {"labels": [{"name": name} for name in labels]}}
    monkeypatch.setattr(upload_pipeline, "_github_webhook_payload", lambda: payload)
    monkeypatch.setattr(sys, "argv", ["upload_pipeline.py", "--upload", str(bootstrap)])
    uploads: list[str] = []

    def render_pipeline(path, *, force_all, e2e_only):
        assert path == upload_pipeline.ROOT / bootstrap
        assert not force_all and not e2e_only
        return "regular bootstrap"

    monkeypatch.setattr(upload_pipeline, "_render_pipeline", render_pipeline)
    monkeypatch.setattr(upload_pipeline, "_upload_to_buildkite", uploads.append)
    assert upload_pipeline.main() == 0
    assert uploads == ["regular bootstrap"]


@pytest.mark.parametrize("configured_ids", [None, "", " , ", "OWNER,*,invalid"])
def test_ready_label_without_declaration_ids_skips_lookup(monkeypatch, configured_ids):
    monkeypatch.setenv("BUILDKITE_GITHUB_EVENT", "pull_request")
    monkeypatch.setenv("BUILDKITE_GITHUB_ACTION", "labeled")
    if configured_ids is None:
        monkeypatch.delenv("OMNI_CI_DECLARATION_USER_IDS", raising=False)
    else:
        monkeypatch.setenv("OMNI_CI_DECLARATION_USER_IDS", configured_ids)
    monkeypatch.setattr(sys, "argv", ["upload_pipeline.py", "--upload", str(CUDA_BOOTSTRAP_STEPS)])
    monkeypatch.setattr(upload_pipeline, "_github_webhook_payload", lambda: pytest.fail("unexpected webhook lookup"))
    monkeypatch.setattr(upload_pipeline, "_render_pipeline", lambda *args, **kwargs: "regular bootstrap")
    monkeypatch.setattr(upload_pipeline, "_upload_shard_file_lists", lambda: None)
    uploads: list[str] = []
    monkeypatch.setattr(upload_pipeline, "_upload_to_buildkite", uploads.append)
    assert upload_pipeline.main() == 0
    assert uploads == ["regular bootstrap"]


@pytest.mark.parametrize(
    ("bootstrap", "trigger", "mode", "selectors"),
    [
        (bootstrap, trigger, mode, selectors)
        for bootstrap, triggers, cases in [
            (
                CUDA_BOOTSTRAP_STEPS,
                ["ready", "npu-test", "cuda-test", "/ci-cuda", "/ci-cuda ready"],
                [
                    ("selected", "Simple Test | ready/Diffusion · Cache Test"),
                    ("old-head", "Simple Test"),
                    ("missing", "unknown-job"),
                    ("review-missing", "Simple Test | Entrypoints Test | Omni · Qwen3-Omni Test"),
                    ("invalid-job", "Simple Test | merge/Distributed Test"),
                    ("missing", "Simple Test | Distributed Test"),
                    ("invalid-job", "nightly/:full_moon: Entrypoint Test with H100"),
                ],
            ),
            (
                NPU_BOOTSTRAP_STEPS,
                ["ready", "npu-test", "cuda-test", "/ci-npu", "/ci-npu ready"],
                [
                    ("selected", "ready-platforms-test | ready/ready-npu-ipc-weight-sharing"),
                    ("old-head", "ready-platforms-test"),
                    ("invalid-job", "nightly/nightly-omni-performance-async-chunk"),
                    ("missing", "nightly-omni-performance-async-chunk"),
                    ("review-missing", "ready-platforms-test | ready/renamed-job"),
                ],
            ),
        ]
        for trigger in triggers
        for mode, selectors in cases
    ],
)
def test_ready_label_uses_job_declaration_for_build_head(monkeypatch, bootstrap, trigger, mode, selectors):
    head = "a" * 40
    old_head = "b" * 40
    platform = bootstrap.parent.name
    other_platform = "npu" if platform == "cuda" else "cuda"
    label_event = not trigger.startswith("/")
    monkeypatch.setenv("BUILDKITE_GITHUB_EVENT", "pull_request" if label_event else "issue_comment")
    monkeypatch.setenv("BUILDKITE_GITHUB_ACTION", "labeled" if label_event else "created")
    monkeypatch.setenv("BUILDKITE_PULL_REQUEST", "123")
    monkeypatch.setenv("BUILDKITE_COMMIT", head)
    monkeypatch.delenv("BUILDKITE_PULL_REQUEST_HEAD_COMMIT", raising=False)
    monkeypatch.setenv("OMNI_CI_DECLARATION_USER_IDS", "101, 202, ")
    monkeypatch.setattr(sys, "argv", ["upload_pipeline.py", "--upload", str(bootstrap)])
    payload: dict[str, object] = {"repository": {"full_name": "vllm-project/vllm-omni"}}
    if label_event:
        labels = ["ready"] if trigger == "ready" else ["ready", "npu-test", "cuda-test"]
        payload["label"] = {"name": trigger}
        payload["pull_request"] = {
            "number": 123,
            "head": {"sha": head},
            "labels": [{"name": name} for name in labels],
        }
    else:
        payload.update(action="created", issue={"number": 123}, comment={"body": trigger})
    monkeypatch.setattr(upload_pipeline, "_github_webhook_payload", lambda: payload)
    selected_head = old_head if mode == "old-head" else head
    author = {"id": 101 if platform == "cuda" else 202}
    comments: list[dict[str, object]] = [
        {"user": author, "body": f"ci-{platform} {selected_head} earlier-selection"},
        {
            "user": author,
            "author_association": "NONE",
            "body": f"Recommended CI\nci-{platform} {selected_head} {selectors}\nReview tier and CI rationale",
        },
        {"user": author, "body": f"ci-{other_platform} {head} ignored"},
        {"user": author, "body": f"/ci-{platform} {head} ignored"},
        {"user": {"id": 303}, "author_association": "OWNER", "body": f"ci-{platform} {head} untrusted"},
        {"user": None, "body": f"ci-{platform} {head} deleted-user"},
        {"user": author, "body": f"ci-{platform} {old_head} stale"},
    ]

    def list_comments(request, *, timeout):
        if "/pulls/123/reviews?" in request.full_url:
            if mode == "review-missing":
                review = dict(comments[1], state="COMMENTED", submitted_at="2026-01-02T00:00:00Z")
                return StringIO(json.dumps([review]))
            return StringIO("[]")
        if mode == "review-missing":
            return StringIO("[]")
        assert (
            request.full_url
            == "https://api.github.com/repos/vllm-project/vllm-omni/issues/123/comments?per_page=100&page=1"
        )
        return StringIO(json.dumps([dict(c, created_at="2026-01-01T00:00:00Z") for c in comments]))

    uploads: list[str] = []
    monkeypatch.setattr(upload_pipeline, "urlopen", list_comments)
    monkeypatch.setattr(upload_pipeline, "_render_pipeline", lambda *args, **kwargs: "regular bootstrap")
    monkeypatch.setattr(upload_pipeline, "_upload_shard_file_lists", lambda: None)
    monkeypatch.setattr(upload_pipeline, "_upload_to_buildkite", uploads.append)
    monkeypatch.setattr(upload_pipeline, "_shard_timings", lambda: None)
    monkeypatch.setattr(runtime_shard, "discover_test_files", lambda command, root: [])

    monkeypatch.setattr(
        upload_pipeline, "resolve_ci_context_from_git", lambda: CiContext(resolve_ci_decision(None), None)
    )
    if mode in {"missing", "review-missing"}:
        monkeypatch.setattr(upload_pipeline, "_render_test_pipeline", lambda *a, **kw: pytest.fail("partial selection"))
    rejected = mode == "invalid-job"
    assert upload_pipeline.main() == int(rejected)
    if mode == "selected":
        (upload,) = uploads
        assert upload != "regular bootstrap"
        steps = yaml.safe_load(upload)["steps"]
        expected = (
            ["image-build", "Simple Test", "Diffusion · Cache Test"]
            if platform == "cuda"
            else ["image-build-a3", "image-build-a2", "ready-platforms-test", "ready-npu-ipc-weight-sharing"]
        )
        assert [step.get("key") or step["label"] for step in steps] == expected
    elif rejected:
        assert not uploads
    elif label_event:
        assert uploads == ["regular bootstrap"]
    else:
        (upload,) = uploads
        assert "upload-ready-pipeline" in {step["key"] for step in yaml.safe_load(upload)["steps"]}


@pytest.mark.parametrize(
    ("bootstrap", "body", "expected"),
    [
        (CUDA_BOOTSTRAP_STEPS, "/ci-cuda Simple Test", ["Simple Test"]),
        (NPU_BOOTSTRAP_STEPS, "/ci-npu ready-platforms-test", ["ready-platforms-test"]),
        (CUDA_BOOTSTRAP_STEPS, "/ci-cuda Simple Test | merge/Distributed Test", ["Simple Test", "Distributed Test"]),
        (
            NPU_BOOTSTRAP_STEPS,
            "/ci-npu ready-platforms-test | ready-npu-ipc-weight-sharing",
            ["ready-platforms-test", "ready-npu-ipc-weight-sharing"],
        ),
    ],
)
def test_explicit_comment_skips_declaration_lookup(monkeypatch, bootstrap, body, expected):
    monkeypatch.setattr(upload_pipeline, "_declared_ready_jobs", lambda *args: pytest.fail("unexpected lookup"))
    monkeypatch.setattr(runtime_shard, "discover_test_files", lambda command, root: [])
    code, uploads, _ = _comment_upload(monkeypatch, bootstrap, body, declaration_ids="101")
    assert code == 0
    (upload,) = uploads
    jobs = yaml.safe_load(upload)["steps"][-len(expected) :]
    assert [job.get("key") or job["label"].removesuffix(" · Shard %N/%t") for job in jobs] == expected


@pytest.mark.parametrize("bootstrap", [CUDA_BOOTSTRAP_STEPS, NPU_BOOTSTRAP_STEPS])
@pytest.mark.parametrize("multiple", [False, True])
def test_explicit_missing_job_fails_without_fallback(monkeypatch, bootstrap, multiple, capsys):
    platform = bootstrap.parent.name
    valid = "Simple Test" if platform == "cuda" else "ready-platforms-test"
    selector = f"{valid} | missing-job" if multiple else "missing-job"
    monkeypatch.setattr(upload_pipeline, "_declared_ready_jobs", lambda *args: pytest.fail("unexpected lookup"))
    code, uploads, _ = _comment_upload(monkeypatch, bootstrap, f"/ci-{platform} {selector}", declaration_ids="101")
    assert code == 1
    assert not uploads
    assert "PR step matches 'missing-job'" in capsys.readouterr().err


@pytest.mark.parametrize("bootstrap", [CUDA_BOOTSTRAP_STEPS, NPU_BOOTSTRAP_STEPS])
@pytest.mark.parametrize("missing_first", [True, False])
@pytest.mark.parametrize(
    ("invalid", "error"),
    [
        ("merge/Distributed Test", "must belong to the ready CI tier"),
        ("nightly/job", "must belong to the ready CI tier"),
        ("ambiguous", "multiple .* PR steps match"),
    ],
)
def test_missing_declaration_job_cannot_mask_invalid_selector(
    tmp_path, monkeypatch, bootstrap, missing_first, invalid, error
):
    platform = bootstrap.parent.name
    ready = tmp_path / "ready.yml"
    group = {"group": "Ready", "steps": [{"label": "ambiguous"}, {"label": "ambiguous"}]}
    if platform == "cuda":
        group["depends_on"] = "upload-ready-pipeline"
    ready.write_text(yaml.safe_dump({"steps": [group]}), encoding="utf-8")
    monkeypatch.setattr(upload_pipeline, "_comment_test_yaml", lambda *args: ready)

    selector = f"missing-job | {invalid}" if missing_first else f"{invalid} | missing-job"
    with pytest.raises(ValueError, match=error):
        upload_pipeline._render_declared_ready_jobs(selector, bootstrap)


@pytest.mark.parametrize("trigger", ["ready", "/ci-cuda", "/ci-cuda ready"])
@pytest.mark.parametrize("source", ["comments", "reviews"])
@pytest.mark.parametrize("outcome", ["success", "timeout", "unavailable", "forbidden"])
def test_ready_declaration_pagination_and_retries(monkeypatch, trigger, outcome, source):
    head = "a" * 40
    label = trigger == "ready"
    monkeypatch.setenv("BUILDKITE_GITHUB_EVENT", "pull_request" if label else "issue_comment")
    monkeypatch.setenv("BUILDKITE_GITHUB_ACTION", "labeled" if label else "created")
    monkeypatch.setenv("BUILDKITE_PULL_REQUEST", "123")
    monkeypatch.setenv("BUILDKITE_PULL_REQUEST_HEAD_COMMIT", head)
    monkeypatch.setenv("OMNI_CI_DECLARATION_USER_IDS", "101")
    monkeypatch.setattr(sys, "argv", ["upload_pipeline.py", "--upload", str(CUDA_BOOTSTRAP_STEPS)])
    payload: dict[str, object] = {"repository": {"full_name": "vllm-project/vllm-omni"}}
    if label:
        payload.update(label={"name": "ready"}, pull_request={"number": 123, "head": {"sha": head}})
    else:
        payload.update(action="created", issue={"number": 123}, comment={"body": trigger})
    monkeypatch.setattr(upload_pipeline, "_github_webhook_payload", lambda: payload)
    monkeypatch.setattr(upload_pipeline, "resolve_ci_context_from_git", lambda: pytest.fail("unexpected fallback"))
    pages: list[int] = []
    delays: list[int] = []
    uploads: list[str] = []

    def entry(job, second):
        item = {"user": {"id": 101}, "body": f"ci-cuda {head} {job}"}
        timestamp = f"2026-01-01T00:00:0{second}Z"
        if source == "reviews":
            return dict(item, state="COMMENTED", submitted_at=timestamp)
        return dict(item, created_at=timestamp)

    def list_comments(request, *, timeout):
        if f"/{source}?" not in request.full_url:
            if source == "comments":
                prior = dict(entry("Simple Test", 0), state="COMMENTED", submitted_at="2026-01-01T00:00:00Z")
                return StringIO(json.dumps([prior]))
            return StringIO("[]")
        page = int(request.full_url.rsplit("=", 1)[1])
        pages.append(page)
        if page == 1:
            return StringIO(json.dumps([entry("Simple Test", 1)] * 100))
        assert page == 2
        if outcome == "forbidden":
            raise HTTPError(request.full_url, 403, "Forbidden", Message(), None)
        if outcome == "timeout":
            raise TimeoutError("request timed out")
        if outcome == "unavailable" or len(pages) == 2:
            raise HTTPError(request.full_url, 503, "Unavailable", Message(), None)
        if len(pages) == 3:
            raise URLError("connection reset")
        return StringIO(json.dumps([entry("Diffusion · Cache Test", 2)]))

    monkeypatch.setattr(upload_pipeline, "urlopen", list_comments)
    monkeypatch.setattr(upload_pipeline, "sleep", delays.append)
    monkeypatch.setattr(upload_pipeline, "_upload_shard_file_lists", lambda: None)
    monkeypatch.setattr(upload_pipeline, "_upload_to_buildkite", uploads.append)
    monkeypatch.setattr(upload_pipeline, "_shard_timings", lambda: None)
    monkeypatch.setattr(runtime_shard, "discover_test_files", lambda command, root: [])
    assert upload_pipeline.main() == (0 if outcome == "success" else 1)
    assert pages == ([1, 2] if outcome == "forbidden" else [1, 2, 2, 2])
    assert delays == ([] if outcome == "forbidden" else [1, 2])
    if outcome == "success":
        (upload,) = uploads
        assert [step.get("key") or step["label"] for step in yaml.safe_load(upload)["steps"]] == [
            "image-build",
            "Diffusion · Cache Test",
        ]
    else:
        assert not uploads


@pytest.mark.parametrize("retry_after", ["5", "60", "invalid"])
def test_comment_page_respects_bounded_retry_after(monkeypatch, retry_after):
    headers = Message()
    headers["Retry-After"] = retry_after
    delays: list[int] = []

    def rate_limited(request, *, timeout):
        raise HTTPError(request.full_url, 429, "Too Many Requests", headers, None)

    monkeypatch.setattr(upload_pipeline, "urlopen", rate_limited)
    monkeypatch.setattr(upload_pipeline, "sleep", delays.append)
    with pytest.raises(HTTPError):
        upload_pipeline._fetch_comment_page(Request("https://api.github.com/"))
    assert delays == ([5, 5] if retry_after == "5" else [])


@pytest.mark.parametrize("merge_checkout", [False, True])
@pytest.mark.parametrize("event", ["pull_request", "issue_comment"])
def test_ready_declarations_share_one_review_for_pr_head(monkeypatch, merge_checkout, event):
    head, merge = "a" * 40, "b" * 40
    monkeypatch.setenv("BUILDKITE_PULL_REQUEST", "123")
    monkeypatch.setenv("BUILDKITE_COMMIT", merge if merge_checkout else head)
    if merge_checkout:
        monkeypatch.setenv("BUILDKITE_PULL_REQUEST_HEAD_COMMIT", head)
    else:
        monkeypatch.delenv("BUILDKITE_PULL_REQUEST_HEAD_COMMIT", raising=False)

    payload: dict[str, object] = {"repository": {"full_name": "vllm-project/vllm-omni"}}
    if event == "pull_request":
        payload["pull_request"] = {"number": 123, "head": {"sha": head}}
    else:
        payload["issue"] = {"number": 123}
    cuda = "Simple Test | Omni · MiniCPM-o 4.5 Online Test"
    npu = "Omni · MiniCPM-o 4.5 Test"
    review = (
        "Advisory score: 100/100\r\n\r\nReview Tier: T2 · Domain expert\r\n\r\nRecommended CI\r\n"
        f"ci-cuda {head} earlier-selection\r\nci-cuda {head} {cuda}\r\nci-npu {head} {npu}\r\n"
        "Review tier and CI rationale"
    )
    comments = [
        {"user": {"id": 101}, "body": review},
        {"user": {"id": 101}, "body": f"ci-cuda {merge} wrong-commit"},
        {"user": {"id": 101}, "body": f"ci-npu {head[:7]} short-sha"},
        {"user": {"id": 101}, "body": f"Example: ci-npu {head} inline\n> ci-cuda {head} quoted"},
        {"user": {"id": 303}, "body": f"ci-cuda {head} ignored\nci-npu {head} ignored"},
    ]

    def list_declarations(request, *, timeout):
        if "/pulls/123/reviews?" in request.full_url:
            return StringIO(
                json.dumps([dict(c, state="COMMENTED", submitted_at="2026-01-01T00:00:00Z") for c in comments])
            )
        return StringIO("[]")

    monkeypatch.setattr(upload_pipeline, "urlopen", list_declarations)
    assert upload_pipeline._declared_ready_jobs("cuda", payload, {"101"}) == cuda
    assert upload_pipeline._declared_ready_jobs("npu", payload, {"101"}) == npu


@pytest.mark.parametrize(
    ("state", "submitted_at", "expected"),
    [
        ("COMMENTED", "2026-01-01T00:00:03Z", "review-job"),
        ("APPROVED", "2026-01-01T00:00:03Z", "review-job"),
        ("CHANGES_REQUESTED", "2026-01-01T00:00:03Z", "review-job"),
        ("COMMENTED", "2026-01-01T00:00:01Z", "comment-job"),
        ("COMMENTED", "2026-01-01T00:00:02Z", "comment-job"),
        ("PENDING", None, "comment-job"),
        ("DISMISSED", "2026-01-01T00:00:03Z", "comment-job"),
    ],
)
def test_latest_ready_declaration_across_comments_and_reviews(monkeypatch, state, submitted_at, expected):
    head = "a" * 40
    monkeypatch.setenv("BUILDKITE_PULL_REQUEST", "123")
    monkeypatch.setenv("BUILDKITE_PULL_REQUEST_HEAD_COMMIT", head)
    payload = {"repository": {"full_name": "vllm-project/vllm-omni"}, "issue": {"number": 123}}
    comment = {
        "user": {"id": 101},
        "created_at": "2026-01-01T00:00:02Z",
        "updated_at": "2026-01-01T00:00:05Z",
        "body": f"ci-cuda {head} comment-job",
    }
    review = {
        "user": {"id": 202, "type": "Bot"},
        "state": state,
        "submitted_at": submitted_at,
        "body": f"**Recommended CI**\n\nci-cuda {head} review-job",
    }
    responses = {
        "issues/123/comments": [comment],
        "pulls/123/reviews": [
            review,
            dict(review, body=None),
            dict(review, user={"id": 303}, body=f"ci-cuda {head} ignored"),
        ],
    }

    def fetch(request, *, timeout):
        endpoint = request.full_url.split("/vllm-omni/")[1].split("?")[0]
        return StringIO(json.dumps(responses[endpoint]))

    monkeypatch.setattr(upload_pipeline, "urlopen", fetch)
    assert upload_pipeline._declared_ready_jobs("cuda", payload, {"101", "202"}) == expected


def test_ready_declaration_rejects_mismatched_webhook_head(monkeypatch):
    monkeypatch.setenv("BUILDKITE_PULL_REQUEST", "123")
    monkeypatch.setenv("BUILDKITE_PULL_REQUEST_HEAD_COMMIT", "a" * 40)
    monkeypatch.setenv("BUILDKITE_COMMIT", "b" * 40)
    payload = {
        "repository": {"full_name": "vllm-project/vllm-omni"},
        "pull_request": {"number": 123, "head": {"sha": "b" * 40}},
    }
    monkeypatch.setattr(upload_pipeline, "urlopen", lambda request, timeout: pytest.fail("unexpected lookup"))
    with pytest.raises(ValueError, match="webhook does not match"):
        upload_pipeline._declared_ready_jobs("cuda", payload, {"101"})


@pytest.mark.parametrize("pytest_exit", [0, 1, 124])
def test_minicpmo_duplex_command_runs_from_sh_and_preserves_pytest_status(tmp_path, monkeypatch, pytest_exit):
    doc = yaml.safe_load(CUDA_READY_YAML.read_text())
    label = "Omni · MiniCPM-o 4.5 Duplex E2E Test"
    step = next(step for step in _leaf_steps(doc["steps"]) if step.get("label") == label)
    # Build 19334 runs the workload under /bin/sh. Exercise that entrypoint,
    # without starting a real server or loading model weights.
    calls_path = tmp_path / "pytest-call.json"
    executable = tmp_path / "pytest"
    executable.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "with open(os.environ['PYTEST_CALLS'], 'w') as output:\n"
        "    json.dump(sys.argv[1:], output)\n"
        "print('pytest-stdout')\n"
        "print('pytest-stderr', file=sys.stderr)\n"
        "sys.exit(int(os.environ['PYTEST_EXIT']))\n"
    )
    executable.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("PYTEST_CALLS", str(calls_path))
    monkeypatch.setenv("PYTEST_EXIT", str(pytest_exit))
    result = subprocess.run(
        ["/bin/sh", "-e", "-c", "\n".join(step["commands"])],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == pytest_exit, result.stderr
    args = json.loads(calls_path.read_text())
    assert "tests/e2e/online_serving/test_minicpmo_4_5_duplex_recognition.py" in args
    assert args[args.index("-m") + 1] == "(core_model or advanced_model) and cuda"
    assert "pytest-stdout" in result.stdout
    assert "pytest-stderr" in result.stderr


def test_minicpmo_ascend_runtime_selects_ready_and_nightly_jobs() -> None:
    sources = (
        "vllm_omni/platforms/npu/models/minicpmo_dspark_sampler.py",
        "vllm_omni/platforms/npu/models/minicpmo_worker.py",
        "vllm_omni/platforms/npu/models/minicpmo_runner.py",
        "vllm_omni/platforms/npu/models/minicpmo_talker_context.py",
        "vllm_omni/platforms/npu/models/minicpmo_talker_batched_decode.py",
        "vllm_omni/platforms/npu/models/minicpmo_talker_fused_decode.py",
        "vllm_omni/platforms/npu/minicpmo_shared_kv.py",
        "vllm_omni/platforms/npu/models/minicpmo_visual_precision.py",
    )
    jobs = {
        "ready": {
            "Omni · MiniCPM-o 4.5 Test",
            "Omni · MiniCPM-o 4.5 Duplex Test",
            "Omni · MiniCPM-o 4.5 Perf Test",
        },
        "nightly": {
            ":full_moon: Omni · MiniCPM-o 4.5 Test",
            ":full_moon: Omni · MiniCPM-o 4.5 · Duplex Test",
            ":full_moon: Omni · MiniCPM-o 4.5 · Perf Test (A3, 2 cards)",
        },
    }
    for lane, expected in jobs.items():
        pipeline = Path(f".buildkite/npu/test-npu-{lane}.yml")
        doc = yaml.safe_load(pipeline.read_text(encoding="utf-8"))
        for source in sources:
            filtered = filter_pipeline_by_source_dependencies(doc, [source], pipeline_path=pipeline)
            selected = {step.get("label") for step in _leaf_steps(filtered["steps"])}
            missing = expected - selected
            assert not missing, f"{source} did not select {sorted(missing)} in {lane}"


def test_bootstrap_if_injected_by_step_key() -> None:
    rendered = _render_bootstrap_pipeline(
        BOOTSTRAP_STEPS_TEMPLATE,
        decision=resolve_ci_decision([]),
        path=Path(".buildkite/npu/bootstrap-upload-steps.yml"),
    )
    doc = yaml.safe_load(rendered)
    by_key = {step["key"]: step for step in doc["steps"]}
    assert "image-build" in by_key
    # Unconditional image has no ``if`` (Buildkite rejects YAML bool if: true).
    assert "if" not in by_key["image-build"]
    assert isinstance(by_key["upload-ready-pipeline"]["if"], str)
    assert isinstance(by_key["upload-nightly-pipeline"]["if"], str)


def test_bootstrap_steps_loaded_from_file() -> None:
    steps = _load_bootstrap_steps(CUDA_BOOTSTRAP_STEPS)
    assert "key: image-build" in steps
    assert "key: upload-ready-pipeline" in steps
    assert "placeholder:" not in steps


def test_backend_comparison_entry_excludes_regular_cuda_pipeline() -> None:
    entry = yaml.safe_load(Path(".buildkite/cuda/pipeline.yml").read_text())
    steps = {step["key"]: step for step in entry["steps"]}
    assert set(steps) == {"upload-ci-pipeline", "upload-backend-comparison"}
    regular = steps["upload-ci-pipeline"]
    comparison = steps["upload-backend-comparison"]
    # Both routes exclude/include explicit schedule requests symmetrically;
    # the execution/condition matrix is in test_backend_comparison_schedule.py.
    assert regular["if"] == (
        'build.source_event == "issue_comment" || '
        '((build.env("BACKEND_COMPARISON_PLATFORM") == null || build.env("BACKEND_COMPARISON_PLATFORM") == "") && '
        '(build.env("BACKEND_COMPARISON_ONLY") == null || build.env("BACKEND_COMPARISON_ONLY") == "") && '
        'build.branch != "refs/pull/1994/head" && '
        '(build.branch == "main" || !(build.pull_request.labels includes "backend-comparison-test")))'
    )
    assert comparison["if"] == (
        'build.source_event != "issue_comment" && '
        '!(build.pull_request.labels includes "backend-comparison-test" && '
        'build.pull_request.labels includes "npu-test") && '
        '((build.env("BACKEND_COMPARISON_PLATFORM") != null && build.env("BACKEND_COMPARISON_PLATFORM") != "") || '
        '(build.env("BACKEND_COMPARISON_ONLY") != null && build.env("BACKEND_COMPARISON_ONLY") != "") || '
        'build.branch == "refs/pull/1994/head" || '
        '(build.branch != "main" && build.pull_request.labels includes "backend-comparison-test"))'
    )
    assert regular["commands"] == [
        "python3 .buildkite/common/scripts/upload_pipeline.py --upload .buildkite/cuda/bootstrap-upload-steps.yml"
    ]
    command = comparison["commands"][0]
    assert command.count("comparison_smoke_pipeline.py --render | buildkite-agent pipeline upload") == 2
    assert "pipeline upload .buildkite/cuda/test-sglang-omni.yml" not in command
    assert "depends_on" not in comparison
    assert comparison["agents"] == {"queue": "medium_cpu_queue_premerge"}


@pytest.mark.parametrize(
    "changed_file",
    [".buildkite/cuda/test-nightly.yml", "tests/dfx/perf/scripts/run_benchmark.py", "docs/foo.md"],
)
def test_regular_cuda_uploads_do_not_include_backend_comparison(changed_file: str) -> None:
    rendered = _render_bootstrap_pipeline(
        _load_bootstrap_steps(CUDA_BOOTSTRAP_STEPS),
        decision=resolve_ci_decision([changed_file]),
        path=CUDA_BOOTSTRAP_STEPS,
    )
    assert "backend-comparison-test" not in rendered
    assert "test-sglang-omni.yml" not in NIGHTLY_YAML.read_text()


def test_backend_comparison_pipeline_has_only_required_jobs() -> None:
    comparison = yaml.safe_load(Path(".buildkite/cuda/test-sglang-omni.yml").read_text())
    by_key = {step["key"]: step for step in comparison["steps"]}
    build = by_key["image-build-sglang-omni"]
    cuda_if = (
        'build.env("BACKEND_COMPARISON_PLATFORM") == null || '
        'build.env("BACKEND_COMPARISON_PLATFORM") == "" || '
        'build.env("BACKEND_COMPARISON_PLATFORM") == "cuda"'
    )
    assert "depends_on" not in build
    assert build["if"] == cuda_if
    assert build["timeout_in_minutes"] == 120
    assert by_key["image-build-sglang-omni-npu"]["timeout_in_minutes"] == 180
    expected = {
        "perf-sglang-qwen3-omni-seed-tts": ("tests/dfx/perf/adapters/qwen3_omni_seed_tts_h100.json", "h100_2"),
        "perf-sglang-qwen3-tts-base-c64": ("tests/dfx/perf/adapters/qwen3_tts_base_h100_c64.json", "h100_2"),
        "perf-sglang-minicpm-o-seed-tts": ("tests/dfx/perf/adapters/minicpmo_seed_tts_h100.json", "h100_1"),
        "perf-sglang-minicpm-o-duplex-eval-c1": (
            "tests/dfx/perf/adapters/minicpmo_duplex_eval_c1_h100.json",
            "h100_2",
        ),
        "perf-sglang-qwen3-omni-duplex-eval-c1": (
            "tests/dfx/perf/adapters/qwen3_omni_duplex_eval_c1_h100.json",
            "h100_3",
        ),
        "perf-sglang-qwen3-omni-duplex-eval-c8": (
            "tests/dfx/perf/adapters/qwen3_omni_duplex_eval_c8_h100.json",
            "h100_3",
        ),
        "perf-sglang-qwen-image-21-turbo-t2i": (
            "tests/dfx/perf/adapters/qwen_image_21_turbo_t2i_h100.json",
            "h100_1",
        ),
        "perf-sglang-qwen-image-21-turbo-edit": (
            "tests/dfx/perf/adapters/qwen_image_21_turbo_edit_h100.json",
            "h100_1",
        ),
        "perf-sglang-minimax-h3-image-h100-1": (
            "tests/dfx/perf/adapters/minimax_h3_image_h100_1.json",
            "h100_1",
        ),
        "perf-sglang-minimax-h3-image-h100-4": (
            "tests/dfx/perf/adapters/minimax_h3_image_h100_4.json",
            "h100_4",
        ),
        "perf-sglang-lingbot-world-realtime-h100-4": (
            "tests/dfx/perf/adapters/lingbot_world_realtime_h100_usp4.json",
            "h100_4",
        ),
        "perf-sglang-minimax-h3-t2va-h100-4": (
            "tests/dfx/perf/adapters/minimax_h3_t2va_h100_4.json",
            "h100_4",
        ),
    }
    diffusion_keys = {
        "perf-sglang-qwen-image-21-turbo-t2i",
        "perf-sglang-qwen-image-21-turbo-edit",
        "perf-sglang-minimax-h3-image-h100-1",
        "perf-sglang-minimax-h3-image-h100-4",
        "perf-sglang-minimax-h3-t2va-h100-4",
        "perf-sglang-lingbot-world-realtime-h100-4",
    }
    assert "perf-sglang-hunyuan-image3-ar-dit" not in by_key
    assert "perf-sglang-hunyuan-image3-dit-sp4" not in by_key
    diffusion = by_key["image-build-sglang-diffusion"]
    assert diffusion["if"] == cuda_if
    assert diffusion["agents"] == {"queue": "medium_cpu_queue_premerge"}
    diffusion_command = "\n".join(diffusion["commands"])
    assert "docker/Dockerfile.sglang-diffusion" in diffusion_command
    assert "docker buildx build" in diffusion_command
    assert "--cache-from" in diffusion_command and "--cache-to" in diffusion_command
    assert "manual-sglang-diffusion-build-cache" in diffusion_command
    assert "${BUILDKITE_COMMIT}-sglang-diffusion" in diffusion_command
    assert "sglang-omni" not in diffusion_command
    omni_command = "\n".join(build["commands"])
    assert "build_weekly_comparison.py" in omni_command
    assert "docker buildx build" not in omni_command
    assert "nightly-sglang-omni-qwen3-omni" not in by_key
    assert "nightly-sglang-omni-qwen3-tts" not in by_key
    for key, (adapter, preset) in expected.items():
        step = by_key[key]
        assert step["if"] == cuda_if
        assert step["depends_on"] == (
            "image-build-sglang-diffusion" if key in diffusion_keys else "image-build-sglang-omni"
        )
        assert step["mirror_hardwares"] == preset
        assert "agents" not in step and "plugins" not in step and "image" not in step
        rendered = "\n".join(step["commands"])
        assert f"resolve_comparison_config --adapter {adapter}" in rendered
        assert "resolved.json" in rendered
        assert "test_qwen3_omni_sglang.json" not in rendered
        assert "test_qwen3_tts_sglang.json" not in rendered
        assert "test_cosmos3_t2i_sglang.json" not in rendered
        assert "test_hunyuanvideo15_sglang.json" not in rendered


def test_comparison_artifacts_exclude_media(tmp_path: Path) -> None:
    comparison = yaml.safe_load(Path(".buildkite/cuda/test-sglang-omni.yml").read_text())
    perf_steps = [step for step in comparison["steps"] if step["key"].startswith("perf-sglang-")]
    assert perf_steps
    result_paths = [
        "tests/dfx/perf/results/result_test.json",
        "tests/dfx/perf/results/generated/case/target-deploy.yaml",
        "tests/dfx/perf/results/case/responses/run-1/duplex_metrics.json",
        "tests/dfx/perf/results/case/responses/run-1/PR_correction/25.meta.json",
    ]
    media_paths = [
        "tests/dfx/perf/results/case/responses/run-1/PR_correction/.media/25/25.mp4",
        "tests/dfx/perf/results/case/responses/run-1/PR_correction/.media/25/25.mp3",
        "tests/dfx/perf/results/generated/case/output.wav",
        "tests/dfx/perf/results/generated/case/output.png",
    ]
    for name in result_paths + media_paths:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    for step in perf_steps:
        assert step["artifact_paths"] == [
            "tests/dfx/perf/results/**/*.json",
            "tests/dfx/perf/results/**/*.jsonl",
            "tests/dfx/perf/results/**/*.yaml",
            "tests/dfx/perf/results/**/*.yml",
            "tests/dfx/perf/results/**/*.log",
            "tests/dfx/perf/results/**/*.txt",
        ]
        matched = {
            path.relative_to(tmp_path).as_posix()
            for pattern in step["artifact_paths"]
            for path in tmp_path.glob(pattern)
        }
        assert matched == set(result_paths)


def test_npu_comparison_cases_ride_sglang_omni_yaml() -> None:
    comparison = yaml.safe_load(Path(".buildkite/cuda/test-sglang-omni.yml").read_text())
    by_key = {step["key"]: step for step in comparison["steps"]}
    image = by_key["image-build-sglang-omni-npu"]
    assert image["if"] == 'build.env("BACKEND_COMPARISON_PLATFORM") == "npu"'
    assert image["agents"] == {"queue": "ascend-a3", "resource_class": "npu-2"}
    assert image["commands"][-1] == "bash .buildkite/npu/scripts/build-comparison-image.sh --image-only"
    assert "nvidia.com/gpu" not in str(image["plugins"])
    expected = {
        "perf-sglang-npu-minicpm-o-duplex-eval-c1": (
            "tests/dfx/perf/adapters/minicpmo_duplex_eval_c1_npu.json",
            "a3_npu_2",
        ),
        "perf-sglang-npu-minicpm-o-duplex-eval-c8": (
            "tests/dfx/perf/adapters/minicpmo_duplex_eval_c8_npu.json",
            "a3_npu_2",
        ),
        "perf-sglang-npu-minicpm-o-seed-tts": ("tests/dfx/perf/adapters/minicpmo_seed_tts_npu.json", "a3_npu_2"),
        "perf-sglang-npu-qwen3-tts-base-c64": ("tests/dfx/perf/adapters/qwen3_tts_base_npu_c64.json", "a3_npu_2"),
    }
    for key, (adapter, preset) in expected.items():
        step = by_key[key]
        rendered = str(step)
        assert step["depends_on"] == "image-build-sglang-omni-npu"
        assert step["mirror_hardwares"] == preset
        assert "agents" not in step and "plugins" not in step and "image" not in step
        assert step["if"] == 'build.env("BACKEND_COMPARISON_PLATFORM") == "npu"'
        assert f"--adapter {adapter}" in step["commands"][-1]
        assert "nvidia.com/gpu" not in rendered
        assert "mithril-h100-pool" not in rendered
    minimax = by_key["perf-sglang-npu-minimax-h3-t2va-4"]
    assert minimax["depends_on"] == "image-build-sglang-diffusion-npu"
    assert minimax["mirror_hardwares"] == "a3_npu_4"
    assert "minimax_h3_t2va_npu_4.json" in str(minimax["commands"])
    diffusion = by_key["image-build-sglang-diffusion-npu"]
    assert diffusion["agents"] == {"queue": "ascend-a3", "resource_class": "npu-2"}
    assert diffusion["commands"][-1] == "bash .buildkite/npu/scripts/build-comparison-diffusion-image.sh --image-only"
    recipe = Path(".buildkite/npu/scripts/comparison_image.py").read_text()
    script = Path(".buildkite/npu/scripts/build-comparison-image.sh").read_text()
    assert "base-image-a3" in recipe
    assert "comparison_image.py" in script
    assert "910" not in recipe


def test_backend_comparison_client_matches_cuda_runtime_pin() -> None:
    standard = Path("docker/Dockerfile.ci").read_text()
    comparison = Path("docker/Dockerfile.other").read_text()
    for name in ("VLLM_VERSION", "VLLM_PRECOMPILED_WHEEL_COMMIT"):
        pin = next(line for line in standard.splitlines() if line.startswith(f"ARG {name}="))
        assert pin in comparison.splitlines()
    assert '"vllm==${VLLM_VERSION}"' in comparison
    assert "-r requirements/cuda-runtime.txt --override requirements/cuda-telemetry-overrides.txt" in comparison
    assert "tools/build_gradio_pillow13.py" in comparison
    assert "tools/prepare_ci_telemetry.py --check-runtime --repair-cusparselt" in comparison
    assert "check_vllm_runtime.py --benchmark-client" in comparison
    assert "--collect-only" in comparison
    assert "tests/dfx/perf/tests/test_tts.json" in comparison
    assert "test_qwen3_tts_sglang.json" not in comparison
    copy_at = comparison.index("\nCOPY . .\n")
    for earlier in (
        "apt-get install",
        "sglang-omni.git",
        "openucx/ucx.git",
        "qwen-tts==0.1.1",
        "sglang-flashinfer.txt",
        "build_gradio_pillow13.py",
    ):
        assert comparison.index(earlier) < copy_at
    for later in ("--reinstall-package vllm-omni", "--collect-only", "import load_tokenizer_weights"):
        assert copy_at < comparison.index(later)
    assert "apply_comparison_patches.py" not in comparison
    assert "ENV LD_PRELOAD" not in comparison
    assert "ENV LD_LIBRARY_PATH" not in comparison


def test_backend_comparison_deploy_uses_both_requested_gpus() -> None:
    from tests.dfx.perf.scripts.resolve_comparison_config import resolve_comparison_config

    config = resolve_comparison_config("tests/dfx/perf/adapters/qwen3_tts_base_h100_c64.json")[0]
    hardware = next(mark["hardware_marks"] for mark in config["mark"] if isinstance(mark, dict))
    assert hardware == {"res": {"cuda": "H100"}, "num_cards": 2}
    deploy = yaml.safe_load(Path(config["server_params"]["serve_args"]["config"]).read_text())
    (workload,) = config["benchmark_params"]
    assert (workload["num_prompts"], workload["max_concurrency"]) == ([128], [64])
    assert workload.get("seed_tts_wer_eval") is not True
    assert "SEED_TTS_SIM_EVAL" not in workload.get("benchmark_env", {})
    assert deploy["config_cls"] == "Qwen3TTSPipelineConfig"
    assert deploy["model_path"] == config["server_params"]["model"]
    assert deploy["stages"]["tts_engine"] == {"process": "pipeline", "gpu": 0}
    assert deploy["stages"]["vocoder"] == {"process": "vocoder", "gpu": 1}


def test_qwen3_omni_comparison_matches_seed_tts_source() -> None:
    from tests.dfx.perf.scripts.resolve_comparison_config import resolve_comparison_config

    config = resolve_comparison_config("tests/dfx/perf/adapters/qwen3_omni_seed_tts_h100.json")[0]
    assert config["server_type"] == "sglang-omni"
    hardware = next(mark["hardware_marks"] for mark in config["mark"] if isinstance(mark, dict))
    assert hardware == {"res": {"cuda": "H100"}, "num_cards": 2}
    deploy = yaml.safe_load(Path(config["server_params"]["serve_args"]["config"]).read_text())
    assert config["server_params"]["serve_args"]["config"].endswith("sgl_qwen3_omni.yaml")
    assert deploy["config_cls"] == "Qwen3OmniSpeechPipelineConfig"
    assert deploy["model_path"] == config["server_params"]["model"] == "Qwen/Qwen3-Omni-30B-A3B-Instruct"
    assert "max_sessions" not in deploy
    assert "processes" not in deploy
    assert {name: stage["gpu"] for name, stage in deploy["stages"].items()} == {
        "image_encoder": 0,
        "audio_encoder": 0,
        "thinker": 0,
        "talker_ar": 1,
        "code2wav": 0,
    }
    assert deploy["stages"]["code2wav"]["gpu_memory_fraction"] == 0.02
    assert deploy["stages"]["code2wav"]["factory"] == {
        "initial_codec_chunk_frames": 0,
        "stream_chunk_size": 10,
        "left_context_size": 25,
    }
    assert deploy["stages"]["talker_ar"]["factory"] == {
        "codec_coalesce_first_frames": 0,
        "codec_coalesce_early_frames": 10,
        "codec_coalesce_frames": 10,
    }
    by_name = {item["name"]: item for item in config["benchmark_params"]}
    assert list(by_name) == ["async-prefix-seed-tts-c1", "async-prefix-seed-tts-c64"]
    source = next(
        item
        for item in json.loads(Path("tests/dfx/perf/tests/test_qwen3_omni_non_full_duplex.json").read_text())
        if item["test_name"] == "test_qwen3_omni_datasets_cuda_async_seed"
    )
    official = {item["name"]: item for item in source["benchmark_params"]}
    assert (
        by_name["async-prefix-seed-tts-c1"]["num_prompts"],
        by_name["async-prefix-seed-tts-c1"]["max_concurrency"],
    ) == (
        [32],
        [1],
    )
    assert (
        by_name["async-prefix-seed-tts-c64"]["num_prompts"],
        by_name["async-prefix-seed-tts-c64"]["max_concurrency"],
    ) == ([1088], [64])
    for name, workload in by_name.items():
        baseline = official[name]
        assert (workload["dataset_name"], workload["max_concurrency"], workload["num_prompts"]) == (
            baseline["dataset_name"],
            baseline["max_concurrency"],
            baseline["num_prompts"],
        )
        assert workload["backend"] == "openai-chat-omni"
        assert workload["endpoint"] == "/v1/chat/completions"
        assert workload["omni_isolate_prefix_cache"] is True
        assert workload["benchmark_env"]["SEED_TTS_WER_EVAL"] == "0"
        assert workload["benchmark_env"]["SEED_TTS_UTMOS_EVAL"] == "0"
        assert workload["benchmark_env"].get("SEED_TTS_SIM_EVAL", "0") == "0"
        assert workload["seed_tts_wer_eval"] is False
        assert workload["result_validation"]["accuracy"] is False
        assert "min_seed_tts_mean_sim" not in workload["result_validation"].get("accuracy_baseline", {})
    assert deploy["stages"]["thinker"]["engine"]["disable_radix_cache"] is True
    assert deploy["stages"]["talker_ar"]["engine"]["disable_radix_cache"] is True
    assert "async_chunk" not in deploy
    gaps = by_name["async-prefix-seed-tts-c64"]["result_metadata"]["comparison_gaps"]
    assert any("chat client was kept by request" in gap for gap in gaps)
    assert any("sgl_qwen3_omni_session_h100.yaml" in gap for gap in gaps)


def test_backend_comparison_labels_skip_npu_entry_only_for_prs() -> None:
    entry = yaml.safe_load(Path(".buildkite/npu/pipeline-npu.yml").read_text())["steps"][0]
    assert entry["if"] == (
        'build.source_event == "issue_comment" || '
        '((build.env("BACKEND_COMPARISON_PLATFORM") == null || build.env("BACKEND_COMPARISON_PLATFORM") == "") && '
        '(build.env("BACKEND_COMPARISON_ONLY") == null || build.env("BACKEND_COMPARISON_ONLY") == "") && '
        'build.branch != "refs/pull/1994/head" && '
        '(build.branch == "main" || !(build.pull_request.labels includes "backend-comparison-test" || '
        'build.pull_request.labels includes "sglang-omni-test")))'
    )
    rendered = _render_bootstrap_pipeline(
        BOOTSTRAP_STEPS_TEMPLATE,
        decision=resolve_ci_decision(["docker/Dockerfile.other"]),
        path=Path(".buildkite/npu/bootstrap-upload-steps.yml"),
    )
    assert "sglang-omni-test" not in rendered
    assert "backend-comparison-test" not in rendered


def test_docs_only_allows_main_scheduled_nightly_weekly_only() -> None:
    """skip_all: no PR labels; main + NIGHTLY=1 / WEEKLY=1 / NON_CRITICAL=1 still gates scheduled CI."""
    rendered = _render(["docs/foo.md"])
    assert "key: image-build" in rendered
    assert "key: upload-nightly-pipeline" in rendered
    assert "key: upload-weekly-pipeline" in rendered
    # Scheduled main+WEEKLY=1 uploads L2/L3 with --e2e; NIGHTLY still gates L4 only.
    doc = yaml.safe_load(rendered)
    by_key = {step["key"]: step for step in doc["steps"]}
    assert "NIGHTLY" not in by_key["upload-ready-pipeline"]["if"]
    assert 'build.branch == "main"' in by_key["upload-ready-pipeline"]["if"]
    assert RELEASE_LINE_BUILDKITE_PATTERN in by_key["upload-ready-pipeline"]["if"]
    assert 'build.env("WEEKLY") == "1"' in by_key["upload-ready-pipeline"]["if"]
    assert "NIGHTLY" not in by_key["upload-merge-pipeline"]["if"]
    assert 'build.branch == "main"' in by_key["upload-merge-pipeline"]["if"]
    assert RELEASE_LINE_BUILDKITE_PATTERN in by_key["upload-merge-pipeline"]["if"]
    assert "build.pull_request.id == null" in by_key["upload-merge-pipeline"]["if"]
    assert 'build.env("WEEKLY") == "1"' in by_key["upload-merge-pipeline"]["if"]
    assert 'build.env("NIGHTLY") == "1"' in by_key["upload-nightly-pipeline"]["if"]
    assert RELEASE_LINE_BUILDKITE_PATTERN in by_key["upload-nightly-pipeline"]["if"]
    assert RELEASE_LINE_BUILDKITE_PATTERN in by_key["upload-weekly-pipeline"]["if"]
    assert 'build.env("WEEKLY") == "1"' in rendered
    assert 'build.env("NON_CRITICAL") == "1"' in rendered
    assert "nightly-test" not in rendered
    assert "weekly-test" not in rendered
    assert "merge-test" not in rendered
    assert 'labels includes "ready"' not in rendered
    assert "if: false" not in rendered


def test_npu_docs_only_does_not_upload_ready_on_nightly() -> None:
    """NPU skip_all: scheduled NIGHTLY still uploads L4, not L2 ready."""
    rendered = _render_bootstrap_pipeline(
        BOOTSTRAP_STEPS_TEMPLATE,
        decision=resolve_ci_decision(["docs/foo.md"]),
        path=Path(".buildkite/npu/bootstrap-upload-steps.yml"),
    )
    doc = yaml.safe_load(rendered)
    by_key = {step["key"]: step for step in doc["steps"]}
    assert "upload-ready-pipeline" not in by_key
    assert 'build.env("NIGHTLY") == "1"' in by_key["upload-nightly-pipeline"]["if"]


def test_nightly_gate_is_scheduled_only() -> None:
    assert 'build.env("NIGHTLY") == "1"' in NIGHTLY_MAIN_IF
    assert "labels" not in NIGHTLY_MAIN_IF
    forbidden = (
        'includes "omni-test"',
        'includes "tts-test"',
        'includes "diffusion-x2iat-test"',
        'includes "diffusion-x2v-test"',
    )
    for needle in forbidden:
        assert needle not in NIGHTLY_MAIN_IF
    for path in (
        Path(".buildkite/cuda/test-nightly.yml"),
        Path(".buildkite/npu/test-npu-nightly.yml"),
        Path(".buildkite/common/scripts/ci_conditions.py"),
        Path(".buildkite/common/scripts/upload_pipeline.py"),
    ):
        text = path.read_text(encoding="utf-8")
        for needle in forbidden:
            assert needle not in text, f"{path} still references {needle}"


def test_yaml_gated_l45_only_does_not_unconditionally_build_image() -> None:
    rendered = _render([".buildkite/cuda/test-nightly.yml"])
    assert "if: true" not in rendered
    assert 'build.env("NIGHTLY") == "1"' in rendered
    assert 'labels includes "nightly-test"' not in rendered
    assert 'build.env("WEEKLY") == "1"' in rendered
    assert 'labels includes "weekly-test"' not in rendered
    # L2/L3 upload steps are unconditionally disabled → omitted from pipeline
    assert "key: upload-ready-pipeline" not in rendered
    assert "key: upload-merge-pipeline" not in rendered
    assert "key: upload-weekly-pipeline" in rendered


def test_yaml_gated_l2_still_enables_image_via_ready_base() -> None:
    rendered = _render([".buildkite/cuda/test-ready.yml"])
    assert 'build.pull_request.labels includes "ready"' in rendered
    assert "if: true" not in rendered


def test_mirror_hardwares_l4_1_expands_to_agents_and_plugins(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("upload_pipeline._get_mirror_hw_selector", lambda: "")
    doc = {
        "steps": [
            {
                "label": "Simple Test",
                "mirror_hardwares": "l4_1",
                "commands": ["pytest -sv tests/example"],
            },
        ],
    }
    rendered = _render_test_pipeline(doc, changed_files=None)
    step = rendered["steps"][0]
    assert "mirror_hardwares" not in step
    assert step["agents"]["queue"] == "l4-k8s"
    assert step["retry"] == _load_mirror_hardwares()["l4_1"]["retry"]
    container = step["plugins"][0]["kubernetes"]["podSpec"]["containers"][0]
    assert container["image"].endswith("$BUILDKITE_COMMIT")
    assert container["resources"]["limits"]["nvidia.com/gpu"] == 1
    env_names = {item["name"] for item in container["env"]}
    assert "VLLM_CI_HF_TOKEN" in env_names
    assert "HF_TOKEN" not in env_names
    assert step["commands"] == [
        CUDA_HF_TOKEN_EXPORT,
        ". .buildkite/cuda/scripts/setup_cuda_compat.sh",
        "python3 .buildkite/cuda/scripts/check_vllm_runtime.py",
        "pytest -sv tests/example",
    ]


def test_every_hardware_preset_uses_shared_retry() -> None:
    presets = _load_mirror_hardwares()
    assert presets
    for preset in presets.values():
        assert preset["retry"]["manual"] == {"permit_on_passed": True}
        assert preset["retry"]["automatic"] == [
            {"exit_status": -1, "limit": 1},
            {"exit_status": 128, "limit": 1},
            {"exit_status": 42, "limit": 2},
            {"signal_reason": "agent_stop", "limit": 1},
            {"signal_reason": "agent_refused", "limit": 1},
        ]


def test_cpu_step_does_not_gain_hardware_retry() -> None:
    rendered = _render_test_pipeline(
        {
            "steps": [
                {
                    "label": "CPU report",
                    "commands": ["echo ok"],
                    "agents": {"queue": "medium_cpu_queue_premerge"},
                },
            ],
        },
        changed_files=None,
    )
    assert "retry" not in rendered["steps"][0]


def test_mirror_hardwares_l4_preserves_explicit_retry() -> None:
    step = _expand_mirror_hardwares(
        {
            "label": "opt-out",
            "mirror_hardwares": "l4_1",
            "retry": {"automatic": [{"exit_status": 255, "limit": 2}]},
        },
    )
    assert step["retry"] == {"automatic": [{"exit_status": 255, "limit": 2}]}
    assert "manual" not in step["retry"]


def test_mirror_hardwares_conflicts_with_explicit_agents() -> None:
    with pytest.raises(ValueError, match="agents/plugins/image"):
        _expand_mirror_hardwares(
            {"label": "bad", "mirror_hardwares": "l4_1", "agents": {"queue": "gpu_1_queue"}},
        )


def test_mirror_hardwares_a2b3_npu_4_expands_agents_image_and_plugins() -> None:
    doc = {
        "steps": [
            {
                "label": "NPU X2V Test",
                "mirror_hardwares": "a2b3_npu_4",
                "commands": ["pytest -sv tests/example"],
            },
        ],
    }
    rendered = _render_test_pipeline(doc, changed_files=None)
    step = rendered["steps"][0]
    assert "mirror_hardwares" not in step
    assert step["agents"]["queue"] == "ascend-a2b3"
    assert step["agents"]["resource_class"] == "npu-4"
    assert step["image"].endswith("${BUILDKITE_COMMIT}")
    assert step["plugins"][0]["kubernetes"]["podSpecPatch"]["imagePullSecrets"] == [
        {"name": "swr-secret"},
    ]
    assert step["commands"] == ["pytest -sv tests/example"]


def _gpu_limit(step: dict) -> int:
    return step["plugins"][0]["kubernetes"]["podSpec"]["containers"][0]["resources"]["limits"]["nvidia.com/gpu"]


def test_mirror_hardwares_mapping_is_rejected() -> None:
    with pytest.raises(ValueError, match="must be a preset string"):
        _expand_mirror_hardwares(
            {"label": "bad", "mirror_hardwares": {"default": "h100_2", "b200": "b200_2"}},
        )


@pytest.mark.parametrize("hardware", [2, "2", "h100_99", "not_a_preset"])
def test_mirror_hardwares_unknown_name_is_rejected(hardware: int | str) -> None:
    with pytest.raises(ValueError, match="unknown mirror_hardwares"):
        _expand_mirror_hardwares({"label": "unknown preset", "mirror_hardwares": hardware})


def test_mirror_hardwares_string_ignores_pytest_cards_mark(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("upload_pipeline._get_mirror_hw_selector", lambda: "")
    step = _expand_mirror_hardwares(
        {
            "label": "forced",
            "commands": ['pytest -sv tests/e2e -m "full_model and L4 and cards_4"'],
            "mirror_hardwares": "h100_1",
        },
    )
    assert step is not None
    assert step["agents"]["queue"] == "mithril-h100-pool"
    assert _gpu_limit(step) == 1


def test_mirror_hardwares_b200_omits_cuda_strings_and_remaps_inferred(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("upload_pipeline._get_mirror_hw_selector", lambda: "b200")
    assert _expand_mirror_hardwares({"label": "h100", "mirror_hardwares": "h100_4"}) is None
    assert _expand_mirror_hardwares({"label": "l4", "mirror_hardwares": "l4_1"}) is None
    b200 = _expand_mirror_hardwares({"label": "b200", "mirror_hardwares": "b200_2"})
    assert b200 is not None and b200["agents"]["queue"] == "b200-k8s"
    npu = _expand_mirror_hardwares({"label": "npu", "mirror_hardwares": "a2b3_npu_4"})
    assert npu is not None and npu["agents"]["queue"] == "ascend-a2b3"

    rendered = _render_test_pipeline(
        {
            "steps": [
                {
                    "group": ":card_index_dividers: Mixed",
                    "steps": [
                        {"label": "H100 only", "mirror_hardwares": "h100_4"},
                        {
                            "label": "Count remap",
                            "commands": [
                                'pytest -sv tests/e2e -m "full_model and H100 and B200 and omni and cards_2"',
                            ],
                        },
                    ],
                },
                {
                    "group": ":card_index_dividers: H100 only group",
                    "steps": [{"label": "Skip me", "mirror_hardwares": "h100_1"}],
                },
            ],
        },
        changed_files=None,
    )
    groups = [step.get("group") for step in rendered["steps"]]
    assert ":card_index_dividers: H100 only group" not in groups
    mixed = next(step for step in rendered["steps"] if step.get("group") == ":card_index_dividers: Mixed")
    assert [child["label"] for child in mixed["steps"]] == ["Count remap"]
    assert mixed["steps"][0]["agents"]["queue"] == "b200-k8s"


@pytest.mark.parametrize(
    ("selector", "expr", "queue", "gpus"),
    [
        ("", "H100 and B200 and cards_2", "mithril-h100-pool", 2),
        ("b200", "H100 and B200 and cards_2", "b200-k8s", 2),
        ("", "H100 or L4 and cards_4", "mithril-h100-pool", 4),
        ("", "L4 and B200 and cards_4", "l4-k8s", 4),
        ("", "H100 and cards_2 and cards_3", "mithril-h100-pool", 3),
        ("", "H100 and not cards_1", "mithril-h100-pool", 4),
        ("b200", "H100 and B200 and not cards_1", "b200-k8s", 4),
    ],
)
def test_mirror_hardwares_inferred_from_marks(
    monkeypatch: pytest.MonkeyPatch,
    selector: str,
    expr: str,
    queue: str,
    gpus: int,
) -> None:
    monkeypatch.setattr("upload_pipeline._get_mirror_hw_selector", lambda: selector)
    step = _expand_mirror_hardwares({"label": "job", "commands": [f'pytest -sv tests/e2e -m "{expr}"']})
    assert step is not None
    assert step["agents"]["queue"] == queue
    assert _gpu_limit(step) == gpus


@pytest.mark.parametrize(
    ("selector", "expr"),
    [
        ("b200", "H100 and cards_2"),
        ("", "B200 and cards_2"),
        ("", "full_model and cards_2"),
    ],
)
def test_mirror_hardwares_inferred_skips_unmatched_chip(
    monkeypatch: pytest.MonkeyPatch,
    selector: str,
    expr: str,
) -> None:
    monkeypatch.setattr("upload_pipeline._get_mirror_hw_selector", lambda: selector)
    assert _expand_mirror_hardwares({"label": "job", "commands": [f'pytest -sv tests/e2e -m "{expr}"']}) is None


def test_mirror_hardwares_inferred_missing_preset_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("upload_pipeline._get_mirror_hw_selector", lambda: "")
    with pytest.raises(ValueError, match="has no preset 'h100_8'"):
        _expand_mirror_hardwares(
            {"label": "H100 8-gpu", "commands": ['pytest -sv tests/e2e -m "H100 and cards_8"']},
        )


def test_cpu_step_without_mirror_hardwares_is_unchanged() -> None:
    step = {"label": "CPU report", "commands": ["echo ok"], "agents": {"queue": "medium_cpu_queue_premerge"}}
    assert _expand_mirror_hardwares(step) is step


def _leaf_steps(steps: list) -> list[dict]:
    leaves: list[dict] = []
    for step in steps:
        if not isinstance(step, dict):
            continue
        nested = step.get("steps")
        if nested is not None:
            leaves.extend(_leaf_steps(nested))
        else:
            leaves.append(step)
    return leaves


def test_nightly_yaml_infers_h100_l4_and_b200(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check B200-only routing and matching card counts for shared nightly jobs."""
    src = yaml.safe_load(NIGHTLY_YAML.read_text(encoding="utf-8"))
    pytest_leaves = [step for step in _leaf_steps(src["steps"]) if "pytest" in str(step.get("commands"))]
    inferred_leaves = [step for step in pytest_leaves if "mirror_hardwares" not in step]
    pinned_leaves = [step for step in pytest_leaves if "mirror_hardwares" in step]
    assert inferred_leaves

    monkeypatch.setattr("upload_pipeline._get_mirror_hw_selector", lambda: "")
    default_by_label = {
        step["label"]: step for step in _leaf_steps(_render_test_pipeline(src, changed_files=None)["steps"])
    }

    monkeypatch.setattr("upload_pipeline._get_mirror_hw_selector", lambda: "b200")
    b200_src = yaml.safe_load(NIGHTLY_YAML.read_text(encoding="utf-8"))
    b200_by_label = {
        step["label"]: step for step in _leaf_steps(_render_test_pipeline(b200_src, changed_files=None)["steps"])
    }

    pytest_labels = {step["label"] for step in inferred_leaves}
    pinned_labels = {step["label"] for step in pinned_leaves}
    assert pinned_labels <= set(default_by_label)
    assert pinned_labels.isdisjoint(b200_by_label)
    assert pytest_labels <= set(b200_by_label)
    for step in inferred_leaves:
        label = step["label"]
        b200_step = b200_by_label[label]
        assert b200_step["agents"]["queue"] == "b200-k8s"
        chips, cards = upload_pipeline._parse_pytest_marks(step)
        if chips == {"b200"}:
            assert label not in default_by_label
            assert _gpu_limit(b200_step) == cards
            continue
        default_step = default_by_label[label]
        assert default_step["agents"]["queue"] in {"mithril-h100-pool", "l4-k8s"}
        assert _gpu_limit(default_step) == _gpu_limit(b200_step)


@pytest.mark.parametrize(("raw", "expected"), [("", ""), ("  ", ""), ("b200", "b200"), ("B200", "b200")])
def test_mirror_hw_selector_empty_or_b200(monkeypatch: pytest.MonkeyPatch, raw: str, expected: str) -> None:
    monkeypatch.setenv("MIRROR_HW", raw)
    assert _get_mirror_hw_selector() == expected


def test_mirror_hw_typo_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MIRROR_HW", "b20o")
    with pytest.raises(ValueError, match=r"unsupported MIRROR_HW='b20o'"):
        _get_mirror_hw_selector()
    with pytest.raises(ValueError, match=r"unsupported MIRROR_HW='b20o'"):
        _render_test_pipeline(
            {
                "steps": [
                    {"label": "CPU report", "commands": ["echo ok"]},
                    {"label": "H100 string", "mirror_hardwares": "h100_4"},
                ],
            },
            changed_files=None,
        )


def _surviving_labels(
    doc: dict,
    changed_files: list[str],
    *,
    pipeline_path: Path | None = None,
) -> set[str]:
    rendered = _render_test_pipeline(
        doc,
        changed_files=changed_files,
        pipeline_path=pipeline_path,
    )
    labels: set[str] = set()

    def walk(steps: list | None) -> None:
        for step in steps or []:
            if not isinstance(step, dict):
                continue
            if "label" in step:
                labels.add(step["label"])
            walk(step.get("steps"))

    walk(rendered.get("steps"))
    return labels


def _iter_steps(doc: dict):
    def walk(steps: list | None):
        for step in steps or []:
            if not isinstance(step, dict):
                continue
            yield step
            yield from walk(step.get("steps"))

    yield from walk(doc.get("steps"))


# Synthetic coverage-style job: shared inputs that change what the split measures.
_COVERAGE_SHARED_INPUTS_DOC = {
    "steps": [
        {
            "label": "Coverage Pilot",
            "source_file_dependencies": [
                "tests/e2e/online_serving/test_example.py",
                ".buildkite/common/scripts/run_cov_split.sh",
                "pyproject.toml",
            ],
            "commands": [".buildkite/common/scripts/run_cov_split.sh --model-id example"],
        },
        {
            "label": "Unrelated Model Test",
            "source_file_dependencies": [
                "tests/e2e/online_serving/test_other.py",
            ],
            "commands": ["pytest -sv tests/e2e/online_serving/test_other.py"],
        },
    ],
}


@pytest.mark.parametrize(
    "changed_file",
    [
        ".buildkite/common/scripts/run_cov_split.sh",
        "pyproject.toml",
    ],
)
def test_coverage_shared_inputs_select_dependent_job(changed_file: str) -> None:
    """Jobs that list coverage shared inputs must stay selected when those files change."""
    labels = _surviving_labels(_COVERAGE_SHARED_INPUTS_DOC, [changed_file])
    assert "Coverage Pilot" in labels
    assert "Unrelated Model Test" not in labels


def test_coverage_shared_inputs_ignored_for_unrelated_change() -> None:
    labels = _surviving_labels(
        _COVERAGE_SHARED_INPUTS_DOC,
        ["vllm_omni/entrypoints/openai/serving_chat.py"],
    )
    assert "Coverage Pilot" not in labels
    assert "Unrelated Model Test" not in labels


def _pipeline_dep_keys(path: Path) -> set[str]:
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    keys: set[str] = set()

    def walk(steps: list | None) -> None:
        for step in steps or []:
            if not isinstance(step, dict):
                continue
            deps = step.get("source_file_dependencies")
            if isinstance(deps, str) and "/" not in deps:
                keys.add(deps)
            elif isinstance(deps, list) and deps and all("/" not in item for item in deps):
                keys.update(deps)
            walk(step.get("steps"))

    walk((doc or {}).get("steps"))
    return keys


def test_pipeline_source_file_dependency_keys_are_registered() -> None:
    _load_source_file_dependencies.cache_clear()
    registry = _load_source_file_dependencies()
    used = (
        _pipeline_dep_keys(Path(".buildkite/cuda/test-ready.yml"))
        | _pipeline_dep_keys(Path(".buildkite/cuda/test-merge.yml"))
        | _pipeline_dep_keys(Path(".buildkite/cuda/test-nightly.yml"))
        | _pipeline_dep_keys(Path(".buildkite/cuda/test-weekly.yml"))
        | _pipeline_dep_keys(Path(".buildkite/amd/test-amd-nightly.yml"))
        | _pipeline_dep_keys(Path(".buildkite/amd/test-amd-weekly.yml"))
        | _pipeline_dep_keys(Path(".buildkite/npu/test-npu-ready.yml"))
        | _pipeline_dep_keys(Path(".buildkite/npu/test-npu-nightly.yml"))
    )
    missing = used - set(registry)
    assert not missing, f"unregistered source_file_dependencies keys: {sorted(missing)}"


_SYNTHETIC_REGISTRY = {
    "source_filter_fallback": ["pkg/shared/helpers/"],
    "model_alpha": ["pkg/alpha/model.py", "pkg/shared/util.py"],
    "model_beta": ["pkg/beta/model.py", "pkg/shared/util.py"],
    "platform_npu": ["pkg/platform/npu.py"],
}


def _use_synthetic_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("upload_pipeline._load_source_file_dependencies", lambda: _SYNTHETIC_REGISTRY)


def test_source_file_dependencies_key_expands_from_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    _use_synthetic_registry(monkeypatch)
    doc = {
        "steps": [
            {
                "label": "Alpha",
                "source_file_dependencies": "model_alpha",
                "commands": ["pytest"],
            },
        ],
    }
    assert "Alpha" in _surviving_labels(doc, ["pkg/alpha/model.py"])
    assert "Alpha" not in _surviving_labels(doc, ["pkg/unrelated.py"])


def test_source_filter_nightly_yaml_does_not_select_ready_platform_jobs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A nightly file absent from the platform key does not select every platform job."""
    _use_synthetic_registry(monkeypatch)
    ready = Path(".buildkite/synthetic/test-ready.yml")
    nightly = ".buildkite/synthetic/test-nightly.yml"
    doc = {
        "steps": [
            {
                "group": "E2E Test",
                "steps": [
                    {
                        "label": "Alpha",
                        "source_file_dependencies": ["model_alpha", "platform_npu"],
                        "commands": ["true"],
                    },
                    {
                        "label": "Beta",
                        "source_file_dependencies": ["model_beta", "platform_npu"],
                        "commands": ["true"],
                    },
                ],
            },
        ],
    }
    assert _surviving_labels(doc, [nightly], pipeline_path=ready) == set()
    assert _surviving_labels(doc, [nightly, "pkg/alpha/model.py"], pipeline_path=ready) == {"Alpha"}


def test_moss_weekly_configures_failed_speech_artifacts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MIRROR_HW", raising=False)
    path = Path(".buildkite/cuda/test-weekly.yml")
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    rendered = _render_test_pipeline(doc, changed_files=None, pipeline_path=path)
    (moss,) = [step for step in _leaf_steps(rendered["steps"]) if step.get("label") == "TTS · Moss · L4"]
    assert moss["env"]["VLLM_OMNI_FAILED_SPEECH_AUDIO_DIR"] == "."
    assert "failed_speech_*" in moss["artifact_paths"]


@pytest.mark.parametrize(
    ("smoke_exit", "text2img_exit", "img2img_exit", "expected_exit"),
    [(0, 0, 0, 0), (17, 0, 0, 17), (0, 23, 0, 23), (0, 0, 31, 31), (17, 23, 31, 17)],
)
def test_sensenova_weekly_runs_each_accuracy_case_once_and_preserves_failures(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    smoke_exit: int,
    text2img_exit: int,
    img2img_exit: int,
    expected_exit: int,
) -> None:
    monkeypatch.delenv("MIRROR_HW", raising=False)
    path = Path(".buildkite/cuda/test-weekly.yml")
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    rendered = _render_test_pipeline(doc, changed_files=None, pipeline_path=path, e2e_only=True)
    group = next(step for step in rendered["steps"] if "E2E" in step.get("group", ""))
    assert group["if"] == 'build.env("NON_CRITICAL") == "1"'
    steps = [step for step in _iter_steps(rendered) if "SenseNova-U1" in step.get("label", "")]
    assert len(steps) == 1
    step = steps[0]
    assert step["artifact_paths"] == ["sensenova-accuracy/**/*"]
    calls_path = tmp_path / "pytest-calls.jsonl"
    # Run the actual weekly shell command with a lightweight pytest executable:
    # this checks failure propagation without importing vLLM or requiring a GPU.
    (tmp_path / "pytest").write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "with open(os.environ['PYTEST_CALLS'], 'a') as output:\n"
        "    output.write(json.dumps({'args': sys.argv[1:], 'artifacts': os.environ.get('SENSENOVA_U1_ARTIFACT_DIR')}) + '\\n')\n"
        "args = ' '.join(sys.argv[1:])\n"
        "case = 'TEXT2IMG' if 'text2img_pixel_accuracy' in args else 'IMG2IMG' if 'img2img_pixel_accuracy' in args else 'SMOKE'\n"
        "sys.exit(int(os.environ['EXIT_' + case]))\n"
    )
    (tmp_path / "pytest").chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("PYTEST_CALLS", str(calls_path))
    monkeypatch.setenv("BUILDKITE_COMMIT", "test-head")
    for case, status in (("SMOKE", smoke_exit), ("TEXT2IMG", text2img_exit), ("IMG2IMG", img2img_exit)):
        monkeypatch.setenv(f"EXIT_{case}", str(status))
    # Hardware expansion prepends GPU runtime checks. Exercise the workload
    # script itself here; Buildkite unescapes $$ before the agent executes it.
    source_step = next(source for source in _iter_steps(doc) if source.get("label") == step["label"])
    command = "\n".join(source_step["commands"]).replace("$$", "$")
    result = subprocess.run(["bash", "-e", "-c", command], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == expected_exit, result.stderr
    calls = [json.loads(line) for line in calls_path.read_text().splitlines()]
    assert len(calls) == 3
    assert all(call["artifacts"] == "sensenova-accuracy" for call in calls)
    smoke_args = calls[0]["args"]
    assert smoke_args[smoke_args.index("-k") + 1] == "not pixel_accuracy"
    for call, mode in zip(calls[1:], ("text2img", "img2img")):
        args = call["args"]
        assert args[1] == (
            f"tests/e2e/offline_inference/test_sensenova_u1_{mode}_expansion.py"
            f"::test_sensenova_u1_{mode}_pixel_accuracy"
        )
        assert args[args.index("-m") + 1] == "slow and diffusion and cuda and H100 and cards_1"
        assert args[args.index("--run-level") + 1] == "full_model"


def test_source_file_dependencies_list_of_keys_concatenates(monkeypatch: pytest.MonkeyPatch) -> None:
    _use_synthetic_registry(monkeypatch)
    resolved = _resolve_source_file_dependencies(
        {
            "label": "composed",
            "source_file_dependencies": ["model_alpha", "model_beta"],
        },
    )
    assert resolved == ["pkg/alpha/model.py", "pkg/shared/util.py", "pkg/beta/model.py"]


def test_unknown_source_file_dependencies_key() -> None:
    with pytest.raises(ValueError, match="unknown source_file_dependencies"):
        _render_test_pipeline(
            {"steps": [{"label": "bad", "source_file_dependencies": "not_a_real_key"}]},
            changed_files=None,
        )


def test_source_file_dependencies_rejects_mixed_keys_and_paths() -> None:
    with pytest.raises(ValueError, match="mixes registry keys and path prefixes"):
        _resolve_source_file_dependencies(
            {
                "label": "bad",
                "source_file_dependencies": ["model_alpha", "pkg/alpha/model.py"],
            },
        )


# Synthetic pipeline: selection depends only on listed deps, not on live job names.
_SOURCE_FILTER_DOC = {
    "steps": [
        {
            "group": "E2E Tests",
            "if": 'build.env("NON_CRITICAL") == "1"',
            "steps": [
                {
                    "label": "Dedicated E2E",
                    "commands": ["pytest -sv tests/e2e/online_serving/test_magi2.py"],
                },
            ],
        },
        {
            "label": "Omni Sweep",
            "source_file_dependencies": ["tests/e2e/online_serving/test_qwen3_omni.py"],
            "commands": ["pytest -sv tests/e2e/ -m omni"],
        },
        {
            "label": "Z-Image Function",
            "source_file_dependencies": [
                "tests/e2e/online_serving/test_zimage_expansion.py",
                "vllm_omni/diffusion/models/z_image/",
            ],
            "mirror_hardwares": "l4_4",
            "commands": ["pytest -sv tests/e2e/online_serving/test_zimage_expansion.py"],
        },
        {
            "label": "Tiny Model",
            "source_file_dependencies": ["tests/e2e/online_serving/test_tiny.py"],
            "commands": ["pytest -sv tests/e2e/ -m tiny"],
        },
        {
            "label": "Wan Function",
            "source_file_dependencies": [
                "tests/e2e/offline_inference/test_wan22_t2v.py",
                "tests/e2e/online_serving/test_wan22_t2v.py",
                "vllm_omni/diffusion/models/wan2_2/",
            ],
            "commands": ["pytest -sv tests/e2e/offline_inference/test_wan22_t2v.py"],
        },
        {
            "label": "Wan Perf",
            "source_file_dependencies": ["vllm_omni/diffusion/models/wan2_2/"],
            "commands": ["pytest -sv tests/dfx/perf/scripts/run_benchmark.py"],
        },
        {
            "label": "Doc Test",
            "source_file_dependencies": [
                "tests/examples/offline_inference/test_text_to_image.py",
                "tests/examples/online_serving/test_text_to_image.py",
                "vllm_omni/diffusion/models/qwen_image/",
                "vllm_omni/diffusion/models/z_image/",
            ],
            "commands": ["pytest -sv tests/examples/*/test_text_to_image.py"],
        },
    ],
}


def test_source_filter_ignores_unrelated_e2e_file() -> None:
    """A sweep command is not a dependency; only listed paths select a keyed job."""
    labels = _surviving_labels(_SOURCE_FILTER_DOC, ["tests/e2e/online_serving/test_magi2.py"])
    assert labels == {"Dedicated E2E"}


def test_source_filter_selects_job_by_listed_script_not_sibling() -> None:
    labels = _surviving_labels(_SOURCE_FILTER_DOC, ["tests/e2e/online_serving/test_zimage_expansion.py"])
    assert labels == {"Dedicated E2E", "Z-Image Function"}


def test_source_filter_selects_every_job_sharing_a_path() -> None:
    labels = _surviving_labels(_SOURCE_FILTER_DOC, ["vllm_omni/diffusion/models/wan2_2/transformer.py"])
    assert labels == {"Dedicated E2E", "Wan Function", "Wan Perf"}


def test_source_filter_selects_composed_doc_job_by_example_or_model() -> None:
    for changed in (
        "tests/examples/online_serving/test_text_to_image.py",
        "vllm_omni/diffusion/models/z_image/transformer.py",
        "vllm_omni/diffusion/models/qwen_image/foo.py",
    ):
        labels = _surviving_labels(_SOURCE_FILTER_DOC, [changed])
        assert "Doc Test" in labels, changed
        assert "Tiny Model" not in labels
        assert "Omni Sweep" not in labels
    assert "Doc Test" not in _surviving_labels(_SOURCE_FILTER_DOC, ["tests/e2e/online_serving/test_magi2.py"])


def test_source_filter_strips_deps_and_expands_hardware(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("upload_pipeline._get_mirror_hw_selector", lambda: "")
    rendered = _render_test_pipeline(
        _SOURCE_FILTER_DOC,
        changed_files=["tests/e2e/online_serving/test_zimage_expansion.py"],
    )
    dumped = yaml.safe_dump(rendered)
    assert "source_file_dependencies" not in dumped
    assert "mirror_hardwares" not in dumped
    z_image = next(step for step in _iter_steps(rendered) if step.get("label") == "Z-Image Function")
    assert z_image["agents"]["queue"] == "l4-k8s"


def test_source_filter_respects_force_all_and_uses_diff_on_main(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Ctx:
        changed_files = ["vllm_omni/unrelated.py"]

    # Post-merge main L3 must still filter by the commit diff.
    monkeypatch.setenv("BUILDKITE_BRANCH", "main")
    assert _changed_files_for_source_filter(_Ctx(), force_all=False, e2e_only=False) == [
        "vllm_omni/unrelated.py",
    ]

    monkeypatch.setenv("BUILDKITE_BRANCH", "feat/source-filter")
    assert _changed_files_for_source_filter(_Ctx(), force_all=False, e2e_only=False) == [
        "vllm_omni/unrelated.py",
    ]
    assert _changed_files_for_source_filter(_Ctx(), force_all=True, e2e_only=False) is None
    assert _changed_files_for_source_filter(_Ctx(), force_all=False, e2e_only=True) is None


def test_source_filter_fallback_is_fallback_when_no_job_key_matches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fallback only when no listed prefix matched; a matching prefix still wins."""
    monkeypatch.setattr("upload_pipeline._get_mirror_hw_selector", lambda: "")
    monkeypatch.setenv("BUILDKITE_BRANCH", "feat/nightly-yaml")
    pipeline_yaml = Path(".buildkite/npu/test-npu-nightly.yml")
    shared_paths = _load_source_file_dependencies()["source_filter_fallback"]

    # Synthetic steps only — do not pin live Buildkite job labels.
    doc = {
        "steps": [
            {"key": "ungated", "commands": ["true"]},
            {
                "key": "gated_a",
                "source_file_dependencies": ["pkg/model_a/"],
                "commands": ["true"],
            },
            {
                "key": "gated_b",
                "source_file_dependencies": ["pkg/model_b/"],
                "commands": ["true"],
            },
        ],
    }

    def surviving_keys(changed_files: list[str]) -> set[str]:
        rendered = _render_test_pipeline(
            doc,
            changed_files=changed_files,
            pipeline_path=pipeline_yaml,
        )
        return {step["key"] for step in _iter_steps(rendered) if isinstance(step.get("key"), str)}

    # Only pipeline YAML / fallback paths → no listed prefix match → keep every step.
    for changed in [pipeline_yaml.as_posix(), *shared_paths]:
        assert surviving_keys([changed]) == {"ungated", "gated_a", "gated_b"}, changed

    # A different pipeline YAML is not a fallback for this upload.
    assert surviving_keys([".buildkite/cuda/test-nightly.yml"]) == {"ungated"}

    # A matching source prefix wins over fallback files in the same diff.
    assert surviving_keys(["pkg/model_a/transformer.py", *shared_paths[:1]]) == {
        "ungated",
        "gated_a",
    }


@pytest.mark.parametrize(
    ("changed_files", "expected_keys"),
    [
        (["tests/helpers/runtime.py"], {"ungated", "helper_user", "model_b", "unrelated"}),
        (["tests/helpers/runtime.py", "README.md"], {"ungated", "helper_user", "model_b", "unrelated"}),
        (["tests/helpers/runtime.py", "pkg/model_b/pipeline.py"], {"ungated", "helper_user", "model_b"}),
        (
            ["tests/helpers/runtime.py", "README.md", "pkg/model_b/pipeline.py"],
            {"ungated", "helper_user", "model_b"},
        ),
        (["pkg/model_b/pipeline.py"], {"ungated", "model_b"}),
    ],
)
def test_shared_helper_dependencies_preserve_broad_and_mixed_routing(
    monkeypatch: pytest.MonkeyPatch,
    changed_files: list[str],
    expected_keys: set[str],
) -> None:
    monkeypatch.setattr("upload_pipeline._get_mirror_hw_selector", lambda: "")
    doc = {
        "steps": [
            {"key": "ungated", "commands": ["true"]},
            {"key": "helper_user", "source_file_dependencies": ["tests/helpers/"], "commands": ["true"]},
            {"key": "model_b", "source_file_dependencies": ["pkg/model_b/"], "commands": ["true"]},
            {"key": "unrelated", "source_file_dependencies": ["pkg/unrelated/"], "commands": ["true"]},
        ],
    }
    rendered = _render_test_pipeline(doc, changed_files, pipeline_path=NIGHTLY_YAML)
    assert {step["key"] for step in _iter_steps(rendered)} == expected_keys


@pytest.mark.parametrize("platform,download_exit", [("cuda", 0), ("npu", 0), ("npu", 1)])
@pytest.mark.parametrize("pytest_exit", [0, 1])
def test_lingbot_recording_commands_preserve_independent_checks_and_failure_status(
    tmp_path, monkeypatch, platform, download_exit, pytest_exit
):
    """A missing NPU download reaches the three tests' own input diagnosis."""
    path = Path(f".buildkite/{platform}/{'test-npu-nightly.yml' if platform == 'npu' else 'test-nightly.yml'}")
    job = next(
        step
        for step in _iter_steps(yaml.safe_load(path.read_text()))
        if step.get("key") == f"lingbot-{platform}-nightly-accuracy"
    )
    if platform == "cuda":
        installer = tmp_path / ".buildkite/cuda/scripts/install_lingbot_sage.sh"
        installer.parent.mkdir(parents=True)
        installer.write_text("#!/bin/bash\ntouch sage-ready\n")
        installer.chmod(0o755)
    calls_path = tmp_path / "calls.jsonl"
    for name, exit_code in (("pytest", pytest_exit), ("buildkite-agent", download_exit)):
        executable = tmp_path / name
        executable.write_text(
            f"#!{sys.executable}\n"
            "import json, os, sys\n"
            "from pathlib import Path\n"
            "with open(os.environ['LINGBOT_COMMAND_CALLS'], 'a') as output:\n"
            "    output.write(json.dumps({'tool': Path(sys.argv[0]).name, 'args': sys.argv[1:], 'result_dir': os.environ.get('ACC_BENCH_RESULT_DIR')}) + '\\n')\n"
            f"sys.exit({exit_code})\n"
        )
        executable.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("LINGBOT_COMMAND_CALLS", str(calls_path))
    monkeypatch.setenv("ACC_BENCH_RESULT_DIR", str(tmp_path / "inherited-results"))
    result = subprocess.run(
        ["/bin/sh", "-e", "-c", "\n".join(job["commands"])],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == pytest_exit, result.stderr
    calls = [json.loads(line) for line in calls_path.read_text().splitlines()]
    pytest_args = calls[-1]["args"]
    assert calls[-1]["tool"] == "pytest"
    assert calls[-1]["result_dir"] == "tests/e2e/accuracy/results"
    for name in ("precision", "wbench", "vbench"):
        assert f"tests/e2e/accuracy/lingbot_world/test_{name}.py" in pytest_args
    assert not any("baseline" in arg or "reference" in arg for arg in pytest_args)
    if platform == "npu":
        assert calls[0]["tool"] == "buildkite-agent"
        assert calls[0]["args"] == [
            "artifact",
            "download",
            "tests/e2e/accuracy/results/lingbot_world/npu-capture/**",
            ".",
            "--step",
            "lingbot-npu-nightly-accuracy-data",
        ]
        assert "--lingbot-generation=tests/e2e/accuracy/results/lingbot_world/npu-capture" in pytest_args
        if download_exit:
            assert "each test will validate its required inputs" in result.stdout
    else:
        assert (tmp_path / "sage-ready").is_file()
        assert len(calls) == 1


def _step_commands(step: dict) -> list[str]:
    raw = step.get("commands", step.get("command")) or []
    if isinstance(raw, str):
        return [raw]
    return [str(item) for item in raw]


def _commands_are_subsequence(needle: list[str], haystack: list[str]) -> bool:
    remaining = iter(haystack)
    return all(command in remaining for command in needle)


def test_dockerfile_ci_only_retains_jobs_that_depend_on_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """A Dockerfile.ci-only change must keep every Ready job whose dependencies include it."""
    monkeypatch.setattr("upload_pipeline._get_mirror_hw_selector", lambda: "")
    monkeypatch.setattr("upload_pipeline._plan_automatic_shard", lambda step: step)
    doc = yaml.safe_load(CUDA_READY_YAML.read_text(encoding="utf-8"))
    changed_files = ["docker/Dockerfile.ci"]
    expected = []
    for step in _leaf_steps(doc.get("steps") or []):
        deps = _resolve_source_file_dependencies(step)
        if deps is not None and upload_pipeline._match_source_file(changed_files, deps):
            expected.append(_step_commands(step))
    assert expected, "no Ready job lists docker/Dockerfile.ci in source_file_dependencies"

    rendered = _render_test_pipeline(
        doc,
        changed_files=changed_files,
        pipeline_path=CUDA_READY_YAML,
    )
    rendered_commands = [_step_commands(step) for step in _leaf_steps(rendered.get("steps") or [])]
    missing = [
        commands
        for commands in expected
        if not any(_commands_are_subsequence(commands, rendered_cmd) for rendered_cmd in rendered_commands)
    ]
    assert not missing
