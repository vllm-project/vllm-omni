# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU contracts for the one-request Ascend smoke job."""

import io
import json
import subprocess
import sys
import wave
from pathlib import Path
from unittest.mock import Mock

import pybase64 as base64
import pytest

from tests.dfx.perf.scripts import run_sglang_npu_smoke as smoke

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture
def frozen(tmp_path, monkeypatch):
    directory = tmp_path / "resolved"
    monkeypatch.setattr(sys, "argv", ["resolve", "--adapter", str(smoke.ADAPTER), "--output-dir", str(directory)])
    smoke.resolver.main()
    return directory


def pcm_wave(samples=b"\x01\x00" * 100):
    stream = io.BytesIO()
    with wave.open(stream, "wb") as writer:
        writer.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        writer.writeframes(samples)
    return stream.getvalue()


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    root = tmp_path / "dataset"
    (root / "en").mkdir(parents=True)
    text = "a|ref|ref.wav|speak this\nb|another|missing.wav|second\n"
    (root / "en/meta.lst").write_text(text)
    (root / "en/ref.wav").write_bytes(pcm_wave())
    monkeypatch.setattr(smoke, "MANIFEST_COUNT", 2)
    monkeypatch.setattr(smoke, "MANIFEST_SHA256", smoke.sha256(text.encode()))
    return root


@pytest.mark.parametrize("file", ["resolved.json", "source.json", "source-deploy-base-0.yaml"])
def test_frozen_source_rejects_drift(frozen, file):
    path = frozen / file
    if file == "resolved.json":
        cases = json.loads(path.read_text())
        cases[0]["benchmark_params"][0]["extra_body"]["seed"] += 1
        path.write_text(json.dumps(cases))
    else:
        path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="Frozen"):
        smoke.workflow(frozen)


def test_smoke_workload_and_success_artifacts(frozen, dataset, tmp_path, monkeypatch):
    calls = []
    output = tmp_path / "evidence"
    checkpoint = tmp_path / "models--openbmb--MiniCPM-o-4_5/snapshots" / ("b" * 40)
    checkpoint.mkdir(parents=True)
    (checkpoint / "config.json").write_text("{}")

    def snapshot(repo, revision, kind, include=None):
        calls.append((repo, revision, kind, include))
        return dataset if kind == "dataset" else checkpoint

    monkeypatch.setattr(smoke, "pinned_snapshot", snapshot)
    monkeypatch.setattr(smoke, "environment", lambda *_: {"image": "fixture"})
    monkeypatch.setattr(smoke, "inventory", lambda *_: {"visible_devices": [{"index": 0}, {"index": 1}]})
    monkeypatch.setattr(smoke, "_open_port", lambda: 8001)
    proc = Mock()
    proc.poll.return_value = None
    popen = Mock(return_value=proc)
    monkeypatch.setattr(subprocess, "Popen", popen)
    stop = Mock()
    monkeypatch.setattr(smoke, "stop_server", stop)
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess([], 0, b'{"status":"healthy"}'))
    data = pcm_wave()
    reply = json.dumps({"choices": [{"message": {"audio": {"data": base64.b64encode(data).decode()}}}]}).encode()
    post = Mock(return_value=reply + b"\n200")
    monkeypatch.setattr(subprocess, "check_output", post)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "smoke",
            "--resolved-dir",
            str(frozen),
            "--model-revision",
            "b" * 40,
            "--image",
            "fixture",
            "--image-lock",
            "fixture",
            "--output-dir",
            str(output),
        ],
    )
    smoke.main()
    actual = json.loads((output / "smoke.json").read_bytes())
    reference = json.loads((frozen / "resolved.json").read_bytes())[0]["benchmark_params"][0]
    payload = json.loads((output / "request.json").read_bytes())
    assert (reference["num_prompts"], reference["max_concurrency"]) == ([1088], [64])
    assert actual["smoke_overrides"] == {
        "num_prompts": 1,
        "max_concurrency": 1,
        "num_warmups": 0,
        "stream": False,
        "wer": False,
        "sim": False,
        "utmos": False,
    }
    assert actual["kind"] == "npu_speech_smoke" and actual["status"] == "passed"
    assert actual["http_status"] == 200 and actual["response_sha256"] == smoke.sha256(reply)
    assert actual["input"]["utterance_id"] == "a"
    assert actual["input"]["reference"]["sha256"] == smoke.sha256(data)
    assert all(payload[k] == v for k, v in reference["extra_body"].items())
    assert payload["messages"][0]["content"][0]["text"] == smoke.SEED_TTS_DEFAULT_OMNI_SYSTEM_PROMPT
    assert payload["messages"][1]["content"] == [{"type": "text", "text": "speak this"}]
    assert payload["ref_text"] == "ref" and payload["stream"] is False
    assert base64.b64decode(payload["audio"]["ref_audio"].split(",")[1]) == data
    assert calls == [
        (smoke.DATASET, smoke.DATASET_REVISION, "dataset", "en/meta.lst"),
        (smoke.DATASET, smoke.DATASET_REVISION, "dataset", "en/ref.wav"),
        ("openbmb/MiniCPM-o-4_5", "b" * 40, "model", None),
    ]
    assert (output / "output.wav").read_bytes() == data and actual["audio"]["frames"] == 100
    assert (output / "ascend-deploy.yaml").read_bytes() == smoke.DEPLOY.read_bytes()
    command = popen.call_args.args[0]
    assert Path(command[command.index("--config") + 1]) == output / "ascend-deploy.yaml"
    assert Path(command[command.index("--model-path") + 1]) == checkpoint
    assert popen.call_args.kwargs["start_new_session"]
    assert post.call_count == 1 and post.call_args.args[0][-1] == "http://127.0.0.1:8001/v1/chat/completions"
    stop.assert_called_once_with(proc)


def test_changed_manifest_and_missing_first_reference_block(frozen, dataset, monkeypatch):
    model, params = smoke.workflow(frozen)
    monkeypatch.setattr(smoke, "pinned_snapshot", lambda *a: dataset)
    (dataset / "en/ref.wav").unlink()
    with pytest.raises(FileNotFoundError):
        smoke.request_payload(model, params)
    (dataset / "en/meta.lst").write_text("second|other|other.wav|different\n")
    with pytest.raises(ValueError, match="checksum"):
        smoke.request_payload(model, params)


@pytest.mark.parametrize("data", [pcm_wave(b""), pcm_wave(b"\x00\x00" * 20), pcm_wave()[:-2], b"bad"])
def test_reject_invalid_output_audio(tmp_path, data):
    reply = {"choices": [{"message": {"audio": {"data": base64.b64encode(data).decode()}}}]}
    with pytest.raises((ValueError, EOFError, wave.Error)):
        smoke.check_audio(json.dumps(reply).encode(), tmp_path)
    assert not (tmp_path / "output.wav").exists()


def test_snapshot_requires_the_correct_repo_and_full_revision(tmp_path, monkeypatch):
    revision = "b" * 40
    path = tmp_path / "models--other--repo/snapshots" / revision
    path.mkdir(parents=True)
    run = Mock()
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(ValueError, match="immutable"):
        smoke.pinned_snapshot("org/repo", "main", "model")
    run.assert_not_called()
    with pytest.raises(ValueError, match="pinned model snapshot"):
        smoke.pinned_snapshot("org/repo", revision, "model")


def test_worker_lock_rejects_another_installation(tmp_path, monkeypatch):
    image = "repo@sha256:" + "a" * 64
    lock = {"image_digest": image.split("@")[1], "image_reference": image, "sglang_omni_revision": "b" * 40}
    path = tmp_path / "lock.json"
    path.write_text(json.dumps(lock))
    installed = tmp_path / "installation.json"
    installed.write_text(json.dumps({"sglang_omni_revision": "c" * 40}))
    monkeypatch.setattr(smoke, "INSTALLATION", installed)
    with pytest.raises(ValueError, match="installation differs"):
        smoke.environment(path, image)


def test_failed_chat_preserves_http_error_and_stops_owned_server(tmp_path, monkeypatch):
    proc = Mock()
    proc.poll.return_value = None
    monkeypatch.setattr(smoke, "_open_port", lambda: 8001)
    monkeypatch.setattr(subprocess, "Popen", Mock(return_value=proc))
    stop = Mock()
    monkeypatch.setattr(smoke, "stop_server", stop)
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess([], 0, b'{"status":"healthy"}'))
    monkeypatch.setattr(subprocess, "check_output", Mock(return_value=b'{"detail":"engine failed"}\n500'))
    report: dict = {}
    with pytest.raises(RuntimeError, match="HTTP 500"):
        smoke.serve_once("model", tmp_path, tmp_path / "request.json", tmp_path, report)
    assert report["http_status"] == 500
    assert (tmp_path / "response-error.txt").read_bytes() == b'{"detail":"engine failed"}'
    stop.assert_called_once_with(proc)


def test_runtime_failure_writes_failure_evidence(frozen, tmp_path, monkeypatch):
    output = tmp_path / "failed"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "smoke",
            "--resolved-dir",
            str(frozen),
            "--model-revision",
            "b" * 40,
            "--image",
            "image",
            "--image-lock",
            str(tmp_path / "missing-lock.json"),
            "--output-dir",
            str(output),
        ],
    )
    with pytest.raises(FileNotFoundError):
        smoke.main()
    actual = json.loads((output / "smoke.json").read_text())
    assert actual["status"] == "failed" and "missing-lock.json" in actual["error"]
    assert actual["executed_ascend_deploy"]["sha256"] == smoke.sha256(smoke.DEPLOY.read_bytes())
    assert "audio" not in actual
