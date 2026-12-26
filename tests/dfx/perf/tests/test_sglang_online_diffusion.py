# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU regression checks for the explicit online diffusion comparison entry."""

import json
from pathlib import Path

import pytest

from tests.dfx.perf.scripts import run_sglang_diffusion_benchmark as runner
from tests.dfx.perf.scripts.run_sglang_diffusion_benchmark import audit_snapshot, client_command, inspect_media

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
CONFIG = Path(__file__).parents[1] / "deploy/sgl_hunyuan_image3_online.json"


def test_server_identity_rejects_another_environment(monkeypatch, tmp_path):
    monkeypatch.setattr(runner.sys, "executable", str(tmp_path / "current/bin/python"))
    monkeypatch.setattr(runner, "_executable", lambda: str(tmp_path / "other/bin/sgl-omni"))
    with pytest.raises(ValueError, match="another env"):
        runner.check_server_environment()
    monkeypatch.setattr(runner, "_executable", lambda: str(tmp_path / "current/bin/sgl-omni"))
    assert runner.check_server_environment() == tmp_path / "current/bin/sglang"


def test_legacy_client_preserves_distinct_warmup_and_sampling(tmp_path):
    (config,) = json.loads(CONFIG.read_text())
    command = client_command(config, "http://127.0.0.1:12345", tmp_path)
    flags = dict(zip(command[2::2], command[3::2]))
    assert flags["--dataset"] == "random"
    assert flags["--num-prompts"] == "10"
    assert flags["--max-concurrency"] == "1"
    assert flags["--num-inference-steps"] == "8"
    assert flags["--warmup-requests"] == "1"
    assert flags["--warmup-num-inference-steps"] == "2"
    assert flags["--seed"] == "42"
    assert json.loads(flags["--extra-body"]) == {"guidance_scale": 5.0, "bot_task": "auto", "system_prompt": "none"}
    assert "--num-warmups" not in command
    assert "--ready-check-timeout-sec" not in command


def test_snapshot_checks_revision_and_every_weight_shard(tmp_path):
    revision = "a" * 40
    snapshot = tmp_path / "snapshots" / revision
    snapshot.mkdir(parents=True)
    for name in ("config.json", "generation_config.json", "tokenizer_config.json"):
        (snapshot / name).write_text("{}")
    (snapshot / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"w": "model-01.safetensors"}}))
    with pytest.raises(ValueError, match="missing weight shard"):
        audit_snapshot(snapshot, revision)
    (snapshot / "model-01.safetensors").write_bytes(b"weights")
    result = audit_snapshot(snapshot, revision)
    assert result["weight_shards"] == [{"path": "model-01.safetensors", "bytes": 7}]
    assert len(result["configs"]) == 3
    with pytest.raises(ValueError, match="immutable HF snapshot"):
        audit_snapshot(snapshot, "b" * 40)


def test_media_count_decode_and_dimensions_are_required(tmp_path):
    from PIL import Image

    params = {"num-prompts": 2, "width": 16, "height": 16}
    Image.new("RGB", (16, 16)).save(tmp_path / "req_0000_0.png")
    with pytest.raises(ValueError, match="Expected 2"):
        inspect_media(tmp_path, params)
    Image.new("RGB", (8, 8)).save(tmp_path / "req_0001_0.png")
    with pytest.raises(ValueError, match="shape/mode"):
        inspect_media(tmp_path, params)
    (tmp_path / "req_0001_0.png").write_bytes(b"corrupt response")
    with pytest.raises(OSError):
        inspect_media(tmp_path, params)
    Image.new("RGB", (16, 16)).save(tmp_path / "req_0001_0.png")
    audit = inspect_media(tmp_path, params)
    assert audit["status"] == "passed"
    assert audit["warmup_images_saved"] is False
    assert len(audit["files"]) == 2
    assert all(len(file["sha256"]) == 64 for file in audit["files"])
