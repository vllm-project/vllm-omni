# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Behavior tests for the AMD CI Hugging Face offline-mode check."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import yaml

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

ROOT = Path(__file__).resolve().parents[2]
_SCRIPT = ROOT / ".buildkite/amd/scripts/hf_offline_check.py"
_PIPELINES = (ROOT / ".buildkite/amd/test-amd-nightly.yml", ROOT / ".buildkite/amd/test-amd-weekly.yml")


def _load():
    spec = importlib.util.spec_from_file_location("hf_offline_check", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


check = _load()


@pytest.fixture
def hub_cache(tmp_path, monkeypatch):
    """An empty Hugging Face hub cache that ``snapshot_download`` reads."""
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(tmp_path))
    return tmp_path


def _cache_model(hub_cache: Path, repo_id: str) -> Path:
    """Lay out ``repo_id`` the way ``snapshot_download`` stores it; return its blobs dir."""
    repo = hub_cache / f"models--{repo_id.replace('/', '--')}"
    commit = "0" * 40
    (repo / "refs").mkdir(parents=True)
    (repo / "refs" / "main").write_text(commit)
    blobs, snapshot = repo / "blobs", repo / "snapshots" / commit
    blobs.mkdir()
    snapshot.mkdir(parents=True)
    (blobs / "abc").write_text("{}")
    (snapshot / "config.json").symlink_to(blobs / "abc")
    return blobs


def test_cached_models_pass(hub_cache, capsys):
    _cache_model(hub_cache, "org/a")
    _cache_model(hub_cache, "org/b")
    assert check.main(["org/a", "org/b"]) == 0
    out = capsys.readouterr().out
    assert "[hf-offline] org/a: cached" in out
    assert "[hf-offline] org/b: cached" in out


def test_an_uncached_model_keeps_network_access(hub_cache, capsys):
    _cache_model(hub_cache, "org/a")
    assert check.main(["org/a", "org/absent"]) == 1
    assert "[hf-offline] org/absent: not in the local cache" in capsys.readouterr().out


def test_a_download_in_progress_keeps_network_access(hub_cache, capsys):
    blobs = _cache_model(hub_cache, "org/a")
    (blobs / "def.incomplete").write_bytes(b"partial")
    assert check.main(["org/a"]) == 1
    assert "[hf-offline] org/a: has an incomplete download" in capsys.readouterr().out


def test_main_reads_models_from_the_environment(hub_cache, monkeypatch):
    _cache_model(hub_cache, "org/a")
    monkeypatch.setenv("VLLM_CI_HF_OFFLINE_MODELS", " org/a ")
    assert check.main([]) == 0
    monkeypatch.setenv("VLLM_CI_HF_OFFLINE_MODELS", "org/a org/absent")
    assert check.main([]) == 1
    monkeypatch.delenv("VLLM_CI_HF_OFFLINE_MODELS")
    assert check.main([]) == 1


def _steps(steps):
    for step in steps:
        if "steps" in step:
            yield from _steps(step["steps"])
        else:
            yield step


def test_opted_in_jobs_list_their_models_and_depend_on_the_check():
    opted_in = {}
    for path in _PIPELINES:
        for step in _steps(yaml.safe_load(path.read_text(encoding="utf-8"))["steps"]):
            models = (step.get("env") or {}).get("VLLM_CI_HF_OFFLINE_MODELS")
            if models:
                opted_in[step["label"]] = models.split()
                assert all(m.count("/") == 1 for m in models.split()), step["label"]
                assert "rocm_hf_offline" in step["source_file_dependencies"], step["label"]
    # Nightly #18301 failed this job's Z-Image tests on a Hub file-list request.
    assert opted_in == {
        "Diffusion · Quantization · 1-GPU": [
            "Tongyi-MAI/Z-Image-Turbo",
            "black-forest-labs/FLUX.1-dev",
            "ByteDance-Seed/BAGEL-7B-MoT",
            "feizhai123/hunyuan-image3-modelopt-fp8",
        ],
    }
    deps = yaml.safe_load((ROOT / ".buildkite/common/ci_source_file_dependencies.yml").read_text(encoding="utf-8"))
    assert deps["source_file_dependencies"]["rocm_hf_offline"] == [".buildkite/amd/scripts/hf_offline_check.py"]


def test_the_runner_goes_offline_only_when_the_check_passes():
    runner = (ROOT / ".buildkite/amd/scripts/run-amd-test.sh").read_text(encoding="utf-8")
    guard = 'if [[ -n "${VLLM_CI_HF_OFFLINE_MODELS:-}" ]]; then'
    check_call = (
        'if python3 "$(dirname "${BASH_SOURCE[0]}")/hf_offline_check.py"; then\n        export HF_HUB_OFFLINE=1'
    )
    assert guard in runner
    assert check_call in runner
    assert runner.index(guard) < runner.index(check_call) < runner.index('echo "Commands:${commands}"')
    assert runner.count("export HF_HUB_OFFLINE=1") == 1
