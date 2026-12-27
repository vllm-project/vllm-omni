# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Behavior tests for the AMD CI Hugging Face weight prewarm step."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import yaml

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

ROOT = Path(__file__).resolve().parents[2]
_SCRIPT = ROOT / ".buildkite/amd/scripts/prewarm_hf_weights.py"
_PIPELINES = (ROOT / ".buildkite/amd/test-amd-nightly.yml", ROOT / ".buildkite/amd/test-amd-weekly.yml")


def _load():
    spec = importlib.util.spec_from_file_location("prewarm_hf_weights", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


prewarm = _load()


def _snapshot(tmp_path: Path) -> Path:
    """A Hugging Face style snapshot whose entries are symlinks into a blob store."""
    blobs, snapshot = tmp_path / "blobs", tmp_path / "snapshots" / "abc"
    blobs.mkdir(parents=True)
    (snapshot / "transformer").mkdir(parents=True)
    files = {
        "model-00001.safetensors": 3 << 20,
        "transformer/diffusion_pytorch_model.safetensors": 5 << 20,
        "pytorch_model.bin": 1 << 20,
        "config.json": 100,
        "tokenizer.json": 200,
    }
    for name, size in files.items():
        blob = blobs / name.replace("/", "_")
        blob.write_bytes(b"x" * size)
        (snapshot / name).symlink_to(blob)
    # Two snapshot entries can point at one blob; it is read once.
    (snapshot / "copy.safetensors").symlink_to(blobs / "model-00001.safetensors")
    return snapshot


def test_weight_files_are_resolved_deduplicated_and_largest_first(tmp_path):
    files = prewarm.weight_files(_snapshot(tmp_path))
    assert [p.name for p in files] == [
        "transformer_diffusion_pytorch_model.safetensors",
        "model-00001.safetensors",
        "pytorch_model.bin",
    ]


def test_prewarm_reads_every_weight_byte(tmp_path, monkeypatch, capsys):
    root = _snapshot(tmp_path)
    monkeypatch.setattr(prewarm, "snapshot_dir", lambda repo_id: root)
    assert prewarm.prewarm(["org/model"], budget_s=60, workers=2) == 9 << 20
    assert "org/model: complete, 0.0/0.0 GiB in 3 files" in capsys.readouterr().out


def test_an_uncached_model_is_skipped(monkeypatch, capsys):
    import huggingface_hub

    def missing(repo_id, local_files_only):
        assert local_files_only
        raise FileNotFoundError(repo_id)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", missing)
    assert prewarm.prewarm(["org/absent"], budget_s=60, workers=2) == 0
    assert "org/absent: not in the local cache (FileNotFoundError); skipping" in capsys.readouterr().out


def test_an_exhausted_budget_stops_reading(tmp_path, monkeypatch, capsys):
    root = _snapshot(tmp_path)
    monkeypatch.setattr(prewarm, "snapshot_dir", lambda repo_id: root)
    assert prewarm.prewarm(["org/model", "org/other"], budget_s=0, workers=2) == 0
    out = capsys.readouterr().out
    assert "org/model: partial (time budget)" in out
    assert "org/other" not in out


def test_main_reads_models_from_the_environment_and_never_fails(monkeypatch):
    seen = []
    monkeypatch.setenv("VLLM_CI_PREWARM_HF_MODELS", "org/a  org/b")

    def boom(repo_ids, *, budget_s, workers):
        seen.append((list(repo_ids), budget_s))
        raise OSError("storage went away")

    monkeypatch.setattr(prewarm, "prewarm", boom)
    assert prewarm.main([]) == 0
    assert seen == [(["org/a", "org/b"], 600.0)]
    monkeypatch.delenv("VLLM_CI_PREWARM_HF_MODELS")
    assert prewarm.main([]) == 0
    assert len(seen) == 1


def _steps(steps):
    for step in steps:
        if "steps" in step:
            yield from _steps(step["steps"])
        else:
            yield step


def test_the_slow_loading_jobs_prewarm_their_models():
    prewarmed = {}
    for path in _PIPELINES:
        for step in _steps(yaml.safe_load(path.read_text(encoding="utf-8"))["steps"]):
            models = (step.get("env") or {}).get("VLLM_CI_PREWARM_HF_MODELS")
            if models:
                prewarmed[step["label"]] = models
                assert all(m.count("/") == 1 for m in models.split()), step["label"]
    # The jobs that timed out on cold weight loads in Dec 2026 nightlies and weekly.
    assert set(prewarmed) == {
        "Qwen3-Omni Function Expansion",
        "Qwen3-Omni Accuracy",
        "Qwen3-Omni AITER-on Smoke",
        "Qwen3-Omni Async-Chunk Perf",
        "Qwen3-Omni Duplex Playback",
        "MiniCPM-o 4.5 Daily-Omni Accuracy",
        "MiniCPM-o 4.5 Seed-TTS Accuracy",
        "Diffusion X2I · Perf · Qwen-Image-2.1 Ulysses · 4-GPU",
        "Qwen-Image Edit and Layered online · 2-GPU",
        "Boogu online · 2-GPU",
    }


def test_the_runner_prewarms_only_steps_that_ask():
    runner = (ROOT / ".buildkite/amd/scripts/run-amd-test.sh").read_text(encoding="utf-8")
    guard = 'if [[ -n "${VLLM_CI_PREWARM_HF_MODELS:-}" ]]; then'
    assert guard in runner
    assert runner.index(guard) < runner.index('echo "Commands:${commands}"')
    assert 'prewarm_hf_weights.py" || echo' in runner
