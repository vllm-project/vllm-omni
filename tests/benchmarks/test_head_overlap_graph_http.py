# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import hashlib
import json
import sys

import pytest

from benchmarks.diffusion.head_overlap import benchmark_graph_http as benchmark

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.benchmark]


@pytest.mark.parametrize("mode", ["base", "chunk2", "chunk4", "auto"])
def test_mode_selects_overlap_chunks_without_frozen_worker(tmp_path, monkeypatch, mode):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("VLLM_OMNI_PACKED_QKV", "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    monkeypatch.delenv("HEAD_OVERLAP_EXPERIMENT", raising=False)
    (tmp_path / "SOURCE_SHA").write_text("test-head")
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            [
                {
                    "server_params": {
                        "model": "test-model",
                        "serve_args": {
                            "enable-diffusion-pipeline-profiler": False,
                            "ulysses-a2a-backend": "copy_engine",
                        },
                    }
                }
            ]
        )
    )
    request = tmp_path / "request.json"
    request.write_text(
        json.dumps({"reference_sha256": hashlib.sha256(bytes([0])).hexdigest(), "form_fields": {"size": "1536x1536"}})
    )
    reference = tmp_path / "reference.txt"
    reference.write_text("data:application/octet-stream;base64,AA==")
    output = tmp_path / "output"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark",
            "--config",
            str(config),
            "--request",
            str(request),
            "--reference",
            str(reference),
            "--execution",
            "graph",
            "--mode",
            mode,
            "--output",
            str(output),
        ],
    )
    captured = []

    class StopBeforeServerError(Exception):
        pass

    def server(model, args, **kwargs):
        captured.extend(args)
        raise StopBeforeServerError

    monkeypatch.setattr(benchmark, "OmniServer", server)
    with pytest.raises(StopBeforeServerError):
        benchmark.main()
    assert "--worker-extension-cls" not in captured
    manifest = json.loads((output / f"graph-{mode}" / "manifest.json").read_text())
    assert manifest["mode"] == mode
    assert "cost_profile_sha256" not in manifest
    assert captured[captured.index("--ulysses-overlap-chunks") + 1] == str(benchmark.MODES[mode])
