# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Optional memory probes work without CUDA snapshot support on NPU workers."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize("is_310p", [False, True])
def test_npu_worker_memory_probe_is_unsupported(monkeypatch, is_310p):
    # Load the production class while replacing only the hardware dependencies.
    # The upstream worker deliberately has no optional Omni memory RPC method.
    upstream = ModuleType("vllm_ascend.worker.worker")
    upstream_worker = type("NPUWorker", (), {})
    monkeypatch.setattr(upstream, "NPUWorker", upstream_worker, raising=False)
    upstream_310p = ModuleType("vllm_ascend._310p.worker_310p")
    upstream_worker_310p = type("NPUWorker310", (), {})
    monkeypatch.setattr(upstream_310p, "NPUWorker310", upstream_worker_310p, raising=False)
    soc = ModuleType("vllm_omni.platforms.npu._310p")
    monkeypatch.setattr(soc, "is_310p", lambda: is_310p, raising=False)
    for module in (upstream, upstream_310p, soc):
        monkeypatch.setitem(sys.modules, module.__name__, module)

    source = Path(__file__).resolve().parents[3] / "vllm_omni/platforms/npu/worker/base.py"
    spec = importlib.util.spec_from_file_location("_npu_worker_memory_probe", source)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    worker = object.__new__(module.OmniNPUWorkerBase)
    expected_base = upstream_worker_310p if is_310p else upstream_worker
    assert isinstance(worker, expected_base)
    # RPC dispatch resolves a method on the worker. Unsupported optional stats
    # should return None, without requiring a runner or touching device memory.
    assert getattr(worker, "get_stage_post_warmup_memory_stats")() is None


def test_concrete_npu_workers_preserve_unsupported_memory_probe(monkeypatch):
    upstream = ModuleType("vllm_ascend.worker.worker")
    monkeypatch.setattr(upstream, "NPUWorker", type("NPUWorker", (), {}), raising=False)
    upstream_310p = ModuleType("vllm_ascend._310p.worker_310p")
    monkeypatch.setattr(upstream_310p, "NPUWorker310", type("NPUWorker310", (), {}), raising=False)
    soc = ModuleType("vllm_omni.platforms.npu._310p")
    monkeypatch.setattr(soc, "is_310p", lambda: False, raising=False)
    v2_runner = ModuleType("vllm_ascend.worker.v2.model_runner")
    monkeypatch.setattr(v2_runner, "NPUModelRunner", type("NPUModelRunner", (), {}), raising=False)
    ascend_runner = ModuleType("vllm_ascend.worker.v2")
    monkeypatch.setattr(ascend_runner, "model_runner", v2_runner, raising=False)
    ascend_patch = ModuleType("vllm_omni.platforms.npu.ascend_warmup_patch")
    monkeypatch.setattr(ascend_patch, "apply_ascend_warmup_patch", lambda: None, raising=False)
    shared_kv = ModuleType("vllm_omni.platforms.npu.minicpmo_shared_kv")
    monkeypatch.setattr(shared_kv, "install_minicpmo_shared_kv", lambda *_args: None, raising=False)
    npu_ar_runner = ModuleType("vllm_omni.platforms.npu.worker.npu_omni_model_runner")
    monkeypatch.setattr(npu_ar_runner, "NPUOmniARModelRunner", type("NPUOmniARModelRunner", (), {}), raising=False)
    npu_gen_runner = ModuleType("vllm_omni.platforms.npu.worker.npu_generation_model_runner")
    monkeypatch.setattr(
        npu_gen_runner, "NPUGenerationModelRunnerV2", type("NPUGenerationModelRunnerV2", (), {}), raising=False
    )

    for module in (
        upstream,
        upstream_310p,
        soc,
        v2_runner,
        ascend_runner,
        ascend_patch,
        shared_kv,
        npu_ar_runner,
        npu_gen_runner,
    ):
        monkeypatch.setitem(sys.modules, module.__name__, module)

    base_path = Path(__file__).resolve().parents[3] / "vllm_omni/platforms/npu/worker/base.py"
    base_spec = importlib.util.spec_from_file_location("vllm_omni.platforms.npu.worker.base", base_path)
    assert base_spec is not None and base_spec.loader is not None
    base_mod = importlib.util.module_from_spec(base_spec)
    monkeypatch.setitem(sys.modules, "vllm_omni.platforms.npu.worker.base", base_mod)
    base_spec.loader.exec_module(base_mod)

    for module_name, cls_name in (
        ("vllm_omni.platforms.npu.worker.npu_ar_worker", "NPUARWorker"),
        ("vllm_omni.platforms.npu.worker.npu_generation_worker", "NPUGenerationWorker"),
    ):
        rel = module_name.replace(".", "/") + ".py"
        spec = importlib.util.spec_from_file_location(module_name, Path(__file__).resolve().parents[3] / rel)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        worker = object.__new__(getattr(mod, cls_name))
        worker.rank = 0
        assert worker.get_stage_post_warmup_memory_stats() is None
