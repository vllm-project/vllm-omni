# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU contract test for NPU MRv2 bound KV-cache export under native vLLM 0.35 KVCacheGroup."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_REAL_RUNNER_MODULE = "vllm_omni.platforms.npu.worker.npu_omni_model_runner"
_REAL_RUNNER_PARENT = "vllm_omni.platforms.npu.worker"
_ISOLATED_RUNNER_MODULE = "_test_isolated_npu_omni_model_runner"
_SKIP_REASON = "Requires vLLM 0.35+ KVCacheGroup.from_layers"


def _install_vllm_ascend_stubs(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeNPUModelRunner:
        pass

    ascend_pkg = types.ModuleType("vllm_ascend")
    ascend_pkg.__path__ = []  # type: ignore[attr-defined]

    worker_pkg = types.ModuleType("vllm_ascend.worker")
    worker_pkg.__path__ = []  # type: ignore[attr-defined]

    v2_pkg = types.ModuleType("vllm_ascend.worker.v2")
    v2_pkg.__path__ = []  # type: ignore[attr-defined]

    model_runner_mod = types.ModuleType("vllm_ascend.worker.v2.model_runner")
    model_runner_mod.NPUModelRunner = _FakeNPUModelRunner  # type: ignore[attr-defined]
    model_runner_mod.init_speculator = lambda *args, **kwargs: None  # type: ignore[attr-defined]

    ascend_pkg.worker = worker_pkg  # type: ignore[attr-defined]
    worker_pkg.v2 = v2_pkg  # type: ignore[attr-defined]
    v2_pkg.model_runner = model_runner_mod  # type: ignore[attr-defined]

    for name, module in (
        ("vllm_ascend", ascend_pkg),
        ("vllm_ascend.worker", worker_pkg),
        ("vllm_ascend.worker.v2", v2_pkg),
        ("vllm_ascend.worker.v2.model_runner", model_runner_mod),
    ):
        monkeypatch.setitem(sys.modules, name, module)


def _load_isolated_npu_runner_module(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    module_path = Path(__file__).resolve().parents[3] / "vllm_omni/platforms/npu/worker/npu_omni_model_runner.py"
    spec = importlib.util.spec_from_file_location(_ISOLATED_RUNNER_MODULE, module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, _ISOLATED_RUNNER_MODULE, module)
    spec.loader.exec_module(module)
    return module


def test_bound_kv_export_with_native_vllm_035_kv_cache_group(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise _bound_kv_caches_for_transfer + _extract_kv_cache with native KVCacheGroup on CPU."""
    try:
        from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
        from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup
        from vllm.v1.worker.gpu import model_runner as gpu_runner

        from vllm_omni.distributed.omni_connectors.kv_transfer_manager import OmniKVTransferManager
        from vllm_omni.v1_compat.kv_specs import FullAttentionSpec
    except ImportError:
        pytest.skip(_SKIP_REASON)

    if not hasattr(KVCacheGroup, "from_layers") or not hasattr(FullAttentionManager, "layer_config"):
        pytest.skip(_SKIP_REASON)

    _install_vllm_ascend_stubs(monkeypatch)
    monkeypatch.setattr(gpu_runner, "init_speculator", gpu_runner.init_speculator)

    before_module = sys.modules.get(_REAL_RUNNER_MODULE)
    before_parent_attr = getattr(sys.modules.get(_REAL_RUNNER_PARENT), "npu_omni_model_runner", None)

    npu_runner_mod = _load_isolated_npu_runner_module(monkeypatch)

    assert sys.modules.get(_REAL_RUNNER_MODULE) is before_module
    assert getattr(sys.modules.get(_REAL_RUNNER_PARENT), "npu_omni_model_runner", None) is before_parent_attr

    bound_kv_caches_for_transfer = npu_runner_mod._bound_kv_caches_for_transfer

    names = [f"model.layers.{i}.self_attn.attn" for i in range(4)]
    first = torch.arange(3 * 2 * 2 * 4).reshape(3, 2, 2, 4).float()
    second = first + 100
    pairs = [(first, first + 1000), (second, second + 1000)]
    context = {name: MagicMock(kv_cache=pairs[i // 2]) for i, name in enumerate(names)}
    context["vision.attn"] = MagicMock(kv_cache=torch.empty(0))

    spec = FullAttentionSpec(block_size=2, num_kv_heads=2, head_size=4, dtype=torch.float32)
    group = KVCacheGroup.from_layers({name: FullAttentionManager.layer_config(spec) for name in (names[0], names[2])})
    config = KVCacheConfig(num_blocks=3, kv_cache_tensors=[], kv_cache_groups=[group])

    bound = bound_kv_caches_for_transfer(context, config, {names[1]: names[0], names[3]: names[2]})
    assert len(bound) == 4
    assert bound[0] is bound[1] is pairs[0]
    assert bound[2] is bound[3] is pairs[1]

    manager = object.__new__(OmniKVTransferManager)
    exported = manager._extract_kv_cache("test", [2, 0, 1], 5, bound, 2, "auto")
    assert exported is not None
    for index, (key, value) in enumerate(bound):
        for name, tensor in (("key_cache", key), ("value_cache", value)):
            expected = torch.cat([tensor[2], tensor[0], tensor[1]])[:5]
            torch.testing.assert_close(exported.layer_blocks[name][index], expected)


def test_skips_cleanly_when_kv_cache_group_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    """When KVCacheGroup is absent (e.g. Ascend vLLM 0.34), the native 0.35 test skips cleanly."""
    import vllm.v1.kv_cache_interface as kv_cache_interface

    monkeypatch.delattr(kv_cache_interface, "KVCacheGroup", raising=False)
    with pytest.raises(pytest.skip.Exception, match=r"Requires vLLM 0\.35\+ KVCacheGroup\.from_layers"):
        test_bound_kv_export_with_native_vllm_035_kv_cache_group(monkeypatch)
