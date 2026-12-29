# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU checks for the NPU MonoKernel layout, routing and precision contracts."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_omni.diffusion.models.qwen_image_21.monokernel import create_executor
from vllm_omni.diffusion.models.qwen_image_21.npu.monokernel.plans import catlass_split as qwen_runtime
from vllm_omni.diffusion.models.qwen_image_21.npu.monokernel.plans.catlass_split import CatlassSplit
from vllm_omni.monokernel.selector import select_executor

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_sp_requires_sp_entry_point(monkeypatch):
    library = SimpleNamespace(
        q21_plan=object(), q21_launch_pre_v2=object(), q21_launch_fa_v2=object(), q21_launch_post_v2=object()
    )
    monkeypatch.setattr(qwen_runtime, "load_library", lambda path: library)
    stack = CatlassSplit(Path(__file__))
    stack.require_library(SimpleNamespace(sequence_parallel_size=1))
    monkeypatch.setattr(stack, "_all_ranks", lambda parallel, available, device: available)
    sp = SimpleNamespace(sequence_parallel_size=2)
    with pytest.raises(RuntimeError, match="qwen_image_21:bf16"):
        stack.require_library(sp)
    library.q21_launch_sp_v2 = object()
    stack.require_library(sp)
    monkeypatch.setattr(stack, "_all_ranks", lambda parallel, available, device: False)
    with pytest.raises(RuntimeError, match="restart all workers"):
        stack.require_library(sp)


def test_unsupported_precision_fails_before_loading_library():
    for precision in ("w8a8", "int8", "mxfp8"):
        with pytest.raises(NotImplementedError, match="BF16 only"):
            CatlassSplit("missing.so", precision=precision)


def test_missing_installed_kernel_explains_how_to_build(tmp_path):
    stack = CatlassSplit()
    assert stack.library == Path(qwen_runtime.__file__).parents[1] / "bf16" / "libqwen21_block.so"
    stack.library = tmp_path / "missing.so"
    with pytest.raises(RuntimeError, match="python tools/build_monokernel.py qwen_image_21:bf16") as exc:
        stack.require_library(SimpleNamespace(sequence_parallel_size=1))
    assert isinstance(exc.value.__cause__, FileNotFoundError)
    assert "omit --monokernel" in str(exc.value)
    assert stack.weights is None


@torch.inference_mode()
def test_model_routing_preserves_unsupported_paths(monkeypatch):
    stack = CatlassSplit()
    available = Mock(return_value=True)
    monkeypatch.setattr(stack, "_supports_device", available)
    parallel = SimpleNamespace(sequence_parallel_size=1)
    assert stack._select(parallel, torch.empty(1, 256, 4096), None, 41) is None
    x = SimpleNamespace(device=SimpleNamespace(type="npu"), dtype=torch.float16, shape=(1, 256, 4096))
    assert stack._select(parallel, x, None, 41) is None
    available.assert_not_called()
    x.dtype = torch.bfloat16
    assert stack._select(parallel, x, object(), 41) is None
    assert stack._select(parallel, x, None, 41) == "single"
    stack.weights = [object()]
    assert stack._select(parallel, x, None, 41, has_lora=True) is None
    assert stack.weights is None
    sp = SimpleNamespace(
        sequence_parallel_size=2, ulysses_degree=2, ring_degree=1, ulysses_mode="strict", ulysses_overlap_chunks=0
    )
    assert stack._select(sp, x, None, 41) == "packed"
    x.shape = (1, 2048, 4096)
    assert stack._select(sp, x, None, 41) == "packed"
    sp.ulysses_overlap_chunks = 4
    assert stack._select(sp, x, None, 41) == "bridge"
    sp.ulysses_overlap_chunks = 2
    assert stack._select(sp, x, None, 41) == "overlap"
    custom = CatlassSplit(chunk_sizes=[6, 10])
    monkeypatch.setattr(custom, "_supports_device", available)
    assert custom._select(sp, x, None, 41) == "bridge"
    assert stack._select(sp, x, object(), 41) == "bridge"
    sp.ulysses_a2a_backend = "copy_engine"
    assert stack._select(sp, x, None, 41) == "bridge"


def test_disabled_and_named_plan_selection():
    factory = Mock()
    factories = {"catlass_split": factory}
    assert create_executor(None, SimpleNamespace(), None) is None
    with pytest.raises(ValueError, match="requires --monokernel"):
        select_executor(False, {"monokernel_plan": "catlass_split"}, factories, default="catlass_split")
    with pytest.raises(ValueError, match="Unsupported monokernel_plan"):
        select_executor(True, {"monokernel_plan": "catlass_full"}, factories, default="catlass_split")
    factory.assert_not_called()
    for cfg in ({}, {"monokernel_plan": "auto"}, {"monokernel_plan": "catlass_split"}):
        assert select_executor(True, cfg, factories, default="catlass_split") is factory.return_value
    assert factory.call_count == 3


@pytest.mark.parametrize("stage", ["pre", "fa", "post"])
def test_incomplete_library_fails_at_startup(monkeypatch, stage):
    library = SimpleNamespace(q21_plan=object(), q21_launch_zn_v2=object())
    for other in ("pre", "fa", "post"):
        if stage != other:
            setattr(library, f"q21_launch_{other}_v2", object())
    monkeypatch.setattr(qwen_runtime, "load_library", lambda path: library)
    with pytest.raises(RuntimeError, match="build_monokernel.py"):
        CatlassSplit(Path(__file__)).require_library(SimpleNamespace(sequence_parallel_size=1))


def test_executor_releases_packed_weights():
    executor = CatlassSplit()
    executor.weights = [object()]
    executor.invalidate()
    assert executor.weights is None


def test_monokernel_config_roundtrip():
    from vllm_omni.config.omni_config import extract_diffusion_stage_config_kwargs
    from vllm_omni.diffusion.data import OmniDiffusionConfig

    args = {"monokernel": True, "additional_config": {"monokernel_plan": "catlass_split"}}
    cfg = OmniDiffusionConfig.from_kwargs(**extract_diffusion_stage_config_kwargs(args, stage_id=0))
    assert cfg.monokernel is True
    assert cfg.additional_config == args["additional_config"]
    assert not OmniDiffusionConfig.from_kwargs().monokernel


@torch.inference_mode()
def test_plan_returns_native_or_a_callable(monkeypatch):
    executor = CatlassSplit()
    monkeypatch.setattr(executor, "_supports_device", lambda *args: True)
    parallel = SimpleNamespace(sequence_parallel_size=1)
    x = SimpleNamespace(device=SimpleNamespace(type="npu"), dtype=torch.bfloat16, shape=(1, 384, 4096))
    assert executor.plan(parallel, x, object(), 28) is None
    assert callable(executor.plan(parallel, x, None, 28))
    x.shape = (2, 384, 4096)
    assert executor.plan(parallel, x, None, 28) is None
