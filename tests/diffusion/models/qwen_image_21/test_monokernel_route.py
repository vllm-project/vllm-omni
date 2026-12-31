# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU checks for the NPU MonoKernel layout, routing and precision contracts."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_omni.diffusion.models.qwen_image_21.monokernel import create_executor
from vllm_omni.diffusion.models.qwen_image_21.npu.monokernel.plans import catlass as qwen_runtime
from vllm_omni.diffusion.models.qwen_image_21.npu.monokernel.plans.catlass import CatlassExecutor
from vllm_omni.monokernel.selector import select_executor

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture
def b2(monkeypatch):
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_device=lambda: 0), raising=False)
    monkeypatch.setattr(qwen_runtime, "device_config", lambda index: ("2201", 24))


def test_sp_requires_sp_entry_point(monkeypatch, b2):
    library = SimpleNamespace(
        q21_plan_v2=object(),
        q21_launch_pre_v2=object(),
        q21_launch_fa_v2=object(),
        q21_launch_post_v2=object(),
        q21_launch_prefill_v2=object(),
    )
    monkeypatch.setattr(qwen_runtime, "load_library", lambda path, arch: library)
    stack = CatlassExecutor(Path(__file__))
    stack.require_library(SimpleNamespace(sequence_parallel_size=1))
    monkeypatch.setattr(stack, "_all_ranks", lambda parallel, available: available)
    sp = SimpleNamespace(sequence_parallel_size=2, ulysses_degree=2, ring_degree=1, ulysses_mode="strict")
    with pytest.raises(RuntimeError, match="qwen_image_21:bf16"):
        stack.require_library(sp)
    library.q21_launch_sp_v2 = object()
    stack.require_library(sp)
    del library.q21_launch_prefill_v2
    with pytest.raises(RuntimeError, match="q21_launch_prefill_v2"):
        stack.require_library(sp)
    # Ring uses its original prefill and only needs the SP decode entry.
    sp.ulysses_degree, sp.ring_degree = 1, 2
    stack.require_library(sp)
    monkeypatch.setattr(stack, "_all_ranks", lambda parallel, available: False)
    with pytest.raises(RuntimeError, match="restart all workers"):
        stack.require_library(sp)


def test_unsupported_precision_fails_before_loading_library():
    for precision in ("w8a8", "int8", "mxfp8"):
        with pytest.raises(NotImplementedError, match="BF16 only"):
            CatlassExecutor("missing.so", precision=precision)


def test_unsupported_arch_fails_before_loading_and_checks_peers(monkeypatch, b2):
    stack = CatlassExecutor()
    load = Mock()
    monkeypatch.setattr(qwen_runtime, "load_library", load)
    monkeypatch.setattr(qwen_runtime, "device_config", Mock(side_effect=ValueError("Ascend950DT requires 3510")))
    consensus = Mock(return_value=False)
    monkeypatch.setattr(stack, "_all_ranks", consensus)
    parallel = SimpleNamespace(sequence_parallel_size=2)
    with pytest.raises(RuntimeError, match="Ascend950DT.*3510"):
        stack.require_library(parallel)
    consensus.assert_called_once_with(parallel, False)
    load.assert_not_called()


def test_selected_plan_resolves_library_at_startup(tmp_path, b2, monkeypatch):
    from vllm_omni.platforms.npu.monokernel import build

    resolver = Mock(return_value=tmp_path / "2201/missing.so")
    monkeypatch.setattr(build, "ensure_library", resolver)
    assert create_executor(None, SimpleNamespace(), None) is None
    stack = CatlassExecutor()
    resolver.assert_not_called()
    with pytest.raises(RuntimeError, match="vllm-omni-build-monokernel qwen_image_21:bf16") as exc:
        stack.require_library(SimpleNamespace(sequence_parallel_size=1))
    resolver.assert_called_once_with("qwen_image_21:bf16", "2201")
    assert isinstance(exc.value.__cause__, FileNotFoundError)
    assert stack.library == tmp_path / "2201/missing.so"
    assert "omit --monokernel" in str(exc.value)
    assert stack.weights is None


def test_failed_build_reports_unavailable_to_sp_peers(b2, monkeypatch):
    stack = CatlassExecutor()
    monkeypatch.setattr(qwen_runtime, "default_library", Mock(side_effect=RuntimeError("CATLASS build failed")))
    load = Mock()
    monkeypatch.setattr(qwen_runtime, "load_library", load)
    consensus = Mock(return_value=False)
    monkeypatch.setattr(stack, "_all_ranks", consensus)
    parallel = SimpleNamespace(sequence_parallel_size=2)
    with pytest.raises(RuntimeError, match="CATLASS build failed.*vllm-omni-build-monokernel"):
        stack.require_library(parallel)
    consensus.assert_called_once_with(parallel, False)
    load.assert_not_called()


@torch.inference_mode()
def test_model_routing_preserves_unsupported_paths():
    stack = CatlassExecutor()
    parallel = SimpleNamespace(sequence_parallel_size=1)
    assert stack._select(parallel, torch.empty(1, 256, 4096), None, 41) is None
    x = SimpleNamespace(device=SimpleNamespace(type="npu"), dtype=torch.float16, shape=(1, 256, 4096))
    assert stack._select(parallel, x, None, 41) is None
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
    custom = CatlassExecutor(chunk_sizes=[6, 10])
    assert custom._select(sp, x, None, 41) == "bridge"
    assert stack._select(sp, x, object(), 41) == "bridge"
    sp.ulysses_a2a_backend = "copy_engine"
    assert stack._select(sp, x, None, 41) == "bridge"


@pytest.mark.parametrize("peers", [2, 4])
@pytest.mark.parametrize("rows", [512, 4096])
@pytest.mark.parametrize("chunks", [2, 4])
@torch.inference_mode()
def test_chunked_ulysses_keeps_omni_attention_guards(peers: int, rows: int, chunks: int):
    from vllm_omni.diffusion.data import DiffusionParallelConfig

    sp = DiffusionParallelConfig(ulysses_degree=peers, ulysses_overlap_chunks=chunks)
    x = SimpleNamespace(device=SimpleNamespace(type="npu"), dtype=torch.bfloat16, shape=(1, rows, 4096))
    assert CatlassExecutor()._select(sp, x, None, 28) == "bridge"


def test_disabled_and_named_plan_selection():
    factory = Mock()
    factories = {"catlass": factory}
    assert create_executor(None, SimpleNamespace(), None) is None
    with pytest.raises(ValueError, match="requires --monokernel"):
        select_executor(False, {"monokernel_plan": "catlass"}, factories, default="catlass")
    with pytest.raises(ValueError, match="Unsupported monokernel_plan"):
        select_executor(True, {"monokernel_plan": "catlass_full"}, factories, default="catlass")
    factory.assert_not_called()
    for cfg in ({}, {"monokernel_plan": "auto"}, {"monokernel_plan": "catlass"}):
        assert select_executor(True, cfg, factories, default="catlass") is factory.return_value
    assert factory.call_count == 3


@pytest.mark.parametrize("stage", ["plan", "pre", "fa", "post", "prefill"])
def test_incomplete_library_fails_at_startup(monkeypatch, stage, b2):
    library = SimpleNamespace(q21_plan=object(), q21_launch_zn_v2=object())
    if stage != "plan":
        library.q21_plan_v2 = object()
    for other in ("pre", "fa", "post", "prefill"):
        if stage != other:
            setattr(library, f"q21_launch_{other}_v2", object())
    monkeypatch.setattr(qwen_runtime, "load_library", lambda path, arch: library)
    with pytest.raises(RuntimeError, match="vllm-omni-build-monokernel"):
        CatlassExecutor(Path(__file__)).require_library(SimpleNamespace(sequence_parallel_size=1))


def test_executor_releases_packed_weights():
    executor = CatlassExecutor()
    executor.weights = [object()]
    executor.invalidate()
    assert executor.weights is None


def test_vae_releases_only_rebuildable_weights_under_pressure(monkeypatch):
    from vllm_omni.diffusion.models.qwen_image_21.pipeline_qwen_image_21 import QwenImage21Pipeline

    gib = 1 << 30
    api = SimpleNamespace(
        mem_get_info=Mock(return_value=(5 * gib, 60 * gib)),
        memory_reserved=lambda _: 53 * gib,
        memory_allocated=lambda _: 47 * gib,
    )
    monkeypatch.setattr(torch, "get_device_module", lambda _: api)
    executor = CatlassExecutor()
    executor.weights = [object()]
    pipeline = SimpleNamespace(
        transformer=SimpleNamespace(_monokernel=None),
        vae=SimpleNamespace(use_tiling=False, decoder=SimpleNamespace(up_blocks=[SimpleNamespace(out_dim=288), None])),
    )

    def prepare(side):
        QwenImage21Pipeline._make_room_for_vae(pipeline, torch.empty(1, 2, 3), side, side)

    prepare(2048)
    pipeline.transformer._monokernel = executor
    pipeline.vae.use_tiling = True
    prepare(2048)
    api.mem_get_info.assert_not_called()
    pipeline.vae.use_tiling = False
    prepare(1536)
    assert executor.weights is not None
    prepare(2048)
    assert executor.weights is None


def test_monokernel_config_roundtrip():
    from vllm_omni.config.omni_config import extract_diffusion_stage_config_kwargs
    from vllm_omni.diffusion.data import OmniDiffusionConfig

    args = {"monokernel": True, "additional_config": {"monokernel_plan": "catlass"}}
    cfg = OmniDiffusionConfig.from_kwargs(**extract_diffusion_stage_config_kwargs(args, stage_id=0))
    assert cfg.monokernel is True
    assert cfg.additional_config == args["additional_config"]
    assert not OmniDiffusionConfig.from_kwargs().monokernel


@pytest.mark.parametrize("m", [6144, 6145, 16384, 65536, 131072])
@torch.inference_mode()
def test_large_image_route_counts_target_and_prefix_tokens(m):
    executor = CatlassExecutor()
    parallel = SimpleNamespace(sequence_parallel_size=1)
    x = SimpleNamespace(device=SimpleNamespace(type="npu"), dtype=torch.bfloat16, shape=(1, m, 4096))
    assert executor._select(parallel, x, None, 131072 - m) == "single"
    assert executor._select(parallel, x, None, 131073 - m) is None
    assert executor._select(parallel, x, None, -1) is None


@torch.inference_mode()
def test_plan_returns_native_or_a_callable():
    executor = CatlassExecutor()
    parallel = SimpleNamespace(sequence_parallel_size=1)
    x = SimpleNamespace(device=SimpleNamespace(type="npu"), dtype=torch.bfloat16, shape=(1, 384, 4096))
    assert executor.plan(parallel, x, object(), 28) is None
    assert callable(executor.plan(parallel, x, None, 28))
    x.shape = (2, 384, 4096)
    assert executor.plan(parallel, x, None, 28) is None


@torch.inference_mode()
def test_joint_prefill_uses_native_attention_within_the_plan():
    executor = CatlassExecutor()
    single = SimpleNamespace(sequence_parallel_size=1)
    x = SimpleNamespace(device=SimpleNamespace(type="npu"), dtype=torch.bfloat16, shape=(1, 131072, 4096))
    mask = object()
    # The prefix is already part of x, unlike decode.
    assert executor.plan(single, x, mask, 65536, prefill=True).func == executor._run_prefill
    assert executor.plan(single, x, mask, 65536) is None
    assert executor.plan(single, x, None, 0, prefill=True).func == executor._run_prefill
    for prefix in (-1, 131072, None):
        assert executor.plan(single, x, mask, prefix, prefill=True) is None
    assert executor.plan(single, x, mask, 28, prefill=True, has_lora=True) is None
    x.shape = (2, 1024, 4096)
    assert executor.plan(single, x, mask, 28, prefill=True) is None


@pytest.mark.parametrize("peers", [2, 4])
@torch.inference_mode()
def test_replicated_prefix_prefill_routes_only_pure_strict_ulysses(peers):
    from vllm_omni.diffusion.data import DiffusionParallelConfig

    executor = CatlassExecutor()
    sp = DiffusionParallelConfig(ulysses_degree=peers)
    x = SimpleNamespace(device=SimpleNamespace(type="npu"), dtype=torch.bfloat16, shape=(1, 4128 + 4096 // peers, 4096))
    step = executor.plan(sp, x, object(), 4128, prefill=True)
    assert step.func == executor._run_prefill and step.args == (4128,)
    assert executor.plan(sp, x, None, 0, prefill=True).func == executor._run_prefill
    assert executor.plan(sp, x, None, 4128, prefill=True, has_lora=True) is None
    assert executor.plan(sp, x, None, x.shape[1], prefill=True) is None
    sp.ulysses_mode = "advanced_uaa"
    assert executor.plan(sp, x, object(), 4128, prefill=True) is None
    ring = DiffusionParallelConfig(ulysses_degree=peers // 2, ring_degree=2)
    assert executor.plan(ring, x, object(), 4128, prefill=True) is None
