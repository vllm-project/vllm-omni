# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU checks for the NPU MegaKernel layout, routing and precision contracts."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_omni.diffusion.models.qwen_image_21.npu.megakernel import DecodeStack
from vllm_omni.diffusion.models.qwen_image_21.npu.megakernel import runtime as qwen_runtime
from vllm_omni.platforms.npu.megakernel import LinearPlan, pack_zn, runtime

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize(
    ("name", "cube", "vector", "expected"),
    [
        ("Ascend910B2", 24, 48, 24),
        ("Ascend910B4", 20, 40, 20),
        ("Ascend910B2", 24, 40, 20),
        ("Ascend910B2", 20, 48, 20),
        ("Ascend910B2", 19, 48, None),
        ("Ascend910B4", 20, 39, None),
        ("Ascend910B", 24, 48, None),
        ("Ascend910_9391", 24, 48, None),
        ("Ascend950", 32, 64, None),
    ],
)
def test_select_core_count(name, cube, vector, expected):
    assert runtime.select_core_count(name, cube, vector) == expected


def test_sp_requires_sp_entry_point(monkeypatch):
    library = SimpleNamespace(q21_plan=object(), q21_launch_zn_v2=object())
    monkeypatch.setattr(qwen_runtime, "load_library", lambda path: library)
    stack = DecodeStack(Path(__file__))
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


@pytest.mark.parametrize(("dtype", "lanes"), [(torch.bfloat16, 16), (torch.int8, 32)])
def test_zn_panels(dtype, lanes):
    w = (torch.arange(64 * 48).reshape(48, 64) % 127).to(dtype).T
    packed = pack_zn(w)
    assert packed.shape == (64 // lanes, 48, lanes)
    assert packed.is_contiguous()
    for i in range(64):
        assert torch.equal(packed[i // lanes, :, i % lanes], w[i])


@pytest.mark.parametrize(
    ("shape", "dtype"),
    [((16, 16), torch.int8), ((32, 15), torch.bfloat16), ((0, 16), torch.int8), ((32, 16), torch.float32)],
)
def test_zn_invalid_weights(shape, dtype):
    with pytest.raises(ValueError):
        pack_zn(torch.empty(shape, dtype=dtype))


def test_unsupported_precision_fails_before_loading_library():
    for precision in ("w8a8", "int8", "mxfp8"):
        with pytest.raises(NotImplementedError, match="BF16 only"):
            DecodeStack("missing.so", precision=precision)
    with pytest.raises(NotImplementedError, match="MXFP8"):
        LinearPlan("missing.so", torch.device("cpu"), precision="mxfp8")
    with pytest.raises(ValueError, match="w8a8"):
        LinearPlan("missing.so", torch.device("cpu"), precision="int8")


def test_missing_installed_kernel_explains_how_to_build(tmp_path):
    stack = DecodeStack()
    assert stack.library == Path(qwen_runtime.__file__).parent / "bf16" / "libqwen21_block.so"
    stack.library = tmp_path / "missing.so"
    with pytest.raises(RuntimeError, match="python tools/build_megakernel.py qwen_image_21:bf16") as exc:
        stack.require_library(SimpleNamespace(sequence_parallel_size=1))
    assert isinstance(exc.value.__cause__, FileNotFoundError)
    assert "disable qwen_image_21_megakernel" in str(exc.value)
    assert stack.weights is None


@torch.inference_mode()
def test_model_routing_preserves_unsupported_paths(monkeypatch):
    stack = DecodeStack()
    available = Mock(return_value=True)
    monkeypatch.setattr(stack, "_supports_device", available)
    parallel = SimpleNamespace(sequence_parallel_size=1)
    assert stack.select(parallel, torch.empty(1, 256, 4096), None, 41) is None
    x = SimpleNamespace(device=SimpleNamespace(type="npu"), dtype=torch.float16, shape=(1, 256, 4096))
    assert stack.select(parallel, x, None, 41) is None
    available.assert_not_called()
    x.dtype = torch.bfloat16
    assert stack.select(parallel, x, object(), 41) is None
    assert stack.select(parallel, x, None, 41) == "single"
    stack.weights = [object()]
    assert stack.select(parallel, x, None, 41, has_lora=True) is None
    assert stack.weights is None
    sp = SimpleNamespace(sequence_parallel_size=2, ulysses_degree=2, ring_degree=1, ulysses_mode="strict")
    assert stack.select(sp, x, None, 41) == "packed"
    x.shape = (1, 2048, 4096)
    assert stack.select(sp, x, None, 41) == "overlap"
    assert stack.select(sp, x, object(), 41) == "bridge"
    sp.ulysses_a2a_backend = "copy_engine"
    assert stack.select(sp, x, None, 41) == "bridge"
