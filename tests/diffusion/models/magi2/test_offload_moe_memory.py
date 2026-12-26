# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Regression tests for MAGI-2 MoE offloading memory hygiene and S-chunking."""

from __future__ import annotations

import copy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn as nn

from tests.diffusion.models.magi2.test_bf16_moe_wiring import _gpu_device
from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.models.magi2.layers.cuda import mh_moe as cuda_mh_moe
from vllm_omni.diffusion.models.magi2.layers.cuda.mh_moe import (
    Magi2MultiHeadMoE,
    Magi2MultiHeadMoEConfig,
)
from vllm_omni.diffusion.models.magi2.parallel import Magi2ParallelGroup
from vllm_omni.diffusion.offloader.layerwise_backend import _install_layerwise_hook_group
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.diffusion, pytest.mark.core_model]


@pytest.mark.cpu
def test_bf16_moe_chunk_tokens_bounds_and_validation(monkeypatch):
    monkeypatch.delenv("MAGI2_MOE_MAX_INTERMEDIATE_MB", raising=False)
    # 4-GPU 540p single (H=3, S=58000, K=6, I=1280, D=256, bf16) -> 2.99 GiB < 4 GiB -> unchunked.
    assert cuda_mh_moe._bf16_moe_chunk_tokens(58000, 3, 6, 1280, 256, 2) == 58000
    # 1-GPU 540p CFG2 (H=12, S=115600, K=6, I=1280, D=256, bf16) -> 23.8 GiB > 4 GiB -> chunked.
    chunk = cuda_mh_moe._bf16_moe_chunk_tokens(115600, 12, 6, 1280, 256, 2)
    assert 1 <= chunk < 115600
    assert chunk * 12 * 6 * (1280 + 256) * 2 <= 4096 * 1024 * 1024

    monkeypatch.setenv("MAGI2_MOE_MAX_INTERMEDIATE_MB", "0")
    assert cuda_mh_moe._bf16_moe_chunk_tokens(340000, 12, 6, 1280, 256, 2) == 340000

    monkeypatch.setenv("MAGI2_MOE_MAX_INTERMEDIATE_MB", "-1")
    with pytest.raises(ValueError, match="non-negative"):
        cuda_mh_moe._bf16_moe_chunk_tokens(4096, 12, 6, 1280, 256, 2)

    monkeypatch.setenv("MAGI2_MOE_MAX_INTERMEDIATE_MB", "abc")
    with pytest.raises(ValueError, match="non-negative integer"):
        cuda_mh_moe._bf16_moe_chunk_tokens(4096, 12, 6, 1280, 256, 2)


@pytest.mark.cpu
def test_unowned_dispatch_selects_split_even_when_packed_forward_is_wrapped(monkeypatch):
    cfg = Magi2MultiHeadMoEConfig(
        hidden_size=4,
        num_heads=1,
        num_experts=2,
        top_k=1,
        expert_intermediate_size=4,
        params_dtype=torch.bfloat16,
    )
    layer = Magi2MultiHeadMoE(cfg, ep_group=Magi2ParallelGroup(None, 1, 0))
    # Simulate stale caches from an earlier resident phase before unowned rebind.
    layer._bf16_packed_w13 = torch.empty((2, 8, 4), dtype=torch.bfloat16)
    layer._bf16_route_buffers = (torch.empty(1), torch.empty(1), torch.empty(1))

    x_heads = SimpleNamespace(
        device=SimpleNamespace(type="cuda"),
        dtype=torch.bfloat16,
        is_cuda=True,
        shape=(4096, 1, 4),
    )
    probabilities = torch.tensor([[[1.0]]])
    indices = torch.tensor([[[0]]])
    packed_mock = Mock(return_value="packed-output")
    split_mock = Mock(return_value="split-output")
    monkeypatch.setattr(layer, "_route", Mock(return_value=(probabilities, indices)))
    monkeypatch.setattr(cuda_mh_moe, "_bf16_fused_moe_forward", packed_mock)
    monkeypatch.setattr(cuda_mh_moe, "_bf16_fused_moe_split_forward", split_mock)
    monkeypatch.delenv("MAGI2_DETERMINISTIC", raising=False)

    out = layer._local_forward(x_heads)
    assert out == "split-output"
    split_mock.assert_called_once()
    packed_mock.assert_not_called()
    assert layer._bf16_packed_w13 is None
    assert layer._bf16_route_buffers is None


@pytest.mark.parametrize(
    "device_type",
    [pytest.param("cuda", marks=hardware_marks(res={"cuda": "L4"}, num_cards=1))],
)
@pytest.mark.parametrize(
    ("d_head", "d_expert"),
    [
        (64, 128),  # even K, even N
        (64, 96),  # even K, N tail
        (48, 96),  # K tail (not divisible by BLOCK_SIZE_K=32) + N tail
    ],
)
def test_split_gate_matches_packed_and_chunked_bit_exact(monkeypatch, device_type, d_head, d_expert):
    device = _gpu_device(device_type)
    cfg = Magi2MultiHeadMoEConfig(
        hidden_size=2 * d_head,
        num_heads=2,
        num_experts=8,
        top_k=2,
        expert_intermediate_size=d_expert,
        params_dtype=torch.bfloat16,
    )
    with torch.device("cpu"):
        base = Magi2MultiHeadMoE(cfg, ep_group=Magi2ParallelGroup(None, 1, 0))
        with torch.no_grad():
            for p in base.parameters():
                p.uniform_(-0.25, 0.25)

    owned = copy.deepcopy(base).to(device)
    owned.prepare_bf16_weights()
    unowned = copy.deepcopy(base).to(device)
    assert owned._get_owned_w13() is not None
    assert unowned._get_owned_w13() is None

    # 4100 tokens hits the BF16 grouped GEMM fast path (>= 4096).
    gen = torch.Generator().manual_seed(17)
    x = (torch.randn(4100, 2, d_head, generator=gen) * 0.5).to(device=device, dtype=torch.bfloat16)

    monkeypatch.setenv("MAGI2_MOE_MAX_INTERMEDIATE_MB", "0")
    with torch.inference_mode():
        expected = owned._local_forward(x)
        actual_split = unowned._local_forward(x)
    torch.testing.assert_close(actual_split, expected, rtol=0, atol=0)
    assert unowned._bf16_packed_w13 is None
    assert unowned._bf16_route_buffers is None

    # Exercise independent non-contiguous W_gate and W_up strides.
    strided = copy.deepcopy(base).to(device)
    strided.W_gate.data = strided.W_gate.data.transpose(1, 2).contiguous().transpose(1, 2)
    strided.W_up.data = torch.cat((strided.W_up.data, torch.zeros_like(strided.W_up.data)), dim=2)[:, :, :d_expert]
    assert not strided.W_gate.is_contiguous() and not strided.W_up.is_contiguous()
    with torch.inference_mode():
        actual_strided = strided._local_forward(x)
    torch.testing.assert_close(actual_strided, expected, rtol=0, atol=0)

    # Force multi-chunk execution with a 1 MiB cap and verify bit-exact parity.
    monkeypatch.setenv("MAGI2_MOE_MAX_INTERMEDIATE_MB", "1")
    with torch.inference_mode():
        actual_owned_chunked = owned._local_forward(x)
        actual_split_chunked = unowned._local_forward(x)
    torch.testing.assert_close(actual_owned_chunked, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual_split_chunked, expected, rtol=0, atol=0)
    assert unowned._bf16_packed_w13 is None
    assert unowned._bf16_route_buffers is None


@pytest.mark.parametrize(
    "device_type",
    [pytest.param("cuda", marks=hardware_marks(res={"cuda": "L4"}, num_cards=1))],
)
def test_owned_to_unowned_transition_clears_cached_buffers(monkeypatch, device_type):
    """A previously resident layer rebound to foreign storage must release derived caches."""
    device = _gpu_device(device_type)
    monkeypatch.delenv("MAGI2_DETERMINISTIC", raising=False)
    monkeypatch.setenv("MAGI2_MOE_MAX_INTERMEDIATE_MB", "0")
    cfg = Magi2MultiHeadMoEConfig(
        hidden_size=128,
        num_heads=2,
        num_experts=8,
        top_k=2,
        expert_intermediate_size=128,
        params_dtype=torch.bfloat16,
    )
    layer = Magi2MultiHeadMoE(cfg, ep_group=Magi2ParallelGroup(None, 1, 0)).to(device)
    with torch.no_grad():
        for p in layer.parameters():
            p.uniform_(-0.2, 0.2)
    layer.prepare_bf16_weights()
    x = torch.randn(4100, 2, 64, device=device, dtype=torch.bfloat16)
    with torch.inference_mode():
        ref = layer._local_forward(x)
    assert layer._bf16_route_buffers is not None

    # Simulate offload hook rebinding W_gate/W_up to separate contiguous storage.
    layer.W_gate.data = layer.W_gate.data.clone().contiguous()
    layer.W_up.data = layer.W_up.data.clone().contiguous()
    with torch.inference_mode():
        out = layer._local_forward(x)
    torch.testing.assert_close(out, ref, rtol=0, atol=0)
    assert layer._owned_w13 is None
    assert layer._bf16_packed_w13 is None
    assert layer._bf16_route_buffers is None


@pytest.mark.parametrize(
    "device_type",
    [pytest.param("cuda", marks=hardware_marks(res={"cuda": "L4"}, num_cards=1))],
)
def test_layerwise_offload_retains_zero_packed_w13_or_route_buffers(monkeypatch, device_type):
    """End-to-end LayerwiseOffloadHook regression: parity, zero attributes, zero VRAM leak."""
    device = _gpu_device(device_type)
    monkeypatch.delenv("MAGI2_DETERMINISTIC", raising=False)
    monkeypatch.setenv("MAGI2_MOE_MAX_INTERMEDIATE_MB", "4")

    cfg = Magi2MultiHeadMoEConfig(
        hidden_size=128,
        num_heads=2,
        num_experts=16,
        top_k=2,
        expert_intermediate_size=256,
        params_dtype=torch.bfloat16,
    )

    class _Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.moe = Magi2MultiHeadMoE(cfg, ep_group=Magi2ParallelGroup(None, 1, 0))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.moe._local_forward(x)

    with torch.device("cpu"):
        blocks = nn.ModuleList([_Block() for _ in range(4)])
        with torch.no_grad():
            for p in blocks.parameters():
                p.uniform_(-0.2, 0.2)
        resident_ref = copy.deepcopy(blocks)

    x_init = torch.randn(4100, 2, 64, device=device, dtype=torch.bfloat16)
    resident_ref = resident_ref.to(device)
    for b in resident_ref:
        b.moe.prepare_bf16_weights()
    with torch.inference_mode():
        ref_out = x_init
        for b in resident_ref:
            ref_out = b(ref_out)
    del resident_ref
    current_omni_platform.synchronize()

    copy_stream = current_omni_platform.Stream(device=device)
    hooks = _install_layerwise_hook_group(list(blocks), device, copy_stream, pin_memory=True)

    current_omni_platform.synchronize()
    baseline_bytes = torch.accelerator.memory_allocated()

    # Materialize block 0 as the initial resident layer, matching LayerwiseOffloadBackend.
    hooks[-1].prefetch_layer(non_blocking=False)
    current_omni_platform.synchronize()

    with torch.inference_mode():
        # Step 1: full pass at S=4100 (fused BF16 path) + exact numerical parity check
        x1 = x_init
        for block in blocks:
            x1 = block(x1)
        torch.testing.assert_close(x1, ref_out, rtol=0, atol=0)
        # Step 2: shape change S=4300 + simulated Cache-DiT skip on block 1 & 2
        x2 = torch.randn(4300, 2, 64, device=device, dtype=torch.bfloat16)
        x2 = blocks[0](x2)
        x2 = blocks[3](x2)
        del x1, x2

    current_omni_platform.synchronize()
    # Offload any remaining materialized block (e.g. prefetched block 0).
    for hook in hooks:
        if hook.is_materialized:
            hook.offload_layer()
    current_omni_platform.synchronize()
    post_offload_bytes = torch.accelerator.memory_allocated()

    assert post_offload_bytes == baseline_bytes
    for block in blocks:
        moe = block.moe
        assert moe._bf16_packed_w13 is None
        assert moe._bf16_route_buffers is None
        assert moe._owned_w13 is None
        assert all(p.numel() == 0 for p in moe.parameters())
