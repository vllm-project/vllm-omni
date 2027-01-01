# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit and 0-ULP GPU bitwise parity tests for CausalHiFT fused Triton Snake."""

import pytest
import torch

from tests.helpers.mark import hardware_marks
from vllm_omni.model_executor.models.minicpmo_5_5.causal_hift_snake import (
    fused_snake_fp32_exact,
    patch_causal_hift_snakes,
)
from vllm_omni.platforms.interface import pause_gc_during_capture

pytestmark = [pytest.mark.core_model, *hardware_marks(res={"cuda": "L4"}, num_cards=1)]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("alpha_logscale", [False, True])
@torch.inference_mode()
def test_causal_hift_fused_snake_0ulp_bitwise_and_cudagraph(alpha_logscale: bool):
    try:
        from stepaudio2.causal_vocoder.activation import Snake
    except ImportError as exc:
        pytest.skip(f"stepaudio2.causal_vocoder unavailable: {exc}")

    torch.manual_seed(42)
    ref_mod = Snake(64, alpha_logscale=alpha_logscale).cuda().eval()
    ref_mod.alpha.copy_(torch.linspace(-2.5, 2.5, 64, device="cuda"))
    opt_mod = Snake(64, alpha_logscale=alpha_logscale).cuda().eval()
    opt_mod.alpha.copy_(ref_mod.alpha)

    assert patch_causal_hift_snakes(opt_mod) == 1
    # Idempotent second call.
    assert patch_causal_hift_snakes(opt_mod) == 0

    for shape in [(1, 64, 513), (4, 64, 4096), (2, 64, 16000)]:
        x = torch.randn(shape, device="cuda", dtype=torch.float32)
        expected = ref_mod(x)
        actual = opt_mod(x)
        assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))

    # Verify CUDA Graph replay preserves exact 0-ULP bitwise parity.
    x_static = torch.randn((2, 64, 2048), device="cuda", dtype=torch.float32)
    for _ in range(2):
        _ = opt_mod(x_static)
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    try:
        with pause_gc_during_capture(), torch.cuda.graph(graph):
            y_static = opt_mod(x_static)
        x_static.normal_()
        graph.replay()
        expected_g = ref_mod(x_static)
        assert torch.equal(y_static.view(torch.int32), expected_g.view(torch.int32))
    finally:
        torch.accelerator.synchronize()
        graph.reset()

    # In-place alpha mutation must invalidate cached alpha_eff/inv_alpha.
    opt_mod.alpha.neg_()
    ref_mod.alpha.neg_()
    x_mut = torch.randn((2, 64, 512), device="cuda", dtype=torch.float32)
    assert torch.equal(opt_mod(x_mut).view(torch.int32), ref_mod(x_mut).view(torch.int32))

    # Non-contiguous and non-FP32 tensors fall back cleanly to eager Snake.
    x_nc = torch.randn((2, 64, 128), device="cuda", dtype=torch.float32)[:, :, ::2]
    assert not x_nc.is_contiguous()
    assert torch.equal(opt_mod(x_nc).view(torch.int32), ref_mod(x_nc).view(torch.int32))
    assert fused_snake_fp32_exact(x_nc, opt_mod.alpha) is None


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.accelerator.device_count() < 2,
    reason="Two CUDA devices required",
)
@torch.inference_mode()
def test_causal_hift_fused_snake_uses_tensor_device_context():
    """A tensor on cuda:1 must launch correctly while cuda:0 is current."""
    try:
        from stepaudio2.causal_vocoder.activation import Snake
    except ImportError as exc:
        pytest.skip(f"stepaudio2.causal_vocoder unavailable: {exc}")

    with torch.accelerator.device_index(0):
        device = torch.device("cuda:1")
        ref_mod = Snake(8).to(device).eval()
        opt_mod = Snake(8).to(device).eval()
        opt_mod.alpha.copy_(ref_mod.alpha)
        assert patch_causal_hift_snakes(opt_mod) == 1
        x = torch.randn((2, 8, 257), device=device, dtype=torch.float32)
        expected = ref_mod(x)
        actual = opt_mod(x)
        assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
