# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""GPU parity and safety tests for strict IEEE-754 FP32 Triton CausalHiFT convolutions."""

import pytest
import torch

from tests.helpers.mark import hardware_marks
from vllm_omni.model_executor.models.minicpmo_5_5.causal_hift_conv import (
    fused_causal_conv1d_ieee,
    patch_causal_hift_convs,
)
from vllm_omni.platforms.interface import pause_gc_during_capture

pytestmark = [pytest.mark.core_model, *hardware_marks(res={"cuda": "L4"}, num_cards=1)]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_causal_hift_conv_resblock_upsample_parity_cudagraph_and_mutation():
    import torch.nn.utils.parametrize as parametrize

    try:
        from stepaudio2.causal_vocoder.convolution import CausalConv1d, CausalConv1dUpsample
        from stepaudio2.causal_vocoder.generator import ResBlock
    except ImportError as exc:
        pytest.skip(f"stepaudio2.causal_vocoder unavailable: {exc}")

    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        torch.manual_seed(7)
        ref_rb = ResBlock(64, kernel_size=7, dilations=(1, 3, 5), causal=True).cuda().eval()
        opt_rb = ResBlock(64, kernel_size=7, dilations=(1, 3, 5), causal=True).cuda().eval()
        opt_rb.load_state_dict(ref_rb.state_dict())
        for mod in (*ref_rb.modules(), *opt_rb.modules()):
            if parametrize.is_parametrized(mod, "weight"):
                parametrize.remove_parametrizations(mod, "weight", leave_parametrized=True)

        assert patch_causal_hift_convs(opt_rb) == 6
        assert patch_causal_hift_convs(opt_rb) == 0

        with torch.inference_mode():
            for shape in [(1, 64, 131), (4, 64, 1024)]:
                x = torch.randn(shape, device="cuda", dtype=torch.float32) * 0.25
                torch.testing.assert_close(opt_rb(x), ref_rb(x), rtol=1e-4, atol=1e-4)

            # CUDA Graph capture/replay parity.
            x_static = torch.randn((2, 64, 512), device="cuda", dtype=torch.float32) * 0.25
            for _ in range(2):
                _ = opt_rb(x_static)
            torch.accelerator.synchronize()
            graph = torch.cuda.CUDAGraph()
            try:
                with pause_gc_during_capture(), torch.cuda.graph(graph):
                    y_static = opt_rb(x_static)
                x_static.normal_(std=0.25)
                graph.replay()
                torch.testing.assert_close(y_static, ref_rb(x_static), rtol=1e-4, atol=1e-4)
            finally:
                torch.accelerator.synchronize()
                graph.reset()

        # In-place weight mutation must invalidate packed (K, C_out, C_in) cache.
        with torch.no_grad():
            opt_rb.convs1[0].weight.neg_()
            ref_rb.convs1[0].weight.neg_()
        with torch.inference_mode():
            x_mut = torch.randn((2, 64, 256), device="cuda", dtype=torch.float32) * 0.25
            torch.testing.assert_close(opt_rb(x_mut), ref_rb(x_mut), rtol=1e-4, atol=1e-4)

        # CausalConv1dUpsample parity (both empty cache fast path and non-empty cache fallback).
        ref_up = CausalConv1dUpsample(128, 64, kernel_size=7, stride=3).cuda().eval()
        opt_up = CausalConv1dUpsample(128, 64, kernel_size=7, stride=3).cuda().eval()
        opt_up.load_state_dict(ref_up.state_dict())
        assert patch_causal_hift_convs(opt_up) == 1
        with torch.inference_mode():
            xu = torch.randn((2, 128, 64), device="cuda", dtype=torch.float32) * 0.25
            torch.testing.assert_close(opt_up(xu), ref_up(xu), rtol=1e-4, atol=1e-4)
            cache = torch.randn((2, 128, 6), device="cuda", dtype=torch.float32) * 0.25
            torch.testing.assert_close(opt_up(xu, cache), ref_up(xu, cache), rtol=1e-4, atol=1e-4)

        # Parametrized (weight_norm) ResBlock must be skipped safely until weight_norm is removed.
        wn_rb = ResBlock(64, kernel_size=7, dilations=(1, 3, 5), causal=True).cuda().eval()
        assert patch_causal_hift_convs(wn_rb) == 0

        # Standalone left CausalConv1d non-contiguous fallback.
        ref_c = CausalConv1d(64, 64, kernel_size=3, dilation=1, causal_type="left").cuda().eval()
        opt_c = CausalConv1d(64, 64, kernel_size=3, dilation=1, causal_type="left").cuda().eval()
        opt_c.load_state_dict(ref_c.state_dict())
        assert patch_causal_hift_convs(opt_c) == 1
        with torch.inference_mode():
            x_nc = torch.randn((2, 64, 128), device="cuda", dtype=torch.float32)[:, :, ::2]
            assert not x_nc.is_contiguous()
            assert fused_causal_conv1d_ieee(x_nc, opt_c.weight.permute(2, 0, 1).contiguous(), opt_c.bias) is None
            torch.testing.assert_close(opt_c(x_nc), ref_c(x_nc), rtol=1e-4, atol=1e-4)
    finally:
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.accelerator.device_count() < 2,
    reason="Two CUDA devices required",
)
def test_causal_hift_conv_uses_tensor_device_context():
    """A tensor on cuda:1 must launch correctly while cuda:0 is current."""
    try:
        from stepaudio2.causal_vocoder.convolution import CausalConv1d
    except ImportError as exc:
        pytest.skip(f"stepaudio2.causal_vocoder unavailable: {exc}")

    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        with torch.accelerator.device_index(0):
            device = torch.device("cuda:1")
            ref_c = CausalConv1d(64, 64, kernel_size=3, dilation=1, causal_type="left").to(device).eval()
            opt_c = CausalConv1d(64, 64, kernel_size=3, dilation=1, causal_type="left").to(device).eval()
            opt_c.load_state_dict(ref_c.state_dict())
            assert patch_causal_hift_convs(opt_c) == 1
            with torch.inference_mode():
                x = torch.randn((2, 64, 129), device=device, dtype=torch.float32) * 0.25
                torch.testing.assert_close(opt_c(x), ref_c(x), rtol=1e-4, atol=1e-4)
    finally:
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
