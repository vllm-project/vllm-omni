# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""What the MiniCPM-o CUDA HiFT fast path must not change.

The CPU cases pin the pieces a rewrite could silently alter: float16 must not
overflow a small ``alpha`` reciprocal, anything but a real non-causal folded
float32 CUDA generator stays on the baseline path, the height-1 conv2d weight is
channels-last and keeps its layout, and the float16 stack decodes the same
waveform. The CUDA cases run the real Triton kernel and fail -- instead of
passing quietly -- if the launch fell back to eager.
"""

import pytest
import torch
from vllm.triton_utils import HAS_TRITON

from tests.helpers.mark import hardware_test
from vllm_omni.model_executor.models.common.snake_activation import Snake
from vllm_omni.model_executor.models.cosyvoice3.code2wav_core.hifigan import (
    CausalHiFTGenerator,
    HiFTGenerator,
    ResBlock,
)
from vllm_omni.model_executor.models.minicpmo_4_5.code2wav import hift_cuda

pytestmark = pytest.mark.core_model

_MEL = 8
_SAMPLES = 8 * 8 * 4  # 8x8 upsample at hop 4: one mel frame is 256 samples
_STACK = dict(
    in_channels=_MEL,
    base_channels=16,
    nb_harmonics=2,
    sampling_rate=24000,
    upsample_rates=[8, 8],
    upsample_kernel_sizes=[16, 16],
    istft_params={"n_fft": 16, "hop_len": 4},
    resblock_kernel_sizes=[3, 7],
    resblock_dilation_sizes=[[1, 3], [1, 3]],
    source_resblock_kernel_sizes=[7, 11],
    source_resblock_dilation_sizes=[[1, 3], [1, 3]],
)


def _dense(x: torch.Tensor) -> torch.Tensor:
    return x.transpose(1, 2).contiguous().transpose(1, 2)


class _Launches:
    """Stand-in for a compiled Triton kernel that records each grid it is given."""

    def __init__(self, kernel):
        self.kernel = kernel
        self.grids = []

    def __getitem__(self, grid):
        self.grids.append(grid)
        return self.kernel[grid]


@pytest.mark.cpu
def test_small_alpha_does_not_overflow_float16():
    """``1/alpha`` overflows float16 for the alphas a HiFi-GAN voice carries."""
    snake = Snake(8, alpha_logscale=False).eval()
    snake.alpha.data = torch.full((8,), 1e-5)
    fast = hift_cuda._Snake(snake)
    assert fast.exp_alpha.dtype == fast.inv_alpha.dtype == torch.float32
    assert torch.isfinite(fast.inv_alpha).all()
    assert not torch.isfinite(1.0 / (snake.alpha.half() + 1e-9)).all()
    with torch.no_grad():
        out = fast(torch.full((1, 8, 4), 0.5, dtype=torch.float16))
    assert out.dtype == torch.float16 and torch.isfinite(out).all()


@pytest.mark.cpu
def test_only_a_folded_inference_generator_switches_path():
    """Everything else keeps the baseline modules, methods and dtypes."""
    baseline = (HiFTGenerator.forward, HiFTGenerator.decode, HiFTGenerator._decode_pre_istft, ResBlock.forward)
    generator = HiFTGenerator(**_STACK).eval()
    first = generator.resblocks[0].convs1[0]
    assert hift_cuda.enable(generator) is False  # CPU: declined
    assert hift_cuda.enable(HiFTGenerator(**_STACK).train()) is False
    assert hift_cuda.enable(CausalHiFTGenerator(**_STACK).eval()) is False
    # The declined generator keeps its own layers, still weight-normalized.
    assert generator.resblocks[0].convs1[0] is first
    assert generator.resblocks[0].activations1[0].alpha.dtype == torch.float32
    # No method rewritten, no hook installed, no shared module mutated.
    assert (HiFTGenerator.forward, HiFTGenerator.decode, HiFTGenerator._decode_pre_istft, ResBlock.forward) == baseline
    assert not generator._forward_pre_hooks and not generator._forward_hooks


@pytest.mark.cpu
def test_conv_layout_is_channels_last_and_keeps_the_residual_layout():
    torch.manual_seed(0)
    conv = torch.nn.Conv1d(8, 6, 3, padding=1)
    fast = hift_cuda._Conv(conv)
    assert fast.weight.shape == (6, 8, 1, 3) and fast.weight.dtype == torch.float16
    assert fast.weight.is_contiguous(memory_format=torch.channels_last)
    x = torch.randn(2, 8, 20)
    with torch.no_grad():
        expected = torch.nn.functional.conv1d(x, conv.weight, conv.bias, padding=1)
        actual = fast(_dense(x))
        assert torch.equal(actual, fast(x))  # a non-contiguous input is accepted
        tail = hift_cuda._Conv(conv, out_dtype=torch.float32)(_dense(x))
    assert hift_cuda._channel_inner(actual)
    assert torch.allclose(actual.float(), expected.half().float(), atol=2e-2, rtol=1e-2)
    # conv_post hands row-major checkpoint dtype back to exp/sin and the ISTFT.
    assert tail.dtype == torch.float32 and tail.is_contiguous()


@pytest.mark.cpu
def test_float16_stack_decodes_the_same_waveform():
    torch.manual_seed(0)
    generator = HiFTGenerator(**_STACK).eval()
    generator.remove_weight_norm()
    x, s = torch.randn(1, _MEL, 20), torch.randn(1, 1, 20 * _SAMPLES)
    with torch.no_grad():
        expected = generator.decode(x, s)
        hift_cuda._apply(generator)
        actual = generator.decode(x, s)
        sliced = torch.randn(1, _MEL, 40)[:, :, ::2]
        assert not sliced.is_contiguous()
        assert torch.isfinite(generator.decode(sliced, s)).all()
    assert generator.conv_pre.weight.dtype == generator.conv_post.weight.dtype == torch.float16
    assert generator.resblocks[0].activations1[0].alpha.dtype == torch.float32
    assert generator.m_source.l_linear.weight.dtype == torch.float32
    assert actual.dtype == expected.dtype == torch.float32
    assert actual.is_contiguous() and torch.isfinite(actual).all()
    assert torch.allclose(actual, expected, atol=5e-3, rtol=1e-2)


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None, reason="the Triton Snake kernel needs NVIDIA CUDA"
)
def test_triton_kernel_matches_eager_on_a_channel_inner_buffer(monkeypatch):
    if not HAS_TRITON:
        pytest.skip("Triton is unavailable")
    kernel = hift_cuda._KERNEL
    # A GPU host with Triton whose kernel does not build is a failure, not a skip.
    assert kernel is not None, "Triton is importable but the Snake kernel did not build"
    # The proxy records every dispatch, so a launch that fell back to eager
    # leaves ``grids`` empty instead of passing quietly.
    launches = _Launches(kernel)
    monkeypatch.setattr(hift_cuda, "_KERNEL", launches)
    snake = Snake(64, alpha_logscale=False).eval()
    snake.alpha.data = torch.linspace(0.05, 2.0, 64)
    fast = hift_cuda._Snake(snake).cuda()
    dense = _dense(torch.randn(2, 64, 96, device="cuda"))
    with torch.no_grad():
        expected = fast.inv_alpha.view(1, -1, 1) * torch.sin(dense.float() * fast.exp_alpha.view(1, -1, 1)).pow(2)
        expected = dense + expected.to(dense.dtype)
        actual = fast(dense)
    assert hift_cuda._KERNEL is launches, "the kernel errored and silently fell back to eager"
    # 192 rows in 64-row tiles is 3 programs, and the grid must be a tuple.
    assert launches.grids == [(3,)]
    assert hift_cuda._channel_inner(actual) and actual.stride() == dense.stride()
    assert actual.dtype == dense.dtype
    assert torch.allclose(actual.float(), expected.float(), atol=2e-3, rtol=2e-3)
    # A latched-off kernel falls back to eager instead of failing.
    monkeypatch.setattr(hift_cuda, "_KERNEL", None)
    assert torch.allclose(fast(dense).float(), expected.float(), atol=2e-3, rtol=2e-3)


def _cuda_generator() -> HiFTGenerator:
    torch.manual_seed(0)
    generator = HiFTGenerator(**_STACK)
    generator.remove_weight_norm()
    return generator.cuda().eval()


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None, reason="the float16 conv stack needs NVIDIA CUDA"
)
def test_real_generator_switches_and_repeats_the_same_waveform():
    """A real generator on CUDA takes the fast path once, stays finite and repeats."""
    generator = _cuda_generator()
    generator.enable_parallel_cuda_resblocks(torch.device("cuda"))
    x, s = torch.randn(1, _MEL, 20, device="cuda"), torch.randn(1, 1, 20 * _SAMPLES, device="cuda")
    with torch.no_grad():
        expected = generator.decode(x, s)
    assert hift_cuda.enable(generator) is True
    assert hift_cuda.enable(generator) is False  # already switched; never re-applied
    assert not generator.training and not any(p.requires_grad for p in generator.parameters())
    assert generator.conv_pre.weight.dtype == torch.float16
    assert generator.conv_pre.weight.is_contiguous(memory_format=torch.channels_last)
    with torch.no_grad():
        actual = generator.decode(x, s)
        again = generator.decode(x, s)
    assert actual.dtype == torch.float32 and actual.is_contiguous()
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(again, actual, rtol=0, atol=0)  # a repeated call is bit-stable
    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None, reason="the float16 conv stack needs NVIDIA CUDA"
)
def test_a_disabled_generator_on_cuda_keeps_its_layers():
    """Training mode, an unfused checkpoint and a subclass all decline on CUDA."""
    baseline = (HiFTGenerator.forward, HiFTGenerator.decode, HiFTGenerator._decode_pre_istft, ResBlock.forward)
    generator = _cuda_generator()
    first = generator.resblocks[0].convs1[0]
    assert hift_cuda.enable(generator.train()) is False
    assert hift_cuda.enable(CausalHiFTGenerator(**_STACK).cuda().eval()) is False
    weight_normed = HiFTGenerator(**_STACK).cuda().eval()  # weight norm not folded yet
    assert hift_cuda.enable(weight_normed) is False
    assert generator.resblocks[0].convs1[0] is first and not getattr(weight_normed, "_hift_cuda", False)
    assert generator.conv_pre.weight.dtype == torch.float32
    assert (HiFTGenerator.forward, HiFTGenerator.decode, HiFTGenerator._decode_pre_istft, ResBlock.forward) == baseline
    assert not generator._forward_pre_hooks and not generator._forward_hooks
