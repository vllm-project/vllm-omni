# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for the fused Triton Snake / SnakeBeta kernels used by audio8_tts and ace_music_flash."""

from __future__ import annotations

import pytest
import torch

import vllm_omni.model_executor.models.common.snake_triton_kernel as snake_mod
from tests.helpers.cudnn import deterministic_cudnn
from tests.helpers.mark import hardware_test
from vllm_omni.model_executor.models.ace_music_flash.audio_decoder import (
    SnakeBeta1d,
    SnakeBeta2d,
    SpecDecoder,
    _FoldedSnake,
)
from vllm_omni.model_executor.models.audio8_tts.codec import ArkttsDecoder, ArkttsEncoder, ArkttsSnake1d
from vllm_omni.model_executor.models.common.snake_triton_kernel import (
    HAS_TRITON,
    can_use_triton_snake_channel,
    can_use_triton_snake_last_dim,
    fused_snake_channel,
    fused_snake_last_dim,
    snake_channel_eager,
    snake_last_dim_eager,
)

pytestmark = [pytest.mark.core_model]

requires_cuda_triton = pytest.mark.skipif(
    not (torch.cuda.is_available() and HAS_TRITON), reason="CUDA + Triton required"
)


def _assert_bit_exact(out: torch.Tensor, ref: torch.Tensor) -> None:
    assert out.shape == ref.shape
    assert out.dtype == ref.dtype
    assert torch.equal(out.isnan(), ref.isnan())
    valid = ~ref.isnan()
    int_t = torch.int16 if out.element_size() == 2 else torch.int32
    assert torch.equal(
        out.contiguous().view(int_t)[valid.contiguous()], ref.contiguous().view(int_t)[valid.contiguous()]
    )


@pytest.mark.cpu
def test_snake_cpu_and_autograd_fallback() -> None:
    x = torch.randn(2, 8, 32, requires_grad=True)
    alpha = (torch.rand(1, 8, 1) + 0.1).requires_grad_(True)
    beta = (torch.rand(8) + 0.1).requires_grad_(True)
    assert not can_use_triton_snake_channel(x, alpha, beta)
    out = fused_snake_channel(x, alpha, beta, logscale=True)
    ref = snake_channel_eager(x, alpha, beta, logscale=True)
    assert torch.equal(out, ref)
    out.sum().backward()
    assert x.grad is not None and alpha.grad is not None and beta.grad is not None

    x4 = torch.randn(2, 4, 8, 16, requires_grad=True)
    a4 = (torch.rand(16) + 0.1).requires_grad_(True)
    b4 = (torch.rand(16) + 0.1).requires_grad_(True)
    assert not can_use_triton_snake_last_dim(x4, a4, b4)
    out4 = fused_snake_last_dim(x4, a4, b4, logscale=True)
    ref4 = snake_last_dim_eager(x4, a4, b4, logscale=True)
    assert torch.equal(out4, ref4)
    out4.sum().backward()
    assert x4.grad is not None and a4.grad is not None and b4.grad is not None


@requires_cuda_triton
@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("mode", ["snake1d", "snake_beta_logscale", "folded_inverse_beta"])
def test_snake_channel_exhaustive_16bit_bitwise_exact(dtype: torch.dtype, mode: str) -> None:
    bits = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(dtype).cuda()
    finite = bits[torch.isfinite(bits)]
    x = finite.view(1, 1, -1).expand(1, 8, -1).contiguous()
    if mode == "snake1d":
        alpha = torch.tensor([0.0, 1e-4, 0.1, 0.5, 1.0, 2.3, 5.0, 12.5], device="cuda", dtype=dtype)
        ref = snake_channel_eager(x, alpha)
        out = fused_snake_channel(x, alpha)
    elif mode == "snake_beta_logscale":
        alpha = torch.tensor([-2.5, -1.0, -0.25, 0.0, 0.25, 0.7, 1.5, 3.0], device="cuda", dtype=dtype)
        beta = torch.tensor([-3.0, -0.5, 0.0, 0.1, 0.5, 1.2, 2.0, -1.5], device="cuda", dtype=dtype)
        ref = snake_channel_eager(x, alpha, beta, logscale=True)
        out = fused_snake_channel(x, alpha, beta, logscale=True)
    else:
        alpha = torch.tensor([0.05, 0.2, 0.5, 1.0, 1.8, 3.0, 6.0, 10.0], device="cuda", dtype=dtype)
        inv_beta = torch.tensor([0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 0.05], device="cuda", dtype=dtype)
        ref = snake_channel_eager(x, alpha, inv_beta, is_inverse_beta=True)
        out = fused_snake_channel(x, alpha, inv_beta, is_inverse_beta=True)
    _assert_bit_exact(out, ref)


@requires_cuda_triton
@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("channels_last", [False, True])
@pytest.mark.parametrize("is_inverse_beta", [False, True])
def test_snake_last_dim_nchw_and_channels_last_bitwise_exact(
    dtype: torch.dtype, channels_last: bool, is_inverse_beta: bool
) -> None:
    torch.manual_seed(0)
    x = torch.randn(2, 32, 17, 64, device="cuda", dtype=dtype)
    if channels_last:
        x = x.to(memory_format=torch.channels_last)
        assert x.is_contiguous(memory_format=torch.channels_last)
    alpha = torch.randn(64, device="cuda", dtype=dtype) * 0.5
    beta = torch.randn(64, device="cuda", dtype=dtype) * 0.5
    if is_inverse_beta:
        alpha = torch.exp(alpha)
        beta = (torch.exp(beta) + 1e-9).reciprocal()
    ref = snake_last_dim_eager(x, alpha, beta, logscale=not is_inverse_beta, is_inverse_beta=is_inverse_beta)
    out = fused_snake_last_dim(x, alpha, beta, logscale=not is_inverse_beta, is_inverse_beta=is_inverse_beta)
    _assert_bit_exact(out, ref)
    if channels_last:
        assert out.is_contiguous(memory_format=torch.channels_last)


@requires_cuda_triton
@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_snake_cuda_autograd_and_non_current_device() -> None:
    x = torch.randn(2, 8, 64, device="cuda", requires_grad=True)
    alpha = torch.randn(8, device="cuda", requires_grad=True)
    beta = torch.randn(8, device="cuda", requires_grad=True)
    assert not can_use_triton_snake_channel(x, alpha, beta)
    out = fused_snake_channel(x, alpha, beta, logscale=True)
    out.sum().backward()
    assert x.grad is not None and alpha.grad is not None and beta.grad is not None

    if torch.accelerator.device_count() >= 2:
        torch.accelerator.set_device_index(0)
        x1 = torch.randn(2, 16, 128, device="cuda:1", dtype=torch.bfloat16)
        a1 = torch.randn(16, device="cuda:1", dtype=torch.bfloat16)
        b1 = torch.randn(16, device="cuda:1", dtype=torch.bfloat16)
        y1 = fused_snake_channel(x1, a1, b1, logscale=True)
        assert y1.device == x1.device
        assert torch.equal(y1, snake_channel_eager(x1, a1, b1, logscale=True))

        x4 = torch.randn(2, 16, 8, 32, device="cuda:1", dtype=torch.float16).to(memory_format=torch.channels_last)
        a4 = torch.randn(32, device="cuda:1", dtype=torch.float16)
        b4 = torch.randn(32, device="cuda:1", dtype=torch.float16)
        y4 = fused_snake_last_dim(x4, a4, b4, logscale=True)
        assert y4.device == x4.device
        assert y4.is_contiguous(memory_format=torch.channels_last)
        assert torch.equal(y4, snake_last_dim_eager(x4, a4, b4, logscale=True))


@requires_cuda_triton
@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_snake_cuda_graph_opcheck_and_compile_fullgraph() -> None:
    torch.manual_seed(7)
    x = torch.randn(2, 32, 256, device="cuda", dtype=torch.bfloat16)
    alpha = torch.randn(32, device="cuda", dtype=torch.bfloat16)
    beta = torch.randn(32, device="cuda", dtype=torch.bfloat16)
    torch.library.opcheck(snake_mod._snake_channel_op, (x, alpha, None, False, False, 1e-9))
    torch.library.opcheck(snake_mod._snake_channel_op, (x, alpha, beta, True, False, 1e-9))
    torch.library.opcheck(snake_mod._snake_channel_op, (x, alpha.abs() + 0.1, beta.abs() + 0.1, False, True, 1e-9))

    x4 = torch.randn(2, 16, 8, 32, device="cuda", dtype=torch.float16).to(memory_format=torch.channels_last)
    a4 = torch.randn(32, device="cuda", dtype=torch.float16)
    b4 = torch.randn(32, device="cuda", dtype=torch.float16)
    torch.library.opcheck(snake_mod._snake_last_dim_op, (x4, a4, b4, True, False, 1e-9))

    # torch.compile fullgraph
    c_ch = torch.compile(
        lambda t, a, b: fused_snake_channel(t, a, b, logscale=True), backend="aot_eager", dynamic=True, fullgraph=True
    )
    assert torch.equal(c_ch(x, alpha, beta), snake_channel_eager(x, alpha, beta, logscale=True))
    c_ld = torch.compile(
        lambda t, a, b: fused_snake_last_dim(t, a, b, logscale=True), backend="aot_eager", dynamic=True, fullgraph=True
    )
    assert torch.equal(c_ld(x4, a4, b4), snake_last_dim_eager(x4, a4, b4, logscale=True))

    # CUDA Graph capture + replay (both channel & channels_last 2D)
    _ = fused_snake_channel(x, alpha, beta, logscale=True)
    _ = fused_snake_last_dim(x4, a4, b4, logscale=True)
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y_ch = fused_snake_channel(x, alpha, beta, logscale=True)
        y_ld = fused_snake_last_dim(x4, a4, b4, logscale=True)
    x_new = torch.randn_like(x)
    x4_new = torch.randn_like(x4)
    x.copy_(x_new)
    x4.copy_(x4_new)
    graph.replay()
    assert torch.equal(y_ch, snake_channel_eager(x_new, alpha, beta, logscale=True))
    assert torch.equal(y_ld, snake_last_dim_eager(x4_new, a4, b4, logscale=True))


@requires_cuda_triton
@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_audio8_tts_codec_e2e_bitwise_exact(monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype) -> None:
    torch.manual_seed(11)
    for model, inp in [
        (ArkttsSnake1d(64), torch.randn(2, 64, 2048, device="cuda", dtype=dtype)),
        (ArkttsDecoder(), torch.randn(1, 1024, 16, device="cuda", dtype=dtype)),
        (ArkttsEncoder(), torch.randn(1, 1, 2048, device="cuda", dtype=dtype)),
    ]:
        model = model.to(device="cuda", dtype=dtype).eval()
        with torch.inference_mode():
            out_fused = model(inp)
            with monkeypatch.context() as mp:
                mp.setattr(snake_mod, "can_use_triton_snake_channel", lambda *args, **kwargs: False)
                out_eager = model(inp)
        assert torch.equal(out_fused, out_eager), f"E2E mismatch in {type(model).__name__} ({dtype})"


@requires_cuda_triton
@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("channels_last", [False, True])
@pytest.mark.parametrize("folded", [False, True])
def test_ace_music_flash_spec_decoder_e2e_bitwise_exact(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype, channels_last: bool, folded: bool
) -> None:
    torch.manual_seed(22)
    model = SpecDecoder(C0=16, D=32, n_fft=4096, channels_last=channels_last)
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, (SnakeBeta1d, SnakeBeta2d)):
                m.alpha.uniform_(-0.4, 0.4)
                m.beta.uniform_(-0.4, 0.4)
    if folded:
        for name, mod in list(model.named_modules()):
            if isinstance(mod, (SnakeBeta1d, SnakeBeta2d)):
                fs = _FoldedSnake(mod)
                with torch.no_grad():
                    fs.alpha.copy_(torch.exp(mod.alpha))
                    fs.inverse_beta.copy_((torch.exp(mod.beta) + 1e-9).reciprocal())
                model.set_submodule(name, fs)
    model = model.to(device="cuda", dtype=dtype).eval()
    if channels_last:
        for mod in model.modules():
            if isinstance(mod, (torch.nn.Conv2d, torch.nn.ConvTranspose2d)):
                mod.to(memory_format=torch.channels_last)
    emb = torch.randn(1, 32, 8, device="cuda", dtype=dtype)
    with deterministic_cudnn(), torch.inference_mode():
        left_f, right_f = model(emb)
        with monkeypatch.context() as mp:
            mp.setattr(snake_mod, "can_use_triton_snake_channel", lambda *args, **kwargs: False)
            mp.setattr(snake_mod, "can_use_triton_snake_last_dim", lambda *args, **kwargs: False)
            left_e, right_e = model(emb)
    assert torch.equal(left_f, left_e), f"Left mismatch (dtype={dtype}, cl={channels_last}, folded={folded})"
    assert torch.equal(right_f, right_e), f"Right mismatch (dtype={dtype}, cl={channels_last}, folded={folded})"
