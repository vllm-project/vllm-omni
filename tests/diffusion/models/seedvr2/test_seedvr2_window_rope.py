# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

from math import prod

import pytest
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.models.seedvr2 import nadit

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]

_WINDOW = (3, 1, 1)


def _reference_sdpa(q, k, v, ctx, *, softmax_scale):
    offsets = ctx.joint_cu_seqlens.tolist()
    windows = []
    for start, end in zip(offsets[:-1], offsets[1:], strict=True):
        qi, ki, vi = (x[start:end].transpose(0, 1).unsqueeze(0) for x in (q, k, v))
        out = F.scaled_dot_product_attention(qi, ki, vi, scale=softmax_scale)
        windows.append(out.squeeze(0).transpose(0, 1))
    return torch.cat(windows)


def _reference_rope(attn, vq, vk, tq, tk, ctx):
    kwargs = dict(device=vq.device, dtype=torch.float32)
    text = attn.rope.text_freqs(ctx.text_len, **kwargs)
    start = 0
    queries, keys = [], []
    for shape in ctx.window_shapes.tolist():
        end = start + prod(shape)
        video = attn.rope.window_freqs(tuple(shape), ctx.text_len, **kwargs)
        q, k, text_q, text_k = attn.rope(vq[start:end], vk[start:end], video, tq, tk, text)
        queries.append(q)
        keys.append(k)
        start = end
    return torch.cat(queries), torch.cat(keys), text_q, text_k


@pytest.fixture
def model(monkeypatch):
    # The grouped path never calls the platform-specific Attention backend.
    class UnusedAttention(torch.nn.Module):
        attn_backend = None

        def __init__(self, **kwargs):
            super().__init__()

    monkeypatch.setattr(nadit, "Attention", UnusedAttention)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(73)
        return nadit.SeedVR2NaDiT(
            vid_in_channels=4,
            vid_out_channels=4,
            vid_dim=32,
            txt_in_dim=8,
            heads=2,
            head_dim=16,
            rope_dim=12,
            patch_size=(1, 1, 1),
            window=_WINDOW,
            num_layers=4,
            use_varlen_kernel=False,
        )


def _inputs(shape):
    rng = torch.Generator().manual_seed(17)
    return (
        torch.randn(prod(shape), 4, generator=rng),
        torch.randn(3, 8, generator=rng),
        torch.tensor([shape]),
        torch.tensor([[3]]),
        1,
    )


@pytest.mark.cpu
@torch.no_grad()
def test_forward_reuses_tables_without_geometry_readbacks(model, monkeypatch):
    inputs = _inputs((7, 2, 3))
    runtime = model.build_runtime((7, 2, 3), text_len=3)
    observed = []

    def forbid(*args, **kwargs):
        pytest.fail("tensor geometry readback inside window attention")

    def guard(fn):
        def wrapped(*args, **kwargs):
            with monkeypatch.context() as patch:
                for name in ("tolist", "item", "unique", "nonzero"):
                    patch.setattr(torch.Tensor, name, forbid)
                for name in ("equal", "unique", "nonzero"):
                    patch.setattr(torch, name, forbid)
                return fn(*args, **kwargs)

        return wrapped

    def record_tables(module, args):
        observed.append((args[2], args[5]))

    for block in model.blocks:
        block.attn.rope.register_forward_pre_hook(record_tables)

    with monkeypatch.context() as patch:
        rope = nadit.NaMMRotaryEmbedding3d
        patch.setattr(rope, "_window_tables", guard(rope._window_tables))
        patch.setattr(nadit.NaSwinAttention, "forward", guard(nadit.NaSwinAttention.forward))
        patch.setattr(nadit, "redistribute_window_rows", guard(nadit.redistribute_window_rows))
        actual = model(*inputs, runtime=runtime).vid_sample

    assert len(observed) == 4
    for i in range(2):
        ctx = runtime.context(runtime.layout_for_layer(i), torch.device("cpu"))
        assert len(set(ctx.window_shapes_cpu)) > 1
        assert ctx._rope_tables is None
        assert not ctx._sdpa_rows
        assert all(a is b for a, b in zip(observed[i], observed[i + 2], strict=True))
    assert observed[0][0] is not observed[1][0]

    monkeypatch.setattr(nadit.NaSwinAttention, "_apply_rope", _reference_rope)
    monkeypatch.setattr(nadit, "grouped_window_sdpa", _reference_sdpa)
    expected = model(*inputs, runtime=runtime).vid_sample
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def _packed_clip_parity(device, method):
    # NaDiT takes one clip per request. Its kernels accept a packed window stream.
    vid_shape = torch.tensor([[7, 2, 3], [8, 3, 1]])
    shapes = []
    for grid in vid_shape.tolist():
        layout = nadit.build_window_layout(tuple(grid), method, window=_WINDOW)
        shapes.extend(layout.window_shapes.tolist())
    window_shapes = torch.tensor(shapes)
    lengths = window_shapes.prod(1)
    offsets = F.pad(lengths.cumsum(0), (1, 0)).int()
    plan = nadit.RankWindowPlan(
        layout_key=layout.key,
        rank=0,
        window_ids=torch.arange(len(shapes)),
        global_token_ids=torch.arange(sum(map(prod, shapes))),
        video_cu_seqlens=offsets,
        window_shapes=window_shapes,
    )
    ctx = nadit.build_local_window_context(plan, text_len=3, global_windows=len(shapes), device=device)
    assert ctx.max_joint_len == int(ctx.joint_cu_seqlens.to(torch.int64).diff().max())
    rope = nadit.NaMMRotaryEmbedding3d(12).to(device)
    gen = torch.Generator().manual_seed(37)

    def inputs(rows):
        return torch.randn(rows, 2, 16, generator=gen).to(device)

    video, text = inputs(ctx.num_video_tokens), inputs(ctx.text_len)
    vf, tf = rope._window_tables(ctx.window_shapes_cpu, ctx.text_len, video.device, video.dtype)
    q, k, tq, tk = rope(video, -video, vf, text, -text, tf)
    v = inputs(ctx.joint_len)
    kwargs = dict(device=video.device, dtype=video.dtype)
    for value, source in ((q, video), (k, -video)):
        pieces = source.split(lengths.tolist())
        expected = [
            nadit.apply_rotary_emb(rope.window_freqs(tuple(shape), 3, **kwargs), piece.transpose(0, 1)).transpose(0, 1)
            for shape, piece in zip(shapes, pieces, strict=True)
        ]
        torch.testing.assert_close(value, torch.cat(expected), atol=0, rtol=0)

    args = (nadit.pack_joint_windows(q, tq, ctx), nadit.pack_joint_windows(k, tk, ctx), v, ctx)
    with sdpa_kernel(SDPBackend.MATH):
        actual = nadit.grouped_window_sdpa(*args, softmax_scale=0.25)
        expected = _reference_sdpa(*args, softmax_scale=0.25)
    if device == "cpu":
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    else:
        # Batched vs single-window cuBLAS GEMM in MATH SDPA may differ by ~1e-6 in FP32.
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.cpu
@pytest.mark.parametrize("method", nadit.DEFAULT_WINDOW_METHODS)
def test_packed_clips(method):
    _packed_clip_parity("cpu", method)


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_packed_clips_cuda():
    _packed_clip_parity("cuda", nadit.DEFAULT_WINDOW_METHODS[1])


@pytest.mark.cpu
def test_cache_keys_and_bounds():
    cache = nadit.WindowPlanCache(capacity=2)
    regular, shifted = nadit.DEFAULT_WINDOW_METHODS
    grid = (7, 2, 3)
    first = cache.layout(grid, regular, _WINDOW)
    assert cache.layout(grid, regular, _WINDOW) is first
    second = cache.layout(grid, shifted, _WINDOW)
    assert not torch.equal(first.window_shapes, second.window_shapes)
    third = cache.layout((8, 2, 3), regular, _WINDOW)
    assert third.key != first.key
    assert len(cache._layouts) == 2
    assert cache.layout(grid, regular, _WINDOW) is not first

    rope = nadit.NaMMRotaryEmbedding3d(12)
    kwargs = dict(device=torch.device("cpu"))
    full = rope._axis_angles(3, dtype=torch.float32, **kwargs)
    half = rope._axis_angles(3, dtype=torch.float16, **kwargs)
    torch.testing.assert_close(half, full.half(), atol=0, rtol=0)
    for length in range(1, 260):
        rope._axis_angles(length, dtype=torch.float32, **kwargs)
    assert len(rope._axis_cache) <= 256


@pytest.mark.cpu
@torch.enable_grad()
def test_reused_runtime_allows_fresh_backward(model):
    inputs = _inputs((7, 2, 3))
    runtime = model.build_runtime((7, 2, 3), text_len=3)
    freqs = [block.attn.rope.freqs.requires_grad_() for block in model.blocks]
    for _ in range(2):
        output = model(*inputs, runtime=runtime).vid_sample
        grads = torch.autograd.grad(output.square().mean(), freqs)
        assert all(torch.isfinite(grad).all() for grad in grads)
