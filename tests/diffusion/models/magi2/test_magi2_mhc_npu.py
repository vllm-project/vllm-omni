# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Checkpoint-free tests for MAGI-2 mHC on Ascend 950."""

from unittest.mock import ANY, MagicMock, patch

import pytest
import torch

from tests.helpers.mark import hardware_marks

pytestmark = [pytest.mark.diffusion, pytest.mark.core_model, *hardware_marks(res={"npu": "A5"}, num_cards=1)]


@pytest.fixture(autouse=True)
def _setup(monkeypatch):
    pytest.importorskip("torch_npu")
    from vllm_omni.platforms.npu import is_a5

    if not torch.npu.is_available() or not is_a5():
        pytest.skip("Requires Ascend 950")
    monkeypatch.setenv("MAGI2_DETERMINISTIC", "0")
    monkeypatch.setenv("MAGI2_MHC_FUSION", "0")
    torch.manual_seed(42)


@pytest.mark.parametrize("modalities", [1, 3])
@torch.inference_mode()
def test_mhc_default_dispatch_and_parity(monkeypatch, modalities):
    from vllm_omni.diffusion.models.magi2 import modeling as model
    from vllm_omni.diffusion.models.magi2.layers.npu import mhc_kernels

    rows = 512
    layer = model.Magi2HyperConnection(model.Magi2Config(), modalities).npu()
    layer.proj.weight.normal_(0, 0.006)
    layer.bias.normal_()
    s = torch.randn(rows, 4, 6144, device="npu").bfloat16()
    out = torch.randn(rows, 6144, device="npu").bfloat16()
    ctx = model.ForwardContext(torch.arange(rows) % modalities, rows, [rows])
    assert not model._use_npu_mhc_kernels(s)
    ref = layer.pre(s, ctx)
    expected = layer.post(s, out, ref[0], ref[1])

    hits = []

    def checked(fn):
        def run(*args):
            hits.append(fn.__name__)
            result = fn(*args)
            assert result is not None, f"unexpected fallback in {fn.__name__}"
            return result

        return run

    for name in ("mhc_pre", "mhc_sinkhorn", "mhc_pre_mix", "mhc_post_mix"):
        monkeypatch.setattr(mhc_kernels, name, checked(getattr(mhc_kernels, name)))
    monkeypatch.delenv("MAGI2_MHC_FUSION")
    actual = layer.pre(s, ctx)
    result = layer.post(s, out, actual[0], actual[1])
    if modalities == 1:
        assert hits == ["mhc_pre", "mhc_sinkhorn", "mhc_pre_mix", "mhc_post_mix"]
    else:
        assert hits == ["mhc_sinkhorn", "mhc_pre_mix", "mhc_post_mix"]
    for value, target in zip((*actual, result), (*ref, expected), strict=True):
        assert value.dtype == target.dtype == torch.bfloat16 and value.shape == target.shape
        assert torch.isfinite(value).all()
        # Operator smoke test. Checkpoint quality needs separate end-to-end validation.
        assert (value.float() - target.float()).norm() / target.float().norm().clamp_min(1e-8) < 0.02


@pytest.mark.parametrize("modalities", [1, 3])
@pytest.mark.parametrize(
    ("eps", "iterations", "fused_sinkhorn"),
    [(1e-6, 20, True), (1e-12, 0, False), (1e-12, 1, True), (1e-12, 100, True), (1e-12, 101, False)],
)
@torch.inference_mode()
def test_mhc_sinkhorn_dispatch(monkeypatch, modalities, eps, iterations, fused_sinkhorn):
    import torch_npu

    from vllm_omni.diffusion.models.magi2 import modeling as model
    from vllm_omni.diffusion.models.magi2.layers.npu import mhc_kernels

    rows = 32
    config = model.Magi2Config(sinkhorn_epsilon=eps, sinkhorn_iterations=iterations)
    layer = model.Magi2HyperConnection(config, modalities).npu()
    # Use bias-only logits to isolate Sinkhorn from projection rounding.
    layer.proj.weight.zero_()
    layer.bias.normal_()
    s = torch.randn(rows, 4, 6144, device="npu", dtype=torch.bfloat16)
    ctx = model.ForwardContext(torch.arange(rows) % modalities, rows, [rows])
    _, expected, _ = layer.pre(s, ctx)

    monkeypatch.setenv("MAGI2_MHC_FUSION", "1")
    with (
        patch.object(mhc_kernels, "mhc_pre", wraps=mhc_kernels.mhc_pre) as pre,
        patch.object(mhc_kernels, "mhc_pre_mix", wraps=mhc_kernels.mhc_pre_mix) as mix,
        patch.object(torch_npu, "npu_mhc_sinkhorn", wraps=torch_npu.npu_mhc_sinkhorn) as sinkhorn,
    ):
        _, actual, _ = layer.pre(s, ctx)
    assert pre.call_count == int(modalities == 1)
    assert mix.call_count == 1
    if fused_sinkhorn:
        sinkhorn.assert_called_once_with(ANY, eps=eps, num_iters=iterations, out_flag=0)
        torch.testing.assert_close(actual, expected)
    else:
        sinkhorn.assert_not_called()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@torch.inference_mode()
def test_mhc_post_dispatch_and_fallback(monkeypatch):
    import torch_npu

    from vllm_omni.diffusion.models.magi2 import modeling as model
    from vllm_omni.diffusion.models.magi2.layers.npu import mhc_kernels

    post = model.Magi2HyperConnection.post
    s = torch.randn(8, 4, 6144, device="npu", dtype=torch.bfloat16)
    out = torch.randn_like(s[:, 0])
    gate = s.new_ones(8, 4)
    matrix = s.new_zeros(8, 4, 4)
    expected = post(s, out, gate, matrix)
    monkeypatch.setenv("MAGI2_MHC_FUSION", "1")
    with patch.object(mhc_kernels, "mhc_post_mix") as kernel:
        torch.testing.assert_close(post(s, out.float(), gate, matrix), expected, rtol=0, atol=0)
        kernel.assert_not_called()
    with (
        patch.object(torch_npu, "npu_mhc_post", side_effect=NotImplementedError("Post failed")),
        pytest.raises(NotImplementedError, match="Post failed"),
    ):
        post(s, out, gate, matrix)


@torch.inference_mode()
def test_mhc_read_gate_rounding():
    from vllm_omni.diffusion.models.magi2.layers.npu import mhc_kernels

    # The two gates differ in FP32 but round to the same BF16 value.
    s = torch.zeros(512, 4, 6144, dtype=torch.bfloat16, device="npu")
    s[:, 0] = 1
    s[:, 1] = -1
    weight = torch.zeros(24, 24576, device="npu", dtype=torch.float32)
    bias = weight.new_zeros(24)
    bias[0] = 0.004
    read, _, _ = mhc_kernels.mhc_pre(s, weight, bias)
    assert read.dtype == torch.bfloat16
    assert not mhc_kernels.mhc_pre_mix(s, read).count_nonzero()


@torch.inference_mode()
def test_mhc_layout_and_fallback(monkeypatch):
    import torch_npu

    from vllm_omni.diffusion.models.magi2 import modeling as model
    from vllm_omni.diffusion.models.magi2.layers.npu import mhc_kernels

    s = torch.zeros(512, 4, 6144, device="npu", dtype=torch.bfloat16)
    monkeypatch.setenv("MAGI2_MHC_FUSION", "1")
    assert mhc_kernels.mhc_kernels_supported(s)
    assert model._use_npu_mhc_kernels(s)
    assert not model._use_npu_mhc_kernels(s[:0])
    assert not model._use_npu_mhc_kernels(s[:, :, :3072])
    assert not model._use_npu_mhc_kernels(s.float())
    assert not model._use_npu_mhc_kernels(s[::2])
    with patch.object(torch_npu, "get_npu_format", return_value=29):
        assert s.is_contiguous()
        assert not model._use_npu_mhc_kernels(s)
    monkeypatch.setenv("MAGI2_DETERMINISTIC", "1")
    assert not model._use_npu_mhc_kernels(s)
    monkeypatch.setenv("MAGI2_DETERMINISTIC", "0")
    monkeypatch.setenv("MAGI2_MHC_FUSION", "0")
    assert not model._use_npu_mhc_kernels(s)


@pytest.mark.parametrize(
    ("rows", "supported"),
    [
        (0, False),
        (1, True),
        (43688, True),
        (43689, True),  # First row count above the old tiled launch limit.
        (43690, True),
        (43691, True),  # First input larger than 2 GiB.
        (49152, True),
        (49153, True),
        (65535, True),
        (65536, False),
    ],
)
@torch.inference_mode()
def test_mhc_token_limits(monkeypatch, rows, supported):
    import torch_npu

    from vllm_omni.diffusion.models.magi2 import modeling as model

    # Check dispatch without allocating a 3 GiB input at the boundary.
    s = MagicMock(spec=torch.Tensor, dtype=torch.bfloat16, ndim=3, shape=(rows, 4, 6144))
    s.device = torch.device("npu", torch.npu.current_device())
    s.is_contiguous.return_value = True
    monkeypatch.setenv("MAGI2_MHC_FUSION", "1")
    with patch.object(torch_npu, "get_npu_format", return_value=2):
        assert model._use_npu_mhc_kernels(s) is supported


@pytest.mark.parametrize(
    ("modalities", "kernel", "error"),
    [
        (1, "mhc_pre", NotImplementedError),
        (1, "mhc_sinkhorn", NotImplementedError),
        (1, "mhc_pre_mix", NotImplementedError),
        (3, "mhc_sinkhorn", NotImplementedError),
        (3, "mhc_pre_mix", NotImplementedError),
        (3, "mhc_sinkhorn", RuntimeError),
        (3, "mhc_sinkhorn", TypeError),
    ],
)
@torch.inference_mode()
def test_mhc_kernel_errors_propagate(monkeypatch, modalities, kernel, error):
    from vllm_omni.diffusion.models.magi2 import modeling as model
    from vllm_omni.diffusion.models.magi2.layers.npu import mhc_kernels

    rows = 32
    layer = model.Magi2HyperConnection(model.Magi2Config(), modalities).npu()
    layer.proj.weight.normal_(0, 0.006)
    layer.bias.normal_()
    s = torch.randn(rows, 4, 6144, device="npu", dtype=torch.bfloat16)
    ctx = model.ForwardContext(torch.arange(rows) % modalities, rows, [rows])
    monkeypatch.setenv("MAGI2_MHC_FUSION", "1")

    failure = error(kernel)
    with patch.object(mhc_kernels, kernel, side_effect=failure) as op, pytest.raises(error) as raised:
        layer.pre(s, ctx)
    op.assert_called_once()
    assert raised.value is failure


@torch.no_grad()
def test_mhc_runtime_guards(monkeypatch):
    from vllm_omni.diffusion.models.magi2 import modeling as model
    from vllm_omni.diffusion.models.magi2.layers.npu import mhc_kernels

    s = torch.empty(1, 4, 6144, dtype=torch.bfloat16, device="npu")
    assert not model._use_npu_mhc_kernels(s)
    monkeypatch.setenv("MAGI2_MHC_FUSION", "1")
    with torch.enable_grad():
        assert model._use_npu_mhc_kernels(s)
    with torch.autocast("npu", dtype=torch.bfloat16):
        assert model._use_npu_mhc_kernels(s)
    with patch.object(mhc_kernels, "extract_slice", None):
        assert not model._use_npu_mhc_kernels(s)
    assert model._use_npu_mhc_kernels(s)


@torch.inference_mode()
def test_base_mhc_axes():
    from vllm_omni.diffusion.models.magi2.layers.npu import mhc_kernels

    # A single iteration exposes a missing final row normalization even far from convergence.
    # The grouped projection passes a strided slice of its 24 logits.
    logits = (torch.randn(512, 24, device="npu") * 5)[:, 8:]
    eps = 1e-12
    matrix = torch.softmax(logits.view(-1, 4, 4), -1) + eps
    matrix = matrix / (matrix.sum(-2, keepdim=True) + eps)
    matrix = matrix / (matrix.sum(-1, keepdim=True) + eps)
    actual = mhc_kernels.mhc_sinkhorn(logits, 4, eps, 1, torch.float32)
    assert actual is not None
    torch.testing.assert_close(actual, matrix, atol=1e-5, rtol=1e-4)

    # A cycle and its transpose send each stream to different destinations.
    s = torch.randn(512, 4, 6144, device="npu").bfloat16()
    cycle = torch.eye(4).roll(1, 0).repeat(512, 1, 1).bfloat16().npu()
    gate = torch.zeros(512, 4, dtype=s.dtype, device=s.device)
    mixed = mhc_kernels.mhc_post_mix(s, torch.zeros_like(s[:, 0]).contiguous(), gate, cycle)
    assert mixed is not None
    torch.testing.assert_close(mixed, s.roll(1, 1), rtol=0, atol=0)


@torch.inference_mode()
def test_mhc_multimodal_chunked_projection_parity_and_bounded_memory(monkeypatch):
    from vllm_omni.diffusion.models.magi2 import modeling as model
    from vllm_omni.diffusion.models.magi2.layers.npu import mhc_kernels

    rows = 4096
    sizes = [2048, 0, 2048]
    layer = model.Magi2HyperConnection(model.Magi2Config(), 3).npu()
    layer.proj.weight.normal_(0, 0.006)
    layer.bias.normal_()
    s = torch.randn(rows, 4, 6144, device="npu", dtype=torch.bfloat16)
    modality = torch.repeat_interleave(torch.arange(3), torch.tensor(sizes))
    ctx = model.ForwardContext(modality, rows, [rows])
    assert ctx.sizes == sizes

    ref_streams = s.flatten(1)
    ref_x = model.rms_norm(ref_streams, None, [], 1e-6, torch.float32)
    ref_h = layer.proj(ref_x, sizes) + layer.bias
    del ref_x
    ref_pre, ref_post, ref_res = ref_h.split([4, 4, 16], dim=-1)
    ref_w = torch.sigmoid(ref_pre).to(s.dtype)
    ref_m = layer._sinkhorn(ref_res, s.dtype, use_npu=False)
    ref_mixed = torch.einsum("tn,tnc->tc", ref_w.float(), s.float()).to(s.dtype)
    ref = ((2 * torch.sigmoid(ref_post)).to(s.dtype), ref_m, ref_mixed)

    hits = []
    orig_mix = mhc_kernels.mhc_pre_mix
    monkeypatch.setattr(mhc_kernels, "mhc_pre_mix", lambda *a: (hits.append("mhc_pre_mix"), orig_mix(*a))[1])
    monkeypatch.delenv("MAGI2_MHC_FUSION")

    torch.npu.synchronize()
    base_mem = torch.npu.memory_allocated()
    torch.npu.reset_peak_memory_stats()
    actual = layer.pre(s, ctx)
    torch.npu.synchronize()
    peak_delta = torch.npu.max_memory_allocated() - base_mem

    assert hits == ["mhc_pre_mix"]
    assert peak_delta < (256 << 20)
    for value, target in zip(actual, ref, strict=True):
        assert value.dtype == target.dtype == torch.bfloat16 and value.shape == target.shape
        assert torch.isfinite(value).all()
        assert (value.float() - target.float()).norm() / target.float().norm().clamp_min(1e-8) < 1e-3


@torch.inference_mode()
def test_mhc_multimodal_skips_chunk_when_npu_mhc_disabled_or_sharded(monkeypatch):
    from vllm_omni.diffusion.models.magi2 import modeling as model
    from vllm_omni.diffusion.models.magi2.layers.npu import mhc_kernels

    rows = 4096
    sizes = [2048, 0, 2048]
    layer = model.Magi2HyperConnection(model.Magi2Config(), 3).npu()
    layer.proj.weight.normal_(0, 0.006)
    layer.bias.normal_()
    s = torch.randn(rows, 4, 6144, device="npu", dtype=torch.bfloat16)
    modality = torch.repeat_interleave(torch.arange(3), torch.tensor(sizes))
    ctx = model.ForwardContext(modality, rows, [rows])
    assert not model._use_npu_mhc_kernels(s)

    hits = []
    orig_chunk = model._project_mhc_chunked
    orig_mix = mhc_kernels.mhc_pre_mix
    monkeypatch.setattr(model, "_project_mhc_chunked", lambda *a, **kw: (hits.append("chunk"), orig_chunk(*a, **kw))[1])
    monkeypatch.setattr(mhc_kernels, "mhc_pre_mix", lambda *a, **kw: (hits.append("mix"), orig_mix(*a, **kw))[1])

    # Direct helper still bounds projection workspace and matches unchunked projection.
    torch.npu.synchronize()
    base_mem = torch.npu.memory_allocated()
    torch.npu.reset_peak_memory_stats()
    chunked_h = orig_chunk(s.flatten(1), layer.proj, ctx.sizes) + layer.bias
    torch.npu.synchronize()
    proj_peak = torch.npu.max_memory_allocated() - base_mem
    assert proj_peak < (256 << 20)
    ref_x = model.rms_norm(s.flatten(1), None, [], 1e-6, torch.float32)
    ref_h = layer.proj(ref_x, ctx.sizes) + layer.bias
    del ref_x
    assert (chunked_h - ref_h).norm() / ref_h.norm().clamp_min(1e-8) < 1e-5

    # When NPU mHC fusion is disabled (MAGI2_MHC_FUSION=0 or non-A5 device), pre() skips chunking and pre_mix.
    unchunked = layer.pre(s, ctx)
    assert hits == []

    # When NPU mHC fusion is enabled, sharded proj still falls back to self.proj(...) while keeping pre_mix.
    monkeypatch.delenv("MAGI2_MHC_FUSION")
    assert model._use_npu_mhc_kernels(s)
    monkeypatch.setattr(layer.proj, "tp_group", MagicMock(world_size=2))
    sharded = layer.pre(s, ctx)
    assert hits == ["mix"]
    for value, target in zip(sharded, unchunked, strict=True):
        assert value.dtype == target.dtype == torch.bfloat16 and value.shape == target.shape
        assert torch.isfinite(value).all()
        assert (value.float() - target.float()).norm() / target.float().norm().clamp_min(1e-8) < 1e-3
