# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""NPU parity and workspace-bound tests for MAGI-2 sorted RMSNorm."""

from __future__ import annotations

import math

import pytest
import torch

from tests.helpers.mark import hardware_marks

pytestmark = [
    pytest.mark.diffusion,
    pytest.mark.core_model,
    *hardware_marks(res={"npu": "A2"}, num_cards=1),
    *hardware_marks(res={"npu": "A5"}, num_cards=1),
]


@pytest.fixture(autouse=True)
def _npu(monkeypatch):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Requires an NPU")
    monkeypatch.setenv("MAGI2_DETERMINISTIC", "0")
    torch.manual_seed(42)


@pytest.mark.parametrize(
    ("shape", "sizes", "in_dtype", "out_dtype"),
    [
        ((0, 64), [0], torch.bfloat16, torch.bfloat16),
        ((1, 64), [1], torch.bfloat16, torch.bfloat16),
        ((137, 128), [137], torch.bfloat16, torch.bfloat16),
        ((137, 128), [100, 0, 37], torch.bfloat16, torch.bfloat16),
        ((137, 8, 128), [137], torch.bfloat16, torch.float32),
        ((137, 8, 128), [80, 37, 20], torch.bfloat16, torch.float32),
        ((137, 128), [137], torch.float32, torch.bfloat16),
    ],
)
@pytest.mark.parametrize("cap_bytes", [1, 8192, 64 << 20, 0])
@torch.inference_mode()
def test_forward_sorted_chunked_bit_exact_on_npu(monkeypatch, shape, sizes, in_dtype, out_dtype, cap_bytes):
    import torch_npu

    from vllm_omni.diffusion.models.magi2.layers.npu import normalization as npu_norm

    x = torch.randn(shape, device="npu", dtype=in_dtype)
    weight = torch.randn(len(sizes) * shape[-1], device="npu", dtype=torch.float32)

    with monkeypatch.context() as patch:
        patch.setattr(torch.compiler, "is_compiling", lambda: True)
        expected = npu_norm.MultiModalityRMSNorm.forward_sorted(x, weight, sizes, 1e-6, out_dtype)

    calls = 0
    orig_op = torch_npu.npu_rms_norm

    def spy_op(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_op(*args, **kwargs)

    monkeypatch.setattr(npu_norm, "_RMS_NORM_WORKSPACE_BYTES", cap_bytes)
    monkeypatch.setattr(torch_npu, "npu_rms_norm", spy_op)
    actual = npu_norm.MultiModalityRMSNorm.forward_sorted(x, weight, sizes, 1e-6, out_dtype)

    assert actual.dtype == out_dtype
    assert actual.shape == shape
    view_dtype = torch.int16 if out_dtype == torch.bfloat16 else torch.int32
    assert torch.equal(actual.contiguous().view(view_dtype), expected.contiguous().view(view_dtype))

    chunk = npu_norm._rms_norm_chunk_rows(x, cap_bytes)
    expected_calls = sum(math.ceil(s / chunk) for s in sizes if s > 0)
    assert calls == expected_calls


@torch.inference_mode()
def test_forward_sorted_handles_non_contiguous_qkv_slice_on_npu(monkeypatch):
    from vllm_omni.diffusion.models.magi2.layers.npu import normalization as npu_norm

    qkv = torch.randn(137, 80, 128, device="npu", dtype=torch.bfloat16)
    q, k, _ = qkv.split([64, 8, 8], dim=1)
    assert not q.is_contiguous() and not k.is_contiguous()
    w = torch.randn(128, device="npu", dtype=torch.float32)

    for tensor in (q, k):
        with monkeypatch.context() as patch:
            patch.setattr(torch.compiler, "is_compiling", lambda: True)
            expected = npu_norm.MultiModalityRMSNorm.forward_sorted(tensor, w, [137], 1e-6, torch.float32)
        monkeypatch.setattr(npu_norm, "_RMS_NORM_WORKSPACE_BYTES", 1 << 20)
        actual = npu_norm.MultiModalityRMSNorm.forward_sorted(tensor, w, [137], 1e-6, torch.float32)
        assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


@pytest.mark.parametrize(
    ("shape", "num_modality", "out_dtype", "min_saving_mib"),
    [
        ((32768, 6144), 1, torch.bfloat16, 800),
        ((32768, 6144), 3, torch.bfloat16, 800),
        ((32768, 64, 128), 1, torch.float32, 700),
    ],
)
@torch.inference_mode()
def test_forward_sorted_bounds_peak_memory_on_npu(monkeypatch, shape, num_modality, out_dtype, min_saving_mib):
    from vllm_omni.diffusion.models.magi2.layers.npu import normalization as npu_norm

    rows = shape[0]
    sizes = [rows] if num_modality == 1 else [rows - 2048, 1024, 1024]
    x = torch.randn(shape, device="npu", dtype=torch.bfloat16)
    weight = torch.randn(num_modality * shape[-1], device="npu", dtype=torch.float32)

    def measure(*, unchunked: bool) -> tuple[torch.Tensor, int]:
        with monkeypatch.context() as patch:
            if unchunked:
                patch.setattr(torch.compiler, "is_compiling", lambda: True)
            torch.npu.synchronize()
            torch.npu.empty_cache()
            torch.npu.reset_peak_memory_stats()
            base = torch.npu.memory_allocated()
            res = npu_norm.MultiModalityRMSNorm.forward_sorted(x, weight, sizes, 1e-6, out_dtype)
            torch.npu.synchronize()
            return res, torch.npu.max_memory_allocated() - base

    expected, peak_unchunked = measure(unchunked=True)
    actual, peak_chunked = measure(unchunked=False)
    view_dtype = torch.int16 if out_dtype == torch.bfloat16 else torch.int32
    assert torch.equal(actual.contiguous().view(view_dtype), expected.contiguous().view(view_dtype))
    out_bytes = math.prod(shape) * actual.element_size()
    assert peak_chunked - out_bytes <= npu_norm._RMS_NORM_WORKSPACE_BYTES + (8 << 20)
    assert peak_unchunked - peak_chunked > (min_saving_mib << 20)


@pytest.mark.parametrize("num_modality", [1, 3])
@torch.inference_mode()
def test_magi2_rmsnorm_and_qk_norm_callers_use_chunked_forward_sorted(monkeypatch, num_modality):
    import torch_npu

    from vllm_omni.diffusion.models.magi2 import modeling as model
    from vllm_omni.diffusion.models.magi2.layers.npu import norm_rope
    from vllm_omni.diffusion.models.magi2.layers.npu import normalization as npu_norm

    rows = 137
    modalities = torch.tensor([0] * 60 + [1] * 25 + [0] * 40 + [2] * 12, device="npu")
    ctx = model.ForwardContext(modalities, rows, [rows])
    x = torch.randn(rows, 128, device="npu", dtype=torch.bfloat16)

    monkeypatch.setattr(model, "rms_norm", lambda *args, **kwargs: pytest.fail("unexpected reference norm"))

    pre_norm = model.Magi2RMSNorm(128, num_modality=num_modality).npu()
    pre_norm.weight.normal_(1.0, 0.1)
    with monkeypatch.context() as patch:
        patch.setattr(npu_norm, "_RMS_NORM_WORKSPACE_BYTES", 0)
        expected_pre = pre_norm(x, ctx.sizes)

    pre_calls = 0
    orig_op = torch_npu.npu_rms_norm

    def spy_pre(*args, **kwargs):
        nonlocal pre_calls
        pre_calls += 1
        return orig_op(*args, **kwargs)

    cap_pre = 8192
    with monkeypatch.context() as patch:
        patch.setattr(npu_norm, "_RMS_NORM_WORKSPACE_BYTES", cap_pre)
        patch.setattr(torch_npu, "npu_rms_norm", spy_pre)
        actual_pre = pre_norm(x, ctx.sizes)
    assert torch.equal(actual_pre.view(torch.int16), expected_pre.view(torch.int16))
    chunk_pre = npu_norm._rms_norm_chunk_rows(x, cap_pre)
    pre_groups = [rows] if num_modality == 1 else ctx.sizes
    assert pre_calls == sum(math.ceil(s / chunk_pre) for s in pre_groups if s > 0)
    assert pre_calls > len(pre_groups)

    q_norm = model.Magi2RMSNorm(128, num_modality=num_modality, out_dtype=torch.float32).npu()
    q_norm.weight.normal_(1.0, 0.1)
    q = torch.randn(rows, 8, 128, device="npu", dtype=torch.bfloat16)
    with monkeypatch.context() as patch:
        patch.setattr(npu_norm, "_RMS_NORM_WORKSPACE_BYTES", 0)
        expected_q = norm_rope.npu_qk_norm_in_sequence_order(q, q_norm, ctx)

    q_calls = 0

    def spy_q(*args, **kwargs):
        nonlocal q_calls
        q_calls += 1
        return orig_op(*args, **kwargs)

    cap_q = 65536
    with monkeypatch.context() as patch:
        patch.setattr(npu_norm, "_RMS_NORM_WORKSPACE_BYTES", cap_q)
        patch.setattr(torch_npu, "npu_rms_norm", spy_q)
        actual_q = norm_rope.npu_qk_norm_in_sequence_order(q, q_norm, ctx)
    assert torch.equal(actual_q.view(torch.int32), expected_q.view(torch.int32))
    chunk_q = npu_norm._rms_norm_chunk_rows(q, cap_q)
    q_groups = [rows] if num_modality == 1 else [n for _, n in ctx.seq_runs]
    assert q_calls == sum(math.ceil(s / chunk_q) for s in q_groups if s > 0)
    assert q_calls > len(q_groups)
