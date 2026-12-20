# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata, QueryRange
from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionImpl
from vllm_omni.platforms.npu.attention import packed_fias as packed_fias_mod

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@dataclass(frozen=True)
class _FakeTorchNpu:
    npu_fused_infer_attention_score: Callable[..., object] | None


@dataclass(frozen=True)
class _FakeMindieSd:
    attention_forward: Callable[..., torch.Tensor]
    attention_forward_varlen: Callable[..., torch.Tensor]


@pytest.fixture(autouse=True)
def _clean_npu_attn_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VLLM_OMNI_NPU_PACKED_FIAS_BNSD", raising=False)
    monkeypatch.delenv("MINDIE_SD_FA_TYPE", raising=False)


def _make_impl(num_heads: int = 4, head_dim: int = 64) -> FlashAttentionImpl:
    return FlashAttentionImpl(
        num_heads=num_heads,
        head_size=head_dim,
        softmax_scale=head_dim**-0.5,
        causal=False,
    )


def _packed_metadata(
    used: int,
    total: int,
    *,
    query_ranges: tuple[QueryRange, ...] | None = None,
) -> AttentionMetadata:
    cu = torch.tensor([0, used, total] if used < total else [0, total], dtype=torch.int32)
    return AttentionMetadata(
        extra={
            "npu_attn_varlen": True,
            "cu_seqlens_q": cu,
            "cu_seqlens_k": cu,
            "max_seqlen_q": used,
            "max_seqlen_k": used,
        },
        query_ranges=query_ranges,
    )


def _unused_dense(*_args: object, **_kwargs: object) -> torch.Tensor:
    raise AssertionError("attention_forward should not be called")


def _unused_varlen(*_args: object, **_kwargs: object) -> torch.Tensor:
    raise AssertionError("attention_forward_varlen should not be called")


def _recording_mock_fias(recorded_shapes: list[tuple[int, int]]) -> Callable[..., tuple[torch.Tensor, None]]:
    def _mock_fias(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        num_heads: int,
        input_layout: str,
        scale: float,
        inner_precise: int,
        sparse_mode: int,
    ) -> tuple[torch.Tensor, None]:
        assert input_layout == "BNSD"
        assert inner_precise == 0 and sparse_mode == 0
        assert q.dtype == torch.bfloat16 and k.dtype == torch.bfloat16 and v.dtype == torch.bfloat16
        assert q.shape[1] == num_heads
        assert q.is_contiguous() and k.is_contiguous() and v.is_contiguous()
        recorded_shapes.append((q.shape[2], k.shape[2]))
        out = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), scale=scale)
        return (out.to(q.dtype), None)

    return _mock_fias


def test_default_off_preserves_original_strided_tnd_and_contiguous_isolates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(11)
    total, used, heads, dim = 40, 30, 4, 64
    qkv = torch.randn(1, total, 3 * heads * dim, dtype=torch.bfloat16)
    q, k, v = (p.view(1, total, heads, dim) for p in qkv.split(heads * dim, dim=-1))
    assert not v.is_contiguous()

    observed_contig: list[tuple[bool, bool, bool]] = []
    fias_called: list[int] = []

    def record_varlen(
        qt: torch.Tensor,
        kt: torch.Tensor,
        vt: torch.Tensor,
        cu_q: list[int],
        cu_k: list[int],
        *,
        softmax_scale: float,
    ) -> torch.Tensor:
        assert cu_q == [0, used, total] and cu_k == [0, used, total]
        assert softmax_scale == pytest.approx(dim**-0.5)
        observed_contig.append((qt.is_contiguous(), kt.is_contiguous(), vt.is_contiguous()))
        return torch.zeros_like(qt)

    impl = _make_impl(heads, dim)
    metadata = _packed_metadata(used, total)
    fake_npu = _FakeTorchNpu(npu_fused_infer_attention_score=lambda *a, **k: fias_called.append(1))
    fake_mindiesd = _FakeMindieSd(attention_forward=_unused_dense, attention_forward_varlen=record_varlen)

    with patch.dict(sys.modules, {"torch_npu": fake_npu, "mindiesd": fake_mindiesd}):
        out_default = impl.forward_npu(q, k, v, metadata)
        for off_val in ("0", "false", " OFF ", "No"):
            monkeypatch.setenv("VLLM_OMNI_NPU_PACKED_FIAS_BNSD", off_val)
            impl.forward_npu(q, k, v, metadata)

        warnings: list[str] = []
        monkeypatch.setattr(packed_fias_mod.logger, "warning_once", lambda msg, *args: warnings.append(msg % args))
        monkeypatch.setenv("VLLM_OMNI_NPU_PACKED_FIAS_BNSD", "unexpected_mode")
        impl.forward_npu(q, k, v, metadata)

        monkeypatch.setenv("VLLM_OMNI_NPU_PACKED_FIAS_BNSD", "contiguous")
        out_contig = impl.forward_npu(q, k, v, metadata)

    assert out_default.shape == q.shape and out_contig.shape == q.shape
    assert not fias_called
    assert len(warnings) == 1 and "unexpected_mode" in warnings[0]
    assert observed_contig[:6] == [(False, False, False)] * 6
    assert observed_contig[6] == (True, True, True)


@pytest.mark.parametrize("env_value", ["1", "true", "YES", "on", "bnsd"])
def test_pure_bf16_fias_bnsd_parity_and_padding_isolation_via_forward_npu(
    monkeypatch: pytest.MonkeyPatch,
    env_value: str,
) -> None:
    torch.manual_seed(17)
    total, used, heads, dim = 48, 35, 4, 64
    qkv = torch.randn(1, total, 3 * heads * dim, dtype=torch.bfloat16)
    q, k, v = (p.view(1, total, heads, dim) for p in qkv.split(heads * dim, dim=-1))
    assert not v.is_contiguous()

    q_poison = q.detach().clone()
    k_poison = k.detach().clone()
    v_poison = v.detach().clone()
    q_poison[:, used:].fill_(1e4)
    k_poison[:, used:].fill_(1e4)
    v_poison[:, used:].fill_(1e4)

    monkeypatch.setenv("VLLM_OMNI_NPU_PACKED_FIAS_BNSD", env_value)
    impl = _make_impl(heads, dim)
    metadata = _packed_metadata(used, total)
    recorded: list[tuple[int, int]] = []
    fake_npu = _FakeTorchNpu(npu_fused_infer_attention_score=_recording_mock_fias(recorded))
    fake_mindiesd = _FakeMindieSd(attention_forward=_unused_dense, attention_forward_varlen=_unused_varlen)
    with patch.dict(sys.modules, {"torch_npu": fake_npu, "mindiesd": fake_mindiesd}):
        out = impl.forward_npu(q, k, v, metadata)
        out_poison = impl.forward_npu(q_poison, k_poison, v_poison, metadata)

    ref_valid = F.scaled_dot_product_attention(
        q[:, :used].transpose(1, 2).float(),
        k[:, :used].transpose(1, 2).float(),
        v[:, :used].transpose(1, 2).float(),
        scale=impl.softmax_scale,
    ).transpose(1, 2)

    assert recorded == [(used, used), (used, used)]
    assert out.shape == q.shape and out.dtype == torch.bfloat16
    assert (out[:, :used].float() - ref_valid).abs().max().item() < 2e-2
    assert torch.equal(out[:, :used].view(torch.int16), out_poison[:, :used].view(torch.int16))
    assert torch.count_nonzero(out[:, used:]).item() == 0


def test_fias_bnsd_full_length_and_dv_mismatch_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(19)
    total, used, heads, dim_q, dim_v = 32, 24, 4, 64, 32
    q = torch.randn(1, total, heads, dim_q, dtype=torch.bfloat16)
    k = torch.randn(1, total, heads, dim_q, dtype=torch.bfloat16)
    v_full = torch.randn(1, total, heads, dim_q, dtype=torch.bfloat16)
    v_short = torch.randn(1, total, heads, dim_v, dtype=torch.bfloat16)

    monkeypatch.setenv("VLLM_OMNI_NPU_PACKED_FIAS_BNSD", "bnsd")
    impl = _make_impl(heads, dim_q)
    recorded: list[tuple[int, int]] = []
    fake_npu = _FakeTorchNpu(npu_fused_infer_attention_score=_recording_mock_fias(recorded))
    fake_mindiesd = _FakeMindieSd(attention_forward=_unused_dense, attention_forward_varlen=_unused_varlen)
    with patch.dict(sys.modules, {"torch_npu": fake_npu, "mindiesd": fake_mindiesd}):
        out_full = impl.forward_npu(q, k, v_full, _packed_metadata(total, total))
        out_dv = impl.forward_npu(q, k, v_short, _packed_metadata(used, total))

    ref_full = F.scaled_dot_product_attention(
        q.transpose(1, 2).float(),
        k.transpose(1, 2).float(),
        v_full.transpose(1, 2).float(),
        scale=impl.softmax_scale,
    ).transpose(1, 2)
    ref_dv = F.scaled_dot_product_attention(
        q[:, :used].transpose(1, 2).float(),
        k[:, :used].transpose(1, 2).float(),
        v_short[:, :used].transpose(1, 2).float(),
        scale=impl.softmax_scale,
    ).transpose(1, 2)

    assert recorded == [(total, total), (used, used)]
    assert out_full.shape == q.shape and out_full.is_contiguous()
    assert (out_full.float() - ref_full).abs().max().item() < 2e-2
    assert out_dv.shape == (1, total, heads, dim_v)
    assert (out_dv[:, :used].float() - ref_dv).abs().max().item() < 2e-2
    assert torch.count_nonzero(out_dv[:, used:]).item() == 0


def test_fias_bnsd_allgather_kv_query_ranges_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(31)
    total_k, used_k, total_q, heads, dim = 48, 35, 24, 4, 64
    q = torch.randn(1, total_q, heads, dim, dtype=torch.bfloat16)
    k = torch.randn(1, total_k, heads, dim, dtype=torch.bfloat16)
    v = torch.randn(1, total_k, heads, dim, dtype=torch.bfloat16)
    q_range = QueryRange(local_start=0, local_end=total_q, global_start=24)

    monkeypatch.setenv("VLLM_OMNI_NPU_PACKED_FIAS_BNSD", "bnsd")
    impl = _make_impl(heads, dim)
    recorded: list[tuple[int, int]] = []
    fake_npu = _FakeTorchNpu(npu_fused_infer_attention_score=_recording_mock_fias(recorded))
    fake_mindiesd = _FakeMindieSd(attention_forward=_unused_dense, attention_forward_varlen=_unused_varlen)
    with patch.dict(sys.modules, {"torch_npu": fake_npu, "mindiesd": fake_mindiesd}):
        out = impl.forward_npu(q, k, v, _packed_metadata(used_k, total_k, query_ranges=(q_range,)))

    ref_valid = F.scaled_dot_product_attention(
        q[:, :11].transpose(1, 2).float(),
        k[:, :used_k].transpose(1, 2).float(),
        v[:, :used_k].transpose(1, 2).float(),
        scale=impl.softmax_scale,
    ).transpose(1, 2)

    assert recorded == [(11, used_k)]
    assert out.shape == q.shape
    assert (out[:, :11].float() - ref_valid).abs().max().item() < 2e-2
    assert torch.count_nonzero(out[:, 11:]).item() == 0


def test_runtime_fallback_warning_and_oom_reraise(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(23)
    total, used, heads, dim = 40, 30, 4, 64
    qkv = torch.randn(1, total, 3 * heads * dim, dtype=torch.bfloat16)
    q, k, v = (p.view(1, total, heads, dim) for p in qkv.split(heads * dim, dim=-1))
    assert not v.is_contiguous()

    calls: list[float] = []

    def fake_varlen(
        qt: torch.Tensor,
        kt: torch.Tensor,
        vt: torch.Tensor,
        cu_q: list[int],
        cu_k: list[int],
        *,
        softmax_scale: float,
    ) -> torch.Tensor:
        assert qt.is_contiguous() and kt.is_contiguous() and vt.is_contiguous()
        assert cu_q == [0, used, total] and cu_k == [0, used, total]
        calls.append(softmax_scale)
        return torch.zeros_like(qt)

    impl = _make_impl(heads, dim)
    metadata = _packed_metadata(used, total)
    fake_mindiesd = _FakeMindieSd(attention_forward=_unused_dense, attention_forward_varlen=fake_varlen)

    monkeypatch.setenv("VLLM_OMNI_NPU_PACKED_FIAS_BNSD", "bnsd")
    warnings: list[str] = []
    monkeypatch.setattr(packed_fias_mod.logger, "warning_once", lambda msg, *args: warnings.append(msg % args))

    def failing_fias(*_args: object, **_kwargs: object) -> tuple[torch.Tensor, None]:
        raise RuntimeError("unsupported shape")

    fake_npu = _FakeTorchNpu(npu_fused_infer_attention_score=failing_fias)
    with patch.dict(sys.modules, {"torch_npu": fake_npu, "mindiesd": fake_mindiesd}):
        out = impl.forward_npu(q, k, v, metadata)
    assert out.shape == q.shape and len(calls) == 1
    assert len(warnings) == 1 and "unsupported shape" in warnings[0]

    def oom_fias(*_args: object, **_kwargs: object) -> tuple[torch.Tensor, None]:
        raise torch.OutOfMemoryError("NPU out of memory")

    fake_npu_oom = _FakeTorchNpu(npu_fused_infer_attention_score=oom_fias)
    with (
        patch.dict(sys.modules, {"torch_npu": fake_npu_oom, "mindiesd": fake_mindiesd}),
        pytest.raises(torch.OutOfMemoryError),
    ):
        impl.forward_npu(q, k, v, metadata)
    assert len(calls) == 1


def test_unavailable_fias_latches_and_laser_env_takes_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(29)
    total, used, heads, dim = 32, 24, 4, 64
    q = torch.randn(1, total, heads, dim, dtype=torch.bfloat16)
    k = torch.randn(1, total, heads, dim, dtype=torch.bfloat16)
    v = torch.randn(1, total, heads, dim, dtype=torch.bfloat16)
    metadata = _packed_metadata(used, total)

    varlen_calls: list[int] = []
    dense_calls: list[int] = []
    fias_calls: list[int] = []

    def record_varlen(qt: torch.Tensor, *_a: object, **_k: object) -> torch.Tensor:
        varlen_calls.append(1)
        return torch.zeros_like(qt)

    def record_dense(qt: torch.Tensor, *_a: object, **_k: object) -> torch.Tensor:
        dense_calls.append(1)
        return torch.zeros_like(qt)

    def type_err_fias(*_a: object, **_k: object) -> tuple[torch.Tensor, None]:
        fias_calls.append(1)
        raise TypeError("unexpected keyword inner_precise")

    monkeypatch.setenv("VLLM_OMNI_NPU_PACKED_FIAS_BNSD", "bnsd")
    impl = _make_impl(heads, dim)
    fake_mindiesd = _FakeMindieSd(attention_forward=record_dense, attention_forward_varlen=record_varlen)
    fake_npu_bad = _FakeTorchNpu(npu_fused_infer_attention_score=type_err_fias)
    with patch.dict(sys.modules, {"torch_npu": fake_npu_bad, "mindiesd": fake_mindiesd}):
        impl.forward_npu(q, k, v, metadata)
        impl.forward_npu(q, k, v, metadata)
    assert len(fias_calls) == 1
    assert len(varlen_calls) == 2

    impl2 = _make_impl(heads, dim)
    monkeypatch.setenv("MINDIE_SD_FA_TYPE", "ascend_laser_attention")
    fake_npu_ok = _FakeTorchNpu(npu_fused_infer_attention_score=_recording_mock_fias([]))
    with patch.dict(sys.modules, {"torch_npu": fake_npu_ok, "mindiesd": fake_mindiesd}):
        impl2.forward_npu(q, k, v, metadata)
    assert len(dense_calls) == 1


def test_gqa_non_bf16_and_missing_npu_skip_fias(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(37)
    total, used, heads, dim = 32, 24, 4, 64
    q_bf16 = torch.randn(1, total, heads, dim, dtype=torch.bfloat16)
    k_bf16 = torch.randn(1, total, heads, dim, dtype=torch.bfloat16)
    v_bf16 = torch.randn(1, total, heads, dim, dtype=torch.bfloat16)
    metadata = _packed_metadata(used, total)

    fias_called: list[int] = []
    varlen_called: list[int] = []

    def record_varlen(qt: torch.Tensor, *_a: object, **_k: object) -> torch.Tensor:
        varlen_called.append(1)
        return torch.zeros_like(qt)

    fake_npu = _FakeTorchNpu(npu_fused_infer_attention_score=lambda *a, **k: fias_called.append(1))
    fake_mindiesd = _FakeMindieSd(attention_forward=_unused_dense, attention_forward_varlen=record_varlen)

    impl = _make_impl(heads, dim)
    monkeypatch.setenv("VLLM_OMNI_NPU_PACKED_FIAS_BNSD", "1")
    with patch.dict(sys.modules, {"torch_npu": fake_npu, "mindiesd": fake_mindiesd}):
        impl.forward_npu(q_bf16.half(), k_bf16.half(), v_bf16.half(), metadata)
        impl.forward_npu(q_bf16.float(), k_bf16.float(), v_bf16.float(), metadata)
        impl.forward_npu(q_bf16, k_bf16.float(), v_bf16, metadata)
        impl.forward_npu(
            torch.randn(1, total, 8, dim, dtype=torch.bfloat16),
            k_bf16,
            v_bf16,
            metadata,
        )

    impl_no_npu = _make_impl(heads, dim)
    with patch.dict(sys.modules, {"torch_npu": None, "mindiesd": fake_mindiesd}):
        impl_no_npu.forward_npu(q_bf16, k_bf16, v_bf16, metadata)

    assert not fias_called
    assert len(varlen_called) == 5


@pytest.mark.parametrize(
    "used,total,bad_seq,bad_dtype",
    [
        (24, 32, 32, torch.bfloat16),
        (32, 32, 36, torch.bfloat16),
        (24, 32, 24, torch.float32),
        (32, 32, 32, torch.float16),
    ],
)
def test_fias_bnsd_output_contract_mismatch_falls_back_to_contiguous_tnd(
    monkeypatch: pytest.MonkeyPatch,
    used: int,
    total: int,
    bad_seq: int,
    bad_dtype: torch.dtype,
) -> None:
    torch.manual_seed(41)
    heads, dim = 4, 64
    qkv = torch.randn(1, total, 3 * heads * dim, dtype=torch.bfloat16)
    q, k, v = (p.view(1, total, heads, dim) for p in qkv.split(heads * dim, dim=-1))

    fallback_contig: list[tuple[bool, bool, bool]] = []
    warnings: list[str] = []
    monkeypatch.setenv("VLLM_OMNI_NPU_PACKED_FIAS_BNSD", "bnsd")
    monkeypatch.setattr(packed_fias_mod.logger, "warning_once", lambda msg, *args: warnings.append(msg % args))

    def bad_fias(q_in: torch.Tensor, *_a: object, **_k: object) -> tuple[torch.Tensor, None]:
        return (torch.zeros(q_in.shape[0], q_in.shape[1], bad_seq, q_in.shape[3], dtype=bad_dtype), None)

    def record_varlen(qt: torch.Tensor, kt: torch.Tensor, vt: torch.Tensor, *_a: object, **_k: object) -> torch.Tensor:
        fallback_contig.append((qt.is_contiguous(), kt.is_contiguous(), vt.is_contiguous()))
        return torch.zeros_like(qt)

    impl = _make_impl(heads, dim)
    fake_npu = _FakeTorchNpu(npu_fused_infer_attention_score=bad_fias)
    fake_mindiesd = _FakeMindieSd(attention_forward=_unused_dense, attention_forward_varlen=record_varlen)
    with patch.dict(sys.modules, {"torch_npu": fake_npu, "mindiesd": fake_mindiesd}):
        out = impl.forward_npu(q, k, v, _packed_metadata(used, total))

    assert out.shape == q.shape and out.dtype == torch.bfloat16
    assert fallback_contig == [(True, True, True)]
    assert len(warnings) == 1 and "expected shape=" in warnings[0]
