# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.models.magi2 import attention
from vllm_omni.diffusion.models.magi2.attention import VarlenHandler
from vllm_omni.diffusion.models.magi2.layers.native.attention_ops import torch_varlen_attention_with_sink
from vllm_omni.diffusion.models.magi2.layers.rocm import attention_ops as rocm_attention

pytestmark = [pytest.mark.diffusion, pytest.mark.core_model]


def _inputs(dtype=torch.bfloat16, head_dim=64, kv_heads=2):
    generator = torch.Generator().manual_seed(19)
    q = torch.randn(9, 4, head_dim, generator=generator).to(dtype)
    k = torch.randn(11, kv_heads, head_dim, generator=generator).to(dtype)
    v = torch.randn(11, kv_heads, head_dim, generator=generator).to(dtype)
    cu_q = torch.tensor([0, 3, 9], dtype=torch.int64)
    cu_k = torch.tensor([0, 4, 11], dtype=torch.int64)
    return q, k, v, VarlenHandler(cu_q, cu_k, 6, 7)


def _platform(monkeypatch, tensor_device="cpu"):
    # CPU dispatch tests emulate ROCm without pretending to run GPU kernels.
    monkeypatch.setattr(
        rocm_attention,
        "current_omni_platform",
        SimpleNamespace(is_rocm=lambda: True, device_type=tensor_device),
    )
    monkeypatch.setattr(attention, "varlen_attention_with_sink", rocm_attention.varlen_attention_with_sink)
    monkeypatch.setattr(rocm_attention, "_aiter_unsupported", lambda device: None)
    monkeypatch.delenv("MAGI2_DETERMINISTIC", raising=False)


def _provider(monkeypatch, result):
    provider = Mock(return_value=result)
    monkeypatch.setattr(rocm_attention, "_flash_attn_varlen", lambda: provider)
    return provider


@pytest.mark.cpu
@pytest.mark.parametrize("sink_count", [0, 1, 2])
def test_rocm_dispatch_reuses_fp32_sink_correction(monkeypatch, sink_count):
    _platform(monkeypatch)
    q, k, v, varlen = _inputs()
    out = torch.linspace(0.1, 0.9, q.numel()).reshape(q.shape).to(q.dtype)
    lse = torch.linspace(-2, 3, 36).reshape(4, 9)
    sink = None if not sink_count else torch.linspace(-0.98765, 0.12345, sink_count * 4).reshape(sink_count, 4)
    provider = _provider(monkeypatch, (out, lse))
    monkeypatch.setattr(
        rocm_attention, "torch_varlen_attention_with_sink", Mock(side_effect=AssertionError("fallback used"))
    )
    actual = attention.packed_attention_with_sink(q, k, v, varlen, softcap=2.0, sink=sink)
    expected = (
        out
        if sink is None
        else (out.float() * torch.sigmoid(lse.transpose(0, 1) - torch.logsumexp(sink, dim=0)).unsqueeze(-1)).to(
            out.dtype
        )
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    kwargs = provider.call_args.kwargs
    assert kwargs["return_lse"] and not kwargs["deterministic"]
    assert kwargs["logits_soft_cap"] == 2.0 and kwargs["softmax_scale"] == 64**-0.5
    assert kwargs["max_seqlen_q"] == 6 and kwargs["max_seqlen_k"] == 7
    assert kwargs["cu_seqlens_q"].dtype == kwargs["cu_seqlens_k"].dtype == torch.int32
    assert not kwargs.get("causal")


@pytest.mark.cpu
def test_rocm_dispatch_maps_disabled_softcap_and_deterministic_mode(monkeypatch):
    _platform(monkeypatch)
    monkeypatch.setenv("MAGI2_DETERMINISTIC", "1")
    q, k, v, varlen = _inputs()
    provider = _provider(monkeypatch, (q, torch.zeros(4, 9)))
    assert attention.packed_attention_with_sink(q, k, v, varlen) is not None
    kwargs = provider.call_args.kwargs
    assert kwargs["logits_soft_cap"] == 0.0 and kwargs["deterministic"]


@pytest.mark.cpu
def test_unavailable_aiter_falls_back_and_logs_a_stable_reason(monkeypatch):
    _platform(monkeypatch)
    q, k, v, varlen = _inputs()
    expected = torch.empty_like(q)
    fallback = Mock(return_value=expected)
    logger = Mock()
    monkeypatch.setattr(
        rocm_attention, "_aiter_unsupported", Mock(return_value="AITER varlen attention is not validated on gfx90a")
    )
    monkeypatch.setattr(
        rocm_attention, "_flash_attn_varlen", Mock(side_effect=AssertionError("unavailable provider called"))
    )
    monkeypatch.setattr(rocm_attention, "torch_varlen_attention_with_sink", fallback)
    monkeypatch.setattr(rocm_attention, "logger", logger)
    for _ in range(2):
        assert attention.packed_attention_with_sink(q, k, v, varlen) is expected
    assert fallback.call_count == 2
    first, second = logger.warning_once.call_args_list
    assert first == second and all(isinstance(arg, str) for arg in first.args)
    assert fallback.call_args.kwargs["cu_seqlens_q"].device.type == "cpu"


@pytest.mark.cpu
@pytest.mark.parametrize("arch,supported", [("gfx942", True), ("gfx90a", False)])
def test_aiter_gate_checks_library_and_validated_arch(monkeypatch, arch, supported):
    import vllm._aiter_ops

    monkeypatch.setattr(vllm._aiter_ops, "is_aiter_found_and_supported", lambda: True)
    monkeypatch.setattr(rocm_attention, "_device_arch", lambda index: arch)
    assert (rocm_attention._aiter_unsupported(torch.device("cuda", 0)) is None) is supported
    monkeypatch.setattr(vllm._aiter_ops, "is_aiter_found_and_supported", lambda: False)
    assert rocm_attention._aiter_unsupported(torch.device("cuda", 0)) is not None


@pytest.mark.cpu
@pytest.mark.parametrize("case", ["fp32", "host_tensor", "empty_query", "empty_key"])
def test_ineligible_inputs_keep_reference_path(monkeypatch, case):
    _platform(monkeypatch, tensor_device="cuda" if case == "host_tensor" else "cpu")
    q, k, v, varlen = _inputs(torch.float32 if case == "fp32" else torch.bfloat16)
    q = q[:0] if case == "empty_query" else q
    k = k[:0] if case == "empty_key" else k
    provider = _provider(monkeypatch, None)
    fallback = Mock(return_value=q)
    monkeypatch.setattr(rocm_attention, "torch_varlen_attention_with_sink", fallback)
    assert attention.packed_attention_with_sink(q, k, v, varlen) is q
    provider.assert_not_called()
    fallback.assert_called_once()


def _require_aiter():
    if not torch.cuda.is_available() or torch.version.hip is None:
        pytest.skip("requires a ROCm device")
    reason = rocm_attention._aiter_unsupported(torch.device("cuda", torch.accelerator.current_device_index()))
    if reason is not None:
        pytest.skip(reason)


@hardware_test(res={"rocm": "MI325"}, num_cards=1)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "head_dim,kv_heads,sink_count,softcap", [(64, 4, 0, -1.0), (128, 2, 1, -1.0), (128, 2, 2, 2.0)]
)
def test_real_aiter_matches_sink_oracle(monkeypatch, dtype, head_dim, kv_heads, sink_count, softcap):
    _require_aiter()
    monkeypatch.setattr(attention, "varlen_attention_with_sink", rocm_attention.varlen_attention_with_sink)
    generator = torch.Generator().manual_seed(23)
    q = torch.randn(300, 4, head_dim, generator=generator).to(dtype)
    k = torch.randn(330, kv_heads, head_dim, generator=generator).to(dtype)
    v = torch.randn(330, kv_heads, head_dim, generator=generator).to(dtype)
    cu_q = torch.tensor([0, 37, 300], dtype=torch.int64)
    cu_k = torch.tensor([0, 41, 330], dtype=torch.int64)
    sink = None if not sink_count else torch.linspace(-1.5, 2.5, sink_count * 4).reshape(sink_count, 4)
    expected = torch_varlen_attention_with_sink(
        q, k, v, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k, sink=sink, softcap=softcap
    )
    monkeypatch.setattr(
        rocm_attention,
        "torch_varlen_attention_with_sink",
        Mock(side_effect=AssertionError("fallback is not validation")),
    )
    actual = attention.packed_attention_with_sink(
        q.cuda(),
        k.cuda(),
        v.cuda(),
        VarlenHandler(cu_q.cuda(), cu_k.cuda(), 263, 289),
        sink=None if sink is None else sink.cuda(),
        softcap=softcap,
    )
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual.cpu(), expected, rtol=2e-2, atol=2e-2)


@hardware_test(res={"rocm": "MI325"}, num_cards=1)
def test_real_aiter_replays_in_a_captured_graph(monkeypatch):
    _require_aiter()
    monkeypatch.setenv("MAGI2_DETERMINISTIC", "1")
    generator = torch.Generator().manual_seed(29)
    q = torch.randn(300, 4, 128, generator=generator).to(device="cuda", dtype=torch.bfloat16)
    k = torch.randn(330, 2, 128, generator=generator).to(device="cuda", dtype=torch.bfloat16)
    v = torch.randn(330, 2, 128, generator=generator).to(device="cuda", dtype=torch.bfloat16)
    cu_q = torch.tensor([0, 37, 300], dtype=torch.int32, device="cuda")
    cu_k = torch.tensor([0, 41, 330], dtype=torch.int32, device="cuda")
    sink = torch.linspace(-1.5, 2.5, 4, device="cuda").reshape(1, 4)

    def run():
        return rocm_attention.varlen_attention_with_sink(
            q, k, v, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k, max_seqlen_q=263, max_seqlen_k=289, sink=sink
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        eager = run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run()
    graph.replay()
    torch.accelerator.synchronize()
    assert torch.equal(captured, eager)
