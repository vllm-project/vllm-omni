# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.attention.backends import sage_attn3 as sage
from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.attention.capabilities import CompilationMode, ExecutionContext, SupportStatus
from vllm_omni.diffusion.attention.parallel.base import NoParallelAttention
from vllm_omni.diffusion.data import AttentionSpec, SageAttnSpec
from vllm_omni.platforms.xpu.platform import XPUOmniPlatform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]

requires_xpu_deepklox_sage_v3_hybrid = pytest.mark.skipif(
    not torch.xpu.is_available() or not XPUOmniPlatform.is_xe3p() or sage.xpu_deepklox_sageattn_v3_hybrid is None,
    reason="requires Intel Xe3P XPU and DeepKLOX SageAttention V3 Hybrid",
)


@pytest.fixture(autouse=True)
def isolated_compiler_cache():
    torch.compiler.reset()
    yield
    torch.compiler.reset()


def _sdpa_reference_nhd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale: float,
    attn_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    out = torch.nn.functional.scaled_dot_product_attention(
        q.float().transpose(1, 2),
        k.float().transpose(1, 2),
        v.float().transpose(1, 2),
        attn_mask=attn_mask,
        is_causal=False,
        scale=scale,
    )
    return out.transpose(1, 2)


@hardware_test(res={"xpu": "B60"}, num_cards=1)
@requires_xpu_deepklox_sage_v3_hybrid
@pytest.mark.parametrize(("head_size", "hmt"), [(128, False), (128, True), (256, False)])
def test_real_xpu_deepklox_sage_v3_hybrid_compile_parity(head_size, hmt):
    torch.manual_seed(42)
    impl = sage.SageAttention3Impl(
        num_heads=4,
        head_size=head_size,
        softmax_scale=head_size**-0.5,
        backend_kwargs={"sage_variant": "hybrid", "sage_hmt": hmt},
    )
    context = ExecutionContext(platform="xpu", require_fullgraph=True)
    compiled = torch.compile(impl.forward_xpu, fullgraph=True, dynamic=True)
    shapes = (
        (128, 128, None),
        (192, 256, 193),
        (127, 193, None),
    )
    for q_len, kv_len, valid_kv in shapes:
        # Transposed Q exercises non-canonical but 8-byte-aligned NHD pitches.
        q = torch.randn(1, 4, q_len, head_size, device="xpu", dtype=torch.bfloat16).transpose(1, 2)
        k = torch.randn(1, kv_len, 4, head_size, device="xpu", dtype=torch.bfloat16)
        v = torch.randn(1, kv_len, 4, head_size, device="xpu", dtype=torch.bfloat16)
        if valid_kv is not None:
            metadata = AttentionMetadata(extra={"valid_kv_length": valid_kv})
        else:
            metadata = AttentionMetadata()
        result = impl.resolve_execution_path(context, q, k, v, metadata)
        assert result.kernel_variant == sage._XPU_DEEPKLOX_SAGE_V3_KERNEL_VARIANTS["hybrid"]
        assert result.requested_support(context).status is SupportStatus.SUPPORTED
        assert result.compilation_mode is CompilationMode.CUSTOM_OP
        before = [t.clone() for t in (q, k, v)]
        eager = impl.forward_xpu(q, k, v, metadata)
        for _ in range(2):
            out = compiled(q, k, v, metadata)
            assert out.shape == q.shape and out.dtype == torch.bfloat16 and out.device == q.device
            assert out.is_contiguous() and torch.isfinite(out).all()
            torch.testing.assert_close(out, eager, atol=1e-3, rtol=1e-3)
        for actual, original in zip((q, k, v), before):
            torch.testing.assert_close(actual, original, atol=0, rtol=0)
        attn_mask = None
        if valid_kv is not None:
            attn_mask = (torch.arange(kv_len, device="xpu") < valid_kv)[None, None, None, :]
        ref = _sdpa_reference_nhd(q, k, v, scale=head_size**-0.5, attn_mask=attn_mask)
        cos_sim = torch.nn.functional.cosine_similarity(eager.float().reshape(-1), ref.reshape(-1), dim=0)
        assert cos_sim.item() > 0.97, (
            f"Low SageAttention V3 Hybrid cosine similarity ({head_size=}, {hmt=}): {cos_sim.item():.4f}"
        )
    checks = torch.library.opcheck(
        sage._xpu_deepklox_sage_v3_hybrid_op.default,
        (q, k, v, -1, hmt),
        test_utils=("test_schema", "test_faketensor"),
    )
    assert all(value == "SUCCESS" for value in checks.values())


@hardware_test(res={"xpu": "B60"}, num_cards=1)
@requires_xpu_deepklox_sage_v3_hybrid
def test_real_xpu_deepklox_sage_v3_hybrid_production_attention(monkeypatch):
    from vllm_omni.diffusion.attention import layer as attention_layer

    spec = AttentionSpec(
        backend="SAGE_ATTN_3",
        sage=SageAttnSpec(variant="hybrid", hmt=True),
    )
    monkeypatch.setattr(
        attention_layer,
        "get_attn_backend_for_role",
        lambda **kwargs: (sage.SageAttention3Backend, spec),
    )
    monkeypatch.setattr(attention_layer, "build_parallel_attention_strategy", lambda **kwargs: NoParallelAttention())
    layer = attention_layer.Attention(num_heads=8, head_size=128, softmax_scale=128**-0.5, causal=False)
    assert isinstance(layer.attention, sage.SageAttention3Impl)
    assert sage.SageAttention3Backend.supports_prefix_kv_slicing is True
    compiled = torch.compile(layer, fullgraph=True, dynamic=True)
    for length, valid_kv in ((128, None), (256, 193), (128, None)):
        q = torch.randn(1, length, 8, 128, device="xpu", dtype=torch.bfloat16)
        k = torch.randn(1, length, 8, 128, device="xpu", dtype=torch.bfloat16)
        v = torch.randn(1, length, 8, 128, device="xpu", dtype=torch.bfloat16)
        metadata = AttentionMetadata(extra={"valid_kv_length": valid_kv}) if valid_kv is not None else None
        if metadata is not None:
            assert metadata.attn_mask is None
        path = layer.resolve_execution_path(ExecutionContext(platform="xpu", require_fullgraph=True), q, k, v, metadata)
        assert path.support.status is SupportStatus.SUPPORTED
        eager = layer(q, k, v, metadata)
        out = compiled(q, k, v, metadata)
        assert out.dtype == torch.bfloat16 and out.is_contiguous() and torch.isfinite(out).all()
        torch.testing.assert_close(out, eager, atol=1e-3, rtol=1e-3)
        if valid_kv is not None:
            mask = (torch.arange(length, device="xpu") < valid_kv)[None, None, None, :]
            ref = _sdpa_reference_nhd(q, k, v, scale=128**-0.5, attn_mask=mask)
            cos_sim = torch.nn.functional.cosine_similarity(eager.float().reshape(-1), ref.reshape(-1), dim=0)
            assert cos_sim.item() > 0.97, f"Low valid_kv_length cosine similarity: {cos_sim.item():.4f}"
