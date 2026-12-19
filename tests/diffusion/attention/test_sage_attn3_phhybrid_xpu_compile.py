# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.attention.backends import sage_attn3 as sage
from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.attention.capabilities import CompilationMode, ExecutionContext, SupportStatus
from vllm_omni.platforms.xpu.platform import XPUOmniPlatform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]

requires_xpu_deepklox_sage_v3_phhybrid = pytest.mark.skipif(
    not torch.xpu.is_available() or not XPUOmniPlatform.is_xe3p() or sage.xpu_deepklox_sageattn_v3_phhybrid is None,
    reason="requires Intel Xe3P XPU and DeepKLOX SageAttention per-head hybrid",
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


def _skip_if_phhybrid_dependency_missing(main_head_method: str, fallback_backend: str) -> None:
    if main_head_method == "v3_pure" and sage.xpu_deepklox_sageattn_v3_pure is None:
        pytest.skip("requires DeepKLOX SageAttention V3 pure-MXFP4")
    if main_head_method == "v3_hybrid" and sage.xpu_deepklox_sageattn_v3_hybrid is None:
        pytest.skip("requires DeepKLOX SageAttention V3 Hybrid")
    if fallback_backend == "mxfp8":
        try:
            import deepklox
        except ImportError:
            pytest.skip("requires DeepKLOX")
        if not hasattr(getattr(deepklox, "_C", None), "sageattn_v2"):
            pytest.skip("requires DeepKLOX SageAttention V2 MXFP8 fallback")


@hardware_test(res={"xpu": "B60"}, num_cards=1)
@requires_xpu_deepklox_sage_v3_phhybrid
@pytest.mark.parametrize(
    ("outlier_heads", "main_head_method"),
    [(0, "fp8"), (1, "fp8"), (1, "v3_pure"), (2, "v3_hybrid")],
)
@pytest.mark.parametrize("fallback_backend", ["bf16", "mxfp8"])
@pytest.mark.parametrize(("outlier_mode", "hmt"), [("k", False), ("qk", True), ("q+k", False)])
def test_real_xpu_deepklox_sage_v3_phhybrid_compile_parity(
    outlier_heads,
    main_head_method,
    fallback_backend,
    outlier_mode,
    hmt,
):
    _skip_if_phhybrid_dependency_missing(main_head_method, fallback_backend)
    torch.manual_seed(42)
    head_size = 128
    num_heads = 4
    impl = sage.SageAttention3Impl(
        num_heads=num_heads,
        head_size=head_size,
        softmax_scale=head_size**-0.5,
        backend_kwargs={
            "sage_variant": "phhybrid",
            "sage_hmt": hmt,
            "sage_bf16_scores": False,
            "sage_outlier_heads": outlier_heads,
            "sage_main_head_method": main_head_method,
            "sage_outlier_mode": outlier_mode,
            "sage_fallback_backend": fallback_backend,
            "sage_qk_rotation": "auto",
            "sage_smooth_v": True,
            "sage_rotation_seed": 42,
        },
    )
    context = ExecutionContext(platform="xpu", require_fullgraph=True)
    compiled = torch.compile(impl.forward_xpu, fullgraph=True, dynamic=True)
    if fallback_backend == "mxfp8":
        shapes = (
            (128, 128, None),
            (128, 160, 128),
            (127, 127, None),
        )
    else:
        shapes = (
            (128, 128, None),
            (192, 256, 193),
            (127, 193, None),
        )
    for q_len, kv_len, valid_kv in shapes:
        # Transposed Q exercises non-packed NHD input packing inside the custom op.
        q = torch.randn(1, num_heads, q_len, head_size, device="xpu", dtype=torch.bfloat16).transpose(1, 2)
        k = torch.randn(1, kv_len, num_heads, head_size, device="xpu", dtype=torch.bfloat16)
        v = torch.randn(1, kv_len, num_heads, head_size, device="xpu", dtype=torch.bfloat16)
        if valid_kv is not None:
            metadata = AttentionMetadata(extra={"valid_kv_length": valid_kv})
        else:
            metadata = AttentionMetadata()
        result = impl.resolve_execution_path(context, q, k, v, metadata)
        assert result.kernel_variant == sage._XPU_DEEPKLOX_SAGE_V3_KERNEL_VARIANTS["phhybrid"]
        assert result.requested_support(context).status is SupportStatus.SUPPORTED
        assert result.compilation_mode is CompilationMode.CUSTOM_OP
        before = [t.clone() for t in (q, k, v)]
        eager = impl.forward_xpu(q, k, v, metadata)
        assert eager.shape == q.shape and eager.dtype == torch.bfloat16 and eager.device == q.device
        assert eager.is_contiguous() and torch.isfinite(eager).all()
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
        assert cos_sim.item() > 0.90, (
            f"Low SageAttention V3 phhybrid cosine similarity ({outlier_heads=}, {main_head_method=}, "
            f"{fallback_backend=}, {outlier_mode=}, {hmt=}): {cos_sim.item():.4f}"
        )
    checks = torch.library.opcheck(
        sage._xpu_deepklox_sage_v3_phhybrid_op.default,
        (
            q,
            k,
            v,
            outlier_heads,
            main_head_method,
            hmt,
            outlier_mode,
            fallback_backend,
            "rh128",
            42,
            True,
            False,
        ),
        test_utils=("test_schema", "test_faketensor"),
    )
    assert all(value == "SUCCESS" for value in checks.values())
