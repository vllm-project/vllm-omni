# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import importlib
import sys
import types
from importlib.machinery import ModuleSpec

import pytest
import torch
from vllm.platforms import current_platform

from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


SAGE_ATTN3_MODULE = "vllm_omni.diffusion.attention.backends.sage_attn3"


def load_sage_attn3_module(monkeypatch: pytest.MonkeyPatch, kernel_impl):
    fake_module = types.ModuleType("sageattn3")
    setattr(fake_module, "sageattn3_blackwell", kernel_impl)
    monkeypatch.setitem(sys.modules, "sageattn3", fake_module)
    monkeypatch.delitem(sys.modules, SAGE_ATTN3_MODULE, raising=False)
    module = importlib.import_module(SAGE_ATTN3_MODULE)
    # These tests exercise the CUDA path even when collected on an Xe3P host.
    monkeypatch.setattr(module, "_is_xpu_xe3p_device", lambda device=None: False)
    return module


def _make_fake_deepklox(
    *,
    with_v3_hybrid: bool = True,
    with_v3_pure: bool = True,
    with_v3_phhybrid: bool = True,
) -> types.ModuleType:
    pkg = types.ModuleType("deepklox")
    pkg.__spec__ = ModuleSpec("deepklox", loader=None)
    c_mod = types.ModuleType("deepklox._C")
    if with_v3_hybrid:
        setattr(pkg, "sageattn_v3_hybrid", lambda *args, **kwargs: None)
        setattr(c_mod, "sageattn_v3_hybrid", lambda *args, **kwargs: None)
    if with_v3_pure:
        setattr(pkg, "sageattn_v3", lambda *args, **kwargs: None)
        setattr(c_mod, "sageattn_v3", lambda *args, **kwargs: None)
    if with_v3_phhybrid:
        setattr(pkg, "sageattn_phhybrid", lambda *args, **kwargs: None)
        setattr(c_mod, "sageattn_phhybrid", lambda *args, **kwargs: None)
    setattr(pkg, "_C", c_mod)
    return pkg


def test_sage_attn3_forward_uses_blackwell_layout(monkeypatch: pytest.MonkeyPatch):
    calls = {}

    def fake_kernel(query, key, value, is_causal=False):
        calls["query_shape"] = query.shape
        calls["is_causal"] = is_causal
        return query + key + value

    backend_module = load_sage_attn3_module(monkeypatch, fake_kernel)
    impl = backend_module.SageAttention3Impl(
        num_heads=4,
        head_size=64,
        softmax_scale=1.0 / 8.0,
        causal=False,
    )

    query = torch.randn(2, 8, 4, 64)
    key = torch.randn(2, 8, 4, 64)
    value = torch.randn(2, 8, 4, 64)

    output = impl.forward_cuda(query, key, value)

    assert calls["query_shape"] == (2, 4, 8, 64)
    assert calls["is_causal"] is False
    expected = (query.transpose(1, 2) + key.transpose(1, 2) + value.transpose(1, 2)).transpose(1, 2)
    assert torch.allclose(output, expected)


def test_sage_attn3_rejects_custom_softmax_scale(monkeypatch: pytest.MonkeyPatch):
    backend_module = load_sage_attn3_module(monkeypatch, lambda *args, **kwargs: None)

    with pytest.raises(ValueError, match="does not expose a custom softmax scale"):
        backend_module.SageAttention3Impl(
            num_heads=4,
            head_size=64,
            softmax_scale=1.0,
            causal=False,
        )


@pytest.mark.skipif(not current_platform.is_cuda(), reason="sage_attn3 tests require CUDA platform")
def test_cuda_platform_selects_sage_attn3_alias(monkeypatch: pytest.MonkeyPatch):
    from vllm.platforms.interface import DeviceCapability

    from vllm_omni.diffusion.attention.backends.registry import DiffusionAttentionBackendEnum
    from vllm_omni.diffusion.envs import PACKAGES_CHECKER
    from vllm_omni.platforms.cuda import platform as cuda_platform_module
    from vllm_omni.platforms.cuda.platform import CudaOmniPlatform

    original_import_module = importlib.import_module

    monkeypatch.setattr(
        CudaOmniPlatform,
        "get_device_capability",
        classmethod(lambda cls, device_id=0: DeviceCapability(10, 0)),
    )
    monkeypatch.setattr(PACKAGES_CHECKER, "get_packages_info", lambda: {"has_flash_attn": False})
    monkeypatch.setattr(
        cuda_platform_module.importlib,
        "import_module",
        lambda module_name: object() if module_name == "sageattn3" else original_import_module(module_name),
    )

    backend_path = CudaOmniPlatform.get_diffusion_attn_backend_cls("SAGE_ATTN_3", head_size=64)

    assert backend_path == DiffusionAttentionBackendEnum.SAGE_ATTN_3.get_path()


@pytest.mark.skipif(not current_platform.is_cuda(), reason="sage_attn3 tests require CUDA platform")
@pytest.mark.parametrize("head_size", [32, 320])
def test_cuda_platform_rejects_explicit_sage_attn3_unsupported_head_size(
    monkeypatch: pytest.MonkeyPatch, head_size: int
):
    from vllm.platforms.interface import DeviceCapability

    from vllm_omni.diffusion.envs import PACKAGES_CHECKER
    from vllm_omni.platforms.cuda import platform as cuda_platform_module
    from vllm_omni.platforms.cuda.platform import CudaOmniPlatform

    original_import_module = importlib.import_module

    monkeypatch.setattr(
        CudaOmniPlatform,
        "get_device_capability",
        classmethod(lambda cls, device_id=0: DeviceCapability(10, 0)),
    )
    monkeypatch.setattr(PACKAGES_CHECKER, "get_packages_info", lambda: {"has_flash_attn": False})
    monkeypatch.setattr(
        cuda_platform_module.importlib,
        "import_module",
        lambda module_name: object() if module_name == "sageattn3" else original_import_module(module_name),
    )
    load_sage_attn3_module(monkeypatch, lambda *args, **kwargs: None)

    with pytest.raises(ValueError, match=f"head_size={head_size} is unsupported"):
        CudaOmniPlatform.get_diffusion_attn_backend_cls("SAGE_ATTN_3", head_size=head_size)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="sage_attn3 tests require CUDA platform")
def test_cuda_platform_rejects_explicit_sage_attn3_on_unsupported_gpu(monkeypatch: pytest.MonkeyPatch):
    from vllm.platforms.interface import DeviceCapability

    from vllm_omni.diffusion.envs import PACKAGES_CHECKER
    from vllm_omni.platforms.cuda.platform import CudaOmniPlatform

    monkeypatch.setattr(
        CudaOmniPlatform,
        "get_device_capability",
        classmethod(lambda cls, device_id=0: DeviceCapability(9, 0)),
    )
    monkeypatch.setattr(PACKAGES_CHECKER, "get_packages_info", lambda: {"has_flash_attn": False})

    with pytest.raises(ValueError, match="explicitly selected"):
        CudaOmniPlatform.get_diffusion_attn_backend_cls("SAGE_ATTN_3", head_size=64)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="sage_attn3 tests require CUDA platform")
def test_cuda_platform_rejects_missing_explicit_sage_attn3(monkeypatch: pytest.MonkeyPatch):
    from vllm.platforms.interface import DeviceCapability

    from vllm_omni.diffusion.envs import PACKAGES_CHECKER
    from vllm_omni.platforms.cuda import platform as cuda_platform_module
    from vllm_omni.platforms.cuda.platform import CudaOmniPlatform

    original_import_module = importlib.import_module

    monkeypatch.setattr(
        CudaOmniPlatform,
        "get_device_capability",
        classmethod(lambda cls, device_id=0: DeviceCapability(10, 0)),
    )
    monkeypatch.setattr(PACKAGES_CHECKER, "get_packages_info", lambda: {"has_flash_attn": False})

    def _missing_sageattn3(module_name):
        if module_name == "sageattn3":
            raise ImportError("sageattn3 not installed")
        return original_import_module(module_name)

    monkeypatch.setattr(cuda_platform_module.importlib, "import_module", _missing_sageattn3)

    with pytest.raises(ImportError, match="explicitly selected"):
        CudaOmniPlatform.get_diffusion_attn_backend_cls("SAGE_ATTN_3", head_size=64)


@pytest.mark.parametrize("length", [1, 17])
def test_sage3_custom_op_owns_mutated_key(monkeypatch, length):
    def kernel(q, k, v, is_causal=False):
        k.sub_(k.mean(dim=-2, keepdim=True))
        # Exercise a noncontiguous vendor output as well as in-place K centering.
        return (q + k + v).transpose(-1, -2).contiguous().transpose(-1, -2)

    module = load_sage_attn3_module(monkeypatch, kernel)
    q = torch.randn(1, 1, length, 64)
    op = module._sageattn3_blackwell_op.default
    checks = torch.library.opcheck(op, (q, q, q, False), test_utils=("test_schema", "test_faketensor"))
    assert all(result == "SUCCESS" for result in checks.values())
    # The custom op takes HND; the forward method takes NHD.
    q = q.transpose(1, 2)
    original = q.clone()
    impl = module.SageAttention3Impl(1, 64, 0.125)
    torch.compiler.reset()
    try:
        compiled = torch.compile(impl.forward_cuda, fullgraph=True, dynamic=True)
        for _ in range(2):
            out = compiled(q, q, q)
            torch.testing.assert_close(out, impl.forward_cuda(q, q, q))
            assert out.is_contiguous()
            torch.testing.assert_close(q, original, atol=0, rtol=0)
    finally:
        torch.compiler.reset()


def test_sage3_contract_does_not_inherit_sage2_verification(monkeypatch):
    from vllm_omni.diffusion.attention.capabilities import ExecutionContext, SupportStatus

    module = load_sage_attn3_module(monkeypatch, lambda q, k, v, **kw: q + k + v)
    context = ExecutionContext(platform="cuda", kernel_variant="sage_sm90", require_fullgraph=True)
    impl = module.SageAttention3Impl(1, 64, 0.125)
    q = torch.randn(1, 17, 1, 64)
    for result in (
        module.SageAttention3Backend.resolve_capabilities(context),
        impl.resolve_execution_path(context, q, q, q, None),
    ):
        assert result.backend == "SAGE_ATTN_3"
        assert result.kernel_variant is None
        assert result.support.status is SupportStatus.UNMIGRATED
        assert result.requested_support(context).status is not SupportStatus.SUPPORTED


@pytest.mark.parametrize("variant", ["sage3_sm90", "sage3_sm100", "sage3_sm103", "sage3_sm120", "sage3_sm121"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("head_size", [64, 128])
def test_sage3_verified_device_scope(monkeypatch, variant, dtype, head_size):
    from vllm_omni.diffusion.attention.capabilities import CompilationMode, ExecutionContext, SupportStatus

    module = load_sage_attn3_module(monkeypatch, lambda q, k, v, **kw: q + k + v)
    monkeypatch.setattr(module, "_sage3_kernel_variant", lambda q: variant)
    impl = module.SageAttention3Impl(2, head_size, head_size**-0.5)
    q = torch.randn(1, 17, 2, head_size, dtype=dtype)
    context = ExecutionContext(platform="cuda", require_fullgraph=True)
    result = impl.resolve_execution_path(context, q, q, q, None)
    assert result.kernel_variant == variant
    expected = SupportStatus.SUPPORTED if variant == "sage3_sm120" else SupportStatus.UNMIGRATED
    assert result.support.status is expected
    if expected is SupportStatus.SUPPORTED:
        assert result.compilation_mode is CompilationMode.CUSTOM_OP
        assert result.requested_support(context).status is SupportStatus.SUPPORTED


@pytest.mark.parametrize(
    "case",
    [
        "packed",
        "piecewise",
        "paged",
        "parallel",
        "hsdp",
        "kv_quant",
        "head256",
        "causal_cross",
        "dtype",
        "shape",
    ],
)
def test_sage3_unverified_and_invalid_paths(monkeypatch, case):
    from vllm_omni.diffusion.attention.capabilities import (
        ExecutionContext,
        OuterBoundary,
        ParallelStrategy,
        SupportStatus,
    )

    module = load_sage_attn3_module(monkeypatch, lambda q, k, v, **kw: q + k + v)
    monkeypatch.setattr(module, "_sage3_kernel_variant", lambda q: "sage3_sm120")
    head = 256 if case == "head256" else 64
    impl = module.SageAttention3Impl(2, head, head**-0.5, causal=case == "causal_cross")
    q, k, v = (torch.randn(1, 17, 2, head, dtype=torch.bfloat16) for _ in range(3))
    context = ExecutionContext(
        platform="cuda",
        paged_kv=case == "paged",
        parallel_strategy=ParallelStrategy.ULYSSES if case == "parallel" else ParallelStrategy.NONE,
        outer_boundaries=frozenset({OuterBoundary.HSDP}) if case == "hsdp" else frozenset(),
    )
    metadata = None
    if case == "packed":
        metadata = AttentionMetadata(extra={"cu_seqlens_q": torch.tensor([0, 17])})
    elif case == "piecewise":
        metadata = AttentionMetadata(full_attn_spans=[[(0, 17)]])
    elif case == "kv_quant":
        metadata = AttentionMetadata(extra={"kv_cache_dtype": "fp8"})
    elif case == "causal_cross":
        k, v = k[:, :12], v[:, :12]
    elif case == "dtype":
        k = k.float()
    elif case == "shape":
        v = v[:, :12]
    result = impl.resolve_execution_path(context, q, k, v, metadata)
    expected = SupportStatus.UNSUPPORTED if case in ("dtype", "shape") else SupportStatus.UNMIGRATED
    assert result.support.status is expected


@pytest.mark.parametrize("variant", [None, "sage3_sm90", "sage3_sm100", "sage3_sm120", "sage3_sm121"])
@pytest.mark.parametrize("kv_heads", [1, 2, 3])
def test_sage3_capabilities_reject_head_mismatch_before_variant_gate(monkeypatch, variant, kv_heads):
    from vllm_omni.diffusion.attention.capabilities import ExecutionContext, SupportStatus

    def kernel(*args, **kwargs):
        raise AssertionError("Capability resolution must not invoke the kernel")

    module = load_sage_attn3_module(monkeypatch, kernel)
    monkeypatch.setattr(module, "_sage3_kernel_variant", lambda q: variant)
    impl = module.SageAttention3Impl(4, 64, 0.125)
    q = torch.empty(1, 17, 4, 64, dtype=torch.bfloat16)
    k = v = torch.empty(1, 17, kv_heads, 64, dtype=torch.bfloat16)
    context = ExecutionContext(platform="cuda" if variant else "cpu")

    result = impl.resolve_execution_path(context, q, k, v, None)

    assert result.support.status is SupportStatus.UNSUPPORTED
    assert "does not support GQA/MQA" in result.support.reason
    assert f"q_heads=4, kv_heads={kv_heads}" in result.support.reason
    assert result.requested_support(context).status is SupportStatus.UNSUPPORTED
    error = ValueError if kv_heads == 3 else NotImplementedError
    with pytest.raises(error, match="GQA/MQA"):
        impl.forward_cuda(q, k, v)


@pytest.mark.parametrize("variant", [None, "sage3_sm100", "sage3_sm120", "sage3_sm121"])
@pytest.mark.parametrize("head_size,runtime_head_size", [(64, 128), (128, 64), (64, 256)])
def test_sage3_rejects_runtime_scale_mismatch(monkeypatch, variant, head_size, runtime_head_size):
    from vllm_omni.diffusion.attention.capabilities import ExecutionContext, SupportStatus

    def kernel(*args, **kwargs):
        raise AssertionError("Sage3 must reject a scale mismatch before invoking the kernel")

    module = load_sage_attn3_module(monkeypatch, kernel)
    monkeypatch.setattr(module, "_sage3_kernel_variant", lambda q: variant)
    scale = head_size**-0.5
    impl = module.SageAttention3Impl(2, head_size, scale)
    q = torch.empty(1, 17, 2, runtime_head_size, dtype=torch.bfloat16)
    context = ExecutionContext(platform="cuda" if variant else "cpu")
    reason = f"SAGE_ATTN_3: softmax_scale {scale} does not match head dim {runtime_head_size}."

    result = impl.resolve_execution_path(context, q, q, q, None)

    assert result.support.status is SupportStatus.UNSUPPORTED
    assert result.support.reason == reason
    assert result.requested_support(context).status is SupportStatus.UNSUPPORTED
    with pytest.raises(ValueError) as exc_info:
        impl.forward_cuda(q, q, q)
    assert str(exc_info.value) == reason


@pytest.mark.parametrize("variant", [None, "sage3_sm100", "sage3_sm120", "sage3_sm121"])
@pytest.mark.parametrize("dropout_p", [0.1, 1.0])
def test_sage3_rejects_dropout_before_variant_gate_and_kernel(monkeypatch, variant, dropout_p):
    from vllm_omni.diffusion.attention.capabilities import ExecutionContext, SupportStatus

    def kernel(*args, **kwargs):
        raise AssertionError("Sage3 must reject dropout before invoking the kernel")

    module = load_sage_attn3_module(monkeypatch, kernel)
    monkeypatch.setattr(module, "_sage3_kernel_variant", lambda q: variant)
    impl = module.SageAttention3Impl(2, 64, 0.125, dropout_p=dropout_p)
    q = torch.empty(1, 17, 2, 64, dtype=torch.bfloat16)
    context = ExecutionContext(platform="cuda" if variant else "cpu")
    reason = f"SAGE_ATTN_3: does not support dropout (dropout_p={dropout_p})."

    result = impl.resolve_execution_path(context, q, q, q, None)

    assert result.support.status is SupportStatus.UNSUPPORTED
    assert result.support.reason == reason
    assert result.requested_support(context).status is SupportStatus.UNSUPPORTED
    with pytest.raises(ValueError) as exc_info:
        impl.forward_cuda(q, q, q)
    assert str(exc_info.value) == reason


@pytest.mark.parametrize("variant", [None, "sage3_sm100", "sage3_sm120", "sage3_sm121"])
def test_sage3_mask_inspection_returns_unsupported(monkeypatch, variant):
    from vllm_omni.diffusion.attention.capabilities import ExecutionContext, SupportStatus

    def kernel(*args, **kwargs):
        raise AssertionError("Sage3 must reject masks before invoking the kernel")

    module = load_sage_attn3_module(monkeypatch, kernel)
    monkeypatch.setattr(module, "_sage3_kernel_variant", lambda q: variant)
    impl = module.SageAttention3Impl(2, 64, 0.125)
    q = torch.empty(1, 12, 2, 64, dtype=torch.bfloat16)
    metadata = AttentionMetadata(attn_mask=torch.tensor([[True] * 8 + [False] * 4]))
    context = ExecutionContext(platform="cuda" if variant else "cpu")

    result = impl.resolve_execution_path(context, q, q, q, metadata)

    assert result.support.status is SupportStatus.UNSUPPORTED
    assert result.support.reason == "SAGE_ATTN_3: attn_mask is not supported"
    assert result.requested_support(context).status is SupportStatus.UNSUPPORTED
    with pytest.raises(ValueError, match="does not support attn_mask"):
        impl.forward_cuda(q, q, q, metadata)


@pytest.fixture
def sage_attn3_xpu(monkeypatch: pytest.MonkeyPatch):
    from vllm_omni.platforms import current_omni_platform

    monkeypatch.setattr(current_omni_platform, "is_xpu", lambda: False)
    monkeypatch.setattr(current_omni_platform, "is_cuda", lambda: False)
    monkeypatch.setitem(sys.modules, "sageattn3", None)
    pkg = _make_fake_deepklox(with_v3_hybrid=True, with_v3_pure=True, with_v3_phhybrid=True)
    monkeypatch.setitem(sys.modules, "deepklox", pkg)
    monkeypatch.delitem(sys.modules, SAGE_ATTN3_MODULE, raising=False)
    module = importlib.import_module(SAGE_ATTN3_MODULE)
    monkeypatch.setattr(module, "xpu_deepklox_sageattn_v3_hybrid", getattr(pkg, "sageattn_v3_hybrid"))
    monkeypatch.setattr(module, "xpu_deepklox_sageattn_v3_pure", getattr(pkg, "sageattn_v3"))
    monkeypatch.setattr(module, "xpu_deepklox_sageattn_v3_phhybrid", getattr(pkg, "sageattn_phhybrid"))
    monkeypatch.setattr(module, "_is_xpu_xe3p_device", lambda device=None: True)
    monkeypatch.setattr(
        module,
        "_sage3_xpu_kernel_variant",
        lambda query, variant="hybrid": module._XPU_DEEPKLOX_SAGE_V3_KERNEL_VARIANTS[variant],
    )
    monkeypatch.setattr(
        module.SageAttention3Impl,
        "_should_use_xpu_deepklox",
        lambda self, query: self._xpu_is_xe3p,
    )
    yield module, pkg
    sys.modules.pop(SAGE_ATTN3_MODULE, None)


def _reference_attention_nhd_bf16(q, k, v, *, scale, attn_mask=None):
    out = torch.nn.functional.scaled_dot_product_attention(
        q.float().transpose(1, 2),
        k.float().transpose(1, 2),
        v.float().transpose(1, 2),
        attn_mask=attn_mask,
        is_causal=False,
        scale=scale,
    )
    return out.transpose(1, 2).to(torch.bfloat16)


def test_sage3_xpu_backend_contract(sage_attn3_xpu):
    from vllm_omni.diffusion.attention.contracts import validate_strategy_attention
    from vllm_omni.diffusion.data import AttentionSpec, SageAttnSpec

    module, _ = sage_attn3_xpu
    backend = module.SageAttention3Backend
    assert backend.strategy_capabilities is not None
    assert backend.strategy_capabilities.local_execution is True
    assert backend.supports_prefix_kv_slicing is True
    assert backend.supported_platforms == ("cuda", "xpu")
    spec = AttentionSpec(backend="SAGE_ATTN_3", sage=SageAttnSpec(variant="hybrid", hmt=True))
    validate_strategy_attention(spec, backend)
    pure_spec = AttentionSpec(
        backend="SAGE_ATTN_3",
        sage=SageAttnSpec(variant="pure", hmt=True, bf16_scores=True),
    )
    validate_strategy_attention(pure_spec, backend)
    phhybrid_spec = AttentionSpec(
        backend="SAGE_ATTN_3",
        sage=SageAttnSpec(
            variant="phhybrid",
            hmt=True,
            bf16_scores=True,
            outlier_heads=2,
            main_head_method="v3_hybrid",
            outlier_mode="q+k",
            fallback_backend="mxfp8",
        ),
    )
    validate_strategy_attention(phhybrid_spec, backend)


def test_sage3_xpu_parses_variant_and_hmt(sage_attn3_xpu):
    module, _ = sage_attn3_xpu
    impl = module.SageAttention3Impl(4, 128, 128**-0.5, backend_kwargs={"sage_variant": "HYBRID", "sage_hmt": True})
    assert impl.variant == "hybrid"
    assert impl.hmt is True
    assert impl.bf16_scores is False

    default_impl = module.SageAttention3Impl(4, 128, 128**-0.5)
    assert default_impl.variant == "hybrid"
    assert default_impl.hmt is False
    assert default_impl.bf16_scores is False


def test_sage3_xpu_parses_pure_variant_and_bf16_scores(sage_attn3_xpu):
    module, _ = sage_attn3_xpu
    impl = module.SageAttention3Impl(
        4,
        128,
        128**-0.5,
        backend_kwargs={"sage_variant": "PURE", "sage_hmt": True, "sage_bf16_scores": True},
    )
    assert impl.variant == "pure"
    assert impl.hmt is True
    assert impl.bf16_scores is True

    default_pure = module.SageAttention3Impl(4, 128, 128**-0.5, backend_kwargs={"sage_variant": "pure"})
    assert default_pure.bf16_scores is False


def test_sage3_xpu_parses_phhybrid_variant_and_fields(sage_attn3_xpu):
    module, _ = sage_attn3_xpu
    impl = module.SageAttention3Impl(
        4,
        128,
        128**-0.5,
        backend_kwargs={
            "sage_variant": "PHHYBRID",
            "sage_hmt": True,
            "sage_bf16_scores": True,
            "sage_outlier_heads": 2,
            "sage_main_head_method": "V3_HYBRID",
            "sage_outlier_mode": "Q+K",
            "sage_fallback_backend": "MXFP8",
            "sage_qk_rotation": "NONE",
            "sage_smooth_v": False,
            "sage_rotation_seed": 7,
        },
    )
    assert impl.variant == "phhybrid"
    assert impl.hmt is True
    assert impl.bf16_scores is True
    assert impl.outlier_heads == 2
    assert impl.main_head_method == "v3_hybrid"
    assert impl.outlier_mode == "q+k"
    assert impl.fallback_backend == "mxfp8"
    assert impl.qk_rotation == "none"
    assert impl.smooth_v is False
    assert impl.rotation_seed == 7

    defaults = module.SageAttention3Impl(4, 128, 128**-0.5, backend_kwargs={"sage_variant": "phhybrid"})
    assert defaults.outlier_heads == 1
    assert defaults.main_head_method == "fp8"
    assert defaults.outlier_mode == "k"
    assert defaults.fallback_backend == "bf16"
    assert defaults.qk_rotation == "auto"
    assert defaults.smooth_v is True
    assert defaults.rotation_seed == 42


@pytest.mark.parametrize("outlier_heads", [-1, True, False, "1", 1.5, None])
def test_sage3_xpu_rejects_invalid_phhybrid_outlier_heads(sage_attn3_xpu, outlier_heads):
    module, _ = sage_attn3_xpu
    with pytest.raises(ValueError, match="sage_outlier_heads must be a non-negative integer"):
        module.SageAttention3Impl(
            4,
            128,
            128**-0.5,
            backend_kwargs={"sage_variant": "phhybrid", "sage_outlier_heads": outlier_heads},
        )


@pytest.mark.parametrize("main_head_method", ["bf16", "v3", "unknown", 1, None])
def test_sage3_xpu_rejects_invalid_phhybrid_main_head_method(sage_attn3_xpu, main_head_method):
    module, _ = sage_attn3_xpu
    with pytest.raises(ValueError, match="sage_main_head_method"):
        module.SageAttention3Impl(
            4,
            128,
            128**-0.5,
            backend_kwargs={"sage_variant": "phhybrid", "sage_main_head_method": main_head_method},
        )


@pytest.mark.parametrize("outlier_mode", ["a", "qk+q", "", 1, None])
def test_sage3_xpu_rejects_invalid_phhybrid_outlier_mode(sage_attn3_xpu, outlier_mode):
    module, _ = sage_attn3_xpu
    with pytest.raises(ValueError, match="sage_outlier_mode"):
        module.SageAttention3Impl(
            4,
            128,
            128**-0.5,
            backend_kwargs={"sage_variant": "phhybrid", "sage_outlier_mode": outlier_mode},
        )


@pytest.mark.parametrize("fallback_backend", ["fp8", "bf16_mxfp8", "", 1, None])
def test_sage3_xpu_rejects_invalid_phhybrid_fallback_backend(sage_attn3_xpu, fallback_backend):
    module, _ = sage_attn3_xpu
    with pytest.raises(ValueError, match="sage_fallback_backend"):
        module.SageAttention3Impl(
            4,
            128,
            128**-0.5,
            backend_kwargs={"sage_variant": "phhybrid", "sage_fallback_backend": fallback_backend},
        )


@pytest.mark.parametrize("qk_rotation", ["fp8", "", 1, None])
def test_sage3_xpu_rejects_invalid_phhybrid_qk_rotation(sage_attn3_xpu, qk_rotation):
    module, _ = sage_attn3_xpu
    with pytest.raises(ValueError, match="sage_qk_rotation"):
        module.SageAttention3Impl(
            4,
            128,
            128**-0.5,
            backend_kwargs={"sage_variant": "phhybrid", "sage_qk_rotation": qk_rotation},
        )


@pytest.mark.parametrize("smooth_v", ["true", 1, None])
def test_sage3_xpu_rejects_invalid_phhybrid_smooth_v(sage_attn3_xpu, smooth_v):
    module, _ = sage_attn3_xpu
    with pytest.raises(ValueError, match="sage_smooth_v must be a boolean"):
        module.SageAttention3Impl(
            4,
            128,
            128**-0.5,
            backend_kwargs={"sage_variant": "phhybrid", "sage_smooth_v": smooth_v},
        )


@pytest.mark.parametrize("rotation_seed", [True, "42", 1.5, None])
def test_sage3_xpu_rejects_invalid_phhybrid_rotation_seed(sage_attn3_xpu, rotation_seed):
    module, _ = sage_attn3_xpu
    with pytest.raises(ValueError, match="sage_rotation_seed must be an integer"):
        module.SageAttention3Impl(
            4,
            128,
            128**-0.5,
            backend_kwargs={"sage_variant": "phhybrid", "sage_rotation_seed": rotation_seed},
        )


@pytest.mark.parametrize("variant", ["unknown", "", 123, None])
def test_sage3_xpu_rejects_unsupported_variants(sage_attn3_xpu, variant):
    module, _ = sage_attn3_xpu
    with pytest.raises(ValueError, match="unsupported sage_variant"):
        module.SageAttention3Impl(4, 128, 128**-0.5, backend_kwargs={"sage_variant": variant})


@pytest.mark.parametrize("hmt", ["true", 1, None])
def test_sage3_xpu_rejects_invalid_hmt(sage_attn3_xpu, hmt):
    module, _ = sage_attn3_xpu
    with pytest.raises(ValueError, match="sage_hmt must be a boolean"):
        module.SageAttention3Impl(4, 128, 128**-0.5, backend_kwargs={"sage_hmt": hmt})


@pytest.mark.parametrize("bf16_scores", ["true", 1, None])
def test_sage3_xpu_rejects_invalid_bf16_scores(sage_attn3_xpu, bf16_scores):
    module, _ = sage_attn3_xpu
    with pytest.raises(ValueError, match="sage_bf16_scores must be a boolean"):
        module.SageAttention3Impl(
            4,
            128,
            128**-0.5,
            backend_kwargs={"sage_variant": "pure", "sage_bf16_scores": bf16_scores},
        )


@pytest.mark.parametrize(
    ("variant", "head_size"),
    [("hybrid", 128), ("hybrid", 256), ("pure", 128), ("phhybrid", 128)],
)
def test_sage3_xpu_accepts_variant_head_sizes_in_init(sage_attn3_xpu, variant, head_size):
    module, _ = sage_attn3_xpu
    impl = module.SageAttention3Impl(
        4,
        head_size,
        head_size**-0.5,
        backend_kwargs={"sage_variant": variant},
    )
    assert impl.variant == variant


@pytest.mark.parametrize(
    ("variant", "head_size"),
    [("hybrid", 64), ("hybrid", 512), ("pure", 64), ("pure", 256), ("phhybrid", 64), ("phhybrid", 256)],
)
def test_sage3_xpu_rejects_variant_incompatible_head_size_in_init(sage_attn3_xpu, variant, head_size):
    module, _ = sage_attn3_xpu
    with pytest.raises(ValueError, match="supports head dimensions"):
        module.SageAttention3Impl(
            4,
            head_size,
            head_size**-0.5,
            backend_kwargs={"sage_variant": variant},
        )


@pytest.mark.parametrize(
    ("variant", "attr", "symbol"),
    [
        ("hybrid", "xpu_deepklox_sageattn_v3_hybrid", "sageattn_v3_hybrid"),
        ("pure", "xpu_deepklox_sageattn_v3_pure", "sageattn_v3"),
        ("phhybrid", "xpu_deepklox_sageattn_v3_phhybrid", "sageattn_phhybrid"),
    ],
)
def test_sage3_xpu_init_fails_fast_when_variant_kernel_missing(sage_attn3_xpu, monkeypatch, variant, attr, symbol):
    module, _ = sage_attn3_xpu
    monkeypatch.setattr(module, attr, None)
    with pytest.raises(ImportError, match=rf"\({symbol}\)"):
        module.SageAttention3Impl(4, 128, 128**-0.5, backend_kwargs={"sage_variant": variant})


def test_sage3_xpu_pure_only_build_allows_pure_and_rejects_default_hybrid(sage_attn3_xpu, monkeypatch):
    module, _ = sage_attn3_xpu
    monkeypatch.setattr(module, "xpu_deepklox_sageattn_v3_hybrid", None)

    impl = module.SageAttention3Impl(4, 128, 128**-0.5, backend_kwargs={"sage_variant": "pure"})

    assert impl.variant == "pure"
    with pytest.raises(ImportError, match=r"\(sageattn_v3_hybrid\)"):
        module.SageAttention3Impl(4, 128, 128**-0.5)


def test_sage3_xpu_phhybrid_only_build_allows_phhybrid_and_rejects_default_hybrid(sage_attn3_xpu, monkeypatch):
    module, _ = sage_attn3_xpu
    monkeypatch.setattr(module, "xpu_deepklox_sageattn_v3_hybrid", None)
    monkeypatch.setattr(module, "xpu_deepklox_sageattn_v3_pure", None)

    impl = module.SageAttention3Impl(4, 128, 128**-0.5, backend_kwargs={"sage_variant": "phhybrid"})

    assert impl.variant == "phhybrid"
    with pytest.raises(ImportError, match=r"\(sageattn_v3_hybrid\)"):
        module.SageAttention3Impl(4, 128, 128**-0.5)


def test_sage3_xpu_phhybrid_missing_kernel_reports_build_hint(sage_attn3_xpu, monkeypatch):
    module, _ = sage_attn3_xpu
    monkeypatch.setattr(module, "xpu_deepklox_sageattn_v3_phhybrid", None)

    with pytest.raises(ImportError) as exc_info:
        module.SageAttention3Impl(4, 128, 128**-0.5, backend_kwargs={"sage_variant": "phhybrid"})

    message = str(exc_info.value)
    assert "DEEPKLOX_SAGEATTN_PHYBRID=1" in message
    assert "DEEPKLOX_SAGEATTN_V2=1" in message
    assert "DEEPKLOX_SAGEATTN_V3" in message


def test_sage3_xpu_caches_xe3p_in_init_and_forward_does_not_query(sage_attn3_xpu, monkeypatch):
    module, pkg = sage_attn3_xpu
    queries = []

    def _record_device(device=None):
        queries.append(device)
        return True

    monkeypatch.setattr(module, "_is_xpu_xe3p_device", _record_device)
    setattr(pkg, "sageattn_v3_hybrid", lambda q, k, v, **kwargs: torch.zeros_like(q))
    impl = module.SageAttention3Impl(4, 128, 128**-0.5)
    assert impl._xpu_is_xe3p is True
    assert queries == [None]

    platform = module.current_omni_platform
    monkeypatch.setattr(platform, "is_xpu", lambda: pytest.fail("forward queried platform"))
    monkeypatch.setattr(platform, "is_xe3p", lambda *args, **kwargs: pytest.fail("forward queried Xe3P"), raising=False)
    q, k, v = (torch.randn(1, 8, 4, 128, dtype=torch.bfloat16) for _ in range(3))

    out = impl.forward_xpu(q, k, v)

    assert out.shape == q.shape and out.dtype == torch.bfloat16
    assert queries == [None]


@pytest.mark.parametrize(("head_size", "hmt"), [(128, False), (128, True), (256, False)])
def test_sage3_xpu_v3_hybrid_dispatch_compile_and_opcheck(sage_attn3_xpu, tmp_path, head_size, hmt):
    module, pkg = sage_attn3_xpu
    marker = tmp_path / "v3_hybrid_kernel"
    marker.write_text("loaded")
    calls = []

    def kernel(q, k, v, *, tensor_layout, return_lse, valid_kv_len, hmt):
        assert marker.read_text() == "loaded"
        assert tensor_layout == "NHD"
        assert return_lse is False
        assert q.dtype == k.dtype == v.dtype == torch.bfloat16
        for tensor in (q, k, v):
            assert tensor.stride(-1) == 1
            assert tensor.data_ptr() % 8 == 0
            for dim in range(tensor.ndim - 1):
                if tensor.shape[dim] > 1:
                    assert (tensor.stride(dim) * 2) % 8 == 0
        calls.append((q.shape, k.shape, v.shape, valid_kv_len, hmt))
        return _reference_attention_nhd_bf16(q, k, v, scale=head_size**-0.5)

    setattr(pkg, "sageattn_v3_hybrid", kernel)
    impl = module.SageAttention3Impl(
        num_heads=4,
        head_size=head_size,
        softmax_scale=head_size**-0.5,
        backend_kwargs={"sage_variant": "hybrid", "sage_hmt": hmt},
    )
    # Transposed Q and a B=1 sliced K/V view exercise aligned non-canonical
    # strides with Sq != Skv.
    q = torch.randn(1, 4, 5, head_size, dtype=torch.bfloat16).transpose(1, 2)
    k = torch.randn(1, 12, 4, head_size, dtype=torch.bfloat16)[:, :8]
    v = torch.randn(1, 12, 4, head_size, dtype=torch.bfloat16)[:, :8]
    before = [t.clone() for t in (q, k, v)]

    eager = impl.forward_xpu(q, k, v)
    torch.compiler.reset()
    try:
        compiled = torch.compile(impl.forward_xpu, fullgraph=True)
        actual = compiled(q, k, v)
    finally:
        torch.compiler.reset()

    assert actual.shape == q.shape
    assert actual.dtype == torch.bfloat16
    assert actual.is_contiguous()
    torch.testing.assert_close(actual, eager, atol=1e-3, rtol=1e-3)
    assert calls == [(q.shape, k.shape, v.shape, None, hmt)] * 2
    for current, original in zip((q, k, v), before):
        torch.testing.assert_close(current, original, atol=0, rtol=0)

    if head_size == 128 and not hmt:
        checks = torch.library.opcheck(
            module._xpu_deepklox_sage_v3_hybrid_op.default,
            (q, k, v, -1, hmt),
            test_utils=("test_schema", "test_faketensor"),
        )
        assert all(value == "SUCCESS" for value in checks.values())


def test_sage3_xpu_valid_kv_length_uses_native_arg_without_slicing(sage_attn3_xpu):
    module, pkg = sage_attn3_xpu
    seen = []

    def kernel(q, k, v, *, tensor_layout, return_lse, valid_kv_len, hmt):
        seen.append((q.shape, k.shape, v.shape, valid_kv_len, hmt))
        mask = (torch.arange(k.shape[1]) < valid_kv_len)[None, None, None, :]
        return _reference_attention_nhd_bf16(q, k, v, scale=128**-0.5, attn_mask=mask)

    setattr(pkg, "sageattn_v3_hybrid", kernel)
    torch.manual_seed(0)
    q = torch.randn(1, 5, 4, 128, dtype=torch.bfloat16)
    k = torch.randn(1, 12, 4, 128, dtype=torch.bfloat16)
    v = torch.randn(1, 12, 4, 128, dtype=torch.bfloat16)
    impl = module.SageAttention3Impl(4, 128, 128**-0.5)
    metadata = AttentionMetadata(extra={"valid_kv_length": 9})

    output = impl.forward_xpu(q, k, v, metadata)
    torch.compiler.reset()
    try:
        compiled = torch.compile(impl.forward_xpu, fullgraph=True)
        actual = compiled(q, k, v, metadata)
    finally:
        torch.compiler.reset()

    expected_call = (q.shape, k.shape, v.shape, 9, False)
    assert seen == [expected_call, expected_call]
    torch.testing.assert_close(actual, output, atol=1e-3, rtol=1e-3)
    mask = (torch.arange(12) < 9)[None, None, None, :]
    expected = _reference_attention_nhd_bf16(q, k, v, scale=128**-0.5, attn_mask=mask)
    torch.testing.assert_close(output, expected, atol=1e-3, rtol=1e-3)


def test_sage3_xpu_valid_kv_length_equal_to_kv_len_is_unset(sage_attn3_xpu):
    module, pkg = sage_attn3_xpu
    seen = []

    def kernel(q, k, v, *, tensor_layout, return_lse, valid_kv_len, hmt):
        seen.append(valid_kv_len)
        return _reference_attention_nhd_bf16(q, k, v, scale=128**-0.5)

    setattr(pkg, "sageattn_v3_hybrid", kernel)
    impl = module.SageAttention3Impl(4, 128, 128**-0.5)
    q, k, v = (torch.randn(1, 8, 4, 128, dtype=torch.bfloat16) for _ in range(3))

    impl.forward_xpu(q, k, v, AttentionMetadata(extra={"valid_kv_length": 8}))
    impl.forward_xpu(q, k, v)

    assert seen == [None, None]


@pytest.mark.parametrize("variant", ["hybrid", "pure"])
@pytest.mark.parametrize("valid_kv_length", [True, "9", 1.5, 0, -1, 13])
def test_sage3_xpu_rejects_invalid_valid_kv_length(sage_attn3_xpu, variant, valid_kv_length):
    from vllm_omni.diffusion.attention.capabilities import ExecutionContext, SupportStatus

    module, _ = sage_attn3_xpu
    impl = module.SageAttention3Impl(4, 128, 128**-0.5, backend_kwargs={"sage_variant": variant})
    q, k, v = (torch.randn(1, 12, 4, 128, dtype=torch.bfloat16) for _ in range(3))
    metadata = AttentionMetadata(extra={"valid_kv_length": valid_kv_length})

    result = impl.resolve_execution_path(ExecutionContext(platform="xpu"), q, k, v, metadata)
    assert result.support.status is SupportStatus.UNSUPPORTED
    assert "valid_kv_length" in result.support.reason
    with pytest.raises(ValueError, match="valid_kv_length"):
        impl.forward_xpu(q, k, v, metadata)


@pytest.mark.parametrize("variant", ["hybrid", "pure"])
def test_sage3_xpu_rejects_valid_kv_length_with_causal(sage_attn3_xpu, variant):
    from vllm_omni.diffusion.attention.capabilities import ExecutionContext, SupportStatus

    module, _ = sage_attn3_xpu
    impl = module.SageAttention3Impl(
        4,
        128,
        128**-0.5,
        causal=True,
        backend_kwargs={"sage_variant": variant},
    )
    q, k, v = (torch.randn(1, 12, 4, 128, dtype=torch.bfloat16) for _ in range(3))
    metadata = AttentionMetadata(extra={"valid_kv_length": 9})

    result = impl.resolve_execution_path(ExecutionContext(platform="xpu"), q, k, v, metadata)
    assert result.support.status is SupportStatus.UNSUPPORTED
    assert "causal" in result.support.reason
    with pytest.raises(ValueError, match="causal"):
        impl.forward_xpu(q, k, v, metadata)


def test_sage3_xpu_alignment_avoids_copy_for_aligned_views(sage_attn3_xpu):
    module, pkg = sage_attn3_xpu
    seen_ptrs = []

    def kernel(q, k, v, *, tensor_layout, return_lse, valid_kv_len, hmt):
        seen_ptrs.append((q.data_ptr(), k.data_ptr(), v.data_ptr()))
        return _reference_attention_nhd_bf16(q, k, v, scale=128**-0.5)

    setattr(pkg, "sageattn_v3_hybrid", kernel)
    impl = module.SageAttention3Impl(4, 128, 128**-0.5)
    q = torch.randn(1, 4, 8, 128, dtype=torch.bfloat16).transpose(1, 2)
    k = torch.randn(1, 12, 4, 128, dtype=torch.bfloat16)[:, :9]
    v = torch.randn(1, 12, 4, 128, dtype=torch.bfloat16)[:, :9]

    impl.forward_xpu(q, k, v)

    assert seen_ptrs == [(q.data_ptr(), k.data_ptr(), v.data_ptr())]


@pytest.mark.parametrize("case", ["base_offset", "head_stride", "pitch"])
def test_sage3_xpu_alignment_clones_unaligned_views(sage_attn3_xpu, case):
    module, pkg = sage_attn3_xpu
    seen = []

    def kernel(q, k, v, *, tensor_layout, return_lse, valid_kv_len, hmt):
        for tensor in (q, k, v):
            assert tensor.stride(-1) == 1
            assert tensor.data_ptr() % 8 == 0
            for dim in range(tensor.ndim - 1):
                if tensor.shape[dim] > 1:
                    assert (tensor.stride(dim) * 2) % 8 == 0
        seen.append((q.data_ptr(), k.data_ptr(), v.data_ptr()))
        return _reference_attention_nhd_bf16(q, k, v, scale=128**-0.5)

    setattr(pkg, "sageattn_v3_hybrid", kernel)
    impl = module.SageAttention3Impl(4, 128, 128**-0.5)
    if case == "base_offset":
        flat = torch.randn(1, 12 * 4 * 128 + 1, dtype=torch.bfloat16)
        q = flat[:, 1:].view(1, 12, 4, 128)
    elif case == "head_stride":
        q = torch.randn(1, 12, 4, 256, dtype=torch.bfloat16)[..., ::2]
    else:
        q = torch.randn(1, 12, 4, 130, dtype=torch.bfloat16)[..., :128]
    k = torch.randn(1, 12, 4, 128, dtype=torch.bfloat16)
    v = torch.randn(1, 12, 4, 128, dtype=torch.bfloat16)
    before = q.clone()

    output = impl.forward_xpu(q, k, v)

    assert seen[0][0] != q.data_ptr()
    assert seen[0][1] == k.data_ptr()
    assert seen[0][2] == v.data_ptr()
    torch.testing.assert_close(q, before, atol=0, rtol=0)
    expected = _reference_attention_nhd_bf16(q, k, v, scale=128**-0.5)
    torch.testing.assert_close(output, expected, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("hmt", [False, True])
@pytest.mark.parametrize("bf16_scores", [False, True])
def test_sage3_xpu_v3_pure_dispatch_compile_and_opcheck(sage_attn3_xpu, tmp_path, hmt, bf16_scores):
    module, pkg = sage_attn3_xpu
    marker = tmp_path / "v3_pure_kernel"
    marker.write_text("loaded")
    calls = []

    def kernel(q, k, v, *, tensor_layout, return_lse, hmt, bf16_scores):
        assert marker.read_text() == "loaded"
        assert tensor_layout == "NHD"
        assert return_lse is False
        assert q.dtype == k.dtype == v.dtype == torch.bfloat16
        for tensor in (q, k, v):
            assert tensor.stride(-1) == 1
            assert tensor.data_ptr() % 8 == 0
            for dim in range(tensor.ndim - 1):
                if tensor.shape[dim] > 1:
                    assert (tensor.stride(dim) * 2) % 8 == 0
        calls.append((q.shape, k.shape, v.shape, hmt, bf16_scores))
        return _reference_attention_nhd_bf16(q, k, v, scale=128**-0.5)

    setattr(pkg, "sageattn_v3", kernel)
    impl = module.SageAttention3Impl(
        num_heads=4,
        head_size=128,
        softmax_scale=128**-0.5,
        backend_kwargs={"sage_variant": "pure", "sage_hmt": hmt, "sage_bf16_scores": bf16_scores},
    )
    # Transposed Q and a sliced K/V view exercise aligned non-canonical strides
    # with Sq != Skv (Sq=5, Skv=8).
    q = torch.randn(1, 4, 5, 128, dtype=torch.bfloat16).transpose(1, 2)
    k = torch.randn(1, 12, 4, 128, dtype=torch.bfloat16)[:, :8]
    v = torch.randn(1, 12, 4, 128, dtype=torch.bfloat16)[:, :8]
    before = [t.clone() for t in (q, k, v)]

    eager = impl.forward_xpu(q, k, v)
    torch.compiler.reset()
    try:
        compiled = torch.compile(impl.forward_xpu, fullgraph=True)
        actual = compiled(q, k, v)
    finally:
        torch.compiler.reset()

    assert actual.shape == q.shape
    assert actual.dtype == torch.bfloat16
    assert actual.is_contiguous()
    torch.testing.assert_close(actual, eager, atol=1e-3, rtol=1e-3)
    assert calls == [(q.shape, k.shape, v.shape, hmt, bf16_scores)] * 2
    for current, original in zip((q, k, v), before):
        torch.testing.assert_close(current, original, atol=0, rtol=0)

    checks = torch.library.opcheck(
        module._xpu_deepklox_sage_v3_pure_op.default,
        (q, k, v, hmt, bf16_scores),
        test_utils=("test_schema", "test_faketensor"),
    )
    assert all(value == "SUCCESS" for value in checks.values())


def test_sage3_xpu_v3_pure_valid_kv_length_prefix_slices(sage_attn3_xpu):
    module, pkg = sage_attn3_xpu
    seen = []

    def kernel(q, k, v, *, tensor_layout, return_lse, hmt, bf16_scores):
        assert tensor_layout == "NHD"
        assert return_lse is False
        assert hmt is False and bf16_scores is False
        seen.append((q.shape, k.shape, v.shape, hmt))
        return _reference_attention_nhd_bf16(q, k, v, scale=128**-0.5)

    setattr(pkg, "sageattn_v3", kernel)
    torch.manual_seed(0)
    q = torch.randn(1, 5, 4, 128, dtype=torch.bfloat16)
    k = torch.randn(1, 12, 4, 128, dtype=torch.bfloat16)
    v = torch.randn(1, 12, 4, 128, dtype=torch.bfloat16)
    impl = module.SageAttention3Impl(4, 128, 128**-0.5, backend_kwargs={"sage_variant": "pure"})
    metadata = AttentionMetadata(extra={"valid_kv_length": 9})

    output = impl.forward_xpu(q, k, v, metadata)
    torch.compiler.reset()
    try:
        compiled = torch.compile(impl.forward_xpu, fullgraph=True)
        actual = compiled(q, k, v, metadata)
    finally:
        torch.compiler.reset()

    expected_call = (q.shape, (1, 9, 4, 128), (1, 9, 4, 128), False)
    assert seen == [expected_call, expected_call]
    torch.testing.assert_close(actual, output, atol=1e-3, rtol=1e-3)
    mask = (torch.arange(12) < 9)[None, None, None, :]
    expected = _reference_attention_nhd_bf16(q, k, v, scale=128**-0.5, attn_mask=mask)
    torch.testing.assert_close(output, expected, atol=1e-3, rtol=1e-3)

    metadata_full = AttentionMetadata(extra={"valid_kv_length": 12})
    impl.forward_xpu(q, k, v, metadata_full)
    assert seen[-1] == (q.shape, k.shape, v.shape, False)


@pytest.mark.parametrize("case", ["aligned", "base_offset", "head_stride", "pitch"])
def test_sage3_xpu_v3_pure_alignment(sage_attn3_xpu, case):
    module, pkg = sage_attn3_xpu
    seen = []

    def kernel(q, k, v, *, tensor_layout, return_lse, hmt, bf16_scores):
        assert tensor_layout == "NHD"
        assert return_lse is False
        for tensor in (q, k, v):
            assert tensor.stride(-1) == 1
            assert tensor.data_ptr() % 8 == 0
            for dim in range(tensor.ndim - 1):
                if tensor.shape[dim] > 1:
                    assert (tensor.stride(dim) * 2) % 8 == 0
        seen.append((q.data_ptr(), k.data_ptr(), v.data_ptr()))
        return _reference_attention_nhd_bf16(q, k, v, scale=128**-0.5)

    setattr(pkg, "sageattn_v3", kernel)
    impl = module.SageAttention3Impl(4, 128, 128**-0.5, backend_kwargs={"sage_variant": "pure"})
    if case == "aligned":
        q = torch.randn(1, 4, 8, 128, dtype=torch.bfloat16).transpose(1, 2)
    elif case == "base_offset":
        flat = torch.randn(1, 12 * 4 * 128 + 1, dtype=torch.bfloat16)
        q = flat[:, 1:].view(1, 12, 4, 128)
    elif case == "head_stride":
        q = torch.randn(1, 12, 4, 256, dtype=torch.bfloat16)[..., ::2]
    else:
        q = torch.randn(1, 12, 4, 130, dtype=torch.bfloat16)[..., :128]
    k = torch.randn(1, 12, 4, 128, dtype=torch.bfloat16)
    v = torch.randn(1, 12, 4, 128, dtype=torch.bfloat16)
    before = q.clone()

    output = impl.forward_xpu(q, k, v)

    if case == "aligned":
        assert seen == [(q.data_ptr(), k.data_ptr(), v.data_ptr())]
    else:
        assert seen[0][0] != q.data_ptr()
        assert seen[0][1] == k.data_ptr()
        assert seen[0][2] == v.data_ptr()
    torch.testing.assert_close(q, before, atol=0, rtol=0)
    expected = _reference_attention_nhd_bf16(q, k, v, scale=128**-0.5)
    torch.testing.assert_close(output, expected, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize(
    ("outlier_heads", "main_head_method", "outlier_mode", "fallback_backend", "qk_rotation", "hmt", "bf16_scores"),
    [
        (1, "fp8", "k", "bf16", "auto", False, False),
        (2, "v3_pure", "q", "mxfp8", "rh128", True, True),
        (0, "v3_hybrid", "q+k", "bf16", "none", False, True),
    ],
)
def test_sage3_xpu_v3_phhybrid_dispatch_compile_and_opcheck(
    sage_attn3_xpu,
    tmp_path,
    outlier_heads,
    main_head_method,
    outlier_mode,
    fallback_backend,
    qk_rotation,
    hmt,
    bf16_scores,
):
    module, pkg = sage_attn3_xpu
    marker = tmp_path / "v3_phhybrid_kernel"
    marker.write_text("loaded")
    calls = []

    def kernel(
        q,
        k,
        v,
        *,
        tensor_layout,
        outlier_heads,
        main_head_method,
        hmt,
        outlier_mode,
        fallback_backend,
        fallback_qk_rotation,
        fallback_rotation_seed,
        fallback_smooth_v,
        bf16_scores,
    ):
        assert marker.read_text() == "loaded"
        assert tensor_layout == "NHD"
        assert q.dtype == k.dtype == v.dtype == torch.bfloat16
        for tensor in (q, k, v):
            _, seq_len, num_heads, head_dim = tensor.shape
            assert tuple(tensor.stride()) == (
                seq_len * num_heads * head_dim,
                num_heads * head_dim,
                head_dim,
                1,
            )
        calls.append(
            (
                q.shape,
                k.shape,
                v.shape,
                outlier_heads,
                main_head_method,
                hmt,
                outlier_mode,
                fallback_backend,
                fallback_qk_rotation,
                fallback_rotation_seed,
                fallback_smooth_v,
                bf16_scores,
            )
        )
        return _reference_attention_nhd_bf16(q, k, v, scale=128**-0.5)

    setattr(pkg, "sageattn_phhybrid", kernel)
    impl = module.SageAttention3Impl(
        num_heads=4,
        head_size=128,
        softmax_scale=128**-0.5,
        backend_kwargs={
            "sage_variant": "phhybrid",
            "sage_hmt": hmt,
            "sage_bf16_scores": bf16_scores,
            "sage_outlier_heads": outlier_heads,
            "sage_main_head_method": main_head_method,
            "sage_outlier_mode": outlier_mode,
            "sage_fallback_backend": fallback_backend,
            "sage_qk_rotation": qk_rotation,
            "sage_smooth_v": False,
            "sage_rotation_seed": 11,
        },
    )
    # Transposed Q exercises non-packed NHD strides; fallback_backend="mxfp8"
    # uses equal Sq/Skv whereas "bf16" exercises rectangular attention.
    q = torch.randn(1, 4, 6, 128, dtype=torch.bfloat16).transpose(1, 2)
    if fallback_backend == "mxfp8":
        k = torch.randn(1, 6, 4, 128, dtype=torch.bfloat16)
        v = torch.randn(1, 6, 4, 128, dtype=torch.bfloat16)
    else:
        k = torch.randn(1, 12, 4, 128, dtype=torch.bfloat16)[:, :8]
        v = torch.randn(1, 12, 4, 128, dtype=torch.bfloat16)[:, :8]
    before = [t.clone() for t in (q, k, v)]

    eager = impl.forward_xpu(q, k, v)
    torch.compiler.reset()
    try:
        compiled = torch.compile(impl.forward_xpu, fullgraph=True)
        actual = compiled(q, k, v)
    finally:
        torch.compiler.reset()

    expected_qk_rotation = {"auto": "rh128", "rh128": "rh128", "none": "none"}[qk_rotation]
    expected_call = (
        q.shape,
        k.shape,
        v.shape,
        outlier_heads,
        main_head_method,
        hmt,
        outlier_mode,
        fallback_backend,
        expected_qk_rotation,
        11,
        False,
        bf16_scores,
    )
    assert actual.shape == q.shape
    assert actual.dtype == torch.bfloat16
    assert actual.is_contiguous()
    torch.testing.assert_close(actual, eager, atol=1e-3, rtol=1e-3)
    assert calls == [expected_call, expected_call]
    for current, original in zip((q, k, v), before):
        torch.testing.assert_close(current, original, atol=0, rtol=0)

    checks = torch.library.opcheck(
        module._xpu_deepklox_sage_v3_phhybrid_op.default,
        (
            q,
            k,
            v,
            outlier_heads,
            main_head_method,
            hmt,
            outlier_mode,
            fallback_backend,
            expected_qk_rotation,
            11,
            False,
            bf16_scores,
        ),
        test_utils=("test_schema", "test_faketensor"),
    )
    assert all(value == "SUCCESS" for value in checks.values())


@pytest.mark.parametrize(
    ("qk_rotation", "expected"),
    [("auto", "rh128"), ("rh128", "rh128"), ("none", "none")],
)
def test_sage3_xpu_v3_phhybrid_maps_fallback_qk_rotation(sage_attn3_xpu, qk_rotation, expected):
    module, pkg = sage_attn3_xpu
    seen = []

    def kernel(q, k, v, **kwargs):
        seen.append(kwargs["fallback_qk_rotation"])
        return q.clone()

    setattr(pkg, "sageattn_phhybrid", kernel)
    impl = module.SageAttention3Impl(
        4,
        128,
        128**-0.5,
        backend_kwargs={"sage_variant": "phhybrid", "sage_qk_rotation": qk_rotation},
    )
    q, k, v = (torch.randn(1, 8, 4, 128, dtype=torch.bfloat16) for _ in range(3))

    impl.forward_xpu(q, k, v)

    assert seen == [expected]


@pytest.mark.parametrize("fallback_backend", ["bf16", "mxfp8"])
def test_sage3_xpu_v3_phhybrid_valid_kv_length_prefix_slices(sage_attn3_xpu, fallback_backend):
    module, pkg = sage_attn3_xpu
    seen = []

    def kernel(q, k, v, **kwargs):
        seen.append((q.shape, k.shape, v.shape))
        return _reference_attention_nhd_bf16(q, k, v, scale=128**-0.5)

    setattr(pkg, "sageattn_phhybrid", kernel)
    torch.manual_seed(0)
    q_len = 9 if fallback_backend == "mxfp8" else 5
    q = torch.randn(1, q_len, 4, 128, dtype=torch.bfloat16)
    k = torch.randn(1, 12, 4, 128, dtype=torch.bfloat16)
    v = torch.randn(1, 12, 4, 128, dtype=torch.bfloat16)
    impl = module.SageAttention3Impl(
        4,
        128,
        128**-0.5,
        backend_kwargs={"sage_variant": "phhybrid", "sage_fallback_backend": fallback_backend},
    )
    metadata = AttentionMetadata(extra={"valid_kv_length": 9})

    output = impl.forward_xpu(q, k, v, metadata)
    torch.compiler.reset()
    try:
        compiled = torch.compile(impl.forward_xpu, fullgraph=True)
        actual = compiled(q, k, v, metadata)
    finally:
        torch.compiler.reset()

    expected_call = (q.shape, (1, 9, 4, 128), (1, 9, 4, 128))
    assert seen == [expected_call, expected_call]
    torch.testing.assert_close(actual, output, atol=1e-3, rtol=1e-3)
    mask = (torch.arange(12) < 9)[None, None, None, :]
    expected = _reference_attention_nhd_bf16(q, k, v, scale=128**-0.5, attn_mask=mask)
    torch.testing.assert_close(output, expected, atol=1e-3, rtol=1e-3)

    if fallback_backend == "bf16":
        metadata_full = AttentionMetadata(extra={"valid_kv_length": 12})
        impl.forward_xpu(q, k, v, metadata_full)
        assert seen[-1] == (q.shape, k.shape, v.shape)


def test_sage3_xpu_v3_phhybrid_mxfp8_rejects_rectangular_and_execution_path(sage_attn3_xpu):
    from vllm_omni.diffusion.attention.capabilities import ExecutionContext, SupportStatus

    module, _ = sage_attn3_xpu
    impl = module.SageAttention3Impl(
        4,
        128,
        128**-0.5,
        backend_kwargs={"sage_variant": "phhybrid", "sage_fallback_backend": "mxfp8"},
    )
    q = torch.randn(1, 5, 4, 128, dtype=torch.bfloat16)
    k = torch.randn(1, 8, 4, 128, dtype=torch.bfloat16)
    v = torch.randn(1, 8, 4, 128, dtype=torch.bfloat16)
    context = ExecutionContext(platform="xpu")

    result = impl.resolve_execution_path(context, q, k, v, None)
    assert result.support.status is SupportStatus.UNSUPPORTED
    assert "Sq == Skv" in result.support.reason
    with pytest.raises(ValueError, match="Sq == Skv"):
        impl.forward_xpu(q, k, v)

    # Prefix slicing is part of the effective K/V length check.
    metadata = AttentionMetadata(extra={"valid_kv_length": 6})
    result = impl.resolve_execution_path(context, q, k, v, metadata)
    assert result.support.status is SupportStatus.UNSUPPORTED
    assert "Sq == Skv" in result.support.reason
    with pytest.raises(ValueError, match="Sq == Skv"):
        impl.forward_xpu(q, k, v, metadata)

    # A valid prefix equal to Sq restores self-attention after slicing.
    matching = AttentionMetadata(extra={"valid_kv_length": 5})
    assert impl.resolve_execution_path(context, q, k, v, matching).support.status is SupportStatus.SUPPORTED


def test_sage3_xpu_v3_phhybrid_rejects_outlier_heads_ge_num_heads(sage_attn3_xpu):
    from vllm_omni.diffusion.attention.capabilities import ExecutionContext, SupportStatus

    module, _ = sage_attn3_xpu
    impl = module.SageAttention3Impl(
        4,
        128,
        128**-0.5,
        backend_kwargs={"sage_variant": "phhybrid", "sage_outlier_heads": 4},
    )
    q, k, v = (torch.randn(1, 8, 4, 128, dtype=torch.bfloat16) for _ in range(3))

    result = impl.resolve_execution_path(ExecutionContext(platform="xpu"), q, k, v, None)
    assert result.support.status is SupportStatus.UNSUPPORTED
    assert "outlier_heads < num_heads" in result.support.reason
    with pytest.raises(ValueError, match="outlier_heads < num_heads"):
        impl.forward_xpu(q, k, v)


@pytest.mark.parametrize(
    "case",
    ["packed", "transposed", "base_offset", "head_stride", "pitch", "size_one_transpose", "sliced_kv"],
)
def test_sage3_xpu_v3_phhybrid_packs_exact_nhd_strides(sage_attn3_xpu, case):
    module, pkg = sage_attn3_xpu
    seen = []

    def kernel(q, k, v, **kwargs):
        for tensor in (q, k, v):
            _, seq_len, num_heads, head_dim = tensor.shape
            assert tuple(tensor.stride()) == (
                seq_len * num_heads * head_dim,
                num_heads * head_dim,
                head_dim,
                1,
            )
            assert tensor.data_ptr() % 16 == 0
        seen.append((q.data_ptr(), k.data_ptr(), v.data_ptr()))
        return _reference_attention_nhd_bf16(q, k, v, scale=128**-0.5)

    setattr(pkg, "sageattn_phhybrid", kernel)
    impl = module.SageAttention3Impl(4, 128, 128**-0.5, backend_kwargs={"sage_variant": "phhybrid"})
    if case == "packed":
        q = torch.randn(1, 8, 4, 128, dtype=torch.bfloat16)
    elif case == "transposed":
        q = torch.randn(1, 4, 8, 128, dtype=torch.bfloat16).transpose(1, 2)
    elif case == "base_offset":
        flat = torch.randn(1, 8 * 4 * 128 + 1, dtype=torch.bfloat16)
        q = flat[:, 1:].view(1, 8, 4, 128)
    elif case == "head_stride":
        q = torch.randn(1, 8, 4, 256, dtype=torch.bfloat16)[..., ::2]
    elif case == "pitch":
        q = torch.randn(1, 8, 4, 130, dtype=torch.bfloat16)[..., :128]
    elif case == "size_one_transpose":
        q = torch.randn(1, 4, 1, 128, dtype=torch.bfloat16).transpose(1, 2)
    else:
        q = torch.randn(1, 8, 4, 128, dtype=torch.bfloat16)
    if case == "sliced_kv":
        k = torch.randn(1, 12, 4, 128, dtype=torch.bfloat16)[:, :8]
        v = torch.randn(1, 12, 4, 128, dtype=torch.bfloat16)[:, :8]
    else:
        k = torch.randn(1, 8, 4, 128, dtype=torch.bfloat16)
        v = torch.randn(1, 8, 4, 128, dtype=torch.bfloat16)
    before = [t.clone() for t in (q, k, v)]

    output = impl.forward_xpu(q, k, v)

    if case == "size_one_transpose":
        assert seen[0][0] != q.data_ptr()
    elif case == "packed":
        assert seen[0] == (q.data_ptr(), k.data_ptr(), v.data_ptr())
    elif case == "sliced_kv":
        assert seen[0][0] == q.data_ptr()
        assert seen[0][1] != k.data_ptr()
        assert seen[0][2] != v.data_ptr()
    else:
        assert seen[0][0] != q.data_ptr()
        assert seen[0][1] == k.data_ptr()
        assert seen[0][2] == v.data_ptr()
    for current, original in zip((q, k, v), before):
        torch.testing.assert_close(current, original, atol=0, rtol=0)
    expected = _reference_attention_nhd_bf16(q, k, v, scale=128**-0.5)
    torch.testing.assert_close(output, expected, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("variant", ["hybrid", "pure", "phhybrid"])
@pytest.mark.parametrize(
    "case",
    [
        "batch",
        "dtype_fp16",
        "dtype_fp32",
        "causal",
        "dropout",
        "gqa",
        "kv_shape",
        "head_dim_mismatch",
        "zero_dim",
    ],
)
def test_sage3_xpu_rejects_unsupported_geometry(sage_attn3_xpu, variant, case):
    from vllm_omni.diffusion.attention.capabilities import ExecutionContext, SupportStatus

    module, _ = sage_attn3_xpu
    batch = 2 if case == "batch" else 1
    dtype = torch.bfloat16
    if case == "dtype_fp16":
        dtype = torch.float16
    elif case == "dtype_fp32":
        dtype = torch.float32
    head_size = 128
    causal = case == "causal"
    dropout_p = 0.1 if case == "dropout" else 0.0
    q_heads = 4
    kv_heads = 2 if case == "gqa" else 4
    q = torch.randn(batch, 8, q_heads, head_size, dtype=dtype)
    k = torch.randn(batch, 8, kv_heads, head_size, dtype=dtype)
    v = k.clone()
    if case == "kv_shape":
        v = v[:, :6]
    elif case == "head_dim_mismatch":
        k = k[..., :64]
        v = v[..., :64]
    elif case == "zero_dim":
        q = q[:, :0]
        k = k[:, :0]
        v = v[:, :0]
    impl = module.SageAttention3Impl(
        q_heads,
        head_size,
        head_size**-0.5,
        causal=causal,
        dropout_p=dropout_p,
        backend_kwargs={"sage_variant": variant},
    )

    result = impl.resolve_execution_path(ExecutionContext(platform="xpu"), q, k, v, None)
    assert result.support.status is SupportStatus.UNSUPPORTED
    error = NotImplementedError if case == "gqa" else ValueError
    with pytest.raises(error):
        impl.forward_xpu(q, k, v)


def test_sage3_xpu_rejects_non_xe3p_forward(sage_attn3_xpu, monkeypatch):
    module, _ = sage_attn3_xpu
    monkeypatch.setattr(module.SageAttention3Impl, "_should_use_xpu_deepklox", lambda self, query: False)
    impl = module.SageAttention3Impl(4, 128, 128**-0.5)
    q, k, v = (torch.randn(1, 8, 4, 128, dtype=torch.bfloat16) for _ in range(3))

    with pytest.raises(NotImplementedError, match="Xe3P"):
        impl.forward_xpu(q, k, v)


@pytest.mark.parametrize(
    ("variant", "attr"),
    [
        ("hybrid", "xpu_deepklox_sageattn_v3_hybrid"),
        ("pure", "xpu_deepklox_sageattn_v3_pure"),
        ("phhybrid", "xpu_deepklox_sageattn_v3_phhybrid"),
    ],
)
def test_sage3_xpu_missing_deepklox_dependency(sage_attn3_xpu, monkeypatch, variant, attr):
    from vllm_omni.diffusion.attention.capabilities import ExecutionContext, SupportStatus

    module, _ = sage_attn3_xpu
    impl = module.SageAttention3Impl(4, 128, 128**-0.5, backend_kwargs={"sage_variant": variant})
    monkeypatch.setattr(module, attr, None)
    q, k, v = (torch.randn(1, 8, 4, 128, dtype=torch.bfloat16) for _ in range(3))

    result = impl.resolve_execution_path(ExecutionContext(platform="xpu"), q, k, v, None)
    assert result.support.status is SupportStatus.UNSUPPORTED
    assert "deepklox" in result.support.reason.lower()
    with pytest.raises(ImportError, match="requires DeepKLOX"):
        impl.forward_xpu(q, k, v)


def test_sage3_xpu_validate_available(sage_attn3_xpu, monkeypatch):
    module, pkg = sage_attn3_xpu
    platform = module.current_omni_platform
    monkeypatch.setattr(platform, "is_xpu", lambda: True)
    monkeypatch.setattr(platform, "is_xe3p", lambda device_id=None: True, raising=False)

    monkeypatch.setitem(sys.modules, "deepklox", pkg)
    module.SageAttention3Backend.validate_available()

    monkeypatch.setitem(sys.modules, "deepklox", _make_fake_deepklox(with_v3_hybrid=True, with_v3_pure=False))
    module.SageAttention3Backend.validate_available()

    monkeypatch.setitem(sys.modules, "deepklox", _make_fake_deepklox(with_v3_hybrid=False, with_v3_pure=True))
    module.SageAttention3Backend.validate_available()

    monkeypatch.setitem(
        sys.modules,
        "deepklox",
        _make_fake_deepklox(with_v3_hybrid=False, with_v3_pure=False, with_v3_phhybrid=True),
    )
    module.SageAttention3Backend.validate_available()

    monkeypatch.setitem(
        sys.modules,
        "deepklox",
        _make_fake_deepklox(with_v3_hybrid=False, with_v3_pure=False, with_v3_phhybrid=False),
    )
    with pytest.raises(ImportError, match="sageattn_v3_hybrid") as exc_info:
        module.SageAttention3Backend.validate_available()
    assert "sageattn_phhybrid" in str(exc_info.value)

    monkeypatch.setitem(sys.modules, "deepklox", None)
    with pytest.raises(ImportError, match="DeepKLOX"):
        module.SageAttention3Backend.validate_available()

    monkeypatch.setattr(platform, "is_xe3p", lambda device_id=None: False, raising=False)
    with pytest.raises(ValueError, match="Xe3P"):
        module.SageAttention3Backend.validate_available()


def test_sage3_cuda_validate_available(sage_attn3_xpu, monkeypatch):
    module, _ = sage_attn3_xpu
    platform = module.current_omni_platform
    monkeypatch.setattr(platform, "is_xpu", lambda: False)
    monkeypatch.setattr(platform, "is_cuda", lambda: True)
    imported = []

    def _record_import(name):
        imported.append(name)
        return object()

    monkeypatch.setattr(module.importlib, "import_module", _record_import)

    module.SageAttention3Backend.validate_available()

    assert imported == ["sageattn3"]

    def _missing(name):
        raise ImportError(f"{name} not installed")

    monkeypatch.setattr(module.importlib, "import_module", _missing)
    with pytest.raises(ImportError, match="sageattn3"):
        module.SageAttention3Backend.validate_available()


def test_sage3_xpu_execution_path_contract(sage_attn3_xpu):
    from vllm_omni.diffusion.attention.capabilities import (
        CompilationMode,
        ExecutionContext,
        SupportStatus,
    )

    module, _ = sage_attn3_xpu
    impl = module.SageAttention3Impl(4, 128, 128**-0.5)
    q, k, v = (torch.empty(1, 8, 4, 128, dtype=torch.bfloat16) for _ in range(3))
    context = ExecutionContext(platform="xpu", require_fullgraph=True)

    result = impl.resolve_execution_path(context, q, k, v, None)
    assert result.backend == "SAGE_ATTN_3" and result.path == "sage3_dense"
    assert result.kernel_variant == module._XPU_DEEPKLOX_SAGE_V3_KERNEL_VARIANTS["hybrid"]
    assert result.support.status is SupportStatus.SUPPORTED
    assert result.compilation_mode is CompilationMode.CUSTOM_OP
    assert result.requested_support(context).status is SupportStatus.SUPPORTED

    metadata = AttentionMetadata(extra={"valid_kv_length": 6})
    assert impl.resolve_execution_path(context, q, k, v, metadata).support.status is SupportStatus.SUPPORTED


def test_sage3_xpu_v3_pure_execution_path_contract(sage_attn3_xpu):
    from vllm_omni.diffusion.attention.capabilities import (
        CompilationMode,
        ExecutionContext,
        SupportStatus,
    )

    module, _ = sage_attn3_xpu
    impl = module.SageAttention3Impl(
        4,
        128,
        128**-0.5,
        backend_kwargs={"sage_variant": "pure", "sage_bf16_scores": True},
    )
    q = torch.empty(1, 5, 4, 128, dtype=torch.bfloat16)
    k = v = torch.empty(1, 8, 4, 128, dtype=torch.bfloat16)
    context = ExecutionContext(platform="xpu", require_fullgraph=True)

    result = impl.resolve_execution_path(context, q, k, v, None)
    assert result.backend == "SAGE_ATTN_3" and result.path == "sage3_dense"
    assert result.kernel_variant == module._XPU_DEEPKLOX_SAGE_V3_KERNEL_VARIANTS["pure"]
    assert result.support.status is SupportStatus.SUPPORTED
    assert result.compilation_mode is CompilationMode.CUSTOM_OP
    assert result.requested_support(context).status is SupportStatus.SUPPORTED

    metadata = AttentionMetadata(extra={"valid_kv_length": 6})
    assert impl.resolve_execution_path(context, q, k, v, metadata).support.status is SupportStatus.SUPPORTED


def test_sage3_xpu_v3_phhybrid_execution_path_contract(sage_attn3_xpu):
    from vllm_omni.diffusion.attention.capabilities import (
        CompilationMode,
        ExecutionContext,
        SupportStatus,
    )

    module, _ = sage_attn3_xpu
    impl = module.SageAttention3Impl(4, 128, 128**-0.5, backend_kwargs={"sage_variant": "phhybrid"})
    q, k, v = (torch.empty(1, 8, 4, 128, dtype=torch.bfloat16) for _ in range(3))
    context = ExecutionContext(platform="xpu", require_fullgraph=True)

    result = impl.resolve_execution_path(context, q, k, v, None)
    assert result.backend == "SAGE_ATTN_3" and result.path == "sage3_dense"
    assert result.kernel_variant == "deepklox_sage_v3_phhybrid_xe3p"
    assert result.kernel_variant == module._XPU_DEEPKLOX_SAGE_V3_KERNEL_VARIANTS["phhybrid"]
    assert result.support.status is SupportStatus.SUPPORTED
    assert result.compilation_mode is CompilationMode.CUSTOM_OP
    assert result.requested_support(context).status is SupportStatus.SUPPORTED

    metadata = AttentionMetadata(extra={"valid_kv_length": 6})
    assert impl.resolve_execution_path(context, q, k, v, metadata).support.status is SupportStatus.SUPPORTED


@pytest.mark.parametrize("variant", ["hybrid", "pure", "phhybrid"])
def test_sage3_xpu_execution_path_xe2_and_boundaries(sage_attn3_xpu, monkeypatch, variant):
    from dataclasses import replace

    from vllm_omni.diffusion.attention.backends.abstract import PackedPaddingMetadata
    from vllm_omni.diffusion.attention.capabilities import (
        ExecutionContext,
        OuterBoundary,
        ParallelStrategy,
        SupportStatus,
    )

    module, _ = sage_attn3_xpu
    impl = module.SageAttention3Impl(4, 128, 128**-0.5, backend_kwargs={"sage_variant": variant})
    q, k, v = (torch.empty(1, 8, 4, 128, dtype=torch.bfloat16) for _ in range(3))
    context = ExecutionContext(platform="xpu", require_fullgraph=True)

    monkeypatch.setattr(module, "_sage3_xpu_kernel_variant", lambda query, variant="hybrid": None)
    xe2 = impl.resolve_execution_path(context, q, k, v, None)
    assert xe2.support.status is SupportStatus.UNMIGRATED
    monkeypatch.setattr(
        module,
        "_sage3_xpu_kernel_variant",
        lambda query, variant="hybrid": module._XPU_DEEPKLOX_SAGE_V3_KERNEL_VARIANTS[variant],
    )

    for change in (
        {"paged_kv": True},
        {"parallel_strategy": ParallelStrategy.ULYSSES},
        {"parallel_strategy": ParallelStrategy.RING},
        {"outer_boundaries": frozenset({OuterBoundary.HSDP})},
    ):
        changed = replace(context, **change)
        result = impl.resolve_execution_path(changed, q, k, v, None)
        assert result.support.status is SupportStatus.UNMIGRATED
        assert result.requested_support(changed).status is SupportStatus.UNSUPPORTED
    for metadata in (
        AttentionMetadata(extra={"cu_seqlens_q": torch.tensor([0, 8])}),
        AttentionMetadata(packed_padding=PackedPaddingMetadata(8, 8, torch.tensor([0, 8]), torch.tensor([0, 8]))),
        AttentionMetadata(full_attn_spans=[[(0, 8)]]),
        AttentionMetadata(extra={"kv_cache_dtype": "fp8"}),
    ):
        assert impl.resolve_execution_path(context, q, k, v, metadata).support.status is SupportStatus.UNMIGRATED


def test_sage3_cuda_valid_kv_length_slices_prefix(monkeypatch):
    calls = []

    def kernel(q, k, v, is_causal=False):
        calls.append((q.shape, k.shape, v.shape, is_causal))
        return q + k + v

    module = load_sage_attn3_module(monkeypatch, kernel)
    impl = module.SageAttention3Impl(4, 64, 64**-0.5)
    q = torch.randn(1, 9, 4, 64)
    k, v = (torch.randn(1, 12, 4, 64) for _ in range(2))
    metadata = AttentionMetadata(extra={"valid_kv_length": 9})

    output = impl.forward_cuda(q, k, v, metadata)

    assert calls == [((1, 4, 9, 64), (1, 4, 9, 64), (1, 4, 9, 64), False)]
    expected = (q.transpose(1, 2) + k[:, :9].transpose(1, 2) + v[:, :9].transpose(1, 2)).transpose(1, 2)
    torch.testing.assert_close(output, expected)


def test_sage3_cuda_preserves_behavior_with_xpu_pure_config(monkeypatch):
    from vllm_omni.diffusion.attention.capabilities import CompilationMode, ExecutionContext, SupportStatus

    calls = []

    def kernel(q, k, v, is_causal=False):
        calls.append((q.shape, k.shape, v.shape, is_causal))
        return q + k + v

    module = load_sage_attn3_module(monkeypatch, kernel)
    monkeypatch.setattr(module, "_sage3_kernel_variant", lambda q: "sage3_sm120")
    impl = module.SageAttention3Impl(
        4,
        64,
        64**-0.5,
        backend_kwargs={"sage_variant": "pure", "sage_hmt": True, "sage_bf16_scores": True},
    )
    q, k, v = (torch.randn(1, 9, 4, 64, dtype=torch.bfloat16) for _ in range(3))
    context = ExecutionContext(platform="cuda", require_fullgraph=True)

    result = impl.resolve_execution_path(context, q, k, v, None)
    assert result.support.status is SupportStatus.SUPPORTED
    assert result.compilation_mode is CompilationMode.CUSTOM_OP
    assert result.kernel_variant == "sage3_sm120"

    output = impl.forward_cuda(q, k, v)
    assert calls == [((1, 4, 9, 64), (1, 4, 9, 64), (1, 4, 9, 64), False)]
    expected = (q.transpose(1, 2) + k.transpose(1, 2) + v.transpose(1, 2)).transpose(1, 2)
    torch.testing.assert_close(output, expected)


def test_sage3_cuda_preserves_behavior_with_xpu_phhybrid_config(monkeypatch):
    from vllm_omni.diffusion.attention.capabilities import CompilationMode, ExecutionContext, SupportStatus

    calls = []

    def kernel(q, k, v, is_causal=False):
        calls.append((q.shape, k.shape, v.shape, is_causal))
        return q + k + v

    module = load_sage_attn3_module(monkeypatch, kernel)
    monkeypatch.setattr(module, "_sage3_kernel_variant", lambda q: "sage3_sm120")
    impl = module.SageAttention3Impl(
        4,
        64,
        64**-0.5,
        backend_kwargs={
            "sage_variant": "phhybrid",
            "sage_hmt": True,
            "sage_bf16_scores": True,
            "sage_outlier_heads": 2,
            "sage_main_head_method": "v3_hybrid",
            "sage_outlier_mode": "q+k",
            "sage_fallback_backend": "mxfp8",
            "sage_qk_rotation": "none",
            "sage_smooth_v": False,
            "sage_rotation_seed": 7,
        },
    )
    q, k, v = (torch.randn(1, 9, 4, 64, dtype=torch.bfloat16) for _ in range(3))
    context = ExecutionContext(platform="cuda", require_fullgraph=True)

    result = impl.resolve_execution_path(context, q, k, v, None)
    assert result.support.status is SupportStatus.SUPPORTED
    assert result.compilation_mode is CompilationMode.CUSTOM_OP
    assert result.kernel_variant == "sage3_sm120"

    output = impl.forward_cuda(q, k, v)
    assert calls == [((1, 4, 9, 64), (1, 4, 9, 64), (1, 4, 9, 64), False)]
    expected = (q.transpose(1, 2) + k.transpose(1, 2) + v.transpose(1, 2)).transpose(1, 2)
    torch.testing.assert_close(output, expected)
