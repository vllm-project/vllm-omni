# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import importlib
import sys
import types
from dataclasses import replace
from importlib.machinery import ModuleSpec

import pytest
import torch

from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata, PackedPaddingMetadata
from vllm_omni.diffusion.attention.capabilities import (
    CompilationMode,
    ExecutionContext,
    OuterBoundary,
    ParallelStrategy,
    SupportStatus,
)

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.fixture(autouse=True)
def isolated_compiler_cache():
    torch.compiler.reset()
    yield
    torch.compiler.reset()


@pytest.fixture
def sage_backend(monkeypatch):
    from vllm_omni.platforms import current_omni_platform

    monkeypatch.setattr(current_omni_platform, "is_xpu", lambda: False)
    package = types.ModuleType("sageattention")
    package.__spec__ = ModuleSpec("sageattention", loader=None)
    setattr(package, "sageattn", lambda *args, **kwargs: pytest.fail("unexpected Sage kernel call"))
    monkeypatch.setitem(sys.modules, "sageattention", package)
    module_name = "vllm_omni.diffusion.attention.backends.sage_attn"
    sys.modules.pop(module_name, None)
    try:
        yield importlib.import_module(module_name), package
    finally:
        sys.modules.pop(module_name, None)


@pytest.mark.parametrize("head_size", [64, 96], ids=["dense", "padded_output"])
def test_sage_attention_dispatcher_is_opaque_to_compile(sage_backend, tmp_path, head_size):
    backend, package = sage_backend
    marker = tmp_path / "kernel"
    marker.write_text("loaded")
    calls = []

    def kernel(q, k, v, *, tensor_layout, is_causal, sm_scale):
        # File I/O must not be traced, just like Sage's architecture queries
        # and pybind quantization kernels. A padded result exercises strides.
        assert marker.read_text() == "loaded"
        calls.append((tensor_layout, is_causal, sm_scale))
        output = q + k + v
        if head_size == 96:
            output = torch.nn.functional.pad(output, (0, 32))[..., :head_size]
        return output

    package.sageattn = kernel
    scale = 0.17
    impl = backend.SageAttentionImpl(4, head_size, scale, causal=False)
    q, k, v = [torch.randn(1, 12, 4, head_size) for _ in range(3)]
    expected = impl.forward_cuda(q, k, v)
    compiled = torch.compile(impl.forward_cuda, fullgraph=True)
    actual = compiled(q, k, v)
    torch.testing.assert_close(actual, expected)
    assert actual.is_contiguous()
    assert calls == [("NHD", False, scale)] * 2
    if head_size == 96:
        torch.library.opcheck(backend._sage_attention_op.default, (q, k, v, False, scale))


@pytest.fixture
def sage_contract(sage_backend, monkeypatch):
    backend, _ = sage_backend
    # CPU contract tests substitute device selection only. Real SM90 dispatch
    # and fullgraph compilation are checked in test_sage_attn_compile.py.
    monkeypatch.setattr(backend, "_sage_cuda_kernel_variant", lambda query: "sage_sm90")
    return backend


def _contract_inputs(head_size=64, dtype=torch.bfloat16):
    return [torch.empty(1, 12, 4, head_size, dtype=dtype) for _ in range(3)]


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_sage_contract_uses_actual_inputs_and_initialized_causal(sage_contract, causal, dtype):
    context = ExecutionContext(
        platform="cuda", kernel_variant="caller_invented", causal=not causal, dtype="float32", require_fullgraph=True
    )
    impl = sage_contract.SageAttentionImpl(4, 64, 0.17, causal=causal)
    result = impl.resolve_execution_path(context, *_contract_inputs(dtype=dtype), None)
    assert result.backend == "SAGE_ATTN" and result.path == "sage_dense"
    assert result.kernel_variant == "sage_sm90"
    assert result.support.status is SupportStatus.SUPPORTED
    assert result.compilation_mode is CompilationMode.CUSTOM_OP
    assert result.requested_support(context).status is SupportStatus.SUPPORTED
    pre = sage_contract.SageAttentionBackend.resolve_capabilities(context)
    assert pre.support.status is SupportStatus.UNMIGRATED and pre.kernel_variant is None
    assert pre.requested_support(context).status is SupportStatus.UNSUPPORTED


@pytest.mark.parametrize(
    "change",
    [
        {"platform": "xpu"},
        {"platform": "rocm"},
        {"paged_kv": True},
        {"parallel_strategy": ParallelStrategy.ULYSSES},
        {"parallel_strategy": ParallelStrategy.RING},
        {"parallel_strategy": ParallelStrategy.HYBRID_ULYSSES_RING},
        {"parallel_strategy": ParallelStrategy.ALLGATHER_KV},
        {"outer_boundaries": frozenset({OuterBoundary.HSDP})},
    ],
)
def test_sage_unverified_context_cannot_claim_fullgraph(sage_contract, change):
    context = replace(ExecutionContext(platform="cuda", require_fullgraph=True), **change)
    impl = sage_contract.SageAttentionImpl(4, 64, 0.17)
    result = impl.resolve_execution_path(context, *_contract_inputs(), None)
    assert result.support.status is SupportStatus.UNMIGRATED
    assert result.requested_support(context).status is SupportStatus.UNSUPPORTED


@pytest.mark.parametrize(
    "metadata",
    [
        AttentionMetadata(extra={"cu_seqlens_q": torch.tensor([0, 12])}),
        AttentionMetadata(extra={"max_seqlen_k": 12}),
        AttentionMetadata(packed_padding=PackedPaddingMetadata(12, 12, torch.tensor([0, 12]), torch.tensor([0, 12]))),
        AttentionMetadata(full_attn_spans=[[(0, 12)]]),
        AttentionMetadata(extra={"kv_cache_dtype": "fp8"}),
    ],
)
def test_sage_special_metadata_is_not_migrated(sage_contract, metadata):
    impl = sage_contract.SageAttentionImpl(4, 64, 0.17)
    context = ExecutionContext(platform="cuda", require_fullgraph=True)
    inputs = _contract_inputs()
    result = impl.resolve_execution_path(context, *inputs, metadata)
    assert result.support.status is SupportStatus.UNMIGRATED
    assert result.requested_support(context).status is SupportStatus.UNSUPPORTED
    assert impl.resolve_execution_path(context, *inputs, None).support.status is SupportStatus.SUPPORTED


@pytest.mark.parametrize("platform", ["cuda", "xpu", "rocm", "cpu"])
def test_sage_contract_and_forward_reject_masks(sage_contract, monkeypatch, platform):
    impl = sage_contract.SageAttentionImpl(4, 64, 0.17)
    inputs = _contract_inputs()
    monkeypatch.setattr(
        sage_contract,
        "xpu_sageattn",
        lambda *args, **kwargs: pytest.fail("unexpected XPU Sage kernel call"),
        raising=False,
    )
    metadata = AttentionMetadata(attn_mask=torch.tensor([[True] * 8 + [False] * 4]))
    context = ExecutionContext(platform=platform)
    result = impl.resolve_execution_path(context, *inputs, metadata)
    assert result.support.status is SupportStatus.UNSUPPORTED
    assert result.support.reason == "SAGE_ATTN: attn_mask is not supported"
    assert result.requested_support(context).status is SupportStatus.UNSUPPORTED
    with pytest.raises(ValueError, match="does not support attn_mask"):
        impl.forward_cuda(*inputs, metadata)
    with pytest.raises(ValueError, match="does not support attn_mask"):
        impl.forward_xpu(*inputs, metadata)


def test_sage_missing_dependency(sage_contract, monkeypatch):
    monkeypatch.setattr(sage_contract, "sageattn", None)
    impl = sage_contract.SageAttentionImpl(4, 64, 0.17)
    inputs = _contract_inputs()
    result = impl.resolve_execution_path(ExecutionContext(platform="cuda"), *inputs, None)
    assert result.support.status is SupportStatus.UNSUPPORTED and "sageattention" in result.support.reason
    with pytest.raises(ImportError, match="requires sageattention"):
        impl.forward_cuda(*inputs)


@pytest.mark.parametrize("variant", [None, "sage_sm80", "sage_sm100", "sage_sm120"])
def test_sage_architecture_is_not_taken_from_caller(sage_contract, monkeypatch, variant):
    monkeypatch.setattr(sage_contract, "_sage_cuda_kernel_variant", lambda query: variant)
    impl = sage_contract.SageAttentionImpl(4, 64, 0.17)
    result = impl.resolve_execution_path(
        ExecutionContext(platform="cuda", kernel_variant="sage_sm90"), *_contract_inputs(), None
    )
    assert result.kernel_variant == variant and result.support.status is SupportStatus.UNMIGRATED


@pytest.mark.parametrize("variant", [None, "sage_sm80", "sage_sm90", "sage_sm120"])
def test_sage_geometry_validation(sage_contract, monkeypatch, variant):
    monkeypatch.setattr(sage_contract, "_sage_cuda_kernel_variant", lambda query: variant)
    impl = sage_contract.SageAttentionImpl(4, 64, 0.17)
    context = ExecutionContext(platform="cuda")
    q, k, v = _contract_inputs()
    for inputs in (
        (q[0], k, v),
        (q, k.float(), v),
        (q, k, v[:, :-1]),
        (q, k, v[..., :32]),
        (q[:, :0], k[:, :0], v[:, :0]),
        (q, k.to("meta"), v),
    ):
        result = impl.resolve_execution_path(context, *inputs, None)
        assert result.support.status is SupportStatus.UNSUPPORTED and result.support.reason
    for inputs in (
        _contract_inputs(dtype=torch.float32),
        _contract_inputs(head_size=160),
        (q, k[:, :, :2], v[:, :, :2]),
        (q[..., ::2], k[..., ::2], v[..., ::2]),
    ):
        assert impl.resolve_execution_path(context, *inputs, None).support.status is SupportStatus.UNMIGRATED
    impl.causal = True
    assert impl.resolve_execution_path(context, q[:, :8], k, v, None).support.status is SupportStatus.UNMIGRATED


@pytest.mark.parametrize("platform", ["cuda", "xpu", "cpu"])
@pytest.mark.parametrize("dropout_p", [0.1, 1.0])
def test_sage_rejects_dropout_during_inspection_and_forward(sage_contract, platform, dropout_p):
    impl = sage_contract.SageAttentionImpl(4, 64, 0.17, dropout_p=dropout_p)
    inputs = _contract_inputs()
    context = ExecutionContext(platform=platform)
    result = impl.resolve_execution_path(context, *inputs, None)
    assert result.support.status is SupportStatus.UNSUPPORTED
    assert "does not support dropout" in result.support.reason
    for forward in (impl.forward_cuda, impl.forward_xpu):
        with pytest.raises(ValueError, match="does not support dropout"):
            forward(*inputs)


def _reference_attention_nhd(q, k, v, *, is_causal, scale, attn_mask=None):
    out = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        attn_mask=attn_mask,
        is_causal=is_causal,
        scale=scale,
    )
    return out.transpose(1, 2)


def _install_reference_kernels(backend, package, monkeypatch, seen):
    """Route the CUDA and XPU Sage entry points to SDPA and record K/V lengths."""

    def cuda_kernel(q, k, v, *, tensor_layout, is_causal, sm_scale):
        assert tensor_layout == "NHD"
        seen.append(("cuda", k.shape[1], v.shape[1]))
        return _reference_attention_nhd(q, k, v, is_causal=is_causal, scale=sm_scale)

    def xpu_kernel(q, k, v, *, tensor_layout, is_causal, sm_scale):
        assert tensor_layout == "NHD"
        seen.append(("xpu", k.shape[1], v.shape[1]))
        return _reference_attention_nhd(q, k, v, is_causal=is_causal, scale=sm_scale)

    package.sageattn = cuda_kernel
    monkeypatch.setattr(backend, "xpu_sageattn", xpu_kernel, raising=False)
    monkeypatch.setattr(backend, "_sagev1_has_tensor_layout", True, raising=False)
    monkeypatch.setattr(backend, "_SAGE_ATTN_TENSOR_LAYOUT", "NHD")
    monkeypatch.setattr(backend, "_sagev1_scale_param", "sm_scale", raising=False)


def test_sage_backend_advertises_prefix_kv_slicing(sage_backend):
    backend, _ = sage_backend
    # Models such as MiniMax-H3 skip building a tail-padding attn_mask only for
    # backends that advertise this; Sage cannot consume a mask at all.
    assert backend.SageAttentionBackend.supports_prefix_kv_slicing is True


@pytest.mark.parametrize("path", ["cuda", "xpu"])
def test_sage_valid_kv_prefix_matches_key_padding_mask(sage_backend, monkeypatch, path):
    backend, package = sage_backend
    seen: list[tuple[str, int, int]] = []
    _install_reference_kernels(backend, package, monkeypatch, seen)
    torch.manual_seed(0)
    q, k, v = [torch.randn(1, 12, 4, 64) for _ in range(3)]
    scale = 0.125
    impl = backend.SageAttentionImpl(4, 64, scale)
    forward = impl.forward_cuda if path == "cuda" else impl.forward_xpu

    output = forward(q, k, v, AttentionMetadata(extra={"valid_kv_length": 9}))

    assert seen == [(path, 9, 9)]
    assert output.shape == q.shape
    key_padding_mask = (torch.arange(12) < 9)[None, None, None, :]
    expected = _reference_attention_nhd(q, k, v, is_causal=False, scale=scale, attn_mask=key_padding_mask)
    # The XPU path runs the kernel in FP16.
    tolerance = {"atol": 2e-3, "rtol": 2e-3} if path == "xpu" else {}
    torch.testing.assert_close(output, expected, **tolerance)


def test_sage_valid_kv_prefix_under_fullgraph_compile(sage_backend, monkeypatch):
    backend, package = sage_backend
    seen: list[tuple[str, int, int]] = []
    _install_reference_kernels(backend, package, monkeypatch, seen)
    q, k, v = [torch.randn(1, 12, 4, 64) for _ in range(3)]
    impl = backend.SageAttentionImpl(4, 64, 0.125)
    metadata = AttentionMetadata(extra={"valid_kv_length": 9})

    expected = impl.forward_cuda(q, k, v, metadata)
    actual = torch.compile(impl.forward_cuda, fullgraph=True)(q, k, v, metadata)

    torch.testing.assert_close(actual, expected)
    assert seen == [("cuda", 9, 9)] * 2


@pytest.mark.parametrize("causal", [False, True])
def test_sage_keeps_full_kv_without_tail_padding(sage_backend, monkeypatch, causal):
    backend, package = sage_backend
    seen: list[tuple[str, int, int]] = []
    _install_reference_kernels(backend, package, monkeypatch, seen)
    q, k, v = [torch.randn(1, 12, 4, 64) for _ in range(3)]
    impl = backend.SageAttentionImpl(4, 64, 0.125, causal=causal)

    impl.forward_cuda(q, k, v, AttentionMetadata(extra={"valid_kv_length": 12}))

    assert seen == [("cuda", 12, 12)]


@pytest.mark.parametrize(
    ("valid_kv_length", "causal", "match"),
    [
        (0, False, "within the K/V sequence"),
        (13, False, "within the K/V sequence"),
        (True, False, "Python integer"),
        (torch.tensor(9), False, "Python integer"),
        (9, True, "causal"),
    ],
    ids=["zero", "too_long", "bool", "tensor", "causal_padding"],
)
def test_sage_rejects_unusable_valid_kv_length(sage_contract, monkeypatch, valid_kv_length, causal, match):
    monkeypatch.setattr(
        sage_contract,
        "xpu_sageattn",
        lambda *args, **kwargs: pytest.fail("unexpected XPU Sage kernel call"),
        raising=False,
    )
    impl = sage_contract.SageAttentionImpl(4, 64, 0.125, causal=causal)
    inputs = _contract_inputs()
    metadata = AttentionMetadata(extra={"valid_kv_length": valid_kv_length})

    # Planning reports the path as unsupported instead of failing in forward.
    result = impl.resolve_execution_path(ExecutionContext(platform="cuda"), *inputs, metadata)
    assert result.support.status is SupportStatus.UNSUPPORTED
    assert match in result.support.reason
    for forward in (impl.forward_cuda, impl.forward_xpu):
        with pytest.raises(ValueError, match=match):
            forward(*inputs, metadata)


@pytest.mark.parametrize("masked", [False, True])
def test_sage_strategy_constructs_and_preserves_mask_rejection(sage_backend, monkeypatch, masked):
    from types import SimpleNamespace

    from vllm_omni.diffusion.attention import layer as layer_mod
    from vllm_omni.diffusion.attention.parallel.base import NoParallelAttention
    from vllm_omni.diffusion.attention.strategy import AttentionOperation
    from vllm_omni.diffusion.config import set_current_diffusion_config
    from vllm_omni.diffusion.data import AttentionConfig

    backend, package = sage_backend
    monkeypatch.setattr(layer_mod, "build_parallel_attention_strategy", lambda **kw: NoParallelAttention())
    monkeypatch.setattr(
        layer_mod,
        "get_attn_backend_for_role",
        lambda **kw: (backend.SageAttentionBackend, kw["attention_config"].default),
    )
    config = SimpleNamespace(
        diffusion_attention_config=AttentionConfig(presets={"sage": "SAGE_ATTN"}, layout={"default": "sage"}),
        parallel_config=SimpleNamespace(ring_degree=1),
        diffusion_kv_cache_dtype=None,
    )
    with set_current_diffusion_config(config):
        attention = layer_mod.build_attention(
            num_heads=4,
            num_kv_heads=4,
            head_size=64,
            causal=False,
            softmax_scale=0.125,
            role="cosmos3.gen",
            role_category="self",
            operation=AttentionOperation("gen.0", 0, "cosmos3.gen", "self", component="transformer"),
        )
    impl = attention.for_layout(0).attention
    assert isinstance(impl, backend.SageAttentionImpl)
    q = torch.randn(1, 2, 4, 64)
    if masked:
        with pytest.raises(ValueError, match="does not support attn_mask"):
            impl.forward_cuda(q, q, q, AttentionMetadata(attn_mask=torch.ones(1, 2, dtype=torch.bool)))
    else:
        package.sageattn = lambda q, k, v, **kwargs: q + k + v
        torch.testing.assert_close(impl.forward_cuda(q, q, q), 3 * q)


@pytest.fixture
def xpu_deepklox_sage_backend(sage_backend, monkeypatch):
    backend, _ = sage_backend
    pkg = types.ModuleType("deepklox")
    pkg.__spec__ = ModuleSpec("deepklox", loader=None)
    setattr(pkg, "sageattn", lambda *args, **kwargs: pytest.fail("unexpected DeepKLOX Sage kernel call"))
    c_mod = types.ModuleType("deepklox._C")
    setattr(c_mod, "sageattn_v2", lambda *args, **kwargs: None)
    setattr(pkg, "_C", c_mod)
    monkeypatch.setitem(sys.modules, "deepklox", pkg)
    monkeypatch.setattr(backend, "xpu_deepklox_sageattn", getattr(pkg, "sageattn"))
    monkeypatch.setattr(backend, "_sage_xpu_kernel_variant", lambda query: backend._XPU_DEEPKLOX_SAGE_V2_KERNEL_VARIANT)
    monkeypatch.setattr(backend.SageAttentionImpl, "_should_use_xpu_deepklox", lambda self, query: True)
    return backend, pkg


@pytest.mark.parametrize("head_size", [64, 128, 256])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("causal", [False, True])
def test_xpu_deepklox_sage_v2_mxfp8_dispatch_and_compile(xpu_deepklox_sage_backend, tmp_path, head_size, dtype, causal):
    backend, pkg = xpu_deepklox_sage_backend
    marker = tmp_path / "deepklox_kernel"
    marker.write_text("loaded")
    calls = []

    def kernel(
        q,
        k,
        v,
        *,
        tensor_layout,
        is_causal,
        sm_scale,
        smooth_k,
        precision,
        return_lse,
        smooth_v,
        qk_rotation,
        rotation_seed,
    ):
        assert marker.read_text() == "loaded"
        # DeepKLOX requires exact canonical NHD strides (S*H*D, H*D, D, 1).
        for tensor in (q, k, v):
            _, s, h, d = tensor.shape
            assert tensor.stride() == (s * h * d, h * d, d, 1)
        assert q.dtype == dtype and k.dtype == dtype and v.dtype == dtype
        calls.append(
            (tensor_layout, is_causal, sm_scale, smooth_k, precision, return_lse, smooth_v, qk_rotation, rotation_seed)
        )
        # Exercise GQA expansion when kv heads < q heads.
        repeat = q.shape[2] // k.shape[2]
        k_rep = k.repeat_interleave(repeat, dim=2)
        v_rep = v.repeat_interleave(repeat, dim=2)
        return _reference_attention_nhd(q, k_rep, v_rep, is_causal=is_causal, scale=sm_scale)

    pkg.sageattn = kernel
    scale = 0.17
    qk_rotation = "rh128" if head_size == 128 else "auto"
    impl = backend.SageAttentionImpl(
        num_heads=4,
        head_size=head_size,
        softmax_scale=scale,
        causal=causal,
        num_kv_heads=2,
        backend_kwargs={
            "sage_qk_rotation": qk_rotation,
            "sage_smooth_v": False,
            "sage_rotation_seed": 99,
        },
    )
    # Transposed Q exercises non-canonical NHD stride packing; B=1 sliced K/V
    # exercises exact dim-0 stride packing even when is_contiguous() is True.
    q = torch.randn(1, 4, 8, head_size, dtype=dtype).transpose(1, 2)
    k = torch.randn(1, 12, 2, head_size, dtype=dtype)[:, :8]
    v = torch.randn(1, 12, 2, head_size, dtype=dtype)[:, :8]
    assert k.is_contiguous() and k.stride(0) == 12 * 2 * head_size

    expected = impl.forward_xpu(q, k, v)
    compiled = torch.compile(impl.forward_xpu, fullgraph=True)
    actual = compiled(q, k, v)

    assert actual.dtype == dtype
    assert actual.is_contiguous()
    torch.testing.assert_close(actual, expected)
    assert calls == [("NHD", causal, scale, False, "mxfp8", False, False, qk_rotation, 99)] * 2

    if head_size == 128 and dtype == torch.bfloat16 and not causal:
        checks = torch.library.opcheck(
            backend._xpu_deepklox_sage_attention_op.default,
            (q, k, v, causal, scale, False, qk_rotation, 99),
            test_utils=("test_schema", "test_faketensor"),
        )
        assert all(value == "SUCCESS" for value in checks.values())


def test_xpu_deepklox_sage_v2_valid_kv_prefix_packs_strides(xpu_deepklox_sage_backend):
    backend, pkg = xpu_deepklox_sage_backend
    seen_kv_lens = []

    def kernel(q, k, v, **kwargs):
        for tensor in (q, k, v):
            _, s, h, d = tensor.shape
            assert tensor.stride() == (s * h * d, h * d, d, 1)
        seen_kv_lens.append((k.shape[1], v.shape[1]))
        return _reference_attention_nhd(q, k, v, is_causal=kwargs["is_causal"], scale=kwargs["sm_scale"])

    pkg.sageattn = kernel
    torch.manual_seed(0)
    q, k, v = [torch.randn(1, 12, 4, 64, dtype=torch.bfloat16) for _ in range(3)]
    impl = backend.SageAttentionImpl(4, 64, 0.125)
    metadata = AttentionMetadata(extra={"valid_kv_length": 9})

    output = impl.forward_xpu(q, k, v, metadata)
    assert seen_kv_lens == [(9, 9)]
    key_padding_mask = (torch.arange(12) < 9)[None, None, None, :]
    expected = _reference_attention_nhd(q, k, v, is_causal=False, scale=0.125, attn_mask=key_padding_mask)
    torch.testing.assert_close(output, expected)


def test_xpu_deepklox_sage_v2_validation_and_missing_dep(xpu_deepklox_sage_backend, monkeypatch):
    backend, _ = xpu_deepklox_sage_backend

    with pytest.raises(ValueError, match="requires head_size=128"):
        backend.SageAttentionImpl(4, 64, 0.125, backend_kwargs={"sage_qk_rotation": "rh128"})

    impl = backend.SageAttentionImpl(4, 64, 0.125)
    q_f32, k_f32, v_f32 = [torch.randn(1, 8, 4, 64, dtype=torch.float32) for _ in range(3)]
    with pytest.raises(ValueError, match="float16 or bfloat16"):
        impl.forward_xpu(q_f32, k_f32, v_f32)

    q_96, k_96, v_96 = [torch.randn(1, 8, 4, 96, dtype=torch.bfloat16) for _ in range(3)]
    with pytest.raises(ValueError, match=r"supports head sizes \[64, 128, 256\]"):
        impl.forward_xpu(q_96, k_96, v_96)

    q_gqa = torch.randn(1, 8, 5, 64, dtype=torch.bfloat16)
    k_gqa = torch.randn(1, 8, 2, 64, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="multiple of KV heads"):
        impl.forward_xpu(q_gqa, k_gqa, k_gqa)

    monkeypatch.setattr(backend, "xpu_deepklox_sageattn", None)
    q_bf16, k_bf16, v_bf16 = [torch.randn(1, 8, 4, 64, dtype=torch.bfloat16) for _ in range(3)]
    result = impl.resolve_execution_path(ExecutionContext(platform="xpu"), q_bf16, k_bf16, v_bf16, None)
    assert result.support.status is SupportStatus.UNSUPPORTED
    assert "deepklox" in result.support.reason
    with pytest.raises(ImportError, match="requires DeepKLOX"):
        impl.forward_xpu(q_bf16, k_bf16, v_bf16)


@pytest.mark.parametrize("head_size", [64, 128, 256])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("causal", [False, True])
def test_xpu_deepklox_sage_v2_execution_path_contract(xpu_deepklox_sage_backend, head_size, dtype, causal):
    backend, _ = xpu_deepklox_sage_backend
    impl = backend.SageAttentionImpl(4, head_size, 0.17, causal=causal, num_kv_heads=2)
    q = torch.empty(1, 12, 4, head_size, dtype=dtype)
    k = torch.empty(1, 12, 2, head_size, dtype=dtype)
    v = torch.empty(1, 12, 2, head_size, dtype=dtype)
    context = ExecutionContext(platform="xpu", require_fullgraph=True)

    result = impl.resolve_execution_path(context, q, k, v, None)
    assert result.backend == "SAGE_ATTN" and result.path == "sage_dense"
    assert result.kernel_variant == backend._XPU_DEEPKLOX_SAGE_V2_KERNEL_VARIANT
    assert result.support.status is SupportStatus.SUPPORTED
    assert result.compilation_mode is CompilationMode.CUSTOM_OP
    assert result.requested_support(context).status is SupportStatus.SUPPORTED


@pytest.mark.parametrize(
    "change",
    [
        {"paged_kv": True},
        {"parallel_strategy": ParallelStrategy.ULYSSES},
        {"parallel_strategy": ParallelStrategy.RING},
        {"outer_boundaries": frozenset({OuterBoundary.HSDP})},
    ],
)
def test_xpu_deepklox_sage_v2_unmigrated_contexts(xpu_deepklox_sage_backend, change):
    backend, _ = xpu_deepklox_sage_backend
    impl = backend.SageAttentionImpl(4, 128, 0.17)
    context = replace(ExecutionContext(platform="xpu", require_fullgraph=True), **change)
    result = impl.resolve_execution_path(context, *_contract_inputs(head_size=128), None)
    assert result.support.status is SupportStatus.UNMIGRATED
    assert result.requested_support(context).status is SupportStatus.UNSUPPORTED
