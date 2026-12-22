# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import atexit
import builtins
import importlib
import sys
import types
from typing import Any
from unittest.mock import Mock

import pytest
import torch

from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.platforms.xpu import utils as xpu_utils

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


SAGE_ATTN3_MODULE = "vllm_omni.platforms.xpu.attention.sage_attn3"


def load_sage_attn3_module(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delitem(sys.modules, SAGE_ATTN3_MODULE, raising=False)
    return importlib.import_module(SAGE_ATTN3_MODULE)


def test_xpu_import_selects_deepklox_without_importing_cuda_sageattn3(monkeypatch: pytest.MonkeyPatch):
    import vllm_omni.platforms as platforms

    calls = {}

    def fake_kernel(query, key, value, tensor_layout):
        calls["tensor_layout"] = tensor_layout
        return query

    deepklox_module: Any = types.ModuleType("deepklox")
    deepklox_module.__path__ = []
    interface_module: Any = types.ModuleType("deepklox.sageattn_interface")
    interface_module.sageattn_v3_hybrid = fake_kernel
    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "sageattn3":
            raise AssertionError("XPU must not import the CUDA sageattn3 package")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(platforms.current_omni_platform, "is_xpu", lambda: True)
    monkeypatch.setattr("vllm_omni.platforms.xpu.utils.is_xe3p", lambda: True)
    monkeypatch.setitem(sys.modules, "deepklox", deepklox_module)
    monkeypatch.setitem(sys.modules, "deepklox.sageattn_interface", interface_module)
    monkeypatch.setattr(builtins, "__import__", guarded_import)
    sys.modules.pop(SAGE_ATTN3_MODULE, None)

    backend_module = importlib.import_module(SAGE_ATTN3_MODULE)
    query = torch.randn(1, 2, 1, 128)

    assert backend_module._xpu_v3_hybrid_kernel_call(query, query, query) is query
    assert calls["tensor_layout"] == "NHD"


def test_xpu_import_warns_when_deepklox_is_unavailable(monkeypatch: pytest.MonkeyPatch):
    import vllm.logger as vllm_logger

    import vllm_omni.platforms as platforms

    logger = Mock()
    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "deepklox.sageattn_interface":
            raise ImportError("deepklox is unavailable")
        if name == "sageattn3":
            raise AssertionError("XPU must not import the CUDA sageattn3 package")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(platforms.current_omni_platform, "is_xpu", lambda: True)
    monkeypatch.setattr("vllm_omni.platforms.xpu.utils.is_xe3p", lambda: True)
    monkeypatch.setattr(vllm_logger, "init_logger", lambda _: logger)
    monkeypatch.delitem(sys.modules, "deepklox.sageattn_interface", raising=False)
    monkeypatch.delitem(sys.modules, "deepklox", raising=False)
    monkeypatch.setattr(builtins, "__import__", guarded_import)
    sys.modules.pop(SAGE_ATTN3_MODULE, None)

    backend_module = importlib.import_module(SAGE_ATTN3_MODULE)

    assert backend_module._xpu_v3_hybrid_kernel_ready() is False
    logger.warning.assert_called_once_with(
        "DeepKLOX SageAttention V3 Hybrid is not available on XPU; "
        "SAGE_ATTN_3 will fall back to flash attention. Install `deepklox` "
        "with SageAttention V3 support."
    )


def load_xpu_pure_module(monkeypatch: pytest.MonkeyPatch, pure_kernel, *, short_kv: bool):
    """Load sage_attn3 on a fake XPU with SAGE_ATTN3_XPU_KERNEL=pure and a fake deepklox.

    ``short_kv`` mirrors the newer deepklox whose ``sageattn_v3_prequant_accumulate`` takes ``kv_seq_len``.
    """
    import vllm_omni.platforms as platforms

    def accumulate(q_quant, q_scale, k_quant, k_scale, v_quant, v_scale, acc, acc_lse, first):
        raise AssertionError("not called")

    def accumulate_short_kv(q_quant, q_scale, k_quant, k_scale, v_quant, v_scale, acc, acc_lse, first, kv_seq_len=None):
        raise AssertionError("not called")

    deepklox_module: Any = types.ModuleType("deepklox")
    deepklox_module.__path__ = []
    interface_module: Any = types.ModuleType("deepklox.sageattn_interface")
    interface_module.sageattn_v3 = pure_kernel
    interface_module.sageattn_v3_prequant_accumulate = accumulate_short_kv if short_kv else accumulate
    monkeypatch.setattr(platforms.current_omni_platform, "is_xpu", lambda: True)
    monkeypatch.setattr("vllm_omni.platforms.xpu.utils.is_xe3p", lambda: True)
    monkeypatch.setenv("SAGE_ATTN3_XPU_KERNEL", "pure")
    monkeypatch.setitem(sys.modules, "deepklox", deepklox_module)
    monkeypatch.setitem(sys.modules, "deepklox.sageattn_interface", interface_module)
    sys.modules.pop(SAGE_ATTN3_MODULE, None)
    return importlib.import_module(SAGE_ATTN3_MODULE)


def test_xpu_pure_kernel_gets_only_the_valid_kv_prefix(monkeypatch: pytest.MonkeyPatch):
    calls = {}

    def fake_pure(query, key, value, tensor_layout="HND", return_lse=False):
        calls["shapes"] = (tuple(query.shape), tuple(key.shape), tuple(value.shape))
        calls["layout"] = tensor_layout
        return query

    backend_module = load_xpu_pure_module(monkeypatch, fake_pure, short_kv=True)
    assert backend_module.XPUSageAttention3Backend.supports_prefix_kv_slicing is True

    query = torch.randn(1, 192, 2, 128)
    key = torch.randn(1, 192, 2, 128)
    value = torch.randn(1, 192, 2, 128)

    assert backend_module._xpu_v3_hybrid_kernel_call(query, key, value, valid_kv_len=130) is query
    assert calls["shapes"] == ((1, 192, 2, 128), (1, 130, 2, 128), (1, 130, 2, 128))
    assert calls["layout"] == "NHD"

    backend_module._xpu_v3_hybrid_kernel_call(query, key, value)
    assert calls["shapes"][1] == (1, 192, 2, 128)  # no valid length: the whole K/V


def test_xpu_pure_kernel_valid_kv_prefix_matches_a_masked_reference(monkeypatch: pytest.MonkeyPatch):
    """The sliced call is the same attention as masking the padded K/V suffix."""
    import torch.nn.functional as F

    def sdpa_pure(query, key, value, tensor_layout="HND", return_lse=False):
        assert tensor_layout == "NHD"
        q, k, v = (t.transpose(1, 2) for t in (query, key, value))
        return F.scaled_dot_product_attention(q, k, v).transpose(1, 2)

    backend_module = load_xpu_pure_module(monkeypatch, sdpa_pure, short_kv=True)
    torch.manual_seed(0)
    query = torch.randn(1, 96, 2, 128)
    key = torch.randn(1, 96, 2, 128)
    value = torch.randn(1, 96, 2, 128)
    valid = 70

    out = backend_module._xpu_v3_hybrid_kernel_call(query, key, value, valid_kv_len=valid)

    mask = torch.arange(96) < valid
    q, k, v = (t.transpose(1, 2) for t in (query, key, value))
    ref = F.scaled_dot_product_attention(q, k, v, attn_mask=mask.view(1, 1, 1, 96)).transpose(1, 2)
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)


def test_xpu_pure_kernel_without_short_kv_support_does_not_advertise_prefix_slicing(monkeypatch: pytest.MonkeyPatch):
    """An older pure kernel raises on Sq != Skv, so the backend must keep refusing padded sequences."""

    def fake_pure(query, key, value, tensor_layout="HND", return_lse=False):
        return query

    backend_module = load_xpu_pure_module(monkeypatch, fake_pure, short_kv=False)
    assert backend_module.XPUSageAttention3Backend.supports_prefix_kv_slicing is False


def load_xpu_fallback_module(monkeypatch, fallback="mxfp8", blocks="0,33,34,38", *, mock_flash=True):
    import vllm_omni.platforms as platforms

    monkeypatch.setattr(platforms.current_omni_platform, "is_xpu", lambda: True)
    monkeypatch.setattr("vllm_omni.platforms.xpu.utils.is_xe3p", lambda: True)
    monkeypatch.setenv("SAGE_ATTN3_XPU_KERNEL", "hybrid")
    if fallback is None:
        monkeypatch.delenv("SAGE_ATTN_FALLBACK", raising=False)
    else:
        monkeypatch.setenv("SAGE_ATTN_FALLBACK", fallback)
    monkeypatch.setenv("SAGE_ATTN_FORCE_SDPA_BLOCKS", blocks)
    monkeypatch.setenv("SAGE_ATTN_REPORT_FALLBACKS", "1")
    monkeypatch.setenv("SAGE_ATTN_DEBUG_CHECK_FINITE", "0")
    deepklox: Any = types.ModuleType("deepklox")
    deepklox.__path__ = []
    deepklox.sageattn = Mock()
    interface: Any = types.ModuleType("deepklox.sageattn_interface")
    interface.sageattn_v3_hybrid = Mock()
    monkeypatch.setitem(sys.modules, "deepklox", deepklox)
    monkeypatch.setitem(sys.modules, "deepklox.sageattn_interface", interface)
    sys.modules.pop(SAGE_ATTN3_MODULE, None)
    backend = importlib.import_module(SAGE_ATTN3_MODULE)
    atexit.unregister(backend._sage_attn3_report_call_counts)
    if mock_flash:
        monkeypatch.setattr(backend, "_make_xpu_flash_fallback", lambda **kwargs: Mock())
    return backend, deepklox.sageattn


def make_xpu_qkv(shape=(1, 64, 2, 128)):
    """Tensor metadata doubles: contract tests never allocate or launch on XPU."""
    batch, seq, heads, dim = shape
    tensors = []
    for _ in range(3):
        tensor = Mock(spec=torch.Tensor)
        tensor.shape = torch.Size(shape)
        tensor.ndim = 4
        tensor.dtype = torch.bfloat16
        tensor.device = torch.device("xpu:0")
        tensor.stride.return_value = (seq * heads * dim, heads * dim, dim, 1)
        tensors.append(tensor)
    return tensors


def make_fallback_impl(backend, layer=34, **kwargs):
    impl = backend.XPUSageAttention3Impl(num_heads=2, head_size=128, softmax_scale=128**-0.5, **kwargs)
    impl.layer_idx = layer
    return impl


@pytest.mark.parametrize("layer", [0, 33, 34, 38])
@pytest.mark.parametrize("seq", [32, 64, 96, 75600, 32760, 20280, 7800, 46800, 18000])
def test_xpu_forced_mxfp8_uses_whole_nhd_attention_and_v2_numerics(monkeypatch, layer, seq):
    backend, kernel = load_xpu_fallback_module(monkeypatch)
    impl = make_fallback_impl(backend, layer)
    q, k, v = make_xpu_qkv((1, seq, 2, 128))
    result = object()
    kernel.return_value = result

    assert impl.forward_xpu(q, k, v) is result

    kernel.assert_called_once_with(
        q,
        k,
        v,
        tensor_layout="NHD",
        precision="mxfp8",
        is_causal=False,
        sm_scale=128**-0.5,
        smooth_k=False,
        smooth_v=True,
        qk_rotation="rh128",
        rotation_seed=42,
        return_lse=False,
    )
    for tensor in (q, k, v):
        tensor.to.assert_not_called()
        tensor.contiguous.assert_not_called()
        tensor.clone.assert_not_called()
    impl._flash_fallback.forward_xpu.assert_not_called()
    assert backend.get_sage_attn3_call_counts() == {
        "sage": 0,
        "forced_sdpa": 1,
        "cross_sdpa": 0,
        "sdpa_fallback": 0,
        "nonfinite_sdpa": 0,
        "fallback_flash": 0,
        "fallback_sdpa": 0,
        "sage_cached_prefix": 0,
        "fallback_mxfp8": 1,
    }


@pytest.mark.parametrize("layer,blocks", [(1, "0,33,34,38"), (None, "34"), (34, "")])
def test_xpu_mxfp8_does_not_change_unselected_layers(monkeypatch, layer, blocks):
    backend, kernel = load_xpu_fallback_module(monkeypatch, blocks=blocks)
    impl = make_fallback_impl(backend, layer)
    q = torch.randn(1, 64, 2, 128, dtype=torch.bfloat16)
    backend.sageattn_v3_hybrid.return_value = q

    assert impl.forward_xpu(q, q, q) is q
    kernel.assert_not_called()
    backend.sageattn_v3_hybrid.assert_called_once_with(q, q, q, tensor_layout="NHD")
    assert backend.get_sage_attn3_call_counts()["sage"] == 1


def test_xpu_forced_block_uses_extracted_layer_index(monkeypatch):
    backend, kernel = load_xpu_fallback_module(monkeypatch, blocks=" 34, 38,34 ")
    utils: Any = types.ModuleType("vllm.model_executor.models.utils")
    utils.extract_layer_index = Mock(return_value=34)
    monkeypatch.setitem(sys.modules, utils.__name__, utils)
    impl = backend.XPUSageAttention3Impl(
        num_heads=2, head_size=128, softmax_scale=128**-0.5, prefix="transformer.blocks.34.attn1"
    )
    assert impl.layer_idx == 34
    utils.extract_layer_index.assert_called_once_with("transformer.blocks.34.attn1")
    impl.forward_xpu(*make_xpu_qkv())
    kernel.assert_called_once()


@pytest.mark.parametrize(
    "shape,match",
    [
        ((2, 64, 2, 128), "B=1"),
        ((1, 64, 0, 128), "H>0"),
        ((1, 64, 2, 64), "D=128"),
        ((1, 0, 2, 128), "positive sequence"),
        ((1, 419456, 40, 128), "32-bit stride"),
    ],
)
def test_xpu_mxfp8_rejects_unsupported_shapes_without_padding(monkeypatch, shape, match):
    backend, kernel = load_xpu_fallback_module(monkeypatch)
    impl = make_fallback_impl(backend)
    with pytest.raises(ValueError, match=match):
        impl.forward_xpu(*make_xpu_qkv(shape))
    kernel.assert_not_called()
    impl._flash_fallback.forward_xpu.assert_not_called()


@pytest.mark.parametrize("index", range(3))
@pytest.mark.parametrize("invalid", ["rank", "dtype", "cpu", "device", "shape"])
def test_xpu_mxfp8_validates_each_original_tensor(monkeypatch, index, invalid):
    backend, kernel = load_xpu_fallback_module(monkeypatch)
    impl = make_fallback_impl(backend)
    tensors = make_xpu_qkv()
    tensor = tensors[index]
    if invalid == "rank":
        tensor.ndim = 3
        match = "rank-4"
    elif invalid == "dtype":
        tensor.dtype = torch.float16
        match = "BF16"
    elif invalid == "cpu":
        tensor.device = torch.device("cpu")
        match = "same XPU"
    elif invalid == "device":
        tensor.device = torch.device("xpu:1")
        match = "same XPU"
    elif invalid == "shape":
        tensor.shape = torch.Size((1, 64, 1, 128))
        match = "identical"
    with pytest.raises(ValueError, match=match):
        impl.forward_xpu(*tensors)
    kernel.assert_not_called()
    for tensor in tensors:
        tensor.to.assert_not_called()
        tensor.clone.assert_not_called()


@pytest.mark.parametrize("index", range(3))
@pytest.mark.parametrize("stride", [(49152, 768, 128, 1), (1, 256, 128, 1)])
def test_xpu_mxfp8_packs_noncanonical_inputs(monkeypatch, index, stride):
    backend, kernel = load_xpu_fallback_module(monkeypatch)
    impl = make_fallback_impl(backend)
    tensors = make_xpu_qkv()
    packed = make_xpu_qkv()[index]
    tensors[index].stride.return_value = stride
    tensors[index].clone.return_value = packed

    result = impl.forward_xpu(*tensors)

    expected = list(tensors)
    expected[index] = packed
    kernel.assert_called_once()
    assert kernel.call_args.args == tuple(expected)
    assert result is kernel.return_value
    tensors[index].clone.assert_called_once_with(memory_format=torch.contiguous_format)
    for other in range(3):
        if other != index:
            tensors[other].clone.assert_not_called()
    impl._flash_fallback.forward_xpu.assert_not_called()


@pytest.mark.parametrize("kwargs", [{"causal": True}, {"dropout_p": 0.1}])
def test_xpu_mxfp8_rejects_causal_and_dropout(monkeypatch, kwargs):
    backend, kernel = load_xpu_fallback_module(monkeypatch)
    impl = make_fallback_impl(backend, **kwargs)
    with pytest.raises(ValueError, match="non-causal attention and dropout_p=0"):
        impl.forward_xpu(*make_xpu_qkv())
    kernel.assert_not_called()


def test_xpu_mxfp8_rejects_custom_scale(monkeypatch):
    backend, kernel = load_xpu_fallback_module(monkeypatch)
    with pytest.raises(ValueError, match="custom softmax scale"):
        backend.XPUSageAttention3Impl(num_heads=2, head_size=128, softmax_scale=1.0)
    kernel.assert_not_called()


@pytest.mark.parametrize(
    "field",
    [
        "attn_mask",
        "joint_attn_mask",
        "joint_query",
        "joint_key",
        "joint_value",
        "full_attn_spans",
        "query_ranges",
        "packed_padding",
    ],
)
def test_xpu_mxfp8_rejects_attention_metadata_semantics(monkeypatch, field):
    backend, kernel = load_xpu_fallback_module(monkeypatch)
    metadata = AttentionMetadata(**{field: object()})
    with pytest.raises(ValueError, match="masks, packed/varlen attention or valid K/V prefixes"):
        make_fallback_impl(backend).forward_xpu(*make_xpu_qkv(), metadata)
    kernel.assert_not_called()


@pytest.mark.parametrize("field", ["valid_kv_length", "cu_seqlens_q", "cu_seqlens_k", "max_seqlen_q", "max_seqlen_k"])
def test_xpu_mxfp8_rejects_prefix_and_varlen_extra(monkeypatch, field):
    backend, kernel = load_xpu_fallback_module(monkeypatch)
    metadata = AttentionMetadata(extra={field: 32})
    with pytest.raises(ValueError, match="valid K/V prefixes"):
        make_fallback_impl(backend).forward_xpu(*make_xpu_qkv(), metadata)
    kernel.assert_not_called()


def test_xpu_mxfp8_ignores_unknown_metadata(monkeypatch):
    backend, kernel = load_xpu_fallback_module(monkeypatch)
    make_fallback_impl(backend).forward_xpu(*make_xpu_qkv(), AttentionMetadata(extra={"unrelated": True}))
    kernel.assert_called_once()


@pytest.mark.parametrize(
    "error",
    [
        ValueError("precision='mxfp8' is only supported on CRI (Xe3p)"),
        RuntimeError("This extension was built without the V2 SageAttention backend"),
        RuntimeError("device launch failed"),
    ],
)
def test_xpu_mxfp8_does_not_silently_downgrade_on_kernel_errors(monkeypatch, error):
    backend, kernel = load_xpu_fallback_module(monkeypatch)
    impl = make_fallback_impl(backend)
    kernel.side_effect = error
    with pytest.raises(type(error), match=str(error).replace("(", r"\(").replace(")", r"\)")):
        impl.forward_xpu(*make_xpu_qkv())
    impl._flash_fallback.forward_xpu.assert_not_called()
    assert backend.get_sage_attn3_call_counts()["fallback_mxfp8"] == 0


def test_xpu_mxfp8_missing_public_op_is_actionable(monkeypatch):
    backend, _ = load_xpu_fallback_module(monkeypatch)
    monkeypatch.delattr(sys.modules["deepklox"], "sageattn")
    impl = make_fallback_impl(backend)
    with pytest.raises(RuntimeError, match="requires deepklox.sageattn with SageAttention V2 support"):
        impl.forward_xpu(*make_xpu_qkv())
    impl._flash_fallback.forward_xpu.assert_not_called()


@pytest.mark.parametrize("reason", ["cross", "contract", "missing", "unsupported", "nonfinite"])
def test_xpu_mxfp8_generic_safety_fallback_still_uses_flash(monkeypatch, reason):
    backend, kernel = load_xpu_fallback_module(monkeypatch)
    impl = make_fallback_impl(backend, layer=34 if reason == "cross" else 1)
    q = torch.randn(1, 64, 2, 128, dtype=torch.bfloat16)
    k = q
    expected_reason = "sdpa_fallback"
    if reason == "cross":
        k = q[:, :32]
        expected_reason = "cross_sdpa"
    elif reason == "contract":
        impl.causal = True
    elif reason == "missing":
        monkeypatch.setattr(backend, "_xpu_v3_hybrid_available", False)
    elif reason == "unsupported":
        backend.sageattn_v3_hybrid.side_effect = RuntimeError("requires CRI (Xe3P)")
    else:
        monkeypatch.setattr(backend, "_SAGE_ATTN3_DEBUG_CHECK_FINITE", True)
        backend.sageattn_v3_hybrid.return_value = torch.full_like(q, float("nan"))
        expected_reason = "nonfinite_sdpa"
    impl._flash_fallback.forward_xpu.return_value = q
    assert impl.forward_xpu(q, k, k) is q
    kernel.assert_not_called()
    impl._flash_fallback.forward_xpu.assert_called_once()
    counts = backend.get_sage_attn3_call_counts()
    assert counts[expected_reason] == counts["fallback_flash"] == 1
    assert counts["fallback_mxfp8"] == 0


@pytest.mark.parametrize("role", ["cross", "cross_audio"])
def test_xpu_mxfp8_equal_length_cross_attention_remains_safe(monkeypatch, role):
    backend, kernel = load_xpu_fallback_module(monkeypatch)
    impl = make_fallback_impl(backend, role=role)
    q = torch.randn(1, 64, 2, 128, dtype=torch.bfloat16)
    impl._flash_fallback.forward_xpu.return_value = q
    assert impl.forward_xpu(q, q, q) is q
    kernel.assert_not_called()
    backend.sageattn_v3_hybrid.assert_not_called()
    counts = backend.get_sage_attn3_call_counts()
    assert counts["cross_sdpa"] == counts["fallback_flash"] == 1


@pytest.mark.parametrize("fallback", [None, "flash", "sdpa"])
def test_xpu_original_forced_fallback_defaults_are_preserved(monkeypatch, fallback):
    backend, kernel = load_xpu_fallback_module(monkeypatch, fallback=fallback)
    impl = make_fallback_impl(backend)
    q = torch.randn(1, 64, 2, 128, dtype=torch.bfloat16)
    if fallback == "sdpa":
        assert backend._SAGE_ATTN3_FALLBACK == "sdpa"
        impl._flash_fallback = None
    else:
        impl._flash_fallback.forward_xpu.return_value = q
    result = impl.forward_xpu(q, q, q)
    assert result.shape == q.shape
    if fallback == "sdpa":
        ref = torch.nn.functional.scaled_dot_product_attention(
            q.float().transpose(1, 2),
            q.float().transpose(1, 2),
            q.float().transpose(1, 2),
        ).transpose(1, 2)
        torch.testing.assert_close(result.float(), ref, atol=2e-2, rtol=2e-2)
    kernel.assert_not_called()
    counts = backend.get_sage_attn3_call_counts()
    assert counts["forced_sdpa"] == 1
    assert counts["fallback_sdpa" if fallback == "sdpa" else "fallback_flash"] == 1
    assert counts["fallback_mxfp8"] == 0


@pytest.mark.parametrize("fallback", [None, "flash", "sdpa", "mxfp8"])
def test_xpu_fallback_factory_preserves_safe_flash_selection(monkeypatch, fallback):
    backend, _ = load_xpu_fallback_module(monkeypatch, fallback=fallback, mock_flash=False)
    fa: Any = types.ModuleType("vllm_omni.diffusion.attention.backends.utils.fa")
    fa.HAS_FLASH_ATTN = True
    flash: Any = types.ModuleType("vllm_omni.diffusion.attention.backends.flash_attn")
    flash.FlashAttentionImpl = Mock()
    monkeypatch.setitem(sys.modules, fa.__name__, fa)
    monkeypatch.setitem(sys.modules, flash.__name__, flash)
    result = backend._make_xpu_flash_fallback(num_heads=2, head_size=128)
    if fallback == "sdpa":
        assert result is None
        flash.FlashAttentionImpl.assert_not_called()
    else:
        assert result is flash.FlashAttentionImpl.return_value
        flash.FlashAttentionImpl.assert_called_once_with(num_heads=2, head_size=128)


@pytest.mark.parametrize("flash_failure", [False, True])
def test_xpu_mxfp8_safe_fallback_without_flash_uses_sdpa(monkeypatch, flash_failure):
    backend, kernel = load_xpu_fallback_module(monkeypatch)
    impl = make_fallback_impl(backend)
    if flash_failure:
        impl._flash_fallback.forward_xpu.side_effect = RuntimeError("unsupported flash shape")
    else:
        impl._flash_fallback = None
    q = torch.randn(1, 64, 2, 128, dtype=torch.bfloat16)
    k = q[:, :32]
    ref = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        k.transpose(1, 2),
    ).transpose(1, 2)
    result = impl.forward_xpu(q, k, k)
    torch.testing.assert_close(result, ref)
    assert impl._flash_fallback is None
    kernel.assert_not_called()
    assert backend.get_sage_attn3_call_counts()["fallback_sdpa"] == 1


def test_xpu_mxfp8_debug_nonfinite_uses_safe_flash(monkeypatch):
    backend, kernel = load_xpu_fallback_module(monkeypatch)
    impl = make_fallback_impl(backend)
    monkeypatch.setattr(backend, "_SAGE_ATTN3_DEBUG_CHECK_FINITE", True)
    kernel.return_value = torch.tensor(float("nan"))
    result = torch.zeros(1, 64, 2, 128, dtype=torch.bfloat16)
    impl._flash_fallback.forward_xpu.return_value = result
    assert impl.forward_xpu(*make_xpu_qkv()) is result
    counts = backend.get_sage_attn3_call_counts()
    assert counts["nonfinite_sdpa"] == counts["fallback_flash"] == 1
    assert counts["fallback_mxfp8"] == 0


def test_xpu_mxfp8_reporting_reset_and_snapshot(monkeypatch, capsys):
    backend, _ = load_xpu_fallback_module(monkeypatch)
    make_fallback_impl(backend).forward_xpu(*make_xpu_qkv())
    snapshot = backend.get_sage_attn3_call_counts()
    backend._sage_attn3_report_call_counts()
    assert "fallback_mxfp8=1" in capsys.readouterr().out
    backend.reset_sage_attn3_call_counts()
    assert snapshot["fallback_mxfp8"] == 1
    assert all(value == 0 for value in backend.get_sage_attn3_call_counts().values())
    monkeypatch.setattr(backend, "_SAGE_ATTN3_REPORT_FALLBACKS", False)
    make_fallback_impl(backend).forward_xpu(*make_xpu_qkv())
    assert all(value == 0 for value in backend.get_sage_attn3_call_counts().values())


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
def load_xpu_hybrid_module(
    monkeypatch: pytest.MonkeyPatch,
    hybrid_kernel,
    *,
    flash_installed: bool = True,
    fallback: str | None = None,
):
    """Load sage_attn3 on a fake XPU with the (default) hybrid kernel, call counting on, and flash reported
    installed or not -- which decides whether masked / piecewise calls can be accepted."""
    import vllm_omni.diffusion.attention.backends.utils.fa as fa
    import vllm_omni.platforms as platforms

    deepklox_module: Any = types.ModuleType("deepklox")
    deepklox_module.__path__ = []
    interface_module: Any = types.ModuleType("deepklox.sageattn_interface")
    interface_module.sageattn_v3_hybrid = hybrid_kernel
    monkeypatch.setattr(platforms.current_omni_platform, "is_xpu", lambda: True)
    monkeypatch.setattr("vllm_omni.platforms.xpu.utils.is_xe3p", lambda: True)
    monkeypatch.setattr(fa, "HAS_FLASH_ATTN", flash_installed)
    monkeypatch.delenv("SAGE_ATTN3_XPU_KERNEL", raising=False)
    if fallback is None:
        monkeypatch.delenv("SAGE_ATTN_FALLBACK", raising=False)
    else:
        monkeypatch.setenv("SAGE_ATTN_FALLBACK", fallback)
    monkeypatch.setenv("SAGE_ATTN_REPORT_FALLBACKS", "1")
    monkeypatch.setitem(sys.modules, "deepklox", deepklox_module)
    monkeypatch.setitem(sys.modules, "deepklox.sageattn_interface", interface_module)
    sys.modules.pop(SAGE_ATTN3_MODULE, None)
    return importlib.import_module(SAGE_ATTN3_MODULE)


class _FlashStub:
    """Stands in for the FlashAttentionImpl fallback; records the metadata it was handed."""

    def __init__(self):
        self.calls = []

    def forward_xpu(self, query, key, value, attn_metadata=None):
        self.calls.append(attn_metadata)
        return torch.zeros_like(query)


def _xpu_impl(backend_module):
    impl = backend_module.XPUSageAttention3Impl(2, 128, 128**-0.5, prefix="transformer_blocks.3.attn")
    impl._flash_fallback = _FlashStub()
    return impl


def test_xpu_declares_flash_attn_as_its_mask_fallback(monkeypatch: pytest.MonkeyPatch):
    """The V3 kernel takes no mask; on XPU the backend names FLASH_ATTN for the layer to serve masked calls."""

    def kernel(*args, **kwargs):
        raise AssertionError("the V3 kernel takes no mask")

    backend_module = load_xpu_hybrid_module(monkeypatch, kernel)
    backend = backend_module.XPUSageAttention3Backend
    assert backend.get_mask_fallback_backend() == "FLASH_ATTN"
    assert backend.supports_attention_mask() is True
    assert backend.supports_piecewise_spans is True
    # A masked call that bypasses the layer must not reach the kernel with its mask dropped.
    impl = _xpu_impl(backend_module)
    q = torch.randn(1, 96, 2, 128)
    with pytest.raises(ValueError, match="serves them through FLASH_ATTN"):
        impl.forward_xpu(q, q, q, AttentionMetadata(full_attn_spans=[[(16, 96)]]))
    assert impl._flash_fallback.calls == []


def test_xpu_without_flash_declares_no_mask_fallback(monkeypatch: pytest.MonkeyPatch):
    """torch SDPA here would drop the mask, so without flash the backend keeps refusing masks."""
    backend_module = load_xpu_hybrid_module(monkeypatch, Mock(), flash_installed=False)
    backend = backend_module.XPUSageAttention3Backend
    assert backend.get_mask_fallback_backend() is None
    assert backend.supports_attention_mask() is False
    assert backend.supports_piecewise_spans is False


def test_xpu_mxfp8_keeps_flash_mask_fallback(monkeypatch: pytest.MonkeyPatch):
    backend_module = load_xpu_hybrid_module(monkeypatch, Mock(), fallback="mxfp8")
    backend = backend_module.XPUSageAttention3Backend
    assert backend.get_mask_fallback_backend() == "FLASH_ATTN"
    assert backend.supports_attention_mask() is True
    assert backend.supports_piecewise_spans is True


def test_xpu_sdpa_fallback_keeps_rejecting_masks(monkeypatch: pytest.MonkeyPatch):
    backend_module = load_xpu_hybrid_module(monkeypatch, Mock(), fallback="sdpa")
    backend = backend_module.XPUSageAttention3Backend
    assert backend.get_mask_fallback_backend() is None
    assert backend.supports_attention_mask() is False
    assert backend.supports_piecewise_spans is False


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("requires CRI hardware", True),
        ("requires CRI (Xe3P)", True),
        ("only supported on Xe3P", True),
        ("built without the SageAttention V3 Hybrid kernel", True),
        ("this descriptor is invalid", False),
        ("failed to load script", False),
    ],
)
def test_xpu_v3_hybrid_unsupported_matches_only_platform_errors(monkeypatch, message, expected):
    load_xpu_hybrid_module(monkeypatch, Mock())
    assert xpu_utils.is_deepklox_unsupported_device_error(RuntimeError(message)) is expected


def test_xpu_cached_prefix_kv_runs_the_kernel_with_kv_longer_than_q(monkeypatch: pytest.MonkeyPatch):
    calls = {}

    def kernel(query, key, value, tensor_layout="HND"):
        calls["shapes"] = (tuple(query.shape), tuple(key.shape))
        return query

    backend_module = load_xpu_hybrid_module(monkeypatch, kernel)
    impl = _xpu_impl(backend_module)
    q = torch.randn(1, 64, 2, 128)
    kv = torch.randn(1, 64 + 24, 2, 128)  # 24-token cached prefix + the 64 target tokens

    impl.forward_xpu(q, kv, kv, AttentionMetadata(extra={"cached_prefix_kv": True}))

    assert calls["shapes"] == ((1, 64, 2, 128), (1, 88, 2, 128))
    assert impl._flash_fallback.calls == []
    counts = backend_module.get_sage_attn3_call_counts()
    assert counts["sage"] == 1 and counts["sage_cached_prefix"] == 1


def test_xpu_unmarked_kv_longer_than_q_keeps_the_fallback(monkeypatch: pytest.MonkeyPatch):
    """Without the cached_prefix_kv opt-in a seq_q != seq_kv call (cross-attention) still goes to flash."""

    def kernel(*args, **kwargs):
        raise AssertionError("unmarked seq_q != seq_kv must not reach the kernel")

    backend_module = load_xpu_hybrid_module(monkeypatch, kernel)
    impl = _xpu_impl(backend_module)
    q = torch.randn(1, 64, 2, 128)
    kv = torch.randn(1, 88, 2, 128)

    impl.forward_xpu(q, kv, kv, None)

    assert len(impl._flash_fallback.calls) == 1
    assert backend_module.get_sage_attn3_call_counts()["cross_sdpa"] == 1


def test_xpu_cached_prefix_falls_back_when_the_kernel_rejects_longer_kv(monkeypatch: pytest.MonkeyPatch):
    """An older deepklox requires identical Q/K/V shapes: fall back once, then stop offering longer K/V."""
    seen = []

    def kernel(query, key, value, tensor_layout="HND"):
        seen.append(tuple(key.shape))
        raise ValueError("sageattn_v3_hybrid requires identical [B,H,S,D] shapes")

    backend_module = load_xpu_hybrid_module(monkeypatch, kernel)
    impl = _xpu_impl(backend_module)
    q = torch.randn(1, 64, 2, 128)
    kv = torch.randn(1, 88, 2, 128)
    marked = AttentionMetadata(extra={"cached_prefix_kv": True})

    impl.forward_xpu(q, kv, kv, marked)
    impl.forward_xpu(q, kv, kv, marked)

    assert seen == [(1, 88, 2, 128)]  # tried once only
    assert len(impl._flash_fallback.calls) == 2
    assert backend_module._xpu_v3_longer_kv_ok is False


def test_xpu_deep_symm_pure_pads_q_to_the_kv_length(monkeypatch: pytest.MonkeyPatch):
    """DeepSymm's attn_mxfp4_prepare needs one Q/K/V shape: Q is zero-padded and the padded rows dropped."""
    import torch.nn.functional as F

    def prepare(q, k, v, tensor_layout="HND", valid_kv_len=None):
        assert q.shape == k.shape == v.shape
        return (q, k, v), None

    def from_prepared(prepared_q, prepared_kv, valid_kv_len=None):
        q, k, v = (t.transpose(1, 2) for t in prepared_q)
        return F.scaled_dot_product_attention(q, k, v).transpose(1, 2)

    mxfp4_module: Any = types.ModuleType("deep_symm.ring_attn.mxfp4")
    mxfp4_module.attn_mxfp4_prepare = prepare
    mxfp4_module.attn_mxfp4_from_prepared = from_prepared
    for name in ("deep_symm", "deep_symm.ring_attn"):
        module = types.ModuleType(name)
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setitem(sys.modules, "deep_symm.ring_attn.mxfp4", mxfp4_module)
    backend_module = load_sage_attn3_module(monkeypatch)
    torch.manual_seed(0)
    q = torch.randn(1, 64, 2, 128)
    k = torch.randn(1, 88, 2, 128)
    v = torch.randn(1, 88, 2, 128)

    out = backend_module._xpu_v3_pure_deep_symm_call(q, k, v, None)

    ref = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)
    assert out.shape == q.shape
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)
