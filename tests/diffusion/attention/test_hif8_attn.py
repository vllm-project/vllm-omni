# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Contract tests for the opt-in HIF8_ATTN diffusion backend (no NPU needed)."""

from __future__ import annotations

import os
import sys
import types
from typing import Any

import pytest
import torch

from vllm_omni.diffusion.attention.backends import hif8_attn
from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata, PackedPaddingMetadata
from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionBackend, FlashAttentionImpl
from vllm_omni.diffusion.attention.backends.hif8_attn import Hif8AttnBackend, Hif8AttnImpl
from vllm_omni.diffusion.attention.backends.registry import DiffusionAttentionBackendEnum
from vllm_omni.platforms.npu.attention import hif8_quant_fa

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

_HEADS = 4
_HEAD_DIM = 128
_SCALE = _HEAD_DIM**-0.5
_PARENT_RESULT = "parent-bf16-output"

_REAL_WARM_UP = hif8_quant_fa.warm_up


@pytest.fixture(autouse=True)
def _isolated_fallback_state(monkeypatch):
    monkeypatch.delenv("HIF8_ATTN_STRICT", raising=False)
    monkeypatch.setattr(hif8_quant_fa, "warm_up", lambda: None)
    hif8_attn._FALLBACK_LOGGED.clear()
    yield
    hif8_attn._FALLBACK_LOGGED.clear()


class _Recorder:
    """Callable stand-in that records its calls and returns a fixed result."""

    def __init__(self, result):
        self.calls = []
        self._result = result

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self._result


def _make_impl(**overrides) -> Hif8AttnImpl:
    kwargs = {
        "num_heads": _HEADS,
        "head_size": _HEAD_DIM,
        "softmax_scale": _SCALE,
        "causal": False,
        "num_kv_heads": _HEADS,
    }
    kwargs.update(overrides)
    return Hif8AttnImpl(**kwargs)


def _qkv(total: int, *, dtype=torch.bfloat16, head_dim: int = _HEAD_DIM):
    torch.manual_seed(0)
    shape = (1, total, _HEADS, head_dim)
    return (torch.randn(shape, dtype=dtype), torch.randn(shape, dtype=dtype), torch.randn(shape, dtype=dtype))


def _h3_metadata(used: int, total: int, **overrides) -> AttentionMetadata:
    """AttentionMetadata shaped like MiniMax-H3's single-request ``[real, pad]`` packing."""
    cu = torch.tensor([0, used, total] if used < total else [0, total], dtype=torch.int32)
    kwargs = {
        "attn_mask": None,
        "packed_padding": PackedPaddingMetadata(
            q_length=used, kv_length=used, cu_seqlens_q=cu[:2], cu_seqlens_k=cu[:2]
        ),
        "extra": {
            "cu_seqlens_q": cu,
            "cu_seqlens_k": cu,
            "max_seqlen_q": used,
            "max_seqlen_k": used,
            "valid_kv_length": used,
            "npu_attn_varlen": True,
        },
    }
    kwargs.update(overrides)
    return AttentionMetadata(**kwargs)


def _metadata_cases() -> dict[str, AttentionMetadata]:
    base = _h3_metadata(6, 10)
    ring = _h3_metadata(6, 10)
    ring.extra["npu_attn_varlen"] = False
    kv_quant = _h3_metadata(6, 10)
    kv_quant.extra["kv_cache_dtype"] = "fp8"
    vsa = _h3_metadata(6, 10)
    vsa.extra["vsa_h3_sparsity"] = 0.5
    spans = _h3_metadata(6, 10, full_attn_spans=[(0, 4)])
    mask = _h3_metadata(6, 10, attn_mask=torch.ones(10, 10, dtype=torch.bool))
    multi_doc_cu = torch.tensor([0, 3, 6, 10], dtype=torch.int32)
    multi_doc = AttentionMetadata(
        attn_mask=None,
        packed_padding=PackedPaddingMetadata(
            q_length=3, kv_length=3, cu_seqlens_q=multi_doc_cu[:3], cu_seqlens_k=multi_doc_cu[:3]
        ),
        extra={
            "cu_seqlens_q": multi_doc_cu,
            "cu_seqlens_k": multi_doc_cu,
            "max_seqlen_q": 3,
            "max_seqlen_k": 3,
            "npu_attn_varlen": True,
        },
    )
    no_packed_keys = _h3_metadata(6, 10)
    no_packed_keys.extra = {"npu_attn_varlen": True}
    return {
        "h3": base,
        "ring": ring,
        "kv_quant": kv_quant,
        "vsa": vsa,
        "spans": spans,
        "mask": mask,
        "multi_doc": multi_doc,
        "no_packed_keys": no_packed_keys,
        "none": None,
    }


def _fake_quant_fa(calls):
    def forward(query, key, value, *, softmax_scale):
        calls.append({"q": query, "k": key, "v": value, "softmax_scale": softmax_scale})
        return torch.zeros_like(query)

    return forward


def test_backend_is_an_opt_in_enum_member():
    assert DiffusionAttentionBackendEnum.HIF8_ATTN.get_class() is Hif8AttnBackend
    assert DiffusionAttentionBackendEnum["HIF8_ATTN"] is DiffusionAttentionBackendEnum.HIF8_ATTN
    assert Hif8AttnBackend.get_name() == "HIF8_ATTN"
    assert Hif8AttnBackend.get_impl_cls() is Hif8AttnImpl
    assert Hif8AttnBackend.supported_platforms == ("npu",)
    assert DiffusionAttentionBackendEnum.FLASH_ATTN.get_class() is FlashAttentionBackend
    assert FlashAttentionBackend.get_impl_cls() is FlashAttentionImpl


def test_impl_accepts_the_kwargs_attention_layer_passes():
    impl = Hif8AttnImpl(
        num_heads=_HEADS,
        head_size=_HEAD_DIM,
        softmax_scale=_SCALE,
        causal=False,
        num_kv_heads=_HEADS,
        qkv_layout="BSND",
        prefix="blocks.0.attn",
        backend_kwargs=None,
        role="self",
        computation="self",
        backend_explicit=True,
    )
    assert (impl.num_heads, impl.head_size, impl.num_kv_heads) == (_HEADS, _HEAD_DIM, _HEADS)
    assert impl.softmax_scale == _SCALE
    assert impl.causal is False


def test_impl_warms_up_the_operator_when_it_is_constructed(monkeypatch):
    calls = []
    monkeypatch.setattr(hif8_quant_fa, "warm_up", lambda: calls.append(1))

    _make_impl()

    assert len(calls) == 1


def test_impl_construction_propagates_a_warm_up_failure(monkeypatch):
    def failing_warm_up():
        raise RuntimeError("MindIE-SD is already loaded in this process")

    monkeypatch.setattr(hif8_quant_fa, "warm_up", failing_warm_up)

    with pytest.raises(RuntimeError, match="MindIE-SD"):
        _make_impl()


def test_warm_up_fails_fast_when_mindiesd_is_imported(monkeypatch):
    monkeypatch.setattr(hif8_quant_fa, "_warmed", False)
    monkeypatch.setitem(sys.modules, "mindiesd", types.ModuleType("mindiesd"))

    with pytest.raises(RuntimeError, match="MindIE-SD is already loaded in this process"):
        _REAL_WARM_UP()
    with pytest.raises(RuntimeError, match="MindIE-SD is already loaded in this process"):
        hif8_quant_fa.check_can_warm()


def test_warm_up_fails_fast_when_mindiesd_library_is_mapped(monkeypatch):
    monkeypatch.setattr(hif8_quant_fa, "_warmed", False)
    monkeypatch.setattr(hif8_quant_fa, "mindiesd_vendor_lib_loaded", lambda *args, **kwargs: True)

    with pytest.raises(RuntimeError, match="MindIE-SD is already loaded in this process"):
        _REAL_WARM_UP()
    with pytest.raises(RuntimeError, match="MindIE-SD is already loaded in this process"):
        hif8_quant_fa.check_can_warm()


def test_warm_up_is_a_noop_once_the_operator_is_bound(monkeypatch):
    def must_not_run(*args, **kwargs):
        raise AssertionError("the process map must not be read after a warm-up")

    monkeypatch.setattr(hif8_quant_fa, "_warmed", True)
    monkeypatch.setattr(hif8_quant_fa, "mindiesd_vendor_lib_loaded", must_not_run)

    _REAL_WARM_UP()
    hif8_quant_fa.check_can_warm()


def test_validate_available_fails_fast_when_mindiesd_is_already_loaded(monkeypatch):
    monkeypatch.setattr(hif8_quant_fa, "is_available", lambda: True)
    monkeypatch.setattr(hif8_quant_fa, "check_device_supported", lambda: "Ascend950DT_9582")
    monkeypatch.setattr(hif8_quant_fa, "_warmed", False)
    monkeypatch.setitem(sys.modules, "mindiesd", types.ModuleType("mindiesd"))

    with pytest.raises(RuntimeError, match="MindIE-SD"):
        Hif8AttnBackend.validate_available()


@pytest.mark.parametrize("device_name", ["Ascend910B3", "Ascend910_9391", "Ascend310P3"])
def test_check_device_supported_rejects_other_socs(monkeypatch, device_name):
    fake: Any = types.ModuleType("torch_npu")
    fake.npu = types.SimpleNamespace(get_device_name=lambda device: device_name, current_device=lambda: 0)
    monkeypatch.setitem(sys.modules, "torch_npu", fake)

    with pytest.raises(RuntimeError, match="950PR/950DT"):
        hif8_quant_fa.check_device_supported()


@pytest.mark.parametrize("device_name", ["Ascend950PR_9581", "Ascend950DT_9582"])
def test_check_device_supported_accepts_950(monkeypatch, device_name):
    fake: Any = types.ModuleType("torch_npu")
    fake.npu = types.SimpleNamespace(get_device_name=lambda device: device_name, current_device=lambda: 0)
    monkeypatch.setitem(sys.modules, "torch_npu", fake)

    assert hif8_quant_fa.check_device_supported() == device_name


def test_validate_available_rejects_an_unsupported_device(monkeypatch):
    def failing_device_check():
        raise RuntimeError("HIF8_ATTN needs an Ascend 950PR/950DT device (Atlas A5)")

    monkeypatch.setattr(hif8_quant_fa, "is_available", lambda: True)
    monkeypatch.setattr(hif8_quant_fa, "check_device_supported", failing_device_check)

    with pytest.raises(RuntimeError, match="950PR/950DT"):
        Hif8AttnBackend.validate_available()


def test_mindiesd_vendor_lib_loaded_matches_only_mindiesd_paths(tmp_path):
    maps = tmp_path / "maps"
    cann_line = "7f00-7f01 r-xp 0 00:00 0 /cann/opp/vendors/batch_invariant/op_api/lib/libcust_opapi.so\n"
    mindiesd_line = (
        "7f02-7f03 r-xp 0 00:00 0 /site-packages/mindiesd/ops/vendors/aie_ascendc/op_api/lib/libcust_opapi.so\n"
    )

    maps.write_text(cann_line + mindiesd_line)
    assert hif8_quant_fa.mindiesd_vendor_lib_loaded(str(maps)) is True

    maps.write_text(cann_line)
    assert hif8_quant_fa.mindiesd_vendor_lib_loaded(str(maps)) is False
    assert hif8_quant_fa.mindiesd_vendor_lib_loaded(str(tmp_path / "missing")) is False


@pytest.mark.parametrize(("used", "total"), [(6, 10), (10, 10)])
def test_h3_single_document_call_runs_the_hifloat8_path(monkeypatch, used, total):
    calls: list = []
    monkeypatch.setattr(hif8_quant_fa, "quant_fa_forward", _fake_quant_fa(calls))
    query, key, value = _qkv(total)

    out = _make_impl().forward_npu(query, key, value, _h3_metadata(used, total))

    assert len(calls) == 1
    assert calls[0]["q"].shape == (1, used, _HEADS, _HEAD_DIM)
    assert calls[0]["k"].shape == (1, used, _HEADS, _HEAD_DIM)
    assert calls[0]["v"].shape == (1, used, _HEADS, _HEAD_DIM)
    assert calls[0]["softmax_scale"] == _SCALE
    assert out.shape == query.shape
    assert torch.equal(out[:, used:], torch.zeros_like(out[:, used:]))
    assert hif8_attn._FALLBACK_LOGGED == set()


@pytest.mark.parametrize(
    ("impl_kwargs", "case", "dtype", "head_dim", "reason"),
    [
        pytest.param({"causal": True}, "h3", torch.bfloat16, _HEAD_DIM, "causal attention", id="causal"),
        pytest.param({"num_kv_heads": _HEADS // 2}, "h3", torch.bfloat16, _HEAD_DIM, "GQA", id="gqa"),
        pytest.param({"head_size": 96}, "h3", torch.bfloat16, 96, "head_size=96", id="head-size"),
        pytest.param({}, "h3", torch.float32, _HEAD_DIM, "dtype=torch.float32", id="dtype"),
        pytest.param({}, "none", torch.bfloat16, _HEAD_DIM, "no attention metadata", id="no-metadata"),
        pytest.param({}, "mask", torch.bfloat16, _HEAD_DIM, "caller-provided attention mask", id="attn-mask"),
        pytest.param({}, "kv_quant", torch.bfloat16, _HEAD_DIM, "kv_cache_dtype=fp8", id="kv-cache-dtype"),
        pytest.param({}, "vsa", torch.bfloat16, _HEAD_DIM, "non-default attention mode: vsa_h3_sparsity", id="vsa"),
        pytest.param({}, "spans", torch.bfloat16, _HEAD_DIM, "piecewise attention", id="piecewise"),
        pytest.param({}, "ring", torch.bfloat16, _HEAD_DIM, "ring sequence parallelism", id="ring"),
        pytest.param({}, "multi_doc", torch.bfloat16, _HEAD_DIM, "multi-document packed_padding", id="multi-doc"),
        pytest.param(
            {},
            "no_packed_keys",
            torch.bfloat16,
            _HEAD_DIM,
            "packed metadata is not a single [real, pad] document",
            id="no-packed-keys",
        ),
    ],
)
def test_unsupported_calls_fall_back_to_the_parent(monkeypatch, impl_kwargs, case, dtype, head_dim, reason):
    calls: list = []
    parent = _Recorder(_PARENT_RESULT)
    monkeypatch.setattr(hif8_quant_fa, "quant_fa_forward", _fake_quant_fa(calls))
    monkeypatch.setattr(FlashAttentionImpl, "forward_npu", parent)
    query, key, value = _qkv(10, dtype=dtype, head_dim=head_dim)

    out = _make_impl(**impl_kwargs).forward_npu(query, key, value, _metadata_cases()[case])

    assert out == _PARENT_RESULT
    assert len(parent.calls) == 1
    assert calls == []
    assert len(hif8_attn._FALLBACK_LOGGED) == 1
    assert reason in next(iter(hif8_attn._FALLBACK_LOGGED))


def test_each_fallback_reason_is_logged_once(monkeypatch):
    parent = _Recorder(_PARENT_RESULT)
    monkeypatch.setattr(FlashAttentionImpl, "forward_npu", parent)
    impl = _make_impl(causal=True)
    query, key, value = _qkv(10)

    for _ in range(3):
        assert impl.forward_npu(query, key, value, _h3_metadata(6, 10)) == _PARENT_RESULT

    assert len(parent.calls) == 3
    assert hif8_attn._FALLBACK_LOGGED == {"causal attention"}


def test_strict_mode_turns_a_fallback_into_an_error(monkeypatch):
    parent = _Recorder(_PARENT_RESULT)
    monkeypatch.setattr(FlashAttentionImpl, "forward_npu", parent)
    monkeypatch.setenv("HIF8_ATTN_STRICT", "1")
    query, key, value = _qkv(10)

    with pytest.raises(RuntimeError, match="HIF8_ATTN strict mode: causal attention"):
        _make_impl(causal=True).forward_npu(query, key, value, _h3_metadata(6, 10))

    assert parent.calls == []
    assert hif8_attn._FALLBACK_LOGGED == set()


def test_operator_failure_falls_back_and_strict_mode_raises(monkeypatch):
    def failing_forward(*args, **kwargs):
        raise RuntimeError("boom")

    parent = _Recorder(_PARENT_RESULT)
    monkeypatch.setattr(hif8_quant_fa, "quant_fa_forward", failing_forward)
    monkeypatch.setattr(FlashAttentionImpl, "forward_npu", parent)
    query, key, value = _qkv(10)

    assert _make_impl().forward_npu(query, key, value, _h3_metadata(6, 10)) == _PARENT_RESULT
    assert hif8_attn._FALLBACK_LOGGED == {"quant_flash_attn failed: RuntimeError"}

    monkeypatch.setenv("HIF8_ATTN_STRICT", "1")
    with pytest.raises(RuntimeError, match="quant_flash_attn failed: RuntimeError"):
        _make_impl().forward_npu(query, key, value, _h3_metadata(6, 10))


def _install_fake_operator(monkeypatch, recorded, *, dynamic_quant=None):
    """Register fake ``torch_npu`` / ``cann_ops_transformer`` modules and reset the binding.

    Operator calls land in ``recorded["op_calls"]``; the default fake encoder records its
    arguments in ``recorded["encode"]``.
    """

    def default_dynamic_quant(x, smooth_scales, group_index, dst_type, quant_mode, dst_type_max):
        recorded["encode"] = {"dst_type": dst_type, "quant_mode": quant_mode, "dst_type_max": dst_type_max}
        return torch.zeros_like(x, dtype=torch.uint8), (x.float().abs().amax() / dst_type_max).view(1)

    fake_torch_npu: Any = types.ModuleType("torch_npu")
    fake_torch_npu.npu_dynamic_quant = dynamic_quant or default_dynamic_quant
    monkeypatch.setitem(sys.modules, "torch_npu", fake_torch_npu)

    def fake_op(q, k, v, q_scale, k_scale, v_scale, **kwargs):
        recorded.setdefault("op_calls", []).append(
            {
                "args": (q, k, v, q_scale, k_scale, v_scale),
                "kwargs": kwargs,
                "opp_path_during_call": os.environ.get("ASCEND_CUSTOM_OPP_PATH"),
            }
        )
        return torch.zeros(q.shape, dtype=torch.bfloat16), None

    setattr(fake_op, "MaskMode", types.SimpleNamespace(NO_MASK="NO_MASK"))
    fake_op_module: Any = types.ModuleType("cann_ops_transformer.ops.attention.quant_flash_attn")
    fake_op_module.quant_flash_attn = fake_op
    fake_op_module.quant_flash_attn_metadata = lambda **kwargs: ("metadata", kwargs)
    fake_attention: Any = types.ModuleType("cann_ops_transformer.ops.attention")
    fake_attention.quant_flash_attn = fake_op_module
    fake_ops: Any = types.ModuleType("cann_ops_transformer.ops")
    fake_ops.attention = fake_attention
    fake_root: Any = types.ModuleType("cann_ops_transformer")
    fake_root.ops = fake_ops
    for name, module in (
        ("cann_ops_transformer", fake_root),
        ("cann_ops_transformer.ops", fake_ops),
        ("cann_ops_transformer.ops.attention", fake_attention),
        ("cann_ops_transformer.ops.attention.quant_flash_attn", fake_op_module),
    ):
        monkeypatch.setitem(sys.modules, name, module)

    monkeypatch.setattr(hif8_quant_fa, "_quant_fa", None)
    monkeypatch.setattr(hif8_quant_fa, "_quant_fa_metadata", None)
    monkeypatch.setattr(hif8_quant_fa, "_warmed", False)
    monkeypatch.setattr(hif8_quant_fa, "_fused_encode_ok", True)
    monkeypatch.setenv("ASCEND_CUSTOM_OPP_PATH", "/vendor/opp")
    return fake_torch_npu


def test_binding_hands_descale_and_softmax_scale_to_the_operator(monkeypatch):
    """The operator must receive the dequantization scales, not bare codes.

    Encoding without handing the scale back is what silently drops the
    magnitude of V, so this is checked against a fake operator package.
    """
    recorded: dict = {}
    _install_fake_operator(monkeypatch, recorded)

    query, key, value = _qkv(8)
    out = hif8_quant_fa.quant_fa_forward(query, key, value, softmax_scale=0.25)

    assert out.shape == query.shape
    assert out.dtype == torch.bfloat16
    assert recorded["encode"] == {"dst_type": 290, "quant_mode": "pertensor", "dst_type_max": 15.0}

    call = recorded["op_calls"][0]
    codes, scales = call["args"][:3], call["args"][3:]
    assert [code.dtype for code in codes] == [torch.uint8] * 3
    for scale, tensor in zip(scales, (query, key, value)):
        torch.testing.assert_close(scale, (tensor.float().abs().amax() / 15.0).view(1))
    assert call["kwargs"]["softmax_scale"] == 0.25
    assert call["opp_path_during_call"] is None
    assert os.environ["ASCEND_CUSTOM_OPP_PATH"] == "/vendor/opp"


def test_binding_only_clears_the_opp_path_for_the_first_call(monkeypatch):
    recorded: dict = {}
    _install_fake_operator(monkeypatch, recorded)
    query, key, value = _qkv(8)

    hif8_quant_fa.quant_fa_forward(query, key, value, softmax_scale=0.25)
    hif8_quant_fa.quant_fa_forward(query, key, value, softmax_scale=0.25)

    assert [call["opp_path_during_call"] for call in recorded["op_calls"]] == [None, "/vendor/opp"]
    assert os.environ["ASCEND_CUSTOM_OPP_PATH"] == "/vendor/opp"


def test_binding_falls_back_to_the_reference_encoder_after_a_fused_failure(monkeypatch):
    recorded: dict = {}
    attempts = []

    def failing_dynamic_quant(*args, **kwargs):
        attempts.append(1)
        raise RuntimeError("fused encode unavailable")

    _install_fake_operator(monkeypatch, recorded, dynamic_quant=failing_dynamic_quant)
    cast_calls = []

    def cast_to_fp8(x, dtype):
        cast_calls.append((x, dtype))
        return torch.zeros_like(x, dtype=torch.uint8)

    fake_cd: Any = types.ModuleType("torch_npu._C._cd")
    fake_cd.cast_to_fp8 = cast_to_fp8
    fake_cd.DType = types.SimpleNamespace(hifloat8="hifloat8")
    fake_c: Any = types.ModuleType("torch_npu._C")
    fake_c._cd = fake_cd
    monkeypatch.setitem(sys.modules, "torch_npu._C", fake_c)
    monkeypatch.setitem(sys.modules, "torch_npu._C._cd", fake_cd)

    query, key, value = _qkv(8)
    hif8_quant_fa.quant_fa_forward(query, key, value, softmax_scale=0.25)
    hif8_quant_fa.quant_fa_forward(query, key, value, softmax_scale=0.25)

    assert len(attempts) == 1
    assert len(cast_calls) == 6
    assert hif8_quant_fa._fused_encode_ok is False
    assert all(dtype == "hifloat8" for _, dtype in cast_calls)
    assert float(cast_calls[0][0].abs().max()) == pytest.approx(15.0, rel=1e-2)


def test_is_available_is_false_without_the_operator_package(monkeypatch):
    monkeypatch.setattr(hif8_quant_fa, "_quant_fa", None)
    monkeypatch.setattr(hif8_quant_fa, "_quant_fa_metadata", None)
    monkeypatch.setitem(sys.modules, "cann_ops_transformer", types.ModuleType("cann_ops_transformer"))

    assert hif8_quant_fa.is_available() is False


def test_validate_available_reports_a_missing_operator_package(monkeypatch):
    monkeypatch.setattr(hif8_quant_fa, "is_available", lambda: False)

    with pytest.raises(ImportError, match="cann_ops_transformer"):
        Hif8AttnBackend.validate_available()


@pytest.mark.parametrize(
    ("packed_padding", "expected"),
    [
        pytest.param(
            PackedPaddingMetadata(
                q_length=7, kv_length=7, cu_seqlens_q=torch.tensor([0, 7]), cu_seqlens_k=torch.tensor([0, 7])
            ),
            True,
            id="canonical",
        ),
        pytest.param(
            PackedPaddingMetadata(
                q_length=7, kv_length=8, cu_seqlens_q=torch.tensor([0, 7]), cu_seqlens_k=torch.tensor([0, 8])
            ),
            False,
            id="q-ne-kv",
        ),
        pytest.param(
            PackedPaddingMetadata(
                q_length=9, kv_length=9, cu_seqlens_q=torch.tensor([0, 4, 9]), cu_seqlens_k=torch.tensor([0, 4, 9])
            ),
            False,
            id="three-entry-cu",
        ),
        pytest.param(
            types.SimpleNamespace(
                q_length=torch.tensor(7),
                kv_length=torch.tensor(7),
                cu_seqlens_q=torch.tensor([0, 7]),
                cu_seqlens_k=torch.tensor([0, 7]),
            ),
            False,
            id="tensor-lengths",
        ),
        pytest.param(
            types.SimpleNamespace(q_length=7, kv_length=7, cu_seqlens_q=None, cu_seqlens_k=None),
            False,
            id="no-cu",
        ),
        pytest.param(object(), False, id="not-a-metadata"),
    ],
)
def test_single_doc_packed_padding_predicate(packed_padding, expected):
    assert hif8_attn._is_single_doc_packed_padding(packed_padding) is expected
