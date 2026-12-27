# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import math
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.attention.backends import bsa_attn
from vllm_omni.diffusion.attention.backends.bsa_attn import (
    BSAAttentionBackend,
    BSAAttentionImpl,
    DeepKLOXBSAAdapter,
)
from vllm_omni.diffusion.attention.backends.registry import DiffusionAttentionBackendEnum
from vllm_omni.diffusion.attention.block_selection.abstract import BlockSelection
from vllm_omni.diffusion.data import BlockSparseAttentionSpec

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _fake_xpu_platform():
    return SimpleNamespace(is_xpu=lambda: True, device_name="xpu")


def _selection(q, block=64, capacity=2):
    rows = (q.shape[0], q.shape[2], math.ceil(q.shape[1] / block))
    indices = torch.arange(capacity, dtype=torch.int32).view(1, 1, 1, capacity).expand(*rows, capacity).contiguous()
    counts = torch.full(rows, capacity, dtype=torch.int32)
    return BlockSelection(indices, counts)


def test_bsa_backend_registration_and_config():
    assert DiffusionAttentionBackendEnum.BSA_ATTN.get_class() is BSAAttentionBackend
    assert BSAAttentionBackend.get_name() == "BSA_ATTN"
    assert BSAAttentionBackend.get_supported_head_sizes() == [128]
    assert BSAAttentionBackend.get_block_sparse_adapter() is DeepKLOXBSAAdapter
    spec = BlockSparseAttentionSpec(
        name="block_sparse",
        config={
            "block_size": [64, 64],
            "selection": {"name": "block_topk", "config": {"target_sparsity": 0.8}},
            "backend": {"require": "BSA_ATTN", "implementation": "auto"},
        },
    )
    assert spec.backend == "BSA_ATTN"
    assert spec.block_size == (64, 64)

    with pytest.raises(ValueError, match="block-sparse-only"):
        BSAAttentionImpl(4, 128, 128**-0.5, False, 4)


def test_bsa_platform_resolution(monkeypatch):
    from vllm_omni.platforms.interface import OmniPlatform, OmniPlatformEnum

    class Platform(OmniPlatform):
        _omni_enum = OmniPlatformEnum.XPU

        @classmethod
        def get_diffusion_attn_backend_cls(cls, *args, **kwargs):
            pytest.fail("Sparse resolution must not run dense provider checks")

    monkeypatch.setattr(bsa_attn, "current_omni_platform", _fake_xpu_platform())
    monkeypatch.setattr(bsa_attn, "_load_bsa_api", lambda: (object(), "0.1.0", frozenset(("fp8", "bf16"))))
    assert (
        Platform.resolve_diffusion_attn_backend("BSA_ATTN", 128, method="block_sparse")
        == "vllm_omni.diffusion.attention.backends.bsa_attn.BSAAttentionBackend"
    )

    class CudaPlatform(Platform):
        _omni_enum = OmniPlatformEnum.CUDA

    with pytest.raises(ValueError, match="adapter supports xpu only"):
        CudaPlatform.resolve_diffusion_attn_backend("BSA_ATTN", 128, method="block_sparse")


def test_bsa_adapter_prepare_selects_precision_and_rejects_unsupported(monkeypatch):
    monkeypatch.setattr(bsa_attn, "current_omni_platform", _fake_xpu_platform())
    monkeypatch.setattr(bsa_attn, "_load_bsa_api", lambda: (object(), "0.1.0", frozenset(("fp8", "bf16"))))
    monkeypatch.setattr(bsa_attn.xpu_utils, "is_xe3p", lambda: True)

    adapter = DeepKLOXBSAAdapter()
    adapter.prepare("auto", 128, 4, 4, torch.device("xpu"), (64, 64))
    assert adapter.precision == "fp8"
    assert adapter.kernel_variant == "deepklox_bsa_fp8_q64"
    assert adapter.dependency_version == "0.1.0"

    adapter.prepare("auto", 128, 4, 4, torch.device("xpu"), (128, 128))
    assert adapter.precision == "bf16"
    assert adapter.kernel_variant == "deepklox_bsa_bf16_q128"

    with pytest.raises(ValueError, match="kernel-ID"):
        adapter.validate_selection("fp8", 128)
    with pytest.raises(ValueError, match="head_dim"):
        adapter.validate_selection("auto", 96)
    with pytest.raises(ValueError, match="XPU tensors"):
        adapter.prepare("auto", 128, 4, 4, torch.device("cpu"), (64, 64))
    with pytest.raises(ValueError, match="head_dim"):
        adapter.prepare("auto", 96, 4, 4, torch.device("xpu"), (64, 64))
    with pytest.raises(ValueError, match="MHA only"):
        adapter.prepare("auto", 128, 4, 2, torch.device("xpu"), (64, 64))
    with pytest.raises(ValueError, match="block_size"):
        adapter.prepare("auto", 128, 4, 4, torch.device("xpu"), (256, 64))

    monkeypatch.setattr(bsa_attn.xpu_utils, "is_xe3p", lambda: False)
    with pytest.raises(ValueError, match="Xe3P"):
        adapter.prepare("auto", 128, 4, 4, torch.device("xpu"), (64, 64))


def test_bsa_adapter_requires_deepklox_bsa_api(monkeypatch):
    monkeypatch.setattr(bsa_attn, "current_omni_platform", _fake_xpu_platform())
    monkeypatch.setitem(sys.modules, "deepklox", None)
    bsa_attn._load_bsa_api.cache_clear()
    try:
        with pytest.raises(ImportError, match="DeepKLOX built for Xe3P"):
            bsa_attn.DeepKLOXBSAAdapter.validate_selection("auto", 128)
    finally:
        bsa_attn._load_bsa_api.cache_clear()


def _fake_bsa_method(
    q_tensor,
    k_tensor,
    v_tensor,
    q2k_block_index,
    block_sparse_num=None,
    block_sizes=None,
    q2k_block_nums=None,
    *,
    sparse_block_size=None,
    layout="bhsd",
): ...


def _fake_bsa_method_without_block_size(
    q_tensor,
    k_tensor,
    v_tensor,
    q2k_block_index,
    block_sparse_num=None,
    block_sizes=None,
    q2k_block_nums=None,
    *,
    layout="bhsd",
): ...


def _fake_deepklox_modules(*, has_sparse_block_size=True, has_fp8=True, has_bf16=True):
    method = _fake_bsa_method if has_sparse_block_size else _fake_bsa_method_without_block_size

    deepklox = ModuleType("deepklox")
    bsa_interface = ModuleType("deepklox.bsa_interface")
    setattr(deepklox, "__version__", "test")
    setattr(
        deepklox,
        "BSA",
        SimpleNamespace(
            block_sparse_attention_fp8_forward=method,
            block_sparse_attention_forward=method,
        ),
    )
    setattr(deepklox, "bsa_interface", bsa_interface)
    setattr(bsa_interface, "_HAS_BSA64", has_fp8)
    setattr(bsa_interface, "_HAS_BSA_BF16", has_bf16)
    return deepklox, bsa_interface


def test_bsa_load_probes_api_signatures_and_families(monkeypatch):
    modules = _fake_deepklox_modules()
    monkeypatch.setitem(sys.modules, "deepklox", modules[0])
    monkeypatch.setitem(sys.modules, "deepklox.bsa_interface", modules[1])
    bsa_attn._load_bsa_api.cache_clear()
    try:
        _, _, families = bsa_attn._load_bsa_api()
        assert families == frozenset(("fp8", "bf16"))
    finally:
        bsa_attn._load_bsa_api.cache_clear()

    modules = _fake_deepklox_modules(has_sparse_block_size=False)
    monkeypatch.setitem(sys.modules, "deepklox", modules[0])
    monkeypatch.setitem(sys.modules, "deepklox.bsa_interface", modules[1])
    bsa_attn._load_bsa_api.cache_clear()
    try:
        with pytest.raises(ImportError, match="Missing FP8 API parameters: sparse_block_size"):
            bsa_attn._load_bsa_api()
    finally:
        bsa_attn._load_bsa_api.cache_clear()

    modules = _fake_deepklox_modules(has_fp8=False, has_bf16=False)
    setattr(
        modules[0],
        "_C",
        SimpleNamespace(bsa64_attn=_fake_bsa_method, bsa_bf16_attn=_fake_bsa_method),
    )
    monkeypatch.setitem(sys.modules, "deepklox", modules[0])
    monkeypatch.setitem(sys.modules, "deepklox.bsa_interface", modules[1])
    bsa_attn._load_bsa_api.cache_clear()
    try:
        with pytest.raises(ImportError, match="_HAS_BSA64/_HAS_BSA_BF16 capability flags"):
            bsa_attn._load_bsa_api()
    finally:
        bsa_attn._load_bsa_api.cache_clear()


def test_bsa_prepare_rejects_missing_precision_family(monkeypatch):
    monkeypatch.setattr(bsa_attn, "current_omni_platform", _fake_xpu_platform())
    monkeypatch.setattr(bsa_attn, "_load_bsa_api", lambda: (object(), "0.1.0", frozenset(("fp8",))))
    monkeypatch.setattr(bsa_attn.xpu_utils, "is_xe3p", lambda: True)

    adapter = DeepKLOXBSAAdapter()
    adapter.prepare("auto", 128, 4, 4, torch.device("xpu"), (64, 64))
    with pytest.raises(ImportError, match="without the BF16 BSA backend"):
        adapter.prepare("auto", 128, 4, 4, torch.device("xpu"), (128, 128))


class _FakeBSA:
    def __init__(self):
        self.calls = []

    def block_sparse_attention_fp8_forward(self, query, key, value, indices, **kwargs):
        self.calls.append(
            (
                "fp8",
                query.is_contiguous(),
                key.is_contiguous(),
                value.is_contiguous(),
                indices.is_contiguous(),
                kwargs["q2k_block_nums"].is_contiguous(),
                indices.is_inference(),
                kwargs["q2k_block_nums"].is_inference(),
                kwargs,
            )
        )
        return {"o_tensor": torch.empty_like(query)}

    def block_sparse_attention_forward(self, query, key, value, indices, **kwargs):
        self.calls.append(
            (
                "bf16",
                query.is_contiguous(),
                key.is_contiguous(),
                value.is_contiguous(),
                indices.is_contiguous(),
                kwargs["q2k_block_nums"].is_contiguous(),
                indices.is_inference(),
                kwargs["q2k_block_nums"].is_inference(),
                kwargs,
            )
        )
        return {"o_tensor": torch.empty_like(query)}


def test_run_deepklox_bsa_uses_external_metadata_api():
    fake = _FakeBSA()
    query = torch.empty(1, 130, 4, 128, dtype=torch.bfloat16)[:, ::2]
    key = torch.empty(1, 258, 4, 128, dtype=torch.bfloat16)[:, ::2]
    value = torch.empty(1, 258, 4, 128, dtype=torch.bfloat16)[:, ::2]
    indices = torch.arange(2, dtype=torch.int32).view(1, 1, 1, 2).expand(1, 4, 3, 2)
    counts = torch.full((1, 4, 3), 2, dtype=torch.int32)

    bsa_attn._run_deepklox_bsa(fake, query, key, value, indices, counts, 64)
    bsa_attn._run_deepklox_bsa(fake, query, key, value, indices, counts, 128)
    assert [call[0] for call in fake.calls] == ["fp8", "bf16"]
    for kind, q_contig, k_contig, v_contig, idx_contig, cnt_contig, idx_inference, cnt_inference, kwargs in fake.calls:
        assert q_contig and k_contig and v_contig and idx_contig and cnt_contig
        assert not idx_inference and not cnt_inference
        assert kwargs["sparse_block_size"] == (64 if kind == "fp8" else 128)
        assert kwargs["layout"] == "bshd"
        assert "block_sparse_num" not in kwargs

    with pytest.raises(ValueError, match="block_size 64 or 128"):
        bsa_attn._run_deepklox_bsa(fake, query, key, value, indices, counts, 256)


def test_run_deepklox_bsa_normalizes_inference_metadata():
    fake = _FakeBSA()
    with torch.inference_mode():
        query = torch.empty(1, 130, 4, 128, dtype=torch.bfloat16)
        key = torch.empty(1, 258, 4, 128, dtype=torch.bfloat16)
        value = torch.empty(1, 258, 4, 128, dtype=torch.bfloat16)
        indices = torch.arange(2, dtype=torch.int32).view(1, 1, 1, 2).expand(1, 4, 3, 2)
        counts = torch.full((1, 4, 3), 2, dtype=torch.int32)
        assert indices.is_inference() and counts.is_inference()
        bsa_attn._run_deepklox_bsa(fake, query, key, value, indices, counts, 64)
    assert fake.calls[0][6:8] == (False, False)


def test_bsa_adapter_execute_dispatches_and_validates(monkeypatch):
    monkeypatch.setattr(bsa_attn, "current_omni_platform", _fake_xpu_platform())
    monkeypatch.setattr(bsa_attn, "_load_bsa_api", lambda: (object(), "0.1.0", frozenset(("fp8", "bf16"))))
    monkeypatch.setattr(bsa_attn.xpu_utils, "is_xe3p", lambda: True)

    adapter = DeepKLOXBSAAdapter()
    adapter.prepare("auto", 128, 4, 4, torch.device("xpu"), (64, 64))
    query = torch.empty(1, 130, 4, 128, dtype=torch.bfloat16)
    key = torch.empty(1, 258, 4, 128, dtype=torch.bfloat16)
    value = torch.empty(1, 258, 4, 128, dtype=torch.bfloat16)
    selection = _selection(query, 64, 2)
    called = []

    def fake_op(q, k, v, indices, counts, block_size):
        called.append((q, k, v, indices, counts, block_size))
        return torch.empty_like(q)

    monkeypatch.setattr(adapter, "validate_inputs", lambda q, k, v: None)
    monkeypatch.setattr(bsa_attn, "_deepklox_bsa_selected_attention_op", fake_op)
    output = adapter.execute(query, key, value, selection, 128**-0.5, (64, 64))
    assert output.shape == query.shape
    assert called[0][-1] == 64

    with pytest.raises(ValueError, match="custom softmax scale"):
        adapter.execute(query, key, value, selection, 0.5, (64, 64))
    with pytest.raises(ValueError, match="prepared for"):
        adapter.execute(query, key, value, selection, 128**-0.5, (128, 128))
    bad = BlockSelection(selection.indices.long(), selection.counts)
    with pytest.raises(ValueError, match="int32"):
        adapter.execute(query, key, value, bad, 128**-0.5, (64, 64))
    bad_rows = BlockSelection(selection.indices[:, :, :1].contiguous(), selection.counts[:, :, :1].contiguous())
    with pytest.raises(ValueError, match="BlockSelection rows"):
        adapter.execute(query, key, value, bad_rows, 128**-0.5, (64, 64))


def test_bsa_adapter_input_validation():
    adapter = object.__new__(DeepKLOXBSAAdapter)
    q = torch.empty(1, 130, 4, 128, dtype=torch.bfloat16)
    k = torch.empty_like(q)
    v = torch.empty_like(q)
    with pytest.raises(ValueError, match="same XPU"):
        adapter.validate_inputs(q, k, v)

    with pytest.raises(ValueError, match="BF16"):
        adapter.validate_inputs(q.half(), k.half(), v.half())
    with pytest.raises(ValueError, match="batch size 1"):
        adapter.validate_inputs(q.repeat(2, 1, 1, 1), k.repeat(2, 1, 1, 1), v.repeat(2, 1, 1, 1))
    with pytest.raises(ValueError, match="MHA only"):
        adapter.validate_inputs(q, k[:, :, :2], v[:, :, :2])
    with pytest.raises(ValueError, match="head_dim=128"):
        adapter.validate_inputs(q[..., :64], k[..., :64], v[..., :64])
