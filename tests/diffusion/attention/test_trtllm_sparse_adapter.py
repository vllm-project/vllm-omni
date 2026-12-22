# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch
from vllm.platforms.interface import DeviceCapability

from vllm_omni.diffusion.attention import selector
from vllm_omni.diffusion.attention.backends import trtllm_attn as provider
from vllm_omni.diffusion.attention.block_selection.abstract import BlockSelection
from vllm_omni.diffusion.data import AttentionConfig
from vllm_omni.platforms.interface import OmniPlatform, OmniPlatformEnum

pytestmark = [pytest.mark.diffusion, pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture
def sm100(monkeypatch):
    monkeypatch.setattr(provider.current_omni_platform, "get_device_capability", lambda index: DeviceCapability(10, 0))


@pytest.mark.parametrize("capability", [DeviceCapability(9, 0), DeviceCapability(12, 0), None])
def test_rejects_unsupported_device_before_import(monkeypatch, capability):
    def get_capability(index):
        assert index == 2
        return capability

    monkeypatch.setattr(provider.current_omni_platform, "get_device_capability", get_capability)
    monkeypatch.setattr(provider.TrtllmSparseAdapter, "_load_api", staticmethod(lambda: pytest.fail("loaded provider")))
    with pytest.raises(ValueError, match=r"compute capability 10\.x"):
        provider.TrtllmSparseAdapter().prepare("auto", 128, 2, 2, torch.device("cuda:2"), (64, 64))


def test_future_provider_owns_kernel_compatibility(monkeypatch, sm100):
    plans = []

    class FutureWrapper:
        def plan(self, **kwargs):
            plans.append(kwargs)

        def run(self, q, k, v, **kwargs):
            return torch.zeros_like(q)

    monkeypatch.setattr(provider.TrtllmSparseAdapter, "_load_api", staticmethod(lambda: (FutureWrapper, "future")))
    adapter = provider.TrtllmSparseAdapter()
    adapter.prepare("auto", 160, 2, 2, torch.device("cuda"), (7, 96))
    q = torch.zeros(1, 14, 2, 160, dtype=torch.float32)
    k = torch.zeros(1, 100, 2, 160, dtype=torch.float32)
    selection = BlockSelection(torch.zeros(1, 2, 2, 1, dtype=torch.int32), torch.ones(1, 2, 2, dtype=torch.int32))
    result = adapter.execute(q, k, k, selection, 0.1, (7, 96))
    assert result.shape == q.shape
    assert plans[0]["head_dim"] == 160
    assert plans[0]["q_block_size"] == 7
    assert plans[0]["kv_block_size"] == 96
    assert plans[0]["q_data_type"] == torch.float32


def test_exact_bit_words_ignore_padding_and_preserve_head_rows():
    indices = torch.tensor([[[[0, 31, 32, 64], [1, 63, -99, 999]]]], dtype=torch.int32).expand(2, 3, 2, 4)
    counts = torch.tensor([[[4, 2]]], dtype=torch.int32).expand(2, 3, 2)
    bits = provider._selected_block_bits(BlockSelection(indices, counts), 65)
    assert bits.dtype == torch.uint32
    assert bits.is_contiguous()
    assert bits.shape == (2, 3, 2, 3)
    expected = torch.tensor([1 + 2**31, 1, 1, 2, 2**31, 0], dtype=torch.int64).reshape(1, 1, 2, 3)
    torch.testing.assert_close(bits.long(), expected.expand_as(bits))


@pytest.mark.parametrize(
    "head_size,heads,kv_heads,device,blocks,message",
    [
        (128, 4, 2, "cuda", (64, 64), "requires MHA"),
        (128, 2, 2, "cpu", (64, 64), "requires CUDA"),
    ],
)
def test_rejects_invalid_contract_before_import(monkeypatch, head_size, heads, kv_heads, device, blocks, message):
    monkeypatch.setattr(provider.TrtllmSparseAdapter, "_load_api", staticmethod(lambda: pytest.fail("loaded provider")))
    with pytest.raises(ValueError, match=message):
        provider.TrtllmSparseAdapter().prepare("auto", head_size, heads, kv_heads, torch.device(device), blocks)


def test_missing_dependency(monkeypatch, sm100):
    adapter = provider.TrtllmSparseAdapter()
    error = ImportError("BlockSparseTSWrapper unavailable")

    def fail():
        raise error

    monkeypatch.setattr(adapter, "_load_api", fail)
    with pytest.raises(ImportError) as result:
        adapter.prepare("auto", 128, 2, 2, torch.device("cuda"), (64, 64))
    assert result.value is error


def test_existing_registry_resolves_adapter_without_dense_probe(monkeypatch):
    class Platform(OmniPlatform):
        _omni_enum = OmniPlatformEnum.CUDA

    monkeypatch.setattr("vllm_omni.platforms.current_omni_platform", Platform)
    monkeypatch.setattr(selector, "_cached_get_backend_cls", lambda *args: pytest.fail("dense probe"))
    config = AttentionConfig(default={"name": "block_sparse", "config": {"backend": {"require": "TRTLLM_ATTN"}}})
    backend, _ = selector.get_attn_backend_for_role("minimax_h3.dit", 128, config)
    assert backend.get_block_sparse_adapter() is provider.TrtllmSparseAdapter
    with pytest.raises(ValueError, match="no kernel-ID interface"):
        provider.TrtllmSparseAdapter.validate_selection("unknown", 128)


def test_provider_error_propagates_without_fallback(monkeypatch):
    error = RuntimeError("provider plan error")

    class FailingWrapper:
        def plan(self, **kwargs):
            raise error

    monkeypatch.setattr(provider.TrtllmSparseAdapter, "_load_api", staticmethod(lambda: (FailingWrapper, "test")))
    q = torch.zeros(1, 64, 1, 128, dtype=torch.bfloat16)
    selection = BlockSelection(torch.zeros(1, 1, 1, 1, dtype=torch.int32), torch.ones(1, 1, 1, dtype=torch.int32))
    with pytest.raises(RuntimeError) as result:
        provider.TrtllmSparseAdapter._run(q, q, q, selection, 0.1, (64, 64))
    assert result.value is error
