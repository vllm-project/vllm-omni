# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from unittest.mock import Mock

import pytest
import torch

from vllm_omni.diffusion.attention.backends.fastvideo_vsa import FastVideoVSAImpl
from vllm_omni.diffusion.attention.ops import cluster_vsa
from vllm_omni.diffusion.attention.ops.block_sparse import resolve_block_sparse_provider
from vllm_omni.diffusion.data import AttentionSpec
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.fixture(autouse=True)
def clear_caches():
    caches = (resolve_block_sparse_provider, cluster_vsa.require_cluster_vsa)
    for fn in caches:
        fn.cache_clear()
    yield
    for fn in caches:
        fn.cache_clear()


def test_cluster_vsa_requires_explicit_routing_and_bf16():
    spec = AttentionSpec(backend="FASTVIDEO_VSA", fastvideo_vsa_provider="clustervsa")
    assert spec.backend_kwargs()["provider"] == "clustervsa"
    with pytest.raises(ValueError, match="explicit block routing"):
        FastVideoVSAImpl(num_heads=2, head_size=128, softmax_scale=128**-0.5, backend_kwargs=spec.backend_kwargs())
    with pytest.raises(ValueError, match="Sage"):
        AttentionSpec(backend="FASTVIDEO_VSA", fastvideo_vsa_provider="clustervsa", fastvideo_vsa_precision="sage")
    with pytest.raises(ValueError, match="BF16"):
        resolve_block_sparse_provider("clustervsa", "bf16", torch.device("cuda:3"), torch.float16, 128)


@pytest.mark.parametrize("capability", [(9, 0), (10, 0), (12, 1), None])
def test_cluster_vsa_checks_operand_device_before_build(monkeypatch, capability):
    cap = Mock(return_value=capability)
    loader = Mock()
    monkeypatch.setattr(current_omni_platform, "get_device_capability", cap)
    monkeypatch.setattr(cluster_vsa, "_load_kernel", loader)
    with pytest.raises(ValueError, match="SM120"):
        resolve_block_sparse_provider("clustervsa", "bf16", torch.device("cuda:3"), torch.bfloat16, 128)
    cap.assert_called_once_with(3)
    loader.assert_not_called()


def test_auto_keeps_flashinfer_on_capture_or_build_failure(monkeypatch):
    device = torch.device("cuda:1")
    monkeypatch.setattr(current_omni_platform, "get_device_capability", lambda _: (12, 0))
    monkeypatch.setattr(current_omni_platform, "is_graph_capturing", lambda: True)
    loader = Mock(return_value=None)
    monkeypatch.setattr(cluster_vsa, "_load_kernel", loader)
    assert not cluster_vsa.can_use_cluster_vsa(device)
    loader.assert_not_called()
    monkeypatch.setattr(current_omni_platform, "is_graph_capturing", lambda: False)
    assert not cluster_vsa.can_use_cluster_vsa(device)
    with pytest.raises(ImportError, match="sm_120a"):
        resolve_block_sparse_provider("clustervsa", "bf16", device, torch.bfloat16, 128, 128)
