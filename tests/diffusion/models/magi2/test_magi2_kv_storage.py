# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Storage budget and copy semantics for MAGI-2 video KV replay."""

from unittest.mock import Mock

import pytest
import torch

from vllm_omni.diffusion.models.magi2 import kv_storage
from vllm_omni.diffusion.models.magi2.kv_storage import KVPolicy, load_kv, store_kv
from vllm_omni.diffusion.models.magi2.parallel import Magi2ParallelGroup

pytestmark = [pytest.mark.diffusion, pytest.mark.core_model, pytest.mark.cpu]

_SINGLE = Magi2ParallelGroup(None, 1, 0)
_GIB = 1024**3


@pytest.mark.parametrize("value", [0, -1, float("inf"), float("nan"), True, "0.5"])
def test_invalid_kv_budget(value):
    with pytest.raises(ValueError, match="max_gib"):
        KVPolicy(max_gib=value)
    with pytest.raises(ValueError, match="headroom_gib"):
        KVPolicy(headroom_gib=value)


def test_policy_uses_video_prefix_across_all_layers():
    k = torch.empty(12, 2, 4, dtype=torch.bfloat16)
    v = torch.empty_like(k, dtype=torch.float32)
    size = 10 * 2 * 4 * (2 + 4) * 36
    assert KVPolicy(max_gib=size / _GIB).select(k, v, 10, 36, _SINGLE) == "gpu"
    assert KVPolicy(max_gib=(size - 1) / _GIB).select(k, v, 10, 36, _SINGLE) == "cpu"
    with pytest.raises(ValueError, match="offload"):
        KVPolicy(offload="unknown")


@pytest.mark.parametrize(("policy", "mode"), [("never", "disabled"), ("fallback", "cpu")])
def test_one_rank_vetoes_gpu_for_all(monkeypatch, policy, mode):
    group = Magi2ParallelGroup(None, 4, 1)
    vote = Mock(return_value=False)
    monkeypatch.setattr(kv_storage, "agree_enabled", vote)
    x = torch.empty(4, 1, 8)
    assert KVPolicy(policy).select(x, x, 4, 36, group) == mode
    vote.assert_called_once_with(group, True)


@pytest.mark.parametrize(
    ("size", "reserve", "explicit"),
    [
        (16384, 8192, None),
        (_GIB // 4, 4 * _GIB, None),
        (3 * _GIB, 6 * _GIB, None),
        (8 * _GIB, 12 * _GIB, None),
        (8 * _GIB, _GIB // 2, 0.5),
    ],
)
def test_gpu_budget_reuses_allocator_slack_and_reserves_headroom(monkeypatch, size, reserve, explicit):
    device = torch.device("cuda", 0)
    free = Mock(return_value=size + reserve - 4096)
    monkeypatch.setattr(kv_storage.current_omni_platform, "get_free_memory", free)
    monkeypatch.setattr(torch.accelerator, "memory_reserved", lambda _: 8192)
    monkeypatch.setattr(torch.accelerator, "memory_allocated", lambda _: 4096)
    policy = KVPolicy(headroom_gib=explicit)
    assert policy._fits(device, size)
    free.return_value -= 1
    assert not policy._fits(device, size)
    free.side_effect = RuntimeError("memory query unavailable")
    assert not policy._fits(device, size)


@pytest.mark.parametrize(("policy", "mode"), [("always", "cpu"), ("gpu", "gpu")])
def test_forced_storage_owns_prefix_and_avoids_extra_copies(monkeypatch, policy, mode):
    vote = Mock()
    monkeypatch.setattr(kv_storage, "agree_enabled", vote)
    k, v = torch.arange(64).view(4, 2, 8).chunk(2, dim=1)
    chosen = KVPolicy(policy).select(k, v, 3, 36, _SINGLE)
    assert chosen == mode
    vote.assert_not_called()
    pair = store_kv(k, v, 3, chosen)
    k.zero_()
    v.zero_()
    expected = torch.arange(48).view(3, 2, 8)
    torch.testing.assert_close(torch.cat(pair, dim=1), expected)
    assert load_kv(pair, k.device) is pair
    with pytest.raises(ValueError, match="disabled"):
        store_kv(k, v, 3, "disabled")


@pytest.mark.parametrize(
    "options",
    [
        {"magi2_cache_mode": "typo"},
        {"magi2_cache_mode": "recompute", "magi2_audio_never_skip": True},
        {"magi2_cache_mode": "split", "magi2_kv_offload": "always"},
        {"magi2_cache_mode": "unified", "magi2_kv_max_gib": 2},
        {"magi2_audio_never_skip": "false"},
    ],
)
def test_invalid_cache_mode_combinations(options):
    from vllm_omni.diffusion.data import DiffusionCacheConfig
    from vllm_omni.diffusion.models.magi2.cache_modes import configure_cache_mode

    with pytest.raises(ValueError, match="magi2_"):
        configure_cache_mode(Mock(), DiffusionCacheConfig(), options)
