# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.attention.parallel.dense_sdk_dispatch import dense_head_config, distributed_dense_attention

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.mark.parametrize("splits", [[], [0, 7], [True, 6], "1,6"])
def test_dense_head_config_rejects_invalid_splits(splits):
    assert dense_head_config({}) is None
    with pytest.raises(ValueError, match="head_splits"):
        dense_head_config({"mindiesd_dense_attention": {"head_splits": splits}})


@pytest.mark.parametrize("laser", [False, True])
def test_dense_sdk_contract(monkeypatch, laser):
    monkeypatch.setenv("MINDIE_SD_FA_TYPE", "ascend_laser_attention" if laser else "fused_attn_score")
    group = SimpleNamespace(
        dense_attention_state=None,
        ulysses_group=object(),
        ulysses_world_size=8,
    )
    config = dense_head_config({"mindiesd_dense_attention": {"head_splits": [1, 6], "overlap_comm": True}})
    x = torch.arange(56, dtype=torch.bfloat16).view(1, 1, 56, 1)
    factor = 256 if laser else 1
    calls = []

    def attend(q, k, v, *, state, used_len, scale):
        for value, delta in zip((q, k, v), (0, 1, 2)):
            torch.testing.assert_close(value, (x + delta) / factor)
        assert state.group is group.ulysses_group
        assert not hasattr(state, "cp_group")
        assert (state.head_splits, state.overlap_comm) == ((1, 6), True)
        assert used_len == 7 and scale == 0.125 * factor**2
        calls.append(state)
        return v

    sdk = ModuleType("mindiesd.parallel")
    monkeypatch.setattr(sdk, "ParallelState", SimpleNamespace, raising=False)
    monkeypatch.setattr(sdk, "distributed_attention", attend, raising=False)
    monkeypatch.setitem(sys.modules, "mindiesd.parallel", sdk)
    for _ in range(2):
        out = distributed_dense_attention(
            x,
            x + 1,
            x + 2,
            group=group,
            config=config,
            used_len=7,
            scale=0.125,
            laser_input_scale=256,
        )
        torch.testing.assert_close(out, x + 2)
    assert calls[0] is calls[1]


@pytest.mark.parametrize("strategy_name", ["ulysses", "ulysses_allgather_kv"])
def test_packed_h3_dispatches_only_for_pure_ulysses(monkeypatch, strategy_name):
    from vllm_omni.diffusion.attention import layer as attention_layer
    from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionBackend
    from vllm_omni.diffusion.attention.parallel import dense_sdk_dispatch
    from vllm_omni.diffusion.distributed import parallel_state
    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks import MiniMaxH3Attention

    captured = []
    group = object()
    monkeypatch.setattr(parallel_state, "get_sp_group", lambda: group)
    monkeypatch.setattr(attention_layer, "_stream_capture_active", lambda device: False)
    monkeypatch.setattr(attention_layer, "get_ulysses_mode", lambda default: "strict")
    monkeypatch.setattr(attention_layer, "is_forward_context_available", lambda: False)
    monkeypatch.setattr(FlashAttentionBackend, "supports_packed_mask_free", lambda: True)

    def distributed(q, k, v, **options):
        captured.append(options)
        return torch.zeros(q.shape)

    monkeypatch.setattr(dense_sdk_dispatch, "distributed_dense_attention", distributed)

    class NativePathReachedError(Exception):
        pass

    def pre_attention(*args):
        raise NativePathReachedError

    class Target(torch.nn.Module):
        softmax_scale = 0.25
        _explicit_cross_contract = False
        _scheduler_paged_kv = False
        attention_execution = SimpleNamespace(strategy_enabled=False)
        causal = use_ring = False
        paged_kv_cache_role = attn_spec = None

        def _effective_kv_cache_dtype(self):
            return None

        def _active_paged_kv_adapter(self):
            return None

        def effective_attention(self):
            return self, FlashAttentionBackend, None

        def _get_active_parallel_strategy(self):
            return SimpleNamespace(name=strategy_name, enabled=True, pre_attention=pre_attention)

        def _ulysses_ce_overlap_chunks(self, *args):
            return 0

        def forward(self, q, k, v, metadata):
            shard = SimpleNamespace(shape=q.shape, device=SimpleNamespace(type="npu"), dtype=q.dtype)
            return attention_layer.Attention._forward_impl(self, shard, shard, shard, metadata)

    model = MiniMaxH3Attention.__new__(MiniMaxH3Attention)
    torch.nn.Module.__init__(model)
    model.attention = Target()
    model.dense_head_config = ((1, 6), False)
    local = torch.zeros(2, 56, 8, dtype=torch.bfloat16)
    packed = dict(cu_seqlens=torch.tensor([0, 13, 16]), max_seqlen=13, packed_total=16)
    if strategy_name == "ulysses_allgather_kv":
        with pytest.raises(NativePathReachedError):
            model._run_packed_attention(local, local, local, **packed)
        assert captured == []
        return
    result = model._run_packed_attention(local, local, local, **packed)
    assert result.shape == local.shape
    assert captured == [dict(group=group, config=((1, 6), False), used_len=13, scale=0.25, laser_input_scale=256)]
