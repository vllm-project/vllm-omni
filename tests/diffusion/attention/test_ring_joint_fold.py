# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The DeepSymm ring takes no joint K/V: the prefix rides in ring rank 0's K/V block instead."""

import pytest
import torch
import torch.nn.functional as F

from vllm_omni.diffusion.attention.backends import ring_flash_attn

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _attention(query, key, value, key_valid=None):
    q, k, v = (t.transpose(1, 2) for t in (query, key, value))
    mask = None if key_valid is None else key_valid.view(1, 1, 1, -1)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2)


@pytest.mark.parametrize("world", [2, 4])
@pytest.mark.parametrize("pad_last_shard", [0, 3], ids=["equal_shards", "sp_padded"])
def test_folded_prefix_equals_attention_over_prefix_and_all_shards(monkeypatch, world, pad_last_shard):
    torch.manual_seed(0)
    prefix_len, shard_len, heads, head_dim = 5, 8, 2, 16
    joint_key, joint_value = (torch.randn(1, prefix_len, heads, head_dim) for _ in range(2))
    shards = [[torch.randn(1, shard_len, heads, head_dim) for _ in range(3)] for _ in range(world)]
    # Right-aligned SP padding: the last shard's tail is padding, already described by valid_kv_lens.
    valid_kv_lens = [shard_len] * (world - 1) + [shard_len - pad_last_shard]

    folded = []
    for rank in range(world):
        monkeypatch.setattr(torch.distributed, "get_rank", lambda group, rank=rank: rank)
        monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: world)
        q, k, v = shards[rank]
        folded.append(
            ring_flash_attn._fold_joint_prefix_into_rank0_block(
                None, q, k, v, joint_key, joint_value, valid_kv_lens, False, "front"
            )
        )
    lens = folded[0][3]
    assert all(f[3] == lens for f in folded)  # every rank derives the same per-rank lengths
    assert len({f[1].shape[1] for f in folded}) == 1  # one block length on every rank

    # What the ring computes: each rank's queries over every rank's block, each block's valid prefix only.
    ring_keys = torch.cat([f[1][:, : lens[r]] for r, f in enumerate(folded)], dim=1)
    ring_values = torch.cat([f[2][:, : lens[r]] for r, f in enumerate(folded)], dim=1)
    # Reference: attention over [prefix, every shard's valid tokens].
    ref_keys = torch.cat([joint_key, *(s[1][:, : valid_kv_lens[r]] for r, s in enumerate(shards))], dim=1)
    ref_values = torch.cat([joint_value, *(s[2][:, : valid_kv_lens[r]] for r, s in enumerate(shards))], dim=1)
    for rank in range(world):
        q_padded = folded[rank][0]
        assert q_padded.shape[1] == shard_len + prefix_len
        out = _attention(q_padded, ring_keys, ring_values)[:, :shard_len]
        torch.testing.assert_close(out, _attention(shards[rank][0], ref_keys, ref_values), atol=1e-5, rtol=1e-5)


def test_fold_rejects_causal_and_rear_prefix(monkeypatch):
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group: 0)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 2)
    t = torch.zeros(1, 4, 1, 16)
    with pytest.raises(ValueError, match="non-causal"):
        ring_flash_attn._fold_joint_prefix_into_rank0_block(None, t, t, t, t, t, None, True, "front")
    with pytest.raises(ValueError, match="non-causal"):
        ring_flash_attn._fold_joint_prefix_into_rank0_block(None, t, t, t, t, t, None, False, "rear")


@pytest.mark.parametrize("layout", ["bsh", "bhs"])
def test_lse_slice_drops_the_padded_query_rows(layout):
    lse = torch.randn(1, 12, 2) if layout == "bsh" else torch.randn(1, 2, 12)
    sliced = ring_flash_attn._slice_lse_queries(lse, 12, 8)
    assert sliced.shape == ((1, 8, 2) if layout == "bsh" else (1, 2, 8))
