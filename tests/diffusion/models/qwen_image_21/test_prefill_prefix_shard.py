# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Opt-in gating for sharding the Qwen-Image-2.1 prefill prefix across SP ranks.

The mechanism itself is platform-neutral, but only the 310P patch turns it on;
every other caller must keep the replicated-prefix path. These tests pin the
default (off) and each condition that still disables the shard once a model has
opted in.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.models.qwen_image_21 import qwen_image_21_transformer as transformer

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def _model(
    *,
    opted_in: bool,
    ring_degree: int = 1,
    allgather_degree: int = 1,
    cache_dtype=None,
    ulysses_mode: str = "strict",
    ulysses_a2a_backend: str = "auto",
):
    return SimpleNamespace(
        shard_prefill_prefix=opted_in,
        prefix_kv_cache_dtype=cache_dtype,
        parallel_config=SimpleNamespace(
            ring_degree=ring_degree,
            allgather_degree=allgather_degree,
            ulysses_mode=ulysses_mode,
            ulysses_a2a_backend=ulysses_a2a_backend,
        ),
    )


def _can(model, prefix_len: int = 8, sp_world: int = 4, sp_active: bool = True, is_decode: bool = False):
    hidden = torch.zeros(1, prefix_len, 4)
    freqs = torch.zeros(prefix_len, 2)
    return transformer.QwenImage21Transformer2DModel._can_shard_prefix(model, hidden, freqs, sp_active, is_decode)


def test_prefix_shard_is_off_by_default(monkeypatch):
    # A default-off call must not consult the SP group: no group exists on a single device,
    # where the world-size lookup would raise before the flag is read.
    def _unexpected():
        raise AssertionError("SP state must not be consulted when the shard is off")

    monkeypatch.setattr(transformer, "get_sequence_parallel_world_size", _unexpected)
    model = _model(opted_in=False)
    assert transformer.QwenImage21Transformer2DModel.shard_prefill_prefix is False
    assert _can(model) is False


def test_opted_in_model_shards_the_prefix(monkeypatch):
    monkeypatch.setattr(transformer, "get_sequence_parallel_world_size", lambda: 4)
    assert _can(_model(opted_in=True)) is True


@pytest.mark.parametrize(
    "kwargs, call_kwargs",
    [
        ({"ring_degree": 2}, {}),
        ({"allgather_degree": 2}, {}),
        ({"ulysses_mode": "advanced_uaa"}, {}),
        ({"ulysses_a2a_backend": "copy_engine"}, {}),
        ({"cache_dtype": torch.float8_e4m3fn}, {}),
        ({}, {"sp_world": 1}),
        ({}, {"sp_active": False}),
        ({}, {"is_decode": True}),
        ({}, {"prefix_len": 3}),
    ],
    ids=[
        "ring",
        "allgather_kv",
        "advanced_uaa",
        "copy_engine",
        "quantized_cache",
        "sp1",
        "sp_inactive",
        "decode",
        "prefix_shorter_than_sp",
    ],
)
def test_opted_in_model_keeps_replicated_prefix_when_unsupported(monkeypatch, kwargs, call_kwargs):
    sp_world = call_kwargs.get("sp_world", 4)
    monkeypatch.setattr(transformer, "get_sequence_parallel_world_size", lambda: sp_world)
    assert _can(_model(opted_in=True, **kwargs), **call_kwargs) is False


def test_attention_metadata_joint_shard_defaults_are_inert():
    metadata = AttentionMetadata()
    assert metadata.joint_sharded is False
    assert metadata.joint_valid_len == 0


def _shard(monkeypatch, rank: int, sp_world: int, hidden: torch.Tensor, freqs: torch.Tensor):
    monkeypatch.setattr(transformer, "get_sequence_parallel_world_size", lambda: sp_world)
    monkeypatch.setattr(transformer, "get_sequence_parallel_rank", lambda: rank)
    return transformer.QwenImage21Transformer2DModel._shard_prefix(None, hidden, freqs)


@pytest.mark.parametrize(
    "prefix_len, sp_world",
    [(8158, 4), (8205, 4), (8205, 2), (8158, 2), (7, 3), (5, 2), (5, 4)],
    ids=["8158-4p", "8205-4p", "8205-2p", "8158-2p", "7-3p", "5-2p", "5-4p"],
)
def test_shard_prefix_reassembles_in_rank_order(monkeypatch, prefix_len, sp_world):
    """Chunking + trailing-rank padding + rank-ordered concatenation is the identity.

    Covers the measured IT2I prefixes (8158 and 8205 text + condition-image rows),
    which are not divisible by the SP degree and therefore exercise the padding path.
    The 5x4 case leaves the last rank with an empty chunk, which ``narrow`` must accept,
    and gives padding to more than one trailing rank.
    """
    chunk = -(-prefix_len // sp_world)
    hidden = torch.arange(prefix_len, dtype=torch.float32).view(1, prefix_len, 1)
    freqs = torch.arange(prefix_len * 4, dtype=torch.float32).view(prefix_len, 4)

    hidden_parts, freq_parts = [], []
    for rank in range(sp_world):
        start, h, f = _shard(monkeypatch, rank, sp_world, hidden, freqs)
        assert start == min(rank * chunk, prefix_len)
        assert h.shape == (1, chunk, 1) and f.shape == (chunk, 4)
        rows = min(chunk, prefix_len - start)
        if rows < chunk:
            assert torch.count_nonzero(h[:, rows:]) == 0
            assert torch.count_nonzero(f[rows:]) == 0
        hidden_parts.append(h)
        freq_parts.append(f)

    hidden_all = torch.cat(hidden_parts, dim=1)
    freqs_all = torch.cat(freq_parts, dim=0)
    assert torch.equal(hidden_all[:, :prefix_len], hidden)
    assert torch.equal(freqs_all[:prefix_len], freqs)
    # Padding from every trailing rank lands after the real prefix rows.
    assert torch.count_nonzero(hidden_all[:, prefix_len:]) == 0
    assert torch.count_nonzero(freqs_all[prefix_len:]) == 0


def test_replicate_prefix_cache_gathers_rank_order_and_drops_padding(monkeypatch):
    """The decode-time cache is rebuilt as [rank shards ..., valid rows], padding sliced off."""
    world, prefix_len = 4, 8158
    chunk = -(-prefix_len // world)
    shards = [torch.full((1, chunk, 2), float(rank + 1)) for rank in range(world)]
    monkeypatch.setattr(transformer, "sp_gather", lambda tensor, dim: torch.cat(shards, dim=dim))

    kv_cache = [{"cond": {"key": shards[0].clone(), "value": shards[0].clone()}}]
    transformer.QwenImage21Transformer2DModel._replicate_prefix_cache(None, kv_cache, "cond", chunk, prefix_len)

    entry = kv_cache[0]["cond"]
    expected = torch.cat(shards, dim=1)[:, :prefix_len]
    assert entry["key"].shape[1] == prefix_len
    torch.testing.assert_close(entry["key"], expected)

    with pytest.raises(ValueError, match="expected"):
        transformer.QwenImage21Transformer2DModel._replicate_prefix_cache(
            None, [{"cond": {"key": shards[0][:, : chunk - 1]}}], "cond", chunk, prefix_len
        )
