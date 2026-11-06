# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Sparse wrapper admission is independent of attention strategies."""

from types import SimpleNamespace

import pytest

from vllm_omni.diffusion.attention.block_sparse import validate_block_sparse_parallel

pytestmark = [pytest.mark.diffusion, pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize("degree", [1, 2, 4])
@pytest.mark.parametrize("cfg_degree", [1, 2])
def test_local_or_strict_ulysses(degree, cfg_degree):
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            ulysses_degree=degree, sequence_parallel_size=degree, cfg_parallel_size=cfg_degree
        )
    )
    assert validate_block_sparse_parallel(config) == degree


@pytest.mark.parametrize(
    "options",
    [
        {"ring_degree": 2},
        {"allgather_degree": 2},
        {"sequence_parallel_size": 4},
        {"ulysses_mode": "advanced_uaa"},
        {"use_hsdp": True},
        {"tensor_parallel_size": 2},
        {"pipeline_parallel_size": 2},
        {"data_parallel_size": 2},
    ],
)
def test_unvalidated_parallel_combinations_are_rejected(options):
    parallel = SimpleNamespace(**{"ulysses_degree": 2, "sequence_parallel_size": 2, **options})
    with pytest.raises(ValueError, match="Ulysses"):
        validate_block_sparse_parallel(SimpleNamespace(parallel_config=parallel))


def test_ulysses_allgather_config_remains_unsupported_for_sparse_attention():
    parallel = SimpleNamespace(ulysses_degree=2, allgather_degree=2)
    with pytest.raises(ValueError, match="Ulysses"):
        validate_block_sparse_parallel(SimpleNamespace(parallel_config=parallel))


def test_release_cross_attention_factory_preserves_local_queries(monkeypatch):
    from vllm_omni.diffusion.attention.capabilities import CrossAttentionParallelLayout
    from vllm_omni.diffusion.attention.parallel import factory
    from vllm_omni.diffusion.attention.parallel.base import NoParallelAttention

    monkeypatch.setattr(factory, "is_forward_context_available", lambda: True)
    config = SimpleNamespace(parallel_config=SimpleNamespace(ulysses_degree=2))
    monkeypatch.setattr(factory, "get_forward_context", lambda: SimpleNamespace(omni_diffusion_config=config))
    monkeypatch.setattr(factory, "get_sp_group", lambda: SimpleNamespace())
    monkeypatch.setattr(factory, "get_sequence_parallel_world_size", lambda: 2)
    result = factory.build_parallel_attention_strategy(
        scatter_idx=2,
        gather_idx=1,
        use_sync=True,
        cross_parallel_layout=CrossAttentionParallelLayout.LOCAL_Q_REPLICATED_KV,
    )
    assert isinstance(result, NoParallelAttention)
