# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from vllm_omni.diffusion.attention.parallel import factory
from vllm_omni.diffusion.distributed import a2a_permute, ulysses_transport

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.fixture
def parallel_context(monkeypatch):
    parallel = SimpleNamespace(ulysses_degree=2, ring_degree=1, allgather_degree=1)
    config = SimpleNamespace(parallel_config=parallel)
    monkeypatch.setattr(factory, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(factory, "get_forward_context", lambda: SimpleNamespace(omni_diffusion_config=config))
    monkeypatch.setattr(factory, "get_sp_group", lambda: Mock(ulysses_world_size=2))
    monkeypatch.setattr(factory, "get_sequence_parallel_world_size", lambda: 2 * parallel.allgather_degree)
    # "auto" probes the group collectively; these tests have no process group, so the copy engine is unsupported.
    monkeypatch.setattr(ulysses_transport, "_is_nvidia_cuda", lambda: False)
    return parallel


def test_default_does_not_build_optional_extension(monkeypatch, parallel_context):
    unavailable = Mock(side_effect=RuntimeError("NCCL headers are unavailable"))
    monkeypatch.setattr(a2a_permute, "ensure_a2a_permute_available", unavailable)

    strategy = factory.build_parallel_attention_strategy(scatter_idx=2, gather_idx=1, use_sync=False)

    assert strategy._ulysses_a2a_permute is False
    unavailable.assert_not_called()


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("allgather", [1, 2])
def test_explicit_exchange_setting_is_forwarded(monkeypatch, parallel_context, enabled, allgather):
    from vllm_omni.platforms import current_omni_platform

    # CUDA copy-engine semantics; the NPU validator has its own eager requirement.
    monkeypatch.setattr(current_omni_platform, "is_npu", lambda: False)
    parallel_context.ulysses_a2a_backend = "copy_engine" if enabled else "nccl"
    parallel_context.allgather_degree = allgather
    strategy = Mock()
    name = "UlyssesAllGatherKVParallelAttention" if allgather > 1 else "UlyssesParallelAttention"
    monkeypatch.setattr(factory, name, strategy)

    factory.build_parallel_attention_strategy(scatter_idx=2, gather_idx=1, use_sync=False)

    assert strategy.call_args.kwargs["ulysses_a2a_permute"] is enabled


@pytest.mark.parametrize("chunks", [0, 4])
def test_ce_overlap_chunks_are_forwarded_to_pure_ulysses(monkeypatch, parallel_context, chunks):
    from vllm_omni.platforms import current_omni_platform

    monkeypatch.setattr(current_omni_platform, "is_npu", lambda: False)
    parallel_context.ulysses_overlap_chunks = chunks
    parallel_context.ulysses_a2a_backend = "copy_engine"  # the overlap runs on the copy-engine exchange only
    strategy = Mock()
    monkeypatch.setattr(factory, "UlyssesParallelAttention", strategy)

    factory.build_parallel_attention_strategy(scatter_idx=2, gather_idx=1, use_sync=False)

    assert strategy.call_args.kwargs["ce_overlap_chunks"] == chunks


def test_ce_overlap_chunks_are_forwarded_on_npu_over_the_default_transport(monkeypatch, parallel_context):
    """The NPU chunked HCCL overlap does not need the copy-engine transport to be selected."""
    from vllm_omni.platforms import current_omni_platform

    monkeypatch.setattr(current_omni_platform, "is_npu", lambda: True)
    parallel_context.ulysses_overlap_chunks = 4
    parallel_context.ulysses_a2a_backend = "nccl"
    strategy = Mock()
    monkeypatch.setattr(factory, "UlyssesParallelAttention", strategy)

    factory.build_parallel_attention_strategy(scatter_idx=2, gather_idx=1, use_sync=False)

    kwargs = strategy.call_args.kwargs
    assert kwargs["ulysses_a2a_permute"] is False
    assert kwargs["ce_overlap_chunks"] == 4
    assert kwargs["ce_overlap_chunk_sizes"] is None


@pytest.mark.parametrize("sizes,expected", [(None, 4), ([5, 9], 1)])
def test_npu_chunk_sizes_select_qkv_layout(monkeypatch, parallel_context, sizes, expected):
    monkeypatch.setattr(factory.current_omni_platform, "is_npu", lambda: True)
    parallel_context.ulysses_overlap_chunks = 2
    factory.get_forward_context().omni_diffusion_config.additional_config = {"ulysses_overlap_chunk_sizes": sizes}
    strategy = factory.build_parallel_attention_strategy(scatter_idx=2, gather_idx=1, use_sync=False)
    assert strategy.qkv_head_partitions == expected


def test_explicit_npu_chunk_sizes_are_immutable(monkeypatch, parallel_context):
    monkeypatch.setattr(factory.current_omni_platform, "is_npu", lambda: True)
    parallel_context.ulysses_overlap_chunks = 3
    chunk_sizes = [2, 10, 2]
    factory.get_forward_context().omni_diffusion_config.additional_config = {"ulysses_overlap_chunk_sizes": chunk_sizes}
    strategy = factory.build_parallel_attention_strategy(scatter_idx=2, gather_idx=1, use_sync=False)
    chunk_sizes[0] = 1
    assert strategy.ce_overlap_chunk_sizes == (2, 10, 2)
    assert strategy.ce_overlap_chunks == 3


@pytest.mark.parametrize("chunk_sizes", [[], [1], [True, 2], [0, 2], [1, -1], [1.0, 1], "2,3"])
def test_invalid_npu_chunk_sizes_rejected(monkeypatch, chunk_sizes):
    monkeypatch.setattr(factory.current_omni_platform, "is_npu", lambda: True)
    with pytest.raises(ValueError, match="ulysses_overlap_chunk_sizes"):
        factory._npu_chunk_sizes(chunk_sizes, 2, 4)


def test_npu_chunk_sizes_require_enabled_npu_overlap(monkeypatch):
    chunk_sizes = [2, 12]
    monkeypatch.setattr(factory.current_omni_platform, "is_npu", lambda: False)
    with pytest.raises(ValueError, match="NPU"):
        factory._npu_chunk_sizes(chunk_sizes, 2, 4)
    monkeypatch.setattr(factory.current_omni_platform, "is_npu", lambda: True)
    with pytest.raises(ValueError, match="ulysses_overlap_chunks"):
        factory._npu_chunk_sizes(chunk_sizes, 0, 4)
    with pytest.raises(ValueError, match="degree"):
        factory._npu_chunk_sizes(chunk_sizes, 2, 1)


@pytest.mark.parametrize(
    "option,value", [("allgather_degree", 2), ("ring_degree", 2), ("ulysses_mode", "advanced_uaa")]
)
def test_npu_chunk_sizes_reject_unsupported_topologies(monkeypatch, parallel_context, option, value):
    monkeypatch.setattr(factory.current_omni_platform, "is_npu", lambda: True)
    parallel_context.ulysses_overlap_chunks = 2
    setattr(parallel_context, option, value)
    factory.get_forward_context().omni_diffusion_config.additional_config = {"ulysses_overlap_chunk_sizes": [5, 9]}

    with pytest.raises(ValueError, match="ulysses_overlap_chunk_sizes requires strict pure Ulysses"):
        factory.build_parallel_attention_strategy(scatter_idx=2, gather_idx=1, use_sync=False)


def test_ulysses_allgather_without_npu_chunk_sizes(monkeypatch, parallel_context):
    monkeypatch.setattr(factory.current_omni_platform, "is_npu", lambda: True)
    parallel_context.allgather_degree = 2
    builder = Mock()
    monkeypatch.setattr(factory, "UlyssesAllGatherKVParallelAttention", builder)

    strategy = factory.build_parallel_attention_strategy(scatter_idx=2, gather_idx=1, use_sync=False)
    assert strategy is builder.return_value
