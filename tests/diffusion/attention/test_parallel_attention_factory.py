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


@pytest.mark.parametrize("chunks", [0, 4, "auto"])
def test_ce_overlap_chunks_are_forwarded_to_pure_ulysses(monkeypatch, parallel_context, chunks):
    from vllm_omni.platforms import current_omni_platform

    monkeypatch.setattr(current_omni_platform, "is_npu", lambda: False)
    parallel_context.ulysses_overlap_chunks = chunks
    parallel_context.ulysses_a2a_backend = "copy_engine"  # the overlap runs on the copy-engine exchange only
    strategy = Mock()
    monkeypatch.setattr(factory, "UlyssesParallelAttention", strategy)

    factory.build_parallel_attention_strategy(scatter_idx=2, gather_idx=1, use_sync=False)

    assert strategy.call_args.kwargs["ce_overlap_chunks"] == chunks


def test_auto_head_overlap_follows_resolved_transport(monkeypatch, parallel_context):
    from vllm_omni.platforms import current_omni_platform

    # CUDA semantics: auto only rides the copy-engine transport.
    monkeypatch.setattr(current_omni_platform, "is_npu", lambda: False)
    parallel_context.ulysses_overlap_chunks = "auto"
    strategy = factory.build_parallel_attention_strategy(scatter_idx=2, gather_idx=1, use_sync=False)
    assert not strategy.auto_head_overlap
    assert strategy.ce_overlap_chunks == 0


@pytest.mark.parametrize(("backend", "chunks", "expected"), [("nccl", 4, 4), ("auto", 4, 4), ("auto", "auto", "auto")])
def test_ce_overlap_chunks_are_forwarded_on_npu_over_the_default_transport(
    monkeypatch, parallel_context, backend, chunks, expected
):
    """The NPU chunked HCCL overlap does not need the copy-engine transport to be selected.

    ``auto`` is forwarded unchanged; the NPU runner resolves it to width/tail candidates.
    """
    from vllm_omni.platforms import current_omni_platform

    monkeypatch.setattr(current_omni_platform, "is_npu", lambda: True)
    parallel_context.ulysses_overlap_chunks = chunks
    parallel_context.ulysses_a2a_backend = backend
    strategy = Mock()
    monkeypatch.setattr(factory, "UlyssesParallelAttention", strategy)

    factory.build_parallel_attention_strategy(scatter_idx=2, gather_idx=1, use_sync=False)

    kwargs = strategy.call_args.kwargs
    assert kwargs["ulysses_a2a_permute"] is False
    assert kwargs["ce_overlap_chunks"] == expected
