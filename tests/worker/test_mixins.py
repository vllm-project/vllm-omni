# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for the shared runner helpers in vllm_omni.worker.mixins."""

from types import SimpleNamespace

import pytest
import torch

from vllm_omni.outputs import StagePostWarmupMemoryStats
from vllm_omni.worker.mixins import OmniWorkerMixin, maybe_unpad_input_ids

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _FakeModelRunner:
    def __init__(self, model: object) -> None:
        self._model = model

    def get_model(self) -> object:
        return self._model


class _UnsupportedModel:
    pass


class _NoneStatsModel:
    def get_stage_post_warmup_memory_stats(self) -> None:
        return None


class _StatsModel:
    def __init__(self, stats: StagePostWarmupMemoryStats) -> None:
        self._stats = stats

    def get_stage_post_warmup_memory_stats(self) -> StagePostWarmupMemoryStats:
        return self._stats


class _NonGPUWorker(OmniWorkerMixin):
    def __init__(self, rank: int, model_runner: object) -> None:
        self.rank = rank
        self.model_runner = model_runner


def test_non_gpu_mixin_subclass_returns_stage_post_warmup_memory_stats():
    worker = _NonGPUWorker(
        rank=0,
        model_runner=_FakeModelRunner(_StatsModel(StagePostWarmupMemoryStats(allocated_bytes=11, reserved_bytes=13))),
    )

    assert worker.get_stage_post_warmup_memory_stats() == {
        "allocated_bytes": 11,
        "reserved_bytes": 13,
    }


@pytest.mark.parametrize("model", [_UnsupportedModel(), _NoneStatsModel()])
def test_non_gpu_mixin_subclass_omits_unsupported_model(model: object):
    worker = _NonGPUWorker(rank=0, model_runner=_FakeModelRunner(model))

    assert worker.get_stage_post_warmup_memory_stats() is None


def test_non_gpu_mixin_subclass_omits_nonzero_rank():
    class _FailingRunner:
        def get_model(self) -> object:
            return pytest.fail("non-reporting rank must not read the model")

    worker = _NonGPUWorker(rank=1, model_runner=_FailingRunner())

    assert worker.get_stage_post_warmup_memory_stats() is None


def test_mixin_delegates_to_super_memory_probe_when_base_defines_it():
    class _FailingRunner:
        def get_model(self) -> object:
            return pytest.fail("base probe override must short-circuit model lookup")

    class _BaseWithProbe:
        def get_stage_post_warmup_memory_stats(self) -> dict[str, int] | None:
            return None

    class _DerivedWorker(OmniWorkerMixin, _BaseWithProbe):
        def __init__(self) -> None:
            self.rank = 0
            self.model_runner = _FailingRunner()

    assert _DerivedWorker().get_stage_post_warmup_memory_stats() is None


@pytest.mark.parametrize(
    "flag, padded_len, unpadded, expected",
    [
        (True, 4, 3, 3),
        (False, 4, 3, 4),
        (True, 3, 3, 3),
    ],
)
def test_maybe_unpad_input_ids(flag, padded_len, unpadded, expected):
    """#6712: opted-in models get input_ids at the real token count; everything
    else keeps the graph-bucket padded buffer."""
    model = SimpleNamespace(requires_exact_input_shape=flag)
    ids = torch.zeros(padded_len, dtype=torch.int32)
    assert maybe_unpad_input_ids(model, ids, unpadded).numel() == expected


def test_maybe_unpad_input_ids_without_capability_attribute():
    ids = torch.zeros(4, dtype=torch.int32)
    assert maybe_unpad_input_ids(SimpleNamespace(), ids, 3).numel() == 4


def test_maybe_unpad_input_ids_handles_none():
    model = SimpleNamespace(requires_exact_input_shape=True)
    assert maybe_unpad_input_ids(model, None, 3) is None
