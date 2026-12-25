# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Unit tests for the block weight prefetch hook interface."""

import pytest
import torch
from torch import nn

from tests.diffusion.offloader.helpers import DummyStream, patch_offload_runtime
from vllm_omni.diffusion.hooks.base import HookRegistry, ModelHook
from vllm_omni.diffusion.offloader import BlockWeightPrefetchHook, prefetch_ready_event
from vllm_omni.diffusion.offloader.distributed_layerwise_backend import DistributedLayerwiseOffloadHook
from vllm_omni.diffusion.offloader.layerwise_backend import LayerwiseOffloadHook
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.core_model]


@pytest.fixture
def patched_offload_runtime(monkeypatch):
    patch_offload_runtime(monkeypatch, current_omni_platform)


class _PrefetchHook(ModelHook):
    """Prefetches ``next_block`` and reports the given event, whatever name it is registered under."""

    def __init__(self, next_block: nn.Module | None, ready_event: object) -> None:
        self.next_block = next_block
        self._ready_event = ready_event

    def prefetch_ready_event(self) -> object:
        return self._ready_event


class _NextBlockHook(ModelHook):
    """Names a ``next_block`` but prefetches nothing."""

    def __init__(self, next_block: nn.Module) -> None:
        self.next_block = next_block


def _make_rank_local_hook(next_block: nn.Module) -> LayerwiseOffloadHook:
    return LayerwiseOffloadHook(
        next_block=next_block,
        device=torch.device("cpu"),
        stream=DummyStream(),
        pin_memory=False,
    )


def test_layerwise_offload_hooks_satisfy_the_interface(patched_offload_runtime) -> None:
    next_block = nn.Linear(2, 2)
    rank_local = _make_rank_local_hook(next_block)
    distributed = DistributedLayerwiseOffloadHook(
        next_block=next_block,
        device=torch.device("cpu"),
        dp_group=None,
        dp_size=1,
        rank=0,
        pin_memory=False,
    )

    assert isinstance(rank_local, BlockWeightPrefetchHook)
    assert isinstance(distributed, BlockWeightPrefetchHook)


def test_prefetch_ready_event_returns_the_event_of_the_hook_prefetching_next_block(patched_offload_runtime) -> None:
    block, next_block = nn.Module(), nn.Module()
    event = object()
    HookRegistry.get_or_create(block).register_hook("any_offload_backend", _PrefetchHook(next_block, event))

    assert prefetch_ready_event(block, next_block) is event


@pytest.mark.parametrize(
    "make_hooks",
    [
        pytest.param(lambda next_block, other: [], id="no-hook-on-the-block"),
        pytest.param(
            lambda next_block, other: [("not_started", _PrefetchHook(next_block, None))],
            id="prefetch-not-started",
        ),
        pytest.param(
            lambda next_block, other: [("other_block", _PrefetchHook(other, object()))],
            id="prefetches-another-block",
        ),
        pytest.param(
            lambda next_block, other: [("mh_moe_head_group_gather", _NextBlockHook(next_block))],
            id="hook-only-names-next-block",
        ),
    ],
)
def test_prefetch_ready_event_is_none_without_a_prefetch_of_next_block(patched_offload_runtime, make_hooks) -> None:
    block, next_block, other = nn.Module(), nn.Module(), nn.Module()
    registry = HookRegistry.get_or_create(block)
    for name, hook in make_hooks(next_block, other):
        registry.register_hook(name, hook)

    assert prefetch_ready_event(block, next_block) is None
    assert prefetch_ready_event(nn.Module(), next_block) is None, "a block without a registry has no prefetch"


def test_prefetch_ready_event_follows_the_rank_local_layerwise_hook(patched_offload_runtime) -> None:
    current_block, next_block = nn.Linear(2, 2), nn.Linear(2, 2)
    hook = _make_rank_local_hook(next_block)
    HookRegistry.get_or_create(current_block).register_hook(LayerwiseOffloadHook._HOOK_NAME, hook)
    assert prefetch_ready_event(current_block, next_block) is None

    hook.prefetch_layer(non_blocking=False)
    assert prefetch_ready_event(current_block, next_block) is hook.prefetch_ready_event()

    hook.offload_layer()
    assert prefetch_ready_event(current_block, next_block) is None
