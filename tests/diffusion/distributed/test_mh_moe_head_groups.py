# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import copy
import logging
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.distributed as dist
from torch import nn

from vllm_omni.diffusion.distributed import mh_moe_head_groups as mhg
from vllm_omni.diffusion.hooks.base import HookRegistry, ModelHook
from vllm_omni.diffusion.models.magi2.layers.native.mh_moe import (
    Magi2MultiHeadMoE,
    Magi2MultiHeadMoEConfig,
)
from vllm_omni.diffusion.offloader.distributed_layerwise_backend import DistributedLayerwiseOffloadHook
from vllm_omni.diffusion.offloader.layerwise_backend import LayerwiseOffloadHook
from vllm_omni.diffusion.offloader.tensor_utils import set_tensor_storage

pytestmark = [pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.core_model]


# ---------------------------------------------------------------------------
# resolve_layout: explicit head_group_size (no auto-selection)
# ---------------------------------------------------------------------------

_VALID_LAYOUT_CASES = [
    # (num_moe_heads, world_size, head_group_size, (cards_per_group, heads_per_group))
    (12, 4, 4, (1, 3)),
    (12, 8, 4, (2, 3)),
    (12, 8, 2, (4, 6)),
    (12, 8, 1, (8, 12)),
    (12, 12, 4, (3, 3)),
    (12, 16, 4, (4, 3)),
    (12, 32, 4, (8, 3)),
    (8, 8, 4, (2, 2)),
    (8, 8, 2, (4, 4)),
    (8, 8, 1, (8, 8)),
    (16, 8, 4, (2, 4)),
    (16, 8, 8, (1, 2)),
    (6, 4, 2, (2, 3)),
    (4, 8, 4, (2, 1)),
    (4, 8, 2, (4, 2)),
    (4, 16, 4, (4, 1)),
]


@pytest.mark.parametrize("num_moe_heads,world_size,head_group_size,expected", _VALID_LAYOUT_CASES)
def test_resolve_layout_valid(num_moe_heads: int, world_size: int, head_group_size: int, expected: tuple) -> None:
    layout = mhg.resolve_layout(num_moe_heads, 256, world_size, head_group_size)
    got = (layout.cards_per_group, layout.heads_per_group)
    assert got == expected
    assert layout.head_group_size == head_group_size
    assert layout.experts_per_card * layout.cards_per_group == layout.experts_per_group


@pytest.mark.parametrize(
    "num_moe_heads,world_size,head_group_size",
    [
        (12, 8, 4),
        (8, 8, 4),
        (12, 16, 4),
        (8, 16, 4),
        (12, 32, 4),
        (8, 32, 4),
        (12, 12, 4),
        (8, 8, 2),
        (16, 8, 8),
        (6, 4, 2),
        (4, 8, 4),
        (12, 8, 1),
        (8, 8, 1),
        (8, 16, 2),
    ],
)
def test_resolve_layout_valid_across_models_and_world_sizes(
    num_moe_heads: int, world_size: int, head_group_size: int
) -> None:
    """Cross-check that the specified G is mathematically valid across model/world combos."""
    layout = mhg.resolve_layout(num_moe_heads, 256, world_size, head_group_size)
    assert layout.head_group_size == head_group_size
    assert layout.world_size == world_size
    assert layout.head_group_size * layout.cards_per_group == world_size
    assert layout.heads_per_group * layout.head_group_size == num_moe_heads


_INVALID_LAYOUT_CASES = [
    # (kwargs, expected_reason_substring)
    (
        dict(num_moe_heads=12, experts_per_head=256, world_size=8, head_group_size=3),
        "3 does not divide",
    ),
    (
        dict(num_moe_heads=12, experts_per_head=256, world_size=8, head_group_size=8),
        "8 does not divide num_moe_heads",
    ),
    (
        dict(num_moe_heads=8, experts_per_head=256, world_size=6, head_group_size=4),
        "4 does not divide world_size",
    ),
    (
        dict(num_moe_heads=2, experts_per_head=3, world_size=4, head_group_size=2),
        "does not split",
    ),
    (
        dict(num_moe_heads=12, experts_per_head=256, world_size=8, head_group_size=0),
        ">= 1",
    ),
]


@pytest.mark.parametrize("kwargs,reason", _INVALID_LAYOUT_CASES)
def test_resolve_layout_invalid(kwargs: dict, reason: str) -> None:
    with pytest.raises(ValueError, match=reason):
        mhg.resolve_layout(**kwargs)


def test_resolve_layout_invalid_error_lists_valid_values() -> None:
    """Error message must list valid candidates for quick remediation."""
    with pytest.raises(ValueError) as exc_info:
        mhg.resolve_layout(12, 256, 8, 3)  # 3 doesn't divide 8
    msg = str(exc_info.value)
    assert "Valid values" in msg
    # For 12 heads, 8 cards: valid cross-card G values are [4, 2, 1]
    assert "4" in msg and "2" in msg and "1" in msg


def test_resolve_layout_with_platform_filters() -> None:
    """kernel_group_limit and cards_per_domain are optional platform constraints."""
    # Without filters, G=1 is valid (3072 experts in 1 group)
    layout = mhg.resolve_layout(12, 256, 8, 1)
    assert layout.cards_per_group == 8

    # With kernel limit 1024, G=1 is invalid (3072 > 1024)
    with pytest.raises(ValueError, match="kernel group limit"):
        mhg.resolve_layout(12, 256, 8, 1, kernel_group_limit=1024)

    # G=2 is also over the limit (1536 > 1024)
    with pytest.raises(ValueError, match="kernel group limit"):
        mhg.resolve_layout(12, 256, 8, 2, kernel_group_limit=1024)

    # G=4 is under the limit (768 <= 1024)
    layout = mhg.resolve_layout(12, 256, 8, 4, kernel_group_limit=1024)
    assert layout.head_group_size == 4

    # With domain filter (G=4 > 4-card domain would fail, but G=4 == 4 passes)
    layout = mhg.resolve_layout(12, 256, 8, 4, cards_per_domain=4)
    assert layout.head_group_size == 4

    # G=8 would fail domain (8 > 4)
    with pytest.raises(ValueError, match="domain"):
        mhg.resolve_layout(8, 256, 8, 8, cards_per_domain=4)


# ---------------------------------------------------------------------------
# prepare_cross_card_context: P=1 fallback, disabled, and topology checks
# ---------------------------------------------------------------------------


def _mock_od_config(
    num_groups: int, sp_size: int = 8, tp_size: int = 1, dp_size: int = 1, cfg_size: int = 1
) -> SimpleNamespace:
    return SimpleNamespace(
        mh_moe_num_head_groups=num_groups,
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp_size,
            data_parallel_size=dp_size,
            sequence_parallel_size=sp_size,
            cfg_parallel_size=cfg_size,
            use_hsdp=False,
        ),
    )


def test_prepare_disabled_when_zero() -> None:
    mhg._head_group_layout = None
    mhg._moe_ep_group = None
    mhg._head_group_processes = None
    mhg.prepare_cross_card_context(_mock_od_config(0), 12, 256)
    assert mhg.get_head_group_layout() is None


def test_prepare_falls_back_when_p_equals_one() -> None:
    """G=W gives cards_per_group=1 → silent native fallback, no exception."""
    mhg._head_group_layout = None
    mhg._moe_ep_group = None
    mhg._head_group_processes = None
    # 8 heads, 8 cards, G=8 → P=1
    mhg.prepare_cross_card_context(_mock_od_config(8), 8, 256)
    assert mhg.get_head_group_layout() is None  # context not set → native path


def test_prepare_rejects_tp_greater_than_one() -> None:
    with pytest.raises(ValueError, match="tensor_parallel_size"):
        mhg.prepare_cross_card_context(_mock_od_config(4, tp_size=2), 12, 256)


def test_prepare_rejects_dp_greater_than_one() -> None:
    with pytest.raises(ValueError, match="data_parallel_size"):
        mhg.prepare_cross_card_context(_mock_od_config(4, dp_size=2), 12, 256)


def test_prepare_rejects_hsdp() -> None:
    od_config = _mock_od_config(4)
    od_config.parallel_config.use_hsdp = True
    with pytest.raises(ValueError, match="HSDP"):
        mhg.prepare_cross_card_context(od_config, 12, 256)


def test_prepare_rejects_sp_of_one() -> None:
    with pytest.raises(ValueError, match="sequence_parallel_size"):
        mhg.prepare_cross_card_context(_mock_od_config(4, sp_size=1), 12, 256)


def test_prepare_rejects_cfg_greater_than_one() -> None:
    with pytest.raises(ValueError, match="cfg_parallel_size=1"):
        mhg.prepare_cross_card_context(_mock_od_config(4, cfg_size=2), 12, 256)


@pytest.mark.parametrize("platform_flag", ["is_cuda", "is_musa"])
def test_prepare_rejects_cuda_and_musa_before_creating_groups(
    monkeypatch: pytest.MonkeyPatch, platform_flag: str
) -> None:
    def unexpected(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("process groups must not be created on an unsupported platform")

    monkeypatch.setattr(mhg.current_omni_platform, "is_cuda", lambda: platform_flag == "is_cuda")
    monkeypatch.setattr(mhg.current_omni_platform, "is_musa", lambda: platform_flag == "is_musa")
    monkeypatch.setattr(mhg, "create_head_group_processes", unexpected)
    with pytest.raises(ValueError, match="supported on NPU only"):
        mhg.prepare_cross_card_context(_mock_od_config(4), 12, 256)


def test_prepare_rejects_uninitialized_sp_group(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_omni.diffusion.distributed import parallel_state

    def uninitialized() -> Any:
        raise AssertionError("pipeline model parallel group is not initialized")

    monkeypatch.setattr(parallel_state, "get_sp_group", uninitialized)
    with pytest.raises(ValueError, match="initialized sequence-parallel group"):
        mhg.prepare_cross_card_context(_mock_od_config(4), 12, 256)


def test_prepare_rejects_sp_group_size_mismatch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mhg, "_sequence_parallel_group_ranks", lambda: [0, 1, 2, 3])
    with pytest.raises(ValueError, match=r"sequence_parallel_size=8 ranks, got 4: \[0, 1, 2, 3\]"):
        mhg.prepare_cross_card_context(_mock_od_config(4), 12, 256)


def test_create_head_group_processes_rejects_unordered_sp_group_ranks() -> None:
    layout = mhg.resolve_layout(4, 2, 4, 2)
    with pytest.raises(ValueError, match="ascending order"):
        mhg.create_head_group_processes(layout, [1, 0, 3, 2])


def test_moe_expert_range_follows_grid_rank() -> None:
    layout = mhg.resolve_layout(4, 2, 4, 2)
    mhg.set_head_group_context(layout, mhg.MoEParallelGroup(group=None, world_size=2, rank=0))
    mhg._head_group_processes = mhg.HeadGroupProcesses(gather_group=None, exchange_group=None, grid_rank=3)
    try:
        with torch.device("meta"):
            moe = Magi2MultiHeadMoE(
                Magi2MultiHeadMoEConfig(
                    hidden_size=8,
                    num_heads=4,
                    num_experts=2,
                    top_k=2,
                    expert_intermediate_size=6,
                    params_dtype=torch.bfloat16,
                )
            )
        assert moe.expert_range == (6, 8)
        assert moe.gate.shape[0] == layout.experts_per_card
    finally:
        mhg._head_group_layout = None
        mhg._moe_ep_group = None
        mhg._head_group_processes = None


# ---------------------------------------------------------------------------
# Layout algebra: rank mapping, expert ranges, process group ranks
# ---------------------------------------------------------------------------


def test_layout_rank_mapping_oracle() -> None:
    layout = mhg.resolve_layout(12, 256, 8, 4)
    assert [layout.head_group_of_rank(rank) for rank in range(8)] == [0, 1, 2, 3, 0, 1, 2, 3]
    assert [layout.position_of_rank(rank) for rank in range(8)] == [0, 0, 0, 0, 1, 1, 1, 1]
    assert layout.gather_group_ranks(0) == (0, 4)
    assert layout.gather_group_ranks(3) == (3, 7)
    assert layout.exchange_group_ranks(0) == (0, 1, 2, 3)
    assert layout.exchange_group_ranks(1) == (4, 5, 6, 7)
    assert layout.head_range(2) == (6, 9)
    assert layout.expert_range(0) == (0, 384)
    assert layout.expert_range(4) == (384, 768)


def test_layout_position_cut_crosses_inside_single_head() -> None:
    # 4 heads on 8 cards with G=4: 1 head per group, cut splits head's experts.
    layout = mhg.resolve_layout(4, 256, 8, 4)
    assert layout.heads_per_group == 1
    assert layout.experts_per_card == 128
    assert layout.expert_range(1) == (0, 128)
    assert layout.expert_range(5) == (128, 256)


def test_layout_g2_8_cards() -> None:
    """G=2, 12 heads, 8 cards: 6 heads/group, 4 cards/group."""
    layout = mhg.resolve_layout(12, 256, 8, 2)
    assert layout.heads_per_group == 6
    assert layout.cards_per_group == 4
    assert layout.experts_per_group == 6 * 256
    assert layout.experts_per_card == layout.experts_per_group // 4
    assert layout.gather_group_ranks(0) == (0, 2, 4, 6)
    assert layout.gather_group_ranks(1) == (1, 3, 5, 7)
    assert layout.exchange_group_ranks(0) == (0, 1)
    assert layout.exchange_group_ranks(3) == (6, 7)


def test_layout_g1_8_cards() -> None:
    """G=1, 12 heads, 8 cards: all heads in 1 group, 8 cards, zero token exchange."""
    layout = mhg.resolve_layout(12, 256, 8, 1)
    assert layout.heads_per_group == 12
    assert layout.cards_per_group == 8
    assert layout.exchange_group_ranks(0) == (0,)  # single-member exchange groups
    assert layout.gather_group_ranks(0) == tuple(range(8))  # all in 1 gather group


def test_layout_8_heads_8_cards_all_valid_g() -> None:
    """H=8, W=8: G=4, 2, 1 are cross-card; G=8 gives P=1 (native equivalent)."""
    for G, expected_p, expected_h in [(4, 2, 2), (2, 4, 4), (1, 8, 8)]:
        layout = mhg.resolve_layout(8, 256, 8, G)
        assert layout.cards_per_group == expected_p
        assert layout.heads_per_group == expected_h
        assert layout.experts_per_card == 256  # always H*E/W regardless of G


# ---------------------------------------------------------------------------
# GatherSlot state machine
# ---------------------------------------------------------------------------


def test_gather_slot_state_machine() -> None:
    slot = mhg.GatherSlot(buffers={"gate": torch.empty(4, 8)})
    assert slot.state == "free"
    slot.transition("free", "gathering")
    slot.transition("gathering", "ready")
    slot.transition("ready", "in_use")
    slot.transition("in_use", "free")
    with pytest.raises(RuntimeError, match="state"):
        slot.transition("ready", "free")


# ---------------------------------------------------------------------------
# GatherScheduler and hooks
# ---------------------------------------------------------------------------


class _FakeRouter(nn.Module):
    def __init__(self, rows: int) -> None:
        super().__init__()
        self.expert_bias = nn.Parameter(torch.zeros(rows))
        self.expert_bias_ema = nn.Parameter(torch.zeros(rows))


class _FakeMoE(nn.Module):
    def __init__(self, rows: int, head_dim: int, expert_dim: int) -> None:
        super().__init__()
        self.gate = nn.Parameter(torch.randn(rows, head_dim))
        self.W_gate = nn.Parameter(torch.randn(rows, head_dim, expert_dim))
        self.W_up = nn.Parameter(torch.randn(rows, head_dim, expert_dim))
        self.W_down = nn.Parameter(torch.randn(rows, expert_dim, head_dim))
        self.router = _FakeRouter(rows)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states


class _FakeBlock(nn.Module):
    def __init__(self, rows: int, head_dim: int, expert_dim: int, with_moe: bool) -> None:
        super().__init__()
        hidden = 4 * head_dim
        self.proj = nn.Linear(hidden, hidden)
        if with_moe:
            self.moe = _FakeMoE(rows, head_dim, expert_dim)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if hasattr(self, "moe"):
            hidden_states = self.moe(hidden_states)
        return self.proj(hidden_states)


class _FakeModel(nn.Module):
    _layerwise_offload_blocks_attrs = ["blocks"]

    def __init__(self, block_specs: list[bool], rows: int, head_dim: int, expert_dim: int) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(_FakeBlock(rows, head_dim, expert_dim, with_moe) for with_moe in block_specs)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            hidden_states = block(hidden_states)
        return hidden_states


class _FakeStream:
    def __init__(self) -> None:
        self.waited_events: list[object] = []

    def wait_stream(self, other: object) -> None:
        pass

    def wait_event(self, event: object) -> None:
        self.waited_events.append(event)


class _FakeEvent:
    def __init__(self) -> None:
        self.recorded_stream: object = None

    def record(self, stream: object) -> None:
        self.recorded_stream = stream


class _FakeStreamContext:
    def __init__(self, stream: object) -> None:
        self.stream = stream

    def __enter__(self) -> object:
        return self.stream

    def __exit__(self, *exc: object) -> None:
        return None


@pytest.fixture
def scheduler_env(monkeypatch: pytest.MonkeyPatch):
    main_stream = _FakeStream()
    comm_stream = _FakeStream()
    events: list[_FakeEvent] = []

    def fake_event() -> _FakeEvent:
        event = _FakeEvent()
        events.append(event)
        return event

    platform = mhg.current_omni_platform
    monkeypatch.setattr(platform, "Stream", lambda: comm_stream)
    monkeypatch.setattr(platform, "Event", fake_event)
    monkeypatch.setattr(platform, "current_stream", lambda: main_stream)
    monkeypatch.setattr(platform, "stream", _FakeStreamContext)

    def fake_all_gather_into_tensor(output: torch.Tensor, shard: torch.Tensor, group=None) -> None:
        cards = output.shape[0] // shard.shape[0]
        output.view(cards, *shard.shape).copy_(shard.unsqueeze(0))

    monkeypatch.setattr(dist, "all_gather_into_tensor", fake_all_gather_into_tensor)
    return SimpleNamespace(main_stream=main_stream, comm_stream=comm_stream, events=events)


def _make_scheduler(monkeypatch: pytest.MonkeyPatch) -> mhg.GatherScheduler:
    layout = mhg.resolve_layout(4, 2, 4, 2)
    return mhg.GatherScheduler(
        layout, mhg.HeadGroupProcesses(gather_group=SimpleNamespace(), exchange_group=SimpleNamespace())
    )


def test_scheduler_rejects_native_degenerate_layout() -> None:
    layout = mhg.resolve_layout(4, 2, 4, 4)  # P=1
    with pytest.raises(ValueError, match="cards_per_group"):
        mhg.GatherScheduler(layout, mhg.HeadGroupProcesses(None, None))


def test_scheduler_requires_gather_group() -> None:
    layout = mhg.resolve_layout(4, 2, 4, 2)
    with pytest.raises(ValueError, match="gather process groups"):
        mhg.GatherScheduler(layout, mhg.HeadGroupProcesses(None, None))


def test_install_discovers_moe_blocks_only(monkeypatch: pytest.MonkeyPatch, scheduler_env) -> None:
    scheduler = _make_scheduler(monkeypatch)
    model = _FakeModel([True, False, True], rows=2, head_dim=2, expert_dim=3)
    installed = scheduler.install(model)

    assert [(type(block).__name__, type(moe).__name__) for block, moe in installed] == [
        ("_FakeBlock", "_FakeMoE"),
        ("_FakeBlock", "_FakeMoE"),
    ]
    for block, _ in installed:
        assert mhg._HOOK_NAME_LAYER in block._hook_registry._hooks
    for _, moe in installed:
        assert mhg._HOOK_NAME_MOE in moe._hook_registry._hooks
    dense = model.blocks[1]
    assert not hasattr(dense, "_hook_registry") or mhg._HOOK_NAME_LAYER not in dense._hook_registry._hooks


def test_scheduler_binds_and_restores_shard_references(monkeypatch: pytest.MonkeyPatch, scheduler_env) -> None:
    scheduler = _make_scheduler(monkeypatch)
    moe = _FakeMoE(rows=2, head_dim=2, expert_dim=3)
    scheduler.install(_FakeModel([True], rows=2, head_dim=2, expert_dim=3))
    shard_ptrs = {name: mhg._resolve_parameter(moe, name).data_ptr() for name in mhg.SHARDED_MOE_PARAMETER_NAMES}

    scheduler.issue_gather(moe)
    slot = scheduler.slot_for(moe)
    assert slot.state == "ready"
    assert scheduler_env.events[-1].recorded_stream is scheduler_env.comm_stream

    scheduler.bind_weights(moe)
    assert slot.state == "in_use"
    slot_ptrs = {buffer.data_ptr() for buffer in slot.buffers.values()}
    for name in mhg.SHARDED_MOE_PARAMETER_NAMES:
        assert mhg._resolve_parameter(moe, name).data_ptr() in slot_ptrs
    original_gate = slot.refs["gate"]
    assert torch.equal(moe.gate.data, original_gate.repeat(2, 1))

    scheduler.restore_weights(moe)
    assert slot.state == "free"
    for name in mhg.SHARDED_MOE_PARAMETER_NAMES:
        assert mhg._resolve_parameter(moe, name).data_ptr() == shard_ptrs[name]


def test_scheduler_waits_latest_done_event(monkeypatch: pytest.MonkeyPatch, scheduler_env) -> None:
    scheduler = _make_scheduler(monkeypatch)
    moe = _FakeMoE(rows=2, head_dim=2, expert_dim=3)
    scheduler.install(_FakeModel([True], rows=2, head_dim=2, expert_dim=3))

    scheduler.issue_gather(moe)
    first_event = scheduler_env.events[-1]
    scheduler.bind_weights(moe)
    scheduler.restore_weights(moe)

    scheduler.issue_gather(moe)
    second_event = scheduler_env.events[-1]
    assert second_event is not first_event
    scheduler.bind_weights(moe)
    assert scheduler_env.main_stream.waited_events[-1] is second_event


def test_scheduler_self_heals_after_aborted_forward(monkeypatch: pytest.MonkeyPatch, scheduler_env, caplog) -> None:
    scheduler = _make_scheduler(monkeypatch)
    moe = _FakeMoE(rows=2, head_dim=2, expert_dim=3)
    scheduler.install(_FakeModel([True], rows=2, head_dim=2, expert_dim=3))
    shard_ptrs = {name: mhg._resolve_parameter(moe, name).data_ptr() for name in mhg.SHARDED_MOE_PARAMETER_NAMES}

    scheduler.issue_gather(moe)
    slot = scheduler.slot_for(moe)
    scheduler.bind_weights(moe)
    assert slot.state == "in_use"

    with caplog.at_level(logging.WARNING):
        scheduler.issue_gather(moe)
    assert any("aborted forward" in record.message for record in caplog.records)
    assert slot.state == "ready"
    for name in mhg.SHARDED_MOE_PARAMETER_NAMES:
        assert mhg._resolve_parameter(moe, name).data_ptr() == shard_ptrs[name]

    scheduler.bind_weights(moe)
    scheduler.restore_weights(moe)
    assert slot.state == "free"


def test_hooked_forward_round_trips_tokens(monkeypatch: pytest.MonkeyPatch, scheduler_env) -> None:
    scheduler = _make_scheduler(monkeypatch)
    model = _FakeModel([True, False, True], rows=2, head_dim=2, expert_dim=3)
    scheduler.install(model)

    hidden = torch.randn(5, 4 * 2)
    output = model(hidden)
    assert output.shape == hidden.shape
    assert all(scheduler.slot_for(moe) is None for moe in scheduler._moe_modules), "every slot is free"
    for moe in scheduler._moe_modules:
        for name in mhg.SHARDED_MOE_PARAMETER_NAMES:
            assert mhg._resolve_parameter(moe, name).shape[0] == 2


class _OrderTrackingDloHook(ModelHook):
    _HOOK_NAME = "distributed_layerwise_offload"

    def __init__(self, seen: list[str], moe_module: nn.Module, dlo_gate: torch.Tensor) -> None:
        self._seen = seen
        self._moe_module = moe_module
        self._dlo_gate = dlo_gate

    def pre_forward(self, module: nn.Module, *args: Any, **kwargs: Any) -> tuple[tuple, dict]:
        self._seen.append("dlo_pre")
        set_tensor_storage(mhg._resolve_parameter(self._moe_module, "gate"), self._dlo_gate)
        return args, kwargs

    def post_forward(self, module: nn.Module, output: Any) -> Any:
        self._seen.append("dlo_post")
        return output


def test_dlo_hook_runs_first_and_gather_reads_bound_weights(monkeypatch: pytest.MonkeyPatch, scheduler_env) -> None:
    from vllm_omni.diffusion.hooks.base import HookRegistry

    scheduler = _make_scheduler(monkeypatch)
    model = _FakeModel([True], rows=2, head_dim=2, expert_dim=3)
    installed = scheduler.install(model)
    block, moe = installed[0]

    seen: list[str] = []
    gather_seen: list[str] = []
    original_issue = scheduler.issue_gather

    def tracking_issue(moe_module: nn.Module) -> None:
        gather_seen.append(mhg._resolve_parameter(moe_module, "gate").data_ptr())
        original_issue(moe_module)

    monkeypatch.setattr(scheduler, "issue_gather", tracking_issue)

    dlo_gate = torch.randn(2, 2)
    HookRegistry.get_or_create(block).register_hook(
        _OrderTrackingDloHook._HOOK_NAME, _OrderTrackingDloHook(seen, moe, dlo_gate)
    )

    hidden = torch.randn(4, 4 * 2)
    output = model(hidden)
    assert output.shape == hidden.shape
    assert seen == ["dlo_pre", "dlo_post"]
    assert gather_seen[0] == dlo_gate.data_ptr()
    assert mhg._resolve_parameter(moe, "gate").data_ptr() == dlo_gate.data_ptr()


def test_meta_constructed_moe_registers_head_group_slice() -> None:
    layout = mhg.resolve_layout(4, 2, 4, 2)
    exchange_group = mhg.MoEParallelGroup(group=None, world_size=2, rank=0)
    mhg.set_head_group_context(layout, exchange_group)
    mhg._head_group_processes = mhg.HeadGroupProcesses(gather_group=None, exchange_group=None, grid_rank=0)
    try:
        with torch.device("meta"):
            moe = Magi2MultiHeadMoE(
                Magi2MultiHeadMoEConfig(
                    hidden_size=8,
                    num_heads=4,
                    num_experts=2,
                    top_k=2,
                    expert_intermediate_size=6,
                    params_dtype=torch.bfloat16,
                )
            )
        assert moe.gate.shape == (2, 2)
        for name in mhg.SHARDED_MOE_PARAMETER_NAMES:
            assert mhg._resolve_parameter(moe, name).mmap_weight_transform == moe.head_group_slice
        meta_gate = torch.empty(8, 2, dtype=torch.float32, device="meta")
        sliced = moe.head_group_slice(meta_gate)
        assert sliced.shape == (2, 2)
    finally:
        mhg._head_group_layout = None
        mhg._moe_ep_group = None
        mhg._head_group_processes = None


@pytest.mark.parametrize("offload_hook_name", ["distributed_layerwise_offload", "layerwise_offload"])
def test_gather_hook_names_sort_after_offload_hooks(offload_hook_name: str) -> None:
    assert mhg._HOOK_NAME_LAYER > offload_hook_name
    assert mhg._HOOK_NAME_MOE > offload_hook_name


def _make_overlap_scheduler(overlap_layers: int = 1) -> mhg.GatherScheduler:
    layout = mhg.resolve_layout(4, 2, 4, 2)
    return mhg.GatherScheduler(
        layout,
        mhg.HeadGroupProcesses(gather_group=SimpleNamespace(), exchange_group=SimpleNamespace()),
        overlap_layers=overlap_layers,
    )


def _blocks_with_layer_hook(model: nn.Module) -> list[int]:
    hooked: list[int] = []
    for index, block in enumerate(model.blocks):
        registry = getattr(block, "_hook_registry", None)
        if registry is not None and mhg._HOOK_NAME_LAYER in registry._hooks:
            hooked.append(index)
    return hooked


def _layer_hook_for(scheduler: mhg.GatherScheduler, block: nn.Module) -> Any:
    return next(hook for hook in scheduler._layer_hooks if hook.block is block)


def _shard_ptrs(moe: nn.Module) -> dict[str, int]:
    return {name: mhg._resolve_parameter(moe, name).data_ptr() for name in mhg.SHARDED_MOE_PARAMETER_NAMES}


@pytest.mark.parametrize("overlap_layers", [2, -1, True, "1", 1.0])
def test_scheduler_rejects_unsupported_overlap_layers(overlap_layers) -> None:
    layout = mhg.resolve_layout(4, 2, 4, 2)
    processes = mhg.HeadGroupProcesses(gather_group=SimpleNamespace(), exchange_group=SimpleNamespace())
    with pytest.raises(ValueError, match="mh_moe_prefetch_overlap_layers must be one of"):
        mhg.GatherScheduler(layout, processes, overlap_layers=overlap_layers)


@pytest.mark.parametrize(
    "block_specs,overlap_layers,expected",
    [
        ([False, True, True, False, False, True], 0, [1, 2, 5]),
        ([False, True, True, False, False, True], 1, [0, 1, 2, 4, 5]),
        ([True, False], 0, [0]),
        ([True, False], 1, [0, 1]),
    ],
)
def test_install_places_layer_hooks_by_overlap_mode(scheduler_env, block_specs, overlap_layers, expected) -> None:
    scheduler = _make_overlap_scheduler(overlap_layers)
    model = _FakeModel(block_specs, rows=2, head_dim=2, expert_dim=3)
    installed = scheduler.install(model)

    assert _blocks_with_layer_hook(model) == expected
    assert len(scheduler._layer_hooks) == len(expected)
    if overlap_layers == 1:
        assert scheduler._layer_hooks[-1].next_block is model.blocks[0]

    scheduler.remove(installed)
    assert _blocks_with_layer_hook(model) == []
    for _, moe in installed:
        assert mhg._HOOK_NAME_MOE not in moe._hook_registry._hooks


def test_overlap_zero_keeps_a_single_slot(scheduler_env) -> None:
    scheduler = _make_overlap_scheduler(0)
    model = _FakeModel([True, True], rows=2, head_dim=2, expert_dim=3)
    scheduler.install(model)
    first, second = scheduler._moe_modules

    scheduler.before_layer(_layer_hook_for(scheduler, model.blocks[0]))

    assert scheduler.slot_for(first).state == "ready"
    assert scheduler.slot_for(second) is None
    assert scheduler._acquire_slot(second) is None
    assert len(scheduler._slots) == 1


def test_overlap_one_issues_next_gather_into_second_slot(scheduler_env) -> None:
    scheduler = _make_overlap_scheduler(1)
    model = _FakeModel([True, True, False], rows=2, head_dim=2, expert_dim=3)
    scheduler.install(model)
    first, second = scheduler._moe_modules

    scheduler.before_layer(_layer_hook_for(scheduler, model.blocks[0]))

    own, ahead = scheduler.slot_for(first), scheduler.slot_for(second)
    assert own is not None and ahead is not None and own is not ahead
    assert own.state == "ready" and ahead.state == "ready"
    assert len(scheduler._slots) == 2
    assert scheduler._acquire_slot(first) is None, "both slots busy: no third one is allocated"
    assert scheduler_env.comm_stream.waited_events == [], "shard already on device: nothing to wait for"
    issued_event = ahead.done_event

    scheduler.bind_weights(first)
    scheduler.restore_weights(first)
    assert own.state == "free"

    scheduler.before_layer(_layer_hook_for(scheduler, model.blocks[1]))
    assert scheduler.slot_for(second) is ahead
    assert ahead.done_event is issued_event
    assert len(scheduler._slots) == 2


def test_bind_weights_gathers_when_nothing_was_issued(scheduler_env) -> None:
    scheduler = _make_overlap_scheduler(1)
    moe = _FakeMoE(rows=2, head_dim=2, expert_dim=3)
    scheduler.install(_FakeModel([True], rows=2, head_dim=2, expert_dim=3))

    scheduler.bind_weights(moe)

    slot = scheduler.slot_for(moe)
    assert slot is not None and slot.state == "in_use"
    assert scheduler_env.main_stream.waited_events[-1] is slot.done_event
    scheduler.restore_weights(moe)
    assert slot.state == "free"


def test_overlap_one_recovers_slot_left_in_use(scheduler_env, caplog) -> None:
    scheduler = _make_overlap_scheduler(1)
    model = _FakeModel([True, True], rows=2, head_dim=2, expert_dim=3)
    scheduler.install(model)
    first, second = scheduler._moe_modules
    first_shards = _shard_ptrs(first)
    scheduler.before_layer(_layer_hook_for(scheduler, model.blocks[0]))
    scheduler.bind_weights(first)

    with caplog.at_level(logging.WARNING):
        scheduler.bind_weights(first)

    slot = scheduler.slot_for(first)
    assert slot is not None and slot.state == "in_use"
    assert any("aborted forward" in record.message for record in caplog.records)
    assert set(_shard_ptrs(first).values()) == {buffer.data_ptr() for buffer in slot.buffers.values()}
    assert scheduler.slot_for(second).state == "ready", "the other slot is untouched"

    scheduler.restore_weights(first)
    assert _shard_ptrs(first) == first_shards


def test_slots_restore_their_own_shard_references(scheduler_env) -> None:
    scheduler = _make_overlap_scheduler(1)
    model = _FakeModel([True, True], rows=2, head_dim=2, expert_dim=3)
    scheduler.install(model)
    first, second = scheduler._moe_modules
    first_shards, second_shards = _shard_ptrs(first), _shard_ptrs(second)
    scheduler.before_layer(_layer_hook_for(scheduler, model.blocks[0]))
    scheduler.bind_weights(first)
    scheduler.bind_weights(second)
    assert scheduler.slot_for(first).state == "in_use"
    assert scheduler.slot_for(second).state == "in_use"

    scheduler.restore_weights(second)

    assert _shard_ptrs(second) == second_shards
    first_slot = scheduler.slot_for(first)
    assert first_slot is not None and first_slot.state == "in_use"
    assert set(_shard_ptrs(first).values()) == {buffer.data_ptr() for buffer in first_slot.buffers.values()}
    scheduler.restore_weights(first)
    assert _shard_ptrs(first) == first_shards


class _FakePrefetchHook(ModelHook):
    """Stands in for a hook that prefetches the weights of ``next_block``; only what the interface reads."""

    def __init__(self, next_block: nn.Module | None, ready_event: object) -> None:
        self.next_block = next_block
        self._ready_event = ready_event

    def prefetch_ready_event(self) -> object:
        return self._ready_event


def _register_prefetch_hook(block: nn.Module, hook: ModelHook) -> None:
    HookRegistry.get_or_create(block).register_hook("fake_weight_prefetch", hook)


def test_shard_ready_event_waits_for_any_hook_prefetching_next_block(scheduler_env) -> None:
    scheduler = _make_overlap_scheduler(1)
    model = _FakeModel([False, True, True], rows=2, head_dim=2, expert_dim=3)
    scheduler.install(model)
    current, following, target = model.blocks[1], model.blocks[2], scheduler._moe_modules[1]
    event = object()
    _register_prefetch_hook(current, _FakePrefetchHook(next_block=following, ready_event=event))

    assert scheduler._shard_ready_event(current, following, target) is event

    scheduler.before_layer(_layer_hook_for(scheduler, current))
    assert scheduler_env.comm_stream.waited_events == [event], "the comm stream waits for the prefetch first"
    assert scheduler.slot_for(target).state == "ready"


def test_overlap_one_waits_for_the_layerwise_offload_hook(scheduler_env) -> None:
    scheduler = _make_overlap_scheduler(1)
    model = _FakeModel([False, True, True], rows=2, head_dim=2, expert_dim=3)
    scheduler.install(model)
    current, following, target = model.blocks[1], model.blocks[2], scheduler._moe_modules[1]
    offload_hook = LayerwiseOffloadHook(
        next_block=following,
        device=torch.device("cpu"),
        stream=_FakeStream(),
        pin_memory=False,
    )
    HookRegistry.get_or_create(current).register_hook(LayerwiseOffloadHook._HOOK_NAME, offload_hook)
    offload_hook.pre_forward(current)

    assert scheduler._shard_ready_event(current, following, target) is offload_hook.prefetch_ready_event()

    scheduler.before_layer(_layer_hook_for(scheduler, current))
    assert scheduler_env.comm_stream.waited_events == [offload_hook.prefetch_ready_event()]
    assert scheduler.slot_for(target).state == "ready"


def test_overlap_one_waits_for_the_distributed_layerwise_offload_hook(scheduler_env) -> None:
    scheduler = _make_overlap_scheduler(1)
    model = _FakeModel([False, True, True], rows=2, head_dim=2, expert_dim=3)
    scheduler.install(model)
    current, following, target = model.blocks[1], model.blocks[2], scheduler._moe_modules[1]
    offload_hook = DistributedLayerwiseOffloadHook(
        next_block=following,
        device=torch.device("cpu"),
        dp_group=None,
        dp_size=1,
        rank=0,
        pin_memory=False,
    )
    HookRegistry.get_or_create(current).register_hook(DistributedLayerwiseOffloadHook._HOOK_NAME, offload_hook)
    offload_hook.pre_forward(current)

    assert scheduler._shard_ready_event(current, following, target) is offload_hook.prefetch_ready_event()

    scheduler.before_layer(_layer_hook_for(scheduler, current))
    assert scheduler_env.comm_stream.waited_events == [offload_hook.prefetch_ready_event()]
    assert scheduler.slot_for(target).state == "ready"


def test_shard_ready_event_gathers_when_nothing_prefetches_next_block(scheduler_env) -> None:
    scheduler = _make_overlap_scheduler(1)
    model = _FakeModel([False, True, True], rows=2, head_dim=2, expert_dim=3)
    scheduler.install(model)

    assert scheduler._shard_ready_event(model.blocks[1], model.blocks[2], scheduler._moe_modules[1]) is None


def test_shard_ready_event_ignores_prefetch_of_another_block(scheduler_env) -> None:
    scheduler = _make_overlap_scheduler(1)
    model = _FakeModel([False, True, True, False], rows=2, head_dim=2, expert_dim=3)
    scheduler.install(model)
    current, following, target = model.blocks[1], model.blocks[2], scheduler._moe_modules[1]
    _register_prefetch_hook(current, _FakePrefetchHook(next_block=model.blocks[3], ready_event=object()))

    assert scheduler._shard_ready_event(current, following, target) is None


def test_shard_ready_event_defers_while_prefetch_has_not_started(scheduler_env) -> None:
    scheduler = _make_overlap_scheduler(1)
    with torch.device("meta"):
        model = _FakeModel([False, True, True], rows=2, head_dim=2, expert_dim=3)
    scheduler.install(model)
    current, following, target = model.blocks[1], model.blocks[2], scheduler._moe_modules[1]
    _register_prefetch_hook(current, _FakePrefetchHook(next_block=following, ready_event=None))

    assert scheduler._shard_ready_event(current, following, target) is mhg._DEFER

    scheduler.before_layer(_layer_hook_for(scheduler, current))
    assert scheduler.slot_for(target) is None, "gathered later, at the target block's own start"
    assert len(scheduler._slots) == 1


def test_shard_ready_event_defers_when_shard_is_not_on_device(scheduler_env) -> None:
    scheduler = _make_overlap_scheduler(1)
    with torch.device("meta"):
        model = _FakeModel([False, True, True], rows=2, head_dim=2, expert_dim=3)
    scheduler.install(model)

    assert scheduler._shard_ready_event(model.blocks[1], model.blocks[2], scheduler._moe_modules[1]) is mhg._DEFER


def test_hooked_forward_matches_across_overlap_modes(monkeypatch: pytest.MonkeyPatch, scheduler_env) -> None:
    gathers: list[int] = []
    gate_ptrs_during_forward: list[int] = []

    def counting_all_gather_into_tensor(output: torch.Tensor, shard: torch.Tensor, group=None) -> None:
        gathers.append(shard.data_ptr())
        cards = output.shape[0] // shard.shape[0]
        output.view(cards, *shard.shape).copy_(shard.unsqueeze(0))

    def recording_forward(self: _FakeMoE, hidden_states: torch.Tensor) -> torch.Tensor:
        gate_ptrs_during_forward.append(self.gate.data_ptr())
        return hidden_states

    monkeypatch.setattr(dist, "all_gather_into_tensor", counting_all_gather_into_tensor)
    monkeypatch.setattr(_FakeMoE, "forward", recording_forward)

    hidden = torch.randn(5, 4 * 2)
    template = _FakeModel([False, True, True, False, True], rows=2, head_dim=2, expert_dim=3)
    outputs, slot_counts, gather_counts = [], [], []
    for overlap_layers in (0, 1):
        scheduler = _make_overlap_scheduler(overlap_layers)
        model = copy.deepcopy(template)
        scheduler.install(model)
        shard_ptrs = {ptr for moe in scheduler._moe_modules for ptr in _shard_ptrs(moe).values()}
        gathers.clear()
        gate_ptrs_during_forward.clear()

        outputs.append(model(hidden))

        slot_ptrs = {buffer.data_ptr() for slot in scheduler._slots for buffer in slot.buffers.values()}
        assert len(gate_ptrs_during_forward) == 3
        assert set(gate_ptrs_during_forward) <= slot_ptrs
        assert not set(gate_ptrs_during_forward) & shard_ptrs
        assert len(gathers) == 3 * len(mhg.SHARDED_MOE_PARAMETER_NAMES)
        assert all(slot.state == "free" for slot in scheduler._slots)
        for moe in scheduler._moe_modules:
            assert mhg._resolve_parameter(moe, "gate").shape[0] == 2
        slot_counts.append(len(scheduler._slots))
        gather_counts.append(len(gathers))

    assert torch.equal(outputs[0], outputs[1])
    assert slot_counts == [1, 2]
    assert gather_counts == [18, 18]


def test_enable_cross_card_experts_reads_overlap_layers(monkeypatch: pytest.MonkeyPatch, scheduler_env) -> None:
    monkeypatch.setattr(mhg, "_head_group_layout", mhg.resolve_layout(4, 2, 4, 2))
    monkeypatch.setattr(mhg, "_head_group_processes", mhg.HeadGroupProcesses(SimpleNamespace(), SimpleNamespace()))

    def hooked_blocks(od_config: SimpleNamespace) -> list[int]:
        model = _FakeModel([False, True], rows=2, head_dim=2, expert_dim=3)
        mhg.enable_cross_card_experts(od_config, model)
        return _blocks_with_layer_hook(model)

    assert hooked_blocks(SimpleNamespace(mh_moe_num_head_groups=2, mh_moe_prefetch_overlap_layers=1)) == [0, 1]
    assert hooked_blocks(SimpleNamespace(mh_moe_num_head_groups=2)) == [1], "option absent: overlap 0"
    assert hooked_blocks(SimpleNamespace(mh_moe_num_head_groups=0, mh_moe_prefetch_overlap_layers=1)) == []
