# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.distributed as dist
from torch import nn

from vllm_omni.diffusion.distributed import mh_moe_head_groups as mhg
from vllm_omni.diffusion.hooks.base import ModelHook
from vllm_omni.diffusion.models.magi2.layers.native.mh_moe import (
    Magi2MultiHeadMoE,
    Magi2MultiHeadMoEConfig,
)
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


def _mock_od_config(num_groups: int, sp_size: int = 8, tp_size: int = 1, dp_size: int = 1) -> SimpleNamespace:
    return SimpleNamespace(
        mh_moe_num_head_groups=num_groups,
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp_size,
            data_parallel_size=dp_size,
            sequence_parallel_size=sp_size,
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
    slot = scheduler.slot
    assert slot.state == "ready"
    assert scheduler_env.events[-1].recorded_stream is scheduler_env.comm_stream

    scheduler.bind_weights(moe)
    assert slot.state == "in_use"
    slot_ptrs = {buffer.data_ptr() for buffer in slot.buffers.values()}
    for name in mhg.SHARDED_MOE_PARAMETER_NAMES:
        assert mhg._resolve_parameter(moe, name).data_ptr() in slot_ptrs
    original_gate = scheduler._current_refs["gate"]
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
    slot = scheduler.slot
    shard_ptrs = {name: mhg._resolve_parameter(moe, name).data_ptr() for name in mhg.SHARDED_MOE_PARAMETER_NAMES}

    scheduler.issue_gather(moe)
    slot = scheduler.slot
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
    assert scheduler.slot.state == "free"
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


def test_gather_hook_names_sort_after_offload_hooks() -> None:
    assert mhg._HOOK_NAME_LAYER > "distributed_layerwise_offload"
    assert mhg._HOOK_NAME_MOE > "distributed_layerwise_offload"
