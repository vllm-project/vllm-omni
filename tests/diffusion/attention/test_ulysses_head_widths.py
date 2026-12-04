# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU coverage for the NPU overlap runner's head groups and auto candidates."""

import pytest
import torch

from vllm_omni.diffusion.attention.parallel import ulysses_overlap_npu as npu_overlap

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.mark.parametrize(
    "heads, world, groups, expected",
    [
        (24, 2, 1, (12,)),
        (24, 2, 2, (6, 6)),
        (24, 2, 3, (4, 4, 4)),
        (24, 2, (7, 5), (7, 5)),
        (56, 4, 2, (7, 7)),
        (56, 4, (6, 8), (6, 8)),
    ],
)
def test_head_widths_valid(heads, world, groups, expected):
    assert npu_overlap._head_widths(heads, world, groups) == expected


@pytest.mark.parametrize(
    "heads, world, groups",
    [
        (24, 2, 5),  # world x chunks does not divide heads
        (25, 2, 1),  # world does not divide heads
        (24, 2, (6, 5)),  # widths do not cover the rank's heads
        (24, 2, (6, 7)),  # widths exceed the rank's heads
        (24, 2, ()),  # no groups
        (24, 2, (0, 12)),  # zero width
        (24, 2, (13, -1)),  # negative width
    ],
)
def test_head_widths_invalid(heads, world, groups):
    with pytest.raises(ValueError):
        npu_overlap._head_widths(heads, world, groups)


def test_auto_candidates_include_even_uneven_and_tail_when_slices_are_large_enough():
    plans = npu_overlap.auto_candidates(2535, 12, 128, 2, 2)
    widths = [widths for widths, _tail in plans]
    assert (6, 6) in widths and (7, 5) in widths and (5, 7) in widths
    assert {(6, 6), (7, 5), (5, 7)} == set(widths)
    # Every width is offered both without and with the query tail.
    assert len(plans) == 6
    assert sum(tail for _widths, tail in plans) == 3


def test_auto_candidates_drop_groups_below_the_peer_byte_floor():
    # A tiny local sequence cannot clear 3 MiB per peer in any group.
    assert npu_overlap.auto_candidates(100, 12, 128, 2, 2) == []


def test_auto_candidates_single_group_has_no_tail():
    plans = npu_overlap.auto_candidates(6045, 12, 128, 2, 1)
    assert plans == [((12,), False)]


def test_auto_path_configures_the_selected_plan(monkeypatch):
    selected = ((7, 5), True)
    calls = {}

    class _FakeRunner:
        device = torch.device("cpu")

        def _auto_plan(self, *args):
            return selected

        def _configure(self, *shape, **kwargs):
            calls["shape"] = shape
            calls["kwargs"] = kwargs

        def run(self, query, key, value, attn_fn):
            return query

    pg = type("PG", (), {"group_name": "g"})()
    fake = _FakeRunner()
    monkeypatch.setitem(npu_overlap._RUNNERS, (pg.group_name, torch.device("cpu")), fake)
    q = torch.empty(1, 64, 8, 64, dtype=torch.bfloat16)
    assert npu_overlap.run_ulysses_overlap_npu(pg, q, q, q, lambda a, b, c: a, chunks=2, auto=True) is q
    assert calls["shape"] == (64, 8, 64, selected[0], torch.bfloat16)
    assert calls["kwargs"] == {"tail": True}
