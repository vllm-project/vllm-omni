# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The narrow-step Talker graph reuses one capture across nearby batch widths.

Live request counts move by one as sessions join and leave. A C8 duplex run
logged a separate capture for rows 9 through 16 (27-191 ms each), so the same
model work was captured eight times. Rounding the cache key to a bucket keeps
the graph reusable while the step still runs its real row count.
"""

import pytest

from vllm_omni.worker.talker_cuda_graph import _graph_row_bound

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize("rows,expected", [(1, 1), (2, 2), (3, 4), (5, 8), (9, 16), (15, 16), (16, 16)])
def test_row_bound_rounds_up_to_a_power_of_two(rows, expected):
    assert _graph_row_bound(rows) == expected


def test_widths_that_appeared_in_one_run_share_a_bucket():
    """rows 9..16 all map to the same capture, which is the whole point."""
    assert len({_graph_row_bound(r) for r in range(9, 17)}) == 1


def test_row_bound_is_capped_above_the_ceiling():
    assert _graph_row_bound(17) == 16
    assert _graph_row_bound(64) == 16


def test_row_bound_never_returns_zero():
    assert _graph_row_bound(0) == 1
