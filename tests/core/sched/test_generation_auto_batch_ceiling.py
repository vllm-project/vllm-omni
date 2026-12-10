# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""`generation_min_batch_size: auto` respects a per-stage ceiling.

A stage whose per-call cost grows with the batch gains nothing past the
historical cap of 4. A launch-bound stage (one HiFT decode costs about the same
at batch 1 and batch 8) wants a higher ceiling, but still smaller than
`max_num_seqs` so it does not over-wait when few sessions are live.
"""

import pytest

from vllm_omni.core.sched.omni_scheduler_mixin import OmniSchedulerMixin

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _Mixin(OmniSchedulerMixin):
    """Only the coalescing initializer is exercised here."""


def _init(extra, max_running):
    scheduler = object.__new__(_Mixin)
    scheduler.max_num_running_reqs = max_running
    scheduler._init_generation_coalescing(extra)
    return scheduler._generation_min_batch_size


def test_auto_defaults_to_the_historical_ceiling():
    assert _init({"generation_min_batch_size": "auto"}, 64) == 4


def test_auto_ceiling_is_configurable_upward():
    assert _init({"generation_min_batch_size": "auto", "generation_auto_batch_ceiling": 8}, 64) == 8


def test_auto_ceiling_never_exceeds_max_num_running():
    assert _init({"generation_min_batch_size": "auto", "generation_auto_batch_ceiling": 32}, 8) == 8


def test_auto_ceiling_is_at_least_one():
    assert _init({"generation_min_batch_size": "auto", "generation_auto_batch_ceiling": 0}, 64) == 1


def test_explicit_target_ignores_the_ceiling():
    assert _init({"generation_min_batch_size": 6, "generation_auto_batch_ceiling": 8}, 64) == 6
