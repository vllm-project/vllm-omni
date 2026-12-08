# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU two-rank strategy parity: Gloo collectives with SDPA.

This ``core_model`` case stays under ``tests/diffusion`` so Ready Simple,
nightly CPU, and AMD ``core_model and cpu`` sweeps still collect it. The CUDA
offload cases live in ``tests/e2e/diffusion/test_cosmos3_strategy_ulysses.py``.
"""

import pytest

from tests.e2e.diffusion.test_cosmos3_strategy_ulysses import run_strategy_ulysses_two_rank_parity

pytestmark = [pytest.mark.diffusion, pytest.mark.parallel]


@pytest.mark.parametrize(
    ("device_type", "offload_mode"),
    [
        # CPU stays core_model for Ready/nightly `core_model and cpu` sweeps.
        pytest.param("cpu", "none", marks=[pytest.mark.cpu, pytest.mark.core_model]),
    ],
)
def test_strategy_ulysses_two_rank_parity(tmp_path, device_type, offload_mode):
    run_strategy_ulysses_two_rank_parity(tmp_path, device_type, offload_mode)
