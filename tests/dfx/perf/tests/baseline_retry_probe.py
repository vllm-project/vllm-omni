# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest

from tests.dfx.conftest import assert_baseline_within_tolerance

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_buildkite_baseline_retry_probe() -> None:
    assert_baseline_within_tolerance(
        {"mean_e2el_ms": 150.0},
        {"L4": {"mean_e2el_ms": 100.0}},
        "L4",
    )
