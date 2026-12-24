# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest

from tests.model_tests.config_types import (
    ACC_DESCRIPTORS,
    AccelerationDescriptor,
    ModelAccs,
)
from tests.model_tests.model_builders.utils import (
    build_parallel_config_from_diff_accelerations,
    get_required_device_count,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.mark.parametrize("acc_desc", list(ACC_DESCRIPTORS.values()))
def test_parallel_accelerations_declare_device_count(acc_desc: AccelerationDescriptor) -> None:
    """Ensure model accelerations declare parallel kwargs + device count key or neither."""
    is_valid_parallel = acc_desc.omni_parallel_kwargs and acc_desc.device_count_key
    is_valid_nonparallel = not acc_desc.omni_parallel_kwargs and not acc_desc.device_count_key
    assert is_valid_parallel or is_valid_nonparallel


def test_pipeline_parallel_composes_with_cfg_within_ci_device_limit() -> None:
    accelerations = [ModelAccs.PIPELINE_PARALLEL, ModelAccs.CFG_PARALLEL]

    assert get_required_device_count(accelerations) == 4
    config = build_parallel_config_from_diff_accelerations(accelerations)
    assert config is not None
    assert config.pipeline_parallel_size == 2
    assert config.cfg_parallel_size == 2
