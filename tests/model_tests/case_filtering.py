# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""
Analogous to: https://github.com/vllm-project/vllm/blob/v0.23.0/tests/models/multimodal/generation/vlm_utils/case_filtering.py

This follows a similar pattern so that we can use `get_parametrized_options` to expand our test
configurations out, similar to the way in which vLLM expands supported input type tests. For now,
this mostly just means parametrizing over the test groups, which may be unique per model, but
doing so in this way lets us cleanly define test groups that may be heterogeneous + avoid having
excessive skip marks for features that may not be supported in every pipeline.
"""

# Engine initialization is currently quite expensive. For efficiency,
# when we run the tests, we should try to collapse compatible accelerations,
# because even with tiny models, the overhead of spinning up a new instance
# stacks up fast.
import itertools

import pytest

from tests.helpers.mark import hardware_marks
from tests.model_tests.config_types import (
    ACC_DESCRIPTORS,
    ModelAccs,
    ModelTestOpts,
    ModelTypeMarker,
)
from tests.model_tests.model_builders.utils import get_required_device_count
from vllm_omni.platforms import current_omni_platform

# These parallelism smoke tests use tiny weights on CUDA L4/B200 and ROCm MI325
# workers so they can validate multi-GPU wiring without downloading real model
# weights in CI.
#
# As such, no ModelAccs may require more than 4 GPUs, since we would otherwise skip
# them in the CI.
MAX_CI_DEVICES = 4


def get_test_group_marks(
    model_name: str,
    test_group: list[ModelAccs] | None,
    model_marks: list | None,
    model_type_marker: ModelTypeMarker,
    rocm_multigpu: bool = True,
    rocm_base: bool = True,
) -> list:
    """Build the full set of pytest marks for a test group.

    For now, single device groups default to core model, and multi device groups
    default to advanced_model marks. We also validate and throw if a test group exceeds
    the max number of GPUs for the CI to prevent accidentally adding configurations that
    would be skipped in the CI."""
    marks = list(model_marks) if model_marks is not None else []
    marks.append(getattr(pytest.mark, model_type_marker.value))

    if test_group is not None:
        # Ensure that we haven't requested model acceleration that are not compatible
        # with the model type, or haven't been forwarded through properly
        for acc in test_group:
            required_marker = ACC_DESCRIPTORS[acc].required_markers
            if required_marker is not None and required_marker != model_type_marker:
                raise ValueError(
                    f"{model_name} ({model_type_marker}) cannot use {acc}, which requires {required_marker}"
                )

    required_devices = get_required_device_count(test_group)
    if required_devices > MAX_CI_DEVICES:
        raise ValueError(
            f"Test group {test_group} for {model_name} requires {required_devices} devices, "
            f"but the max CI device count is {MAX_CI_DEVICES}. "
        )

    # hardware_marks only adds skipif for num_cards > 1, so the one-card
    # resources are set here. CUDA and ROCm both use one card, so the node id
    # stays unsuffixed. Multi-GPU groups keep the branch above.
    assert current_omni_platform is not None and current_omni_platform.device_count is not None
    device_count = current_omni_platform.device_count()
    if current_omni_platform.is_cuda() and device_count < required_devices:
        marks.append(pytest.mark.skip(reason=f"Need {required_devices} devices, got {device_count}"))
    hardware_resources: dict[str, str | list[str]]
    if required_devices > 1:
        hardware_resources = {"cuda": ["L4", "B200"]}
        if rocm_multigpu:
            hardware_resources["rocm"] = "MI325"
        marks.extend(
            hardware_marks(
                res=hardware_resources,
                num_cards=required_devices,
            )
        )
        marks.append(pytest.mark.full_model)
    else:
        hardware_resources = {"cuda": "L4"}
        if rocm_base:
            hardware_resources["rocm"] = "MI325"
        marks.extend(hardware_marks(res=hardware_resources, num_cards=1))
        marks.append(pytest.mark.core_model)
    return marks


def get_model_parametrization(model_name: str, test_info: ModelTestOpts, online: bool):
    """Given a model & its corresponding test options, build the list of pytest params
    to be run for this model. The base case (no accelerations) is always included. Extra
    test groups are always appended for offline tests, but are only added to the online
    tests if online_base_only is overridden to False to avoid redundant testing.
    """
    test_groups: list[list[ModelAccs] | None] = [None]
    if not (online and test_info.online_base_only) and test_info.extra_test_groups:
        test_groups.extend(test_info.extra_test_groups)

    return [
        pytest.param(
            model_name,
            test_group,
            test_info.supported_tasks,
            test_info.check_multi_output and test_group is None,
            test_info.check_determinism and test_group is None,
            # The divergence check compares generated outputs, which only the offline test does.
            *([] if online else [test_info.check_i2v_t2v_divergence]),
            id=f"{model_name}[{'+'.join(test_group)}]" if test_group else model_name,
            marks=get_test_group_marks(
                model_name,
                test_group,
                test_info.marks,
                model_type_marker=test_info.model_type_marker,
                rocm_multigpu=test_info.rocm_multigpu,
                rocm_base=test_info.rocm_base,
            ),
        )
        for test_group in test_groups
    ]


def get_parametrized_options(
    test_settings: dict[str, ModelTestOpts],
    online: bool = False,
):
    """Converts all the ModelTestOpts into an expanded list of parameters
    based on which accelerations are available.

    When online=True and a model has online_base_only=True, only the base case
    (no accelerations) is included for that model's parametrization to minimize
    redundancy between offline / online tests.
    """
    # Get a list per model type, where each entry contains a tuple of all of
    # that model type's cases, then flatten them into the top level so that
    # we can consume them in one mark.parametrize call.
    parametrization = [
        get_model_parametrization(model_name, test_info, online=online)
        for model_name, test_info in test_settings.items()
    ]
    return list(itertools.chain(*parametrization))
