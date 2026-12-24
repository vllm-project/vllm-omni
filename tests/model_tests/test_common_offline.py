# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from pathlib import Path

import pytest

from tests.model_tests.case_filtering import get_parametrized_options
from tests.model_tests.config_types import (
    ModelAccs,
    ModelTasks,
)
from tests.model_tests.model_builders.model_params import get_sampling_params
from tests.model_tests.model_builders.utils import build_omni_from_diff_accelerations
from tests.model_tests.model_settings import MODEL_TEST_SETTINGS
from tests.model_tests.task_runners import (
    TASK_RUNNERS,
    OfflineTaskInputs,
    run_determinism,
    run_multi_output,
)

# NOTE: Hardware and model type marks are added dynamically based on test requirements and model type
pytestmark = [pytest.mark.xdist, pytest.mark.usefixtures("diffusion_master_port")]


@pytest.mark.parametrize(
    "model_name,accelerations,supported_tasks,check_multioutput,check_determinism,check_i2v_t2v_divergence",
    get_parametrized_options(MODEL_TEST_SETTINGS),
)
def test_pipeline_on_supported_tasks(
    model_name,
    accelerations: list[ModelAccs] | None,
    supported_tasks: list[ModelTasks],
    check_multioutput: bool,
    check_determinism: bool,
    check_i2v_t2v_divergence: bool,
    tiny_model_paths: dict[str, str],
    subtests,
):
    """Run a smoke test on all of the pipelines supported tasks using a set of enabled accelerations."""
    assert len(supported_tasks) > 0
    # We initialize the Omni object before running the tasks, then run each task as a pytest subtask.
    # This lets us init the model once, but display separate failures in pytest, and avoid halting the
    # checks on other tasks if one fails.
    #
    # This allows us to have some degree of test isolation without the cost of redundant initialization,
    # since starting the server can take 10+ seconds, even for tiny models.
    #
    # NOTE: Be sure to install pytest-subtests if you're running on pytest < 9
    settings = MODEL_TEST_SETTINGS[model_name]
    model_path = tiny_model_paths[model_name]
    model_kwargs = {}
    if settings.checkpoint_filename is not None:
        model_path = str(Path(model_path) / settings.checkpoint_filename)
        model_kwargs["model_class_name"] = model_name
    if settings.offline_init_timeout_s is not None:
        model_kwargs["init_timeout"] = settings.offline_init_timeout_s
    omni = build_omni_from_diff_accelerations(
        accelerations=accelerations,
        model=model_path,
        enforce_eager=True,
        **model_kwargs,
    )

    try:
        for task_type in supported_tasks:
            inputs = OfflineTaskInputs(
                omni=omni,
                sampling_params=get_sampling_params(settings, task_type, omni.num_stages),
                prompt_formatter=settings.prompt_formatter,
                check_i2v_t2v_divergence=check_i2v_t2v_divergence,
            )
            with subtests.test(msg=task_type.value):
                TASK_RUNNERS[task_type].offline(inputs)

            if check_determinism:
                with subtests.test(msg=f"determinism[{task_type}]"):
                    run_determinism(inputs, task_type)
            if check_multioutput:
                with subtests.test(msg=f"multi_output[{task_type}]"):
                    run_multi_output(inputs, task_type)
    finally:
        omni.close()
