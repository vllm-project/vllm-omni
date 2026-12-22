# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""
Analogous to test_common_offline, but for server tests. Validates the full
online serving stack (CLI arg parsing, subprocess, API routing, response
encoding) using tiny models.
"""

import json
from pathlib import Path

import pytest
from xdist import is_xdist_worker

from tests.helpers.runtime import OmniServer, OnlineOmniClient
from tests.model_tests.case_filtering import get_parametrized_options
from tests.model_tests.config_types import (
    ModelAccs,
    ModelTasks,
    ModelTestOpts,
)
from tests.model_tests.model_builders.utils import build_server_args_from_diff_accelerations
from tests.model_tests.model_settings import MODEL_TEST_SETTINGS
from tests.model_tests.task_runners import (
    TASK_RUNNERS,
    run_online_determinism,
    run_online_multi_output,
)

# NOTE: Hardware and model type marks are added dynamically based on test requirements and model type
pytestmark = [pytest.mark.xdist, pytest.mark.usefixtures("diffusion_master_port")]


@pytest.fixture(autouse=True)
def _disable_global_gpu_cleanup_for_parallel_workers(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Do not wait on total GPU usage while sibling xdist workers are active.

    ``cleanup_test_environment`` observes the whole device, not allocations
    owned by the current worker.  Waiting for the device to fall below its
    global threshold therefore turns server teardown into a cross-worker
    barrier when online tests run with xdist.  ``OmniServer`` still tears down
    its own subprocess tree; retain the broader cleanup for non-xdist runs.
    """
    if is_xdist_worker(request):
        monkeypatch.setattr("tests.helpers.runtime.cleanup_test_environment", lambda: None)


def get_server_args(
    model_name: str,
    settings: ModelTestOpts,
    supported_tasks: list[ModelTasks],
    accelerations: list[ModelAccs] | None,
) -> list[str]:
    server_args = build_server_args_from_diff_accelerations(accelerations)
    # Global --enforce-eager is ambiguous when multiple stages own it.
    presets = settings.sampling_params or {}
    stage_counts = {len(presets[task]) if task in presets else 1 for task in supported_tasks}
    assert len(stage_counts) == 1 and 0 not in stage_counts, (
        f"Inconsistent stage counts for {model_name}: {stage_counts}"
    )
    num_stages = stage_counts.pop()
    if num_stages > 1:
        overrides = {i: {"enforce_eager": True} for i in range(num_stages)}
        server_args.extend(["--stage-overrides", json.dumps(overrides)])
    else:
        server_args.append("--enforce-eager")
    if settings.checkpoint_filename is not None:
        server_args.extend(["--model-class-name", model_name])
    return server_args


@pytest.mark.parametrize(
    "model_name,accelerations,supported_tasks,check_multioutput,check_determinism",
    get_parametrized_options(MODEL_TEST_SETTINGS, online=True),
)
def test_online_on_supported_tasks(
    model_name: str,
    accelerations: list[ModelAccs] | None,
    supported_tasks: list[ModelTasks],
    check_multioutput: bool,
    check_determinism: bool,
    tiny_model_paths: dict[str, str],
    run_level: str,
    subtests,
):
    """Smoke test: start a tiny model server and run each supported task via the API."""
    settings = MODEL_TEST_SETTINGS[model_name]
    model_path = tiny_model_paths[model_name]
    if settings.checkpoint_filename is not None:
        model_path = str(Path(model_path) / settings.checkpoint_filename)

    server_args = get_server_args(model_name, settings, supported_tasks, accelerations)

    with OmniServer(model_path, server_args) as server:
        # TODO: We may want to revisit run_level validation here,
        # because checks for things like image size etc should not
        # depend on whether or not the weights are real or random
        client = OnlineOmniClient(
            host=server.host,
            port=server.port,
            api_key="EMPTY",
            run_level=run_level,
            log_stats=server.log_stats,
        )
        for task_type in supported_tasks:
            with subtests.test(msg=task_type.value):
                TASK_RUNNERS[task_type].online(server, client, model_name)

        # NOTE: For now, we only check determinism + multi output for the base case,
        # since checking it on every extra acceleration configuration is redundant
        # (see case_filtering).
        if check_determinism:
            for task_type in supported_tasks:
                with subtests.test(msg=f"determinism[{task_type}]"):
                    run_online_determinism(server, client, task_type, settings.model_type_marker)
        if check_multioutput:
            for task_type in supported_tasks:
                with subtests.test(msg=f"multi_output[{task_type}]"):
                    run_online_multi_output(server, client, task_type)
