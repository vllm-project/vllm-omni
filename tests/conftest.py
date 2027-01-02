# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""
Root pytest entrypoint for the vLLM-Omni test suite.

- `tests/conftest.py` stays thin: plugin registration only.
- Importable utilities live under `tests/helpers/`.
- Helper unit tests live under `tests/helpers/tests/`.
- Fixtures live under `tests/helpers/fixtures/` and are loaded via `pytest_plugins`.
"""

from __future__ import annotations

import os

# Bind upstream vllm.platforms before bootstrap_vllm_layer_custom_op_modules()
# imports vllm modules that cache current_platform / is_pin_memory_available().
# Keep this free of vllm_omni imports so vllm.utils.torch_utils is not pulled
# before rotary_embedding registers its custom ops.
if os.environ.get("VLLM_OMNI_PLATFORM", "").strip().lower() == "cpu":
    import vllm.platforms as _vllm_platforms
    from vllm.platforms.cpu import CpuPlatform as _CpuPlatform

    if _vllm_platforms.current_platform.is_unspecified():

        class _HostCpuPlatform(_CpuPlatform):
            @classmethod
            def check_and_update_config(cls, vllm_config):
                try:
                    super().check_and_update_config(vllm_config)
                except RuntimeError as exc:
                    if "triton-cpu" not in str(exc):
                        raise
                    if vllm_config.scheduler_config is not None:
                        vllm_config.scheduler_config.async_scheduling = False

        _vllm_platforms._current_platform = _HostCpuPlatform()

# Before ``pytest_plugins`` and before any other test path imports vLLM, pin op
# registration order (see :func:`tests.model_executor.helpers.bootstrap_vllm_layer_custom_op_modules`).
# Subdir ``conftest`` hooks can run after other tests are collected/imported, which is
# too late and can trigger duplicate ``vllm::flashinfer_rotary_embedding`` (etc.) errors.
from tests.model_executor.helpers import bootstrap_vllm_layer_custom_op_modules

bootstrap_vllm_layer_custom_op_modules()

pytest_plugins = (
    "tests.helpers.fixtures.config",
    "tests.helpers.fixtures.clean",
    "tests.helpers.fixtures.cpu_threads",
    "tests.helpers.fixtures.log",
    "tests.helpers.fixtures.media",
    "tests.helpers.fixtures.pytest_collection",
    "tests.helpers.fixtures.pytest_run_args",
    "tests.helpers.fixtures.runtime",
)


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    # Marker for Buildkite log folding before pytest summary lines.
    terminalreporter.write_line("--- Running Summary")
