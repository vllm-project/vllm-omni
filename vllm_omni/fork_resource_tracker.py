# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Fork-only multiprocessing resource-tracker setup."""

from multiprocessing.context import BaseContext


def ensure_fork_resource_tracker(context: BaseContext) -> None:
    """Start one resource tracker before direct-fork workers are created."""
    if context.get_start_method() != "fork":
        return
    from multiprocessing import resource_tracker

    resource_tracker.ensure_running()
