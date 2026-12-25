# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Compatibility imports for the robot policy service."""

from vllm_omni.entrypoints.robot.serving import (
    PolicyPromptBuilder as OpenPIPromptBuilder,
)
from vllm_omni.entrypoints.robot.serving import (
    PolicyServerConfig,
)
from vllm_omni.entrypoints.robot.serving import (
    RobotPolicyServing as ServingRealtimeRobotOpenPI,
)

__all__ = ["OpenPIPromptBuilder", "PolicyServerConfig", "ServingRealtimeRobotOpenPI"]
