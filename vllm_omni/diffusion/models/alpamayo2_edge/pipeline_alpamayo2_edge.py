# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Alpamayo 2 Edge expert stage: flow-matching trajectory sampling over the reasoning KV.

Same handoff and sampling as Alpamayo 2 Super; the checkpoint's expert is a
Cosmos3-Edge text decoder with a course-heading action space, both built from
its config.
"""

from __future__ import annotations

from typing import ClassVar

from transformers import PretrainedConfig

from vllm_omni.diffusion.models.alpamayo2_super.pipeline_alpamayo2_super import Alpamayo2SuperPipeline
from vllm_omni.model_executor.models.alpamayo2_edge import Alpamayo2EdgeConfig


class Alpamayo2EdgePipeline(Alpamayo2SuperPipeline):
    """Flow-matching trajectory expert of Alpamayo 2 Edge.

    Each request carries the ego history in
    ``sampling_params.extra_args["robot_obs"]`` (``ego_history_xyz`` ``(20, 3)``,
    ``ego_history_rot`` ``(20, 3, 3)``).
    """

    config_class: ClassVar[type[PretrainedConfig]] = Alpamayo2EdgeConfig
