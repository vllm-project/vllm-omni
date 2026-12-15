# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from vllm.v1.worker.gpu.spec_decode.dspark.config import DSparkSpeculatorConfig


class Yue2DSparkConfig(DSparkSpeculatorConfig):
    """Keep native DSpark loading, KV management, and graph capture."""

    speculator_class = "vllm_omni.model_executor.models.yue2.dspark.Yue2DSparkSpeculator"
