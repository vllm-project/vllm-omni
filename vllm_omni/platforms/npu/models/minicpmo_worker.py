# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MiniCPM-o 4.5 Ascend stage worker registered by its pipeline."""

from vllm_omni.platforms.npu.models.minicpmo_runner import MiniCPMONPUARModelRunner
from vllm_omni.platforms.npu.worker.npu_ar_worker import NPUARWorker


class MiniCPMONPUARWorker(NPUARWorker):
    model_runner_cls = MiniCPMONPUARModelRunner
