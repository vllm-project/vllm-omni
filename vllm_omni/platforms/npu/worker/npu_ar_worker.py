# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import os

from vllm.config import CUDAGraphMode, VllmConfig
from vllm.logger import init_logger
from vllm.v1.worker.workspace import init_workspace_manager
from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type

from vllm_omni.platforms.npu.ascend_warmup_patch import apply_ascend_warmup_patch
from vllm_omni.platforms.npu.minicpmo_shared_kv import install_minicpmo_shared_kv
from vllm_omni.platforms.npu.worker.base import OmniNPUWorkerBase
from vllm_omni.platforms.npu.worker.npu_omni_model_runner import NPUOmniARModelRunner
from vllm_omni.worker.mixins import OmniWorkerMixin

logger = init_logger(__name__)

# Install at import time: this module is imported while the stage worker is
# built, which is earlier than the ascend Triton kernel warmup (that runs
# after load_model in the same process). The guard resolves the SoC per call,
# so installing this early is safe -- the probe only has to be right when a
# warmup actually runs.
apply_ascend_warmup_patch()


def _configure_thinker_hccl(config: VllmConfig) -> None:
    # Each captured Thinker graph contains many AllReduces. AIV avoids
    # the high host replay latency seen with multi-stream capture on A3.
    model = config.model_config
    if (
        "HCCL_OP_EXPANSION_MODE" not in os.environ
        and model.model_stage == "thinker"
        and "Qwen3OmniMoeForConditionalGeneration" in model.architectures
        and config.parallel_config.tensor_parallel_size == 2
        and not model.enforce_eager
        and config.compilation_config.cudagraph_mode == CUDAGraphMode.PIECEWISE
        and get_ascend_device_type() == AscendDeviceType.A3
    ):
        os.environ["HCCL_OP_EXPANSION_MODE"] = "AIV"
        logger.info("Using HCCL AIV for Qwen3-Omni Thinker TP2 piecewise graphs on A3.")


class NPUARWorker(OmniWorkerMixin, OmniNPUWorkerBase):
    """NPU AR worker for thinker/talker stages in Omni model."""

    model_runner_cls = NPUOmniARModelRunner

    def init_device(self):
        # _init_device initializes the distributed process groups.
        _configure_thinker_hccl(self.vllm_config)
        self.device = self._init_device()
        install_minicpmo_shared_kv(self.vllm_config)
        num_ubatches = 1
        init_workspace_manager(self.device, num_ubatches)

        logger.info("Using MR v2 NPUOmniARModelRunner.")
        self.model_runner = self.model_runner_cls(self.vllm_config, self.device)
