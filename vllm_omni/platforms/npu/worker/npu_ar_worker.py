# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from vllm.logger import init_logger
from vllm.v1.worker.workspace import init_workspace_manager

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


class NPUARWorker(OmniWorkerMixin, OmniNPUWorkerBase):
    """NPU AR worker for thinker/talker stages in Omni model."""

    model_runner_cls = NPUOmniARModelRunner

    def get_stage_post_warmup_memory_stats(self) -> None:
        return OmniNPUWorkerBase.get_stage_post_warmup_memory_stats(self)

    def init_device(self):
        self.device = self._init_device()
        install_minicpmo_shared_kv(self.vllm_config)
        num_ubatches = 1
        init_workspace_manager(self.device, num_ubatches)

        logger.info("Using MR v2 NPUOmniARModelRunner.")
        self.model_runner = self.model_runner_cls(self.vllm_config, self.device)
