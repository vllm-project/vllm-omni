# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ascend generation runner with the shared V2 chunk lifecycle."""

from typing import Any

from vllm_omni.platforms.npu.worker.npu_omni_model_runner import (
    NPUModelRunner,  # the 310P V2 runner on that SoC, the 910B one otherwise
    NPUOmniV2RunnerMixin,
    _apply_310p_model_patches,
)
from vllm_omni.worker_v2.omni_generation_model_runner import OmniGenerationModelRunner


class NPUGenerationModelRunnerV2(NPUOmniV2RunnerMixin, OmniGenerationModelRunner, NPUModelRunner):
    """Run Code2Wav with Ascend batches and synchronous, owning host outputs.

    Generation does not build attention metadata or sample tokens. The shared
    runner keeps exact codec shapes and recycles each completed chunk's slot;
    its non-CUDA output path finishes the host copy before publishing audio.
    """

    def load_model(self, *args: Any, **kwargs: Any) -> None:
        _apply_310p_model_patches(self.model_config)
        OmniGenerationModelRunner.load_model(self, *args, **kwargs)
