# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The AR-Diffusion Engine (AR-Diffusion)."""

from __future__ import annotations

from vllm_omni.diffusion.diffusion_engine import DiffusionEngine

#: Import path of the runner the AR-Diffusion engine routes its workers to.
AR_DIFFUSION_MODEL_RUNNER_CLS = "vllm_omni.experimental.ar_diffusion.runner.ARDiffusionModelRunner"


class ARDiffusionEngine(DiffusionEngine):
    """AR-Diffusion engine with engine-level KV cache management.

    :meth:`DiffusionEngine.make_engine` selects this engine for
    ``OmniDiffusionConfig.engine_backend = "ar_diffusion"``. The Scheduler
    reserves block IDs from one native KVCacheManager before dispatch.
    Workers hold device tensors, session state and model-facing attention views.
    """

    #: Workers of this engine build the AR-Diffusion runner (unless the config
    #: sets an explicit ``diffusion_model_runner_cls`` override). Declared on
    #: the class so routing needs no od_config mutation at engine init.
    default_diffusion_model_runner_cls = AR_DIFFUSION_MODEL_RUNNER_CLS
