# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import gc
import time

from vllm.logger import init_logger
from vllm.tracing import instrument
from vllm.utils.gc_utils import freeze_gc_heap, maybe_attach_gc_debug_callback
from vllm.v1.worker.gpu_worker import CompilationTimes
from vllm.v1.worker.xpu_worker import XPUWorker

from vllm_omni.platforms.xpu.worker.xpu_omni_model_runner import XPUOmniGenerationModelRunner
from vllm_omni.worker.base import OmniGPUWorkerBase
from vllm_omni.worker.mixins import OmniWorkerMixin

logger = init_logger(__name__)


class XPUGenerationWorker(OmniWorkerMixin, OmniGPUWorkerBase, XPUWorker):
    """XPU generation worker for the code2wav (non-AR waveform generation) stage in the Omni model."""

    model_runner_cls = XPUOmniGenerationModelRunner

    def _make_model_runner(self):
        logger.info("Using MR v2 XPUOmniGenerationModelRunner.")
        return self.model_runner_cls(self.vllm_config, self.device)

    @instrument(span_name="Compile/warmup")
    def compile_or_warm_up_model(self) -> CompilationTimes:
        """Same as GPUGenerationWorker: v2 generation stages have no KV cache or sampler."""
        start = time.perf_counter()
        self.model_runner.profile_run()
        self._capture_auxiliary_graphs()
        elapsed = time.perf_counter() - start
        # Unfreeze and run GC (also frees cyclic garbage objects since init_device),
        # then refreeze so that GC won't scan static objects (model weights, KV caches,
        # CUDA graphs) during inference.
        gc.unfreeze()
        freeze_gc_heap()
        maybe_attach_gc_debug_callback()
        return CompilationTimes(language_model=elapsed, encoder=0.0)
