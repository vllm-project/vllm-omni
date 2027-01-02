# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Capture token-bucketed LM graphs and request-bucketed Flow graphs at startup."""

import torch

from vllm_omni.worker.gpu_ar_worker import GPUARWorker


class GroovaMusicWorker(GPUARWorker):
    @torch.inference_mode()
    def compile_or_warm_up_model(self):
        result = super().compile_or_warm_up_model()
        runner = self.model_runner
        model = runner.get_model()
        maximum = self.vllm_config.scheduler_config.max_num_seqs
        try:
            for phase in ("abc", "audio"):
                model.capture_phase = phase
                for size in range(1, maximum + 1):
                    runner._dummy_run(size, uniform_decode=True)
                for tokens in model.prefill_buckets:
                    runner._dummy_run(tokens)
        finally:
            model.capture_phase = None
        for size in range(1, maximum + 1):
            model.capture_flow(size)
        model.decoder.capture(model.config.feat_dim, (300, 350))
        return result
