# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MiniCPM-o 4.5 Ascend stage worker registered by its pipeline."""

from vllm_omni.platforms.npu.models.minicpmo_runner import MiniCPMONPUARModelRunner
from vllm_omni.platforms.npu.worker.npu_ar_worker import NPUARWorker


class MiniCPMONPUARWorker(NPUARWorker):
    model_runner_cls = MiniCPMONPUARModelRunner

    def compile_or_warm_up_model(self):
        result = super().compile_or_warm_up_model()
        config = self.vllm_config
        runner = self.model_runner
        if (
            (config.additional_config or {}).get("minicpmo_prefer_prefill_graph") is True
            and runner._scheduler_ngram
            and config.model_config.session_mode == "turn"
            and config.cache_config.enable_prefix_caching
            and config.cache_config.block_size == 128
            and config.parallel_config.world_size == 1
            and not config.model_config.enforce_eager
            and runner.lora_config is None
        ):
            from vllm_omni.platforms.npu.worker.prefill_graph import THINKER_PREFILL_LENGTHS
            from vllm_omni.worker.triton_attention_warmup import _run_lone_prefill

            for size in THINKER_PREFILL_LENGTHS:
                if size > runner.max_num_tokens or size >= runner.max_model_len:
                    break
                _run_lone_prefill(self, size)
                if size not in getattr(runner, "_exact_prefill_passed", ()):
                    break
            self.prefer_full_prefill = self._prefer_full_prefill
        return result

    def _prefer_full_prefill(self, size: int) -> bool:
        runner = self.model_runner
        block_size = self.vllm_config.cache_config.block_size
        passed = getattr(runner, "_exact_prefill_passed", ())
        return (
            block_size + 1 < size < 2 * block_size
            and size in passed
            and size - block_size not in passed
            and not getattr(runner, "_exact_prefill_disabled", False)
        )
