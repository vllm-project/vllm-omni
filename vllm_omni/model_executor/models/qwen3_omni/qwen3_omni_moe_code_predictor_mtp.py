# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Qwen3-Omni Code Predictor -- thin wrapper over CodePredictorWrapper."""

from collections.abc import Sequence

import torch
from vllm.config import VllmConfig

from vllm_omni.model_executor.models.common.qwen3_code_predictor import (
    CodePredictorWrapper,
    CodePredictorWrapperConfig,
)
from vllm_omni.platforms import current_omni_platform


class Qwen3OmniMoeTalkerCodePredictor(CodePredictorWrapper):
    """Qwen3-Omni code predictor with optional per-frame capture on Ascend."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        cp_config = vllm_config.model_config.hf_config.code_predictor_config
        super().__init__(
            vllm_config=vllm_config,
            cp_config=cp_config,
            wrapper_config=CodePredictorWrapperConfig(
                use_cuda_graphs=current_omni_platform.is_npu(),
                use_parallel_embedding=True,
                use_projection=False,
                return_proj_buf=True,
                sampling_mode="stored",
            ),
            talker_hidden_size=cp_config.hidden_size,
            prefix=prefix,
        )

        extra = self._stage_connector_extra_config(vllm_config)
        self._npu_frame_runner = None
        if current_omni_platform.is_npu() and extra.get("code_predictor_npu_frame_graph") is True:
            from vllm_omni.platforms.npu.graph_tools import NPUExactGraphRunner

            limit = extra.get("code_predictor_npu_frame_graph_max_batch", 16)
            if type(limit) is not int or not 1 <= limit <= 64:
                raise ValueError("code_predictor_npu_frame_graph_max_batch must be an integer from 1 to 64")
            limit = min(limit, vllm_config.scheduler_config.max_num_seqs)
            self._npu_frame_batches = tuple(1 << i for i in range(limit.bit_length()))
            self._npu_fused_gumbel = extra.get("code_predictor_npu_fused_gumbel") is True
            self._npu_frame_runner = NPUExactGraphRunner(
                max_graphs=len(self._npu_frame_batches),
                component_name="Qwen3-Omni residual codebook frame",
                disable_config_hint="disable code_predictor_npu_frame_graph",
                use_shared_pool=False,
            )
            self._npu_frame_warmed = False

    @torch.inference_mode()
    def forward(
        self,
        layer0_code: torch.Tensor,
        layer0_embed: torch.Tensor,
        last_talker_hidden: torch.Tensor,
        do_sample: bool = True,
        temperature: float = 0.9,
        top_k: int = 50,
        top_p: float = 1.0,
        generator: torch.Generator | None = None,
        generators: Sequence[torch.Generator | None] | None = None,
        sample_uniforms: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        runner = self._npu_frame_runner
        batch = layer0_code.shape[0]
        bucket = 1 << (max(batch, 1) - 1).bit_length()
        if (
            runner is None
            or sample_uniforms is None
            or batch == 0
            or bucket > self._npu_frame_batches[-1]
            or torch.npu.is_current_stream_capturing()
        ):
            return super().forward(
                layer0_code,
                layer0_embed,
                last_talker_hidden,
                do_sample,
                temperature,
                top_k,
                top_p,
                generator,
                generators,
                sample_uniforms,
            )
        self._validate_sampling_inputs(batch, generators, sample_uniforms)
        self._setup_compile()

        def decode_frame(code, embed, hidden, uniforms):
            return super(Qwen3OmniMoeTalkerCodePredictor, self).forward(
                code,
                embed,
                hidden,
                sample_uniforms=uniforms,
                npu_fused_gumbel=self._npu_fused_gumbel,
            )

        def pad(tensor, rows, value):
            if tensor.shape[0] == rows:
                return tensor
            shape = (rows - tensor.shape[0], *tensor.shape[1:])
            return torch.cat((tensor, tensor.new_full(shape, value)), dim=0)

        inputs = (layer0_code, layer0_embed, last_talker_hidden, sample_uniforms)
        constants = (self._top_k, self._top_p, self._do_sample)
        if not self._npu_frame_warmed:
            for rows in self._npu_frame_batches:
                examples = tuple(
                    pad(tensor[:1], rows, fill) for tensor, fill in zip(inputs, (0, 0, 0, 0.5), strict=True)
                )
                runner.run("residual_frame", examples, constants, decode_frame)
            runner.freeze()
            self._npu_frame_warmed = True

        padded = tuple(pad(tensor, bucket, fill) for tensor, fill in zip(inputs, (0, 0, 0, 0.5), strict=True))
        codes, projections = runner.run("residual_frame", padded, constants, decode_frame)
        return codes[:batch], projections[:batch]
