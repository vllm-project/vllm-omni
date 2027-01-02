# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Qwen3-Omni residual-codebook graphs with K/V reused only within a frame."""

from typing import TYPE_CHECKING

import torch
from vllm.logger import init_logger

from vllm_omni.platforms.npu.graph_tools import CapturedDeviceGraph, NPUExactGraphRunner

if TYPE_CHECKING:
    from vllm_omni.model_executor.models.common.qwen3_code_predictor import CodePredictorWrapper

logger = init_logger(__name__)


class FrameKVGraphs:
    """One static graph per batch bucket, with fresh embeddings and noise on every replay."""

    def __init__(self, predictor: "CodePredictorWrapper") -> None:
        self.graphs: dict[int, CapturedDeviceGraph] = {}
        self.policy = predictor._top_k, predictor._top_p, predictor._do_sample
        runner = NPUExactGraphRunner(component_name="Omni frame KV", use_shared_pool=False)
        buf = predictor._proj_buf
        assert buf is not None
        device, dtype = buf.device, buf.dtype
        self.stream = torch.npu.current_stream(device)

        def compute(ids, emb, hidden, noise):
            return predictor.forward(ids, emb, hidden, sample_uniforms=noise)

        for n in sorted(predictor._bucket_sizes, reverse=True):
            if n > 16:
                continue
            inputs = (
                torch.zeros(n, 1, device=device, dtype=torch.long),
                torch.zeros(n, 1, predictor._cp_hidden, device=device, dtype=dtype),
                torch.zeros(n, 1, predictor._cp_hidden, device=device, dtype=dtype),
                torch.full(
                    (n, predictor._num_groups - 1, predictor.config.vocab_size), 0.5, device=device, dtype=torch.float32
                ),
            )
            compute(*inputs)
            self.graphs[n] = runner.capture(inputs, compute)
        logger.info("Omni frame KV: captured batch sizes %s", sorted(self.graphs))

    def replay(
        self,
        size: int,
        policy: tuple[int, float, bool],
        ids: torch.Tensor,
        emb: torch.Tensor,
        hidden: torch.Tensor,
        noise: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        entry = self.graphs.get(size)
        if (
            entry is None
            or policy != self.policy
            or noise is None
            or noise.dtype != torch.float32
            or torch.npu.is_current_stream_capturing()
            or self.stream != torch.npu.current_stream(ids.device)
        ):
            return None
        rows = ids.shape[0]
        for dst, value in zip(entry.static_inputs, (ids, emb, hidden, noise), strict=True):
            dst[:rows].copy_(value.reshape_as(dst[:rows]))
        entry.graph.replay()
        codes, proj = entry.static_outputs
        logger.info_once("Omni frame KV: replay active")
        return codes[:rows].clone(), proj[:rows].clone()
