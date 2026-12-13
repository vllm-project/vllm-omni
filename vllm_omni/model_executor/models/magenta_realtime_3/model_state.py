# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MRv2 frame accounting and one batched D2H copy per step."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
from vllm.v1.worker.gpu.sample.output import SamplerOutput

from vllm_omni.worker_v2.model_states.omni_model_state import OmniModelState
from vllm_omni.worker_v2.omni_sampler import OmniSampler, OmniSamplingOutput
from vllm_omni.worker_v2.warmup import is_warmup_request

from .constants import SAMPLE_RATE

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import GrammarOutput
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.gpu.sample.sampler import Sampler
    from vllm.v1.worker.gpu.states import RequestState

    from vllm_omni.worker_v2.omni_sampler import StandardSample

    from .mrt3 import MagentaRT3ForConditionalGeneration


@dataclass
class FrameOutput:
    audio: torch.Tensor
    rows: list[int]
    count: int

    def to_cpu(self, copy_stream: object, copy_tensor: Callable[[torch.Tensor], torch.Tensor]) -> FrameOutput:
        return FrameOutput(copy_tensor(self.audio), self.rows, self.count)

    def get_output(self) -> list[dict[str, torch.Tensor] | None]:
        result: list[dict[str, torch.Tensor] | None] = [None] * self.count
        rate = torch.tensor(SAMPLE_RATE, device="cpu")
        for row, frame in zip(self.rows, self.audio, strict=True):
            result[row] = {"model_outputs": frame, "sr": rate}
        return result


class MagentaRT3ModelState(OmniModelState):
    """Keep request-owned history on preemption; the runner calls the model on terminal finish."""

    def custom_sampler(self, sampler: Sampler) -> tuple[FrameSampler, None]:
        return FrameSampler(sampler, self.model), None

    def prepare_streaming_audio_output(
        self, input_batch: InputBatch, req_states: RequestState, outputs: dict[str, object]
    ) -> FrameOutput | None:
        if self.model.audio is None:
            return None
        return FrameOutput(self.model.audio, self.model.audio_rows, input_batch.num_reqs)


class FrameSampler(OmniSampler):
    def __init__(self, sampler: Sampler, model: MagentaRT3ForConditionalGeneration) -> None:
        super().__init__(sampler)
        self.model = model

    def sample_step(
        self,
        hidden_states: torch.Tensor,
        input_batch: InputBatch,
        req_states: RequestState,
        grammar_output: GrammarOutput | None,
        standard_sample: StandardSample,
    ) -> OmniSamplingOutput:
        # vLLM probes the structured-output kernels with synthetic requests
        # during startup. Only these rows use the standard logits sampler.
        if grammar_output is not None and input_batch.req_ids and all(map(is_warmup_request, input_batch.req_ids)):
            return super().sample_step(hidden_states, input_batch, req_states, grammar_output, standard_sample)
        if grammar_output is not None or input_batch.num_draft_tokens:
            raise ValueError("MRT3 only supports one unstructured frame per append")
        batch = input_batch
        kept, rejected = get_num_sampled_and_rejected(
            batch.seq_lens.new_ones(batch.num_reqs),
            batch.seq_lens,
            batch.cu_num_logits,
            batch.idx_mapping,
            req_states.prefill_len.gpu,
        )
        # Model state already contains all 12 codes. The scheduler needs only
        # one in-vocab marker. Borrow graph PCM until the runner's D2H fence.
        token = kept.new_zeros((batch.num_reqs, 1), dtype=torch.int32)
        return OmniSamplingOutput(
            SamplerOutput(token, None, None, kept, rejected),
            kept,
            rejected,
            multimodal_outputs={"model_outputs": self.model.audio} if self.model.audio is not None else {},
            include_hidden_states=False,
            owns_multimodal_outputs=False,
        )
