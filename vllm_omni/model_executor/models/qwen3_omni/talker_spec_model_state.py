# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MRv2 ModelState and OmniSampler for Qwen3-Omni Talker speculative decoding."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from vllm.config import VllmConfig
from vllm.v1.core.sched.output import GrammarOutput, NewRequestData
from vllm.v1.worker.gpu.input_batch import InputBatch, get_num_sampled_and_rejected
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.sample.sampler import Sampler
from vllm.v1.worker.gpu.states import RequestState

from vllm_omni.model_executor.models.qwen3_omni.talker_spec_adapter import (
    Qwen3OmniTalkerSpecAdapter,
    TalkerFrameProposer,
    validate_talker_spec_stage_config,
)
from vllm_omni.worker.model_states.omni_model_state import OmniModelState
from vllm_omni.worker.omni_sampler import OmniSampler, OmniSamplingOutput, StandardSample
from vllm_omni.worker.warmup import is_warmup_request

if TYPE_CHECKING:
    from vllm_omni.model_executor.models.qwen3_omni.talker_spec_decode import (
        Qwen3OmniTalkerSpeculator,
    )


class Qwen3OmniTalkerSpecModelState(OmniModelState):
    """ModelState subclass routing Qwen3-Omni Talker speculation through the Talker adapter."""

    talker_speculator: Qwen3OmniTalkerSpeculator | None = None

    def __init__(
        self,
        vllm_config: VllmConfig,
        model: nn.Module,
        encoder_cache: EncoderCache | None,
        device: torch.device,
        *,
        proposer: TalkerFrameProposer | None = None,
    ) -> None:
        validate_talker_spec_stage_config(vllm_config)
        super().__init__(vllm_config, model, encoder_cache, device)
        self._has_mtp = False
        model.eager_frames_active = False

        spec_cfg = vllm_config.speculative_config
        min_ngram = int(getattr(spec_cfg, "prompt_lookup_min", None) or 1)
        max_ngram = int(getattr(spec_cfg, "prompt_lookup_max", None) or 3)
        if max_ngram < min_ngram:
            max_ngram = min_ngram
        self.adapter = Qwen3OmniTalkerSpecAdapter(
            model,
            device=device,
            max_model_len=int(vllm_config.model_config.max_model_len),
            proposer=proposer,
            min_ngram=min_ngram,
            max_ngram=max_ngram,
        )

    def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
        self.adapter.register_request(req_index, new_req_data)
        super().add_request(req_index, new_req_data)

    def remove_request(self, req_index_or_id: int | str) -> None:
        req_index = self._resolve_req_index(req_index_or_id)
        if req_index is not None:
            buf = self.intermediate_buffer.buffers[req_index]
            req_id = buf.get("req_id")
            self.adapter.remove_request(req_index, str(req_id) if isinstance(req_id, str) else None)
        elif isinstance(req_index_or_id, str):
            existing = self.adapter.requests.get(req_index_or_id)
            if existing is not None:
                self.adapter.remove_request(existing.slot, req_index_or_id)
        super().remove_request(req_index_or_id)

    def run_preprocess(
        self,
        input_batch: InputBatch,
        model_inputs: dict[str, object],
        req_states: RequestState | None = None,
        mtp_batch_descriptor_dispatcher: Callable[[int], object] | None = None,
    ) -> None:
        _ = mtp_batch_descriptor_dispatcher
        self._preprocess_error = None
        input_ids = model_inputs.get("input_ids")
        if not isinstance(input_ids, torch.Tensor):
            input_ids = input_batch.input_ids

        embeds = model_inputs.get("inputs_embeds")
        if not isinstance(embeds, torch.Tensor):
            embeds = self.model.embed_input_ids(input_ids[: input_batch.num_tokens].clamp(min=0))
            model_inputs["inputs_embeds"] = embeds
        elif self._static_inputs_embeds is not None and embeds.data_ptr() == self._static_inputs_embeds.data_ptr():
            num_active = int(input_batch.num_tokens)
            embeds[:num_active].copy_(self.model.embed_input_ids(input_ids[:num_active].clamp(min=0)))

        req_indices = [int(input_batch.idx_mapping_np[i]) for i in range(input_batch.num_reqs)]
        self._stage_batched_preprocess_inputs(req_indices, embeds.device)
        self.adapter.prepare_step_inputs(
            input_batch,
            input_ids,
            embeds,
            self.intermediate_buffer.buffers,
            req_states=req_states,
        )

    def run_postprocess(
        self,
        hidden_states: torch.Tensor,
        input_batch: InputBatch,
        multimodal_outputs: object | None = None,
    ) -> None:
        _ = (hidden_states, input_batch, multimodal_outputs)
        return

    def capture_mtp_graphs(
        self,
        dispatch_batch_descriptor: Callable[[int], object],
        *,
        restore_capturing: bool = False,
    ) -> None:
        _ = (dispatch_batch_descriptor, restore_capturing)
        return

    def post_sample(
        self,
        input_batch: InputBatch,
        text_hidden: torch.Tensor,
        sampled_token_ids: torch.Tensor,
        multimodal_outputs: dict[str, object] | None,
        mtp_batch_descriptor_dispatcher: Callable[[int], object] | None = None,
    ) -> None:
        _ = (input_batch, text_hidden, sampled_token_ids, multimodal_outputs, mtp_batch_descriptor_dispatcher)
        return

    def postprocess_model_output(
        self,
        model_output: object,
        input_batch: InputBatch,
        req_states: RequestState,
    ) -> tuple[torch.Tensor, dict[str, object]]:
        _ = (input_batch, req_states)
        if isinstance(model_output, torch.Tensor):
            return model_output, {}
        return super().postprocess_model_output(model_output, input_batch, req_states)

    def custom_sampler(self, sampler: Sampler) -> tuple[OmniSampler, None]:
        return Qwen3OmniTalkerSpecSampler(sampler, self), None


class Qwen3OmniTalkerSpecSampler(OmniSampler):
    """Greedy full-frame verifier registered through ``ModelState.custom_sampler``."""

    def __init__(self, base_sampler: Sampler, state: Qwen3OmniTalkerSpecModelState) -> None:
        super().__init__(base_sampler)
        self.state = state

    def sample_step(
        self,
        hidden_states: torch.Tensor,
        input_batch: InputBatch,
        req_states: RequestState,
        grammar_output: GrammarOutput | None,
        standard_sample: StandardSample,
    ) -> OmniSamplingOutput:
        if all(is_warmup_request(req_id) for req_id in input_batch.req_ids):
            return super().sample_step(hidden_states, input_batch, req_states, grammar_output, standard_sample)
        if grammar_output is not None:
            raise ValueError("Qwen3-Omni Talker speculative decoding does not support grammar sampling")

        adapter = self.state.adapter
        verify_result = adapter.verify_step(hidden_states, input_batch)
        if hidden_states.is_cuda:
            count, rejected = get_num_sampled_and_rejected(
                verify_result.num_sampled,
                input_batch.seq_lens,
                input_batch.cu_num_logits,
                input_batch.idx_mapping,
                req_states.prefill_len.gpu,
            )
        else:
            prefill_lens = req_states.prefill_len.gpu.index_select(0, input_batch.idx_mapping.long())
            unfinished = input_batch.seq_lens < prefill_lens
            logit_counts = (input_batch.cu_num_logits[1:] - input_batch.cu_num_logits[:-1]).to(
                verify_result.num_sampled.dtype
            )
            count = torch.where(unfinished, torch.zeros_like(verify_result.num_sampled), verify_result.num_sampled)
            rejected = torch.where(unfinished, torch.zeros_like(logit_counts), logit_counts - count)
        verify_result.num_sampled = count
        verify_result.num_rejected = rejected
        payload = adapter.commit_and_rollback(
            verify_result,
            input_batch,
            self.state.intermediate_buffer.buffers,
        )
        output_kwargs: dict[str, object] = {
            "sampled_token_ids": verify_result.sampled_token_ids,
            "logprobs_tensors": None,
            "num_nans": None,
            "num_sampled": count,
            "num_rejected": rejected,
        }
        if "sampling_mask_tensors" in getattr(SamplerOutput, "__dataclass_fields__", {}):
            output_kwargs["sampling_mask_tensors"] = None
        sampler_output = SamplerOutput(**output_kwargs)
        return OmniSamplingOutput(
            sampler_output=sampler_output,
            num_sampled=count,
            num_rejected=rejected,
            multimodal_outputs=payload,
            include_hidden_states=False,
            owns_multimodal_outputs=True,
            finalize_multimodal=adapter.finalize_codec_snapshot,
        )
