# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Optional BF16 output projection for MiniCPM-o binary turn decisions."""

import math

import torch
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod
from vllm.v1.core.sched.output import GrammarOutput
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.states import RequestState

from vllm_omni.model_executor.models.minicpmo_4_5.duplex.sampling import MiniCPMO45DuplexSampler
from vllm_omni.worker.omni_sampler import OmniSamplingOutput, StandardSample


def project_pair(
    hidden: torch.Tensor, weight: torch.Tensor, listen: int, thresholds: list[float]
) -> torch.Tensor | None:
    """Accumulate in FP32 and guard both BF16 rounding and cancellation in the dot products."""
    products = hidden.float().unsqueeze(1) * weight[listen : listen + 2].float()
    pair = products.sum(-1).to(hidden.dtype)
    magnitude = products.abs().sum(dim=(1, 2))
    scores = torch.cat((pair.float(), magnitude[:, None]), dim=1)
    for (a, b, scale), threshold in zip(scores.tolist(), thresholds, strict=True):
        margin = math.log(threshold / (1 - threshold))
        rounding = max(1.0, abs(a) + abs(b)) * torch.finfo(torch.bfloat16).eps
        accumulation = 2 * hidden.shape[1] * torch.finfo(torch.float32).eps * scale
        if not math.isfinite(b - a) or abs(b - a - margin) <= rounding + accumulation + 1e-4:
            return None
    return pair


class ListenSpeakSampler(MiniCPMO45DuplexSampler):
    """Use the regular policy, history and output accounting for a compact pair."""

    def sample_step(
        self,
        hidden_states: torch.Tensor,
        input_batch: InputBatch,
        req_states: RequestState,
        grammar_output: GrammarOutput | None,
        standard_sample: StandardSample,
    ) -> OmniSamplingOutput:
        if grammar_output is None and not input_batch.num_draft_tokens and input_batch.num_reqs:
            result = self.try_sample_hidden(hidden_states, input_batch)
            if result is not None:
                output = OmniSamplingOutput(result, result.num_sampled, result.num_rejected)
                return self._finish_step(input_batch, output)
        return super().sample_step(hidden_states, input_batch, req_states, grammar_output, standard_sample)

    def try_sample_hidden(self, hidden_states: torch.Tensor, batch: InputBatch) -> SamplerOutput | None:
        if not batch.has_prefill or hidden_states.dtype != torch.bfloat16:
            return None
        if len(batch.logits_indices) != batch.num_reqs or not batch.is_prefilling_np.all():
            return None
        model = self.model
        head = model.lm_head
        processor = model.thinker.language_model.logits_processor
        listen = model.unit_sampler.listen
        if (
            head.tp_size != 1
            or not isinstance(head.quant_method, (UnquantizedEmbeddingMethod, UnquantizedLinearMethod))
            or head.weight.dtype != hidden_states.dtype
            or getattr(head, "bias", None) is not None
            or processor.head_dtype not in (None, hidden_states.dtype)
            or processor.scale != 1
            or processor.soft_cap is not None
            or processor.logits_as_input
            or not 0 <= listen < processor.org_vocab_size - 1
            or model.unit_sampler.speak != listen + 1
        ):
            return None
        infos, rows = self._sampling_rows(batch)
        if len(rows) != batch.num_reqs or len({row.session_id for row in rows}) != len(rows):
            return None
        thresholds = []
        for i, row in enumerate(rows):
            slot = int(batch.idx_mapping_np[i])
            end = int(batch.num_computed_tokens_np[i]) + int(batch.num_scheduled_tokens[i])
            prefilled = int(batch.num_computed_prefill_tokens_np[i]) + int(batch.num_scheduled_tokens[i])
            if end != int(self.req_states.prompt_len.np[slot]) or prefilled < int(batch.prefill_len_np[i]):
                return None
            sp = infos[row.request_id]["sampling_params"]
            state = model._minicpmo45_duplex_data_plane_helper.sessions.get(row.session_id)
            if (
                state is None
                or state.tools_enabled
                or row.action_capture is not None
                or model.unit_sampler.fixed_token(state, row.payload or {}) is not None
                or sp.logprobs is not None
                or sp.prompt_logprobs is not None
                or state.options.ls_decision_mode != "binary"
                or not 0.001 <= state.options.ls_speak_threshold <= 0.999
            ):
                return None
            thresholds.append(state.options.ls_speak_threshold)
        pair = project_pair(hidden_states[batch.logits_indices], head.weight, listen, thresholds)
        if pair is None:
            return None
        metadata = self._metadata(batch, rows, infos, pair.device)
        metadata.listen_speak_only = True
        model.prepare_duplex_sampling(pair, metadata, rows)
        output = model.sample(pair, metadata)
        if output is None:
            return None
        self._defer_history(rows, output.sampled_token_ids)
        return self._duplex_output(batch, output)
