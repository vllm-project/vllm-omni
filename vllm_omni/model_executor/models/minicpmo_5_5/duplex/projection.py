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
from vllm_omni.utils.device_copy import index_to_device
from vllm_omni.worker.omni_sampler import OmniSamplingOutput, StandardSample


def project_pair(
    hidden: torch.Tensor, weight: torch.Tensor, listen: int, thresholds: list[float]
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return device logits and their host copy, or retry the entire batch on the full head."""
    products = hidden.float().unsqueeze(1) * weight[listen : listen + 2].float()
    pair = products.sum(-1).to(hidden.dtype)
    magnitude = products.abs().sum(dim=(1, 2))
    scores = torch.cat((pair.float(), magnitude[:, None]), dim=1).cpu()
    for (a, b, scale), threshold in zip(scores.tolist(), thresholds, strict=True):
        margin = math.log(threshold / (1 - threshold))
        rounding = max(1.0, abs(a) + abs(b)) * torch.finfo(torch.bfloat16).eps
        accumulation = 2 * hidden.shape[1] * torch.finfo(torch.float32).eps * scale
        if not math.isfinite(b - a) or abs(b - a - margin) <= rounding + accumulation + 1e-4:
            return None
    return pair, scores[:, :2]


def supports_projection(model) -> bool:
    """Check the loaded head, logits processor and token layout before selecting the sampler."""
    head = model.lm_head
    processor = model.thinker.language_model.logits_processor
    listen = model.unit_sampler.listen
    return (
        head.tp_size == 1
        and isinstance(head.quant_method, (UnquantizedEmbeddingMethod, UnquantizedLinearMethod))
        and head.weight.dtype == torch.bfloat16
        and getattr(head, "bias", None) is None
        and processor.head_dtype in (None, torch.bfloat16)
        and processor.scale == 1
        and processor.soft_cap is None
        and not processor.logits_as_input
        and 0 <= listen < processor.org_vocab_size - 1
        and model.unit_sampler.speak == listen + 1
    )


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
        if not supports_projection(model):
            return None
        infos, rows = self._sampling_rows(batch)
        if len(rows) != batch.num_reqs or len({row.session_id for row in rows}) != len(rows):
            return None
        decisions = []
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
                or sp.logprobs is not None
                or sp.prompt_logprobs is not None
            ):
                return None
            if model.unit_sampler.fixed_token(state, row.payload or {}) is not None:
                continue
            if state.options.ls_decision_mode != "binary" or not 0.001 <= state.options.ls_speak_threshold <= 0.999:
                return None
            decisions.append(i)
            thresholds.append(state.options.ls_speak_threshold)

        host_scores = {}
        if decisions:
            indices = batch.logits_indices
            positions = None
            if len(decisions) != len(rows):
                positions = index_to_device(decisions, indices.device)
                indices = indices.index_select(0, positions)
            result = project_pair(hidden_states[indices], model.lm_head.weight, model.unit_sampler.listen, thresholds)
            if result is None:
                return None
            pair, scores = result
            host_scores = dict(zip(decisions, scores.unbind(), strict=True))
            if positions is not None:
                pair = pair.new_zeros((len(rows), 2)).index_copy_(0, positions.to(pair.device), pair)
        else:
            pair = hidden_states.new_zeros((len(rows), 2))
        metadata = self._metadata(batch, rows, infos, pair.device)
        metadata.listen_speak_scores = host_scores
        model.prepare_duplex_sampling(pair, metadata, rows)
        output = model.sample(pair, metadata)
        if output is None:
            return None
        self._defer_history(rows, output.sampled_token_ids)
        return self._duplex_output(batch, output)
