# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""VibeVoice's eager audio feedback loop on Model Runner V2."""

from vllm_omni.worker_v2.model_states.omni_model_state import OmniModelState
from vllm_omni.worker_v2.omni_sampler import OmniSampler, OmniSamplingOutput


class VibeVoiceModelState(OmniModelState):
    def run_preprocess(self, input_batch, model_inputs, req_states=None, mtp_batch_descriptor_dispatcher=None):
        self.model.inference.begin_step()
        super().run_preprocess(input_batch, model_inputs, req_states, mtp_batch_descriptor_dispatcher)

    def on_request_preempted(self, req_id, req_index):
        raise RuntimeError(f"VibeVoice cannot recompute preempted request {req_id!r}.")

    def remove_request(self, req_index_or_id):
        index = self._resolve_req_index(req_index_or_id)
        if index is not None and (req_id := self.intermediate_buffer.buffers[index].get("req_id")) is not None:
            self.model.inference.release({req_id})
        super().remove_request(req_index_or_id)

    def on_requests_finished(self, req_ids):
        self.model.inference.release(req_ids)
        super().on_requests_finished(req_ids)

    def custom_sampler(self, sampler):
        return VibeVoiceSampler(sampler, self.model.inference), None


class VibeVoiceSampler(OmniSampler):
    def __init__(self, base_sampler, inference):
        super().__init__(base_sampler)
        self.inference = inference

    def sample_step(self, hidden_states, input_batch, req_states, grammar_output, standard_sample):
        # Upstream preprocess skips synthetic kernel warmup requests; no audio state was acquired.
        if not self.inference.has_rows:
            return super().sample_step(hidden_states, input_batch, req_states, grammar_output, standard_sample)
        if grammar_output is not None or input_batch.num_draft_tokens:
            raise ValueError("VibeVoice does not support grammar or speculative sampling.")
        output, counts, rejected = standard_sample(hidden_states, input_batch, grammar_output)
        # The sync-only CFG/codec state machine needs the accepted token for each live row.
        # Filter discarded prefill samples on device, then transfer the entire batch once.
        n = input_batch.num_reqs
        tokens = output.sampled_token_ids[:n, 0].masked_fill(counts[:n] == 0, -1).to("cpu").numpy()
        self.inference.record_sampled([[int(token)] if token >= 0 else [] for token in tokens])
        payload = self.inference.finish_step(input_batch.req_ids)
        return OmniSamplingOutput(
            output,
            counts,
            rejected,
            multimodal_outputs=payload,
            include_hidden_states=False,
            owns_multimodal_outputs=True,
        )
