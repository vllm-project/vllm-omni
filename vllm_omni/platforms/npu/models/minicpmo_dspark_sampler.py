# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import torch
from vllm.v1.worker.gpu.input_batch import InputBatch, get_num_sampled_and_rejected
from vllm.v1.worker.gpu.metrics.logits import get_num_nans
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler, get_max_chunk_logits


class MiniCPMONPUDSparkRejectionSampler(RejectionSampler):
    """Verify Thinker drafts using Ascend tensor operations for the input gather."""

    def __call__(
        self,
        logits: torch.Tensor,
        input_batch: InputBatch,
        draft_logits: DraftLogitsCache | None = None,
    ) -> SamplerOutput:
        num_nans = get_num_nans(logits) if self.sampler.compute_nans else None
        prefill_len = self.sampler.req_states.prefill_len.gpu
        rows = input_batch.logits_indices.long()
        draft_ids = input_batch.input_ids.index_select(0, rows)
        positions = input_batch.positions.index_select(0, rows)
        row_prefill_len = prefill_len.index_select(0, input_batch.expanded_idx_mapping.long())
        local_pos = input_batch.expanded_local_pos
        is_placeholder = (local_pos > 0) & (positions - local_pos < row_prefill_len)
        draft_ids = draft_ids.masked_fill(is_placeholder, -1)

        sampled, counts, logprobs, sampling_masks = self._verify_in_chunks(
            logits,
            input_batch,
            draft_logits,
            draft_ids,
            positions,
            get_max_chunk_logits(logits.shape[1]),
            self.sampler.get_logprobs_dims(input_batch.idx_mapping_np),
        )
        counts, rejected = get_num_sampled_and_rejected(
            counts,
            input_batch.seq_lens,
            input_batch.cu_num_logits,
            input_batch.idx_mapping,
            prefill_len,
        )
        return SamplerOutput(
            sampled_token_ids=sampled,
            logprobs_tensors=logprobs,
            num_nans=num_nans,
            num_sampled=counts,
            num_rejected=rejected,
            sampling_mask_tensors=sampling_masks,
        )
