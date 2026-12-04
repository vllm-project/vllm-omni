# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""VibeVoice model state: post-sample audio transition on Model Runner V2.

The V1 runner called ``consume_sampled_token_ids_cpu_override`` and
``post_sample_multimodal_outputs`` around sampling. MRv2 funnels the same
points through ``OmniModelState.post_sample``, which receives this step's
sampled token ids, the last hidden states, and the step's multimodal
outputs dict.
"""

from __future__ import annotations

from typing import Any

import torch

from vllm_omni.worker_v2.model_states.omni_model_state import OmniModelState


class VibeVoiceModelState(OmniModelState):
    """Drive VibeVoice's per-step audio transition from ``post_sample``."""

    def post_sample(
        self,
        input_batch: Any,
        text_hidden: torch.Tensor,
        sampled_token_ids: torch.Tensor,
        multimodal_outputs: dict[str, Any] | None,
        mtp_batch_descriptor_dispatcher: Any = None,
    ) -> None:
        # Keep the base dispatch reachable (e.g. an MTP state on a future
        # variant); voxcpm2's model state follows the same pattern.
        super().post_sample(
            input_batch,
            text_hidden,
            sampled_token_ids,
            multimodal_outputs,
            mtp_batch_descriptor_dispatcher,
        )
        inference = getattr(self.model, "inference", None)
        if inference is None or not inference.has_rows:
            return
        num_reqs = int(input_batch.num_reqs)
        if num_reqs == 0 or sampled_token_ids is None:
            return
        sampled = sampled_token_ids.reshape(num_reqs, -1).tolist()
        req_ids = [str(r) for r in input_batch.req_ids[:num_reqs]]
        inference.record_sampled(sampled)
        payload = inference.finish_step(req_ids)
        if payload and multimodal_outputs is not None:
            multimodal_outputs.update(payload)
