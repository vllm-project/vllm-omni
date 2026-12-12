# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from typing import Any

import torch
from vllm.v1.worker.gpu.input_batch import InputBatch

from vllm_omni.worker_v2.model_states.omni_model_state import OmniModelState

from .trajectory_connector import get_trajectory_mode


class CosyVoice3TalkerModelState(OmniModelState):
    """Retain the actual Talker conditioning prefix for rollout capture."""

    def __init__(self, vllm_config, model, encoder_cache, device):
        super().__init__(vllm_config, model, encoder_cache, device)
        self.trajectory_mode = get_trajectory_mode(vllm_config.kv_transfer_config)
        self.rollout_prefix_embeddings: dict[str, torch.Tensor] = {}

    def snapshot_rollout_output(self, *, model_inputs: dict[str, Any], input_batch: InputBatch) -> None:
        if self.trajectory_mode != "rollout":
            return
        embeddings = model_inputs.get("inputs_embeds")
        if embeddings is None or not input_batch.has_prefill:
            return

        # CosyVoice3 assembles the entire conditioning prefix in one prefill.
        # Subsequent prefills can also contain codec history after preemption.
        for row, req_id in enumerate(input_batch.req_ids):
            if req_id in self.rollout_prefix_embeddings or input_batch.num_computed_prefill_tokens_np[row] != 0:
                continue
            start = int(input_batch.query_start_loc_np[row])
            end = int(input_batch.query_start_loc_np[row + 1])
            prefix_len = int(input_batch.prefill_len_np[row])
            if 0 < prefix_len <= end - start:
                # The runner reuses its input buffer on subsequent steps.
                self.rollout_prefix_embeddings[req_id] = embeddings[start : start + prefix_len].detach().clone()

    def on_requests_finished(self, req_ids: set[str]) -> None:
        super().on_requests_finished(req_ids)
        for req_id in req_ids:
            self.rollout_prefix_embeddings.pop(req_id, None)
