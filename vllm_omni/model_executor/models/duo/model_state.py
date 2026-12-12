# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Bind scheduled H50 identities and action logits through Model Runner V2."""

import torch

from vllm_omni.worker_v2.model_states.omni_model_state import OmniModelState

from .h50_connector import attach_scheduled_metadata


class DuoIntentModelState(OmniModelState):
    def prepare_inputs(self, input_batch, req_states):
        inputs = super().prepare_inputs(input_batch, req_states)
        count = input_batch.num_reqs
        sizes = input_batch.num_scheduled_tokens[:count]
        self._scheduled_metadata = attach_scheduled_metadata(
            {}, input_batch.input_ids, inputs.get("positions", input_batch.positions), int(sizes.sum())
        )
        buffers = inputs["model_intermediate_buffer"]
        configs = []
        for buffer in buffers:
            sampling = buffer.get("sampling_params")
            extra = (sampling.extra_args or {}) if sampling is not None else {}
            configs.append(extra.get("realization_action"))
        self.model._realization_action_rows = None
        if any(c is not None for c in configs):
            self.model._realization_action_rows = (
                input_batch.input_ids[torch.as_tensor(sizes.cumsum() - 1, device=input_batch.input_ids.device)],
                torch.tensor(
                    [
                        (int(done + size) - c["start"], c["limit"], c["wait"], c["speak"], c["eos"])
                        if c
                        else (-1, 0, 0, 0, 0)
                        for done, size, c in zip(input_batch.num_computed_tokens_np[:count], sizes, configs)
                    ],
                    device=input_batch.input_ids.device,
                ),
            )
        return inputs

    def postprocess_model_output(self, model_output, input_batch, req_states):
        hidden, multimodal = super().postprocess_model_output(model_output, input_batch, req_states)
        # Add input identities before the official per-request slice and D2H.
        # Sampled tokens have no computed H50 row until the next forward.
        return hidden, {**multimodal, **self._scheduled_metadata}
