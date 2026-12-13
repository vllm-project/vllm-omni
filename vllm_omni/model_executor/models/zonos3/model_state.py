# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MRv2 state for ZONOS3-Mini request binding and cleanup."""

from __future__ import annotations

from typing import Any

from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.states import RequestState

from vllm_omni.worker_v2.model_states.omni_mamba_hybrid import OmniMambaHybridModelState

__all__ = ["Zonos3ModelState"]


class Zonos3ModelState(OmniMambaHybridModelState):
    """Keep model-owned audio history aligned with MRv2 request rows."""

    def prepare_inputs(self, input_batch: InputBatch, req_states: RequestState) -> dict[str, Any]:
        inputs = super().prepare_inputs(input_batch, req_states)
        num_reqs = input_batch.num_reqs
        self.model.prepare_runner_inputs(
            req_ids=input_batch.req_ids[:num_reqs],
            query_start_loc=input_batch.query_start_loc_np[: num_reqs + 1],
            num_computed_tokens=input_batch.num_computed_tokens_np[:num_reqs],
        )
        return inputs

    def on_requests_finished(self, req_ids: set[str]) -> None:
        super().on_requests_finished(req_ids)
        self.model.on_requests_finished(req_ids)
