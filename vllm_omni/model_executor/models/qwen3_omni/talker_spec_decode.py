# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""BaseSpeculator integration for Qwen3-Omni Talker speculative decoding."""

from __future__ import annotations

import torch
from vllm.config import VllmConfig
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.spec_decode.speculator import BaseSpeculator

from vllm_omni.model_executor.models.qwen3_omni.talker_spec_adapter import (
    validate_talker_spec_stage_config,
)
from vllm_omni.model_executor.models.qwen3_omni.talker_spec_model_state import (
    Qwen3OmniTalkerSpecModelState,
)


class Qwen3OmniTalkerSpeculator(BaseSpeculator):
    """Thin MRv2 speculator delegating complete-frame proposals to the Talker adapter."""

    uses_draft_tokens_handler = True

    def __init__(self, vllm_config: VllmConfig, device: torch.device) -> None:
        validate_talker_spec_stage_config(vllm_config)
        self.vllm_config = vllm_config
        self.device = device
        self.state: Qwen3OmniTalkerSpecModelState | None = None

    def bind_model_state(self, state: object) -> None:
        if not isinstance(state, Qwen3OmniTalkerSpecModelState):
            raise ValueError("Qwen3-Omni Talker speculative decoding requires Qwen3OmniTalkerSpecModelState")
        self.state = state
        state.talker_speculator = self

    def init_cudagraph_manager(self, cudagraph_mode: object) -> None:
        _ = cudagraph_mode

    def capture(self) -> None:
        return

    def propose(self, *args: object, dummy_run: bool = False, **kwargs: object) -> torch.Tensor | None:
        _ = (args, kwargs)
        if dummy_run:
            return None
        raise RuntimeError("Qwen3-Omni Talker drafts are proposed via reserve_audio_drafts")

    def reserve_audio_drafts(
        self,
        state: Qwen3OmniTalkerSpecModelState,
        input_batch: InputBatch,
        num_sampled: torch.Tensor,
        width: int,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        return state.adapter.propose_next_drafts(input_batch, num_sampled, width)

    def reset_state(self) -> None:
        if self.state is not None:
            self.state.adapter.reset_state()

    def update_max_model_len(self, max_model_len: int) -> None:
        if self.state is not None:
            self.state.adapter.max_model_len = int(max_model_len)

    def on_requests_finished(self, finished_req_ids: set[str]) -> None:
        if self.state is None:
            return
        for req_id in finished_req_ids:
            req_state = self.state.adapter.requests.get(req_id)
            if req_state is not None:
                self.state.adapter.remove_request(req_state.slot, req_id)
