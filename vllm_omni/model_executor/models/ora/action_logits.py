# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Restrict an Ora action turn to the checkpoint's action-token window.

The window is 4096 ids wide, above the 1024-id cap of ``SamplingParams.allowed_token_ids``
on Model Runner V2, so requests opt in with ``extra_args={"ora_action_turn": True}`` and
the engine loads this processor through ``logits_processors``.
"""

from __future__ import annotations

from pathlib import Path

import torch
from vllm.config import VllmConfig
from vllm.sampling_params import SamplingParams
from vllm.transformers_utils.repo_utils import get_hf_file_to_dict
from vllm.v1.worker.gpu.sample.logits_processor import (
    LogitsContext,
    LogitsProcessor,
    LogitsProcRequestState,
)

ACTION_TURN_ARG = "ora_action_turn"
ACTION_TURN_TOKENS = 5


def action_token_window(model: str | Path, revision: str | None = None) -> tuple[int, int]:
    """``[start, end)`` of the action token ids, from a local checkpoint or a Hub repo id."""
    config = get_hf_file_to_dict("action_config.json", model, revision)
    if config is None:
        raise ValueError(f"{model} has no action_config.json; it is not an Ora checkpoint")
    if config["action_tokenizer"]["expected_n_tokens"] != ACTION_TURN_TOKENS:
        raise ValueError(f"Ora action turns are {ACTION_TURN_TOKENS} tokens; {model} declares another length")
    layout = config["token_layout"]
    start = layout["action_token_offset"]
    return start, start + layout["action_token_count"]


class OraActionLogitsProcessor(LogitsProcessor):
    def __init__(self, vllm_config: VllmConfig, req_states: LogitsProcRequestState) -> None:
        model_config = vllm_config.model_config
        self.start, self.end = action_token_window(model_config.model, model_config.revision)
        self._enabled_host = [False] * req_states.max_num_reqs
        self._enabled_gpu = torch.zeros(req_states.max_num_reqs, dtype=torch.bool, device=req_states.device)
        self._dirty = False
        self._outside: torch.Tensor | None = None

    @classmethod
    def validate_params(cls, sampling_params: SamplingParams) -> None:
        if (sampling_params.extra_args or {}).get(ACTION_TURN_ARG) and sampling_params.max_tokens != ACTION_TURN_TOKENS:
            raise ValueError(f"an Ora action turn needs max_tokens={ACTION_TURN_TOKENS}")

    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> bool:
        enabled = bool((sampling_params.extra_args or {}).get(ACTION_TURN_ARG, False))
        self._enabled_host[req_idx] = enabled
        self._dirty = True
        return enabled

    def apply_staged_writes(self) -> None:
        if self._dirty:
            self._enabled_gpu.copy_(torch.tensor(self._enabled_host, dtype=torch.bool))
            self._dirty = False

    def apply(self, logits: torch.Tensor, ctx: LogitsContext) -> torch.Tensor:
        if self._outside is None or self._outside.shape[0] != logits.shape[1]:
            self._outside = torch.ones(logits.shape[1], dtype=torch.bool, device=logits.device)
            self._outside[self.start : self.end] = False
        rows = self._enabled_gpu[ctx.expanded_idx_mapping.long()]
        return logits.masked_fill_(rows[:, None] & self._outside[None, :], float("-inf"))


__all__ = ["ACTION_TURN_ARG", "ACTION_TURN_TOKENS", "OraActionLogitsProcessor", "action_token_window"]
