# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Reasoning-stage trajectory handoff shared by the Alpamayo 2 policies.

The reasoning model generates the driving reasoning. When it emits
``<|traj_future_start|>``, the next forward writes that token's KV and
``compute_logits`` forces ``<|traj_future_end|>``, so the request stops with
its prefix complete. The request's KV is then handed to the expert stage with
the prefix length and the trigger token's M-RoPE position as KV-transfer
metadata.
"""

from __future__ import annotations

import itertools
from collections import deque
from collections.abc import Sequence
from typing import Any

import torch
from vllm.config import VllmConfig

_RECENT_STEPS = 4
_STALE_STEPS = 64


class Alpamayo2TrajectoryStageMixin:
    """Ends each request at ``<|traj_future_start|>`` and publishes its KV-transfer metadata.

    Mixed into a multimodal reasoning model (listed before it). Every request
    is a trajectory request: it must end with ``<|traj_future_start|>``, so
    text EOS and the trajectory vocabulary are never sampled. The request
    stops on ``<|traj_future_end|>``.
    """

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        if vllm_config.speculative_config is not None:
            raise ValueError(f"{type(self).__name__} does not support speculative decoding.")
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        config = vllm_config.model_config.hf_config
        self.future_start_id = int(config.traj_ids["future_start"])
        self.future_end_id = int(config.traj_ids["future_end"])
        self.traj_vocab_start = min(int(config.traj_ids["history_id0"]), int(config.traj_ids["future_id0"]))
        self.traj_vocab_size = int(config.traj_vocab_size)

        eos_ids = vllm_config.model_config.try_get_generation_config().get("eos_token_id")
        if eos_ids is None:
            eos_ids = config.text_config.eos_token_id
        if isinstance(eos_ids, int):
            eos_ids = [eos_ids]
        self.text_eos_ids = torch.tensor(
            [int(token) for token in eos_ids or () if int(token) != self.future_start_id], dtype=torch.long
        )

        self._step_triggers: torch.Tensor | None = None
        self._recent_steps: dict[str, deque[tuple[int, torch.Tensor, torch.Tensor, int, int]]] = {}
        self._step = 0

    def create_omni_model_state(self, vllm_config: VllmConfig, encoder_cache: Any, device: torch.device) -> Any:
        from .model_state import Alpamayo2ModelState

        return Alpamayo2ModelState(vllm_config, self, encoder_cache, device)

    def prepare_runner_inputs(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None,
        req_ids: Sequence[str],
        num_computed_tokens: Sequence[int],
        num_scheduled_tokens: Sequence[int],
        input_ids_buffer: torch.Tensor,
        **_: object,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        token_ids = input_ids if input_ids is not None else input_ids_buffer
        counts = [int(n) for n in num_scheduled_tokens]
        starts = list(itertools.accumulate(counts, initial=0))[:-1]
        index = torch.tensor(starts, dtype=torch.long).to(token_ids.device, non_blocking=True)
        first_ids = token_ids[index]
        first_positions = positions[:, index] if positions.ndim == 2 else positions[index].expand(3, -1)
        self._step_triggers = first_ids == self.future_start_id
        self._step += 1
        for row, req_id in enumerate(req_ids):
            if counts[row] > 0:
                steps = self._recent_steps.setdefault(req_id, deque(maxlen=_RECENT_STEPS))
                steps.append((self._step, first_ids, first_positions, row, int(num_computed_tokens[row]) + counts[row]))
        for req_id in [r for r, steps in self._recent_steps.items() if steps[-1][0] < self._step - _STALE_STEPS]:
            del self._recent_steps[req_id]
        return input_ids, positions

    def get_kv_transfer_metadata(self, req_id: str, *, num_computed_tokens: int | None = None) -> dict[str, Any] | None:
        """Prefix length and ``<|traj_future_start|>`` position, sent with the request's KV.

        ``None`` when the request ended without the trigger (for example at
        ``max_tokens``); the expert stage then reports an error for it.
        """
        for _, first_ids, first_positions, row, prefix_len in reversed(self._recent_steps.pop(req_id, ())):
            if int(first_ids[row]) == self.future_start_id:
                return {
                    "prefix_len": prefix_len,
                    "trigger_position": [int(p) for p in first_positions[:, row].tolist()],
                }
        return None

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        logits = super().compute_logits(hidden_states)
        if logits is None:
            return None
        logits[..., self.traj_vocab_start : self.traj_vocab_start + self.traj_vocab_size] = -torch.inf
        if self.text_eos_ids.numel():
            logits[..., self.text_eos_ids.to(logits.device, non_blocking=True)] = -torch.inf
        triggers, self._step_triggers = self._step_triggers, None
        if triggers is not None and triggers.shape[0] == logits.shape[0]:
            forced = torch.full_like(logits[:1], -torch.inf)
            forced[:, self.future_end_id] = 0
            logits = torch.where(triggers[:, None], forced, logits)
        return logits
