# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Publish a Qwen3-Omni prompt at the Talker's configured accept layer."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from .talker_rows import talker_hidden_state_rows

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.input_batch import InputBatch

    from vllm_omni.data_entry_keys import OmniPayload
    from vllm_omni.worker.omni_data_plane import OmniRunnerDataPlane, _NativeRequestState

    from .qwen3_omni import Qwen3OmniMoeForConditionalGeneration


PUBLISH_OP = "vllm_omni::publish_qwen3_prompt"


@dataclass
class _Batch:
    plane: OmniRunnerDataPlane
    rows: list[tuple[_NativeRequestState, int, int, torch.Tensor]]
    embeddings: torch.Tensor | None = None


_current: ContextVar[_Batch | None] = ContextVar("qwen3_omni_prompt_transfer", default=None)


class PromptTransfer:
    def __init__(self, model: Qwen3OmniMoeForConditionalGeneration) -> None:
        self.model = model

    @contextmanager
    def __call__(self, plane: OmniRunnerDataPlane, batch: InputBatch) -> Iterator[None]:
        rows = []
        model = self.model
        for i, req_id in enumerate(batch.req_ids):
            start, end = map(int, batch.query_start_loc_np[i : i + 2])
            state = plane.prompt_transfer_candidate(req_id, end - start)
            if state is None:
                continue
            ids = state.prompt_token_ids
            if len(ids) < 3 or ids[-3:-1] != [model.config.im_start_token_id, model.config.assistant_token_id]:
                continue
            mask = talker_hidden_state_rows(ids, model.config)
            if mask.any():
                rows.append((state, start, end, mask.to(model.tts_tokens.device, non_blocking=True)))
        if not rows:
            yield
            return
        token = _current.set(_Batch(plane, rows))
        try:
            yield
        finally:
            _current.reset(token)


def bind_embeddings(embeddings: torch.Tensor | None) -> None:
    active = _current.get()
    if active is not None:
        active.embeddings = embeddings


@torch.library.custom_op(PUBLISH_OP, mutates_args={"hidden"})
def publish_prompt(hidden: torch.Tensor, accepted: torch.Tensor) -> None:
    active = _current.get()
    if active is None or active.embeddings is None:
        return
    entries: list[tuple[_NativeRequestState, OmniPayload]] = []
    for state, start, end, mask in active.rows:
        prefix = torch.where(mask[:, None], accepted[start:end], active.embeddings[start:end])
        host = torch.empty_like(prefix, device="cpu", pin_memory=True)
        host.copy_(prefix, non_blocking=True)
        entries.append((state, {"embed": {"prefill": host}, "meta": {"prefill_fragment": True}}))
    active.embeddings = None
    ready = torch.accelerator.current_stream().record_event()
    active.plane.enqueue_prompt_transfer(entries, ready)


@publish_prompt.register_fake
def _fake_publish(hidden: torch.Tensor, accepted: torch.Tensor) -> None:
    return None
