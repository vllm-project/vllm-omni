# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Schedule model-prepared operations on vLLM V1's encoder-only engine."""

from __future__ import annotations

from concurrent.futures import Future
from dataclasses import dataclass, field
from typing import Protocol
from uuid import uuid4

import torch
from vllm import SamplingParams
from vllm.multimodal.inputs import (
    MultiModalBatchedField,
    MultiModalFeatureSpec,
    MultiModalFieldElem,
    MultiModalKwargsItem,
    PlaceholderRange,
)
from vllm.v1.engine.core import EngineCore
from vllm.v1.request import Request

from .transport import IpcSlot


@dataclass
class EncoderWork:
    operation: str
    payload: object
    key: str = field(default_factory=lambda: uuid4().hex)
    result: Future = field(default_factory=Future)
    descriptor: tuple | None = None
    error: str | None = None
    slot: IpcSlot | None = None
    spans: list[tuple[int, int]] | None = None

    def reply(self, ok: bool, value: object) -> None:
        if self.slot is not None:
            self.slot.sent.record()
        self.result.set_result((ok, value))

    def request(self, index: int, modality: str, rows: int, budget: int) -> Request:
        """Reserve the model's estimated encoder rows for one atomic operation."""
        if rows > budget:
            raise ValueError(f"Encoder batch requires {rows} rows, exceeding the engine budget {budget}")
        rows = max(rows, 1)
        item = MultiModalKwargsItem(
            {
                "duplex_slot": MultiModalFieldElem(
                    data=torch.tensor(index, device="cpu"), field=MultiModalBatchedField(keep_on_cpu=True)
                )
            }
        )
        feature = MultiModalFeatureSpec(
            data=item, modality=modality, identifier=self.key, mm_position=PlaceholderRange(offset=0, length=rows)
        )
        return Request(
            request_id=self.key,
            prompt_token_ids=[0] * rows,
            sampling_params=SamplingParams(max_tokens=1),
            pooling_params=None,
            mm_features=[feature],
        )


class EncoderProducer(Protocol):
    """Model interface stepped by ``run_encoder_step()``.

    The model's ``embed_multimodal()`` receives a batched ``duplex_slot`` tensor
    of indices into ``self.pending`` corresponding to the scheduled requests.
    """

    pending: list[EncoderWork]
    pending_by_key: dict[str, EncoderWork]

    def prepare_request(self, work: EncoderWork, index: int, budget: int) -> Request: ...

    def discard_state(self, work: EncoderWork) -> None: ...


def run_encoder_step(engine: EngineCore, model: EncoderProducer, batch: list[EncoderWork]) -> None:
    budget = engine.vllm_config.scheduler_config.max_num_batched_tokens
    pending = model.pending
    pending_by_key = model.pending_by_key

    def fail(work: EncoderWork, reason: str) -> None:
        model.discard_state(work)
        work.reply(False, reason)

    try:
        for work in batch:
            if work.operation == "release":
                model.discard_state(work)
                continue
            if work.slot is not None:
                work.slot.received.wait()
            try:
                request = model.prepare_request(work, len(pending), budget)
            except Exception as exc:  # noqa: BLE001
                fail(work, str(exc) or type(exc).__name__)
                continue
            engine.add_request(request)
            pending.append(work)
            pending_by_key[work.key] = work
        waiting = {work.key: work for work in pending}
        while waiting:
            outputs, executed = engine.step()
            engine.post_step(executed)
            for response in outputs.values():
                for item in response.outputs:
                    if not item.finished:
                        continue
                    work = waiting.pop(item.request_id)
                    if work.error is None and (
                        work.descriptor is None or work.key not in (item.ec_transfer_params or {})
                    ):
                        work.error = "Encoder did not publish the requested embeddings"
                    if work.error is not None:
                        fail(work, work.error)
                    else:
                        work.reply(True, work.descriptor)
            if not executed and waiting:
                raise RuntimeError("Encoder scheduler made no progress")
    finally:
        for work in batch:
            if work.operation != "release" and not work.result.done():
                fail(work, "Encoder step failed")
        pending.clear()
        pending_by_key.clear()
