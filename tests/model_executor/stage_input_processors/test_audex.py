# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Audex thinker → code2wav processor contracts that do not require checkpoints."""

from dataclasses import dataclass, field

import pytest
import torch

from vllm_omni.model_executor.stage_input_processors.audex import (
    _DEFAULT_CODEC_TOKEN_OFFSET,
    thinker2code2wav_async_chunk,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@dataclass
class _Connector:
    config: dict[str, dict[str, int]]


@dataclass
class _TransferManager:
    connector: _Connector
    request_payload: dict[str, object] = field(default_factory=dict)


@dataclass
class _Request:
    output_token_ids: list[int]
    external_req_id: str = "req"
    request_id: str = "req"
    finished: bool = False

    def is_finished(self) -> bool:
        return self.finished


def _manager() -> _TransferManager:
    return _TransferManager(
        connector=_Connector(config={"extra": {"codec_chunk_frames": 2, "initial_codec_chunk_frames": 2}})
    )


def _request(token_ids: list[int], *, finished: bool = False, request_id: str = "req") -> _Request:
    return _Request(
        output_token_ids=list(token_ids),
        external_req_id=request_id,
        request_id=request_id,
        finished=finished,
    )


def test_async_chunk_zero_codec_terminal_returns_empty_2d_payload() -> None:
    manager = _manager()
    request = _request([1, 2, 3], finished=True)
    payload = thinker2code2wav_async_chunk(manager, None, request, is_finished=True)
    assert payload is not None
    assert payload.codes.audio.shape == (0, 1)
    assert payload.codes.audio.dtype == torch.long
    assert bool(payload.meta.finished)
    assert bool(payload.meta.stream_finished)
    assert payload.meta.req_id == ["req"]
    assert thinker2code2wav_async_chunk(manager, None, request, is_finished=True) is None


def test_async_chunk_zero_codec_non_terminal_holds() -> None:
    assert thinker2code2wav_async_chunk(_manager(), None, _request([1, 2, 3]), is_finished=False) is None


def test_async_chunk_emits_codec_frames_and_terminal_tail() -> None:
    manager = _manager()
    tokens = list(range(_DEFAULT_CODEC_TOKEN_OFFSET, _DEFAULT_CODEC_TOKEN_OFFSET + 5))
    request = _request([])
    payloads = []
    for token in tokens:
        request.output_token_ids.append(token)
        payload = thinker2code2wav_async_chunk(manager, None, request, is_finished=False)
        if payload is not None:
            payloads.append(payload)
    payloads.append(thinker2code2wav_async_chunk(manager, None, request, is_finished=True))
    frames = [p.codes.audio.reshape(-1).tolist() for p in payloads]
    assert frames == [[0, 1], [2, 3], [4]]
    assert [bool(p.meta.finished) for p in payloads] == [False, False, True]
