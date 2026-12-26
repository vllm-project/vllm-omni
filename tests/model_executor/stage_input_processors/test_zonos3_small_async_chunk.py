# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for Zonos3-Small Stage-0 -> Stage-1 async-chunk processor."""

from __future__ import annotations

from dataclasses import dataclass, field

import pytest
import torch

from vllm_omni.data_entry_keys import OmniPayloadStruct
from vllm_omni.model_executor.models.zonos3_small.constants import NUM_CODEBOOKS
from vllm_omni.model_executor.stage_input_processors.zonos3_small import zonos3_to_codec_async_chunk

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@dataclass
class _StubConnector:
    config: dict[str, object]


@dataclass
class _StubTransferManager:
    connector: _StubConnector
    request_payload: dict[str, dict[str, object]] = field(default_factory=dict)


@dataclass
class _StubRequest:
    external_req_id: str


def test_async_chunk_ramp_and_flush() -> None:
    tm = _StubTransferManager(
        connector=_StubConnector(config={"extra": {"codec_chunk_ramp": "2,2,4", "codec_chunk_frames": 8}})
    )
    req = _StubRequest(external_req_id="req-1")

    emitted_sizes: list[int] = []
    for step in range(9):
        frame = torch.full((1, NUM_CODEBOOKS), step, dtype=torch.int16)
        out = zonos3_to_codec_async_chunk(
            tm, multimodal_output={"codes": {"audio": frame}}, request=req, is_finished=(step == 8)
        )
        if out is not None:
            assert isinstance(out, OmniPayloadStruct)
            assert out.codes is not None and out.codes.audio is not None
            emitted_sizes.append(int(out.codes.audio.shape[0]))
            assert out.meta is not None
            assert bool(out.meta.finished) is (step == 8)

    assert emitted_sizes == [2, 2, 4, 1]
    assert "req-1" not in tm.request_payload


def test_async_chunk_skips_text_only_requests() -> None:
    tm = _StubTransferManager(connector=_StubConnector(config={}))
    req = _StubRequest(external_req_id="text-req")

    empty = torch.empty((0, NUM_CODEBOOKS), dtype=torch.int16)
    assert (
        zonos3_to_codec_async_chunk(tm, multimodal_output={"codes": {"audio": empty}}, request=req, is_finished=False)
        is None
    )
    terminal = zonos3_to_codec_async_chunk(
        tm, multimodal_output={"codes": {"audio": empty}}, request=req, is_finished=True
    )
    assert isinstance(terminal, OmniPayloadStruct)
    assert terminal.codes is None
    assert terminal.meta is not None
    assert bool(terminal.meta.finished) is True
    assert terminal.meta.skip_generation is True
    assert terminal.meta.request_id is None
    assert "text-req" not in tm.request_payload
