# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from collections import defaultdict
from dataclasses import dataclass, field

import pytest
import torch

from vllm_omni.model_executor.stage_input_processors.mimo_audio import llm2code2wav_async_chunk

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@dataclass
class _Connector:
    config: dict[str, object] = field(default_factory=dict)


@dataclass
class _TransferManager:
    connector: _Connector = field(default_factory=_Connector)
    code_prompt_token_ids: defaultdict[str, list[list[int]]] = field(default_factory=lambda: defaultdict(list))


@dataclass
class _Request:
    external_req_id: str


def test_text_only_step_ignores_explicit_null_audio_codes() -> None:
    transfer_manager = _TransferManager()
    request = _Request(external_req_id="text-only")

    payload = llm2code2wav_async_chunk(
        transfer_manager,
        {"codes": {"audio": None}},
        request,
    )

    assert payload is None
    assert transfer_manager.code_prompt_token_ids[request.external_req_id] == []


def test_text_only_terminal_step_emits_finished_sentinel() -> None:
    transfer_manager = _TransferManager()
    request = _Request(external_req_id="text-only")

    payload = llm2code2wav_async_chunk(
        transfer_manager,
        {"codes": {"audio": None}},
        request,
        is_finished=True,
    )

    assert payload is not None
    assert payload.codes.audio.numel() == 0
    assert payload.meta.finished.item() is True


def test_terminal_flush_after_exact_multiple_chunk_emits_no_codes() -> None:
    """A chunk sent at the chunk_size boundary must not be sent again on finish.

    Regression test for the duplicated tail audio when the reply length is a
    multiple of ``codec_chunk_frames``.
    """
    transfer_manager = _TransferManager()
    transfer_manager.connector.config = {"extra": {"codec_chunk_frames": 30, "codec_left_context_frames": 40}}
    request = _Request(external_req_id="exact-multiple")
    frame = torch.ones(1, 1, 8, 4, dtype=torch.long)

    payload = None
    for step in range(30):
        payload = llm2code2wav_async_chunk(
            transfer_manager,
            {"codes": {"audio": frame}},
            request,
        )
        if step < 29:
            assert payload is None

    assert payload is not None
    assert payload.meta.left_context_size == 0
    assert payload.codes.audio.numel() // 36 == 30
    assert payload.meta.finished.item() is False

    sentinel = llm2code2wav_async_chunk(transfer_manager, None, request, is_finished=True)

    assert sentinel is not None
    assert sentinel.codes.audio.numel() == 0
    assert sentinel.meta.finished.item() is True


def test_terminal_flush_uses_same_defaults_as_streaming_path() -> None:
    """With no connector config, a short tail must not be dropped by the flush."""
    transfer_manager = _TransferManager()
    request = _Request(external_req_id="default-config")
    frame = torch.ones(1, 1, 8, 4, dtype=torch.long)

    for _ in range(3):
        payload = llm2code2wav_async_chunk(transfer_manager, {"codes": {"audio": frame}}, request)
        assert payload is None

    sentinel = llm2code2wav_async_chunk(transfer_manager, None, request, is_finished=True)

    assert sentinel is not None
    assert sentinel.codes.audio.numel() // 36 == 3
    assert sentinel.meta.finished.item() is True


def test_terminal_flush_reuses_streaming_fallbacks_below_minimum() -> None:
    transfer_manager = _TransferManager()
    transfer_manager.connector.config = {"extra": {"codec_chunk_frames": 2, "codec_left_context_frames": 3}}
    request = _Request(external_req_id="below-minimum")

    for group_id in range(1, 13):
        frame = torch.full((1, 1, 8, 4), group_id, dtype=torch.long)
        payload = llm2code2wav_async_chunk(transfer_manager, {"codes": {"audio": frame}}, request)
        if group_id != 10:
            assert payload is None
            continue

        assert payload is not None
        assert payload.meta.finished.item() is False
        assert payload.meta.left_context_size == 0
        assert payload.meta.codec_chunk_frames == 10
        assert payload.meta.codec_left_context_frames == 40
        assert payload.codes.audio.reshape(-1, 36)[:, 1].tolist() == list(range(1, 11))

    tail = llm2code2wav_async_chunk(transfer_manager, None, request, is_finished=True)

    assert tail is not None
    assert tail.meta.finished.item() is True
    assert tail.meta.codec_chunk_frames == 10
    assert tail.meta.codec_left_context_frames == 40
    assert tail.meta.left_context_size == 10
    groups = tail.codes.audio.reshape(-1, 36)[:, 1].tolist()
    assert groups[: tail.meta.left_context_size] == list(range(1, 11))
    assert groups[tail.meta.left_context_size :] == [11, 12]
