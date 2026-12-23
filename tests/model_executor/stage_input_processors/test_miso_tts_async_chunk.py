# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from collections import defaultdict
from types import SimpleNamespace

import pytest
import torch

from vllm_omni.model_executor.stage_input_processors.miso_tts import (
    _MISO_NUM_CODEBOOKS,
    talker2mimi,
    talker2mimi_async_chunk,
    talker2mimi_full_payload,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_Q = _MISO_NUM_CODEBOOKS
_FRAME = list(range(_Q))


def _req(rid: str, *, finished: bool) -> SimpleNamespace:
    return SimpleNamespace(
        external_req_id=rid,
        is_finished=lambda: finished,
        additional_information=None,
    )


def _tm(*, chunk_frames: int = 25, left_context: int = 25, initial_chunk_frames: int = 0) -> SimpleNamespace:
    return SimpleNamespace(
        code_prompt_token_ids=defaultdict(list),
        put_req_chunk=defaultdict(int),
        connector=SimpleNamespace(
            config={
                "extra": {
                    "codec_chunk_frames": chunk_frames,
                    "codec_left_context_frames": left_context,
                    "initial_codec_chunk_frames": initial_chunk_frames,
                }
            }
        ),
    )


def test_async_chunk_empty_returns_none() -> None:
    tm = _tm()
    assert (
        talker2mimi_async_chunk(
            transfer_manager=tm,
            multimodal_output={"codes": {"audio": torch.zeros(0)}},
            request=_req("r", finished=False),
        )
        is None
    )


def test_async_chunk_eof_when_finished_with_no_frames() -> None:
    tm = _tm()
    payload = talker2mimi_async_chunk(
        transfer_manager=tm,
        multimodal_output=None,
        request=_req("r", finished=True),
        is_finished=True,
    )
    assert payload is not None
    assert payload.codes.audio.tolist() == []
    assert payload.meta.finished.item() is True


def test_async_chunk_waits_until_chunk_size() -> None:
    tm = _tm(chunk_frames=25)
    rid = "req-1"
    tm.code_prompt_token_ids[rid] = [_FRAME[:] for _ in range(24)]
    assert (
        talker2mimi_async_chunk(
            transfer_manager=tm,
            multimodal_output=None,
            request=_req(rid, finished=False),
        )
        is None
    )


def test_async_chunk_emits_codebook_major_tensor() -> None:
    tm = _tm(chunk_frames=2, left_context=0)
    rid = "req-1"
    f0 = [i for i in range(_Q)]
    f1 = [i + 100 for i in range(_Q)]
    tm.code_prompt_token_ids[rid] = [f0, f1]
    payload = talker2mimi_async_chunk(
        transfer_manager=tm,
        multimodal_output=None,
        request=_req(rid, finished=True),
        is_finished=True,
    )
    assert payload is not None
    audio = payload.codes.audio
    assert len(audio) == _Q * 2
    # Layout: for each codebook q, all frames f 鈥?window[f][q]
    assert audio[0].item() == f0[0]
    assert audio[1].item() == f1[0]
    assert audio[2].item() == f0[1]
    assert audio[3].item() == f1[1]
    assert audio[_Q * 2 - 2].item() == f0[_Q - 1]
    assert audio[_Q * 2 - 1].item() == f1[_Q - 1]
    assert payload.meta.finished.item() is True
    assert tm.code_prompt_token_ids[rid] == []


def test_async_chunk_appends_frame_from_pooling_output() -> None:
    tm = _tm(chunk_frames=1, left_context=0)
    rid = "req-1"
    frame = torch.tensor(_FRAME, dtype=torch.long)
    payload = talker2mimi_async_chunk(
        transfer_manager=tm,
        multimodal_output={"codes": {"audio": [frame]}},
        request=_req(rid, finished=True),
        is_finished=True,
    )
    assert payload is not None
    assert len(payload.codes.audio) == _Q
    assert tm.code_prompt_token_ids[rid] == []


def test_full_payload_flushes_accumulated_frames_on_finish() -> None:
    tm = _tm()
    rid = "req-2"
    tm.code_prompt_token_ids[rid] = [_FRAME[:], [x + 1 for x in _FRAME]]
    payload = talker2mimi_full_payload(
        transfer_manager=tm,
        pooling_output=None,
        request=_req(rid, finished=True),
        is_finished=True,
    )
    assert payload is not None
    audio = payload.codes.audio
    assert len(audio) == _Q * 2
    assert audio[0].item() == _FRAME[0]
    assert audio[1].item() == _FRAME[0] + 1
    assert tm.code_prompt_token_ids[rid] == []


def test_full_payload_reads_unaccumulated_frames_on_finish() -> None:
    """--no-async-chunk calls the builder once with the whole sequence in pooling_output."""
    tm = _tm()
    rid = "req-no-async"
    frames = torch.tensor([_FRAME, [x + 100 for x in _FRAME]], dtype=torch.long)
    payload = talker2mimi_full_payload(
        transfer_manager=tm,
        pooling_output={"codes.audio": frames},
        request=_req(rid, finished=True),
        is_finished=True,
    )
    assert payload is not None
    audio = payload.codes.audio
    assert len(audio) == _Q * 2
    # Codebook-major: frame 0's codebook q sits next to frame 1's codebook q.
    assert audio[0].item() == _FRAME[0]
    assert audio[1].item() == _FRAME[0] + 100
    assert audio[_Q * 2 - 2].item() == _FRAME[-1]
    assert payload.meta.finished.item() is True
    assert tm.code_prompt_token_ids[rid] == []


def test_full_payload_reads_nested_frames_on_finish() -> None:
    tm = _tm()
    rid = "req-no-async-nested"
    frames = torch.tensor([_FRAME], dtype=torch.long)
    payload = talker2mimi_full_payload(
        transfer_manager=tm,
        pooling_output={"codes": {"audio": frames}},
        request=_req(rid, finished=True),
        is_finished=True,
    )
    assert payload is not None
    assert payload.codes.audio.tolist() == _FRAME


def test_full_payload_receives_accumulated_step_rows() -> None:
    """The talker emits [1, Q] per step; the full-payload accumulator cats rows to [T, Q]."""
    tm = _tm()
    rid = "req-accumulated"
    rows = [torch.tensor([_FRAME]), torch.tensor([[x + 100 for x in _FRAME]])]
    pooled = torch.cat(rows, dim=0)
    payload = talker2mimi_full_payload(
        transfer_manager=tm,
        pooling_output={"codes.audio": pooled},
        request=_req(rid, finished=True),
        is_finished=True,
    )
    assert payload is not None
    audio = payload.codes.audio
    assert len(audio) == _Q * 2
    assert audio[0].item() == _FRAME[0]
    assert audio[1].item() == _FRAME[0] + 100
    assert audio[_Q * 2 - 2].item() == _FRAME[-1]


def test_async_chunk_windows_cover_every_frame_once() -> None:
    chunk, left = 4, 2
    tm = _tm(chunk_frames=chunk, left_context=left)
    rid = "req-long"
    total = 11
    emitted: list[int] = []
    for i in range(total):
        last = i == total - 1
        payload = talker2mimi_async_chunk(
            transfer_manager=tm,
            multimodal_output={"codes": {"audio": [torch.full((_Q,), i + 1, dtype=torch.long)]}},
            request=_req(rid, finished=last),
            is_finished=last,
        )
        if payload is None:
            continue
        tm.put_req_chunk[rid] += 1
        codebook0 = payload.codes.audio.reshape(_Q, -1)[0].tolist()
        emitted.extend(codebook0[payload.meta.left_context_size :])
    assert emitted == list(range(1, total + 1))


def test_async_chunk_finish_without_pending_frames_sends_eof_only() -> None:
    tm = _tm(chunk_frames=2, left_context=1)
    rid = "req-eof"
    tm.code_prompt_token_ids[rid] = [_FRAME[:], _FRAME[:]]
    tm.put_req_chunk[rid] = 1
    payload = talker2mimi_async_chunk(
        transfer_manager=tm,
        multimodal_output={"done": [True]},
        request=_req(rid, finished=False),
    )
    assert payload is not None
    assert payload.codes.audio.tolist() == []
    assert payload.meta.finished.item() is True


def test_talker2mimi_non_async_codebook_major_flat() -> None:
    frames = torch.tensor(
        [[1] * _Q, [2] * _Q],
        dtype=torch.long,
    )
    talker_output = SimpleNamespace(
        finished=True,
        outputs=[SimpleNamespace(multimodal_output={"codes": {"audio": frames}})],
    )
    prompts = talker2mimi([talker_output])
    assert len(prompts) == 1
    flat = prompts[0]["prompt_token_ids"]
    assert flat[0] == 1
    assert flat[1] == 2
    assert flat[2] == 1
    assert flat[3] == 2


def test_talker2mimi_skips_unfinished_and_zero_frames() -> None:
    zero = torch.zeros(_Q, dtype=torch.long)
    valid = torch.ones(_Q, dtype=torch.long)
    outs = [
        SimpleNamespace(
            finished=False,
            outputs=[SimpleNamespace(multimodal_output={"codes": {"audio": valid}})],
        ),
        SimpleNamespace(
            finished=True,
            outputs=[SimpleNamespace(multimodal_output={"codes": {"audio": zero}})],
        ),
        SimpleNamespace(
            finished=True,
            outputs=[SimpleNamespace(multimodal_output={"codes": {"audio": valid}})],
        ),
    ]
    prompts = talker2mimi(outs)
    assert len(prompts) == 1
    assert len(prompts[0]["prompt_token_ids"]) == _Q
