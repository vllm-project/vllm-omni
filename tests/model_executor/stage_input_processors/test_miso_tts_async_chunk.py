# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from collections import defaultdict
from types import SimpleNamespace

import pytest
import torch

from tests.helpers.stage_config import get_deploy_config_path
from vllm_omni.config.stage_config import load_deploy_config, merge_pipeline_deploy
from vllm_omni.core.sched.omni_scheduling_coordinator import (
    uses_full_payload_input_coordinator,
    uses_native_mrv2_data_plane,
)
from vllm_omni.distributed.omni_connectors.model_runner.omni_connector_payload_transport import (
    _OmniConnectorPayloadTransportMixin,
)
from vllm_omni.distributed.omni_connectors.model_runner.omni_connector_runtime import (
    should_accumulate_full_payload_output,
)
from vllm_omni.distributed.omni_connectors.utils.serialization import OmniSerde
from vllm_omni.model_executor.models.miso_tts.pipeline import MISO_TTS_PIPELINE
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
    # Layout: for each codebook q, all frames f — window[f][q]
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


@pytest.mark.parametrize("async_chunk", [False, True], ids=["full-payload", "default-streaming"])
def test_deployed_miso_delivers_all_codes_to_mimi(async_chunk: bool) -> None:
    deploy = load_deploy_config(get_deploy_config_path("miso_tts.yaml"))
    if not async_chunk:
        deploy.async_chunk = False
    stages = merge_pipeline_deploy(MISO_TTS_PIPELINE, deploy)
    talker, mimi = (stage.to_omegaconf() for stage in stages)
    assert talker.output_connectors.to_stage_1 == mimi.input_connectors.from_stage_0
    assert talker.engine_args.async_chunk is mimi.engine_args.async_chunk is async_chunk
    if not async_chunk:
        assert all(uses_native_mrv2_data_plane(stage.engine_args) for stage in (talker, mimi))
    receiver = SimpleNamespace(stage_id=mimi.stage_id, **mimi.engine_args)
    assert uses_full_payload_input_coordinator(receiver) is not async_chunk

    transport = _OmniConnectorPayloadTransportMixin()
    _, builder = transport._load_custom_func(talker.engine_args)
    assert builder is (talker2mimi_async_chunk if async_chunk else talker2mimi_full_payload)
    assert should_accumulate_full_payload_output(talker.engine_args, builder) is not async_chunk
    rows = [torch.arange(_Q), torch.arange(_Q) + 100]
    tm = _tm()
    tm.connector.config = deploy.connectors[talker.output_connectors.to_stage_1]
    req = _req("miso", finished=False)
    if async_chunk:
        for row in rows:
            assert builder(tm, {"codes": {"audio": row.unsqueeze(0)}}, req) is None
        payload = builder(tm, None, req, is_finished=True)
    else:
        transport._pending_full_payload_send = {}
        for row in rows:
            transport.accumulate_full_payload_output("miso", {"codes.audio": row.unsqueeze(0)}, req)
        full, req = transport._materialize_full_payload_entry(transport._pending_full_payload_send["miso"])
        payload = builder(tm, full, req, is_finished=True)

    assert payload is not None
    serde = OmniSerde()
    received = serde.deserialize(serde.serialize(payload))
    assert received["meta"]["finished"].item()
    assert torch.equal(received["codes"]["audio"], torch.stack(rows).T.contiguous().flatten())


@pytest.mark.parametrize("final_rows", [1, 2, 3], ids=["shorter", "equal", "longer"])
def test_full_payload_prefers_terminal_codes_unless_cache_is_longer(final_rows: int) -> None:
    tm = _tm()
    rid = "miso-final"
    cached = torch.stack([torch.arange(_Q), torch.arange(_Q) + 100])
    terminal = torch.arange(final_rows * _Q).reshape(final_rows, _Q) + 200
    tm.code_prompt_token_ids[rid] = cached.tolist()

    payload = talker2mimi_full_payload(tm, {"codes.audio": terminal}, _req(rid, finished=True), is_finished=True)

    assert payload is not None
    expected = cached if final_rows == 1 else terminal
    assert torch.equal(payload.codes.audio, expected.T.contiguous().flatten())
    assert payload.meta.finished.item()
    assert tm.code_prompt_token_ids[rid] == []


@pytest.mark.parametrize(
    ("terminal", "use_cache"),
    [
        pytest.param([_FRAME[:-1], _FRAME[:-1]], True, id="wrong-width"),
        pytest.param([_FRAME, [0] * _Q], True, id="zero-shorter"),
        pytest.param([_FRAME, [0] * _Q, _FRAME[::-1]], False, id="zero-equal"),
        pytest.param([_FRAME, [-1, *_FRAME[1:]]], True, id="negative-shorter"),
        pytest.param([_FRAME, [-1, *_FRAME[1:]], _FRAME[::-1]], False, id="negative-equal"),
    ],
)
def test_full_payload_filters_terminal_rows_before_comparing_with_cache(
    terminal: list[list[int]], use_cache: bool
) -> None:
    tm = _tm()
    rid = "miso-filter"
    cached = torch.arange(2 * _Q).reshape(2, _Q) + 100
    tm.code_prompt_token_ids[rid] = cached.tolist()

    payload = talker2mimi_full_payload(
        tm, {"codes.audio": torch.tensor(terminal)}, _req(rid, finished=True), is_finished=True
    )

    assert payload is not None
    expected = cached if use_cache else torch.tensor([_FRAME, _FRAME[::-1]])
    assert torch.equal(payload.codes.audio, expected.T.contiguous().flatten())
    assert payload.meta.finished.item()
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
    assert payload is None
    payload = talker2mimi_async_chunk(tm, None, _req(rid, finished=True))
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
