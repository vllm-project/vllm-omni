# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Delay-pattern MOSS-TTS rows reach the codec in chunks while the talker still runs."""

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import pytest
import torch

from tests.helpers.stage_config import get_deploy_config_path
from vllm_omni.config.stage_config import load_deploy_config
from vllm_omni.data_entry_keys import OmniPayloadStruct
from vllm_omni.model_executor.stage_input_processors.moss_tts import (
    _MOSS_AUDIO_PAD_CODE,
    talker2codec_delay_async_chunk,
)
from vllm_omni.worker.omni_connector_model_runner_mixin import OmniConnectorModelRunnerMixin

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@dataclass
class _Connector:
    config: dict[str, dict[str, object]]


@dataclass
class _TransferManager:
    connector: _Connector
    code_prompt_token_ids: dict[str, list[object]] = field(default_factory=lambda: defaultdict(list))
    request_payload: dict[str, object] = field(default_factory=dict)
    put_req_chunk: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    ramp_chunk_count: dict[str, int] = field(default_factory=lambda: defaultdict(int))


@dataclass
class _Request:
    request_id: str
    external_req_id: str


@dataclass
class _TalkerConfig:
    stage_id: int = 0
    async_chunk: bool = True
    worker_type: str = "ar"
    stage_connector_config: None = None


def _manager(chunk_frames: int, ramp: list[int] | None = None) -> _TransferManager:
    extra: dict[str, object] = {"codec_chunk_frames": chunk_frames, "codec_chunk_ramp": ramp}
    return _TransferManager(_Connector({"extra": extra}))


def _delay_rows(codes: torch.Tensor, text_rows: int = 0) -> torch.Tensor:
    frames, n_vq = codes.shape
    rows = torch.full((text_rows + frames + n_vq - 1, n_vq), _MOSS_AUDIO_PAD_CODE)
    for q in range(n_vq):
        rows[text_rows + q : text_rows + q + frames, q] = codes[:, q]
    return rows


def _step(
    manager: _TransferManager | OmniConnectorModelRunnerMixin,
    req_id: str,
    rows: torch.Tensor | None,
    finished: bool = False,
) -> OmniPayloadStruct | None:
    output = None if rows is None else {"codes": {"audio": rows}}
    payload = talker2codec_delay_async_chunk(manager, output, _Request(f"internal-{req_id}", req_id), finished)
    if payload is not None:
        manager.put_req_chunk[req_id] += 1
        manager.ramp_chunk_count[req_id] += 1
    return payload


def _run(
    manager: _TransferManager | OmniConnectorModelRunnerMixin, rows: torch.Tensor, req_id: str = "r"
) -> list[tuple[int, OmniPayloadStruct]]:
    """Feed the talker's growing snapshot; return ``(step, payload)`` for each chunk."""
    payloads = [(step, _step(manager, req_id, rows[:step])) for step in range(1, len(rows) + 1)]
    payloads.append((len(rows) + 1, _step(manager, req_id, None, finished=True)))
    return [(step, payload) for step, payload in payloads if payload is not None]


def _frames(chunks: list[tuple[int, OmniPayloadStruct]], n_vq: int) -> torch.Tensor:
    return torch.cat([torch.as_tensor(payload.codes.audio).reshape(n_vq, -1).T for _, payload in chunks])


@pytest.mark.parametrize("n_vq", [16, 32])
@pytest.mark.parametrize("frames", [1, 24, 25, 26, 50])
def test_chunks_are_sent_as_soon_as_their_frames_are_complete(n_vq: int, frames: int) -> None:
    codes = torch.arange(frames * n_vq).reshape(frames, n_vq) % _MOSS_AUDIO_PAD_CODE
    manager = _manager(25)
    chunks = _run(manager, _delay_rows(codes, text_rows=2))

    assert torch.equal(_frames(chunks, n_vq), codes)
    assert [len(payload.codes.audio) // n_vq for _, payload in chunks] == [25] * (frames // 25) + [frames % 25]
    assert [step for step, _ in chunks[:-1]] == [2 + 25 * (i + 1) + n_vq - 1 for i in range(frames // 25)]
    assert [bool(payload.meta.finished) for _, payload in chunks] == [False] * (len(chunks) - 1) + [True]
    assert not manager.code_prompt_token_ids and not manager.request_payload


def test_padding_between_audio_segments_is_dropped() -> None:
    first, second = torch.arange(20).reshape(5, 4), torch.arange(100, 128).reshape(7, 4)
    rows = torch.cat([_delay_rows(first, text_rows=3), _delay_rows(second, text_rows=6)])
    assert torch.equal(_frames(_run(_manager(4), rows), 4), torch.cat([first, second]))


def test_partially_padded_frame_is_kept() -> None:
    codes = torch.tensor([[1, 2, 3, _MOSS_AUDIO_PAD_CODE], [5, 6, 7, 8]])
    assert torch.equal(_frames(_run(_manager(8), _delay_rows(codes)), 4), codes)


def test_smaller_first_chunk_and_rows_delivered_with_finish() -> None:
    codes = torch.arange(40).reshape(10, 4)
    manager, rows = _manager(4, ramp=[2, 4]), _delay_rows(codes)
    first = _step(manager, "r", rows[:5])
    assert first is not None and len(first.codes.audio) == 2 * 4
    rest = _step(manager, "r", rows, finished=True)
    assert rest is not None and len(rest.codes.audio) == 8 * 4 and bool(rest.meta.finished)
    assert torch.equal(_frames([(0, first), (1, rest)], 4), codes)


def test_requests_are_independent_and_text_only_output_finishes_empty() -> None:
    manager = _manager(2)
    a, b = torch.arange(24).reshape(6, 4), torch.arange(50, 74).reshape(6, 4)
    rows = {"a": _delay_rows(a), "b": _delay_rows(b)}
    chunks: dict[str, list[tuple[int, OmniPayloadStruct]]] = {"a": [], "b": []}
    for step in range(1, len(rows["a"]) + 1):
        for req_id in rows:
            payload = _step(manager, req_id, rows[req_id][:step])
            if payload is not None:
                chunks[req_id].append((step, payload))
    assert torch.equal(_frames(chunks["a"], 4), a)
    assert torch.equal(_frames(chunks["b"], 4), b)

    silent = _run(manager, torch.full((9, 4), _MOSS_AUDIO_PAD_CODE), req_id="silent")
    assert len(silent) == 1 and len(silent[0][1].codes.audio) == 0 and bool(silent[0][1].meta.finished)


@pytest.mark.parametrize("frames", [0, 1, 4, 9])
def test_clip_cut_by_the_length_limit_keeps_only_complete_frames(frames: int) -> None:
    codes = torch.arange(40).reshape(10, 4)
    rows = _delay_rows(codes, text_rows=1)[: 1 + frames + 3]
    chunks = _run(_manager(4, ramp=[2, 4]), rows)
    assert torch.equal(_frames(chunks, 4), codes[:frames])
    assert [bool(payload.meta.finished) for _, payload in chunks] == [False] * (len(chunks) - 1) + [True]


@pytest.mark.parametrize("finished", [False, True])
def test_request_id_can_be_used_again_after_abort_or_finish(finished: bool) -> None:
    codes = torch.arange(40).reshape(10, 4)
    host = OmniConnectorModelRunnerMixin()
    host.init_omni_connectors(_TalkerConfig())
    host._omni_connector = _manager(4, ramp=[2, 4]).connector
    host._request_ids_mapping["internal-r"] = "r"
    try:
        assert _step(host, "r", _delay_rows(codes)[:9], finished) is not None
        host.cleanup_finished_request("internal-r")
        chunks = _run(host, _delay_rows(codes + 100))
    finally:
        host.shutdown_omni_connectors()
    assert torch.equal(_frames(chunks, 4), codes + 100)
    assert [len(payload.codes.audio) // 4 for _, payload in chunks] == [2, 4, 4, 0]


@pytest.mark.parametrize(
    "deploy_name",
    ["moss_tts.yaml", "moss_tts_80gb.yaml", "moss_ttsd.yaml", "moss_sound_effect.yaml", "moss_voice_generator.yaml"],
)
def test_deploy_starts_with_a_small_chunk_and_gives_every_request_a_codec_slot(deploy_name: str) -> None:
    config = load_deploy_config(Path(get_deploy_config_path(deploy_name)))
    talker, codec = config.stages
    assert codec.max_num_seqs == talker.max_num_seqs
    assert config.connectors is not None
    ramp = config.connectors["shm"]["extra"]["codec_chunk_ramp"]
    assert ramp == ([8, 8, 16, 25] if deploy_name == "moss_voice_generator.yaml" else [4, 8, 16, 25])


@pytest.mark.parametrize("deploy_name", ["moss_tts.yaml", "moss_ttsd.yaml", "moss_sound_effect.yaml"])
def test_deploy_leaves_gpu_memory_for_the_codec(deploy_name: str) -> None:
    talker = load_deploy_config(Path(get_deploy_config_path(deploy_name))).stages[0]
    assert talker.engine_extras["kv_cache_memory_bytes"] == 3 * 1024**3
