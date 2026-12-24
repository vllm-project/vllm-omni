# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn

from vllm_omni.distributed.omni_connectors.connectors.shm_connector import SharedMemoryConnector
from vllm_omni.distributed.omni_connectors.utils.serialization import OmniSerde
from vllm_omni.model_executor.models.qwen3_tts.reference_encoder_graph import CUDAEncoderGraphRunner
from vllm_omni.model_executor.stage_input_processors.qwen3_tts import (
    _defer_frame,
    talker2code2wav_async_chunk,
)
from vllm_omni.worker.omni_ar_model_runner import _slice_pooler_value

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _make_manager(ramp: list[int], chunk_size: int = 32, adaptive: bool = False) -> SimpleNamespace:
    cfg: dict[str, object] = {
        "codec_chunk_frames": chunk_size,
        "codec_left_context_frames": 16,
        "codec_chunk_ramp": ramp,
    }
    if adaptive:
        cfg["adaptive_chunk_enabled"] = True
    return SimpleNamespace(
        connector=SimpleNamespace(config={"extra": cfg}),
        code_prompt_token_ids=defaultdict(list),
        put_req_chunk=defaultdict(int),
        ramp_chunk_count=defaultdict(int),
        request_payload={},
    )


def _make_req(req_id: str, *, finished: bool = False) -> SimpleNamespace:
    return SimpleNamespace(
        external_req_id=req_id,
        is_finished=lambda: finished,
        additional_information=None,
        output_token_ids=[],
    )


def test_defer_frame_matches_async_chunk_across_ramp():
    ramp = [1, 2, 4, 8]
    tm_fast = _make_manager(ramp, chunk_size=8)
    tm_ref = _make_manager(ramp, chunk_size=8)
    emitted_fast: list[torch.Tensor] = []
    emitted_ref: list[torch.Tensor] = []
    deferred_count = 0

    for step in range(1, 20):
        frame = torch.tensor([step, step + 1, step + 2, step + 3], dtype=torch.long)
        flat = {"codes.audio": frame.unsqueeze(0), "meta.codec_frame_valid": torch.tensor([True])}
        nested = {"codes": {"audio": frame.unsqueeze(0)}, "meta": {"codec_frame_valid": torch.tensor([True])}}

        ref_out = talker2code2wav_async_chunk(tm_ref, nested, _make_req("r"))
        if ref_out is not None:
            emitted_ref.append(ref_out.codes.audio)
            tm_ref.put_req_chunk["r"] += 1
            tm_ref.ramp_chunk_count["r"] += 1

        if _defer_frame(tm_fast, "r", flat):
            deferred_count += 1
            fast_out = None
        else:
            fast_out = talker2code2wav_async_chunk(tm_fast, nested, _make_req("r"))
            if fast_out is not None:
                emitted_fast.append(fast_out.codes.audio)
                tm_fast.put_req_chunk["r"] += 1
                tm_fast.ramp_chunk_count["r"] += 1

    assert deferred_count > 0
    assert len(emitted_fast) == len(emitted_ref)
    for got, expected in zip(emitted_fast, emitted_ref, strict=True):
        assert torch.equal(got, expected)


def test_defer_frame_bypasses_special_payloads():
    tm = _make_manager([1, 4], chunk_size=4)
    frame = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    assert not _defer_frame(tm, "r", {"codes.audio": frame, "meta.codec_frame_valid": True})
    first = talker2code2wav_async_chunk(
        tm,
        {"codes": {"audio": frame}, "meta": {"codec_frame_valid": True}},
        _make_req("r"),
    )
    assert first is not None
    tm.put_req_chunk["r"] += 1
    tm.ramp_chunk_count["r"] += 1
    assert not _defer_frame(tm, "r", {"codes.audio": frame, "codes.ref": frame, "meta.codec_frame_valid": True})
    assert not _defer_frame(tm, "r", {"codes.audio": frame, "meta.first_audio": True, "meta.codec_frame_valid": True})
    assert not _defer_frame(
        tm,
        "r",
        {"codes.audio": frame, "meta.first_audio": torch.tensor([False, True]), "meta.codec_frame_valid": True},
    )
    before = len(tm.code_prompt_token_ids["r"])
    assert _defer_frame(tm, "r", {"codes.audio": frame, "meta.codec_frame_valid": False})
    assert len(tm.code_prompt_token_ids["r"]) == before
    tm_adapt = _make_manager([1, 4], chunk_size=4, adaptive=True)
    talker2code2wav_async_chunk(
        tm_adapt,
        {"codes": {"audio": frame}, "meta": {"codec_frame_valid": True}},
        _make_req("r"),
    )
    assert not _defer_frame(tm_adapt, "r", {"codes.audio": frame, "meta.codec_frame_valid": True})


def test_shm_peer_visible_caches_path_and_detects_close():
    import os
    import uuid

    base = 51000 + (os.getpid() % 5000)
    scope = f"cache-{uuid.uuid4().hex}"
    sender = SharedMemoryConnector({"stage_id": base, "wakeup_scope": scope})
    receiver = SharedMemoryConnector({"stage_id": base + 1, "wakeup_scope": scope})
    try:
        assert sender._peer_visible(str(base + 1)) is True
        with patch("os.listdir", side_effect=AssertionError("os.listdir should not be called on cache hit")):
            assert sender._peer_visible(str(base + 1)) is True
        receiver.close()
        assert sender._peer_visible(str(base + 1)) is False
    finally:
        receiver.close()
        sender.close()


def test_encode_tensor_fast_path_roundtrip():
    serde = OmniSerde()
    cases = [
        torch.arange(16, dtype=torch.int64),
        torch.arange(12, dtype=torch.float32).reshape(3, 4).t(),
        torch.tensor(42, dtype=torch.int32),
        torch.randn(2, 3, dtype=torch.float32, requires_grad=True),
    ]
    for tensor in cases:
        decoded = serde.deserialize(serde.serialize(tensor))
        assert decoded.dtype == tensor.dtype
        assert decoded.shape == tensor.shape
        assert torch.equal(decoded, tensor.detach())


def test_can_replay_checks_param_ptrs_without_walking_parameters():
    encoder = nn.Sequential(nn.Conv1d(4, 4, 1), nn.Conv1d(4, 4, 1)).eval()
    runner = CUDAEncoderGraphRunner(encoder, torch.device("cpu"), torch.float32)
    runner.param_ptrs = tuple(p.data_ptr() for p in runner.params)
    x = torch.zeros(1, 4, 8, dtype=torch.float32)

    with torch.inference_mode():
        with patch.object(encoder, "parameters", side_effect=AssertionError("must not walk parameters() on replay")):
            assert runner.can_replay(x) is True

        runner.param_ptrs = (runner.param_ptrs[0] + 1, *runner.param_ptrs[1:])
        assert runner.can_replay(x) is False


def test_slice_pooler_value_preserves_contiguous_and_copies_strided():
    contiguous = torch.arange(12, dtype=torch.int64).reshape(4, 3)
    sliced = _slice_pooler_value(contiguous, req_index=0, start=1, end=3, total_tokens=4)
    assert sliced.is_contiguous()
    assert sliced.data_ptr() == contiguous[1:3].data_ptr()

    strided = torch.arange(12, dtype=torch.int64).reshape(3, 4).t()
    sliced_strided = _slice_pooler_value(strided, req_index=0, start=1, end=3, total_tokens=4)
    assert sliced_strided.is_contiguous()
    assert torch.equal(sliced_strided, strided[1:3])
