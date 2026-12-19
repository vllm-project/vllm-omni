# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import sys

import pytest
import torch
from pytest_mock import MockerFixture
from test_sim_bimanual_preencode_mp4 import CODEC, api_server_mp4, sim_pipeline, sim_request

from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.models.cosmos3_nano_sim_bimanual.decode_overlap import CausalDecodeQueue
from vllm_omni.diffusion.utils import guardrail_utils
from vllm_omni.diffusion.utils.chunked_video import PinnedChunkRing

pytestmark = [
    pytest.mark.core_model,
    pytest.mark.diffusion,
    *hardware_marks(res={"cuda": "L4"}),
    pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
]


def test_sink_gets_every_clamped_chunk_in_order_on_the_decode_stream() -> None:
    seen: list[tuple[int, torch.Tensor]] = []
    queue = CausalDecodeQueue(
        lambda x: x * 2.5,
        torch.device("cuda"),
        sink=lambda video: seen.append((torch.cuda.current_stream().cuda_stream, video)),
    )
    for i in range(1, 5):
        queue.submit(torch.full((8, 8), i / 8, device="cuda"))
    assert queue.finish() == []
    assert [stream for stream, _ in seen] == [queue.stream.cuda_stream] * 4
    assert queue.stream.cuda_stream != torch.cuda.current_stream().cuda_stream
    for i, (_, video) in enumerate(seen, 1):
        assert video.is_cuda and torch.equal(video, torch.full_like(video, min(1.0, i * 0.3125)))


def test_pipeline_rollout_through_the_queue_gives_the_host_route_bytes(
    monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture
) -> None:
    monkeypatch.setitem(sys.modules, "vllm_omni.diffusion.models.cosmos3.guardrails", guardrail_utils)
    transfer = mocker.spy(PinnedChunkRing, "transfer")
    files: list[bytes] = []
    for flag in (False, True):
        pipe = sim_pipeline(noise=True)
        pipe.device = "cuda"
        pipe._initial_condition_latent.return_value = torch.zeros(1, 3, 1, 2, 2, device="cuda")
        req = sim_request(preencode_mp4=flag, video_codec_options=CODEC)
        if flag:
            result = pipe.forward(req)
            assert result.output["metadata"]["video"] == {"fps": 24.0, "frame_counts": [61]}
            assert [call.args[1].shape[1] for call in transfer.call_args_list] == [1, *[8] * 7, 4]
            files.extend(result.output["payload"]["video"])
        else:
            files.append(api_server_mp4(pipe, req, 24))
        assert pipe._vae_decode_stream is not None
    assert files[0] == files[1]
