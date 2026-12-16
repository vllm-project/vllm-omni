# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import socket
from multiprocessing import get_context

import pytest
import torch

from tests.helpers.mark import hardware_marks
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.encoder_instance import (
    _consume,
    _cuda_ipc_buffer,
    _mapped_vision_inputs,
    _publish,
    _receive,
    _send,
    _stage_vision_inputs,
)

pytestmark = [pytest.mark.core_model, *hardware_marks(res={"cuda": "L4"}, num_cards=1)]


def _produce(channel):
    device = torch.device("cuda", 0)
    with channel, torch.Stream(device=device), _cuda_ipc_buffer(device, handle=_receive(channel)) as (buffer, _):
        for value in [17, 31]:
            frames = _mapped_vision_inputs(_receive(channel), buffer)
            (first, empty), (second,) = (f["pixel_values"][0] for f in frames)
            assert empty.shape == (0, 7) and second.shape == (5, 1)
            assert frames[0]["tgt_sizes"][0].tolist() == [[1, 2], [0, 7]]
            assert torch.equal(second, torch.full_like(second, value + 1))
            rows = first + second
            _send(channel, _publish(None, ([rows, rows[:0]], None), buffer))
            assert _receive(channel) == b"consumed"
            _send(channel, _publish(None, (rows,), buffer[:1]))


def test_ipc_encoder_outputs_survive_buffer_reuse_and_child_exit():
    if torch.version.cuda is None or not torch.accelerator.is_available():
        pytest.skip("Requires a visible NVIDIA GPU")
    ctx = get_context("spawn")
    consumer, producer = socket.socketpair()
    child = ctx.Process(target=_produce, args=(producer,))
    device = torch.device("cuda", 0)
    outputs = []
    with consumer, torch.Stream(device=device), _cuda_ipc_buffer(device) as (buffer, handle):
        child.start()
        producer.close()
        try:
            consumer.settimeout(90)
            _send(consumer, handle)
            copy_stream = torch.Stream(device=device)
            for value in [17, 31]:
                first = torch.arange(35, dtype=torch.bfloat16).view(7, 5).T
                inputs = [
                    {"pixel_values": [[first, first[:0]]], "tgt_sizes": [torch.tensor([[1, 2], [0, 7]])]},
                    {"pixel_values": [[torch.full((5, 1), value + 1, dtype=first.dtype)]], "tgt_sizes": []},
                ]
                _send(consumer, _stage_vision_inputs(inputs, buffer, copy_stream))
                frames, missing = _consume(None, None, _receive(consumer), buffer)
                assert missing is None and frames[1].shape == (0, 7)
                outputs.append(frames[0])
                _send(consumer, b"consumed")
                (chat,) = _consume(None, None, _receive(consumer), buffer, device=device)
                torch.testing.assert_close(chat, frames[0], atol=0, rtol=0)
            child.join(30)
            assert child.exitcode == 0
        finally:
            if child.is_alive():
                child.kill()
                child.join()
    for result, value in zip(outputs, [17, 31], strict=True):
        assert result.device == device and result.dtype == torch.bfloat16
        torch.testing.assert_close(result.cpu(), torch.arange(35, dtype=torch.bfloat16).view(7, 5).T + value + 1)
