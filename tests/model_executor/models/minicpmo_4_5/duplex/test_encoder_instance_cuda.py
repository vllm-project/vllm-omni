# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from multiprocessing import get_context

import pytest
import torch

from tests.helpers.mark import hardware_marks
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.encoder_instance import (
    _consume,
    _cuda_ipc_buffer,
    _publish,
    _receive,
    _send,
)

pytestmark = [pytest.mark.core_model, *hardware_marks(res={"cuda": "L4"}, num_cards=1)]


def _produce(channel):
    device = torch.device("cuda", 0)
    with channel, torch.Stream(device=device), _cuda_ipc_buffer(device, handle=channel.recv_bytes()) as (buffer, _):
        for value in [17, 31]:
            rows = torch.full((7, 5), value, device=device, dtype=torch.bfloat16).T
            _send(channel, _publish(None, ([rows, rows[:0]], None), buffer))
            assert channel.recv_bytes() == b"consumed"


def test_ipc_encoder_outputs_survive_buffer_reuse_and_child_exit():
    if torch.version.cuda is None or not torch.accelerator.is_available():
        pytest.skip("Requires a visible NVIDIA GPU")
    ctx = get_context("spawn")
    consumer, producer = ctx.Pipe()
    child = ctx.Process(target=_produce, args=(producer,))
    device = torch.device("cuda", 0)
    outputs = []
    with consumer, torch.Stream(device=device), _cuda_ipc_buffer(device) as (buffer, handle):
        child.start()
        producer.close()
        try:
            consumer.send_bytes(handle)
            for _ in range(2):
                assert consumer.poll(90), "encoder did not publish"
                frames, missing = _consume(None, None, _receive(consumer), buffer)
                assert missing is None and frames[1].shape == (0, 7)
                outputs.append(frames[0])
                consumer.send_bytes(b"consumed")
            child.join(30)
            assert child.exitcode == 0
        finally:
            if child.is_alive():
                child.kill()
                child.join()
    for result, value in zip(outputs, [17, 31], strict=True):
        assert result.device == device and result.dtype == torch.bfloat16
        torch.testing.assert_close(result.cpu(), torch.full((5, 7), value, dtype=torch.bfloat16))
