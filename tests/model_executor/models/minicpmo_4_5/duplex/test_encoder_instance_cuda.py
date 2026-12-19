# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import socket
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from multiprocessing import get_context
from threading import Event, Lock

import pytest
import torch

from tests.helpers.mark import hardware_marks
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.encoder_instance import (
    StreamEncoderRuntime,
    _Channel,
    _IpcSlot,
    _serve_loop,
)
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0 import (
    EncoderRequestError,
    MiniCPMO45Stage0DuplexRuntime,
)

pytestmark = [pytest.mark.core_model, *hardware_marks(res={"cuda": "L4"}, num_cards=1)]


class _EchoEncoder:
    def dispatch(self, operation, frames):
        assert operation == "vision"
        (first, empty), (second,) = (f["pixel_values"][0] for f in frames)
        assert empty.shape == (0, 7) and second.shape == (5, 1)
        if not frames[0]["tgt_sizes"]:
            first.square()
            raise ValueError("bad frame")
        assert frames[0]["tgt_sizes"][0].tolist() == [[1, 2], [0, 7]]
        rows = first + second
        return ([rows, rows[:0]], None)


def _produce(channel, early):
    device = torch.device("cuda", 0)
    with channel, early, torch.Stream(device=device):
        try:
            _serve_loop(channel, _EchoEncoder(), None, device, early)
        except EOFError:
            pass


def test_ipc_encoder_outputs_survive_buffer_reuse_and_child_exit(tmp_path):
    if torch.version.cuda is None or not torch.accelerator.is_available():
        pytest.skip("Requires a visible NVIDIA GPU")
    ctx = get_context("spawn")
    main, child_main = socket.socketpair()
    early, child_early = socket.socketpair()
    child = ctx.Process(target=_produce, args=(child_main, child_early))
    device = torch.device("cuda", 0)
    outputs = []
    with ExitStack() as resources, torch.Stream(device=device):
        child.start()
        child_main.close()
        child_early.close()
        try:
            channels = [_Channel(sock, str(tmp_path)) for sock in (main, early)]
            for channel in channels:
                channel.slot = _IpcSlot.open(resources, device, channel.exchange)
                assert channel.slot is not None
            for value in range(16):
                first = torch.arange(35, dtype=torch.bfloat16).view(7, 5).T
                inputs = [
                    {"pixel_values": [[first, first[:0]]], "tgt_sizes": [torch.tensor([[1, 2], [0, 7]])]},
                    {"pixel_values": [[torch.full((5, 1), value + 1, dtype=first.dtype)]], "tgt_sizes": []},
                ]
                channel = channels[value % 2]
                if value == 4:
                    with pytest.raises(EncoderRequestError):
                        channel.call("vision", [dict(inputs[0], tgt_sizes=[]), inputs[1]], device)
                frames, missing = channel.call("vision", inputs, device)
                assert missing is None and frames[1].shape == (0, 7)
                outputs.append((frames[0], frames[0] + 1))
            main.close()
            early.close()
            child.join(30)
            assert child.exitcode == 0
            for value, (result, incremented) in enumerate(outputs):
                expected = torch.arange(35, dtype=torch.bfloat16).view(7, 5).T + value + 1
                torch.testing.assert_close(result.cpu(), expected, atol=0, rtol=0)
                torch.testing.assert_close(incremented.cpu(), expected + 1, atol=0, rtol=0)
        finally:
            main.close()
            early.close()
            if child.is_alive():
                child.kill()
                child.join()


def test_stream_encoder_hands_early_and_scheduled_frames_to_caller(monkeypatch):
    if torch.version.cuda is None or not torch.accelerator.is_available():
        pytest.skip("Requires a visible NVIDIA GPU")
    runtime = StreamEncoderRuntime.__new__(StreamEncoderRuntime)
    runtime.device = torch.device("cuda", 0)
    runtime._vision_stream = torch.Stream(device=runtime.device)
    waiting = Event()
    lock = Lock()

    class ObservedLock:
        def __enter__(self):
            if lock.locked():
                waiting.set()
            lock.acquire()

        def __exit__(self, *args):
            lock.release()

    runtime._vision_lock = ObservedLock()
    runtime._vision_queue_lock = Lock()
    runtime._vision_queue = []
    runtime._vision_prefetch_chunk_size = lambda: 2
    runtime._prepare_vision_payload = list

    early = []

    def encode(self, frames):
        assert torch.accelerator.current_stream(self.device) == self._vision_stream
        if frames == [8]:
            early.extend(self._prepare_early_vision_payload((7,), Event()))
            assert waiting.wait(timeout=30)
        return [[torch.full((2048,), frame, device=self.device)] for frame in frames]

    monkeypatch.setattr(MiniCPMO45Stage0DuplexRuntime, "_encode_processed_vision_batch", encode)
    with ThreadPoolExecutor(max_workers=1) as runtime._vision_executor, torch.Stream(device=runtime.device):
        caller = torch.accelerator.current_stream(runtime.device)
        ((second,),) = runtime._encode_processed_vision_batch([8])
        assert torch.accelerator.current_stream(runtime.device) == caller
        early[0].result.result(timeout=30)
        ((first,),) = runtime._encode_processed_vision_batch(early)
        assert torch.accelerator.current_stream(runtime.device) == caller
        assert torch.equal((first + second).cpu(), torch.full((2048,), 15))
