# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import sys
import uuid

import zmq

from vllm_omni.errors import OmniClientError

LIVE_PCM = "live_pcm"
PCM_BYTES = 24_000 * 2


def _endpoint(channel: str) -> str:
    if not isinstance(channel, str) or uuid.UUID(hex=channel).hex != channel:
        raise ValueError("Invalid live PCM channel")
    return f"ipc://@omni-pcm-{channel}"


class LiveAudioInput:
    """Queue microphone windows for one local video request, including during model startup."""

    def __init__(self, frames: int | None):
        if sys.platform != "linux" or sys.byteorder != "little":
            raise ValueError("Live PCM requires a little-endian Linux server and workers on the same host")
        if frames is None or not 25 <= frames <= 1441 or (frames - 1) % 12:
            raise ValueError("Live PCM requires num_frames = 1 + 12*N, with 2 to 120 windows")
        self.remaining = (frames - 1) // 12
        self.channel = uuid.uuid4().hex
        self.sender = zmq.Context.instance().socket(zmq.PUSH)
        self.sender.sndhwm = self.remaining + 1
        try:
            self.sender.connect(_endpoint(self.channel))
        except zmq.ZMQError:
            self.sender.close(linger=0)
            raise

    def append(self, data: bytes) -> None:
        if len(data) != PCM_BYTES or not self.remaining:
            raise ValueError("Expected one 500 ms mono PCM16LE window at 48 kHz per video chunk")
        self.sender.send(data, flags=zmq.DONTWAIT)
        self.remaining -= 1

    def close(self) -> None:
        if not self.sender.closed:
            try:
                if self.remaining:
                    self.sender.send(b"", flags=zmq.DONTWAIT)
            finally:
                self.sender.close(linger=100)


def open_audio_receiver(channel: str) -> zmq.Socket:
    address = _endpoint(channel)
    receiver = zmq.Context.instance().socket(zmq.PULL)
    receiver.rcvtimeo = 4_000
    receiver.rcvhwm = 4
    receiver.linger = 0
    try:
        receiver.bind(address)
    except zmq.ZMQError:
        receiver.close()
        raise
    return receiver


def receive_audio(receiver: zmq.Socket) -> bytes:
    try:
        data = receiver.recv()
    except zmq.Again as exc:
        raise OmniClientError("Timed out waiting for microphone audio") from exc
    if len(data) != PCM_BYTES:
        raise OmniClientError("Microphone stream interrupted")
    return data
