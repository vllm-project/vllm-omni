# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Shared Unix socket, EC connector, and CUDA IPC transport for MiniCPM-o duplex encoders."""

from __future__ import annotations

import hashlib
import os
import shutil
import socket
import tempfile
import threading
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from math import prod
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import SafetensorError
from torch.utils._pytree import tree_flatten, tree_unflatten, treespec_dumps, treespec_loads
from vllm.config import ECTransferConfig
from vllm.distributed.ec_transfer.ec_connector.base import ECConnectorRole
from vllm.distributed.ec_transfer.ec_connector.example.connector import (
    ECExampleConnectorMetadata,
    MMMeta,
)
from vllm.distributed.ec_transfer.ec_connector.factory import ECConnectorFactory
from vllm.logger import init_logger

from vllm_omni.distributed.omni_connectors.utils.serialization import OmniMsgpackDecoder, OmniMsgpackEncoder

from .stage0 import EncoderRequestError

logger = init_logger(__name__)

_codec_local = threading.local()
_dispatch_spans: ContextVar[list[tuple[int, int]] | None] = ContextVar("minicpmo_encoder_dispatch", default=None)

_DEFAULT_ENCODER_TOKEN_BUDGET = 16384
_RPC_TIMEOUT_S = 10.0
_RELEASE_TIMEOUT_S = 1
_IPC_BUFFER_BYTES = 16 * 1024 * 1024


@contextmanager
def _capture_encoder_work(enabled: bool) -> Iterator[list[tuple[int, int]] | None]:
    """Scope producer timings to one synchronous RPC on a prefetch worker."""
    if not enabled:
        yield None
        return
    spans: list[tuple[int, int]] = []
    token = _dispatch_spans.set(spans)
    try:
        yield spans
    finally:
        _dispatch_spans.reset(token)


class EncoderBatchRejectedError(EncoderRequestError):
    """The encoder replied with a batch error and the channel is still usable."""


def _encoder_revision(revision: str | None) -> str | None:
    """Pin the same checkpoint for encoder launch and the MsgPack handshake."""
    # Hub ResolvedRevision is a str subclass that msgspec cannot encode.
    # Its string value is the requested ref, which may move between loads.
    return str(getattr(revision, "resolved", revision)) if revision is not None else None


def _thread_codec() -> tuple[OmniMsgpackEncoder, OmniMsgpackDecoder]:
    codec = getattr(_codec_local, "codec", None)
    if codec is None:
        codec = (OmniMsgpackEncoder(), OmniMsgpackDecoder())
        _codec_local.codec = codec
    return codec


def _check_socket_directory(path: Path) -> None:
    parent = path.parent.stat()
    if parent.st_uid != os.getuid() or parent.st_mode & 0o077:
        raise ValueError("Use a private encoder socket directory owned by the current user (mode 0700)")


def _ec_temp_dir(root: str | None = None) -> tempfile.TemporaryDirectory[str]:
    if root is not None:
        return tempfile.TemporaryDirectory(prefix="minicpmo-ec-", dir=root)
    try:
        return tempfile.TemporaryDirectory(prefix="minicpmo-ec-", dir="/dev/shm")
    except OSError as exc:
        logger.warning("MiniCPM-o encoder falling back from /dev/shm to system temp dir: %s", exc)
        return tempfile.TemporaryDirectory(prefix="minicpmo-ec-")


def _connector(directory: str, role: str):
    transfer = ECTransferConfig(
        ec_connector="ECExampleConnector", ec_role=role, ec_connector_extra_config={"shared_storage_path": directory}
    )
    config = SimpleNamespace(model_config=None, ec_transfer_config=transfer)
    return ECConnectorFactory.create_connector(config, ECConnectorRole.WORKER)


def _set_remaining_timeout(channel: socket.socket, deadline: float | None) -> None:
    if deadline is not None:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("MiniCPM-o encoder RPC timed out")
        channel.settimeout(remaining)


def _send(channel: socket.socket, value: object, deadline: float | None = None) -> None:
    encoder, _ = _thread_codec()
    data = encoder.encode(value)
    for part in (len(data).to_bytes(4, "big"), data):
        _set_remaining_timeout(channel, deadline)
        channel.sendall(part)


def _receive(channel: socket.socket, deadline: float | None = None):
    def read_exactly(size: int) -> bytearray:
        data = bytearray(size)
        remaining = memoryview(data)
        while remaining:
            _set_remaining_timeout(channel, deadline)
            count = channel.recv_into(remaining)
            if not count:
                raise EOFError("MiniCPM-o encoder channel closed during receive")
            remaining = remaining[count:]
        return data

    _, decoder = _thread_codec()
    size = int.from_bytes(read_exactly(4), "big")
    return decoder.decode(read_exactly(size))


@contextmanager
def _cuda_ipc_buffer(device, *, handle=None):
    """Own or map one channel's dedicated allocation."""
    from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary, cudaIpcMemHandle_t

    lib = CudaRTLibrary()
    with ExitStack() as resources:
        try:
            if handle is None:
                ptr = lib.cudaMalloc(_IPC_BUFFER_BYTES)
                resources.callback(lib.cudaFree, ptr)
                handle = bytes(lib.cudaIpcGetMemHandle(ptr))
            else:
                ptr = lib.cudaIpcOpenMemHandle(cudaIpcMemHandle_t.from_buffer_copy(handle))
                resources.callback(lib.cudaIpcCloseMemHandle, ptr)
            array = SimpleNamespace(
                __cuda_array_interface__={
                    "version": 3,
                    "shape": (_IPC_BUFFER_BYTES,),
                    "typestr": "|u1",
                    "data": (ptr.value, False),
                }
            )
            buffer = torch.as_tensor(array, device=device)
        except (RuntimeError, OSError) as exc:
            lib.cudaGetLastError()
            resources.close()
            logger.warning("MiniCPM-o encoder using tmpfs EC after CUDA IPC setup failure: %s", exc)
            buffer, handle = None, None
        yield buffer, handle


def _stage_vision_inputs(frames, buffer, host_stage: torch.Tensor | None = None):
    """Copy host patches into the idle output slot before handing it to the encoder."""
    pixels, layout = tree_flatten([frame["pixel_values"] for frame in frames])
    if not pixels or not all(isinstance(t, torch.Tensor) and t.device.type == "cpu" for t in pixels):
        return None
    dtype = pixels[0].dtype
    if any(t.dtype != dtype for t in pixels) or sum(t.nbytes for t in pixels) > buffer.numel():
        return None
    shapes = [t.shape for t in pixels]
    sizes = [t.numel() for t in pixels]
    total = sum(sizes)
    if host_stage is not None and host_stage.numel() >= buffer.numel():
        staged = host_stage.view(dtype)[:total]
        offset = 0
        for tensor, size in zip(pixels, sizes, strict=True):
            if size:
                staged[offset : offset + size].view(tensor.shape).copy_(tensor)
            offset += size
        buffer.view(dtype)[:total].copy_(staged, non_blocking=True)
    elif len(pixels) == 1:
        buffer.view(dtype)[:total].view(shapes[0]).copy_(pixels[0])
    else:
        flat = torch.cat([p.reshape(-1) for p in pixels])
        buffer.view(dtype)[:total].copy_(flat)
    return str(dtype).removeprefix("torch."), shapes, treespec_dumps(layout), [f["tgt_sizes"] for f in frames]


def _mapped_vision_inputs(descriptor, buffer):
    dtype, shapes, layout, targets = descriptor
    sizes = [prod(shape) for shape in shapes]
    views = buffer.view(getattr(torch, dtype))[: sum(sizes)].split(sizes)
    pixels = tree_unflatten([v.view(s) for v, s in zip(views, shapes, strict=True)], treespec_loads(layout))
    return [{"pixel_values": p, "tgt_sizes": t} for p, t in zip(pixels, targets, strict=True)]


def _audio_rows(features) -> int:
    return (features["audio_features"].shape[-1] + 3) // 4


def _pack_embeddings(output):
    leaves, layout = tree_flatten(output)
    layout = treespec_dumps(layout)
    tensors = [t for t in leaves if t is not None]
    if not tensors:
        return None, layout, [None] * len(leaves)
    rows = [None if t is None else t.shape[0] for t in leaves]
    packed = tensors[0].contiguous() if len(tensors) == 1 else torch.cat(tensors)
    return packed, layout, rows


def _consume(connector, directory, descriptor, ipc_buffer=None, *, record_stream=None):
    """Return embeddings owned by the caller so window replay can outlive the IPC slot."""
    location, layout, rows = descriptor
    layout = treespec_loads(layout)
    if location is None:
        return tree_unflatten(rows, layout)
    if isinstance(location, dict):
        dtype = getattr(torch, location["dtype"])
        shape = location["shape"]
        count = prod(shape)
        try:
            packed = ipc_buffer.view(dtype)[:count].view(shape).clone()
        except torch.OutOfMemoryError as exc:
            raise EncoderRequestError("Failed to copy MiniCPM-o encoder embeddings") from exc
        if record_stream is not None:
            packed.record_stream(record_stream)
    else:
        packed = _load_ec_batch(connector, directory, location, rows)
    pieces = iter(packed.split([r for r in rows if r is not None]))
    return tree_unflatten([None if r is None else next(pieces) for r in rows], layout)


def _ec_entry_directory(directory: str | Path, key: str) -> Path:
    """Mirror the folder ECExampleConnector derives for a key, since it has no eviction API."""
    return Path(directory) / f"id-{hashlib.sha256(key.encode()).hexdigest()}"


def _discard_ec_entry(directory: str | Path, key: str) -> None:
    shutil.rmtree(_ec_entry_directory(directory, key), ignore_errors=True)


def _load_ec_batch(connector, directory, key, rows):
    if not isinstance(key, str) or len(key) != 32 or any(c not in "0123456789abcdef" for c in key):
        raise EncoderRequestError("Invalid MiniCPM-o EC key")
    metadata = ECExampleConnectorMetadata()
    metadata.add_mm_data(MMMeta.make_meta(key, sum(r for r in rows if r is not None)))
    cache = {}
    connector.bind_connector_metadata(metadata)
    try:
        connector.start_load_caches(cache)
        return cache[key]
    except (KeyError, OSError, SafetensorError, torch.OutOfMemoryError) as exc:
        logger.exception("MiniCPM-o failed to read encoder embeddings")
        raise EncoderRequestError("Failed to read MiniCPM-o encoder embeddings") from exc
    finally:
        connector.clear_connector_metadata()
        _discard_ec_entry(directory, key)


@dataclass
class _IpcSlot:
    """One writer at a time. A socket handoff always follows an event record."""

    buffer: torch.Tensor
    sent: torch.Event
    received: torch.Event
    stream: torch.Stream | None = None
    host_stage: torch.Tensor | None = None

    @classmethod
    def open(cls, resources: ExitStack, device: torch.device, exchange):
        local = resources.enter_context(ExitStack())
        buffer, handle = local.enter_context(_cuda_ipc_buffer(device))
        if buffer is not None:
            events = torch.get_device_module(device).Event
            try:
                sent = events(interprocess=True)
                token = sent.ipc_handle()
            except RuntimeError as exc:
                logger.warning("CUDA IPC events unavailable, using EC: %s", exc)
            else:
                peer = exchange(("open_ipc", (handle, token)))
                if peer is not None:
                    received = events.from_ipc_handle(device, peer)
                    stream = torch.Stream(device=device)
                    host_stage = None
                    if device.type == "cuda":
                        try:
                            host_stage = torch.empty(_IPC_BUFFER_BYTES, dtype=torch.uint8, pin_memory=True)
                        except RuntimeError:
                            host_stage = None
                    local.callback(stream.synchronize)
                    return cls(buffer, sent, received, stream, host_stage)
        local.close()
        return None

    @classmethod
    def accept(cls, resources: ExitStack, device, payload):
        handle, token = payload
        local = resources.enter_context(ExitStack())
        buffer, _ = local.enter_context(_cuda_ipc_buffer(device, handle=handle))
        if buffer is not None:
            events = torch.get_device_module(device).Event
            try:
                received = events.from_ipc_handle(device, token)
                sent = events(interprocess=True)
                reply = sent.ipc_handle()
            except RuntimeError as exc:
                logger.warning("Could not import CUDA IPC events, using EC: %s", exc)
            else:
                return cls(buffer, sent, received), reply
        local.close()
        return None, None


class _Channel:
    """An ordered request/reply channel with independent timeout and slot ownership."""

    def __init__(self, sock: socket.socket, directory: str, timeout_s: float = _RPC_TIMEOUT_S):
        self.timeout_s = timeout_s
        self.sock = sock
        self.lock = threading.Lock()
        self.consumer = _connector(directory, "ec_consumer")
        self.directory = directory
        self.slot: _IpcSlot | None = None

    def exchange(self, message: object, *, one_way: bool = False):
        deadline = time.monotonic() + (min(_RELEASE_TIMEOUT_S, self.timeout_s) if one_way else self.timeout_s)
        _send(self.sock, message, deadline)
        if one_way:
            return None
        ok, result = _receive(self.sock, deadline)
        if self.slot is not None and self.slot.stream is not None:
            self.slot.received.wait(self.slot.stream)
        if not ok:
            logger.error("MiniCPM-o encoder request failed:\n%s", result)
            raise EncoderBatchRejectedError("MiniCPM-o encoder request failed")
        return result

    def call(self, operation, payload):
        with self.lock:
            if self.sock.fileno() < 0:
                raise OSError("MiniCPM-o encoder channel is closed")
            slot = self.slot
            if slot is not None and slot.stream is not None:
                with slot.stream:
                    if operation == "vision":
                        if slot.host_stage is not None:
                            slot.sent.synchronize()
                        descriptor = _stage_vision_inputs(payload, slot.buffer, slot.host_stage)
                        if descriptor is not None:
                            operation, payload = "vision_ipc", descriptor
                            logger.info_once("MiniCPM-o encoder sending vision patches via CUDA IPC")
                    slot.sent.record()
            spans = _dispatch_spans.get()
            if spans is None:
                result = self.exchange((operation, payload))
            else:
                result, intervals = self.exchange((operation, payload, True))
                spans.extend((start, end) for start, end in intervals)
            if slot is None or slot.stream is None or not isinstance(result[0], dict):
                return _consume(self.consumer, self.directory, result)
            owner = torch.accelerator.current_stream(slot.buffer.device)
            with slot.stream:
                output = _consume(self.consumer, self.directory, result, slot.buffer, record_stream=owner)
            owner.wait_stream(slot.stream)
            return output
