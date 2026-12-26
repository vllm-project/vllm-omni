# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Shared Unix socket, EC connector, and CUDA IPC transport for independent encoders."""

from __future__ import annotations

import os
import shutil
import socket
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from math import prod
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import torch
from safetensors import SafetensorError
from torch.utils._pytree import tree_flatten, tree_unflatten, treespec_dumps, treespec_loads
from vllm.config import ECTransferConfig
from vllm.distributed.ec_transfer.ec_connector.base import ECConnectorRole
from vllm.distributed.ec_transfer.ec_connector.example_connector import (
    ECExampleConnectorMetadata,
    MMMeta,
)
from vllm.distributed.ec_transfer.ec_connector.factory import ECConnectorFactory
from vllm.logger import init_logger

from vllm_omni.distributed.omni_connectors.utils.serialization import OmniMsgpackDecoder, OmniMsgpackEncoder

from .errors import EncoderBatchRejectedError, EncoderRequestError

logger = init_logger(__name__)

_codec_local = threading.local()
_dispatch_spans: ContextVar[list[tuple[int, int]] | None] = ContextVar("encoder_dispatch", default=None)

DEFAULT_RPC_TIMEOUT_S = 10.0
RELEASE_TIMEOUT_S = 1
IPC_BUFFER_BYTES = 16 * 1024 * 1024
_PACK_ALIGN = 16


@contextmanager
def capture_encoder_work(enabled: bool) -> Iterator[list[tuple[int, int]] | None]:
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


def resolve_encoder_revision(revision: str | None) -> str | None:
    """Pin the same checkpoint for encoder launch and the MsgPack handshake."""
    # Hub ResolvedRevision is a str subclass that msgspec cannot encode.
    # Its string value is the requested ref, which may move between loads.
    return str(getattr(revision, "resolved", revision)) if revision is not None else None


def thread_codec() -> tuple[OmniMsgpackEncoder, OmniMsgpackDecoder]:
    codec = getattr(_codec_local, "codec", None)
    if codec is None:
        codec = (OmniMsgpackEncoder(), OmniMsgpackDecoder())
        _codec_local.codec = codec
    return codec


def check_socket_directory(path: Path) -> None:
    parent = path.parent.stat()
    if parent.st_uid != os.getuid() or parent.st_mode & 0o077:
        raise ValueError("Use a private encoder socket directory owned by the current user (mode 0700)")


def ec_temp_dir(root: str | None = None) -> tempfile.TemporaryDirectory[str]:
    if root is not None:
        return tempfile.TemporaryDirectory(prefix="omni-ec-", dir=root)
    try:
        return tempfile.TemporaryDirectory(prefix="omni-ec-", dir="/dev/shm")
    except OSError as exc:
        logger.warning("Encoder falling back from /dev/shm to system temp dir: %s", exc)
        return tempfile.TemporaryDirectory(prefix="omni-ec-")


def create_ec_connector(directory: str, role: Literal["ec_producer", "ec_both", "ec_consumer"]):
    transfer = ECTransferConfig(
        ec_connector="ECExampleConnector", ec_role=role, ec_connector_extra_config={"shared_storage_path": directory}
    )
    config: Any = SimpleNamespace(model_config=None, ec_transfer_config=transfer)
    return ECConnectorFactory.create_connector(config, ECConnectorRole.WORKER)


def _set_remaining_timeout(channel: socket.socket, deadline: float | None) -> None:
    if deadline is not None:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Encoder RPC timed out")
        channel.settimeout(remaining)


def send_message(channel: socket.socket, value: object, deadline: float | None = None) -> None:
    encoder, _ = thread_codec()
    data = encoder.encode(value)
    for part in (len(data).to_bytes(4, "big"), data):
        _set_remaining_timeout(channel, deadline)
        channel.sendall(part)


def receive_message(channel: socket.socket, deadline: float | None = None):
    def read_exactly(size: int) -> bytearray:
        data = bytearray(size)
        remaining = memoryview(data)
        while remaining:
            _set_remaining_timeout(channel, deadline)
            count = channel.recv_into(remaining)
            if not count:
                raise EOFError("Encoder channel closed during receive")
            remaining = remaining[count:]
        return data

    _, decoder = thread_codec()
    size = int.from_bytes(read_exactly(4), "big")
    return decoder.decode(read_exactly(size))


def _bind_accelerator_device(device_index: int) -> None:
    if torch.accelerator.is_available():
        torch.accelerator.set_device_index(device_index)


def create_device_executor(
    device: torch.device | str,
    *,
    max_workers: int,
    thread_name_prefix: str,
) -> ThreadPoolExecutor:
    """Create a thread pool whose workers bind the target CUDA device index."""
    dev = torch.device(device)
    if dev.type == "cuda":
        if dev.index is not None:
            device_index: int | None = dev.index
        elif torch.accelerator.is_available():
            device_index = torch.accelerator.current_device_index()
        else:
            device_index = None
        if device_index is not None:
            return ThreadPoolExecutor(
                max_workers=max_workers,
                thread_name_prefix=thread_name_prefix,
                initializer=_bind_accelerator_device,
                initargs=(device_index,),
            )
    return ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix=thread_name_prefix)


def _cuda_device_context(device: torch.device):
    if device.type == "cuda" and device.index is not None and torch.cuda.is_available():
        return torch.accelerator.device_index(device.index)
    return nullcontext()


def _release_cuda_ipc(device: torch.device, fn: Callable[[Any], Any], ptr: Any) -> None:
    with _cuda_device_context(device):
        fn(ptr)


@contextmanager
def cuda_ipc_buffer(device, *, handle=None, size_bytes: int = IPC_BUFFER_BYTES):
    """Own or map one channel's dedicated allocation."""
    from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary, cudaIpcMemHandle_t

    dev = torch.device(device)
    lib: Any = CudaRTLibrary()
    with ExitStack() as resources:
        try:
            with _cuda_device_context(dev):
                if handle is None:
                    ptr = lib.cudaMalloc(size_bytes)
                    resources.callback(_release_cuda_ipc, dev, lib.cudaFree, ptr)
                    handle = bytes(lib.cudaIpcGetMemHandle(ptr))
                else:
                    ptr = lib.cudaIpcOpenMemHandle(cudaIpcMemHandle_t.from_buffer_copy(handle))
                    resources.callback(_release_cuda_ipc, dev, lib.cudaIpcCloseMemHandle, ptr)
                array = SimpleNamespace(
                    __cuda_array_interface__={
                        "version": 3,
                        "shape": (size_bytes,),
                        "typestr": "|u1",
                        "data": (ptr.value, False),
                    }
                )
                buffer = torch.as_tensor(array, device=device)
        except (RuntimeError, OSError) as exc:
            with _cuda_device_context(dev):
                lib.cudaGetLastError()
            resources.close()
            logger.warning("Encoder using tmpfs EC after CUDA IPC setup failure: %s", exc)
            buffer, handle = None, None
        yield buffer, handle


@dataclass
class IpcInputs:
    """A model supplies the wire operation, CPU tensor views and opaque layout."""

    operation: str
    tensors: list[torch.Tensor]
    metadata: tuple


def stage_tensors(tensors: list[torch.Tensor], buffer: torch.Tensor, host_stage: torch.Tensor | None = None):
    """Stage homogeneous CPU tensors into the idle slot in one H2D copy."""
    if not tensors or not all(isinstance(t, torch.Tensor) and t.device.type == "cpu" for t in tensors):
        return None
    dtype = tensors[0].dtype
    if any(t.dtype != dtype for t in tensors) or sum(t.nbytes for t in tensors) > buffer.numel():
        return None
    shapes = [t.shape for t in tensors]
    sizes = [t.numel() for t in tensors]
    total = sum(sizes)
    if host_stage is not None and host_stage.numel() >= buffer.numel():
        staged = host_stage.view(dtype)[:total]
        offset = 0
        for tensor, size in zip(tensors, sizes, strict=True):
            if size:
                staged[offset : offset + size].view(tensor.shape).copy_(tensor)
            offset += size
        buffer.view(dtype)[:total].copy_(staged, non_blocking=True)
    elif len(tensors) == 1:
        buffer.view(dtype)[:total].view(shapes[0]).copy_(tensors[0])
    else:
        flat = torch.cat([p.reshape(-1) for p in tensors])
        buffer.view(dtype)[:total].copy_(flat)
    return str(dtype).removeprefix("torch."), shapes


def mapped_tensors(dtype: str, shapes, buffer: torch.Tensor) -> list[torch.Tensor]:
    sizes = [prod(shape) for shape in shapes]
    views = buffer.view(getattr(torch, dtype))[: sum(sizes)].split(sizes)
    return [v.view(s) for v, s in zip(views, shapes, strict=True)]


def _pack_heterogeneous(leaves: list[Any], tensors: list[torch.Tensor]) -> tuple[torch.Tensor, list[Any]]:
    chunks: list[torch.Tensor] = []
    meta: list[tuple[str, tuple[int, ...], int, int] | None] = []
    offset = 0
    device = tensors[0].device
    for leaf in leaves:
        if leaf is None:
            meta.append(None)
            continue
        raw = leaf.contiguous().reshape(-1).view(torch.uint8)
        nbytes = raw.numel()
        if raw.device != device:
            raw = raw.to(device)
        meta.append((str(leaf.dtype).removeprefix("torch."), tuple(leaf.shape), offset, nbytes))
        if nbytes:
            chunks.append(raw)
            pad = (-nbytes) % _PACK_ALIGN
            if pad:
                chunks.append(torch.zeros(pad, dtype=torch.uint8, device=device))
            offset += nbytes + pad
    # Keep a 2D shape so vLLM's sanity_check_mm_encoder_outputs passes on the producer.
    packed = torch.cat(chunks).unsqueeze(0) if chunks else torch.empty((1, 0), dtype=torch.uint8, device=device)
    return packed, meta


def pack_embeddings(output):
    leaves, spec = tree_flatten(output)
    layout = treespec_dumps(spec)
    tensors = [t for t in leaves if t is not None]
    if not tensors:
        return None, layout, [None] * len(leaves)
    first = tensors[0]
    if len(tensors) == 1 and first.ndim == 2:
        return first.contiguous(), layout, [None if t is None else t.shape[0] for t in leaves]
    if first.ndim == 2 and all(t.dtype == first.dtype and t.shape[1:] == first.shape[1:] for t in tensors[1:]):
        return torch.cat(tensors), layout, [None if t is None else t.shape[0] for t in leaves]
    packed, meta = _pack_heterogeneous(leaves, tensors)
    return packed, layout, meta


def consume_embeddings(connector, directory, descriptor, ipc_buffer=None, *, record_stream=None):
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
            raise EncoderRequestError("Failed to copy encoder embeddings") from exc
        if record_stream is not None:
            packed.record_stream(record_stream)
    else:
        packed = _load_ec_batch(connector, directory, location, rows)
    if any(isinstance(entry, (list, tuple)) for entry in rows):
        flat = packed.reshape(-1)
        unpacked = [
            None
            if entry is None
            else flat[entry[2] : entry[2] + entry[3]].view(getattr(torch, entry[0])).view(tuple(entry[1]))
            for entry in rows
        ]
        return tree_unflatten(unpacked, layout)
    pieces = iter(packed.split([r for r in rows if r is not None]))
    return tree_unflatten([None if r is None else next(pieces) for r in rows], layout)


def detach_shared_storage(tensor: torch.Tensor) -> torch.Tensor:
    """Clone *tensor* only when it is a view pinning a larger shared storage."""
    if tensor.untyped_storage().nbytes() > tensor.nbytes:
        try:
            return tensor.clone()
        except torch.OutOfMemoryError as exc:
            raise EncoderRequestError("Failed to copy encoder embeddings") from exc
    return tensor


def _load_ec_batch(connector, directory, key, rows):
    if not isinstance(key, str) or len(key) != 32 or any(c not in "0123456789abcdef" for c in key):
        raise EncoderRequestError("Invalid encoder EC key")
    metadata = ECExampleConnectorMetadata()
    num_tokens = sum(
        (entry[1][0] if entry[1] else 1) if isinstance(entry, (list, tuple)) else entry
        for entry in rows
        if entry is not None
    )
    metadata.add_mm_data(MMMeta.make_meta(key, num_tokens))
    cache: dict[str, torch.Tensor] = {}
    connector.bind_connector_metadata(metadata)
    try:
        connector.start_load_caches(cache)
        return cache[key]
    except (KeyError, OSError, SafetensorError, torch.OutOfMemoryError) as exc:
        logger.exception("Encoder failed to read encoder embeddings")
        raise EncoderRequestError("Failed to read encoder embeddings") from exc
    finally:
        connector.clear_connector_metadata()
        shutil.rmtree(Path(directory) / key, ignore_errors=True)


@dataclass
class IpcSlot:
    """One writer at a time. A socket handoff always follows an event record."""

    buffer: torch.Tensor
    sent: torch.Event
    received: torch.Event
    stream: torch.Stream | None = None
    host_stage: torch.Tensor | None = None

    @classmethod
    def open(cls, resources: ExitStack, device: torch.device, exchange, *, buffer_bytes: int = IPC_BUFFER_BYTES):
        dev = torch.device(device)
        local = resources.enter_context(ExitStack())
        buffer, handle = local.enter_context(cuda_ipc_buffer(dev, size_bytes=buffer_bytes))
        if buffer is not None:
            events = torch.get_device_module(dev).Event
            try:
                with _cuda_device_context(dev):
                    sent = events(interprocess=True)
                    token = sent.ipc_handle()
            except RuntimeError as exc:
                logger.warning("CUDA IPC events unavailable, using EC: %s", exc)
            else:
                peer = exchange(("open_ipc", (handle, token, buffer_bytes)))
                if peer is not None:
                    host_stage = None
                    with _cuda_device_context(dev):
                        received = events.from_ipc_handle(dev, peer)
                        stream = torch.Stream(device=dev)
                        if dev.type == "cuda":
                            try:
                                host_stage = torch.empty(buffer_bytes, dtype=torch.uint8, pin_memory=True)
                            except RuntimeError:
                                host_stage = None
                    local.callback(stream.synchronize)
                    return cls(buffer, sent, received, stream, host_stage)
        local.close()
        return None

    @classmethod
    def accept(cls, resources: ExitStack, device, payload):
        dev = torch.device(device)
        handle, token, *rest = payload
        buffer_bytes = rest[0] if rest else IPC_BUFFER_BYTES
        local = resources.enter_context(ExitStack())
        buffer, _ = local.enter_context(cuda_ipc_buffer(dev, handle=handle, size_bytes=buffer_bytes))
        if buffer is not None:
            events = torch.get_device_module(dev).Event
            try:
                with _cuda_device_context(dev):
                    received = events.from_ipc_handle(dev, token)
                    sent = events(interprocess=True)
                    reply = sent.ipc_handle()
            except RuntimeError as exc:
                logger.warning("Could not import CUDA IPC events, using EC: %s", exc)
            else:
                return cls(buffer, sent, received), reply
        local.close()
        return None, None


class EncoderChannel:
    """An ordered request/reply channel with independent timeout and slot ownership.

    Host-side EC fallback currently consumes ``ECExampleConnector`` batches from
    ``directory`` when CUDA IPC is disabled or an output exceeds the IPC slot.
    """

    def __init__(self, sock: socket.socket, directory: str, timeout_s: float = DEFAULT_RPC_TIMEOUT_S):
        self.timeout_s = timeout_s
        self.sock = sock
        self.lock = threading.Lock()
        self.consumer = create_ec_connector(directory, "ec_consumer")
        self.directory = directory
        self.slot: IpcSlot | None = None

    def exchange(self, message: object, *, one_way: bool = False):
        deadline = time.monotonic() + (min(RELEASE_TIMEOUT_S, self.timeout_s) if one_way else self.timeout_s)
        send_message(self.sock, message, deadline)
        if one_way:
            return None
        ok, result = receive_message(self.sock, deadline)
        if self.slot is not None and self.slot.stream is not None:
            self.slot.received.wait(self.slot.stream)
        if not ok:
            logger.error("Encoder request failed:\n%s", result)
            raise EncoderBatchRejectedError("Encoder request failed")
        return result

    def call(
        self,
        operation: str,
        payload,
        *,
        prepare_ipc: Callable[[str, Any], IpcInputs | None] | None = None,
    ):
        with self.lock:
            if self.sock.fileno() < 0:
                raise OSError("Encoder channel is closed")
            slot = self.slot
            if slot is not None and slot.stream is not None:
                with slot.stream:
                    inputs = prepare_ipc(operation, payload) if prepare_ipc is not None else None
                    if inputs is not None:
                        if slot.host_stage is not None:
                            slot.sent.synchronize()
                        descriptor = stage_tensors(inputs.tensors, slot.buffer, slot.host_stage)
                        if descriptor is not None:
                            operation, payload = inputs.operation, (*descriptor, *inputs.metadata)
                            logger.info_once("Encoder sending %s inputs via CUDA IPC", operation)
                    slot.sent.record()
            spans = _dispatch_spans.get()
            if spans is None:
                result = self.exchange((operation, payload))
            else:
                result, intervals = self.exchange((operation, payload, True))
                spans.extend((start, end) for start, end in intervals)
            if slot is None or slot.stream is None or not isinstance(result[0], dict):
                return consume_embeddings(self.consumer, self.directory, result)
            owner = torch.accelerator.current_stream(slot.buffer.device)
            with slot.stream:
                output = consume_embeddings(self.consumer, self.directory, result, slot.buffer, record_stream=owner)
            owner.wait_stream(slot.stream)
            return output
