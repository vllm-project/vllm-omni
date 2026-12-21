# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""One single-host MiniCPM-o duplex E worker and its combined P/D consumer.

The foreground and speculative vision channels have independent CUDA IPC
slots. Each side records a completion event before handing a slot to its
peer. The receiving stream waits on the GPU, keeping the host free.
"""

from __future__ import annotations

import json
import os
import select
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import weakref
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass, field
from math import prod
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import torch
from safetensors import SafetensorError, safe_open
from torch.utils._pytree import tree_flatten, tree_map_only, tree_unflatten, treespec_dumps, treespec_loads
from transformers import BatchFeature
from transformers.utils import SAFE_WEIGHTS_INDEX_NAME, SAFE_WEIGHTS_NAME
from vllm.config import CompilationConfig, ECTransferConfig, MultiModalConfig
from vllm.distributed.ec_transfer.ec_connector.base import ECConnectorRole
from vllm.distributed.ec_transfer.ec_connector.example_connector import (
    ECExampleConnectorMetadata,
    MMMeta,
)
from vllm.distributed.ec_transfer.ec_connector.factory import ECConnectorFactory
from vllm.logger import init_logger
from vllm.utils.platform_utils import cuda_get_device_properties

from vllm_omni.distributed.omni_connectors.utils.serialization import OmniMsgpackDecoder, OmniMsgpackEncoder

from .stage0 import EncoderRequestError, MiniCPMO45Stage0DuplexRuntime, _MiniCPMO45AudioEncodeRequest

logger = init_logger(__name__)


@dataclass
class _EncoderSettings:
    model_path: str
    revision: str | None
    cache_dir: str | None
    storage: str
    hf_config: dict
    vision_attention: str | None
    audio_attention: str | None
    dtype: str
    eager: bool
    sessions: int
    image_limit: int
    extra: dict | None
    device_index: int


def _check_socket_directory(path: Path) -> None:
    parent = path.parent.stat()
    if parent.st_uid != os.getuid() or parent.st_mode & 0o077:
        raise ValueError("Use a private encoder socket directory owned by the current user (mode 0700)")


def _connector(directory, role):
    transfer = ECTransferConfig(
        ec_connector="ECExampleConnector", ec_role=role, ec_connector_extra_config={"shared_storage_path": directory}
    )
    config = SimpleNamespace(model_config=None, ec_transfer_config=transfer)
    return ECConnectorFactory.create_connector(config, ECConnectorRole.WORKER)


_encoder = OmniMsgpackEncoder()
_decoder = OmniMsgpackDecoder()


_DEFAULT_ENCODER_TOKEN_BUDGET = 16384
_RPC_TIMEOUT_S = 600
_RELEASE_TIMEOUT_S = 1


def _set_remaining_timeout(channel: socket.socket, deadline: float | None) -> None:
    if deadline is not None:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("MiniCPM-o encoder RPC timed out")
        channel.settimeout(remaining)


def _send(channel: socket.socket, value: object, deadline: float | None = None) -> None:
    data = _encoder.encode(value)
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

    size = int.from_bytes(read_exactly(4), "big")
    return _decoder.decode(read_exactly(size))


_IPC_BUFFER_BYTES = 16 * 1024 * 1024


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


def _stage_vision_inputs(frames, buffer):
    """Copy host patches into the idle output slot before handing it to the encoder."""
    pixels, layout = tree_flatten([frame["pixel_values"] for frame in frames])
    if not pixels or not all(isinstance(t, torch.Tensor) and t.device.type == "cpu" for t in pixels):
        return None
    dtype = pixels[0].dtype
    if any(t.dtype != dtype for t in pixels) or sum(t.nbytes for t in pixels) > buffer.numel():
        return None
    shapes = [t.shape for t in pixels]
    sizes = [t.numel() for t in pixels]
    views = buffer.view(dtype)[: sum(sizes)].split(sizes)
    for view, pixel in zip(views, pixels, strict=True):
        view.view(pixel.shape).copy_(pixel, non_blocking=True)
    return str(dtype).removeprefix("torch."), shapes, treespec_dumps(layout), [f["tgt_sizes"] for f in frames]


def _mapped_vision_inputs(descriptor, buffer):
    dtype, shapes, layout, targets = descriptor
    sizes = [prod(shape) for shape in shapes]
    views = buffer.view(getattr(torch, dtype))[: sum(sizes)].split(sizes)
    pixels = tree_unflatten([v.view(s) for v, s in zip(views, shapes, strict=True)], treespec_loads(layout))
    return [{"pixel_values": p, "tgt_sizes": t} for p, t in zip(pixels, targets, strict=True)]


def _audio_rows(features):
    return (features["audio_features"].shape[-1] + 3) // 4


def _publish(connector, output, ipc_buffer=None):
    leaves, layout = tree_flatten(output)
    layout = treespec_dumps(layout)
    tensors = [t for t in leaves if t is not None]
    if not tensors:
        return None, layout, [None] * len(leaves)
    rows = [None if t is None else t.shape[0] for t in leaves]
    first = tensors[0]
    if (
        ipc_buffer is not None
        and (nbytes := sum(t.nbytes for t in tensors)) <= ipc_buffer.numel()
        and all(t.dtype == first.dtype and t.device == ipc_buffer.device for t in tensors)
    ):
        shape = (sum(t.shape[0] for t in tensors), *first.shape[1:])
        packed = ipc_buffer[:nbytes].view(first.dtype).view(shape)
        torch.cat(tensors, out=packed)
        return {"dtype": str(first.dtype).removeprefix("torch."), "shape": shape}, layout, rows
    packed = torch.cat(tensors).contiguous()
    if connector is None:
        return packed, layout, rows
    key = uuid4().hex
    try:
        connector.save_caches({key: packed}, key)
    except BaseException:
        shutil.rmtree(Path(connector._storage_path) / key, ignore_errors=True)
        raise
    return key, layout, rows


def _consume(connector, directory, descriptor, ipc_buffer=None, *, device=None):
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
    elif isinstance(location, torch.Tensor):
        packed = location.to(device)
    else:
        packed = _load_ec_batch(connector, directory, location, rows)
    pieces = iter(packed.split([r for r in rows if r is not None]))
    return tree_unflatten([None if r is None else next(pieces) for r in rows], layout)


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
        shutil.rmtree(Path(directory) / key, ignore_errors=True)


@dataclass
class _IpcSlot:
    """One writer at a time. A socket handoff always follows an event record."""

    buffer: torch.Tensor
    sent: torch.cuda.Event
    received: torch.cuda.Event
    stream: torch.Stream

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
                    local.callback(stream.synchronize)
                    return cls(buffer, sent, received, stream)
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
                stream = torch.accelerator.current_stream(buffer.device)
                local.callback(stream.synchronize)
                return cls(buffer, sent, received, stream), reply
        local.close()
        return None, None


class _Channel:
    """An ordered request/reply channel with independent timeout and slot ownership."""

    def __init__(self, sock: socket.socket, directory: str):
        self.sock = sock
        self.lock = threading.RLock()
        self.consumer = _connector(directory, "ec_consumer")
        self.directory = directory
        self.slot: _IpcSlot | None = None

    def exchange(self, message: object, *, one_way: bool = False):
        deadline = time.monotonic() + (_RELEASE_TIMEOUT_S if one_way else _RPC_TIMEOUT_S)
        _send(self.sock, message, deadline)
        if one_way:
            return None
        ok, result = _receive(self.sock, deadline)
        if self.slot is not None:
            self.slot.received.wait(self.slot.stream)
        if not ok:
            logger.error("MiniCPM-o encoder request failed:\n%s", result)
            raise EncoderRequestError("MiniCPM-o encoder request failed")
        return result

    def call(self, operation, payload, device):
        with self.lock:
            if self.sock.fileno() < 0:
                raise OSError("MiniCPM-o encoder channel is closed")
            slot = self.slot
            if slot is not None:
                with slot.stream:
                    if operation == "vision":
                        descriptor = _stage_vision_inputs(payload, slot.buffer)
                        if descriptor is not None:
                            operation, payload = "vision_ipc", descriptor
                            logger.info_once("MiniCPM-o encoder sending vision patches via CUDA IPC")
                    slot.sent.record()
            result = self.exchange((operation, payload))
            if slot is None or not isinstance(result[0], dict):
                return _consume(self.consumer, self.directory, result, device=device)
            owner = torch.accelerator.current_stream(slot.buffer.device)
            with slot.stream:
                output = _consume(self.consumer, self.directory, result, slot.buffer)
            owner.wait_stream(slot.stream)
            for tensor in tree_flatten(output)[0]:
                if tensor is not None:
                    tensor.record_stream(owner)
            return output


def _close_worker(channels, process, resources):
    """Unblock both readers and drain all slot users before unmapping either buffer."""
    for channel in channels:
        with suppress(OSError):
            channel.sock.shutdown(socket.SHUT_RDWR)
    for channel in channels:
        with channel.lock:
            channel.sock.close()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
    finally:
        resources.close()


def _ec_temp_dir():
    try:
        return tempfile.TemporaryDirectory(prefix="minicpmo-ec-", dir="/dev/shm")
    except OSError as exc:
        logger.warning("MiniCPM-o encoder falling back from /dev/shm to system temp dir: %s", exc)
        return tempfile.TemporaryDirectory(prefix="minicpmo-ec-")


@dataclass
class _PendingFrame:
    frame: BatchFeature | dict
    discarded: threading.Event
    ready: torch.Event | None = None
    result: Future[list[torch.Tensor] | None] = field(default_factory=Future)


class _EarlyVisionRuntime(MiniCPMO45Stage0DuplexRuntime):
    """Run stateless packed vision early on a dedicated stream in the Thinker context."""

    _reuse_running_vision = True

    def _init_vision(self, dtype: torch.dtype, *, background: bool = True) -> None:
        self._vision_queue: list[_PendingFrame] = []
        self._vision_queue_lock = threading.Lock()
        self._vision_lock = threading.Lock()
        self._vision_executor: ThreadPoolExecutor | None = None
        if dtype == torch.bfloat16:
            from .vision_bf16 import BF16VisionFrameProcessor

            self._bf16_vision_processor = BF16VisionFrameProcessor.try_create(self.processor)
        if background and self._vision_prefetch_workers and getattr(self.thinker, "vision_packed_encode", False):
            self._vision_stream = torch.Stream(device=self.device)
            self._vision_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="minicpmo-vision")
            weakref.finalize(self, self._vision_executor.shutdown, wait=False)

    def _prepare_early_vision_payload(self, frames, discarded):
        """Overlap stateless vision with the Thinker, keeping audio history on the scheduled path."""
        processed = super()._prepare_early_vision_payload(frames, discarded)
        if not processed or discarded.is_set() or self._vision_executor is None:
            return processed
        with self._vision_queue_lock:
            if len(self._vision_queue) + len(processed) > self._vision_prefetch_chunk_size():
                return processed
            if not self._vision_queue:
                try:
                    self._vision_executor.submit(self._encode_queued_frames)
                except (RuntimeError, OSError):
                    return processed
            pending = [_PendingFrame(frame, discarded) for frame in processed]
            self._vision_queue.extend(pending)
            return pending

    @torch.inference_mode()
    def _encode_queued_frames(self):
        with self._vision_queue_lock:
            queued, self._vision_queue = self._vision_queue, []
        active = [item for item in queued if not item.discarded.is_set() and item.result.set_running_or_notify_cancel()]
        if not active:
            return
        try:
            with self._vision_lock, self._vision_stream:
                encoded = self._encode_frames([item.frame for item in active], early=True)
                ready = self._vision_stream.record_event()
            if encoded is not None and len(encoded) != len(active):
                raise EncoderRequestError("MiniCPM-o encoder returned an incomplete vision batch")
        except EncoderRequestError:
            ready = encoded = None
        except Exception as exc:
            for item in active:
                item.result.set_exception(exc)
            return
        for item, blocks in zip(active, encoded or [None] * len(active), strict=True):
            item.ready = ready
            item.result.set_result(blocks)

    def _encode_processed_vision_batch(self, processed):
        """Claim queued misses for this step and merge completed frames in append order."""
        slots = []
        missing = []
        for item in processed:
            blocks = None
            if isinstance(item, _PendingFrame):
                if not item.result.cancel():
                    blocks = item.result.result()
                    if blocks and item.ready is not None:
                        item.ready.wait()
                item = item.frame
            if blocks is None:
                missing.append(item)
            else:
                logger.info_once("MiniCPM-o reused early vision embeddings")
                for block in blocks:
                    block.record_stream(torch.accelerator.current_stream(block.device))
            slots.append(blocks)
        if not missing:
            return slots
        encoded = self._encode_frames(missing)
        if encoded is None or len(encoded) != len(missing):
            return None
        results = iter(encoded)
        return [next(results) if blocks is None else blocks for blocks in slots]


class StreamEncoderRuntime(_EarlyVisionRuntime):
    """Protect the stream context stack and resampler cache across duplex, chat and profiling."""

    def __init__(self, stage_model, **kwargs):
        super().__init__(stage_model, **kwargs)
        self._init_vision(stage_model.vllm_config.model_config.dtype)

    def _encode_frames(self, processed, *, early=False):
        if self._vision_executor is None or early:
            return MiniCPMO45Stage0DuplexRuntime._encode_processed_vision_batch(self, processed)
        with self._vision_lock:
            owner = torch.accelerator.current_stream(self.device)
            with self._vision_stream:
                blocks = MiniCPMO45Stage0DuplexRuntime._encode_processed_vision_batch(self, processed)
            if blocks:
                owner.wait_stream(self._vision_stream)
                for frame in blocks:
                    for block in frame:
                        block.record_stream(owner)
            return blocks

    def multimodal_embeddings(self, inputs):
        if self._vision_executor is None:
            return self.thinker.get_multimodal_embeddings(**inputs)
        with self._vision_lock:
            owner = torch.accelerator.current_stream(self.device)
            owner.wait_stream(self._vision_stream)
            try:
                return self.thinker.get_multimodal_embeddings(**inputs)
            finally:
                self._vision_stream.wait_stream(owner)


class _EncoderRPC(_EarlyVisionRuntime):
    def build_audio_cuda_graph(self):
        return self._audio_graph

    def batches_audio_encoder(self):
        return self._batch_audio

    def _stage_audio_embeddings_batch(self, requests, *, streams=None):
        units = [
            (
                None if r.state is None else r.state.session_id,
                int(getattr(r.batch_feature, "chunk_idx", 0)),
                {k: r.batch_feature[k] for k in ("audio_features", "audio_feature_lens")},
            )
            for r in requests
        ]
        return self._call("audio", units)

    def _stage_audio_embeddings(self, batch_feature, *, state=None):
        return self._stage_audio_embeddings_batch([_MiniCPMO45AudioEncodeRequest(batch_feature, state)])[0]

    def _stage_ref_audio_embeddings(self, ref_audio, *, state=None):
        return self._call("reference", ref_audio)

    def _encode_frames(self, processed, *, early=False):
        frames = [{k: frame[k] for k in ("pixel_values", "tgt_sizes")} for frame in processed]
        return self._call("vision", frames, early=early)

    def multimodal_embeddings(self, inputs):
        return self._call("multimodal", inputs)


class EncoderConsumerRuntime(_EncoderRPC):
    def __init__(self, stage_model, **kwargs):
        from vllm.platforms import current_platform

        from vllm_omni.platforms import current_omni_platform

        super().__init__(stage_model, **kwargs)
        resources = ExitStack()
        directory = resources.enter_context(_ec_temp_dir())
        self._vision_executor = None
        main, child = socket.socketpair()
        early, child_early = socket.socketpair()
        self._main = _Channel(main, directory)
        self._early = _Channel(early, directory)
        with child, child_early:
            fds = (child.fileno(), child_early.fileno())
            self._process = subprocess.Popen([sys.executable, "-m", __name__, *map(str, fds)], pass_fds=fds)
        self._finalize = weakref.finalize(self, _close_worker, (self._main, self._early), self._process, resources)
        try:
            mc = stage_model.vllm_config.model_config
            device_index = current_platform.current_device()
            config = self.thinker.config
            self._batch_audio, self._audio_graph, producer_gpu = self._main.exchange(
                _EncoderSettings(
                    model_path=self.model_path,
                    revision=mc.revision,
                    cache_dir=stage_model.vllm_config.load_config.download_dir,
                    storage=directory,
                    hf_config=config.to_dict(),
                    vision_attention=getattr(mc, "_attn_implementation", None)
                    or config.vision_config._attn_implementation,
                    audio_attention=config.audio_config._attn_implementation,
                    dtype=str(mc.dtype).removeprefix("torch."),
                    eager=mc.enforce_eager,
                    sessions=self.thinker._duplex_max_sessions,
                    image_limit=mc.multimodal_config.get_limit_per_prompt("image"),
                    extra=stage_model.vllm_config.additional_config,
                    device_index=device_index,
                ),
            )
            gpu = str(cuda_get_device_properties(device_index, ("uuid",), init_cuda=True)[0])
            if gpu != producer_gpu:
                raise RuntimeError(f"MiniCPM-o encoder and PD must share a GPU: {producer_gpu} vs {gpu}")
            device = torch.device(current_omni_platform.device_type, device_index)
            self._main.slot = _IpcSlot.open(resources, device, self._main.exchange)
            if self._main.slot is not None:
                logger.info("MiniCPM-o encoder using CUDA IPC for embedding batches")
                if self._vision_prefetch_workers and self.thinker.vision_packed_encode:
                    self._early.slot = _IpcSlot.open(resources, device, self._early.exchange)
                self._init_vision(mc.dtype, background=self._early.slot is not None)
            free_mem, total_mem = current_omni_platform.get_device_memory(device)
            logger.info(
                "MiniCPM-o EC consumer pid=%d connected to encoder producer pid=%d GPU=%s (free %.2f / %.2f GiB)",
                os.getpid(),
                self._process.pid,
                gpu,
                free_mem / (1024**3),
                total_mem / (1024**3),
            )
        except BaseException:
            self.close()
            raise

    def close(self):
        self._finalize()

    def _call(self, operation, payload, *, early=False):
        channel = self._early if early else self._main
        try:
            return channel.call(operation, payload, self.device)
        except (OSError, EOFError):
            self.close()
            raise

    def release_encoder_state(self, session_id):
        try:
            with self._main.lock:
                if self._main.sock.fileno() >= 0:
                    self._main.exchange(("release", session_id), one_way=True)
        except OSError:
            self.close()
            logger.warning("Failed to release MiniCPM-o encoder state for session %s", session_id, exc_info=True)


class _ProducerRuntime(MiniCPMO45Stage0DuplexRuntime):
    def _token_embedding_dtype(self):
        return next(self.thinker.parameters()).dtype

    def dispatch(self, operation, payload):
        if operation == "audio":
            created = set()
            for session_id, idx, _ in payload:
                if session_id is None:
                    continue
                if idx == 0:
                    created.add(session_id)
                elif session_id not in self.sessions and session_id not in created:
                    raise KeyError(session_id)
            requests = []
            for session_id, idx, features in payload:
                state = None
                if session_id is not None:
                    if idx == 0:
                        self.sessions[session_id] = SimpleNamespace(audio_past_key_values=None)
                    state = self.sessions[session_id]
                feature = BatchFeature(features)
                feature.chunk_idx = idx
                requests.append(_MiniCPMO45AudioEncodeRequest(feature, state))
            return self._stage_audio_embeddings_batch(requests)
        if operation == "vision":
            return self._encode_processed_vision_batch(payload)
        if operation == "reference":
            return self._stage_ref_audio_embeddings(payload)
        if operation == "multimodal":
            inputs = tree_map_only(torch.Tensor, lambda t: t.to(self.device), payload)
            return self.thinker.get_multimodal_embeddings(**inputs)
        raise ValueError(f"Unknown duplex encoder operation {operation!r}")


def _weights(model_path, revision=None, cache_dir=None):
    from vllm.model_executor.model_loader.weight_utils import download_weights_from_hf

    root = Path(model_path)
    if not root.is_dir():
        root = Path(
            download_weights_from_hf(model_path, cache_dir, ["*.safetensors", "*.safetensors.index.json"], revision)
        )
    index = root / SAFE_WEIGHTS_INDEX_NAME
    prefixes = ("apm.", "audio_projection_layer.", "vpm.", "resampler.")
    if index.exists():
        weight_map = json.loads(index.read_text())["weight_map"]
        shards = sorted({shard for name, shard in weight_map.items() if name.startswith(prefixes)})
    else:
        shards = [SAFE_WEIGHTS_NAME]
    for shard in shards:
        with safe_open(root / shard, framework="pt", device="cpu") as handle:
            for name in handle.keys():
                if name.startswith(prefixes):
                    yield name, handle.get_tensor(name)


def _serve(channel, early, *, device=None):
    from vllm.platforms import current_platform

    from vllm_omni.platforms import current_omni_platform

    from ..minicpmo_4_5_omni_llm import MiniCPMO45OmniLLMForConditionalGeneration, MiniCPMOConfig

    settings = _EncoderSettings(**_receive(channel))
    if device is None:
        device = f"{current_omni_platform.device_type}:{settings.device_index}"
        current_platform.set_device(torch.device(device))
    dtype = getattr(torch, settings.dtype)
    config = MiniCPMOConfig.from_dict(settings.hf_config)
    config.vision_config._attn_implementation = settings.vision_attention
    config.audio_config._attn_implementation = settings.audio_attention
    mc = SimpleNamespace(
        hf_config=config,
        dtype=dtype,
        enforce_eager=settings.eager,
        multimodal_config=MultiModalConfig(limit_per_prompt={"image": settings.image_limit}),
        duplex_max_sessions=settings.sessions,
        session_mode="duplex",
    )
    vc = SimpleNamespace(
        model_config=mc,
        additional_config=settings.extra,
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
        compilation_config=CompilationConfig(),
    )
    from vllm.utils.torch_utils import set_default_torch_dtype

    with set_default_torch_dtype(dtype), torch.device(device):
        model = MiniCPMO45OmniLLMForConditionalGeneration(vllm_config=vc, encoder_only=True)
    loaded = model.load_weights(_weights(settings.model_path, settings.revision, settings.cache_dir))
    missing = set(dict(model.named_parameters())) - loaded
    if missing:
        raise ValueError(f"Missing MiniCPM-o encoder parameters: {sorted(missing)}")
    model.eval()
    runtime = _ProducerRuntime(model, model_path=settings.model_path, device=device)
    connector = _connector(settings.storage, "ec_producer")
    graph = runtime.build_audio_cuda_graph()
    gpu = (
        str(cuda_get_device_properties(settings.device_index, ("uuid",), init_cuda=True)[0])
        if torch.device(device).type == "cuda"
        else None
    )
    _send(channel, (True, (runtime.batches_audio_encoder(), graph, gpu)))
    _serve_loop(channel, runtime, connector, device, early)


def _serve_loop(channel, runtime, connector, device, early=None):
    with ExitStack() as resources:
        slots = {}
        seen = set()
        while True:
            peer = channel if early is None else select.select([channel, early], [], [])[0][0]
            operation, payload = _receive(peer)
            if operation == "open_ipc":
                slots[peer], handle = _IpcSlot.accept(resources, device, payload)
                _send(peer, (True, handle))
                continue
            if operation == "release":
                runtime.sessions.pop(payload, None)
                continue
            if operation not in seen:
                logger.info("MiniCPM-o EC producer pid=%d serving %s", os.getpid(), operation)
                seen.add(operation)
            slot = slots.get(peer)
            buffer = slot.buffer if slot else None
            if slot:
                slot.received.wait()
            try:
                if operation == "vision_ipc":
                    operation, payload = "vision", _mapped_vision_inputs(payload, buffer)
                output = runtime.dispatch(operation, payload)
                result = _publish(None if operation == "multimodal" else connector, output, buffer)
                reply = (True, result)
            except (KeyError, ValueError, OSError, SafetensorError, torch.OutOfMemoryError):
                if operation == "audio":
                    for session_id, _, _ in payload:
                        runtime.sessions.pop(session_id, None)
                reply = (False, traceback.format_exc())
            if slot:
                slot.sent.record()
            _send(peer, reply)


if __name__ == "__main__":
    with socket.socket(fileno=int(sys.argv[1])) as channel, socket.socket(fileno=int(sys.argv[2])) as early:
        with torch.inference_mode():
            try:
                _serve(channel, early)
            except (EOFError, BrokenPipeError, ConnectionResetError):
                pass
