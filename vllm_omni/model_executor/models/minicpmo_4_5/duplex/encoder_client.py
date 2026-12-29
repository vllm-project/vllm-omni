# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Stage 0 routing for independently launched MiniCPM-o encoder engines."""

from __future__ import annotations

import json
import math
import os
import socket
import subprocess
import sys
import threading
import time
import weakref
import zlib
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock

import numpy as np
import torch
from torch.utils._pytree import tree_flatten, tree_unflatten
from transformers import BatchFeature
from vllm.logger import init_logger

from vllm_omni.core.sched.duplex_stage_work import DuplexInputWork, duplex_input_work

from .encoder_transport import (
    _DEFAULT_ENCODER_TOKEN_BUDGET,
    _RPC_TIMEOUT_S,
    EncoderBatchRejectedError,
    _audio_rows,
    _capture_encoder_work,
    _Channel,
    _check_socket_directory,
    _encoder_revision,
    _IpcSlot,
    _receive,
)
from .policy import INTERRUPTION_KEY
from .stage0 import (
    EncoderRequestError,
    MiniCPMO45Stage0DuplexRuntime,
    _MiniCPMO45Stage0SessionState,
)

logger = init_logger(__name__)

_STARTUP_TIMEOUT_S = 600
_FAILOVER_COOLDOWN_S = 1.0
_IPC_REOPEN_BUDGET = 1


def validate_encoder_config(config) -> None:
    if not isinstance(config, dict):
        raise ValueError("duplex_encoder_config must be an object")
    allowed = {"max_num_seqs", "max_num_batched_tokens", "gpu_memory_utilization", "ec_transfer_config"}
    if unknown := config.keys() - allowed:
        raise ValueError(f"Unsupported duplex_encoder_config options: {sorted(unknown)}")
    for key in ("max_num_seqs", "max_num_batched_tokens"):
        if key in config and (type(config[key]) is not int or config[key] <= 0):
            raise ValueError(f"duplex_encoder_config.{key} must be a positive integer")
    if "gpu_memory_utilization" in config:
        fraction = config["gpu_memory_utilization"]
        if type(fraction) not in (int, float) or not 0 < fraction <= 1:
            raise ValueError("duplex_encoder_config.gpu_memory_utilization must be in (0, 1]")
    if "ec_transfer_config" in config and not isinstance(config["ec_transfer_config"], dict):
        raise ValueError("duplex_encoder_config.ec_transfer_config must be an object")


@contextmanager
def _local_encoder(mc, config):
    """Start a native encoder on the Thinker's GPU and own it for the PD lifetime."""
    from vllm.platforms import current_platform
    from vllm.utils.platform_utils import cuda_get_device_properties

    device = current_platform.current_device()
    gpu = str(cuda_get_device_properties(device, ("uuid",), init_cuda=True)[0])
    env = os.environ.copy()
    key = current_platform.device_control_env_var
    visible = [item.strip() for item in env.get(key, "").split(",") if item.strip()]
    if visible:
        if not 0 <= device < len(visible):
            raise RuntimeError(f"Device index {device} out of range for {key}={env[key]!r}")
        env[key] = visible[device]
    else:
        env[key] = str(device)
    command = [
        sys.executable,
        "-m",
        f"{__package__}.encoder_engine",
        "--model",
        mc.model,
        "--dtype",
        str(mc.dtype).removeprefix("torch."),
    ]
    if mc.trust_remote_code:
        command.append("--trust-remote-code")
    if revision := _encoder_revision(mc.revision):
        command.extend(["--revision", revision])
    for name, value in config.items():
        command.append(f"--{name.replace('_', '-')}={json.dumps(value)}")
    owner, child = socket.socketpair()
    with owner, child:
        fd = child.fileno()
        command.extend(["--control-fd", str(fd)])
        with subprocess.Popen(command, pass_fds=(fd,), env=env) as process:
            child.close()
            try:
                owner.settimeout(_STARTUP_TIMEOUT_S)
                try:
                    path, encoder_gpu = _receive(owner)
                except EOFError as exc:
                    raise RuntimeError("MiniCPM-o encoder exited before startup, check its logs") from exc
                if encoder_gpu != gpu:
                    raise RuntimeError(f"Encoder and PD must share a GPU: {encoder_gpu} vs {gpu}")
                logger.info("MiniCPM-o colocated encoder pid=%d GPU=%s options=%s", process.pid, gpu, sorted(config))
                yield path
            finally:
                owner.close()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()


def _connect(path: str, mc, resources: ExitStack, timeout_s: float = _RPC_TIMEOUT_S) -> tuple[_Channel, bool]:
    _check_socket_directory(Path(path))
    sock = resources.enter_context(socket.socket(socket.AF_UNIX, socket.SOCK_STREAM))
    deadline = time.monotonic() + timeout_s
    sock.settimeout(timeout_s)
    sock.connect(path)
    model, revision, dtype, directory, batch_audio = _receive(sock, deadline)
    if (model, revision, dtype) != (mc.model, _encoder_revision(mc.revision), str(mc.dtype)):
        raise ValueError(f"Encoder at {path} and Thinker must use the same model, revision and dtype")
    return _Channel(sock, directory, timeout_s), batch_audio


class _Endpoint:
    """Reconnect only this socket, without replaying an ambiguous stateful request."""

    _ipc_target: tuple[ExitStack, torch.device] | None = None
    _ipc_reopens_remaining: int = _IPC_REOPEN_BUDGET

    def __init__(self, path, mc, timeout_s: float = _RPC_TIMEOUT_S):
        self.timeout_s = timeout_s
        self.path = path
        self.mc = mc
        self.lock = Lock()
        self.closed = False
        self.retry_after = 0.0
        self.channel: _Channel | None = None
        self._ipc_target: tuple[ExitStack, torch.device] | None = None
        self._ipc_reopens_remaining = _IPC_REOPEN_BUDGET
        self.batch_audio = self._open()

    def _open(self, *, restore_ipc: bool = False):
        with ExitStack() as resources:
            channel, batch_audio = _connect(self.path, self.mc, resources, self.timeout_s)
            self.resources = resources.pop_all()
            self.channel = channel
            self.retry_after = 0.0
        if restore_ipc and self._ipc_target is not None:
            if self._ipc_reopens_remaining > 0:
                self._ipc_reopens_remaining -= 1
                reopened = self.enable_ipc(*self._ipc_target)
                return batch_audio if reopened is None else reopened
            self._ipc_target = None
            logger.warning("MiniCPM-o encoder reconnected with host EC after repeated IPC disconnects")
        return batch_audio

    def enable_ipc(self, resources: ExitStack, device: torch.device) -> bool | None:
        """The exporter must outlive the encoder, including during teardown."""
        assert self.channel is not None
        try:
            self.channel.slot = _IpcSlot.open(resources, device, self.channel.exchange)
        except (OSError, EOFError, RuntimeError) as exc:
            self._ipc_target = None
            self._disconnect()
            batch_audio = self._open()
            logger.warning("MiniCPM-o IPC handshake failed, reconnected with host EC: %s", exc)
            return batch_audio
        if self.channel.slot is not None:
            self._ipc_target = (resources, device)
            logger.info("MiniCPM-o native encoder using CUDA IPC for embedding batches")
        else:
            self._ipc_target = None
        return None

    def _disconnect(self):
        self.channel = None
        self.resources.close()

    def interrupt(self):
        self.closed = True
        channel = self.channel
        if channel is not None:
            with suppress(OSError):
                channel.sock.shutdown(socket.SHUT_RDWR)

    def close(self):
        self.interrupt()
        with self.lock:
            self._disconnect()

    def call(self, operation, payload):
        with self.lock:
            if self.closed:
                raise OSError("MiniCPM-o encoder endpoint is closed")
            try:
                if self.channel is None and self._open(restore_ipc=True) != self.batch_audio:
                    self._disconnect()
                    raise ValueError("MiniCPM-o encoder batching changed, restart the PD service")
                if self.closed:
                    self._disconnect()
                    raise OSError("MiniCPM-o encoder endpoint is closed")
                assert self.channel is not None
                return self.channel.call(operation, payload)
            except (OSError, EOFError):
                self._disconnect()
                self.retry_after = time.monotonic() + _FAILOVER_COOLDOWN_S
                raise

    def release(self, session_id):
        with self.lock:
            if self.channel is None:
                return
            try:
                self.channel.exchange(("release", session_id), one_way=True)
            except OSError:
                self._disconnect()
                self.retry_after = time.monotonic() + _FAILOVER_COOLDOWN_S
                logger.warning("MiniCPM-o encoder release failed for %s", session_id, exc_info=True)


@dataclass
class _PendingFrame:
    frame: BatchFeature | dict
    discarded: threading.Event
    ready: torch.Event | None = None
    result: Future[list[torch.Tensor] | None] = field(default_factory=Future)
    work: DuplexInputWork | None = None
    spans: list[tuple[int, int]] | None = None


@dataclass
class _PendingAudio:
    state: _MiniCPMO45Stage0SessionState
    identity: tuple[int | None, int]
    waveform: np.ndarray
    chunk: np.ndarray
    result: Future = field(default_factory=Future)
    work: DuplexInputWork | None = None
    spans: list[tuple[int, int]] | None = None


class ExternalEncoderRuntime(MiniCPMO45Stage0DuplexRuntime):
    """Route a session's ordered audio to one encoder and distribute stateless batches."""

    _reuse_running_vision = True
    _stateless_cursor: int = 0
    _prefetch_cursor: int = 0

    def __init__(self, stage_model, **kwargs):
        super().__init__(stage_model, **kwargs)
        vc = stage_model.vllm_config
        timeout_s = (getattr(vc, "additional_config", None) or {}).get("duplex_encoder_rpc_timeout_s", _RPC_TIMEOUT_S)
        if type(timeout_s) not in (int, float) or not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("duplex_encoder_rpc_timeout_s must be a finite positive number")
        self._tp = None
        if vc.parallel_config.tensor_parallel_size > 1:
            from vllm.distributed import get_tp_group

            self._tp = get_tp_group()
        self._main_channels = []
        self._early_channels = []
        self._batch_audio = True
        self._pending_audio: dict[str, _PendingAudio] = {}
        self._queued_audio: list[_PendingAudio] = []
        self._audio_executor: ThreadPoolExecutor | None = None
        self._replica_executor: ThreadPoolExecutor | None = None
        self._audio_releases: dict[str, Future] = {}
        self._release_lock = Lock()
        self.pipelines_audio = (
            not self.thinker.encoder_endpoints and self._tp is None and torch.device(self.device).type == "cuda"
        )
        with ExitStack() as resources:
            error = None
            try:
                if self._tp is None or self._tp.is_first_rank:
                    endpoints = self.thinker.encoder_endpoints
                    ipc = None
                    if not endpoints:
                        if "ec_transfer_config" not in self.thinker.encoder_config:
                            ipc = resources.enter_context(ExitStack())
                        endpoints = (
                            resources.enter_context(_local_encoder(vc.model_config, self.thinker.encoder_config)),
                        )
                    for path in endpoints:
                        channel = _Endpoint(path, vc.model_config, timeout_s)
                        resources.callback(channel.close)
                        if ipc is not None:
                            reopened = channel.enable_ipc(ipc, torch.device(self.device))
                            if reopened is not None:
                                channel.batch_audio = reopened
                        self._main_channels.append(channel)
                        self._batch_audio &= channel.batch_audio
                        if self._tp is None and self._vision_prefetch_workers:
                            early = _Endpoint(path, vc.model_config, timeout_s)
                            resources.callback(early.close)
                            if ipc is not None:
                                reopened = early.enable_ipc(ipc, torch.device(self.device))
                                if reopened is not None:
                                    early.batch_audio = reopened
                            self._early_channels.append(early)
                        logger.info("MiniCPM-o PD connected to independent encoder engine at %s", path)
            except Exception as exc:
                if self._tp is None:
                    raise
                error = str(exc) or type(exc).__name__
            if self._tp is not None:
                error, self._batch_audio = self._tp.broadcast_object((error, self._batch_audio))
                if error is not None:
                    raise RuntimeError(f"MiniCPM-o encoder connection failed: {error}")
            self._stateless_cursor = 0
            self._prefetch_cursor = 0
            self._init_vision(vc.model_config.dtype, background=bool(self._early_channels), resources=resources)
            if self._tp is None and len(self._main_channels) > 1:
                dev = torch.device(self.device)
                if dev.type == "cuda":
                    device_index = dev.index if dev.index is not None else torch.accelerator.current_device_index()
                    replica_executor = ThreadPoolExecutor(
                        max_workers=len(self._main_channels),
                        thread_name_prefix="minicpmo-replica",
                        initializer=torch.accelerator.set_device_index,
                        initargs=(device_index,),
                    )
                else:
                    replica_executor = ThreadPoolExecutor(
                        max_workers=len(self._main_channels),
                        thread_name_prefix="minicpmo-replica",
                    )
                self._replica_executor = resources.enter_context(replica_executor)
            if self.pipelines_audio:
                self._audio_budget = self.thinker.encoder_config.get(
                    "max_num_batched_tokens", _DEFAULT_ENCODER_TOKEN_BUDGET
                )
                self._audio_stream = torch.Stream(device=self.device)
                self._audio_executor = resources.enter_context(
                    ThreadPoolExecutor(max_workers=1, thread_name_prefix="minicpmo-audio")
                )
            # Registered last so teardown interrupts blocked RPCs before joining
            # worker threads, stopping the encoder child, and freeing IPC memory.
            for endpoint in (*self._main_channels, *self._early_channels):
                resources.callback(endpoint.interrupt)
            self._finalize = weakref.finalize(self, resources.pop_all().close)

    def close(self):
        self._finalize()

    @staticmethod
    def _owner_index(session_id, count: int) -> int:
        if isinstance(session_id, int):
            return session_id % count
        return zlib.crc32(str(session_id).encode()) % count

    def _owner(self, session_id):
        return self._main_channels[self._owner_index(session_id, len(self._main_channels))]

    def _init_vision(self, dtype: torch.dtype, *, background: bool, resources: ExitStack) -> None:
        self._vision_queue: list[_PendingFrame] = []
        self._vision_queue_lock = Lock()
        self._vision_executor: ThreadPoolExecutor | None = None
        if dtype == torch.bfloat16:
            from .vision_bf16 import BF16VisionFrameProcessor

            self._bf16_vision_processor = BF16VisionFrameProcessor.try_create(self.processor)
        if background:
            self._vision_stream = torch.Stream(device=self.device)
            self._vision_executor = resources.enter_context(
                ThreadPoolExecutor(max_workers=1, thread_name_prefix="minicpmo-vision")
            )

    def _prepare_early_vision_payload(self, frames, discarded, work=None):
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
            pending = [_PendingFrame(frame, discarded, work=work) for frame in processed]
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
            with self._vision_stream, _capture_encoder_work(any(item.work is not None for item in active)) as spans:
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
            item.spans = spans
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
                    if blocks and item.work is not None and item.spans:
                        item.work.spans.update(item.spans)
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

    def build_audio_cuda_graph(self):
        return False

    def batches_audio_encoder(self):
        return self._batch_audio

    def _encode_audio_requests(self, requests):
        units = [
            (
                None if r.state is None else r.state.session_id,
                int(getattr(r.batch_feature, "chunk_idx", 0)),
                {k: r.batch_feature[k] for k in ("audio_features", "audio_feature_lens")},
            )
            for r in requests
        ]
        return self._call("audio", units)

    def _stage_audio_embeddings_batch(self, requests, *, streams=None):
        del streams
        endpoints = getattr(self.thinker, "encoder_endpoints", ())
        if len(endpoints) <= 1 or len(requests) <= 1:
            return self._encode_audio_requests(requests)
        groups: dict[int, list[int]] = {}
        for i, req in enumerate(requests):
            sid = None if req.state is None else req.state.session_id
            groups.setdefault(self._owner_index(sid, len(endpoints)), []).append(i)
        if len(groups) <= 1:
            return self._encode_audio_requests(requests)
        results: list[torch.Tensor | None] = [None] * len(requests)
        futures = {}
        if self._replica_executor is not None:
            for owner, indices in groups.items():
                futures[owner] = self._replica_executor.submit(
                    self._encode_audio_requests, [requests[i] for i in indices]
                )
        for owner, indices in groups.items():
            try:
                if owner in futures:
                    embeds = futures[owner].result()
                else:
                    embeds = self._encode_audio_requests([requests[i] for i in indices])
            except EncoderRequestError as exc:
                for i in indices:
                    if (state := requests[i].state) is not None:
                        state.encoder_error = str(exc)
                continue
            for i, embed in zip(indices, embeds, strict=True):
                results[i] = embed
        return results

    def _stage_ref_audio_embeddings(self, ref_audio, *, state=None):
        del state
        return self._call("reference", ref_audio)

    def _encode_frames(self, processed, *, early=False):
        frames = [{k: frame[k] for k in ("pixel_values", "tgt_sizes")} for frame in processed]
        return self._call("vision", frames, early=early)

    def multimodal_embeddings(self, inputs):
        return self._call("multimodal", inputs)

    def _route(self, operation, payload, early):
        if operation != "audio":
            pool = self._early_channels if early else self._main_channels
            if len(pool) == 1:
                return pool[0].call(operation, payload)
            if early:
                start = self._prefetch_cursor
                self._prefetch_cursor = (start + 1) % len(pool)
            else:
                start = self._stateless_cursor
                self._stateless_cursor = (start + 1) % len(pool)
            candidates = pool[start:] + pool[:start]
            now = time.monotonic()
            ordered = [ep for ep in candidates if now >= ep.retry_after] + [
                ep for ep in candidates if now < ep.retry_after
            ]
            for endpoint in ordered[:-1]:
                try:
                    return endpoint.call(operation, payload)
                except (OSError, EOFError):
                    continue
            return ordered[-1].call(operation, payload)
        # Only the foreground can start a session. A reused ID must follow
        # its old release on the wire, even if the endpoint is currently idle.
        for session_id, index, _ in payload:
            if index == 0:
                with self._release_lock:
                    release = self._audio_releases.get(session_id)
                if release is not None:
                    release.result()
        if not payload:
            return []
        return self._owner(payload[0][0]).call(operation, payload)

    def _call(self, operation, payload, *, early=False):
        group = self._tp
        packet = None
        if group is None or group.is_first_rank:
            try:
                result = self._route(operation, payload, early)
                if group is None:
                    return result
                leaves, spec = tree_flatten(result)
                packet = {"layout": spec, **{str(i): leaf for i, leaf in enumerate(leaves)}}
            except Exception as exc:
                if group is None:
                    if isinstance(exc, EncoderRequestError):
                        raise
                    if isinstance(exc, (OSError, EOFError, ValueError, RuntimeError)):
                        raise EncoderRequestError(str(exc) or type(exc).__name__) from exc
                    raise
                packet = {
                    "error": str(exc) or type(exc).__name__,
                    "rejected": isinstance(exc, EncoderBatchRejectedError),
                }
        packet = group.broadcast_tensor_dict(packet)
        if "error" in packet:
            error = EncoderBatchRejectedError if packet["rejected"] else EncoderRequestError
            raise error(packet["error"])
        spec = packet.pop("layout")
        return tree_unflatten([packet[str(i)] for i in range(len(packet))], spec)

    def _vision_status(self, key, frames) -> tuple[bool, bool]:
        """Return whether audio may start and whether vision needs no further deferral."""
        if not frames:
            return True, True
        if not isinstance(frames, list):
            return False, True
        with self._early_vision_frames_lock:
            pending = self._early_vision_frames.get(key)
        if pending is None or pending[0] != tuple(frames):
            return False, True
        work = pending[1]
        if not work.done():
            return False, False
        if work.cancelled() or work.exception() is not None:
            return False, True
        items = work.result()
        if not items:
            return False, True
        ready = True
        for item in items:
            if not isinstance(item, _PendingFrame) or item.discarded.is_set():
                return False, True
            if not item.result.done():
                ready = False
            elif item.result.cancelled() or item.result.exception() is not None or not item.result.result():
                return False, True
        return True, ready

    def input_ready(self, request_id, buffer):
        """Called on the scheduler thread only for applied updates with other PD work."""
        duplex = buffer.get("duplex")
        if not isinstance(duplex, dict) or duplex.get("data_plane") is not True:
            return True
        key = self._vision_prefetch_key(duplex)
        payload = duplex.get("payload")
        if key is None or not isinstance(payload, dict) or payload.get(INTERRUPTION_KEY):
            return True
        session_id, epoch, seq = key
        pending = self._pending_audio.get(session_id)
        if pending is not None and not pending.result.done():
            return False
        can_start, vision_ready = self._vision_status(key, payload.get("video_frames"))
        if pending is not None or not can_start:
            return vision_ready
        state = self.sessions.get(session_id)
        if (
            state is None
            or state.encoder_error
            or self._audio_executor is None
            or state.audio_encoder_chunk_idx == 0
            or state.streaming_processor is None
            or state.prepared_append_identity != (epoch, seq - 1)
            or state.attempted_append_identity != state.prepared_append_identity
            or self.stage_model._minicpmo45_duplex_request_session_map().get(request_id) != session_id
        ):
            return vision_ready
        try:
            waveform = self._decode_audio_payload(payload)
            size = self._streaming_chunk_size(state.streaming_processor)
        except (TypeError, ValueError):
            return vision_ready
        if not len(waveform) or len(state.audio_buffer) + len(waveform) < size:
            return vision_ready
        chunk = np.concatenate((state.audio_buffer, waveform))[:size]
        pending = _PendingAudio(state, (epoch, seq), waveform, chunk, work=duplex_input_work(buffer))
        self._pending_audio[session_id] = pending
        self._queued_audio.append(pending)
        return False

    def flush_encoder_inputs(self):
        """Submit the accepted sessions together before PD executes the scheduled rows."""
        if not self._queued_audio:
            return
        assert self._audio_executor is not None
        batch, self._queued_audio = self._queued_audio, []
        try:
            self._audio_executor.submit(self._encode_queued_audio, batch)
        except (OSError, RuntimeError):
            for item in batch:
                if item.result.cancel() and self._pending_audio.get(item.state.session_id) is item:
                    del self._pending_audio[item.state.session_id]
            self._audio_executor.shutdown(wait=False)
            self._audio_executor = None
            logger.warning_once("MiniCPM-o audio worker unavailable, using scheduled audio")

    @torch.inference_mode()
    def _encode_queued_audio(self, batch: list[_PendingAudio]):
        active = [item for item in batch if item.result.set_running_or_notify_cancel()]
        try:
            with self._audio_stream:
                group: list[_PendingAudio] = []
                units = []
                rows = 0
                for item in active:
                    state = item.state
                    index = state.audio_encoder_chunk_idx
                    try:
                        feature = self._streaming_audio_feature(item.chunk, index, state.streaming_processor)
                        inputs = {k: feature[k] for k in ("audio_features", "audio_feature_lens")}
                        cost = _audio_rows(inputs)
                    except Exception as exc:
                        item.result.set_exception(exc)
                        continue
                    if group and (not self._batch_audio or rows + cost > self._audio_budget):
                        self._send_audio_batch(group, units)
                        group, units, rows = [], [], 0
                    group.append(item)
                    units.append((state.session_id, index, inputs))
                    rows += cost
                if group:
                    self._send_audio_batch(group, units)
        except Exception as exc:
            for item in active:
                if not item.result.done():
                    item.result.set_exception(exc)

    def _send_audio_batch(self, group, units):
        try:
            with _capture_encoder_work(any(item.work is not None for item in group)) as spans:
                embeddings = self._call("audio", units)
            if len(embeddings) != len(group):
                raise EncoderRequestError("MiniCPM-o encoder returned an incomplete audio batch")
            ready = self._audio_stream.record_event()
        except Exception as exc:
            for item in group:
                item.result.set_exception(exc)
            return
        if len(group) > 1:
            logger.info_once("MiniCPM-o batched pipelined audio across %d sessions", len(group))
        for item, embedding in zip(group, embeddings, strict=True):
            if embedding is None:
                item.result.set_exception(EncoderRequestError("MiniCPM-o streaming audio embedding returned empty"))
            else:
                item.spans = spans
                item.result.set_result((len(item.chunk), embedding, ready))

    def _stage_prefill_steps(self, state, audio_waveform, **kwargs):
        pending = self._pending_audio.pop(state.session_id, None)
        if pending is not None:
            matches = (
                pending.state is state
                and pending.identity == (kwargs.get("epoch"), kwargs.get("seq"))
                and np.array_equal(pending.waveform, audio_waveform)
            )
            if not matches and pending.result.cancel():
                pending = None
        if pending is not None:
            try:
                size, embedding, ready = pending.result.result()
                if not matches:
                    raise EncoderRequestError("MiniCPM-o pending audio no longer matches the accepted append")
                if pending.work is not None and pending.spans:
                    pending.work.spans.update(pending.spans)
                ready.wait()
                embedding.record_stream(torch.accelerator.current_stream(embedding.device))
                kwargs["first_audio"] = (size, embedding)
                logger.info_once("MiniCPM-o reused pipelined audio from another PD step")
            except Exception as exc:
                state.encoder_error = str(exc) or "MiniCPM-o pipelined audio failed"
        return super()._stage_prefill_steps(state, audio_waveform, **kwargs)

    def release_encoder_state(self, session_id):
        pending = self._pending_audio.pop(session_id, None)
        if pending is not None:
            pending.result.cancel()
        if not self._main_channels:
            return
        owner = self._owner(session_id)
        if self._audio_executor is None:
            owner.release(session_id)
            return

        # The single audio worker orders release after any in-flight RPC.
        # Never take the busy endpoint lock on the scheduler thread.
        try:
            release = self._audio_executor.submit(owner.release, session_id)
        except (OSError, RuntimeError):
            owner.release(session_id)
            return
        with self._release_lock:
            self._audio_releases[session_id] = release

        def forget(done):
            with self._release_lock:
                if self._audio_releases.get(session_id) is done:
                    del self._audio_releases[session_id]

        release.add_done_callback(forget)
