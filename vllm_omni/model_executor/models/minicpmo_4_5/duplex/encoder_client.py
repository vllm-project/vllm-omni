# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Stage 0 routing for independently launched MiniCPM-o encoder engines."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import weakref
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from itertools import cycle
from pathlib import Path
from threading import Lock

import numpy as np
import torch
from torch.utils._pytree import tree_flatten, tree_unflatten
from vllm.logger import init_logger

from .encoder_instance import (
    _RPC_TIMEOUT_S,
    _Channel,
    _check_socket_directory,
    _EncoderRPC,
    _IpcSlot,
    _PendingFrame,
    _receive,
)
from .policy import INTERRUPTION_KEY
from .stage0 import EncoderRequestError, _MiniCPMO45Stage0SessionState

logger = init_logger(__name__)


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
    env[key] = env[key].split(",")[device].strip() if env.get(key) else str(device)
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
    if mc.revision:
        command.extend(["--revision", mc.revision])
    for name, value in config.items():
        command.append(f"--{name.replace('_', '-')}={json.dumps(value)}")
    owner, child = socket.socketpair()
    with owner, child:
        fd = child.fileno()
        command.extend(["--control-fd", str(fd)])
        with subprocess.Popen(command, pass_fds=(fd,), env=env) as process:
            child.close()
            try:
                owner.settimeout(_RPC_TIMEOUT_S)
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


def _connect(path: str, mc, resources: ExitStack) -> tuple[_Channel, bool]:
    _check_socket_directory(Path(path))
    sock = resources.enter_context(socket.socket(socket.AF_UNIX, socket.SOCK_STREAM))
    sock.settimeout(_RPC_TIMEOUT_S)
    sock.connect(path)
    model, revision, dtype, directory, batch_audio = _receive(sock)
    if (model, revision, dtype) != (mc.model, mc.revision, str(mc.dtype)):
        raise ValueError(f"Encoder at {path} and Thinker must use the same model, revision and dtype")
    return _Channel(sock, directory), batch_audio


class _Endpoint:
    """Reconnect only this socket, without replaying an ambiguous stateful request."""

    def __init__(self, path, mc):
        self.path = path
        self.mc = mc
        self.lock = Lock()
        self.closed = False
        self.channel: _Channel | None = None
        self.batch_audio = self._open()

    def _open(self):
        with ExitStack() as resources:
            channel, batch_audio = _connect(self.path, self.mc, resources)
            self.resources = resources.pop_all()
            self.channel = channel
            return batch_audio

    def enable_ipc(self, resources: ExitStack, device: torch.device) -> None:
        """The exporter must outlive the encoder, including during teardown."""
        assert self.channel is not None
        try:
            self.channel.slot = _IpcSlot.open(resources, device, self.channel.exchange)
        except (OSError, RuntimeError) as exc:
            self._disconnect()
            self.batch_audio = self._open()
            logger.warning("MiniCPM-o IPC handshake failed, reconnected with host EC: %s", exc)
            return
        if self.channel.slot is not None:
            logger.info("MiniCPM-o native encoder using CUDA IPC for embedding batches")

    def _disconnect(self):
        self.channel = None
        self.resources.close()

    def close(self):
        with self.lock:
            self.closed = True
            self._disconnect()

    def call(self, operation, payload, device):
        with self.lock:
            if self.closed:
                raise OSError("MiniCPM-o encoder endpoint is closed")
            if self.channel is None and self._open() != self.batch_audio:
                self._disconnect()
                raise ValueError("MiniCPM-o encoder batching changed, restart the PD service")
            assert self.channel is not None
            try:
                return self.channel.call(operation, payload, device)
            except (OSError, EOFError):
                self._disconnect()
                raise

    def release(self, session_id):
        with self.lock:
            if self.channel is None:
                return
            try:
                self.channel.exchange(("release", session_id), one_way=True)
            except OSError:
                self._disconnect()
                logger.warning("MiniCPM-o encoder release failed for %s", session_id, exc_info=True)


@dataclass
class _PendingAudio:
    state: _MiniCPMO45Stage0SessionState
    identity: tuple[int | None, int]
    waveform: np.ndarray
    result: Future


class ExternalEncoderRuntime(_EncoderRPC):
    """Route a session's ordered audio to one encoder and distribute stateless batches."""

    def __init__(self, stage_model, **kwargs):
        super().__init__(stage_model, **kwargs)
        vc = stage_model.vllm_config
        self._tp = None
        if vc.parallel_config.tensor_parallel_size > 1:
            from vllm.distributed import get_tp_group

            self._tp = get_tp_group()
        self._audio_graph = False
        self._main_channels = []
        self._early_channels = []
        self._batch_audio = True
        self._pending_audio: dict[str, _PendingAudio] = {}
        self._audio_busy: Future | None = None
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
                        channel = _Endpoint(path, vc.model_config)
                        resources.callback(channel.close)
                        if ipc is not None:
                            channel.enable_ipc(ipc, torch.device(self.device))
                        self._main_channels.append(channel)
                        self._batch_audio &= channel.batch_audio
                        if self._tp is None and self._vision_prefetch_workers and self.thinker.vision_packed_encode:
                            early = _Endpoint(path, vc.model_config)
                            resources.callback(early.close)
                            if ipc is not None:
                                early.enable_ipc(ipc, torch.device(self.device))
                            self._early_channels.append(early)
                        logger.info("MiniCPM-o PD connected to independent encoder engine at %s", path)
            except (ValueError, OSError, EOFError) as exc:
                if self._tp is None:
                    raise
                error = str(exc)
            if self._tp is not None:
                error, self._batch_audio = self._tp.broadcast_object((error, self._batch_audio))
                if error is not None:
                    raise RuntimeError(f"MiniCPM-o encoder connection failed: {error}")
            self._stateless = cycle(self._main_channels)
            self._prefetch = cycle(self._early_channels)
            self._init_vision(vc.model_config.dtype, background=bool(self._early_channels))
            if self.pipelines_audio:
                self._audio_stream = torch.Stream(device=self.device)
                self._audio_executor = resources.enter_context(
                    ThreadPoolExecutor(max_workers=1, thread_name_prefix="minicpmo-audio")
                )
            self._finalize = weakref.finalize(self, resources.pop_all().close)

    def close(self):
        self._finalize()

    def _owner(self, session_id):
        return self._main_channels[hash(session_id) % len(self._main_channels)]

    def _route(self, operation, payload, early):
        if operation != "audio":
            channels = self._prefetch if early else self._stateless
            for _ in range(len(self._main_channels) - 1):
                try:
                    return next(channels).call(operation, payload, self.device)
                except (OSError, EOFError):
                    continue
            return next(channels).call(operation, payload, self.device)
        if len(self._main_channels) == 1:
            return self._main_channels[0].call(operation, payload, self.device)
        groups = {}
        for i, unit in enumerate(payload):
            groups.setdefault(self._owner(unit[0]), []).append(i)
        outputs = [None] * len(payload)
        for channel, indices in groups.items():
            result = channel.call(operation, [payload[i] for i in indices], self.device)
            for index, value in zip(indices, result, strict=True):
                outputs[index] = value
        return outputs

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
            except (OSError, EOFError, ValueError, RuntimeError) as exc:
                if group is None:
                    raise EncoderRequestError(str(exc)) from exc
                packet = {"error": str(exc)}
        packet = group.broadcast_tensor_dict(packet)
        if "error" in packet:
            raise EncoderRequestError(packet["error"])
        spec = packet.pop("layout")
        return tree_unflatten([packet[str(i)] for i in range(len(packet))], spec)

    def _vision_ready(self, key, frames):
        """Return None for foreground work, False for a pending batch and True for usable embeddings."""
        if not frames:
            return True
        if not isinstance(frames, list):
            return None
        with self._early_vision_frames_lock:
            pending = self._early_vision_frames.get(key)
        if pending is None or pending[0] != tuple(frames):
            return None
        work = pending[1]
        if not work.done():
            return False
        if work.cancelled() or work.exception() is not None:
            return None
        items = work.result()
        if not items:
            return None
        for item in items:
            if not isinstance(item, _PendingFrame):
                return None
            if not item.result.done():
                return False
            if item.result.cancelled() or item.result.exception() is not None or not item.result.result():
                return None
            if item.ready is not None and not item.ready.query():
                return False
        return True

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
        if pending is not None:
            if not pending.result.done():
                return False
            if pending.result.cancelled() or pending.result.exception() is not None:
                return True
            return pending.result.result()[2].query()
        ready = self._vision_ready(key, payload.get("video_frames"))
        if ready is not True:
            return ready is None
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
            or (self._audio_busy is not None and not self._audio_busy.done())
        ):
            return True
        try:
            waveform = self._decode_audio_payload(payload)
            size = self._streaming_chunk_size(state.streaming_processor)
        except (TypeError, ValueError):
            return True
        if not len(waveform) or len(state.audio_buffer) + len(waveform) < size:
            return True
        chunk = np.concatenate((state.audio_buffer, waveform))[:size]
        try:
            result = self._audio_executor.submit(
                self._encode_audio_unit, session_id, state.streaming_processor, state.audio_encoder_chunk_idx, chunk
            )
        except (OSError, RuntimeError):
            self._audio_executor.shutdown(wait=False, cancel_futures=True)
            self._audio_executor = None
            logger.warning_once("MiniCPM-o audio worker unavailable, using scheduled audio")
            return True
        self._audio_busy = result
        self._pending_audio[session_id] = _PendingAudio(state, (epoch, seq), waveform, result)
        return False

    @torch.inference_mode()
    def _encode_audio_unit(self, session_id, processor, index, chunk):
        with self._audio_stream:
            feature = self._streaming_audio_feature(chunk, index, processor)
            inputs = {k: feature[k] for k in ("audio_features", "audio_feature_lens")}
            (embedding,) = self._call("audio", [(session_id, index, inputs)])
            if embedding is None:
                raise EncoderRequestError("MiniCPM-o streaming audio embedding returned empty")
            return len(chunk), embedding, self._audio_stream.record_event()

    def _stage_prefill_steps(self, state, audio_waveform, **kwargs):
        pending = self._pending_audio.pop(state.session_id, None)
        if pending is not None:
            try:
                size, embedding, ready = pending.result.result()
                if (
                    pending.state is not state
                    or pending.identity != (kwargs.get("epoch"), kwargs.get("seq"))
                    or not np.array_equal(pending.waveform, audio_waveform)
                ):
                    raise EncoderRequestError("MiniCPM-o pending audio no longer matches the accepted append")
                ready.wait()
                embedding.record_stream(torch.accelerator.current_stream(embedding.device))
                kwargs["first_audio"] = (size, embedding)
                logger.info_once("MiniCPM-o reused pipelined audio from another PD step")
            except Exception as exc:
                state.encoder_error = str(exc) or "MiniCPM-o pipelined audio failed"
        return super()._stage_prefill_steps(state, audio_waveform, **kwargs)

    def release_encoder_state(self, session_id):
        pending = self._pending_audio.pop(session_id, None)
        if pending is not None and not pending.result.cancel():
            wait([pending.result])
        if self._main_channels:
            self._owner(session_id).release(session_id)
