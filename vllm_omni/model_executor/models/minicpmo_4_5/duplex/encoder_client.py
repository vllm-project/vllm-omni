# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Stage 0 routing for independently launched MiniCPM-o encoder engines."""

from __future__ import annotations

import socket
import weakref
from contextlib import ExitStack
from itertools import cycle
from pathlib import Path

from torch.utils._pytree import tree_flatten, tree_unflatten
from vllm.logger import init_logger

from .encoder_instance import _RPC_TIMEOUT_S, _Channel, _check_socket_directory, _EncoderRPC, _receive
from .stage0 import EncoderRequestError

logger = init_logger(__name__)


def _connect(path: str, mc, resources: ExitStack) -> tuple[_Channel, bool]:
    _check_socket_directory(Path(path))
    sock = resources.enter_context(socket.socket(socket.AF_UNIX, socket.SOCK_STREAM))
    sock.settimeout(_RPC_TIMEOUT_S)
    sock.connect(path)
    model, revision, dtype, directory, batch_audio = _receive(sock)
    if (model, revision, dtype) != (mc.model, mc.revision, str(mc.dtype)):
        raise ValueError(f"Encoder at {path} and Thinker must use the same model, revision and dtype")
    return _Channel(sock, directory), batch_audio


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
        with ExitStack() as resources:
            error = None
            try:
                if self._tp is None or self._tp.is_first_rank:
                    for path in self.thinker.encoder_endpoints:
                        channel, batch_audio = _connect(path, vc.model_config, resources)
                        self._main_channels.append(channel)
                        self._batch_audio &= batch_audio
                        if self._tp is None and self._vision_prefetch_workers and self.thinker.vision_packed_encode:
                            early, _ = _connect(path, vc.model_config, resources)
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
            self._finalize = weakref.finalize(self, resources.pop_all().close)

    def close(self):
        self._finalize()

    def _owner(self, session_id):
        return self._main_channels[hash(session_id) % len(self._main_channels)]

    def _route(self, operation, payload, early):
        if operation != "audio":
            channel = next(self._prefetch if early else self._stateless)
            return channel.call(operation, payload, self.device)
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
                if not isinstance(exc, EncoderRequestError):
                    self.close()
                if group is None:
                    raise EncoderRequestError(str(exc)) from exc
                packet = {"error": str(exc)}
        packet = group.broadcast_tensor_dict(packet)
        if "error" in packet:
            raise EncoderRequestError(packet["error"])
        spec = packet.pop("layout")
        return tree_unflatten([packet[str(i)] for i in range(len(packet))], spec)

    def release_encoder_state(self, session_id):
        if self._main_channels:
            channel = self._owner(session_id)
            try:
                with channel.lock:
                    channel.exchange(("release", session_id), one_way=True)
            except OSError:
                self.close()
                logger.warning("MiniCPM-o encoder release failed for %s", session_id, exc_info=True)
