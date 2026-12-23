# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Lifecycle of a managed encoder child and its ordered RPC connections."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path
from threading import Lock

import torch
from vllm.logger import init_logger

from .transport import (
    DEFAULT_RPC_TIMEOUT_S,
    EncoderChannel,
    IpcSlot,
    check_socket_directory,
    receive_message,
    resolve_encoder_revision,
)

logger = init_logger(__name__)

STARTUP_TIMEOUT_S = 600
FAILOVER_COOLDOWN_S = 1.0
IPC_REOPEN_BUDGET = 1


@contextmanager
def launch_local_encoder(mc, config, module: str):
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
        module,
        "--model",
        mc.model,
        "--dtype",
        str(mc.dtype).removeprefix("torch."),
    ]
    if mc.trust_remote_code:
        command.append("--trust-remote-code")
    if revision := resolve_encoder_revision(mc.revision):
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
                owner.settimeout(STARTUP_TIMEOUT_S)
                try:
                    path, encoder_gpu = receive_message(owner)
                except EOFError as exc:
                    raise RuntimeError("Encoder exited before startup, check its logs") from exc
                if encoder_gpu != gpu:
                    raise RuntimeError(f"Encoder and PD must share a GPU: {encoder_gpu} vs {gpu}")
                logger.info("Colocated encoder pid=%d GPU=%s options=%s", process.pid, gpu, sorted(config))
                yield path
            finally:
                owner.close()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()


def connect_encoder(
    path: str, mc, resources: ExitStack, timeout_s: float = DEFAULT_RPC_TIMEOUT_S
) -> tuple[EncoderChannel, object]:
    check_socket_directory(Path(path))
    sock = resources.enter_context(socket.socket(socket.AF_UNIX, socket.SOCK_STREAM))
    deadline = time.monotonic() + timeout_s
    sock.settimeout(timeout_s)
    sock.connect(path)
    model, revision, dtype, directory, capabilities = receive_message(sock, deadline)
    if (model, revision, dtype) != (mc.model, resolve_encoder_revision(mc.revision), str(mc.dtype)):
        logger.error("Encoder at %s and Thinker must use the same model, revision and dtype", path)
        raise ValueError("Encoder and Thinker must use the same model, revision and dtype")
    return EncoderChannel(sock, directory, timeout_s), capabilities


class EncoderEndpoint:
    """Reconnect only this socket, without replaying an ambiguous stateful request."""

    def __init__(self, path, mc, timeout_s: float = DEFAULT_RPC_TIMEOUT_S):
        self.timeout_s = timeout_s
        self.path = path
        self.mc = mc
        self.lock = Lock()
        self.closed = False
        self.retry_after = 0.0
        self.channel: EncoderChannel | None = None
        self._ipc_target: tuple[ExitStack, torch.device] | None = None
        self._ipc_reopens_remaining = IPC_REOPEN_BUDGET
        self.capabilities = self._open()

    def _open(self, *, restore_ipc: bool = False):
        with ExitStack() as resources:
            channel, capabilities = connect_encoder(self.path, self.mc, resources, self.timeout_s)
            self.resources = resources.pop_all()
            self.channel = channel
            self.retry_after = 0.0
        if restore_ipc and self._ipc_target is not None:
            if self._ipc_reopens_remaining > 0:
                self._ipc_reopens_remaining -= 1
                reopened = self.enable_ipc(*self._ipc_target)
                return capabilities if reopened is None else reopened
            self._ipc_target = None
            logger.warning("Encoder reconnected with host EC after repeated IPC disconnects")
        return capabilities

    def enable_ipc(self, resources: ExitStack, device: torch.device) -> object | None:
        """The exporter must outlive the encoder, including during teardown."""
        assert self.channel is not None
        try:
            self.channel.slot = IpcSlot.open(resources, device, self.channel.exchange)
        except (OSError, EOFError, RuntimeError) as exc:
            self._ipc_target = None
            self._disconnect()
            capabilities = self._open()
            logger.warning("Encoder IPC handshake failed, reconnected with host EC: %s", exc)
            return capabilities
        if self.channel.slot is not None:
            self._ipc_target = (resources, device)
            logger.info("Native encoder using CUDA IPC for embedding batches")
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
                raise OSError("Encoder endpoint is closed")
            try:
                if self.channel is None and self._open(restore_ipc=True) != self.capabilities:
                    self._disconnect()
                    raise ValueError("Encoder capabilities changed, restart the PD service")
                if self.closed:
                    self._disconnect()
                    raise OSError("Encoder endpoint is closed")
                assert self.channel is not None
                return self._invoke(self.channel, operation, payload)
            except (OSError, EOFError):
                self._disconnect()
                self.retry_after = time.monotonic() + FAILOVER_COOLDOWN_S
                raise

    def _invoke(self, channel: EncoderChannel, operation: str, payload):
        """Run model-specific preparation and the RPC under the same connection lock."""
        return channel.call(operation, payload)

    def _notify(self, message: tuple) -> None:
        """Best-effort one-way message under the caller's connection lock."""
        if self.channel is None:
            return
        try:
            self.channel.exchange(message, one_way=True)
        except OSError:
            self._disconnect()
            self.retry_after = time.monotonic() + FAILOVER_COOLDOWN_S
            logger.warning("Encoder notification failed", exc_info=True)


class EncoderClient:
    """Own the connections and any colocated process and exported IPC buffers."""

    def __init__(
        self,
        mc,
        paths: tuple[str, ...],
        *,
        module: str,
        options: dict,
        device: torch.device,
        timeout_s: float,
        background: bool,
        endpoint_type: type[EncoderEndpoint] = EncoderEndpoint,
    ) -> None:
        self.main: list[EncoderEndpoint] = []
        self.early: list[EncoderEndpoint] = []
        with ExitStack() as resources:
            ipc = None
            if not paths:
                if "ec_transfer_config" not in options:
                    ipc = resources.enter_context(ExitStack())
                paths = (resources.enter_context(launch_local_encoder(mc, options, module)),)
            for path in paths:
                for pool in (self.main, self.early) if background else (self.main,):
                    endpoint = endpoint_type(path, mc, timeout_s)
                    resources.callback(endpoint.close)
                    if ipc is not None:
                        reopened = endpoint.enable_ipc(ipc, device)
                        if reopened is not None:
                            endpoint.capabilities = reopened
                    pool.append(endpoint)
                logger.info("Connected to encoder engine at %s", path)
            self._resources = resources.pop_all()

    def interrupt(self) -> None:
        """Wake blocked calls before the model joins its worker threads."""
        for endpoint in (*self.main, *self.early):
            endpoint.interrupt()

    def close(self) -> None:
        self._resources.close()
