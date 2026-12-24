# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Lifecycle, TP broadcast, and multi-replica routing for independent encoder engines."""

from __future__ import annotations

import json
import math
import os
import socket
import subprocess
import sys
import time
import zlib
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path
from threading import Lock
from typing import Any

import torch
from torch.utils._pytree import tree_flatten, tree_unflatten
from vllm.logger import init_logger

from .errors import EncoderBatchRejectedError, EncoderRequestError
from .transport import (
    DEFAULT_RPC_TIMEOUT_S,
    IPC_BUFFER_BYTES,
    EncoderChannel,
    IpcInputs,
    IpcSlot,
    check_socket_directory,
    receive_message,
    resolve_encoder_revision,
)

logger = init_logger(__name__)

STARTUP_TIMEOUT_S = 600
FAILOVER_COOLDOWN_S = 1.0
IPC_REOPEN_BUDGET = 1

_ALLOWED_ENCODER_CONFIG_KEYS = frozenset(
    {"max_num_seqs", "max_num_batched_tokens", "gpu_memory_utilization", "ec_transfer_config"}
)


def validate_encoder_config(config: Any, *, key: str = "duplex_encoder_config") -> None:
    """Validate generic options for launching a managed V1 encoder process."""
    if not isinstance(config, dict):
        raise ValueError(f"{key} must be an object")
    if unknown := config.keys() - _ALLOWED_ENCODER_CONFIG_KEYS:
        raise ValueError(f"Unsupported {key} options: {sorted(unknown)}")
    for option in ("max_num_seqs", "max_num_batched_tokens"):
        if option in config and (type(config[option]) is not int or config[option] <= 0):
            raise ValueError(f"{key}.{option} must be a positive integer")
    if "gpu_memory_utilization" in config:
        fraction = config["gpu_memory_utilization"]
        if type(fraction) not in (int, float) or not 0 < fraction <= 1:
            raise ValueError(f"{key}.gpu_memory_utilization must be in (0, 1]")
    if "ec_transfer_config" in config and not isinstance(config["ec_transfer_config"], dict):
        raise ValueError(f"{key}.ec_transfer_config must be an object")


def validate_encoder_endpoints(endpoints: Any, *, key: str = "duplex_encoder_endpoints") -> tuple[str, ...]:
    """Validate explicit Unix socket endpoints for external encoder engines."""
    if endpoints is None:
        return ()
    if (
        not isinstance(endpoints, list)
        or not endpoints
        or not all(isinstance(path, str) and path.startswith("/") for path in endpoints)
        or len(set(endpoints)) != len(endpoints)
    ):
        raise ValueError(f"{key} requires distinct absolute Unix socket paths")
    return tuple(endpoints)


def parse_external_encoder_settings(vllm_config: Any) -> tuple[dict[str, Any] | None, tuple[str, ...]]:
    """Parse and validate ``duplex_encoder_config`` and ``duplex_encoder_endpoints``."""
    options = getattr(vllm_config, "additional_config", None) or {}
    encoder_config = options.get("duplex_encoder_config")
    endpoints = options.get("duplex_encoder_endpoints")
    if encoder_config is not None:
        tp_size = getattr(getattr(vllm_config, "parallel_config", None), "tensor_parallel_size", 1)
        if endpoints is not None or tp_size != 1:
            raise ValueError("duplex_encoder_config requires a single-rank Thinker without duplex_encoder_endpoints")
        validate_encoder_config(encoder_config)
    encoder_endpoints = validate_encoder_endpoints(endpoints) if endpoints is not None else ()
    return encoder_config, encoder_endpoints


def parse_encoder_rpc_timeout(
    additional_config: Mapping[str, Any] | None,
    *,
    key: str = "duplex_encoder_rpc_timeout_s",
    default: float = DEFAULT_RPC_TIMEOUT_S,
) -> float:
    """Read and validate the per-RPC deadline for encoder requests."""
    timeout_s = (additional_config or {}).get(key, default)
    if type(timeout_s) not in (int, float) or not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError(f"{key} must be a finite positive number")
    return float(timeout_s)


def client_safe_error(exc: Exception) -> str:
    """Keep private local paths in server logs instead of returning them to callers."""
    if isinstance(exc, TimeoutError):
        return "Encoder RPC timed out"
    if isinstance(exc, OSError):
        logger.error("Encoder transport failed: %s", exc)
        if exc.filename is not None or exc.filename2 is not None:
            return f"Encoder transport failed: {exc.strerror}" if exc.strerror else "Encoder transport failed"
        return str(exc) or "Encoder transport failed"
    return str(exc) or type(exc).__name__


def create_replica_executor(
    device: torch.device | str,
    max_workers: int,
    *,
    thread_name_prefix: str = "ec-replica",
) -> ThreadPoolExecutor:
    """Create a thread pool with CUDA device affinity for concurrent replica fan-out."""
    dev = torch.device(device)
    if dev.type == "cuda":
        device_index = dev.index if dev.index is not None else torch.accelerator.current_device_index()
        return ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix=thread_name_prefix,
            initializer=torch.accelerator.set_device_index,
            initargs=(device_index,),
        )
    return ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix=thread_name_prefix)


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
        if value is None:
            continue
        flag = f"--{name.replace('_', '-')}"
        if isinstance(value, bool):
            if value:
                command.append(flag)
        elif isinstance(value, (dict, list)):
            command.append(f"{flag}={json.dumps(value)}")
        else:
            command.append(f"{flag}={value}")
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

    _ipc_preparers: Mapping[str, Callable[[Any], IpcInputs]] = {}

    def __init__(
        self,
        path,
        mc,
        timeout_s: float = DEFAULT_RPC_TIMEOUT_S,
        *,
        ipc_preparers: Mapping[str, Callable[[Any], IpcInputs]] | None = None,
        ipc_buffer_bytes: int = IPC_BUFFER_BYTES,
    ):
        self.timeout_s = timeout_s
        self.path = path
        self.mc = mc
        if ipc_preparers is not None:
            self._ipc_preparers = ipc_preparers
        self._ipc_buffer_bytes = ipc_buffer_bytes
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
            buffer_bytes = getattr(self, "_ipc_buffer_bytes", IPC_BUFFER_BYTES)
            if buffer_bytes != IPC_BUFFER_BYTES:
                self.channel.slot = IpcSlot.open(resources, device, self.channel.exchange, buffer_bytes=buffer_bytes)
            else:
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
        prepare_ipc = self._ipc_preparers.get(operation) if channel.slot is not None else None
        if prepare_ipc is not None:
            return channel.call(operation, payload, prepare_ipc=prepare_ipc)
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

    def _on_release(self, session_id: Any) -> None:
        """Hook invoked under ``self.lock`` before sending a release notification."""

    def release(self, session_id: Any) -> None:
        """Notify the server to discard state scoped to *session_id*."""
        with self.lock:
            self._on_release(session_id)
            self._notify(("release", session_id))


class StatefulEncoderEndpoint(EncoderEndpoint):
    """Track connection-scoped session continuity for stateful streaming RPC batches.

    Each item in a batch for ``stateful_operation`` is a ``(session_id, chunk_idx, features)``
    tuple. A continuation (``chunk_idx != 0``) is valid only if ``chunk_idx == 0`` succeeded
    on this live socket; stale continuations fail locally without polluting valid rows in the
    same batch.
    """

    stateful_operation: str | None = None
    lost_history_message: str = "Encoder lost session history on this connection"
    incomplete_batch_message: str = "Encoder returned an incomplete stateful batch"

    def __init__(self, *args, **kwargs):
        self._sessions: set[Any] = set()
        super().__init__(*args, **kwargs)

    def _open(self, *, restore_ipc: bool = False):
        self._sessions = set()
        return super()._open(restore_ipc=restore_ipc)

    def _disconnect(self):
        self._sessions.clear()
        super()._disconnect()

    def _on_release(self, session_id: Any) -> None:
        self._sessions.discard(session_id)

    def _invoke(self, channel: EncoderChannel, operation: str, payload):
        if self.stateful_operation is None or operation != self.stateful_operation:
            return super()._invoke(channel, operation, payload)
        stale = {i for i, (sid, idx, _) in enumerate(payload) if sid is not None and idx and sid not in self._sessions}
        valid = [unit for i, unit in enumerate(payload) if i not in stale] if stale else payload
        if not valid:
            return [EncoderRequestError(self.lost_history_message) for _ in payload]
        try:
            result = channel.call(operation, valid)
            if len(result) != len(valid):
                raise EncoderRequestError(self.incomplete_batch_message)
        except EncoderRequestError:
            self._sessions.difference_update(sid for sid, _, _ in valid)
            raise
        self._sessions.update(sid for sid, index, _ in valid if sid is not None and index == 0)
        if not stale:
            return result
        outputs = iter(result)
        return [
            EncoderRequestError(self.lost_history_message) if i in stale else next(outputs) for i in range(len(payload))
        ]


class EncoderClient:
    """Own connections, colocated process, TP broadcast, and multi-replica routing."""

    def __init__(
        self,
        mc,
        paths: tuple[str, ...],
        *,
        module: str,
        options: dict,
        device: torch.device | str,
        timeout_s: float = DEFAULT_RPC_TIMEOUT_S,
        background: bool = False,
        endpoint_type: type[EncoderEndpoint] = EncoderEndpoint,
        tp_group: Any = None,
        ipc_preparers: Mapping[str, Callable[[Any], IpcInputs]] | None = None,
        ipc_buffer_bytes: int = IPC_BUFFER_BYTES,
    ) -> None:
        self.tp_group = tp_group
        self.endpoint_count = len(paths) if paths else 1
        self.main: list[EncoderEndpoint] = []
        self.early: list[EncoderEndpoint] = []
        self.capabilities: tuple[object, ...] = ()
        self._stateless_cursor = 0
        self._prefetch_cursor = 0
        self._resources = ExitStack()
        dev = torch.device(device)
        error: str | None = None
        endpoint_kwargs: dict[str, Any] = {}
        if ipc_preparers is not None:
            endpoint_kwargs["ipc_preparers"] = ipc_preparers
        if ipc_buffer_bytes != IPC_BUFFER_BYTES:
            endpoint_kwargs["ipc_buffer_bytes"] = ipc_buffer_bytes
        with ExitStack() as resources:
            try:
                if tp_group is None or tp_group.is_first_rank:
                    ipc = None
                    resolved_paths = paths
                    if not resolved_paths:
                        if "ec_transfer_config" not in options:
                            ipc = resources.enter_context(ExitStack())
                        resolved_paths = (resources.enter_context(launch_local_encoder(mc, options, module)),)
                    for path in resolved_paths:
                        for pool in (self.main, self.early) if background else (self.main,):
                            endpoint = endpoint_type(path, mc, timeout_s, **endpoint_kwargs)
                            resources.callback(endpoint.close)
                            if ipc is not None:
                                reopened = endpoint.enable_ipc(ipc, dev)
                                if reopened is not None:
                                    endpoint.capabilities = reopened
                            pool.append(endpoint)
                        logger.info("Connected to encoder engine at %s", path)
                    self.capabilities = tuple(ep.capabilities for ep in self.main)
            except Exception as exc:  # noqa: BLE001
                if tp_group is None:
                    raise
                error = str(exc) or type(exc).__name__
            if tp_group is not None:
                error, self.capabilities = tp_group.broadcast_object((error, self.capabilities))
                if error is not None:
                    raise RuntimeError(f"Encoder connection failed: {error}")
            self._resources = resources.pop_all()

    @staticmethod
    def owner_index(session_id: Any, count: int) -> int:
        if isinstance(session_id, int):
            return session_id % count
        return zlib.crc32(str(session_id).encode()) % count

    def owner(self, session_id: Any) -> EncoderEndpoint:
        return self.main[self.owner_index(session_id, len(self.main))]

    def group_by_owner(self, items: Sequence[Any], key_fn: Callable[[Any], Any]) -> dict[int, list[int]]:
        groups: dict[int, list[int]] = {}
        for i, item in enumerate(items):
            groups.setdefault(self.owner_index(key_fn(item), self.endpoint_count), []).append(i)
        return groups

    def route_stateless(self, operation: str, payload: Any, *, early: bool = False) -> Any:
        pool = self.early if (early and self.early) else self.main
        if not pool:
            raise RuntimeError("No encoder endpoints available")
        if len(pool) == 1:
            return pool[0].call(operation, payload)
        if pool is self.early:
            start = self._prefetch_cursor
            self._prefetch_cursor = (start + 1) % len(pool)
        else:
            start = self._stateless_cursor
            self._stateless_cursor = (start + 1) % len(pool)
        candidates = pool[start:] + pool[:start]
        now = time.monotonic()
        ordered = [ep for ep in candidates if now >= ep.retry_after] + [ep for ep in candidates if now < ep.retry_after]
        for endpoint in ordered[:-1]:
            try:
                return endpoint.call(operation, payload)
            except (OSError, EOFError):
                continue
        return ordered[-1].call(operation, payload)

    def execute(self, fn: Callable[[], Any]) -> Any:
        """Run *fn* on TP rank 0 (or locally), sanitize transport errors, and broadcast results."""
        group = self.tp_group
        packet: dict[str, Any] | None = None
        if group is None or group.is_first_rank:
            try:
                result = fn()
                if group is None:
                    return result
                leaves, spec = tree_flatten(result)
                packet = {"layout": spec, **{str(i): leaf for i, leaf in enumerate(leaves)}}
            except Exception as exc:  # noqa: BLE001
                recoverable = isinstance(exc, (EncoderRequestError, OSError, EOFError, ValueError, RuntimeError))
                if group is None:
                    if isinstance(exc, EncoderRequestError):
                        raise
                    if recoverable:
                        raise EncoderRequestError(client_safe_error(exc)) from exc
                    raise
                message = str(exc) if isinstance(exc, EncoderRequestError) else client_safe_error(exc)
                if isinstance(exc, EncoderBatchRejectedError):
                    kind = "rejected"
                elif recoverable:
                    kind = "request"
                else:
                    kind = "unexpected"
                packet = {"error": message, "kind": kind}
        packet = group.broadcast_tensor_dict(packet)
        assert packet is not None
        if "error" in packet:
            kind = packet["kind"]
            if kind == "rejected":
                raise EncoderBatchRejectedError(packet["error"])
            if kind == "request":
                raise EncoderRequestError(packet["error"])
            raise RuntimeError(packet["error"])
        spec = packet.pop("layout")
        return tree_unflatten([packet[str(i)] for i in range(len(packet))], spec)

    def call_stateless(self, operation: str, payload: Any, *, early: bool = False) -> Any:
        return self.execute(lambda: self.route_stateless(operation, payload, early=early))

    def map_by_owner(
        self,
        items: Sequence[Any],
        key_fn: Callable[[Any], Any],
        worker_fn: Callable[[list[Any]], list[Any]],
        *,
        executor: ThreadPoolExecutor | None = None,
        on_error: Callable[[list[int], EncoderRequestError], None] | None = None,
    ) -> list[Any]:
        """Partition *items* by owning replica, run concurrently when safe, and reassemble in order."""
        groups = (
            {0: list(range(len(items)))}
            if self.endpoint_count <= 1 or len(items) <= 1
            else self.group_by_owner(items, key_fn)
        )
        if len(groups) <= 1:
            try:
                return worker_fn(list(items))
            except EncoderRequestError as exc:
                if on_error is None:
                    raise
                on_error(list(range(len(items))), exc)
                return [None] * len(items)
        results: list[Any] = [None] * len(items)
        futures: dict[int, Future[list[Any]]] = {}
        try:
            if executor is not None and self.tp_group is None:
                for owner, indices in groups.items():
                    futures[owner] = executor.submit(worker_fn, [items[i] for i in indices])
            for owner, indices in groups.items():
                try:
                    if owner in futures:
                        outputs = futures[owner].result()
                    else:
                        outputs = worker_fn([items[i] for i in indices])
                except EncoderRequestError as exc:
                    if on_error is None:
                        raise
                    on_error(indices, exc)
                    continue
                for i, out in zip(indices, outputs, strict=True):
                    results[i] = out
        finally:
            pending = [fut for fut in futures.values() if not fut.done()]
            for fut in pending:
                fut.cancel()
            if pending:
                wait(pending)
        return results

    def interrupt(self) -> None:
        """Wake blocked calls before the model joins its worker threads."""
        for endpoint in (*self.main, *self.early):
            endpoint.interrupt()

    def close(self) -> None:
        self._resources.close()
