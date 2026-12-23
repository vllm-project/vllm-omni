# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unix-socket server, CUDA IPC connector, and V1 request loop for independent encoders."""

from __future__ import annotations

import argparse
import copy
import json
import queue
import shutil
import signal
import socket
import socketserver
import threading
from collections.abc import Callable, Iterable
from concurrent.futures import Future
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, cast
from uuid import uuid4

import torch
from vllm import SamplingParams
from vllm.config import ECTransferConfig
from vllm.distributed.ec_transfer import get_ec_transfer
from vllm.distributed.ec_transfer.ec_connector.example_connector import ECExampleConnector
from vllm.logger import init_logger
from vllm.multimodal.inputs import (
    MultiModalBatchedField,
    MultiModalFeatureSpec,
    MultiModalFieldElem,
    MultiModalKwargsItem,
    PlaceholderRange,
)
from vllm.v1.engine.core import EngineCore
from vllm.v1.request import Request

from .transport import (
    IpcSlot,
    check_socket_directory,
    ec_temp_dir,
    receive_message,
    resolve_encoder_revision,
    send_message,
)

logger = init_logger(__name__)

# Returns (scoped_payload, touched_sessions). Every touched session key must use
# the ``(peer, session_id)`` tuple format so explicit ``release`` messages and
# disconnect cleanup match the same keys.
ScopePayloadHook = Callable[[str, str, Any], tuple[Any, Iterable[Any]]]


@dataclass
class EncoderWork:
    operation: str
    payload: object
    key: str = field(default_factory=lambda: uuid4().hex)
    result: Future = field(default_factory=Future)
    descriptor: tuple | None = None
    error: str | None = None
    slot: IpcSlot | None = None
    spans: list[tuple[int, int]] | None = None

    def reply(self, ok: bool, value: object) -> None:
        if self.slot is not None:
            self.slot.sent.record()
        self.result.set_result((ok, value))

    def request(self, index: int, modality: str, rows: int, budget: int) -> Request:
        """Reserve the model's estimated encoder rows for one atomic operation."""
        if rows > budget:
            raise ValueError(f"Encoder batch requires {rows} rows, exceeding the engine budget {budget}")
        rows = max(rows, 1)
        item = MultiModalKwargsItem(
            {
                "duplex_slot": MultiModalFieldElem(
                    data=torch.tensor(index, device="cpu"), field=MultiModalBatchedField(keep_on_cpu=True)
                )
            }
        )
        feature = MultiModalFeatureSpec(
            data=item, modality=modality, identifier=self.key, mm_position=PlaceholderRange(offset=0, length=rows)
        )
        return Request(
            request_id=self.key,
            prompt_token_ids=[0] * rows,
            sampling_params=SamplingParams(max_tokens=1),
            pooling_params=None,
            mm_features=[feature],
        )


class EncoderProducer(Protocol):
    """Model interface stepped by ``run_encoder_step()``.

    The model's ``embed_multimodal()`` receives a batched ``duplex_slot`` tensor
    of indices into ``self.pending`` corresponding to the scheduled requests.
    """

    pending: list[EncoderWork]
    pending_by_key: dict[str, EncoderWork]

    def prepare_request(self, work: EncoderWork, index: int, budget: int) -> Request: ...

    def discard_state(self, work: EncoderWork) -> None: ...


class EncoderIPCConnector(ECExampleConnector):
    """Publish scheduled encoder outputs to a peer CUDA IPC slot, else host EC."""

    pending_by_key: dict[str, EncoderWork] | None = None

    def save_caches(self, encoder_cache: dict[str, torch.Tensor], mm_hash: str, **kwargs: Any) -> None:
        work = self.pending_by_key.get(mm_hash) if self.pending_by_key is not None else None
        if work is None:
            super().save_caches(encoder_cache, mm_hash, **kwargs)
            return
        if work.descriptor is None or work.descriptor[0] is None:
            return
        packed = encoder_cache[mm_hash]
        buffer = work.slot.buffer if work.slot is not None else None
        try:
            if buffer is None or packed.nbytes > buffer.numel() or packed.device != buffer.device:
                super().save_caches(encoder_cache, mm_hash, **kwargs)
                return
            buffer[: packed.nbytes].view(packed.dtype).view_as(packed).copy_(packed)
        except Exception as exc:  # noqa: BLE001
            work.error = f"Failed to publish encoder embeddings: {exc or type(exc).__name__}"
            return
        location = {"dtype": str(packed.dtype).removeprefix("torch."), "shape": tuple(packed.shape)}
        work.descriptor = (location, *work.descriptor[1:])


def run_encoder_step(engine: EngineCore, model: EncoderProducer, batch: list[EncoderWork]) -> None:
    budget = engine.vllm_config.scheduler_config.max_num_batched_tokens
    pending = model.pending
    pending_by_key = model.pending_by_key

    def fail(work: EncoderWork, reason: str) -> None:
        model.discard_state(work)
        work.reply(False, reason)

    try:
        for work in batch:
            if work.operation == "release":
                model.discard_state(work)
                continue
            if work.slot is not None:
                work.slot.received.wait()
            try:
                request = model.prepare_request(work, len(pending), budget)
            except Exception as exc:  # noqa: BLE001
                fail(work, str(exc) or type(exc).__name__)
                continue
            engine.add_request(request)
            pending.append(work)
            pending_by_key[work.key] = work
        waiting = {work.key: work for work in pending}
        while waiting:
            outputs, executed = engine.step()
            engine.post_step(executed)
            for response in outputs.values():
                for item in response.outputs:
                    if not item.finished:
                        continue
                    work = waiting.pop(item.request_id)
                    if work.error is None and (
                        work.descriptor is None or work.key not in (item.ec_transfer_params or {})
                    ):
                        work.error = "Encoder did not publish the requested embeddings"
                    if work.error is not None:
                        fail(work, work.error)
                    else:
                        work.reply(True, work.descriptor)
            if not executed and waiting:
                raise RuntimeError("Encoder scheduler made no progress")
    finally:
        for work in batch:
            if work.operation != "release" and not work.result.done():
                fail(work, "Encoder step failed")
        pending.clear()
        pending_by_key.clear()


class EncoderConnection(socketserver.BaseRequestHandler):
    """Keep each peer connection's IPC slot and scoped session state private."""

    server: EncoderServer  # type: ignore[assignment]

    def handle(self) -> None:
        slot = None
        resources = ExitStack()
        peer = uuid4().hex
        sessions: set[Any] = set()
        last_key: str | None = None
        try:
            send_message(self.request, self.server.info)
            while True:
                message = receive_message(self.request)
                operation, payload = message[:2]
                timed = len(message) == 3 and message[2] is True
                if operation == "open_ipc":
                    if not self.server.ipc or slot is not None:
                        return
                    slot, handle = IpcSlot.accept(resources, self.server.device, payload)
                    if slot is not None:
                        resources.callback(slot.sent.synchronize)
                    send_message(self.request, (True, handle))
                    continue
                if operation == "release":
                    session = (peer, payload)
                    sessions.discard(session)
                    self.server.inbox.put(EncoderWork(operation, session))
                    continue
                touched: tuple[Any, ...] = ()
                if self.server.scope_payload is not None:
                    payload, touched_iter = self.server.scope_payload(peer, operation, payload)
                    touched = tuple(touched_iter)
                    sessions.update(touched)
                work = EncoderWork(operation, payload, slot=slot, spans=[] if timed else None)
                self.server.inbox.put(work)
                reply = work.result.result()
                if reply[0] and isinstance(reply[1][0], dict):
                    last_key = None
                elif reply[0] and reply[1][0] is not None:
                    last_key = work.key
                else:
                    if not reply[0] and touched:
                        sessions.difference_update(touched)
                    shutil.rmtree(self.server.directory / work.key, ignore_errors=True)
                    last_key = None
                if reply[0] and timed:
                    reply = (True, (reply[1], work.spans))
                send_message(self.request, reply)
        except (EOFError, OSError):
            return
        finally:
            for session in sessions:
                self.server.inbox.put(EncoderWork("release", session))
            if last_key:
                shutil.rmtree(self.server.directory / last_key, ignore_errors=True)
            resources.close()


class EncoderServer(socketserver.ThreadingUnixStreamServer):
    """Serve ordered encoder RPCs over a Unix socket and step a V1 ``EngineCore``."""

    daemon_threads = True

    def __init__(
        self,
        path: Path,
        directory: Path,
        engine: EngineCore,
        *,
        ipc: bool = False,
        capabilities: object = None,
        device: object | None = None,
        scope_payload: ScopePayloadHook | None = None,
    ):
        self.inbox: queue.Queue[EncoderWork | None] = queue.Queue()
        self.directory = Path(directory)
        self.engine = engine
        self.model = engine.model_executor.driver_worker.worker.get_model()
        mc = engine.vllm_config.model_config
        self.ipc = ipc
        if capabilities is None and hasattr(self.model, "encoder_capabilities"):
            capabilities = self.model.encoder_capabilities()
        if device is None:
            device = getattr(self.model, "encoder_device", None)
        if device is None:
            device_cfg = getattr(engine.vllm_config, "device_config", None)
            device = getattr(device_cfg, "device", None)
        self.device = device
        self.scope_payload: ScopePayloadHook | None = scope_payload or getattr(self.model, "scope_payload", None)
        revision = resolve_encoder_revision(mc.revision)
        self.info = (mc.model, revision, str(mc.dtype), str(directory), capabilities)
        super().__init__(str(path), EncoderConnection)

    def _watch_owner(self, owner: socket.socket) -> None:
        try:
            owner.recv(1)
        finally:
            self.inbox.put(None)

    def run(self, owner: socket.socket | None = None) -> None:
        if owner is not None:
            from vllm.platforms import current_platform
            from vllm.utils.platform_utils import cuda_get_device_properties

            gpu = cuda_get_device_properties(current_platform.current_device(), ("uuid",), init_cuda=True)[0]
            send_message(owner, (self.server_address, str(gpu)))
            threading.Thread(target=self._watch_owner, args=(owner,), daemon=True).start()
        thread = threading.Thread(target=self.serve_forever, daemon=True)
        thread.start()
        logger.info("Encoder engine ready at %s", self.server_address)
        limit = self.engine.vllm_config.scheduler_config.max_num_seqs
        try:
            while (first := self.inbox.get()) is not None:
                batch = [first]
                scheduled = 0 if first.operation == "release" else 1
                stopping = False
                while scheduled < limit:
                    try:
                        work = self.inbox.get_nowait()
                    except queue.Empty:
                        break
                    if work is None:
                        stopping = True
                        break
                    batch.append(work)
                    if work.operation != "release":
                        scheduled += 1
                if stopping:
                    for item in batch:
                        if item.operation != "release" and not item.result.done():
                            item.reply(False, "Encoder server shutting down")
                    return
                run_encoder_step(self.engine, self.model, batch)
        finally:
            self.shutdown()
            thread.join()


def _set_death_signal(sig: int) -> None:
    from vllm_omni.engine.stage_init_utils import set_death_signal

    set_death_signal(sig)


def add_encoder_server_args(
    parser: argparse.ArgumentParser,
    *,
    default_max_num_batched_tokens: int = 16384,
) -> argparse.ArgumentParser:
    """Register standard CLI arguments for a standalone V1 encoder server."""
    parser.add_argument("--model", required=True)
    address = parser.add_mutually_exclusive_group(required=True)
    address.add_argument("--socket-path", type=Path)
    address.add_argument("--control-fd", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--revision")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.2)
    parser.add_argument("--max-num-seqs", type=int, default=16)
    parser.add_argument("--max-num-batched-tokens", type=int, default=default_max_num_batched_tokens)
    parser.add_argument("--ec-transfer-config", type=json.loads)
    parser.add_argument("--hf-overrides", type=json.loads, default={}, help=argparse.SUPPRESS)
    return parser


def serve_encoder_engine(
    args: Any,
    build_engine: Callable[[Any, ECTransferConfig], EngineCore],
    *,
    transfer: ECTransferConfig | None = None,
    ipc: bool | None = None,
) -> None:
    """Run an independent V1 encoder-only ``EngineCore`` behind ``EncoderServer``."""
    explicit_transfer = transfer is not None or args.ec_transfer_config is not None
    if transfer is None:
        resolved = ECTransferConfig(
            **(
                args.ec_transfer_config
                if args.ec_transfer_config is not None
                else {"ec_connector": "ECExampleConnector", "ec_role": "ec_producer"}
            )
        )
    else:
        resolved = copy.copy(transfer)
        resolved.ec_connector_extra_config = dict(transfer.ec_connector_extra_config)
    if not resolved.is_encode_only or resolved.ec_connector != "ECExampleConnector":
        raise ValueError("Independent encoder engine requires an ECExampleConnector ec_producer")
    use_ipc = (args.control_fd is not None and not explicit_transfer) if ipc is None else ipc
    root = resolved.ec_connector_extra_config.get("shared_storage_path")
    with ExitStack() as resources:
        directory = resources.enter_context(ec_temp_dir(root))
        owner = None
        if args.control_fd is not None:
            _set_death_signal(signal.SIGTERM)
            owner = resources.enter_context(socket.socket(fileno=args.control_fd))
            path = Path(directory).absolute() / "encoder.sock"
        else:
            path = args.socket_path.absolute()
        check_socket_directory(path)
        signal.signal(signal.SIGTERM, signal.default_int_handler)
        resolved.ec_connector_extra_config["shared_storage_path"] = directory
        resolved.ec_connector = "EncoderIPCConnector"
        resolved.ec_connector_module_path = EncoderIPCConnector.__module__
        try:
            engine = build_engine(args, resolved)
        except KeyboardInterrupt:
            return
        try:
            with EncoderServer(path, Path(directory), engine, ipc=use_ipc) as server:
                connector = cast(EncoderIPCConnector, get_ec_transfer())
                connector.pending_by_key = server.model.pending_by_key
                try:
                    server.run(owner)
                except KeyboardInterrupt:
                    pass
                finally:
                    path.unlink(missing_ok=True)
        finally:
            engine.shutdown()
