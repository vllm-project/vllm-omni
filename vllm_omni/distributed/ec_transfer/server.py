# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unix-socket server, CUDA IPC connector, and V1 request loop for independent encoders."""

from __future__ import annotations

import argparse
import json
import queue
import shutil
import signal
import socket
import socketserver
import threading
from collections.abc import Callable, Iterable
from concurrent.futures import Future
from contextlib import ExitStack, suppress
from dataclasses import dataclass, field
from pathlib import Path
from time import monotonic_ns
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
    pack_embeddings,
    receive_message,
    resolve_encoder_revision,
    send_message,
)

logger = init_logger(__name__)


@dataclass
class EncoderWork:
    operation: str
    payload: Any
    key: str = field(default_factory=lambda: uuid4().hex)
    result: Future = field(default_factory=Future)
    descriptor: tuple | None = None
    error: str | None = None
    slot: IpcSlot | None = None
    spans: list[tuple[int, int]] | None = None
    exclusive: bool = False

    def reply(self, ok: bool, value: object) -> None:
        if self.slot is not None:
            self.slot.sent.record()
        self.payload = None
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


class EncoderProducerMixin:
    """Reusable V1 producer protocol for models served by ``EncoderServer``.

    Subclasses call ``_init_encoder_producer()`` in ``__init__`` and implement
    ``prepare_request()`` and ``dispatch_encoder_work()``.
    """

    pending: list[EncoderWork]
    pending_by_key: dict[str, EncoderWork]

    def _init_encoder_producer(self) -> None:
        self.pending = []
        self.pending_by_key = {}

    def discard_state(self, work: EncoderWork) -> None:
        """Clean up stateful session entries after release or failure (no-op for stateless models)."""

    def dispatch_encoder_work(self, operation: str, payload: Any) -> Any:
        raise NotImplementedError

    def _encoder_hidden_size(self) -> int:
        config = getattr(self, "config", None)
        hidden = getattr(config, "hidden_size", None)
        if hidden is None:
            hidden = getattr(getattr(config, "text_config", None), "hidden_size", None)
        return int(hidden) if hidden is not None else 1

    def _empty_encoder_output(self) -> torch.Tensor:
        hidden = self._encoder_hidden_size()
        param = next(self.parameters(), None) if hasattr(self, "parameters") else None  # type: ignore[misc]
        if param is not None:
            return param.new_empty((0, hidden))
        return torch.empty((0, hidden))

    def get_mrope_input_positions(
        self,
        input_tokens: list[int],
        mm_features: list[Any] | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, int]:
        """Return linear M-RoPE positions for synthetic ``duplex_slot`` encoder requests."""
        if mm_features and all(f.data is not None and "duplex_slot" in f.data for f in mm_features):
            seq_len = len(input_tokens)
            return torch.arange(seq_len, dtype=torch.long).unsqueeze(0).expand(3, seq_len).clone(), 0
        return super().get_mrope_input_positions(input_tokens, mm_features, **kwargs)  # type: ignore[misc]

    def embed_multimodal(self, *, duplex_slot=None, **kwargs):
        if duplex_slot is None:
            return super().embed_multimodal(**kwargs)  # type: ignore[misc]
        return [self._encode_work(self.pending[i]) for i in duplex_slot.tolist()]

    def _dispatch_timed(self, works: list[EncoderWork], operation: str, payload: Any) -> Any:
        """Time the host dispatch once per batch, outside the queue and EC transfer."""
        if not any(work.spans is not None for work in works):
            return self.dispatch_encoder_work(operation, payload)
        start = monotonic_ns()
        try:
            return self.dispatch_encoder_work(operation, payload)
        finally:
            end = monotonic_ns()
            for work in works:
                if work.spans is not None:
                    work.spans.append((start, end))

    def _encode_work(self, work: EncoderWork, output: Any = None) -> torch.Tensor:
        try:
            if output is None:
                output = self._dispatch_timed([work], work.operation, work.payload)
            packed, layout, rows = pack_embeddings(output)
            work.descriptor = (work.key if packed is not None else None, layout, rows)
            if packed is not None:
                return packed
        except Exception as exc:  # noqa: BLE001
            return self._failed_work(work, exc)
        return self._empty_encoder_output()

    def _failed_work(self, work: EncoderWork, exc: Exception) -> torch.Tensor:
        work.error = str(exc) or type(exc).__name__
        return self._empty_encoder_output()


class EncoderIPCConnector(ECExampleConnector):
    """Publish scheduled encoder outputs to a peer CUDA IPC slot, else host EC."""

    pending_by_key: dict[str, EncoderWork] | None = None

    def save_caches(self, encoder_cache: dict[str, torch.Tensor], mm_hash: str, **kwargs: Any) -> None:
        work = self.pending_by_key.get(mm_hash) if self.pending_by_key is not None else None
        if work is None:
            super().save_caches(encoder_cache, mm_hash, **kwargs)
            return
        try:
            if work.descriptor is None or work.descriptor[0] is None:
                return
            packed = encoder_cache[mm_hash]
            buffer = work.slot.buffer if work.slot is not None else None
            if buffer is None or packed.nbytes > buffer.numel() or packed.device != buffer.device:
                super().save_caches(encoder_cache, mm_hash, **kwargs)
                return
            buffer[: packed.nbytes].view(packed.dtype).view_as(packed).copy_(packed)
            location = {"dtype": str(packed.dtype).removeprefix("torch."), "shape": tuple(packed.shape)}
            work.descriptor = (location, *work.descriptor[1:])
        except Exception as exc:  # noqa: BLE001
            work.error = f"Failed to publish encoder embeddings: {exc or type(exc).__name__}"
        finally:
            encoder_cache.pop(mm_hash, None)


def run_encoder_step(engine: EngineCore, model: EncoderProducer, batch: list[EncoderWork]) -> None:
    budget = engine.vllm_config.scheduler_config.max_num_batched_tokens
    pending = model.pending
    pending_by_key = model.pending_by_key

    def fail(work: EncoderWork, reason: str) -> None:
        model.discard_state(work)
        work.reply(False, reason)

    waiting: dict[str, EncoderWork] = {}

    def drain() -> None:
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

    try:
        for work in batch:
            if work.operation == "release":
                model.discard_state(work)
                continue
            if work.slot is not None:
                work.slot.received.wait()
            try:
                work.exclusive = len(batch) == 1
                request = model.prepare_request(work, len(pending), budget)
            except Exception as exc:  # noqa: BLE001
                fail(work, str(exc) or type(exc).__name__)
                continue
            if work.exclusive:
                drain()
            try:
                engine.add_request(request)
            except Exception as exc:  # noqa: BLE001
                fail(work, str(exc) or type(exc).__name__)
                continue
            pending.append(work)
            pending_by_key[work.key] = work
            waiting[work.key] = work
            if work.exclusive:
                drain()
        drain()
    finally:
        if waiting:
            abort = getattr(engine, "abort_requests", None)
            if callable(abort):
                try:
                    abort(list(waiting))
                except Exception:  # noqa: BLE001
                    logger.warning("Failed to abort unfinished encoder requests", exc_info=True)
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
                del message, payload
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


class _WorkInbox(queue.Queue["EncoderWork | None"]):
    """Unbounded work queue that fails late submissions once closed during shutdown."""

    def __init__(self) -> None:
        super().__init__()
        self._close_lock = threading.Lock()
        self._closed = False

    def put(self, item: EncoderWork | None, block: bool = True, timeout: float | None = None) -> None:
        with self._close_lock:
            if self._closed:
                if item is not None:
                    EncoderServer._fail_pending_works((item,))
                return
            super().put(item, block=block, timeout=timeout)

    def close_and_drain(self) -> list[EncoderWork]:
        with self._close_lock:
            self._closed = True
            leftover: list[EncoderWork] = []
            while True:
                try:
                    item = self.get_nowait()
                except queue.Empty:
                    return leftover
                if item is not None:
                    leftover.append(item)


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
    ):
        self.inbox: _WorkInbox = _WorkInbox()
        self._state_lock = threading.Lock()
        self._stopping = False
        self._active_sockets: set[socket.socket] = set()
        self.directory = Path(directory)
        self.engine = engine
        self.model = engine.model_executor.driver_worker.worker.get_model()
        mc = engine.vllm_config.model_config
        self.ipc = ipc
        capabilities = self.model.encoder_capabilities() if hasattr(self.model, "encoder_capabilities") else None
        device = getattr(self.model, "encoder_device", None)
        if device is None:
            device = getattr(getattr(engine.vllm_config, "device_config", None), "device", None)
        self.device = device
        self.scope_payload: Callable[[str, str, Any], tuple[Any, Iterable[Any]]] | None = getattr(
            self.model, "scope_payload", None
        )
        revision = resolve_encoder_revision(mc.revision)
        self.info = (mc.model, revision, str(mc.dtype), str(directory), capabilities)
        super().__init__(str(path), EncoderConnection)

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        with self._state_lock:
            if self._stopping:
                self.shutdown_request(request)
                return
            self._active_sockets.add(request)
        try:
            super().process_request_thread(request, client_address)
        finally:
            with self._state_lock:
                self._active_sockets.discard(request)

    def _watch_owner(self, owner: socket.socket) -> None:
        try:
            owner.recv(1)
        finally:
            self.inbox.put(None)

    @staticmethod
    def _fail_pending_works(works: Iterable[EncoderWork]) -> None:
        for item in works:
            if item.operation != "release" and not item.result.done():
                item.reply(False, "Encoder server shutting down")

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
                    self._fail_pending_works(batch)
                    return
                run_encoder_step(self.engine, self.model, batch)
        finally:
            self.shutdown()
            thread.join()
            with self._state_lock:
                self._stopping = True
                active = list(self._active_sockets)
            self._fail_pending_works(self.inbox.close_and_drain())
            for conn in active:
                with suppress(OSError):
                    conn.shutdown(socket.SHUT_RDWR)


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
    parser.add_argument("--enforce-eager", action="store_true", help=argparse.SUPPRESS)
    return parser


def build_encoder_engine_args(
    args: Any,
    transfer: ECTransferConfig,
    *,
    model_arch: str,
    model_stage: str,
    **overrides: Any,
):
    """Build standard V1 encoder-only ``OmniEngineArgs`` with model-specific overrides."""
    from vllm_omni.engine.arg_utils import OmniEngineArgs

    kwargs: dict[str, Any] = {
        "model": args.model,
        "revision": args.revision,
        "model_arch": model_arch,
        "model_stage": model_stage,
        "trust_remote_code": args.trust_remote_code,
        "dtype": args.dtype,
        "worker_cls": "auto",
        "ec_transfer_config": transfer,
        "mm_encoder_only": True,
        "enforce_eager": args.control_fd is None or bool(getattr(args, "enforce_eager", False)),
        "enable_prefix_caching": False,
        "max_num_seqs": args.max_num_seqs,
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "max_model_len": args.max_num_batched_tokens,
        "async_scheduling": False,
        "distributed_executor_backend": "uni",
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "hf_overrides": dict(getattr(args, "hf_overrides", None) or {}),
        "mm_processor_cache_gb": 0,
    }
    kwargs.update(overrides)
    return OmniEngineArgs(**kwargs)


def serve_encoder_engine(
    args: Any,
    build_engine: Callable[[Any, ECTransferConfig], EngineCore],
) -> None:
    """Run an independent V1 encoder-only ``EngineCore`` behind ``EncoderServer``."""
    explicit_transfer = args.ec_transfer_config is not None
    resolved = ECTransferConfig(
        **(
            args.ec_transfer_config
            if explicit_transfer
            else {"ec_connector": "ECExampleConnector", "ec_role": "ec_producer"}
        )
    )
    resolved.ec_connector_extra_config = dict(resolved.ec_connector_extra_config)
    if not resolved.is_encode_only or resolved.ec_connector != "ECExampleConnector":
        raise ValueError("Independent encoder engine requires an ECExampleConnector ec_producer")
    use_ipc = args.control_fd is not None and not explicit_transfer
    root = resolved.ec_connector_extra_config.get("shared_storage_path")
    with ExitStack() as resources:
        directory = resources.enter_context(ec_temp_dir(root))
        owner = None
        if args.control_fd is not None:
            from vllm_omni.engine.stage_init_utils import set_death_signal

            set_death_signal(signal.SIGTERM)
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


def _load_registered_model_cls(registry: Any, architectures: Iterable[str]) -> type[Any]:
    for arch in architectures:
        model_cls = registry._try_load_model_cls(arch)
        if model_cls is not None:
            return model_cls
    raise ValueError(f"Could not resolve model architecture from {list(architectures)!r}")


def _create_generic_engine(args: Any, transfer: ECTransferConfig) -> EngineCore:
    from vllm.model_executor.models.registry import ModelRegistry
    from vllm.transformers_utils.config import get_config
    from vllm.v1.executor.uniproc_executor import UniProcExecutor

    from vllm_omni.engine.arg_utils import register_omni_models_to_vllm

    from .stateless import make_generic_encoder_producer, resolve_external_encoder_spec

    register_omni_models_to_vllm()
    if args.target_arch:
        target_cls = _load_registered_model_cls(ModelRegistry, [args.target_arch])
        spec = resolve_external_encoder_spec(target_cls, args.model_stage)
    else:
        hf_config = get_config(args.model, trust_remote_code=args.trust_remote_code, revision=args.revision)
        architectures = getattr(hf_config, "architectures", None) or []
        outer_cls = _load_registered_model_cls(ModelRegistry, architectures)
        spec = resolve_external_encoder_spec(outer_cls, args.model_stage)
        target_cls = _load_registered_model_cls(ModelRegistry, [spec.model_arch]) if spec.model_arch else outer_cls
    producer_cls = make_generic_encoder_producer(target_cls, spec)
    ModelRegistry.register_model(producer_cls.__name__, producer_cls)
    # Generic stateless encoders stay eager (no LM CUDA graphs or model-specific tower graphs).
    overrides: dict[str, Any] = {"enforce_eager": True}
    if spec.limit_mm_per_prompt is not None:
        overrides["limit_mm_per_prompt"] = dict(spec.limit_mm_per_prompt)
    engine_args = build_encoder_engine_args(
        args,
        transfer,
        model_arch=producer_cls.__name__,
        model_stage=args.model_stage or spec.model_stage or "thinker",
        **overrides,
    )
    return EngineCore(engine_args.create_engine_config(), UniProcExecutor, collect_stats=False)


def main() -> None:
    """Universal CLI entrypoint for stateless ``SupportsMultiModal`` encoder engines."""
    parser = add_encoder_server_args(
        argparse.ArgumentParser(description=__doc__),
        default_max_num_batched_tokens=32768,
    )
    parser.add_argument("--target-arch", default=None, help="Model architecture to host in the encoder-only engine.")
    parser.add_argument("--model-stage", default=None, help="Stage name (e.g. 'thinker') for multi-stage models.")
    serve_encoder_engine(parser.parse_args(), _create_generic_engine)


if __name__ == "__main__":
    main()
