# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Standalone MiniCPM-o duplex encoder using the vLLM V1 encoder-only engine."""

from __future__ import annotations

import argparse
import json
import queue
import shutil
import signal
import socket
import socketserver
import threading
from concurrent.futures import Future
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from time import monotonic_ns
from types import SimpleNamespace
from typing import cast
from uuid import uuid4

import torch
from torch.utils._pytree import tree_map_only
from transformers import BatchFeature
from vllm import SamplingParams
from vllm.config import ECTransferConfig
from vllm.distributed.ec_transfer import get_ec_transfer
from vllm.distributed.ec_transfer.ec_connector.example_connector import ECExampleConnector
from vllm.logger import init_logger
from vllm.model_executor.models.registry import ModelRegistry
from vllm.multimodal.inputs import (
    MultiModalBatchedField,
    MultiModalFeatureSpec,
    MultiModalFieldElem,
    MultiModalKwargsItem,
    PlaceholderRange,
)
from vllm.v1.engine.core import EngineCore
from vllm.v1.executor.uniproc_executor import UniProcExecutor
from vllm.v1.request import Request

from vllm_omni.engine.arg_utils import OmniEngineArgs
from vllm_omni.engine.stage_init_utils import set_death_signal

from ..config import patch_minicpmo_remote_config
from ..minicpmo_4_5_omni_llm import MiniCPMO45OmniLLMForConditionalGeneration
from .encoder_transport import (
    _DEFAULT_ENCODER_TOKEN_BUDGET,
    _audio_rows,
    _check_socket_directory,
    _ec_temp_dir,
    _encoder_revision,
    _IpcSlot,
    _mapped_vision_inputs,
    _pack_embeddings,
    _receive,
    _send,
)
from .stage0 import MiniCPMO45Stage0DuplexRuntime, _MiniCPMO45AudioEncodeRequest

logger = init_logger(__name__)


class _ProducerRuntime(MiniCPMO45Stage0DuplexRuntime):
    _weak_owner_default = True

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


@dataclass
class _Work:
    operation: str
    payload: object
    key: str = field(default_factory=lambda: uuid4().hex)
    result: Future = field(default_factory=Future)
    descriptor: tuple | None = None
    error: str | None = None
    slot: _IpcSlot | None = None
    spans: list[tuple[int, int]] | None = None

    def reply(self, ok: bool, value: object) -> None:
        if self.slot is not None:
            self.slot.sent.record()
        self.result.set_result((ok, value))

    def request(self, index: int, query_num: int, budget: int) -> Request:
        """Reserve encoder rows for an atomic duplex batch in the V1 scheduler."""
        modality = "audio" if self.operation in ("audio", "reference") else "image"
        if self.operation == "vision":
            rows = query_num * sum(len(slices) for frame in self.payload for slices in frame["pixel_values"])
        elif self.operation == "audio":
            rows = sum(_audio_rows(features) for _, _, features in self.payload)
        elif self.operation == "reference":
            rows = (len(self.payload) + 639) // 640
        elif self.operation == "multimodal":
            rows = budget
        else:
            raise ValueError(f"Unknown duplex encoder operation {self.operation!r}")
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


class MiniCPMOIPCConnector(ECExampleConnector):
    """Publish each scheduled output to its CUDA slot or host EC entry."""

    pending_by_key: dict[str, _Work] | None = None

    def save_caches(self, encoder_cache, mm_hash, **kwargs) -> None:
        work = self.pending_by_key.get(mm_hash) if self.pending_by_key is not None else None
        if work is None:
            return super().save_caches(encoder_cache, mm_hash, **kwargs)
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
            work.error = f"Failed to publish MiniCPM-o encoder embeddings: {exc or type(exc).__name__}"
            return
        location = {"dtype": str(packed.dtype).removeprefix("torch."), "shape": tuple(packed.shape)}
        work.descriptor = (location, *work.descriptor[1:])


class MiniCPMODuplexEncoder(MiniCPMO45OmniLLMForConditionalGeneration):
    """One UniProcExecutor owns both the pending CPU batches and the encoder weights."""

    def __init__(self, *, vllm_config, prefix: str = ""):
        patch_minicpmo_remote_config(vllm_config.model_config.hf_config)
        super().__init__(vllm_config=vllm_config, prefix=prefix, encoder_only=True)
        with torch.device("cpu"):
            self.runtime = _ProducerRuntime(
                self, model_path=vllm_config.model_config.model, device=str(vllm_config.device_config.device)
            )
        self.pending: list[_Work] = []
        self.pending_by_key: dict[str, _Work] = {}

    def load_weights(self, weights):
        return super().load_weights(
            (key, value)
            for key, value in weights
            if key.startswith(("vpm.", "resampler.", "apm.", "audio_projection_layer."))
        )

    def embed_multimodal(self, *, duplex_slot=None, **kwargs):
        if duplex_slot is None:
            return super().embed_multimodal(**kwargs)
        works = [self.pending[i] for i in duplex_slot.tolist()]
        if len(works) == 1:
            return [self._encode(works[0])]
        results = []
        group: list[_Work] = []
        sessions = set()
        for work in works:
            compatible = work.operation == "vision" and self.runtime.thinker.vision_packed_encode
            owners = set()
            if work.operation == "audio":
                owners = {sid for sid, _, _ in work.payload}
                compatible = (
                    self.runtime.batches_audio_encoder()
                    and None not in owners
                    and len(owners) == len(work.payload)
                    and all(idx == 0 or sid in self.runtime.sessions for sid, idx, _ in work.payload)
                )
            if group and (not compatible or work.operation != group[0].operation or sessions.intersection(owners)):
                results.extend(self._encode_group(group))
                group.clear()
                sessions.clear()
            if compatible:
                group.append(work)
                sessions.update(owners)
            else:
                results.append(self._encode(work))
        if group:
            results.extend(self._encode_group(group))
        return results

    def _dispatch(self, group: list[_Work], payload):
        """Time the host dispatch once per batch, outside the queue and EC transfer."""
        operation = group[0].operation
        if not any(work.spans is not None for work in group):
            return self.runtime.dispatch(operation, payload)
        start = monotonic_ns()
        try:
            return self.runtime.dispatch(operation, payload)
        finally:
            end = monotonic_ns()
            for work in group:
                if work.spans is not None:
                    work.spans.append((start, end))

    def _encode_group(self, group: list[_Work]) -> list[torch.Tensor]:
        """Run compatible slots once, keeping the EC descriptor private to each request."""
        if len(group) == 1:
            return [self._encode(group[0])]
        operation = group[0].operation
        payload = [item for work in group for item in work.payload]
        try:
            output = self._dispatch(group, payload)
            if output is None or len(output) != len(payload):
                raise ValueError("MiniCPM-o encoder returned an incomplete batch")
        except Exception as exc:  # noqa: BLE001
            if operation == "vision":
                return [self._encode(work) for work in group]
            return [self._failed_work(work, exc) for work in group]
        results = []
        start = 0
        for work in group:
            end = start + len(work.payload)
            results.append(self._encode(work, output[start:end]))
            start = end
        return results

    def _encode(self, work: _Work, output=None) -> torch.Tensor:
        try:
            if output is None:
                output = self._dispatch([work], work.payload)
            packed, layout, rows = _pack_embeddings(output)
            work.descriptor = (work.key if packed is not None else None, layout, rows)
            if packed is not None:
                return packed
        except Exception as exc:  # noqa: BLE001
            return self._failed_work(work, exc)
        return next(self.parameters()).new_empty((0, self.config.hidden_size))

    def _failed_work(self, work, exc):
        work.error = str(exc) or type(exc).__name__
        return next(self.parameters()).new_empty((0, self.config.hidden_size))


def _create_engine(args, transfer: ECTransferConfig) -> EngineCore:
    ModelRegistry.register_model("MiniCPMODuplexEncoder", MiniCPMODuplexEncoder)
    engine_args = OmniEngineArgs(
        model=args.model,
        revision=args.revision,
        model_arch="MiniCPMODuplexEncoder",
        model_stage="llm",
        session_mode="duplex",
        duplex_max_sessions=max(args.max_num_seqs, 16),
        trust_remote_code=args.trust_remote_code,
        dtype=args.dtype,
        worker_cls="auto",
        ec_transfer_config=transfer,
        mm_encoder_only=True,
        enforce_eager=True,
        enable_prefix_caching=False,
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=args.max_num_batched_tokens,
        max_model_len=args.max_num_batched_tokens,
        async_scheduling=False,
        distributed_executor_backend="uni",
        gpu_memory_utilization=args.gpu_memory_utilization,
        limit_mm_per_prompt={"image": 1, "audio": 1, "video": 0},
        hf_overrides={"vision_packed_encode": True},
        mm_processor_cache_gb=0,
    )
    return EngineCore(engine_args.create_engine_config(), UniProcExecutor, collect_stats=False)


def _step(engine: EngineCore, model: MiniCPMODuplexEncoder, batch: list[_Work]) -> None:
    budget = engine.vllm_config.scheduler_config.max_num_batched_tokens
    pending = model.pending
    pending_by_key = model.pending_by_key

    def fail(work: _Work, reason: str) -> None:
        if work.operation == "audio":
            for session, _, _ in work.payload:
                model.runtime.sessions.pop(session, None)
        work.reply(False, reason)

    try:
        for work in batch:
            if work.operation == "release":
                model.runtime.sessions.pop(work.payload, None)
                continue
            if work.slot is not None:
                work.slot.received.wait()
            try:
                if work.operation == "vision_ipc" and work.slot is not None:
                    work.payload = _mapped_vision_inputs(work.payload, work.slot.buffer)
                    work.operation = "vision"
                request = work.request(len(pending), model.config.query_num, budget)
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
                fail(work, "MiniCPM-o encoder step failed")
        pending.clear()
        pending_by_key.clear()


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    address = parser.add_mutually_exclusive_group(required=True)
    address.add_argument("--socket-path", type=Path)
    address.add_argument("--control-fd", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--revision")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.2)
    parser.add_argument("--max-num-seqs", type=int, default=16)
    parser.add_argument("--max-num-batched-tokens", type=int, default=_DEFAULT_ENCODER_TOKEN_BUDGET)
    parser.add_argument("--ec-transfer-config", type=json.loads)
    return parser.parse_args()


class _Connection(socketserver.BaseRequestHandler):
    """Keep each PD connection's audio history private, including on disconnect."""

    def handle(self) -> None:
        slot = None
        resources = ExitStack()
        peer = uuid4().hex
        sessions = set()
        last_key = None
        try:
            _send(self.request, self.server.info)
            while True:
                message = _receive(self.request)
                operation, payload = message[:2]
                timed = len(message) == 3 and message[2] is True
                if operation == "open_ipc":
                    if not self.server.ipc or slot is not None:
                        return
                    slot, handle = _IpcSlot.accept(resources, self.server.model.runtime.device, payload)
                    if slot is not None:
                        resources.callback(slot.sent.synchronize)
                    _send(self.request, (True, handle))
                    continue
                if operation == "release":
                    session = (peer, payload)
                    sessions.discard(session)
                    self.server.inbox.put(_Work(operation, session))
                    continue
                if operation == "audio":
                    payload = [
                        (None if sid is None else (peer, sid), index, features) for sid, index, features in payload
                    ]
                    sessions.update(sid for sid, _, _ in payload if sid is not None)
                work = _Work(operation, payload, slot=slot, spans=[] if timed else None)
                self.server.inbox.put(work)
                reply = work.result.result()
                if reply[0] and isinstance(reply[1][0], dict):
                    last_key = None
                elif reply[0] and reply[1][0] is not None:
                    last_key = work.key
                else:
                    if not reply[0] and operation == "audio":
                        sessions.difference_update(sid for sid, _, _ in payload if sid is not None)
                    shutil.rmtree(self.server.directory / work.key, ignore_errors=True)
                    last_key = None
                if reply[0] and timed:
                    reply = (True, (reply[1], work.spans))
                _send(self.request, reply)
        except (EOFError, OSError):
            return
        finally:
            for session in sessions:
                self.server.inbox.put(_Work("release", session))
            if last_key:
                shutil.rmtree(self.server.directory / last_key, ignore_errors=True)
            resources.close()


class _EncoderServer(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True

    def __init__(self, path: Path, directory: Path, engine: EngineCore, *, ipc: bool = False):
        self.inbox: queue.Queue[_Work | None] = queue.Queue()
        self.directory = directory
        self.engine = engine
        self.model = engine.model_executor.driver_worker.worker.get_model()
        mc = engine.vllm_config.model_config
        self.ipc = ipc
        revision = _encoder_revision(mc.revision)
        self.info = (mc.model, revision, str(mc.dtype), str(directory), self.model.runtime.batches_audio_encoder())
        super().__init__(str(path), _Connection)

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
            _send(owner, (self.server_address, str(gpu)))
            threading.Thread(target=self._watch_owner, args=(owner,), daemon=True).start()
        thread = threading.Thread(target=self.serve_forever, daemon=True)
        thread.start()
        logger.info("MiniCPM-o encoder engine ready at %s", self.server_address)
        limit = self.engine.vllm_config.scheduler_config.max_num_seqs
        try:
            while (first := self.inbox.get()) is not None:
                batch = [first]
                scheduled = 0 if first.operation == "release" else 1
                while scheduled < limit:
                    try:
                        work = self.inbox.get_nowait()
                    except queue.Empty:
                        break
                    if work is None:
                        return
                    batch.append(work)
                    if work.operation != "release":
                        scheduled += 1
                _step(self.engine, self.model, batch)
        finally:
            self.shutdown()
            thread.join()


def main() -> None:
    args = _parse_args()
    transfer = ECTransferConfig(
        **(
            args.ec_transfer_config
            if args.ec_transfer_config is not None
            else {"ec_connector": "ECExampleConnector", "ec_role": "ec_producer"}
        )
    )
    if not transfer.is_encode_only or transfer.ec_connector != "ECExampleConnector":
        raise ValueError("MiniCPM-o requires an ECExampleConnector ec_producer")
    ipc = args.control_fd is not None and args.ec_transfer_config is None
    transfer.ec_connector = "MiniCPMOIPCConnector"
    transfer.ec_connector_module_path = f"{__package__}.encoder_engine"
    root = transfer.ec_connector_extra_config.get("shared_storage_path")
    with ExitStack() as resources:
        directory = resources.enter_context(_ec_temp_dir(root))
        owner = None
        if args.control_fd is not None:
            set_death_signal(signal.SIGTERM)
            owner = resources.enter_context(socket.socket(fileno=args.control_fd))
            path = Path(directory).absolute() / "encoder.sock"
        else:
            path = args.socket_path.absolute()
        _check_socket_directory(path)
        signal.signal(signal.SIGTERM, signal.default_int_handler)
        transfer.ec_connector_extra_config["shared_storage_path"] = directory
        try:
            engine = _create_engine(args, transfer)
        except KeyboardInterrupt:
            return
        try:
            with _EncoderServer(path, Path(directory), engine, ipc=ipc) as server:
                connector = cast(MiniCPMOIPCConnector, get_ec_transfer())
                connector.pending_by_key = server.model.pending_by_key
                try:
                    server.run(owner)
                except KeyboardInterrupt:
                    pass
                finally:
                    path.unlink(missing_ok=True)
        finally:
            engine.shutdown()


if __name__ == "__main__":
    main()
