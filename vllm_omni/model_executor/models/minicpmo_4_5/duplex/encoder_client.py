# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Stage 0 adapter routing MiniCPM-o duplex audio/vision operations to independent encoders."""

from __future__ import annotations

import threading
import weakref
import zlib
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from functools import partial
from threading import Lock
from typing import Any

import numpy as np
import torch
from torch.utils._pytree import tree_map_only
from vllm.logger import init_logger

from vllm_omni.core.sched.duplex_stage_work import DuplexInputWork, duplex_input_work
from vllm_omni.distributed.ec_transfer.client import (
    EncoderClient,
    EncoderEndpoint,
    client_safe_error,
    parse_encoder_rpc_timeout,
    resolve_tp_group,
)
from vllm_omni.distributed.ec_transfer.errors import EncoderRequestError
from vllm_omni.distributed.ec_transfer.transport import (
    EncoderChannel,
    capture_encoder_work,
    create_device_executor,
    detach_shared_storage,
)

from ..config import resolve_vision_resampler_max_frames
from .encoder_inputs import _DEFAULT_ENCODER_TOKEN_BUDGET, _audio_rows, vision_inputs
from .policy import INTERRUPTION_KEY
from .stage0 import MiniCPMO45Stage0DuplexRuntime, _MiniCPMO45Stage0SessionState

logger = init_logger(__name__)

_LOST_HISTORY = "MiniCPM-o encoder lost audio history on this connection"


def _prepare_vision_ipc(operation: str, payload: Any):
    return vision_inputs(payload) if operation == "vision" else None


def _encode_vision_frames(client: EncoderClient, processed, *, early: bool = False):
    frames = [{k: frame[k] for k in ("pixel_values", "tgt_sizes")} for frame in processed]
    return client.call_stateless("vision", frames, early=early)


def _owner_index(session_id: Any, count: int) -> int:
    if isinstance(session_id, int):
        return session_id % count
    return zlib.crc32(str(session_id).encode()) % count


def _encoder_options(vc, config: dict) -> dict:
    """Forward only MiniCPM-o tower settings, never the Thinker's architecture or placement."""
    mc = vc.model_config
    hf = getattr(mc, "hf_config", None)
    overrides = {}
    for key in (
        "vision_packed_encode",
        "vision_fused_layers",
        "vision_batch_size",
        "encoder_cuda_graph",
        "encoder_cuda_graph_max_graphs",
        "encoder_cuda_graph_min_capture_calls",
        "encoder_cuda_graph_min_free_bytes",
        "encoder_cuda_graph_share_pools",
        "vision_cuda_graph",
        "duplex_audio_encoder_batching",
        "duplex_audio_encoder_cuda_graph",
        "duplex_audio_encoder_cuda_graph_batch_sizes",
        "duplex_audio_encoder_cuda_graph_cache_buckets",
        "duplex_audio_encoder_pinned_h2d",
        "duplex_audio_kv_page_positions",
        "duplex_overlap_encoders",
    ):
        value = getattr(hf, key, None)
        if value is not None:
            overrides[key] = value
    attention = getattr(mc, "_attn_implementation", None) or getattr(
        getattr(hf, "vision_config", None), "_attn_implementation", None
    )
    if attention is not None:
        overrides["vision_config"] = {"_attn_implementation": attention}
    audio_attention = getattr(getattr(hf, "audio_config", None), "_attn_implementation", None)
    if audio_attention is not None:
        overrides["audio_config"] = {"_attn_implementation": audio_attention}
    extra = getattr(vc, "additional_config", None) or {}
    return {
        **config,
        "enforce_eager": mc.enforce_eager,
        "duplex_max_sessions": mc.duplex_max_sessions,
        "hf_overrides": overrides,
        "vision_resampler_max_frames": resolve_vision_resampler_max_frames(
            extra, getattr(hf, "vision_batch_size", 0), is_npu=False
        ),
    }


class _Endpoint(EncoderEndpoint):
    """MiniCPM-o audio history is valid only on the connection that accepted chunk zero."""

    def __init__(self, *args, prepare_ipc=_prepare_vision_ipc, **kwargs):
        self._sessions: set[Any] = set()
        super().__init__(*args, prepare_ipc=prepare_ipc, **kwargs)

    def _open(self, *, restore_ipc: bool = False):
        self._sessions = set()
        return super()._open(restore_ipc=restore_ipc)

    def _disconnect(self):
        self._sessions.clear()
        super()._disconnect()

    def _on_release(self, session_id: Any) -> None:
        self._sessions.discard(session_id)

    def _invoke(self, channel: EncoderChannel, operation: str, payload):
        if operation != "audio":
            return super()._invoke(channel, operation, payload)
        created: set[Any] = set()
        stale: set[int] = set()
        for i, (sid, idx, _) in enumerate(payload):
            if sid is None:
                continue
            if idx == 0:
                created.add(sid)
            elif sid not in self._sessions and sid not in created:
                stale.add(i)
        valid = [unit for i, unit in enumerate(payload) if i not in stale] if stale else payload
        if not valid:
            return [EncoderRequestError(_LOST_HISTORY) for _ in payload]
        try:
            result = channel.call("audio", valid)
            if len(result) != len(valid):
                raise EncoderRequestError("MiniCPM-o encoder returned an incomplete audio batch")
        except (OSError, EOFError, RuntimeError, ValueError) as exc:
            self._sessions.difference_update(sid for sid, _, _ in valid)
            if not stale:
                raise
            if isinstance(exc, (OSError, EOFError)):
                self._transport_failed()
            reason = client_safe_error(exc)
            return [EncoderRequestError(_LOST_HISTORY if i in stale else reason) for i in range(len(payload))]
        self._sessions.update(sid for sid, index, _ in valid if sid is not None and index == 0)
        if not stale:
            return result
        outputs = iter(result)
        return [EncoderRequestError(_LOST_HISTORY) if i in stale else next(outputs) for i in range(len(payload))]


@dataclass
class _PendingVision:
    item: Any
    discarded: threading.Event
    ready: torch.Event | None = None
    result: Future = field(default_factory=Future)
    work: DuplexInputWork | None = None
    spans: list[tuple[int, int]] | None = None


class _VisionBatcher:
    """Coalesce MiniCPM-o early vision frames into background RPC micro-batches on a dedicated stream."""

    def __init__(self, encode_batch, device: torch.device | str) -> None:
        self._encode_batch = encode_batch
        self._queue: list[_PendingVision] = []
        self._lock = Lock()
        self._stream = torch.Stream(device=device)
        self._executor = create_device_executor(device, max_workers=1, thread_name_prefix="minicpmo-vision")

    def close(self) -> None:
        with self._lock:
            queued, self._queue = self._queue, []
        for entry in queued:
            entry.result.cancel()
        self._executor.shutdown(wait=True)

    def submit(
        self, items, *, discarded: threading.Event, max_queue_size: int, work: DuplexInputWork | None = None
    ) -> list[_PendingVision] | None:
        if not items or discarded.is_set():
            return None
        with self._lock:
            if len(self._queue) + len(items) > max_queue_size:
                return None
            if not self._queue:
                try:
                    self._executor.submit(self._drain)
                except (RuntimeError, OSError):
                    return None
            pending = [_PendingVision(item, discarded, work=work) for item in items]
            self._queue.extend(pending)
            return pending

    @torch.inference_mode()
    def _drain(self) -> None:
        with self._lock:
            queued, self._queue = self._queue, []
        active = [e for e in queued if not e.discarded.is_set() and e.result.set_running_or_notify_cancel()]
        if not active:
            return
        try:
            with self._stream, capture_encoder_work(any(e.work is not None for e in active)) as spans:
                encoded = self._encode_batch([e.item for e in active])
                ready = self._stream.record_event()
            if encoded is not None and len(encoded) != len(active):
                raise EncoderRequestError("MiniCPM-o encoder returned an incomplete vision batch")
        except EncoderRequestError:
            ready = encoded = None
        except Exception as exc:  # noqa: BLE001
            for entry in active:
                entry.result.set_exception(exc)
            return
        values = list(encoded) if encoded is not None else [None] * len(active)
        for entry, value in zip(active, values, strict=True):
            entry.ready = ready
            entry.spans = spans
            entry.result.set_result(value)

    @staticmethod
    def resolve_batch(items, fallback_encode):
        slots: list[Any] = []
        missing: list[Any] = []
        for entry in items:
            value = None
            raw = entry
            if isinstance(entry, _PendingVision):
                if not entry.result.cancel():
                    value = entry.result.result()
                    if value is not None and entry.work is not None and entry.spans:
                        entry.work.spans.update(entry.spans)
                    if value is not None and entry.ready is not None:
                        entry.ready.wait()
                raw = entry.item
            if value is None:
                missing.append(raw)
            else:
                logger.info_once("MiniCPM-o reused early vision embeddings")
                for block in value:
                    if block.device.type != "cpu":
                        block.record_stream(torch.accelerator.current_stream(block.device))
            slots.append(value)
        if not missing:
            return slots
        encoded = fallback_encode(missing)
        if encoded is None or len(encoded) != len(missing):
            return None
        results = iter(encoded)
        return [next(results) if value is None else value for value in slots]

    @staticmethod
    def batch_status(items) -> tuple[bool, bool]:
        if not items:
            return False, True
        ready = True
        for entry in items:
            if not isinstance(entry, _PendingVision) or entry.discarded.is_set():
                return False, True
            if not entry.result.done():
                ready = False
            elif entry.result.cancelled() or entry.result.exception() is not None or not entry.result.result():
                return False, True
        return True, ready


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
    """Bridge MiniCPM-o duplex vision/audio prefetch and prefill to ``EncoderClient``."""

    input_defer_seconds = 0.040
    _reuse_running_vision = True

    def __init__(self, stage_model, **kwargs):
        super().__init__(stage_model, **kwargs)
        vc = stage_model.vllm_config
        timeout_s = parse_encoder_rpc_timeout(getattr(vc, "additional_config", None))
        tp_group = resolve_tp_group(vc)
        self._pending_audio: dict[str, _PendingAudio] = {}
        self._queued_audio: list[_PendingAudio] = []
        self._audio_executor: ThreadPoolExecutor | None = None
        self._replica_executor: ThreadPoolExecutor | None = None
        self._audio_releases: dict[str, Future] = {}
        self._release_lock = Lock()
        self.pipelines_audio = (
            not self.thinker.encoder_endpoints and tp_group is None and torch.device(self.device).type == "cuda"
        )
        paths = self.thinker.encoder_endpoints
        client = EncoderClient(
            vc.model_config,
            paths,
            module=f"{__package__}.encoder_engine",
            options={} if paths else _encoder_options(vc, self.thinker.encoder_config),
            device=self.device,
            timeout_s=timeout_s,
            background=tp_group is None and bool(self._vision_prefetch_workers),
            endpoint_type=_Endpoint,
            tp_group=tp_group,
            prepare_ipc=_prepare_vision_ipc,
        )
        self._client = client
        try:
            self._vision_batcher: _VisionBatcher | None = None
            if vc.model_config.dtype == torch.bfloat16:
                from .vision_bf16 import BF16VisionFrameProcessor

                self._bf16_vision_processor = BF16VisionFrameProcessor.try_create(self.processor)
            if client.early:
                # Capture only the underlying client so the finalizer never retains ``self``.
                self._vision_batcher = _VisionBatcher(partial(_encode_vision_frames, client, early=True), self.device)
                client.register_teardown(self._vision_batcher.close)
            self._batch_audio = all(client.capabilities)
            if tp_group is None and len(client.main) > 1:
                self._replica_executor = create_device_executor(
                    self.device, max_workers=len(client.main), thread_name_prefix="minicpmo-replica"
                )
                client.register_teardown(self._replica_executor.shutdown)
            if self.pipelines_audio:
                self._audio_budget = self.thinker.encoder_config.get(
                    "max_num_batched_tokens", _DEFAULT_ENCODER_TOKEN_BUDGET
                )
                self._audio_stream = torch.Stream(device=self.device)
                self._audio_executor = create_device_executor(
                    self.device, max_workers=1, thread_name_prefix="minicpmo-audio"
                )
                client.register_teardown(self._audio_executor.shutdown)
        except Exception:
            client.close()
            raise
        self._finalize = weakref.finalize(self, client.close)

    def close(self):
        self._finalize()

    def _owner(self, session_id: Any) -> EncoderEndpoint:
        return self._client.main[_owner_index(session_id, len(self._client.main))]

    def _prepare_early_vision_payload(self, frames, discarded, work=None):
        """Overlap stateless vision with the Thinker, keeping audio history on the scheduled path."""
        processed = super()._prepare_early_vision_payload(frames, discarded)
        if not processed or discarded.is_set() or self._vision_batcher is None:
            return processed
        pending = self._vision_batcher.submit(
            processed,
            discarded=discarded,
            max_queue_size=self._vision_prefetch_chunk_size(),
            work=work,
        )
        return processed if pending is None else pending

    def _encode_processed_vision_batch(self, processed):
        """Claim queued misses for this step and merge completed frames in append order."""
        return _VisionBatcher.resolve_batch(processed, self._encode_frames)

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
        embeddings = self._call("audio", units)
        for i, (request, embedding) in enumerate(zip(requests, embeddings, strict=True)):
            if isinstance(embedding, EncoderRequestError):
                assert request.state is not None
                request.state.encoder_error = str(embedding)
                embeddings[i] = None
        return embeddings

    def _stage_audio_embeddings_batch(self, requests, *, streams=None):
        del streams

        def mark_error(indices: list[int], exc: EncoderRequestError) -> None:
            for i in indices:
                if (state := requests[i].state) is not None:
                    state.encoder_error = str(exc)

        groups: dict[int, list[int]] = {}
        if self._client.endpoint_count <= 1 or len(requests) <= 1:
            groups = {0: list(range(len(requests)))}
        else:
            for i, req in enumerate(requests):
                sid = None if req.state is None else req.state.session_id
                groups.setdefault(_owner_index(sid, self._client.endpoint_count), []).append(i)
        if len(groups) <= 1:
            try:
                return self._encode_audio_requests(list(requests))
            except EncoderRequestError as exc:
                mark_error(list(range(len(requests))), exc)
                return [None] * len(requests)
        results: list[Any] = [None] * len(requests)
        futures: dict[int, Future] = {}
        try:
            if self._replica_executor is not None:
                for owner, indices in groups.items():
                    futures[owner] = self._replica_executor.submit(
                        self._encode_audio_requests, [requests[i] for i in indices]
                    )
            for owner, indices in groups.items():
                try:
                    outputs = (
                        futures[owner].result()
                        if owner in futures
                        else self._encode_audio_requests([requests[i] for i in indices])
                    )
                except EncoderRequestError as exc:
                    mark_error(indices, exc)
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

    def _stage_ref_audio_embeddings(self, ref_audio, *, state=None):
        del state
        return self._call("reference", ref_audio)

    def _encode_frames(self, processed):
        return _encode_vision_frames(self._client, processed)

    def multimodal_embeddings(self, inputs):
        return tree_map_only(torch.Tensor, detach_shared_storage, self._call("multimodal", inputs))

    def _call_audio(self, payload):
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
        return self._owner(payload[0][0]).call("audio", payload)

    def _call(self, operation, payload):
        if operation != "audio":
            return self._client.call_stateless(operation, payload)
        return self._client.execute(lambda: self._call_audio(payload))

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
        return _VisionBatcher.batch_status(work.result())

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
                units: list[tuple[str, int, dict[str, object]]] = []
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
            with capture_encoder_work(any(item.work is not None for item in group)) as spans:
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
            if isinstance(embedding, EncoderRequestError):
                item.result.set_exception(embedding)
            elif embedding is None:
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
                if embedding.device.type != "cpu":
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
        if not self._client.main:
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
