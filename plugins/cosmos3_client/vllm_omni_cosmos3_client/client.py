# SPDX-License-Identifier: Apache-2.0 AND OpenMDW-1.1
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""HTTP transport and ordered action consumption without simulator dependencies."""

from __future__ import annotations

import io
import json
import os
import queue
import threading
import time
import uuid
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import pybase64 as base64
import requests
from PIL import Image

from .request_timing import make_request_record
from .timeline import TIMELINE


class ActionEnvironmentClient:
    """Client for interacting with the Action model server."""

    server_url: str
    domain_name: str
    prompt: str
    image_size: int
    timeout: float
    action_chunk_size: int | None

    def __init__(
        self,
        server_url: str,
        domain_name: str,
        prompt: str,
        image_size: int,
        timeout: float,
    ) -> None:
        self.server_url = server_url.rstrip("/")
        self.domain_name = domain_name
        self.prompt = prompt
        self.image_size = image_size
        self.timeout = timeout
        self.action_chunk_size = 16
        self.request_timings: list[dict[str, Any]] = []
        self._timing_lock = threading.Lock()
        self._request_sequence = 0
        self._timing_epoch = time.perf_counter()
        self.timing_warmup_requests = 2
        self.execution_window = 0
        self.timing_path: Path | None = None
        self.task_id: int | None = None
        self.episode: int | None = None
        self.run_id = uuid.uuid4().hex
        self.trace_id: str | None = None
        self._window_sequence = 0

    def begin_window(self) -> None:
        self._window_sequence += 1
        self.trace_id = f"{self.run_id}:{self._window_sequence}"

    def span(self, stage: str, **metadata):
        return TIMELINE.span(stage, trace_id=self.trace_id, task_id=self.task_id, episode=self.episode, **metadata)

    def _record_request_timing(
        self,
        *,
        endpoint: str,
        batch_size: int,
        http_total_ms: float,
        result: dict[str, Any],
        request_started_at: float,
        client_preprocess_ms: float,
        client_ttfa_ms: float | None = None,
        partial_events: int = 0,
        action_timings: list[dict[str, Any]] | None = None,
    ) -> None:
        with self._timing_lock:
            self._request_sequence += 1
            row = make_request_record(
                request=self._request_sequence,
                endpoint=endpoint,
                batch_size=batch_size,
                http_total_ms=http_total_ms,
                result=result,
                started_at_s=request_started_at - self._timing_epoch,
                client_preprocess_ms=client_preprocess_ms,
                client_ttfa_ms=client_ttfa_ms,
                partial_events=partial_events,
                action_timings=action_timings or [],
                warmup=self._request_sequence <= self.timing_warmup_requests,
                execution_window=self.execution_window,
            )
            row.update(task_id=self.task_id, episode=self.episode)
            row.update(
                trace_id=self.trace_id,
                server_request_id=(result.get("performance") or {}).get("request_id"),
                absolute_start_s=request_started_at,
                absolute_end_s=request_started_at + http_total_ms / 1000,
                clock_domain=TIMELINE.clock_domain,
            )
            TIMELINE.interval(
                "client.request",
                request_started_at,
                request_started_at + http_total_ms / 1000,
                trace_id=self.trace_id,
                task_id=self.task_id,
                episode=self.episode,
                warmup=row.get("warmup", False),
                endpoint=endpoint,
            )
            TIMELINE.interval(
                "client.preprocess",
                request_started_at - client_preprocess_ms / 1000,
                request_started_at,
                trace_id=self.trace_id,
                task_id=self.task_id,
                episode=self.episode,
            )
            server_timeline = (result.get("performance") or {}).get("timeline", {})
            row["server_timeline"] = server_timeline
            self.request_timings.append(row)
            if self.timing_path is not None:
                with self.timing_path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")

    def check_health(self) -> bool:
        """Check if the model server is healthy."""
        try:
            resp = requests.get(f"{self.server_url}/", timeout=5.0)
            return resp.status_code == 200
        except requests.RequestException:
            return False

    def get_info(self) -> dict[str, Any]:
        """Get model server info."""
        resp = requests.get(f"{self.server_url}/info", timeout=5.0)
        resp.raise_for_status()
        return resp.json()

    def synthetic_warmup(self, *, requests_count: int, streaming: bool, batch_size: int) -> dict[str, Any]:
        response = requests.post(
            f"{self.server_url}/warmup",
            json={"requests": requests_count, "streaming": streaming, "batch_size": batch_size},
            timeout=self.timeout,
        )
        response.raise_for_status()
        return response.json()

    def notify_next_episode(self) -> None:
        """Notify server to advance to next episode (used with dataset action server)."""
        try:
            requests.post(
                f"{self.server_url}/next_episode",
                json={"prompt": self.prompt},
                timeout=5.0,
            )
        except requests.RequestException:
            pass

    def encode_image(self, image: np.ndarray) -> str:
        """Encode a numpy image (H, W, 3) uint8 to base64 PNG, resizing to image_size."""
        if image.dtype != np.uint8:
            if image.max() <= 1.0:
                image = (image * 255.0).round().astype(np.uint8)
            else:
                image = image.astype(np.uint8)
        pil_img = Image.fromarray(image)
        if pil_img.size != (self.image_size, self.image_size):
            pil_img = pil_img.resize(
                (self.image_size, self.image_size),
                resample=Image.Resampling.BILINEAR,
            )
        buf = io.BytesIO()
        pil_img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")

    def encode_image_raw(self, image: np.ndarray) -> str:
        """Encode a numpy image (H, W, 3) uint8 to base64 PNG without resizing."""
        if image.dtype != np.uint8:
            if image.max() <= 1.0:
                image = (image * 255.0).round().astype(np.uint8)
            else:
                image = image.astype(np.uint8)
        pil_img = Image.fromarray(image)
        buf = io.BytesIO()
        pil_img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")

    def resize_image(self, image: np.ndarray) -> np.ndarray:
        """Resize image to model input size."""
        if image.dtype != np.uint8:
            if image.max() <= 1.0:
                image = (image * 255.0).round().astype(np.uint8)
            else:
                image = image.astype(np.uint8)
        pil_img = Image.fromarray(image)
        if pil_img.size != (self.image_size, self.image_size):
            pil_img = pil_img.resize(
                (self.image_size, self.image_size),
                resample=Image.Resampling.BILINEAR,
            )
        return np.array(pil_img)

    def concatenate_images(self, images: list[np.ndarray]) -> np.ndarray:
        """Resize each image and concatenate horizontally (side-by-side).

        Args:
            images: List of images with shape (H, W, 3).

        Returns:
            Concatenated image with shape (image_size, image_size*num_views, 3).
        """
        resized = [self.resize_image(img) for img in images]
        return np.concatenate(resized, axis=1)

    def predict(self, observation: np.ndarray | list[np.ndarray]) -> dict[str, Any]:
        """Send observation(s) to model server and get predicted actions.

        Args:
            observation: Single image as np.ndarray or list of images for multi-view.
                For multi-view, images are resized and concatenated horizontally before sending.
        """
        preprocess_start = time.perf_counter()
        if isinstance(observation, list):
            concatenated = self.concatenate_images(observation)
            encoded = self.encode_image_raw(concatenated)
        else:
            encoded = self.encode_image(observation)

        payload = {
            "trace_id": self.trace_id,
            "image": encoded,
            "prompt": self.prompt,
            "domain_name": self.domain_name,
            "image_size": self.image_size,
        }

        request_t0 = time.perf_counter()
        resp = requests.post(
            f"{self.server_url}/predict",
            json=payload,
            headers={"Content-Type": "application/json"},
            timeout=self.timeout,
        )
        resp.raise_for_status()

        result = resp.json()
        if "error" in result and result["error"]:
            raise RuntimeError(f"Model server error: {result['error']}")
        self._record_request_timing(
            endpoint="/predict",
            batch_size=1,
            http_total_ms=(time.perf_counter() - request_t0) * 1000.0,
            result=result,
            request_started_at=request_t0,
            client_preprocess_ms=(request_t0 - preprocess_start) * 1000,
        )
        return result

    def predict_stream(
        self,
        observation: np.ndarray | list[np.ndarray],
        on_actions_ready: Callable[[list[int], list[list[float]]], None],
    ) -> dict[str, Any]:
        """Receive progressively denoised actions from ``/predict_stream``.

        The callback runs on the caller's thread once per NDJSON partial event.
        Call this method from a worker thread when actions should be executed
        concurrently with the server finishing the rest of the chunk.
        """
        preprocess_start = time.perf_counter()
        if isinstance(observation, list):
            encoded = self.encode_image_raw(self.concatenate_images(observation))
        else:
            encoded = self.encode_image(observation)
        payload = {
            "trace_id": self.trace_id,
            "image": encoded,
            "prompt": self.prompt,
            "domain_name": self.domain_name,
            "image_size": self.image_size,
        }
        request_t0 = time.perf_counter()
        first_partial_ms: float | None = None
        partial_events = 0
        action_timings = []
        validation = _StreamActions(1, self.action_chunk_size)
        with requests.post(
            f"{self.server_url}/predict_stream",
            json=payload,
            headers={"Content-Type": "application/json", "Accept": "application/x-ndjson"},
            timeout=self.timeout,
            stream=True,
        ) as resp:
            resp.raise_for_status()
            final: dict[str, Any] | None = None

            lines = _stream_lines(resp)
            diagnose_cpu = os.environ.get("COSMOS3_DIAG_THREAD_CPU") == "1"
            if diagnose_cpu:

                def timed_lines():
                    while True:
                        try:
                            with TIMELINE.span("client.stream_line_read", trace_id=self.trace_id):
                                line = next(lines)
                        except StopIteration:
                            return
                        yield line

                incoming = timed_lines()
            else:
                incoming = lines
            for raw_line in incoming:
                if not raw_line:
                    continue
                with (
                    TIMELINE.span("client.stream_line_decode", trace_id=self.trace_id)
                    if diagnose_cpu
                    else nullcontext()
                ):
                    event = json.loads(raw_line.decode("utf-8"))
                validation.accept(event)
                event_type = event.get("type")
                if event_type == "partial":
                    partial_events += 1
                    ready_ms = (time.perf_counter() - request_t0) * 1000
                    indices = event.get("action_indices", [])
                    if indices and first_partial_ms is None:
                        first_partial_ms = ready_ms
                    action_timings.extend(
                        {"sample_index": 0, "action_index": index, "ready_ms": ready_ms, "step": event.get("step")}
                        for index in indices
                    )
                    on_actions_ready(event.get("action_indices", []), event.get("actions", []))
                elif event_type == "final":
                    final = event
            if final is None:
                raise RuntimeError("Model server closed the stream without a final event")
            final.pop("type", None)
            self._record_request_timing(
                endpoint="/predict_stream",
                batch_size=1,
                http_total_ms=(time.perf_counter() - request_t0) * 1000.0,
                client_ttfa_ms=first_partial_ms,
                partial_events=partial_events,
                result=final,
                request_started_at=request_t0,
                client_preprocess_ms=(request_t0 - preprocess_start) * 1000,
                action_timings=action_timings,
            )
            return final

    def predict_batch_stream(
        self,
        observations: list[list[np.ndarray]],
        on_actions_ready: Callable[[list[dict[str, Any]]], None],
    ) -> dict[str, Any]:
        """Receive a multiplexed stream for a batch of environments.

        Partial events contain ``items`` with ``sample_index`` so the caller
        can route each action to the corresponding environment queue.
        """
        preprocess_start = time.perf_counter()
        items = []
        for obs_imgs in observations:
            concat = self.concatenate_images(obs_imgs) if len(obs_imgs) > 1 else self.resize_image(obs_imgs[0])
            items.append(
                {
                    "image": self.encode_image_raw(concat),
                    "prompt": self.prompt,
                    "domain_name": self.domain_name,
                    "image_size": self.image_size,
                }
            )
        request_t0 = time.perf_counter()
        first_partial_ms: float | None = None
        partial_events = 0
        action_timings = []
        validation = _StreamActions(len(items), self.action_chunk_size, batch=True)
        with requests.post(
            f"{self.server_url}/predict_batch_stream",
            json={"items": items, "trace_id": self.trace_id},
            headers={"Content-Type": "application/json", "Accept": "application/x-ndjson"},
            timeout=max(self.timeout, 300.0),
            stream=True,
        ) as resp:
            resp.raise_for_status()
            final: dict[str, Any] | None = None
            for raw_line in _stream_lines(resp):
                if not raw_line:
                    continue
                event = json.loads(raw_line.decode("utf-8"))
                validation.accept(event)
                event_type = event.get("type")
                if event_type == "partial":
                    partial_events += 1
                    ready_ms = (time.perf_counter() - request_t0) * 1000
                    for item in event.get("items", []):
                        indices = item.get("action_indices", [])
                        if indices and first_partial_ms is None:
                            first_partial_ms = ready_ms
                        action_timings.extend(
                            {
                                "sample_index": item["sample_index"],
                                "action_index": index,
                                "ready_ms": ready_ms,
                                "step": event.get("step"),
                            }
                            for index in indices
                        )
                    on_actions_ready(event.get("items", []))
                elif event_type == "final":
                    final = event
            if final is None:
                raise RuntimeError("Model server closed the batch stream without a final response")
            final.pop("type", None)
            self._record_request_timing(
                endpoint="/predict_batch_stream",
                batch_size=len(items),
                http_total_ms=(time.perf_counter() - request_t0) * 1000.0,
                client_ttfa_ms=first_partial_ms,
                partial_events=partial_events,
                result=final,
                request_started_at=request_t0,
                client_preprocess_ms=(request_t0 - preprocess_start) * 1000,
                action_timings=action_timings,
            )
            return final

    def predict_batch(self, observations: list[list[np.ndarray]]) -> list[list[list[float]]]:
        """Batched inference: a list of per-env multi-view observations -> ONE
        POST /predict_batch -> a list of action chunks (one per env). Used by the
        vectorized eval so N parallel envs share a single diffusion forward."""
        preprocess_start = time.perf_counter()
        items = []
        for obs_imgs in observations:
            concat = self.concatenate_images(obs_imgs) if len(obs_imgs) > 1 else self.resize_image(obs_imgs[0])
            items.append(
                {
                    "image": self.encode_image_raw(concat),
                    "prompt": self.prompt,
                    "domain_name": self.domain_name,
                    "image_size": self.image_size,
                }
            )
        request_t0 = time.perf_counter()
        resp = requests.post(
            f"{self.server_url}/predict_batch",
            json={"items": items, "trace_id": self.trace_id},
            headers={"Content-Type": "application/json"},
            timeout=max(self.timeout, 300.0),
        )
        resp.raise_for_status()
        result = resp.json()
        if "error" in result and result["error"]:
            raise RuntimeError(f"Model server error: {result['error']}")
        self._record_request_timing(
            endpoint="/predict_batch",
            batch_size=len(items),
            http_total_ms=(time.perf_counter() - request_t0) * 1000.0,
            result=result,
            request_started_at=request_t0,
            client_preprocess_ms=(request_t0 - preprocess_start) * 1000,
        )
        return result["actions"]


class _StreamActions:
    def __init__(self, samples: int, horizon: int | None, *, batch: bool = False) -> None:
        self.actions: list[dict[int, np.ndarray]] = [{} for _ in range(samples)]
        self.horizon = horizon
        self.batch = batch
        self.finished = False

    @staticmethod
    def array(value: object) -> np.ndarray:
        try:
            array = np.asarray(value)
            valid = (
                array.ndim == 2
                and array.shape[0] > 0
                and array.shape[1] == 10
                and np.issubdtype(array.dtype, np.number)
            )
            if not valid or not np.isfinite(array).all():
                raise ValueError("Expected finite numeric action rows")
            return array
        except (ValueError, TypeError) as exc:
            raise RuntimeError("Invalid streamed action payload") from exc

    def accept(self, event: object) -> None:
        if self.finished:
            raise RuntimeError("Received an event after the final response")
        if not isinstance(event, dict):
            raise RuntimeError("Expected a streaming event object")
        kind = event.get("type")
        if kind == "error":
            raise RuntimeError(f"Model server error: {event.get('error', 'unknown streaming error')}")
        if kind == "partial":
            items = event.get("items") if self.batch else [dict(event, sample_index=0)]
            if not isinstance(items, list) or not items:
                raise RuntimeError("Empty or invalid partial event")
            for item in items:
                if not isinstance(item, dict):
                    raise RuntimeError("Invalid batch partial item")
                sample = item.get("sample_index")
                if type(sample) is not int or not 0 <= sample < len(self.actions):
                    raise RuntimeError("Invalid streamed sample index")
                indices = item.get("action_indices")
                rows = self.array(item.get("actions"))
                if not isinstance(indices, list) or len(indices) != len(rows):
                    raise RuntimeError("Action indices and rows differ in length")
                seen = self.actions[sample]
                for index, row in zip(indices, rows):
                    if type(index) is not int or index < 0 or (self.horizon and index >= self.horizon):
                        raise RuntimeError("Invalid streamed action index")
                    if index in seen:
                        raise RuntimeError("Duplicate streamed action index")
                    if seen and row.shape != next(iter(seen.values())).shape:
                        raise RuntimeError("Inconsistent streamed action dimensions")
                    seen[index] = row
        elif kind == "final":
            chunks = event.get("actions") if self.batch else [event.get("action")]
            if not isinstance(chunks, list) or len(chunks) != len(self.actions):
                raise RuntimeError("Final response has an invalid sample count")
            for seen, chunk in zip(self.actions, chunks):
                rows = self.array(chunk)
                if self.horizon and len(rows) != self.horizon:
                    raise RuntimeError("Final response has an invalid action count")
                if set(seen) != set(range(len(rows))):
                    raise RuntimeError("Stream ended with missing or invalid action indices")
                for index, row in enumerate(rows):
                    if seen[index].shape != row.shape or not np.allclose(seen[index], row, rtol=0, atol=1e-6):
                        raise RuntimeError("Streamed actions differ from the final action chunk")
            self.finished = True
        else:
            raise RuntimeError(f"Unknown streaming event type: {kind!r}")


def _stream_lines(resp: requests.Response):
    """Read available decoded HTTP body bytes and yield complete NDJSON lines."""
    pending = bytearray()
    while chunk := resp.raw.read1(65536, decode_content=True):
        pending.extend(chunk)
        while (end := pending.find(b"\n")) >= 0:
            yield bytes(pending[:end])
            del pending[: end + 1]
    if pending:
        yield bytes(pending)


class _OrderedActionBuffer:
    """Reassemble indexed stream events into one strictly ordered action queue."""

    _END = object()

    def __init__(self, expected_count: int, label: str) -> None:
        self.expected_count = expected_count
        self.label = label
        self.queue: queue.Queue[list[float] | object] = queue.Queue()
        self._pending: dict[int, list[float]] = {}
        self._seen: set[int] = set()
        self._next_index = 0
        self._closed = False

    def add(self, index: Any, action: list[float]) -> None:
        if self._closed:
            raise RuntimeError(f"{self.label}: received action after stream closed")
        if isinstance(index, bool):
            raise RuntimeError(f"{self.label}: invalid boolean action index {index!r}")
        try:
            action_index = int(index)
        except (TypeError, ValueError) as exc:
            raise RuntimeError(f"{self.label}: invalid action index {index!r}") from exc
        if action_index < 0:
            raise RuntimeError(f"{self.label}: negative action index {action_index}")
        if self.expected_count > 0 and action_index >= self.expected_count:
            return
        if action_index in self._seen:
            raise RuntimeError(f"{self.label}: duplicate action index {action_index}")

        self._seen.add(action_index)
        self._pending[action_index] = action
        while self._next_index in self._pending:
            self.queue.put(self._pending.pop(self._next_index))
            self._next_index += 1

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._pending:
            missing = self._next_index
            available = sorted(self._pending)
            raise RuntimeError(
                f"{self.label}: stream ended with missing action index {missing}; buffered later indices={available}"
            )
        if self.expected_count > 0 and self._next_index < self.expected_count:
            raise RuntimeError(
                f"{self.label}: stream ended after {self._next_index}/{self.expected_count} ordered actions"
            )

    @property
    def emitted_count(self) -> int:
        return self._next_index


class _StreamingActionRequest:
    """Run one streaming HTTP request while the environment consumes actions."""

    def __init__(
        self,
        client: ActionEnvironmentClient,
        observation: np.ndarray | list[np.ndarray],
        action_limit: int,
    ) -> None:
        self._client = client
        self._observation = observation
        self._action_limit = action_limit if action_limit > 0 else int(client.action_chunk_size or 0)
        self._buffer = _OrderedActionBuffer(self._action_limit, "stream sample 0")
        self._error: BaseException | None = None
        self._final: dict[str, Any] | None = None
        self._received = 0
        self._consumed = 0
        self._thread = threading.Thread(target=self._run, name="cosmos-action-stream", daemon=True)
        self._thread.start()

    def _on_actions_ready(self, indices: list[int], actions: list[list[float]]) -> None:
        if len(indices) != len(actions):
            raise RuntimeError("Streaming server returned mismatched action indices and actions")
        for index, action in zip(indices, actions, strict=True):
            before = self._buffer.emitted_count
            self._buffer.add(index, action)
            if self._buffer.emitted_count > before:
                self._received += self._buffer.emitted_count - before

    def _run(self) -> None:
        try:
            self._final = self._client.predict_stream(self._observation, self._on_actions_ready)
            self._buffer.close()
        except BaseException as exc:  # noqa: BLE001 - forwarded to environment thread
            self._error = exc
        finally:
            self._buffer.queue.put(self._buffer._END)

    def next_action(self) -> list[float] | None:
        item = self._buffer.queue.get(timeout=self._client.timeout)
        if item is self._buffer._END:
            if self._error is not None:
                raise RuntimeError(f"Streaming inference failed: {self._error}") from self._error
            return None
        self._consumed += 1
        return item  # type: ignore[return-value]

    @property
    def reached_action_limit(self) -> bool:
        return self._action_limit > 0 and self._consumed >= self._action_limit

    @property
    def received_actions(self) -> int:
        return self._received

    def finish(self) -> dict[str, Any]:
        self._thread.join(timeout=self._client.timeout)
        if self._thread.is_alive():
            raise TimeoutError("Timed out waiting for the streaming inference request to finish")
        if self._error is not None:
            raise RuntimeError(f"Streaming inference failed: {self._error}") from self._error
        if self._final is None:
            raise RuntimeError("Streaming inference produced no final response")
        return self._final


class _BatchStreamingActionRequest:
    """Multiplex one /predict_batch_stream request into per-env queues."""

    def __init__(
        self,
        client: ActionEnvironmentClient,
        observations: list[list[np.ndarray]],
        action_limit: int,
    ) -> None:
        self._client = client
        self._observations = observations
        self._action_limit = action_limit if action_limit > 0 else int(client.action_chunk_size or 0)
        self._buffers = [
            _OrderedActionBuffer(self._action_limit, f"batch sample {sample_index}")
            for sample_index in range(len(observations))
        ]
        self._error: BaseException | None = None
        self._final: dict[str, Any] | None = None
        self._thread = threading.Thread(target=self._run, name="cosmos-action-batch-stream", daemon=True)
        self._thread.start()

    def _on_actions_ready(self, items: list[dict[str, Any]]) -> None:
        for item in items:
            sample_index = int(item["sample_index"])
            if not 0 <= sample_index < len(self._buffers):
                raise RuntimeError(f"Invalid streaming sample_index={sample_index}")
            indices = item.get("action_indices", [])
            actions = item.get("actions", [])
            if len(indices) != len(actions):
                raise RuntimeError("Streaming server returned mismatched action indices and actions")
            for index, action in zip(indices, actions, strict=True):
                self._buffers[sample_index].add(index, action)

    def _run(self) -> None:
        try:
            self._final = self._client.predict_batch_stream(self._observations, self._on_actions_ready)
            for action_buffer in self._buffers:
                action_buffer.close()
        except BaseException as exc:  # noqa: BLE001
            self._error = exc
        finally:
            for action_buffer in self._buffers:
                action_buffer.queue.put(action_buffer._END)

    def next_action(self, sample_index: int) -> list[float] | None:
        item = self._buffers[sample_index].queue.get(timeout=self._client.timeout)
        if item is self._buffers[sample_index]._END:
            if self._error is not None:
                raise RuntimeError(f"Batch streaming inference failed: {self._error}") from self._error
            return None
        return item  # type: ignore[return-value]

    def next_ready_actions(self, sample_indices: list[int]) -> dict[int, list[float]]:
        """Consume ready samples without waiting for another environment's job.

        Worker jobs can run sequentially. A lockstep read of every sample's
        first action would prevent earlier samples from using their stream.
        """
        deadline = time.monotonic() + self._client.timeout
        while True:
            ready = {}
            for index in sample_indices:
                buffer = self._buffers[index]
                try:
                    item = buffer.queue.get_nowait()
                except queue.Empty:
                    continue
                if item is buffer._END:
                    if self._error is not None:
                        raise RuntimeError(f"Batch streaming inference failed: {self._error}") from self._error
                    raise RuntimeError(f"Batch stream ended before required action for sample_index={index}")
                ready[index] = item
            if ready:
                return ready
            if time.monotonic() >= deadline:
                raise TimeoutError("Timed out waiting for a ready streamed action")
            time.sleep(0.001)

    def finish(self) -> dict[str, Any]:
        self._thread.join(timeout=max(self._client.timeout, 300.0))
        if self._thread.is_alive():
            raise TimeoutError("Timed out waiting for the batch streaming inference request to finish")
        if self._error is not None:
            raise RuntimeError(f"Batch streaming inference failed: {self._error}") from self._error
        if self._final is None:
            raise RuntimeError("Batch streaming inference produced no final response")
        return self._final
