# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import math
import random
import threading
from abc import ABC, abstractmethod
from enum import Enum
from typing import Any, TypedDict

from .messages import ReplicaInfo

_DEFAULT_DIFFUSION_STEPS = 10.0


class Task(TypedDict, total=False):
    """Task structure passed to ``StagePool.pick`` / ``LoadBalancer.select``.

    Mirrors the dict built around a stage submission with request_id and any
    payload-related fields a future load-balancing policy might inspect.
    """

    request_id: str
    engine_inputs: Any
    sampling_params: Any


class LoadBalancingPolicy(str, Enum):
    """Enumeration for load balancing policies.

    These policies are used by :class:`LoadBalancer` implementations to route
    tasks to a subset of available replicas.
    """

    RANDOM = "random"
    ROUND_ROBIN = "round-robin"
    LEAST_QUEUE_LENGTH = "least-queue-length"
    LEAST_WORK = "least-work"


class LoadBalancer(ABC):
    """Abstract base class for load balancers.

    Subclasses implement :meth:`select` to choose a replica for a given task.
    """

    @abstractmethod
    def select(self, task: Task, replicas: list[ReplicaInfo]) -> int:
        """Route a task to one of the available replicas.

        Args:
            task: The task to route. Not used by the random policy but reserved
                for future strategies that may inspect task metadata.
            replicas: List of available replicas to choose from.

        Returns:
            Index of the selected replica in ``replicas``.

        Raises:
            ValueError: If ``replicas`` is empty.
        """

        raise NotImplementedError

    def release(self, request_id: str) -> None:  # noqa: ARG002
        """Release any accounting for a completed or aborted request."""
        return None

    def track(self, request_id: str, input_addr: str, task: Task) -> None:  # noqa: ARG002
        """Record work for a request already bound to ``input_addr``."""
        return None


class RandomBalancer(LoadBalancer):
    """Load balancer that selects a replica uniformly at random."""

    def select(self, task: Task, replicas: list[ReplicaInfo]) -> int:  # noqa: ARG002
        if not replicas:
            raise ValueError("replicas must not be empty")

        return random.randrange(len(replicas))


class RoundRobinBalancer(LoadBalancer):
    """Load balancer that selects replicas in a round-robin fashion.

    This implementation keeps a running index modulo ``len(replicas)``. It
    therefore depends on the **order and stable meaning** of the ``replicas``
    list between calls. If the list length or ordering changes, the sequence
    of picks may skip or repeat entries relative to a fixed set of backends.

    Concurrency: a ``threading.Lock`` serializes updates to ``_next_index``
    for callers that invoke ``select`` from multiple threads or alongside
    threaded infrastructure (e.g. ZMQ receive threads).
    """

    def __init__(self, start_index: int = 0) -> None:
        self._next_index = start_index
        self._lock = threading.Lock()

    def select(self, task: Task, replicas: list[ReplicaInfo]) -> int:  # noqa: ARG002
        if not replicas:
            raise ValueError("replicas must not be empty")

        n = len(replicas)
        with self._lock:
            idx = self._next_index % n
            self._next_index = (self._next_index + 1) % n
        return idx


class LeastQueueLengthBalancer(LoadBalancer):
    """Select the replica with the smallest ``queue_length``.

    If multiple replicas share the same minimum queue length, one of them is
    chosen uniformly at random.

    Raises:
        ValueError: If any replica has a negative ``queue_length``.
    """

    def select(self, task: Task, replicas: list[ReplicaInfo]) -> int:  # noqa: ARG002
        if not replicas:
            raise ValueError("replicas must not be empty")

        queue_lengths = [rep.queue_length for rep in replicas]
        if any(q < 0 for q in queue_lengths):
            raise ValueError("queue_length must be non-negative for all replicas")
        min_q = min(queue_lengths)
        candidates = [i for i, q in enumerate(queue_lengths) if q == min_q]
        return random.choice(candidates)


def estimate_task_cost(task: Task) -> float:
    """Estimate relative work from task sampling parameters."""
    params = task.get("sampling_params")
    if params is None:
        return 1.0
    if isinstance(params, (list, tuple)):
        if not params:
            return 1.0
        params = params[0]

    is_diffusion = hasattr(params, "num_inference_steps") or any(
        hasattr(params, attr) for attr in ("height", "width", "resolution", "num_frames", "num_outputs_per_prompt")
    )
    steps = getattr(params, "num_inference_steps", None)
    if steps is None:
        steps = getattr(params, "steps", None)
    if steps is None and is_diffusion:
        steps = _DEFAULT_DIFFUSION_STEPS
    height = getattr(params, "height", None)
    width = getattr(params, "width", None)
    resolution = getattr(params, "resolution", None)
    height = height or resolution or 512
    width = width or resolution or 512
    outputs = getattr(params, "num_outputs_per_prompt", None)
    if outputs is None:
        outputs = getattr(params, "n", None)
    outputs = outputs or 1
    frames = getattr(params, "num_frames", None) or 1

    if steps is not None:
        return max(
            float(steps) * float(height) * float(width) / (10.0 * 512.0 * 512.0) * float(outputs) * float(frames),
            1e-6,
        )

    max_tokens = getattr(params, "max_tokens", None)
    if max_tokens is not None:
        base_cost = float(max_tokens) / 1024.0
    else:
        base_cost = 1.0
    return max(base_cost * float(outputs), 1e-6)


class LeastWorkBalancer(LoadBalancer):
    """Route to the replica with the smallest estimated outstanding work."""

    def __init__(self) -> None:
        self._pending_cost: dict[str, float] = {}
        self._pending_count: dict[str, int] = {}
        self._requests: dict[str, tuple[str, float]] = {}
        self._lock = threading.Lock()

    def _release_locked(self, request_id: str) -> None:
        entry = self._requests.pop(request_id, None)
        if entry is None:
            return
        address, cost = entry
        pending_count = self._pending_count.get(address, 0) - 1
        pending_cost = self._pending_cost.get(address, 0.0) - cost
        if pending_count <= 0:
            self._pending_cost.pop(address, None)
            self._pending_count.pop(address, None)
        else:
            self._pending_count[address] = pending_count
            self._pending_cost[address] = max(0.0, pending_cost)

    def _record_locked(self, request_id: str, input_addr: str, cost: float) -> None:
        entry = self._requests.get(request_id)
        if entry is not None:
            previous_addr, previous_cost = entry
            if previous_addr == input_addr:
                if not math.isclose(previous_cost, cost):
                    pending_cost = self._pending_cost.get(input_addr, 0.0) + cost - previous_cost
                    self._pending_cost[input_addr] = max(0.0, pending_cost)
                    self._requests[request_id] = (input_addr, cost)
                return
            self._release_locked(request_id)
        self._requests[request_id] = (input_addr, cost)
        self._pending_cost[input_addr] = self._pending_cost.get(input_addr, 0.0) + cost
        self._pending_count[input_addr] = self._pending_count.get(input_addr, 0) + 1

    def select(self, task: Task, replicas: list[ReplicaInfo]) -> int:
        if not replicas:
            raise ValueError("replicas must not be empty")
        if any(rep.queue_length < 0 for rep in replicas):
            raise ValueError("queue_length must be non-negative for all replicas")

        request_id = task.get("request_id")
        cost = estimate_task_cost(task)
        with self._lock:
            if request_id is not None and request_id in self._requests:
                address, _ = self._requests[request_id]
                for index, replica in enumerate(replicas):
                    if replica.input_addr == address:
                        self._record_locked(request_id, address, cost)
                        return index
                self._release_locked(request_id)

            scores = [
                self._pending_cost.get(replica.input_addr, 0.0)
                + max(0, replica.queue_length - self._pending_count.get(replica.input_addr, 0))
                for replica in replicas
            ]
            minimum = min(scores)
            candidates = [index for index, score in enumerate(scores) if math.isclose(score, minimum)]
            selected = random.choice(candidates)
            replica = replicas[selected]
            if request_id is not None:
                self._record_locked(request_id, replica.input_addr, cost)
            return selected

    def release(self, request_id: str) -> None:
        with self._lock:
            self._release_locked(request_id)

    def track(self, request_id: str, input_addr: str, task: Task) -> None:
        cost = estimate_task_cost(task)
        with self._lock:
            self._record_locked(request_id, input_addr, cost)


__all__ = [
    "Task",
    "LoadBalancingPolicy",
    "LoadBalancer",
    "RandomBalancer",
    "RoundRobinBalancer",
    "LeastQueueLengthBalancer",
    "LeastWorkBalancer",
    "estimate_task_cost",
]
