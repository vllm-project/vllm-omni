# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from dataclasses import dataclass
from time import time

import pytest
from vllm.sampling_params import SamplingParams

from vllm_omni.distributed.omni_coordinator import (
    LeastQueueLengthBalancer,
    LeastWorkBalancer,
    RandomBalancer,
    ReplicaInfo,
    ReplicaStatus,
    RoundRobinBalancer,
)
from vllm_omni.distributed.omni_coordinator.load_balancer import estimate_task_cost
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@dataclass(frozen=True)
class _TextOutputParams:
    n: int


def test_load_balancer_select_returns_valid_index():
    """Verify RandomBalancer.select() returns a valid index for replicas."""
    # Task structure mirrors async_omni; RandomBalancer ignores task contents.
    task: dict = {
        "request_id": "test",
        "engine_inputs": None,
        "sampling_params": None,
    }

    now = time()
    replicas = [
        ReplicaInfo(
            input_addr="tcp://host:10001",
            output_addr="tcp://host:10001-out",
            stage_id=0,
            status=ReplicaStatus.UP,
            queue_length=0,
            last_heartbeat=now,
            registered_at=now,
        ),
        ReplicaInfo(
            input_addr="tcp://host:10002",
            output_addr="tcp://host:10002-out",
            stage_id=0,
            status=ReplicaStatus.UP,
            queue_length=1,
            last_heartbeat=now,
            registered_at=now,
        ),
        ReplicaInfo(
            input_addr="tcp://host:10003",
            output_addr="tcp://host:10003-out",
            stage_id=1,
            status=ReplicaStatus.UP,
            queue_length=2,
            last_heartbeat=now,
            registered_at=now,
        ),
    ]

    balancer = RandomBalancer()

    index = balancer.select(task, replicas)

    assert isinstance(index, int)
    assert 0 <= index < len(replicas)


def test_round_robin_balancer_cycles_replicas():
    now = time()
    replicas = [
        ReplicaInfo(
            input_addr="tcp://host:10001",
            output_addr="tcp://host:10001-out",
            stage_id=0,
            status=ReplicaStatus.UP,
            queue_length=2,
            last_heartbeat=now,
            registered_at=now,
        ),
        ReplicaInfo(
            input_addr="tcp://host:10002",
            output_addr="tcp://host:10002-out",
            stage_id=0,
            status=ReplicaStatus.UP,
            queue_length=1,
            last_heartbeat=now,
            registered_at=now,
        ),
        ReplicaInfo(
            input_addr="tcp://host:10003",
            output_addr="tcp://host:10003-out",
            stage_id=1,
            status=ReplicaStatus.UP,
            queue_length=0,
            last_heartbeat=now,
            registered_at=now,
        ),
    ]

    balancer = RoundRobinBalancer()
    results = [balancer.select({}, replicas) for _ in range(5)]

    # Default start_index=0 => 0,1,2,0,1
    assert results == [0, 1, 2, 0, 1]


def test_round_robin_balancer_empty_replicas_raises():
    with pytest.raises(ValueError, match="replicas must not be empty"):
        RoundRobinBalancer().select({}, [])


def test_round_robin_balancer_after_large_index_and_shorter_list():
    """Large start_index % len(replicas) then counter wraps with shorter list."""
    now = time()
    two = [
        ReplicaInfo(
            input_addr="tcp://host:10001",
            output_addr="tcp://host:10001-out",
            stage_id=0,
            status=ReplicaStatus.UP,
            queue_length=0,
            last_heartbeat=now,
            registered_at=now,
        ),
        ReplicaInfo(
            input_addr="tcp://host:10002",
            output_addr="tcp://host:10002-out",
            stage_id=0,
            status=ReplicaStatus.UP,
            queue_length=0,
            last_heartbeat=now,
            registered_at=now,
        ),
    ]
    balancer = RoundRobinBalancer(start_index=7)
    assert balancer.select({}, two) == 1  # 7 % 2
    assert balancer.select({}, two) == 0  # next index wrapped to 0


def test_least_queue_length_balancer_picks_min_queue():
    now = time()
    replicas = [
        ReplicaInfo(
            input_addr="tcp://host:10001",
            output_addr="tcp://host:10001-out",
            stage_id=0,
            status=ReplicaStatus.UP,
            queue_length=2,
            last_heartbeat=now,
            registered_at=now,
        ),
        ReplicaInfo(
            input_addr="tcp://host:10002",
            output_addr="tcp://host:10002-out",
            stage_id=0,
            status=ReplicaStatus.UP,
            queue_length=0,
            last_heartbeat=now,
            registered_at=now,
        ),
        ReplicaInfo(
            input_addr="tcp://host:10003",
            output_addr="tcp://host:10003-out",
            stage_id=1,
            status=ReplicaStatus.UP,
            queue_length=5,
            last_heartbeat=now,
            registered_at=now,
        ),
    ]

    balancer = LeastQueueLengthBalancer()
    index = balancer.select({}, replicas)
    assert index == 1


def test_least_queue_length_balancer_empty_replicas_raises():
    with pytest.raises(ValueError, match="replicas must not be empty"):
        LeastQueueLengthBalancer().select({}, [])


def test_least_queue_length_balancer_equal_queues_uses_choice(mocker):
    now = time()
    replicas = [
        ReplicaInfo(
            input_addr="tcp://host:10001",
            output_addr="tcp://host:10001-out",
            stage_id=0,
            status=ReplicaStatus.UP,
            queue_length=3,
            last_heartbeat=now,
            registered_at=now,
        ),
        ReplicaInfo(
            input_addr="tcp://host:10002",
            output_addr="tcp://host:10002-out",
            stage_id=0,
            status=ReplicaStatus.UP,
            queue_length=3,
            last_heartbeat=now,
            registered_at=now,
        ),
        ReplicaInfo(
            input_addr="tcp://host:10003",
            output_addr="tcp://host:10003-out",
            stage_id=1,
            status=ReplicaStatus.UP,
            queue_length=3,
            last_heartbeat=now,
            registered_at=now,
        ),
    ]
    balancer = LeastQueueLengthBalancer()
    mocker.patch(
        "vllm_omni.distributed.omni_coordinator.load_balancer.random.choice",
        return_value=2,
    )
    assert balancer.select({}, replicas) == 2


def test_least_queue_length_balancer_negative_queue_raises():
    now = time()
    replicas = [
        ReplicaInfo(
            input_addr="tcp://host:10001",
            output_addr="tcp://host:10001-out",
            stage_id=0,
            status=ReplicaStatus.UP,
            queue_length=-1,
            last_heartbeat=now,
            registered_at=now,
        ),
    ]
    with pytest.raises(ValueError, match="queue_length must be non-negative"):
        LeastQueueLengthBalancer().select({}, replicas)


def test_least_work_balances_by_estimated_cost_and_releases(monkeypatch):
    now = time()
    replicas = [
        ReplicaInfo(
            input_addr="tcp://host:10001",
            output_addr="tcp://host:10001-out",
            stage_id=0,
            status=ReplicaStatus.UP,
            queue_length=0,
            last_heartbeat=now,
            registered_at=now,
        ),
        ReplicaInfo(
            input_addr="tcp://host:10002",
            output_addr="tcp://host:10002-out",
            stage_id=0,
            status=ReplicaStatus.UP,
            queue_length=0,
            last_heartbeat=now,
            registered_at=now,
        ),
    ]
    light = OmniDiffusionSamplingParams(num_inference_steps=10, height=512, width=512)
    heavy = OmniDiffusionSamplingParams(num_inference_steps=30, height=1024, width=1024)
    monkeypatch.setattr(
        "vllm_omni.distributed.omni_coordinator.load_balancer.random.choice",
        lambda candidates: candidates[0],
    )

    balancer = LeastWorkBalancer()
    assert balancer.select({"request_id": "light", "sampling_params": light}, replicas) == 0
    assert balancer.select({"request_id": "heavy", "sampling_params": heavy}, replicas) == 1
    balancer.release("light")
    assert balancer.select({"request_id": "next", "sampling_params": light}, replicas) == 0


def test_estimate_task_cost_from_diffusion_and_text_params():
    diffusion = OmniDiffusionSamplingParams(
        num_inference_steps=20,
        height=1024,
        width=512,
        num_outputs_per_prompt=2,
        num_frames=3,
    )
    assert estimate_task_cost({"sampling_params": diffusion}) == pytest.approx(24.0)

    text = SamplingParams(max_tokens=2048)
    assert estimate_task_cost({"sampling_params": text}) == pytest.approx(2.0)
    multi = SamplingParams(max_tokens=2048, n=3)
    assert estimate_task_cost({"sampling_params": multi}) == pytest.approx(6.0)
    assert estimate_task_cost({"sampling_params": _TextOutputParams(n=3)}) == pytest.approx(3.0)
    assert estimate_task_cost({}) == 1.0


def test_estimate_task_cost_after_diffusion_param_normalization():
    raw = SamplingParams(
        max_tokens=8,
        extra_args={"num_inference_steps": 30, "height": 1024, "width": 1024},
    )
    normalized = OmniDiffusionSamplingParams.from_params(raw)

    assert estimate_task_cost({"sampling_params": normalized}) == pytest.approx(12.0)


def test_estimate_task_cost_keeps_default_step_dimensions():
    image = OmniDiffusionSamplingParams(height=1024, width=1024)
    video = OmniDiffusionSamplingParams(height=512, width=512, num_frames=4)
    explicit = OmniDiffusionSamplingParams(num_inference_steps=20, height=512, width=512)

    assert image.num_inference_steps is None
    assert estimate_task_cost({"sampling_params": image}) == pytest.approx(4.0)
    assert estimate_task_cost({"sampling_params": video}) == pytest.approx(4.0)
    assert estimate_task_cost({"sampling_params": explicit}) == pytest.approx(2.0)


def test_least_work_reconciles_existing_cost_and_clears_released_state(monkeypatch):
    now = time()
    replicas = [
        ReplicaInfo(
            input_addr=f"tcp://host:1000{index}-in",
            output_addr=f"tcp://host:1000{index}-out",
            stage_id=0,
            status=ReplicaStatus.UP,
            queue_length=0,
            last_heartbeat=now,
            registered_at=now,
        )
        for index in (1, 2)
    ]
    light = OmniDiffusionSamplingParams(num_inference_steps=10, height=512, width=512)
    heavy = OmniDiffusionSamplingParams(num_inference_steps=30, height=1024, width=1024)
    monkeypatch.setattr(
        "vllm_omni.distributed.omni_coordinator.load_balancer.random.choice",
        lambda candidates: candidates[0],
    )

    balancer = LeastWorkBalancer()
    assert balancer.select({"request_id": "req", "sampling_params": light}, replicas) == 0
    assert balancer.select({"request_id": "req", "sampling_params": heavy}, replicas) == 0
    assert balancer.select({"request_id": "next", "sampling_params": heavy}, replicas) == 1

    balancer.release("req")
    balancer.release("next")
    assert balancer._requests == {}
    assert balancer._pending_cost == {}
    assert balancer._pending_count == {}


def test_least_work_tracks_already_bound_request_and_reconciles_cost():
    address = "tcp://host:10001-in"
    light = OmniDiffusionSamplingParams(num_inference_steps=10, height=512, width=512)
    heavy = OmniDiffusionSamplingParams(num_inference_steps=30, height=1024, width=1024)

    balancer = LeastWorkBalancer()
    balancer.track("pinned", address, {"request_id": "pinned", "sampling_params": light})
    assert balancer._pending_cost[address] == pytest.approx(1.0)

    balancer.track("pinned", address, {"request_id": "pinned", "sampling_params": heavy})
    assert balancer._pending_cost[address] == pytest.approx(12.0)
    assert balancer._pending_count[address] == 1

    balancer.release("pinned")
    assert balancer._requests == {}
    assert balancer._pending_cost == {}
    assert balancer._pending_count == {}


def test_least_work_rejects_invalid_replicas():
    now = time()
    replica = ReplicaInfo(
        input_addr="tcp://host:10001",
        output_addr="tcp://host:10001-out",
        stage_id=0,
        status=ReplicaStatus.UP,
        queue_length=-1,
        last_heartbeat=now,
        registered_at=now,
    )

    with pytest.raises(ValueError, match="replicas must not be empty"):
        LeastWorkBalancer().select({}, [])
    with pytest.raises(ValueError, match="queue_length must be non-negative"):
        LeastWorkBalancer().select({}, [replica])


def test_least_work_policy_factory():
    from vllm_omni.engine.stage_runtime import _build_load_balancer_factory

    assert isinstance(_build_load_balancer_factory("least-work")(), LeastWorkBalancer)
