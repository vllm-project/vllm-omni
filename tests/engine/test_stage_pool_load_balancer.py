# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Single-runtime StagePool load-balancer selection."""

from __future__ import annotations

import pytest

from vllm_omni.distributed.omni_coordinator.load_balancer import LeastWorkBalancer, Task
from vllm_omni.engine.stage_pool import StagePool
from vllm_omni.engine.stage_runtime import StageRuntime
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _Replica:
    stage_type = "diffusion"
    final_output = False


def _pool(mocker, replicas: int = 2) -> StagePool:
    config = mocker.Mock(model_config=mocker.Mock(async_chunk=False))
    return StagePool(0, [_Replica() for _ in range(replicas)], stage_vllm_config=config)


def _submittable_pool(mocker) -> StagePool:
    config = mocker.Mock(model_config=mocker.Mock(async_chunk=False))
    clients = []
    for _ in range(2):
        client = mocker.Mock()
        client.stage_type = "diffusion"
        client.final_output = False
        client.add_request_async = mocker.AsyncMock()
        clients.append(client)
    return StagePool(0, clients, stage_vllm_config=config)


class _RuntimeStub:
    def __init__(self, policy: str, stage_pools: list[StagePool]) -> None:
        self._omni_lb_policy = policy
        self.stage_pools = stage_pools


def test_attached_least_work_balancer_balances_cost_and_releases(mocker) -> None:
    pool = _pool(mocker, replicas=2)
    pool.attach_load_balancer(LeastWorkBalancer())
    mocker.patch(
        "vllm_omni.distributed.omni_coordinator.load_balancer.random.choice",
        side_effect=lambda candidates: candidates[0],
    )

    heavy = OmniDiffusionSamplingParams(num_inference_steps=20, height=768, width=768)
    light = OmniDiffusionSamplingParams(num_inference_steps=10, height=512, width=512)

    first = pool.select_replica_id("heavy", task=Task(request_id="heavy", sampling_params=heavy))
    second = pool.select_replica_id("light", task=Task(request_id="light", sampling_params=light))

    assert first == 0
    assert second == 1

    pool.release_binding("heavy")
    third = pool.select_replica_id("next-light", task=Task(request_id="next-light", sampling_params=light))
    assert third == 0


def test_without_balancer_legacy_round_robin_is_unchanged(mocker) -> None:
    pool = _pool(mocker, replicas=2)

    assert pool.select_replica_id("a") == 0
    assert pool.select_replica_id("b") == 1


def test_stage_pool_tracks_already_bound_request_and_releases(mocker) -> None:
    pool = _pool(mocker, replicas=2)
    balancer = LeastWorkBalancer()
    pool.attach_load_balancer(balancer)
    heavy = OmniDiffusionSamplingParams(num_inference_steps=30, height=1024, width=1024)

    pool.bind_requested_replica("pinned", 1)
    pool._track_balancer_request("pinned", 1, Task(request_id="pinned", sampling_params=heavy))

    assert balancer._pending_cost["local:0:1"] == pytest.approx(12.0)
    pool.release_binding("pinned")
    assert balancer._requests == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["session", "inherited-affinity"])
async def test_submit_initial_tracks_session_and_inherited_affinity_routes(mocker, route) -> None:
    pool = _submittable_pool(mocker)
    balancer = LeastWorkBalancer()
    pool.attach_load_balancer(balancer)
    heavy = OmniDiffusionSamplingParams(num_inference_steps=30, height=1024, width=1024)

    if route == "session":
        pool.bind_session_replica("session-1", 1)
        params = OmniDiffusionSamplingParams(
            num_inference_steps=30,
            height=1024,
            width=1024,
            extra_args={"session_id": "session-1"},
        )
        request_id = "session-request"
        kwargs = {}
    else:
        pool.bind_requested_replica("parent-request", 1)
        params = heavy
        request_id = "child-request"
        kwargs = {"affinity_request_id": "parent-request"}

    req_state = mocker.Mock(sampling_params_list=[params], trace=None)
    await pool.submit_initial(request_id, req_state, object(), **kwargs)

    assert balancer._pending_count == {"local:0:1": 1}
    assert balancer._pending_cost["local:0:1"] == pytest.approx(12.0)
    assert list(balancer._requests) == [request_id]

    pool.release_binding(request_id)
    assert balancer._requests == {}
    assert balancer._pending_cost == {}
    assert balancer._pending_count == {}


@pytest.mark.parametrize(
    "policy,attached",
    [
        ("least-work", True),
        ("least-queue-length", True),
        ("random", False),
        ("round-robin", False),
    ],
)
def test_single_runtime_attach_gates_on_policy(mocker, policy, attached) -> None:
    pool = mocker.Mock(spec=StagePool)
    stub = _RuntimeStub(policy, [pool])

    StageRuntime._attach_single_runtime_load_balancers(stub)

    if attached:
        pool.attach_load_balancer.assert_called_once()
    else:
        pool.attach_load_balancer.assert_not_called()


def test_single_runtime_attach_rejects_unknown_policy(mocker) -> None:
    pool = mocker.Mock(spec=StagePool)
    stub = _RuntimeStub("not-a-policy", [pool])

    with pytest.raises(ValueError, match="unknown --omni-lb-policy"):
        StageRuntime._attach_single_runtime_load_balancers(stub)
