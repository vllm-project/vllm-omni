# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Session affinity in the engine's stage pool.

The deployment diagram puts session management above the pool and requires a
session's follow-up requests to reach the replica that holds its state. The pool
routed per request id and round-robin per replica, so a follow-up could land on a
replica with no history for that session.
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

import pytest
import torch

from vllm_omni.distributed.omni_coordinator import ReplicaInfo, ReplicaList, ReplicaStatus
from vllm_omni.engine.stage_pool import StagePool, session_id_of, session_reset_requested

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _Replica:
    add_request_async: AsyncMock
    stage_type = "diffusion"
    final_output = False


def _pool(mocker, replicas: int = 2) -> StagePool:
    config = mocker.Mock(model_config=mocker.Mock(async_chunk=False))
    return StagePool(0, [_Replica() for _ in range(replicas)], stage_vllm_config=config)


@pytest.mark.parametrize(
    "primary, secondary, tuned, expected",
    [
        (0, 0, False, 0),
        (22, 7, False, 1),
        (3, 8, False, 0),
        (64, 19, False, 1),
        (64, 20, False, 0),
        (25, 11, False, 1),
        (64, 12, True, 0),
        (25, 11, True, 0),
    ],
)
def test_code2wav_adaptive_route_uses_live_and_reserved_turns(mocker, primary, secondary, tuned, expected):
    options: dict[str, object] = {"replica_routing_policy": "adaptive_secondary"}
    if tuned:
        options.update(code2wav_primary_weight=2.5, code2wav_secondary_max_inflight=12)
    config = mocker.Mock(
        model_config=mocker.Mock(async_chunk=True),
        additional_config=options,
    )
    pool = StagePool(2, [_Replica(), _Replica()], stage_vllm_config=config)
    for i in range(primary):
        pool.bind_requested_replica(f"active-{i}", 0)
    for i in range(secondary):
        pool.reserve_requested_replica(f"reserved-{i}", 1)
    assert pool.select_code2wav_replica("new") == expected
    if primary:
        assert pool.select_code2wav_replica("active-0") == 0
    else:
        assert [pool.select_code2wav_replica(str(i)) for i in range(3)] == [0, 0, 1]


@pytest.mark.parametrize("policy", [{}, {"replica_routing_policy": None}])
def test_vocoder_route_legacy_fallback_and_explicit_override(mocker, policy):
    options = {"minicpmo_vocoder_replica_route": "adaptive_secondary", **policy}
    config = mocker.Mock(model_config=mocker.Mock(async_chunk=True), additional_config=options)
    pool = StagePool(2, [_Replica(), _Replica()], stage_vllm_config=config)
    assert pool.select_code2wav_replica("legacy") == 0
    options["replica_routing_policy"] = "reference"
    pool = StagePool(2, [_Replica(), _Replica()], stage_vllm_config=config)
    assert pool.route_by_reference
    assert pool.select_code2wav_replica("override") is None
    assert not StagePool(1, [_Replica(), _Replica()], stage_vllm_config=config).route_by_reference


def test_child_legacy_route_null_disables_inherited_adaptive_secondary(mocker):
    """The legacy spelling is normalized per YAML layer, before any merge."""
    from vllm_omni.config.stage_config import _overlay_platform_settings

    parent = {"minicpmo_vocoder_replica_route": "adaptive_secondary", "generation_max_wait_ms": 8}
    resolved = _overlay_platform_settings(parent, {"minicpmo_vocoder_replica_route": None})
    assert resolved == {"generation_max_wait_ms": 8, "replica_routing_policy": None}
    assert _overlay_platform_settings(
        None, {"minicpmo_vocoder_replica_route": "adaptive_secondary", "replica_routing_policy": "reference"}
    ) == {"replica_routing_policy": "reference"}

    config = mocker.Mock(model_config=mocker.Mock(async_chunk=True), additional_config=resolved)
    pool = StagePool(2, [_Replica(), _Replica()], stage_vllm_config=config)
    assert not pool._route_code2wav_by_load
    assert not pool.route_by_reference


@pytest.mark.parametrize(
    "options",
    [{}, {"replica_routing_policy": "alternate"}, {"minicpmo_talker_replica_route": "half"}],
    ids=["default", "explicit", "legacy"],
)
def test_talker_even_split_preserves_request_affinity(mocker, options):
    pool = StagePool(
        1,
        [_Replica(), _Replica()],
        stage_vllm_config=mocker.Mock(additional_config=options),
    )
    assert pool.select_replica_id("first", session_id="session") == 0
    assert pool.select_replica_id("second") == 1
    assert pool.select_replica_id("follow-up", session_id="session") == 0
    assert pool.select_replica_id("third") == 0


def test_a_follow_up_lands_on_the_replica_that_holds_the_session(mocker):
    pool = _pool(mocker)
    first = pool.select_replica_id("r1", session_id="s1")

    second = pool.select_replica_id("r2", session_id="s1")

    assert second == first, "the follow-up was routed away from the session's replica"
    assert pool.session_replica_id("s1") == first


def test_different_sessions_can_land_on_different_replicas(mocker):
    pool = _pool(mocker)
    pool.select_replica_id("r1", session_id="s1")

    other = pool.select_replica_id("r2", session_id="s2")

    assert other != pool.session_replica_id("s1")


def test_a_dead_holder_is_recorded_as_a_cold_restart(mocker):
    """A session that lost its replica must not look like a healthy binding."""
    pool = _pool(mocker)
    holder = pool.bind_session_replica("s1", 1)

    pool.mark_replica_unavailable(holder)

    assert pool.session_replica_id("s1") is None, "a dead replica still claims the session"
    assert pool.is_session_stale("s1") is True, "the loss was not recorded"

    rebound = pool.select_replica_id("r2", session_id="s1")
    assert rebound != holder
    assert pool.session_replica_id("s1") == rebound
    assert pool.is_session_stale("s1") is True, "a cold restart erased the history loss"


def test_a_continuation_may_be_refused_when_its_holder_is_gone(mocker):
    """The router owns the decision, so a caller can refuse instead of going cold."""
    from vllm_omni.engine.stage_pool import StageUnavailableError

    pool = _pool(mocker)
    holder = pool.bind_session_replica("s1", 1)
    # Mark the holder dead without releasing its routing state: this is the window
    # in which the pool still knows where the session was.
    pool._unavailable_replicas.add(holder)

    with pytest.raises(StageUnavailableError, match="cannot be served from its history"):
        pool.session_replica_id("s1", allow_cold=False)


def test_a_stale_session_forgets_the_loss_only_when_released(mocker):
    pool = _pool(mocker)
    holder = pool.bind_session_replica("s1", 1)
    pool.mark_replica_unavailable(holder)

    assert pool.is_session_stale("s1") is True
    pool.release_session("s1")
    assert pool.is_session_stale("s1") is False


def test_aged_out_session_still_refuses_a_continuation(mocker):
    """A retired record must not turn a rejected continuation into a cold start.

    The bound only exists so untended lost ids cannot grow forever. Dropping the
    record entirely would also drop the *only* evidence that the id is a lost
    session, and ``allow_cold=False`` would then see an unknown id: it returns
    instead of raising, and the non-reset submit path silently picks a fresh
    replica. Keep the memory bound, keep the rejection.
    """
    from vllm_omni.engine import stage_pool as sp
    from vllm_omni.engine.stage_pool import StageUnavailableError

    pool = _diffusion_pool(mocker)
    limit = sp.MAX_STALE_SESSIONS
    assert limit > 0

    for index in range(limit + 50):
        session_id = f"lost-{index}"
        # A live binding whose holder is unreachable becomes a lost session.
        pool._bind_session(session_id, 0)
        pool.session_replica_id(session_id, allow_cold=True)
        pool.mark_replica_unavailable(0)

    # The bound holds: the oldest owner record is gone.
    assert len(pool._stale_sessions) <= limit
    assert "lost-0" not in pool._stale_sessions

    # An aged-out id that still declares a continuation is refused by the
    # request's own chunk base, independent of what the pool remembers.
    with pytest.raises(StageUnavailableError, match="cannot be served from its history"):
        _submit(pool, mocker, "r-aged-chunk", extra={"session_id": "lost-0", "chunk_base": 3})
    # A fresh id at chunk 0 is a genuine first request and stays usable.
    assert _submit(pool, mocker, "r-fresh", extra={"session_id": "brand-new"}) is not None


def test_a_pin_on_the_holder_keeps_both_ledgers_in_step(mocker):
    pool = _pool(mocker)
    holder = pool.bind_session_replica("s1", 1)
    pool.reserve_requested_replica("r9", holder)

    assert pool.preselect_replica_id("r9", session_id="s1") == holder
    assert pool.session_replica_id("s1") == holder


def test_a_pin_adopts_the_session_when_it_has_no_holder_yet(mocker):
    pool = _pool(mocker)
    pool.reserve_requested_replica("r9", 1)

    assert pool.preselect_replica_id("r9", session_id="fresh") == 1
    assert pool.session_replica_id("fresh") == 1


def test_releasing_a_session_frees_its_binding(mocker):
    pool = _pool(mocker)
    holder = pool.bind_session_replica("s1", 0)

    assert pool.release_session("s1") == holder
    assert pool.session_replica_id("s1") is None
    assert pool.release_session("s1") is None


def test_binding_a_session_to_an_unavailable_replica_is_refused(mocker):
    from vllm_omni.engine.stage_pool import StageUnavailableError

    pool = _pool(mocker)
    pool.mark_replica_unavailable(1)

    with pytest.raises(StageUnavailableError):
        pool.bind_session_replica("s1", 1)


def test_an_active_session_outlives_newer_idle_ones(mocker, monkeypatch):
    """Eviction drops the least recently routed binding, not the oldest bind."""
    from vllm_omni.engine import stage_pool

    monkeypatch.setattr(stage_pool, "MAX_SESSION_BINDINGS", 2)
    pool = _pool(mocker)
    pool.select_replica_id("r1", session_id="active")
    pool.select_replica_id("r2", session_id="idle")
    pool.select_replica_id("r3", session_id="active")

    pool.select_replica_id("r4", session_id="new")

    assert pool.session_replica_id("active") is not None
    assert pool.session_replica_id("idle") is None
    assert pool.session_binding_count() == 2


def test_the_session_identity_is_read_from_the_request_params():
    class _Params:
        extra_args = {"session_id": "s1"}

    class _NoSession:
        extra_args = {}

    class _NoExtra:
        pass

    assert session_id_of(_Params()) == "s1"
    assert session_id_of(_NoSession()) is None
    assert session_id_of(_NoExtra()) is None


def test_the_serialized_tick_is_the_stage_pool_session_identity():
    from vllm_omni.experimental.ar_diffusion.tick_protocol import ARDiffusionTickRequest

    class _TickOnly:
        extra_args = ARDiffusionTickRequest(
            session_id="tick-session", request_id="req-1", chunk_index=0, reset=True
        ).to_extra_args()

    class _ConflictingLegacy:
        extra_args = {
            "session_id": "legacy-session",
            "reset": False,
            **ARDiffusionTickRequest(
                session_id="tick-session", request_id="req-1", chunk_index=0, reset=True
            ).to_extra_args(),
        }

    assert session_id_of(_TickOnly()) == "tick-session"
    assert session_reset_requested(_TickOnly()) is True
    assert session_id_of(_ConflictingLegacy()) == "tick-session"
    assert session_reset_requested(_ConflictingLegacy()) is True


# ---- Distributed mode: a session hit must also record the request's route ----


def _distributed_pool(mocker, replicas: int = 2) -> StagePool:
    pool = _pool(mocker, replicas)
    pool.attach_hub(mocker.Mock())
    pool.attach_load_balancer(mocker.Mock())
    for replica_id in range(replicas):
        pool.add_client(f"tcp://replica-{replica_id}", mocker.Mock(), replica_id=replica_id)
    pool._hub.get_replicas_for_stage.return_value = ReplicaList(
        replicas=[
            ReplicaInfo(
                input_addr=f"tcp://replica-{replica_id}",
                output_addr=f"tcp://replica-{replica_id}-out",
                stage_id=0,
                status=ReplicaStatus.UP,
                queue_length=0,
                last_heartbeat=0.0,
                registered_at=0.0,
            )
            for replica_id in range(replicas)
        ],
        timestamp=0.0,
    )
    return pool


def test_a_distributed_session_follow_up_records_its_route(mocker):
    """pick() returns the holder; abort and interaction look the route up later."""
    pool = _distributed_pool(mocker)
    holder = pool.bind_session_replica("s1", 1)

    picked = asyncio.run(pool.pick("r2", session_id="s1"))

    assert picked == holder
    assert pool.get_bound_replica_id("r2") == holder
    assert pool._affinity["r2"] == "tcp://replica-1"


def test_a_session_hit_replaces_a_stale_affinity_entry(mocker):
    pool = _distributed_pool(mocker)
    holder = pool.bind_session_replica("s1", 1)
    pool._affinity["r2"] = "tcp://replica-0"

    asyncio.run(pool.pick("r2", session_id="s1"))

    assert pool._affinity["r2"] == "tcp://replica-1"
    assert pool.get_bound_replica_id("r2") == holder


def test_preselection_of_a_session_follow_up_records_its_route(mocker):
    pool = _distributed_pool(mocker)
    holder = pool.bind_session_replica("s1", 1)

    assert pool.preselect_replica_id("r3", session_id="s1") == holder
    assert pool.get_bound_replica_id("r3") == holder
    assert pool._affinity["r3"] == "tcp://replica-1"


def test_fresh_preselection_binds_session_before_follow_up(mocker):
    pool = _distributed_pool(mocker)
    pool._lb.select.return_value = 1
    first = pool.preselect_replica_id("first", session_id="new-session")
    pool._lb.select.return_value = 0
    follow_up = pool.preselect_replica_id("follow-up", session_id="new-session")
    assert first == follow_up == 1
    assert pool.session_replica_id("new-session", allow_cold=False) == 1
    assert pool.get_bound_replica_id("first") == 1
    assert pool.get_bound_replica_id("follow-up") == 1
    pool._lb.select.assert_called_once()


def test_an_abort_reaches_the_replica_that_holds_the_session(mocker):
    pool = _distributed_pool(mocker)
    holder = pool.bind_session_replica("s1", 1)
    asyncio.run(pool.pick("r4", session_id="s1"))
    holder_client = pool.clients[holder]
    holder_client.abort_requests_async = mocker.AsyncMock()
    other_client = pool.clients[1 - holder]
    other_client.abort_requests_async = mocker.AsyncMock()

    asyncio.run(pool.abort_requests(["r4"]))

    holder_client.abort_requests_async.assert_awaited_once_with(["r4"])
    other_client.abort_requests_async.assert_not_awaited()


def test_a_mid_request_interaction_follows_the_session_holder(mocker):
    pool = _distributed_pool(mocker)
    holder = pool.bind_session_replica("s1", 1)
    asyncio.run(pool.pick("r5", session_id="s1"))
    holder_client = pool.clients[holder]
    holder_client.submit_interaction_async = mocker.AsyncMock(return_value=None)

    asyncio.run(pool.submit_interaction("r5", mocker.Mock()))

    holder_client.submit_interaction_async.assert_awaited_once()


# ---- Diffusion submit path: the request's session decides the replica ----


def _diffusion_pool(mocker, replicas: int = 2):
    pool = _pool(mocker, replicas)
    for replica_id in range(replicas):
        # Keep the replica object (its ``stage_type`` selects the diffusion path)
        # and give it just the async submit the pool calls.
        pool.clients[replica_id].add_request_async = mocker.AsyncMock()
    return pool


def _submit(pool, mocker, request_id: str, *, extra: dict | None = None):
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    params = OmniDiffusionSamplingParams(extra_args=extra or {})
    req_state = mocker.Mock(sampling_params_list=[params], trace=None)
    return asyncio.run(pool.submit_initial(request_id, req_state, request=mocker.Mock(payload_sender_info=None)))


def test_submit_initial_routes_a_diffusion_follow_up_to_its_holder(mocker):
    """The submit path is where a session's request actually chooses a replica."""
    pool = _diffusion_pool(mocker)

    first = _submit(pool, mocker, "r1", extra={"session_id": "s1"})
    second = _submit(pool, mocker, "r2", extra={"session_id": "s1"})

    assert second == first, "the follow-up was submitted to another replica"
    assert pool.session_replica_id("s1") == first


def _submit_tick(pool, mocker, request_id: str, *, session_id: str, reset: bool = False) -> int:
    from vllm_omni.experimental.ar_diffusion.tick_protocol import ARDiffusionTickRequest
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    tick = ARDiffusionTickRequest(session_id=session_id, request_id=request_id, chunk_index=0, reset=reset)
    params = OmniDiffusionSamplingParams(extra_args=tick.to_extra_args())
    req_state = mocker.Mock(sampling_params_list=[params], trace=None)
    return asyncio.run(pool.submit_initial(request_id, req_state, request=mocker.Mock(payload_sender_info=None)))


def test_submit_initial_reset_stays_on_the_holder_while_worker_releases_its_state(mocker):
    """A namespaced tick reset reaches the worker that owns its KV and grant."""
    pool = _diffusion_pool(mocker)
    first = _submit_tick(pool, mocker, "r1", session_id="s1")
    old_holder = pool.clients[first]
    other = pool.clients[1 - first]
    old_holder.add_request_async.reset_mock()

    second = _submit_tick(pool, mocker, "r2", session_id="s1", reset=True)

    assert second == first, "reset moved before the old worker could release its state"
    old_holder.add_request_async.assert_awaited_once()
    other.add_request_async.assert_not_awaited()
    assert pool.session_replica_id("s1") == first


def test_submit_initial_without_a_session_is_unaffected(mocker):
    pool = _diffusion_pool(mocker)

    _submit(pool, mocker, "r1")
    _submit(pool, mocker, "r2")

    assert pool.session_binding_count() == 0


@pytest.mark.parametrize("pin_kind", ["requested", "pinned"])
def test_submit_initial_rejects_explicit_replica_conflicting_with_session_holder(mocker, pin_kind):
    """The submit path must enforce affinity even when preselection was bypassed."""
    from vllm_omni.engine.stage_pool import StageUnavailableError
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    pool = _diffusion_pool(mocker)
    holder = _submit(pool, mocker, "r1", extra={"session_id": "s1"})
    other = 1 - holder
    params = OmniDiffusionSamplingParams(extra_args={"session_id": "s1"})
    req_state = mocker.Mock(sampling_params_list=[params], trace=None)
    kwargs = {"requested_replica_id": other} if pin_kind == "requested" else {"pinned_replica_id": other}

    with pytest.raises(StageUnavailableError, match="held by replica"):
        asyncio.run(pool.submit_initial("r2", req_state, request=mocker.Mock(payload_sender_info=None), **kwargs))

    assert pool.session_replica_id("s1") == holder, "the rejected pin changed the session owner"


def test_submit_initial_refuses_continuation_after_holder_loss(mocker):
    """A continuation cannot silently start cold after its session holder dies."""
    from vllm_omni.engine.stage_pool import StageUnavailableError

    pool = _diffusion_pool(mocker)
    holder = pool.bind_session_replica("s1", 0)
    pool.mark_replica_unavailable(holder)

    with pytest.raises(StageUnavailableError, match="cannot be served from its history"):
        _submit(pool, mocker, "r2", extra={"session_id": "s1"})


@pytest.mark.parametrize("replace", ["assign", "reattach"])
def test_submit_initial_refuses_continuation_on_a_replaced_slot_client(mocker, replace):
    """A replacement client in the holder's slot does not inherit its history."""
    from vllm_omni.engine.stage_pool import StageUnavailableError

    pool = _diffusion_pool(mocker)
    holder = _submit(pool, mocker, "r1", extra={"session_id": "s1"})
    replacement = _Replica()
    replacement.add_request_async = mocker.AsyncMock()
    if replace == "assign":
        pool.clients[holder] = replacement
    else:
        pool.add_client(f"tcp://replacement-{holder}", replacement, replica_id=holder)

    with pytest.raises(StageUnavailableError, match="cannot be served from its history"):
        _submit(pool, mocker, "r2", extra={"session_id": "s1", "chunk_base": 3})

    replacement.add_request_async.assert_not_awaited()
    assert pool.session_replica_id("s1") is None
    assert pool.is_session_stale("s1") is True
    with pytest.raises(StageUnavailableError, match="lost its replica"):
        _submit(pool, mocker, "r3", extra={"session_id": "s1", "chunk_base": 3})

    replica = _submit(pool, mocker, "r4", extra={"session_id": "s1", "reset": True})
    assert pool.session_replica_id("s1") == replica
    assert _submit(pool, mocker, "r5", extra={"session_id": "s1", "chunk_base": 4}) == replica


def test_a_session_binding_does_not_keep_a_replaced_client_alive(mocker):
    import gc
    import weakref

    pool = _pool(mocker)
    holder = pool.bind_session_replica("s1", 0)
    dead = weakref.ref(pool.clients[holder])

    pool.clients[holder] = _Replica()
    gc.collect()

    assert dead() is None, "the session ledger retained the replaced client"
    assert pool.session_replica_id("s1") is None
    assert pool.is_session_stale("s1") is True


def test_submit_initial_reset_can_start_cold_after_holder_loss(mocker):
    """An explicit reset discards stale history instead of refusing recovery."""
    pool = _diffusion_pool(mocker)
    holder = pool.bind_session_replica("s1", 0)
    pool.mark_replica_unavailable(holder)

    replica = _submit(pool, mocker, "r2", extra={"session_id": "s1", "reset": True})

    assert replica != holder
    assert pool.session_replica_id("s1") == replica
    assert pool.is_session_stale("s1") is True


def test_distributed_session_lookup_refuses_an_attached_but_down_holder(mocker):
    """An attached slot alone is not enough when the coordinator marks it DOWN."""
    from vllm_omni.engine.stage_pool import StageUnavailableError

    pool = _distributed_pool(mocker)
    holder = pool.bind_session_replica("s1", 1)
    snapshot = pool._hub.get_replicas_for_stage.return_value
    snapshot.replicas[holder].status = ReplicaStatus.DOWN

    with pytest.raises(StageUnavailableError, match="cannot be served from its history"):
        pool.session_replica_id("s1", allow_cold=False)

    assert pool.select_reference_replica("new", torch.zeros(1)) is None
    assert pool.session_replica_id("s1", allow_cold=True) is None
    assert pool.is_session_stale("s1") is True


def test_reference_route_respects_load_and_explicit_placement(mocker):
    pool = _pool(mocker)
    ref = torch.arange(12, dtype=torch.float32)
    assert pool.select_reference_replica("first", ref) == 0
    pool.bind_requested_replica("first", 0)
    assert pool.select_reference_replica("repeat", ref.clone()) == 0
    assert pool.select_reference_replica("different", ref + 1) == 1
    pool.reserve_requested_replica("reserved", 0)
    pool.bind_requested_replica("another", 0)
    assert pool.select_reference_replica("spill", ref) == 1
    assert pool.select_reference_replica("reserved", ref) is None
    assert pool.select_reference_replica("first", ref) is None


def test_oversized_reference_skips_the_digest_and_falls_back_to_load(mocker):
    """A large prewarm waveform is never copied or hashed on the event loop."""
    pool = _pool(mocker)
    pool.bind_requested_replica("busy", 0)
    oversized = torch.empty(pool._MAX_REFERENCE_HASH_BYTES // 4 + 1, dtype=torch.float32)

    def _fail(*args, **kwargs):
        raise AssertionError("hashlib must not hash an over-limit reference")

    digest = mocker.patch("vllm_omni.engine.stage_pool.hashlib.blake2b", side_effect=_fail)
    assert pool.select_reference_replica("large", oversized) == 1
    digest.assert_not_called()
    mocker.stop(digest)
    assert pool._reference_replicas == {}

    assert pool.select_reference_replica("small", torch.zeros(4)) is not None
    assert len(pool._reference_replicas) == 1


def test_serial_repeated_reference_visits_idle_workers_then_reuses_last(mocker):
    pool = _pool(mocker, replicas=4)
    ref = torch.zeros(1)
    for i, expected in enumerate((0, 1, 2, 3, 3)):
        request = str(i)
        assert pool.select_reference_replica(request, ref) == expected
        pool.bind_requested_replica(request, expected)
        pool.release_binding(request)
    assert pool.select_reference_replica("new", ref + 1) == 0


def test_serial_cold_references_rotate_across_idle_replicas(mocker):
    pool = _pool(mocker, replicas=4)
    placements = []
    for i in range(32):
        request = str(i)
        replica = pool.select_reference_replica(request, torch.tensor([float(i)]))
        pool.bind_requested_replica(request, replica)
        placements.append(replica)
        pool.release_binding(request)
    assert placements == [0, 1, 2, 3] * 8
    assert pool.select_reference_replica("repeat", torch.tensor([31.0])) == 3
