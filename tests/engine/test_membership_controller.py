# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace

import pytest

from vllm_omni.distributed.omni_coordinator.messages import ReplicaStatus
from vllm_omni.engine.membership_controller import MembershipController
from vllm_omni.engine.stage_pool import StagePool

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class FakeHub:
    def __init__(self, snapshots=None):
        self.snapshots = list(snapshots or [])
        self.closed = False

    def get_replica_list(self):
        if self.snapshots:
            return self.snapshots.pop(0)
        return SimpleNamespace(replicas=[])

    def close(self):
        self.closed = True


async def _wait_until(predicate, timeout=1):
    async def _poll():
        while not predicate():
            await asyncio.sleep(0.001)

    await asyncio.wait_for(_poll(), timeout=timeout)


class FakePool:
    def __init__(self, stage_id: int):
        self.stage_id = stage_id
        self.clients: list[object] = []
        self.added: list[tuple[str, object, int | None]] = []
        self.removed: list[str] = []
        self.hub = None
        self.lb = None
        self.replica_ids: dict[str, int] = {}

    def attach_hub(self, hub):
        self.hub = hub

    def attach_load_balancer(self, lb):
        self.lb = lb

    def add_client(self, input_addr, client, *, replica_id=None):
        self.added.append((input_addr, client, replica_id))
        self.clients.append(client)
        resolved_replica_id = len(self.clients) - 1 if replica_id is None else replica_id
        self.replica_ids[input_addr] = resolved_replica_id
        return resolved_replica_id

    def release_replica_bindings(self, replica_id):
        return ["req-1", "req-2"]

    def remove_client(self, input_addr):
        self.removed.append(input_addr)
        return SimpleNamespace(shutdown=lambda: self.removed.append("shutdown"))

    def get_client_by_addr(self, input_addr):
        return SimpleNamespace() if input_addr in self.replica_ids else None

    def get_replica_id_by_addr(self, input_addr):
        return self.replica_ids.get(input_addr)


def _snapshot(*replicas):
    return SimpleNamespace(replicas=list(replicas))


def _replica(stage_id: int, input_addr: str, status=ReplicaStatus.UP):
    return SimpleNamespace(stage_id=stage_id, input_addr=input_addr, status=status)


def _controller(monkeypatch, pool, hub, remote_replica_factory=None):
    import vllm_omni.engine.membership_controller as membership_mod

    monkeypatch.setattr(membership_mod, "OmniCoordClientForHub", lambda _addr: hub)
    if remote_replica_factory is None:

        def remote_replica_factory(stage_id, replica_id):
            return SimpleNamespace(client_addresses={"input_address": f"tcp://stage-{stage_id}-replica-{replica_id}"})

    return MembershipController(
        stage_pools=[pool],
        coordinator_pub_address="tcp://127.0.0.1:12345",
        load_balancer_factory=lambda: object(),
        remote_replica_factory=remote_replica_factory,
    )


@pytest.mark.asyncio
async def test_watch_replica_list_unregisters_disappeared_replicas(monkeypatch):
    pool = FakePool(stage_id=0)
    hub = FakeHub(
        snapshots=[
            _snapshot(_replica(0, "tcp://gone")),
            _snapshot(),
        ]
    )
    controller = _controller(monkeypatch, pool, hub)
    controller.WATCH_INTERVAL_S = 0
    unregistered = []

    async def _handle_unregister(stage_id, input_addr, *args, **kwargs):
        unregistered.append((stage_id, input_addr))
        controller._shutdown_event.set()

    controller.handle_unregister = _handle_unregister  # type: ignore[method-assign]

    await asyncio.wait_for(controller._watch_replica_list(), timeout=1)
    await controller.drain_tasks(timeout=1)

    assert unregistered == [(0, "tcp://gone")]


@pytest.mark.asyncio
async def test_shutdown_closes_hub_then_cancels_watcher(monkeypatch):
    pool = FakePool(stage_id=0)
    hub = FakeHub()
    controller = _controller(monkeypatch, pool, hub)
    watcher = asyncio.create_task(asyncio.sleep(10))
    controller._watcher_task = watcher

    controller.shutdown()
    await asyncio.sleep(0)

    assert hub.closed is True
    assert watcher.cancelled()


@pytest.mark.asyncio
async def test_drain_tasks_waits_for_membership_tasks(monkeypatch):
    pool = FakePool(stage_id=0)
    controller = _controller(monkeypatch, pool, FakeHub())
    completed = []

    async def _task():
        await asyncio.sleep(0)
        completed.append(True)

    controller._spawn_task(_task(), label="unit")
    await controller.drain_tasks(timeout=1)

    assert completed == [True]


@pytest.mark.asyncio
async def test_do_register_offloads_remote_factory(monkeypatch):
    pool = FakePool(stage_id=0)
    factory_thread_ids = []

    def _factory(stage_id, replica_id):
        factory_thread_ids.append(threading.get_ident())
        return SimpleNamespace(client_addresses={"input_address": f"tcp://stage-{stage_id}-replica-{replica_id}"})

    controller = _controller(monkeypatch, pool, FakeHub(), remote_replica_factory=_factory)

    await controller._do_register(0, 1)

    assert factory_thread_ids
    assert factory_thread_ids[0] != threading.get_ident()
    assert pool.added[0] == ("tcp://stage-0-replica-1", pool.clients[0], 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["missing-address", "add-client"])
async def test_do_register_shuts_down_rejected_client(monkeypatch, failure):
    shutdown_calls = 0

    class Client:
        client_addresses = {} if failure == "missing-address" else {"input_address": "tcp://rejected"}

        def shutdown(self):
            nonlocal shutdown_calls
            shutdown_calls += 1

    pool = FakePool(stage_id=0)
    if failure == "add-client":
        monkeypatch.setattr(pool, "add_client", lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("reject")))
    controller = _controller(monkeypatch, pool, FakeHub(), remote_replica_factory=lambda *_args: Client())

    with pytest.raises(RuntimeError):
        await controller._do_register(0, 1)

    assert shutdown_calls == 1


@pytest.mark.asyncio
async def test_unregister_then_register_restores_coordinator_replica_slot(monkeypatch):
    class Client:
        def __init__(self, input_addr: str) -> None:
            self.client_addresses = {"input_address": input_addr}
            self.shutdown_calls = 0

        def shutdown(self) -> None:
            self.shutdown_calls += 1

    old_clients = [Client("tcp://old-0"), Client("tcp://old-1")]
    replacement = Client("tcp://new-1")
    pool = StagePool(0, old_clients)

    def factory(stage_id: int, replica_id: int):
        assert (stage_id, replica_id) == (0, 1)
        return replacement

    controller = _controller(monkeypatch, pool, FakeHub(), remote_replica_factory=factory)
    removed_replicas = []

    async def cleanup(_request_ids):
        return None

    controller.install_membership_handlers(
        output_queue=asyncio.Queue(),
        cleanup_callback=cleanup,
        replica_removed_callback=lambda stage_id, replica_id: removed_replicas.append((stage_id, replica_id)),
    )
    await controller.handle_unregister(0, "tcp://old-0")
    await controller.handle_unregister(0, "tcp://old-1")

    await controller.handle_register(0, 1)
    await controller.drain_tasks(timeout=1)

    assert pool.clients == [None, replacement]
    assert pool.get_replica_id_by_addr("tcp://new-1") == 1
    assert pool.get_replica_id_by_addr("tcp://old-1") is None
    assert pool.available_replica_ids() == [1]
    assert removed_replicas == [(0, 0), (0, 1)]


@pytest.mark.asyncio
async def test_unregister_awaits_async_removal_handler_before_request_cleanup(monkeypatch):
    pool = FakePool(stage_id=0)
    pool.replica_ids["tcp://replica-0"] = 0
    controller = _controller(monkeypatch, pool, FakeHub())
    order: list[str] = []

    async def on_removed(stage_id: int, replica_id: int) -> None:
        await asyncio.sleep(0)
        order.append(f"removed:{stage_id}:{replica_id}")

    async def cleanup(request_ids: list[str]) -> None:
        order.append("cleanup:" + ",".join(request_ids))

    controller.install_membership_handlers(
        output_queue=asyncio.Queue(),
        cleanup_callback=cleanup,
        replica_removed_callback=on_removed,
    )

    await controller.handle_unregister(0, "tcp://replica-0", cleanup_callback=cleanup)

    # The session owner closes its sessions before the generic per-request
    # cleanup runs, so the client observes a session close, not a bare abort.
    assert order == ["removed:0:0", "cleanup:req-1,req-2"]


def _worker(mocker, address):
    return SimpleNamespace(
        stage_type="diffusion",
        client_addresses={"input_address": address},
        shutdown=mocker.Mock(),
        add_request_async=mocker.AsyncMock(),
        abort_requests_async=mocker.AsyncMock(),
    )


@pytest.mark.asyncio
async def test_unregister_clears_only_departed_llm_processor_state(monkeypatch, mocker):
    from vllm_omni.outputs.output_processor import MultimodalOutputProcessor

    old, sibling, new = [_worker(mocker, f"tcp://{name}") for name in ("old", "sibling", "new")]
    for worker in (old, sibling, new):
        worker.stage_type = "llm"
    processor = MultimodalOutputProcessor(tokenizer=None, log_stats=False)
    pool = StagePool(0, [old, sibling], output_processor=processor)
    for slot, external in enumerate(("lost", "live")):
        internal = f"{external}-internal"
        pool.bind_request_to_replica(external, slot)
        processor.request_states[internal] = SimpleNamespace(external_req_id=external, parent_req=None, lora_name=None)
        processor.external_req_ids[external] = [internal]

    controller = _controller(monkeypatch, pool, FakeHub(), lambda *_: new)
    await controller.handle_unregister(0, "tcp://old", cleanup_callback=pool.abort_requests)
    await controller.handle_register(0, 0)
    await controller.drain_tasks(timeout=2)

    assert pool.clients == [new, sibling]
    assert set(processor.request_states) == {"live-internal"}
    assert processor.external_req_ids == {"live": ["live-internal"]}
    for worker in (old, sibling, new):
        worker.abort_requests_async.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("address", ["tcp://first", "tcp://second"])
async def test_controller_slot_reuse_cannot_transfer_history(monkeypatch, mocker, dynamic, address):
    """Exercise controller events directly, without master registration or TCP socket rebinding."""
    from vllm_omni.engine.stage_pool import StageUnavailableError
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    old = _worker(mocker, "tcp://first")
    new = _worker(mocker, address)
    pool = StagePool(0, [] if dynamic else [old])
    hub = FakeHub([_snapshot(_replica(0, "tcp://first")), _snapshot()])
    factory = mocker.Mock(side_effect=[old, new] if dynamic else [new])
    controller = _controller(monkeypatch, pool, hub, factory)
    if dynamic:
        await controller.handle_register(0, 0)
        await controller.drain_tasks(timeout=1)
    pool.bind_session_replica("movie", 0)
    pool.bind("old", "tcp://first")

    pending = []
    spawn = controller._spawn_task

    def defer(coro, *, label):
        if label.startswith("unregister"):
            pending.append(coro)
        else:
            spawn(coro, label=label)

    controller.WATCH_INTERVAL_S = 0
    monkeypatch.setattr(controller, "_spawn_task", defer)
    watcher = controller.start()
    try:
        await _wait_until(lambda: bool(pending))
    finally:
        watcher.cancel()
        with pytest.raises(asyncio.CancelledError):
            await watcher
    monkeypatch.setattr(hub, "get_replicas_for_stage", lambda stage: _snapshot(_replica(stage, address)), raising=False)
    await controller.handle_register(0, 0)
    await controller.drain_tasks(timeout=1)
    await asyncio.gather(*pending)
    await controller.drain_tasks(timeout=1)
    assert pool.clients == [new]
    old.shutdown.assert_called_once()
    new.shutdown.assert_not_called()
    assert pool.get_bound_client("old") is None

    async def submit(reset):
        params = OmniDiffusionSamplingParams(extra_args={"session_id": "movie", "chunk_base": 2, "reset": reset})
        state = SimpleNamespace(sampling_params_list=[params], trace=None)
        return await pool.submit_initial("next", state, object(), requested_replica_id=0)

    with pytest.raises(StageUnavailableError, match="cannot be served from its history"):
        await submit(False)
    new.add_request_async.assert_not_awaited()
    assert await submit(True) == 0
    new.add_request_async.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("notify", [False, True])
async def test_local_death_blocks_publication_until_request_cleanup(monkeypatch, mocker, notify):
    from vllm.v1.engine.exceptions import EngineDeadError

    from tests.helpers.stage_metadata import make_stage_metadata
    from vllm_omni.engine.orchestrator import Orchestrator, OrchestratorRequestState
    from vllm_omni.engine.stage_pool import StageUnavailableError

    old, new = _worker(mocker, "tcp://worker"), _worker(mocker, "tcp://worker")
    pool = StagePool(0, [])
    controller = _controller(monkeypatch, pool, FakeHub(), mocker.Mock(side_effect=[old, new]))
    await controller.handle_register(0, 0)
    await controller.drain_tasks(timeout=1)
    errors: asyncio.Queue = asyncio.Queue()
    orchestrator = Orchestrator(
        request_async_queue=asyncio.Queue(),
        output_async_queue=errors,
        rpc_async_queue=asyncio.Queue(),
        stage_pools=[pool],
        stage_metadata=[make_stage_metadata(stage_type="diffusion")],
        membership_controller=controller,
    )
    pool.bind_session_replica("idle", 0)
    pool.bind("active", "tcp://worker")
    orchestrator.request_states["active"] = OrchestratorRequestState(request_id="active", stage_submit_ts={0: 1.0})
    evicted, resume, ready = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def pause_cleanup(*args):
        evicted.set()
        await resume.wait()

    read_address = StagePool._client_input_addr

    def observe_candidate(client):
        if client is new:
            ready.set()
        return read_address(client)

    monkeypatch.setattr(StagePool, "_client_input_addr", staticmethod(observe_candidate))
    monkeypatch.setattr(orchestrator, "_invalidate_dit_load", pause_cleanup)
    death = asyncio.create_task(orchestrator._handle_dead_replica(0, 0, EngineDeadError("lost worker")))
    try:
        await asyncio.wait_for(evicted.wait(), timeout=2)
        assert pool.get_bound_replica_id("active") == 0
        if notify:
            await controller.handle_unregister(0, "tcp://worker")
        await controller.handle_register(0, 0)
        await asyncio.wait_for(ready.wait(), timeout=2)
        assert pool.clients == [None]
    finally:
        resume.set()
        await death
        await controller.drain_tasks(timeout=2)

    assert errors.get_nowait().request_id == "active"
    assert errors.empty()
    assert not orchestrator.request_states
    assert pool.get_bound_replica_id("active") is None
    assert pool.clients == [new]
    new.abort_requests_async.assert_not_awaited()
    assert pool.is_session_stale("idle")
    with pytest.raises(StageUnavailableError, match="cannot be served from its history"):
        pool.session_replica_id("idle", allow_cold=False)
    old.shutdown.assert_called_once()
    new.shutdown.assert_not_called()


@pytest.mark.asyncio
async def test_conflicting_registration_preserves_live_owner(monkeypatch, mocker):
    old, other = _worker(mocker, "tcp://old"), _worker(mocker, "tcp://taken")
    candidate = _worker(mocker, "tcp://taken")
    pool = StagePool(0, [old, other])
    pool.bind_request_to_replica("active", 0)
    pool.bind_session_replica("movie", 0)
    hub = FakeHub()
    monkeypatch.setattr(
        hub, "get_replicas_for_stage", lambda stage: _snapshot(_replica(stage, "tcp://old")), raising=False
    )
    controller = _controller(monkeypatch, pool, hub, lambda *_: candidate)
    errors: asyncio.Queue = asyncio.Queue()
    cleanup, removed = mocker.AsyncMock(), mocker.AsyncMock()
    controller.install_membership_handlers(
        output_queue=errors, cleanup_callback=cleanup, replica_removed_callback=removed
    )

    await controller.handle_register(0, 0)
    await controller.drain_tasks(timeout=2)

    candidate.shutdown.assert_called_once()
    assert pool.clients == [old, other]
    old.shutdown.assert_not_called()
    other.shutdown.assert_not_called()
    assert pool.get_bound_client("active") is old
    assert pool.session_replica_id("movie", allow_cold=False) == 0
    removed.assert_not_awaited()
    cleanup.assert_not_awaited()
    assert errors.empty()


@pytest.mark.asyncio
async def test_inflight_address_claim_preserves_other_slot(monkeypatch, mocker):
    old, other = _worker(mocker, "tcp://a"), _worker(mocker, "tcp://b")
    first, second = _worker(mocker, "tcp://new"), _worker(mocker, "tcp://new")
    pool = StagePool(0, [old, other])
    controller = _controller(monkeypatch, pool, FakeHub(), lambda stage, slot: [first, second][slot])
    entered, resume = asyncio.Event(), asyncio.Event()

    async def removed(stage, slot):
        if slot == 0:
            entered.set()
            await resume.wait()

    controller.install_membership_handlers(
        output_queue=asyncio.Queue(), cleanup_callback=mocker.AsyncMock(), replica_removed_callback=removed
    )
    await controller.handle_register(0, 0)
    try:
        await asyncio.wait_for(entered.wait(), timeout=2)
        await controller.handle_register(0, 1)
        await _wait_until(lambda: (0, 1) not in controller._attaching_remote_replicas)
        assert pool.clients == [None, other]
        other.shutdown.assert_not_called()
        second.shutdown.assert_called_once()
    finally:
        resume.set()
        await controller.drain_tasks(timeout=2)
    assert pool.clients == [first, other]


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["attach", "shutdown", "unregister-first"])
async def test_owner_cleanup_precedes_slot_reuse(monkeypatch, mocker, outcome):
    old = _worker(mocker, "tcp://old")
    other = _worker(mocker, "tcp://taken")
    new = _worker(mocker, "tcp://new")
    factory = mocker.Mock(return_value=new)
    pool = StagePool(0, [old, other])
    pool.bind_request_to_replica("old-request", 0)
    pool.bind_session_replica("old-session", 0)
    controller = _controller(monkeypatch, pool, FakeHub(), factory)
    entered, resume = asyncio.Event(), asyncio.Event()
    errors: asyncio.Queue = asyncio.Queue()
    cleanup = mocker.AsyncMock()

    async def removed(stage, slot):
        entered.set()
        await resume.wait()

    controller.install_membership_handlers(
        output_queue=errors, cleanup_callback=cleanup, replica_removed_callback=removed
    )
    if outcome == "unregister-first":
        removal = asyncio.create_task(controller.handle_unregister(0, "tcp://old"))
        await asyncio.wait_for(entered.wait(), timeout=1)
    await controller.handle_register(0, 0)
    try:
        await asyncio.wait_for(entered.wait(), timeout=1)
        await controller.handle_register(0, 0)
        if outcome == "shutdown":
            controller.shutdown()
        assert pool.clients == [None, other]
        cleanup.assert_not_awaited()
    finally:
        resume.set()
        if outcome == "unregister-first":
            await removal
        await controller.drain_tasks(timeout=1)

    factory.assert_called_once_with(0, 0)
    cleanup.assert_awaited_once_with(["old-request"])
    assert errors.get_nowait().request_id == "old-request"
    assert errors.empty()
    assert pool.is_session_stale("old-session")
    assert not controller._retiring
    if outcome == "shutdown":
        new.shutdown.assert_called_once()
        assert pool.clients == [None, other]
    else:
        assert pool.clients == [new, other]
        new.shutdown.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("callback", ["removed", "cleanup"])
@pytest.mark.parametrize("cancel", [False, True])
async def test_failed_retirement_blocks_waiting_and_later_registrations(monkeypatch, mocker, callback, cancel):
    old = _worker(mocker, "tcp://old")
    other = _worker(mocker, "tcp://other")
    new = _worker(mocker, "tcp://new")
    pool = StagePool(0, [old, other])
    pool.bind_request_to_replica("old-request", 0)
    factory = mocker.Mock(return_value=new)
    controller = _controller(monkeypatch, pool, FakeHub(), factory)
    entered, resume = asyncio.Event(), asyncio.Event()

    async def fail(*args):
        entered.set()
        await resume.wait()
        raise RuntimeError("cleanup failed")

    errors: asyncio.Queue = asyncio.Queue()
    controller.install_membership_handlers(
        output_queue=errors,
        cleanup_callback=fail if callback == "cleanup" else mocker.AsyncMock(),
        replica_removed_callback=fail if callback == "removed" else None,
    )
    removal = asyncio.create_task(controller.handle_unregister(0, "tcp://old"))
    try:
        await asyncio.wait_for(entered.wait(), timeout=2)
        await controller.handle_register(0, 0)
        await _wait_until(lambda: (0, "tcp://new") in controller._pending_addresses)
        assert pool.clients == [None, other]
        if cancel:
            removal.cancel()
        resume.set()
        with pytest.raises(asyncio.CancelledError if cancel else RuntimeError):
            await removal
    finally:
        resume.set()
        await controller.drain_tasks(timeout=2)

    assert pool.clients == [None, other]
    new.shutdown.assert_called_once()
    error = errors.get_nowait()
    assert (error.request_id, error.stage_id, error.error) == ("old-request", 0, "stage replica disappeared")
    assert errors.empty()
    assert not controller._pending_addresses
    assert not controller._retiring
    await controller.handle_register(0, 0)
    await controller.drain_tasks(timeout=2)
    factory.assert_called_once_with(0, 0)
    assert pool.clients == [None, other]


@pytest.mark.asyncio
async def test_handle_register_deduplicates_inflight_and_attached_replica(monkeypatch):
    pool = FakePool(stage_id=0)
    factory_started = threading.Event()
    release_factory = threading.Event()
    factory_calls = []

    def _factory(stage_id, replica_id):
        factory_calls.append((stage_id, replica_id))
        factory_started.set()
        assert release_factory.wait(timeout=1)
        return SimpleNamespace(
            client_addresses={"input_address": f"tcp://stage-{stage_id}-replica-{replica_id}"},
            shutdown=lambda: None,
        )

    controller = _controller(monkeypatch, pool, FakeHub(), remote_replica_factory=_factory)

    await asyncio.gather(
        controller.handle_register(0, 2),
        controller.handle_register(0, 2),
    )
    assert await asyncio.to_thread(factory_started.wait, 1)

    await controller.handle_register(0, 2)
    release_factory.set()
    await controller.drain_tasks(timeout=1)

    await controller.handle_register(0, 2)
    await controller.drain_tasks(timeout=1)

    assert factory_calls == [(0, 2)]
    assert len(pool.added) == 1


@pytest.mark.asyncio
async def test_handle_register_allows_retry_after_factory_failure(monkeypatch):
    pool = FakePool(stage_id=0)
    factory_calls = 0

    def _factory(stage_id, replica_id):
        nonlocal factory_calls
        factory_calls += 1
        if factory_calls == 1:
            raise RuntimeError("injected registration failure")
        return SimpleNamespace(
            client_addresses={"input_address": f"tcp://stage-{stage_id}-replica-{replica_id}"},
            shutdown=lambda: None,
        )

    controller = _controller(monkeypatch, pool, FakeHub(), remote_replica_factory=_factory)

    await controller.handle_register(0, 3)
    await controller.drain_tasks(timeout=1)
    await controller.handle_register(0, 3)
    await controller.drain_tasks(timeout=1)

    assert factory_calls == 2
    assert len(pool.added) == 1


@pytest.mark.asyncio
async def test_unregister_allows_same_replica_to_register_again(monkeypatch):
    pool = FakePool(stage_id=0)
    factory_calls = 0

    def _factory(stage_id, replica_id):
        nonlocal factory_calls
        factory_calls += 1
        return SimpleNamespace(
            client_addresses={"input_address": f"tcp://stage-{stage_id}-replica-{replica_id}"},
            shutdown=lambda: None,
        )

    controller = _controller(monkeypatch, pool, FakeHub(), remote_replica_factory=_factory)

    await controller.handle_register(0, 4)
    await controller.drain_tasks(timeout=1)
    await controller.handle_unregister(0, "tcp://stage-0-replica-4")
    await controller.handle_register(0, 4)
    await controller.drain_tasks(timeout=1)

    assert factory_calls == 2
    assert len(pool.added) == 2


@pytest.mark.asyncio
async def test_handle_register_ignores_registration_after_shutdown(monkeypatch):
    pool = FakePool(stage_id=0)
    factory_calls = 0

    def _factory(stage_id, replica_id):
        nonlocal factory_calls
        factory_calls += 1
        return SimpleNamespace(
            client_addresses={"input_address": f"tcp://stage-{stage_id}-replica-{replica_id}"},
            shutdown=lambda: None,
        )

    controller = _controller(monkeypatch, pool, FakeHub(), remote_replica_factory=_factory)
    controller.shutdown()

    await controller.handle_register(0, 5)
    await controller.drain_tasks(timeout=1)

    assert factory_calls == 0
    assert pool.added == []


@pytest.mark.asyncio
async def test_shutdown_discards_client_from_inflight_registration(monkeypatch):
    pool = FakePool(stage_id=0)
    factory_started = threading.Event()
    release_factory = threading.Event()
    client_shutdown = threading.Event()

    def _factory(stage_id, replica_id):
        factory_started.set()
        assert release_factory.wait(timeout=1)
        return SimpleNamespace(
            client_addresses={"input_address": f"tcp://stage-{stage_id}-replica-{replica_id}"},
            shutdown=client_shutdown.set,
        )

    controller = _controller(monkeypatch, pool, FakeHub(), remote_replica_factory=_factory)

    await controller.handle_register(0, 6)
    assert await asyncio.to_thread(factory_started.wait, 1)
    controller.shutdown()
    release_factory.set()
    await controller.drain_tasks(timeout=1)

    assert client_shutdown.is_set()
    assert pool.added == []


@pytest.mark.asyncio
async def test_watcher_reconciles_replica_that_disappears_during_registration(monkeypatch):
    input_addr = "tcp://stage-0-replica-7"
    pool = StagePool(0, [])
    hub = FakeHub(
        snapshots=[
            _snapshot(_replica(0, input_addr)),
            _snapshot(),
        ]
    )
    factory_started = threading.Event()
    release_factory = threading.Event()
    client_shutdown = threading.Event()

    def _factory(stage_id, replica_id):
        assert (stage_id, replica_id) == (0, 7)
        factory_started.set()
        assert release_factory.wait(timeout=1)
        return SimpleNamespace(
            client_addresses={"input_address": input_addr},
            shutdown=client_shutdown.set,
        )

    controller = _controller(monkeypatch, pool, hub, remote_replica_factory=_factory)
    controller.WATCH_INTERVAL_S = 0
    original_handle_unregister = controller.handle_unregister
    first_unregister = asyncio.Event()
    second_unregister = asyncio.Event()
    unregister_calls = 0

    async def _track_unregister(stage_id, addr, *args, **kwargs):
        nonlocal unregister_calls
        await original_handle_unregister(stage_id, addr, *args, **kwargs)
        unregister_calls += 1
        if unregister_calls == 1:
            first_unregister.set()
        elif unregister_calls == 2:
            second_unregister.set()

    controller.handle_unregister = _track_unregister  # type: ignore[method-assign]

    await controller.handle_register(0, 7)
    assert await asyncio.to_thread(factory_started.wait, 1)
    watcher = controller.start()

    try:
        await asyncio.wait_for(first_unregister.wait(), timeout=1)
        assert pool.live_num_replicas == 0

        release_factory.set()
        await asyncio.wait_for(second_unregister.wait(), timeout=1)

        assert client_shutdown.is_set()
        assert pool.live_num_replicas == 0
        assert controller._attached_remote_replicas == set()
        assert controller._remote_replica_keys_by_input_addr == {}
    finally:
        release_factory.set()
        controller.shutdown()
        try:
            await watcher
        except asyncio.CancelledError:
            pass
        await controller.drain_tasks(timeout=1)


@pytest.mark.asyncio
async def test_attached_replica_survives_until_hub_observes_it_up(monkeypatch):
    class EmptyHub:
        def __init__(self):
            self.polls = 0

        def get_replica_list(self):
            self.polls += 1
            return SimpleNamespace(replicas=[], timestamp=0.0)

        def close(self):
            pass

    input_addr = "tcp://stage-0-replica-8"
    pool = StagePool(0, [])
    shutdown_calls = []
    hub = EmptyHub()

    def _factory(stage_id, replica_id):
        return SimpleNamespace(
            client_addresses={"input_address": input_addr},
            shutdown=lambda: shutdown_calls.append((stage_id, replica_id)),
        )

    controller = _controller(monkeypatch, pool, hub, remote_replica_factory=_factory)
    controller.WATCH_INTERVAL_S = 0.001

    await controller.handle_register(0, 8)
    await controller.drain_tasks(timeout=1)
    assert pool.live_num_replicas == 1

    watcher = controller.start()
    try:
        await _wait_until(lambda: hub.polls >= 3)

        assert shutdown_calls == []
        assert pool.live_num_replicas == 1
    finally:
        controller.shutdown()
        try:
            await watcher
        except asyncio.CancelledError:
            pass
        await controller.drain_tasks(timeout=1)


@pytest.mark.asyncio
async def test_up_observed_before_attach_does_not_qualify_attachment(monkeypatch):
    import vllm_omni.engine.membership_controller as membership_mod

    input_addr = "tcp://stage-0-replica-10"
    pool = StagePool(0, [])
    hub = FakeHub(
        snapshots=[
            _snapshot(_replica(0, input_addr)),
            _snapshot(),
        ]
    )
    shutdown_calls = []
    sleep_gates: asyncio.Queue[asyncio.Event] = asyncio.Queue()

    async def _controlled_sleep(_delay):
        gate = asyncio.Event()
        await sleep_gates.put(gate)
        await gate.wait()

    monkeypatch.setattr(membership_mod.asyncio, "sleep", _controlled_sleep)

    def _factory(stage_id, replica_id):
        return SimpleNamespace(
            client_addresses={"input_address": input_addr},
            shutdown=lambda: shutdown_calls.append((stage_id, replica_id)),
        )

    controller = _controller(monkeypatch, pool, hub, remote_replica_factory=_factory)
    watcher = controller.start()

    try:
        first_sleep = await asyncio.wait_for(sleep_gates.get(), timeout=1)
        await controller.handle_register(0, 10)
        await controller.drain_tasks(timeout=1)
        assert pool.live_num_replicas == 1

        first_sleep.set()
        await asyncio.wait_for(sleep_gates.get(), timeout=1)
        await controller.drain_tasks(timeout=1)

        assert shutdown_calls == []
        assert pool.live_num_replicas == 1
    finally:
        controller.shutdown()
        try:
            await watcher
        except asyncio.CancelledError:
            pass
        await controller.drain_tasks(timeout=1)


@pytest.mark.asyncio
async def test_reattached_address_requires_a_fresh_up_observation(monkeypatch):
    class MutableHub:
        def __init__(self, input_addr):
            self.input_addr = input_addr
            self.up = True
            self.polls = 0

        def get_replica_list(self):
            self.polls += 1
            replicas = [_replica(0, self.input_addr)] if self.up else []
            return _snapshot(*replicas)

        def close(self):
            pass

    class Client:
        def __init__(self, input_addr):
            self.client_addresses = {"input_address": input_addr}
            self.shutdown_calls = 0

        def shutdown(self):
            self.shutdown_calls += 1

    input_addr = "tcp://stage-0-replica-9"
    pool = StagePool(0, [])
    hub = MutableHub(input_addr)
    clients = []

    def _factory(_stage_id, _replica_id):
        client = Client(input_addr)
        clients.append(client)
        return client

    controller = _controller(monkeypatch, pool, hub, remote_replica_factory=_factory)
    controller.WATCH_INTERVAL_S = 0.001

    await controller.handle_register(0, 9)
    await controller.drain_tasks(timeout=1)
    watcher = controller.start()

    try:
        await _wait_until(lambda: hub.polls >= 2)
        hub.up = False
        await _wait_until(lambda: clients[0].shutdown_calls == 1)
        assert pool.live_num_replicas == 0

        await controller.handle_register(0, 9)
        await controller.drain_tasks(timeout=1)
        polls_after_reattach = hub.polls
        await _wait_until(lambda: hub.polls >= polls_after_reattach + 3)

        assert len(clients) == 2
        assert clients[1].shutdown_calls == 0
        assert pool.live_num_replicas == 1
    finally:
        controller.shutdown()
        try:
            await watcher
        except asyncio.CancelledError:
            pass
        await controller.drain_tasks(timeout=1)
