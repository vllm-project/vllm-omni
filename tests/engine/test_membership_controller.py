# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace

import pytest

from vllm_omni.distributed.omni_coordinator.messages import ReplicaStatus
from vllm_omni.engine.membership_controller import MembershipController
from vllm_omni.engine.stage_pool import StagePool, StageUnavailableError
from vllm_omni.experimental.ar_diffusion.tick_protocol import ARDiffusionTickRequest
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class FakeHub:
    def __init__(self, snapshots=None):
        self.snapshots = list(snapshots or [])
        self.closed = False

    def get_replica_list(self):
        if self.snapshots:
            return self.snapshots.pop(0)
        return SimpleNamespace(replicas=[])

    def get_replicas_for_stage(self, _stage_id):
        if self.snapshots:
            return self.snapshots[0]
        return SimpleNamespace(replicas=[])

    def close(self):
        self.closed = True


async def _wait_until(predicate, timeout=1):
    async def _poll():
        while not predicate():
            await asyncio.sleep(0)

    await asyncio.wait_for(_poll(), timeout=timeout)


class FakePool:
    def __init__(self, stage_id: int):
        self.stage_id = stage_id
        self.clients: list[object] = []
        self.added: list[tuple[str, object, int | None]] = []
        self.removed: list[str] = []
        self.invalidated: list[str] = []
        self.released_replicas: list[int] = []
        self.hub = None
        self.lb = None
        self.replica_ids: dict[str, int] = {}
        self.clients_by_addr: dict[str, object] = {}

    def attach_hub(self, hub):
        self.hub = hub

    def attach_load_balancer(self, lb):
        self.lb = lb

    def add_client(self, input_addr, client, *, replica_id=None):
        self.added.append((input_addr, client, replica_id))
        self.clients.append(client)
        resolved_replica_id = len(self.clients) - 1 if replica_id is None else replica_id
        self.replica_ids[input_addr] = resolved_replica_id
        self.clients_by_addr[input_addr] = client
        return resolved_replica_id

    def invalidate_addr(self, input_addr):
        self.invalidated.append(input_addr)
        return ["req-1", "req-2"]

    def release_replica_bindings(self, replica_id):
        self.released_replicas.append(replica_id)
        return []

    def remove_client(self, input_addr):
        self.removed.append(input_addr)
        client = self.clients_by_addr.pop(input_addr, None)
        if client is not None and hasattr(client, "shutdown"):
            return client
        if input_addr not in self.replica_ids:
            return None
        return SimpleNamespace(shutdown=lambda: self.removed.append("shutdown"))

    def get_client_by_addr(self, input_addr):
        if input_addr not in self.replica_ids:
            return None
        return self.clients_by_addr.setdefault(
            input_addr,
            SimpleNamespace(shutdown=lambda: self.removed.append("shutdown")),
        )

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
async def test_unregister_invalidates_sessions_before_slot_reuse(monkeypatch):
    class Client:
        stage_type = "diffusion"

        def __init__(self, input_addr: str) -> None:
            self.client_addresses = {"input_address": input_addr}
            self.submissions: list[tuple[str, int, bool]] = []
            self.shutdown_calls = 0

        async def add_request_async(self, req_id, _request, params, **_kwargs):
            tick = ARDiffusionTickRequest.from_extra_args(params.extra_args)
            self.submissions.append((req_id, tick.chunk_index, tick.reset))

        def shutdown(self) -> None:
            self.shutdown_calls += 1

    old = Client("tcp://old")
    replacement = Client("tcp://new")
    pool = StagePool(0, [old])
    current = [_replica(0, "tcp://old")]
    hub = FakeHub(snapshots=[SimpleNamespace(replicas=current)])
    controller = _controller(monkeypatch, pool, hub, remote_replica_factory=lambda *_args: replacement)
    pool._lb = SimpleNamespace(select=lambda *_args, **_kwargs: 0)
    callback_bindings = []

    async def on_removed(stage_id: int, replica_id: int) -> None:
        assert (stage_id, replica_id) == (0, 0)
        callback_bindings.append(dict(pool._session_bindings))

    async def cleanup(_request_ids) -> None:
        return None

    controller.install_membership_handlers(
        output_queue=asyncio.Queue(),
        cleanup_callback=cleanup,
        replica_removed_callback=on_removed,
    )

    async def submit(req_id: str, chunk_index: int, reset: bool = False) -> int:
        tick = ARDiffusionTickRequest(
            session_id="synthetic-session",
            request_id=req_id,
            chunk_index=chunk_index,
            reset=reset,
        )
        params = OmniDiffusionSamplingParams(extra_args=tick.to_extra_args())
        state = SimpleNamespace(sampling_params_list=[params], trace=None)
        return await pool.submit_initial(req_id, state, SimpleNamespace())

    assert await submit("initial", 0) == 0
    assert old.submissions == [("initial", 0, False)]
    pool.release_binding("initial")

    current.clear()
    await controller.handle_unregister(0, "tcp://old")
    assert callback_bindings == [{"synthetic-session": 0}]
    assert old.shutdown_calls == 1

    await controller.handle_register(0, 0)
    await controller.drain_tasks(timeout=1)
    current.append(_replica(0, "tcp://new"))

    with pytest.raises(StageUnavailableError, match="cannot be served from its history"):
        await submit("next", 1)
    assert replacement.submissions == []

    assert await submit("reset", 0, reset=True) == 0
    assert replacement.submissions == [("reset", 0, True)]
    assert pool.is_session_stale("synthetic-session") is True


@pytest.mark.asyncio
async def test_unregister_serializes_cleanup_with_replacement_registration(monkeypatch):
    class Client:
        stage_type = "diffusion"

        def __init__(self, input_addr: str) -> None:
            self.client_addresses = {"input_address": input_addr}
            self.submissions: list[tuple[str, int, bool]] = []
            self.shutdown_calls = 0

        async def add_request_async(self, req_id, _request, params, **_kwargs):
            tick = ARDiffusionTickRequest.from_extra_args(params.extra_args)
            self.submissions.append((req_id, tick.chunk_index, tick.reset))

        def shutdown(self) -> None:
            self.shutdown_calls += 1

    old = Client("tcp://old")
    replacement = Client("tcp://new")
    pool = StagePool(0, [old])
    current = [_replica(0, "tcp://old")]
    hub = FakeHub()
    hub.get_replicas_for_stage = lambda _stage_id: SimpleNamespace(replicas=current)  # type: ignore[method-assign]
    factory_calls = []

    def factory(stage_id: int, replica_id: int):
        factory_calls.append((stage_id, replica_id))
        return replacement

    controller = _controller(monkeypatch, pool, hub, remote_replica_factory=factory)
    pool._lb = SimpleNamespace(select=lambda *_args, **_kwargs: 0)
    callback_started = asyncio.Event()
    finish_callback = asyncio.Event()
    cleanup_calls = []

    async def on_removed(stage_id: int, replica_id: int) -> None:
        assert (stage_id, replica_id) == (0, 0)
        assert pool._session_bindings == {"old-session": 0}
        callback_started.set()
        await finish_callback.wait()

    async def cleanup(request_ids: list[str]) -> None:
        cleanup_calls.append(list(request_ids))

    controller.install_membership_handlers(
        output_queue=asyncio.Queue(),
        cleanup_callback=cleanup,
        replica_removed_callback=on_removed,
    )

    async def submit(req_id: str, session_id: str) -> int:
        tick = ARDiffusionTickRequest(session_id=session_id, request_id=req_id, chunk_index=0)
        params = OmniDiffusionSamplingParams(extra_args=tick.to_extra_args())
        state = SimpleNamespace(sampling_params_list=[params], trace=None)
        return await pool.submit_initial(req_id, state, SimpleNamespace())

    assert await submit("initial", "old-session") == 0
    current.clear()
    unregister = asyncio.create_task(controller.handle_unregister(0, "tcp://old"))
    await asyncio.wait_for(callback_started.wait(), timeout=1)

    await controller.handle_register(0, 0)
    await _wait_until(lambda: bool(factory_calls))
    for _ in range(10):
        await asyncio.sleep(0)
    early_installed = pool.get_client_by_addr("tcp://new") is replacement
    early_submit = None
    if early_installed:
        current[:] = [_replica(0, "tcp://new")]
        early_submit = asyncio.create_task(submit("replacement-initial", "replacement-session"))
        for _ in range(10):
            await asyncio.sleep(0)

    finish_callback.set()
    await unregister
    await controller.drain_tasks(timeout=1)
    if early_submit is not None:
        await early_submit
    else:
        current[:] = [_replica(0, "tcp://new")]
        assert await submit("replacement-initial", "replacement-session") == 0

    assert not early_installed
    assert cleanup_calls == [["initial"]]
    assert pool.is_session_stale("old-session") is True
    assert pool.is_session_stale("replacement-session") is False
    assert replacement.submissions == [("replacement-initial", 0, False)]
    assert old.shutdown_calls == 1
    assert replacement.shutdown_calls == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("dynamic_old", [False, True], ids=["static-old", "dynamic-old"])
@pytest.mark.parametrize("reuse_address", [False, True], ids=["new-address", "same-address"])
async def test_register_detaches_slot_owner_before_delayed_watcher_unregister(monkeypatch, reuse_address, dynamic_old):
    class Client:
        stage_type = "diffusion"

        def __init__(self, input_addr: str) -> None:
            self.client_addresses = {"input_address": input_addr}
            self.submissions: list[tuple[str, int, bool]] = []
            self.shutdown_calls = 0

        async def add_request_async(self, req_id, _request, params, **_kwargs):
            tick = ARDiffusionTickRequest.from_extra_args(params.extra_args)
            self.submissions.append((req_id, tick.chunk_index, tick.reset))

        def shutdown(self) -> None:
            self.shutdown_calls += 1

    old_address = "tcp://shared" if reuse_address else "tcp://old"
    replacement_address = old_address if reuse_address else "tcp://new"
    old = Client(old_address)
    replacement = Client(replacement_address)
    duplicate_replacement = Client(replacement_address)
    clients = iter([old, replacement, duplicate_replacement] if dynamic_old else [replacement])
    factory_calls = []

    def factory(_stage_id: int, _replica_id: int):
        client = next(clients)
        factory_calls.append(client)
        return client

    pool = StagePool(0, [] if dynamic_old else [old])
    current = [_replica(0, old_address)]
    hub = FakeHub(snapshots=[_snapshot(*current), _snapshot()])
    hub.get_replicas_for_stage = lambda _stage_id: SimpleNamespace(replicas=current)  # type: ignore[method-assign]
    controller = _controller(monkeypatch, pool, hub, remote_replica_factory=factory)
    pool._lb = SimpleNamespace(select=lambda *_args, **_kwargs: 0)
    cleanup_calls = []
    removal_calls = []
    callback_started = asyncio.Event()
    finish_callback = asyncio.Event()

    async def on_removed(stage_id: int, replica_id: int) -> None:
        assert (stage_id, replica_id) == (0, 0)
        removal_calls.append((stage_id, replica_id))
        if len(removal_calls) == 1:
            assert pool._session_bindings == {"old-session": 0}
        if dynamic_old and len(removal_calls) == 1:
            callback_started.set()
            await finish_callback.wait()

    async def cleanup(request_ids: list[str]) -> None:
        cleanup_calls.append(list(request_ids))

    controller.install_membership_handlers(
        output_queue=asyncio.Queue(),
        cleanup_callback=cleanup,
        replica_removed_callback=on_removed,
    )

    async def submit(req_id: str, chunk_index: int, reset: bool = False) -> int:
        tick = ARDiffusionTickRequest(
            session_id="old-session",
            request_id=req_id,
            chunk_index=chunk_index,
            reset=reset,
        )
        params = OmniDiffusionSamplingParams(extra_args=tick.to_extra_args())
        state = SimpleNamespace(sampling_params_list=[params], trace=None)
        return await pool.submit_initial(req_id, state, SimpleNamespace())

    if dynamic_old:
        await controller.handle_register(0, 0)
        await controller.drain_tasks(timeout=1)
        assert controller._attached_remote_replicas == {(0, 0)}
    assert await submit("initial", 0) == 0
    delayed_unregisters = []
    original_spawn = controller._spawn_task

    def delay_unregister(coro, *, label):
        if label == "unregister-s0":
            delayed_unregisters.append(coro)
            raise asyncio.CancelledError
        original_spawn(coro, label=label)

    monkeypatch.setattr(controller, "_spawn_task", delay_unregister)
    with pytest.raises(asyncio.CancelledError):
        await controller._watch_replica_list()
    assert len(delayed_unregisters) == 1

    try:
        await controller.handle_register(0, 0)
        if dynamic_old:
            await asyncio.wait_for(callback_started.wait(), timeout=1)
            await controller.handle_register(0, 0)
            for _ in range(10):
                await asyncio.sleep(0)
            assert factory_calls == [old, replacement]
            finish_callback.set()
        await controller.drain_tasks(timeout=1)
        assert pool.clients[0] is replacement
        assert factory_calls == ([old, replacement] if dynamic_old else [replacement])
        assert len(removal_calls) == 1
    finally:
        finish_callback.set()
        await controller.drain_tasks(timeout=1)
        current[:] = [_replica(0, replacement_address)]
        await delayed_unregisters[0]

    with pytest.raises(StageUnavailableError, match="cannot be served from its history"):
        await submit("continuation", 1)
    assert replacement.submissions == []
    assert await submit("reset", 0, reset=True) == 0
    assert replacement.submissions == [("reset", 0, True)]
    assert old.shutdown_calls == 1
    assert replacement.shutdown_calls == 0
    assert duplicate_replacement.shutdown_calls == 0
    assert pool.clients[0] is replacement
    assert pool.is_session_stale("old-session") is True
    assert cleanup_calls == [["initial"]]
    assert controller._replica_lifecycle_locks == {}

    pool.release_binding("reset")
    await controller.handle_unregister(0, replacement_address)
    assert replacement.shutdown_calls == 1
    assert pool.clients[0] is None
    assert cleanup_calls == [["initial"]]
    assert controller._replica_lifecycle_locks == {}


@pytest.mark.asyncio
async def test_replica_lifecycle_locks_are_reclaimed(monkeypatch):
    pool = StagePool(0, [])

    def factory(stage_id: int, replica_id: int):
        return SimpleNamespace(
            client_addresses={"input_address": f"tcp://stage-{stage_id}-replica-{replica_id}"},
            shutdown=lambda: None,
        )

    controller = _controller(monkeypatch, pool, FakeHub(), remote_replica_factory=factory)
    for replica_id in range(8):
        await controller.handle_register(0, replica_id)
        await controller.drain_tasks(timeout=1)
        await controller.handle_unregister(0, f"tcp://stage-0-replica-{replica_id}")
        assert controller._replica_lifecycle_locks == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [RuntimeError("injected"), asyncio.CancelledError()], ids=["error", "cancelled"])
async def test_replacement_detach_failure_is_fail_closed_and_retryable(monkeypatch, failure):
    class Client:
        def __init__(self, input_addr: str) -> None:
            self.client_addresses = {"input_address": input_addr}
            self.shutdown_calls = 0

        def shutdown(self) -> None:
            self.shutdown_calls += 1

    old = Client("tcp://old")
    rejected = Client("tcp://new")
    replacement = Client("tcp://new")
    clients = iter([rejected, replacement])
    pool = StagePool(0, [old])
    pool.bind_session_replica("old-session", 0)
    pool.bind_request_to_replica("old-request", 0)
    controller = _controller(monkeypatch, pool, FakeHub(), remote_replica_factory=lambda *_args: next(clients))
    output_queue: asyncio.Queue = asyncio.Queue()
    cleanup_calls = []
    lock_free_during_cleanup = []

    async def fail_removed(_stage_id: int, _replica_id: int) -> None:
        raise failure

    async def cleanup(request_ids: list[str]) -> None:
        cleanup_calls.append(list(request_ids))
        lock_free_during_cleanup.append(controller._replica_lifecycle_locks == {})

    controller.install_membership_handlers(
        output_queue=output_queue,
        cleanup_callback=cleanup,
        replica_removed_callback=fail_removed,
    )
    await controller.handle_register(0, 0)
    await controller.drain_tasks(timeout=1)

    assert old.shutdown_calls == 1
    assert rejected.shutdown_calls == 1
    assert pool.clients[0] is None
    assert pool.is_session_stale("old-session") is True
    assert cleanup_calls == [["old-request"]]
    assert lock_free_during_cleanup == [True]
    errors = []
    while not output_queue.empty():
        errors.append(output_queue.get_nowait())
    assert [(error.request_id, error.stage_id, error.error) for error in errors] == [
        ("old-request", 0, "stage replica disappeared")
    ]
    assert controller._replica_lifecycle_locks == {}
    with pytest.raises(StageUnavailableError, match="lost its replica"):
        pool.session_replica_id("old-session", allow_cold=False)

    controller._replica_removed_callback = None
    await controller.handle_register(0, 0)
    await controller.drain_tasks(timeout=1)

    assert replacement.shutdown_calls == 0
    assert pool.clients[0] is replacement
    assert pool.is_session_stale("old-session") is True
    assert controller._replica_lifecycle_locks == {}
    with pytest.raises(StageUnavailableError, match="lost its replica"):
        pool.session_replica_id("old-session", allow_cold=False)


@pytest.mark.asyncio
@pytest.mark.parametrize("reuse_address", [False, True], ids=["new-address", "same-address"])
async def test_replace_cleanup_releases_slot_without_phantom_attachment(monkeypatch, reuse_address):
    class Client:
        stage_type = "diffusion"

        def __init__(self, input_addr: str) -> None:
            self.client_addresses = {"input_address": input_addr}
            self.shutdown_calls = 0

        def shutdown(self) -> None:
            self.shutdown_calls += 1

    old_address = "tcp://shared" if reuse_address else "tcp://old"
    replacement_address = old_address if reuse_address else "tcp://new"
    again_address = old_address if reuse_address else "tcp://again"
    old = Client(old_address)
    replacement = Client(replacement_address)
    replacement_again = Client(again_address)
    clients = iter([replacement, replacement_again])
    pool = StagePool(0, [old])
    pool.bind_request_to_replica("old-request", 0)
    controller = _controller(monkeypatch, pool, FakeHub(), remote_replica_factory=lambda *_args: next(clients))
    cleanup_started = asyncio.Event()
    release_cleanup = asyncio.Event()
    cleanup_calls = []
    added = []

    async def cleanup(request_ids: list[str]) -> None:
        cleanup_calls.append(list(request_ids))
        cleanup_started.set()
        await release_cleanup.wait()

    async def on_added(stage_id: int, replica_id: int, client: object) -> None:
        added.append((stage_id, replica_id, client))

    controller.install_membership_handlers(
        output_queue=asyncio.Queue(),
        cleanup_callback=cleanup,
        replica_added_callback=on_added,
    )

    await controller.handle_register(0, 0)
    await asyncio.wait_for(cleanup_started.wait(), timeout=1)
    assert pool.clients[0] is replacement
    assert controller._attached_remote_replicas == {(0, 0)}
    assert controller._remote_replica_keys_by_input_addr == {replacement_address: (0, 0)}

    await controller.handle_unregister(0, replacement_address)
    assert replacement.shutdown_calls == 1
    assert pool.clients[0] is None
    assert controller._attached_remote_replicas == set()
    assert controller._remote_replica_keys_by_input_addr == {}

    await controller.handle_register(0, 0)
    await _wait_until(lambda: pool.clients[0] is replacement_again)
    assert controller._attached_remote_replicas == {(0, 0)}
    assert controller._remote_replica_keys_by_input_addr == {again_address: (0, 0)}

    release_cleanup.set()
    await controller.drain_tasks(timeout=1)
    assert cleanup_calls == [["old-request"]]
    assert added == [(0, 0, replacement_again)]
    assert pool.clients[0] is replacement_again
    assert replacement_again.shutdown_calls == 0
    assert controller._replica_lifecycle_locks == {}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure", [RuntimeError("request cleanup failed"), asyncio.CancelledError()], ids=["error", "cancelled"]
)
async def test_cleanup_failure_does_not_skip_current_replica_added_callback(monkeypatch, failure):
    class Client:
        def __init__(self, input_addr: str) -> None:
            self.client_addresses = {"input_address": input_addr}
            self.shutdown_calls = 0

        def shutdown(self) -> None:
            self.shutdown_calls += 1

    old = Client("tcp://old")
    replacement = Client("tcp://new")
    pool = StagePool(0, [old])
    pool.bind_request_to_replica("old-request", 0)
    controller = _controller(monkeypatch, pool, FakeHub(), remote_replica_factory=lambda *_args: replacement)
    output_queue: asyncio.Queue = asyncio.Queue()
    cleanup_calls = []
    added = []

    async def fail_cleanup(request_ids: list[str]) -> None:
        cleanup_calls.append(list(request_ids))
        raise failure

    async def on_added(stage_id: int, replica_id: int, client: object) -> None:
        added.append((stage_id, replica_id, client))

    controller.install_membership_handlers(
        output_queue=output_queue,
        cleanup_callback=fail_cleanup,
        replica_added_callback=on_added,
    )

    with pytest.raises(type(failure)) as error_info:
        await controller._do_register(0, 0)
    assert error_info.value is failure
    await controller.drain_tasks(timeout=1)

    assert cleanup_calls == [["old-request"]]
    assert added == [(0, 0, replacement)]
    assert pool.clients[0] is replacement
    assert controller._attached_remote_replicas == {(0, 0)}
    assert controller._remote_replica_keys_by_input_addr == {"tcp://new": (0, 0)}
    assert old.shutdown_calls == 1
    assert replacement.shutdown_calls == 0
    errors = []
    while not output_queue.empty():
        errors.append(output_queue.get_nowait())
    assert [(error.request_id, error.stage_id, error.error) for error in errors] == [
        ("old-request", 0, "stage replica disappeared")
    ]


@pytest.mark.asyncio
async def test_failed_removal_cleanup_still_emits_terminal_error(monkeypatch):
    class Client:
        def __init__(self, input_addr: str) -> None:
            self.client_addresses = {"input_address": input_addr}
            self.shutdown_calls = 0

        def shutdown(self) -> None:
            self.shutdown_calls += 1

    old = Client("tcp://old")
    pool = StagePool(0, [old])
    pool.bind_session_replica("old-session", 0)
    pool.bind_request_to_replica("old-request", 0)
    controller = _controller(monkeypatch, pool, FakeHub())
    output_queue: asyncio.Queue = asyncio.Queue()
    cleanup_calls = []

    async def fail_removed(_stage_id: int, _replica_id: int) -> None:
        raise RuntimeError("owner removal failed")

    async def fail_cleanup(request_ids: list[str]) -> None:
        cleanup_calls.append(list(request_ids))
        raise RuntimeError("request cleanup failed")

    controller.install_membership_handlers(
        output_queue=output_queue,
        cleanup_callback=fail_cleanup,
        replica_removed_callback=fail_removed,
    )

    with pytest.raises(RuntimeError, match="owner removal failed") as error_info:
        await controller.handle_unregister(0, "tcp://old")

    assert isinstance(error_info.value.__cause__, RuntimeError)
    assert str(error_info.value.__cause__) == "request cleanup failed"
    assert cleanup_calls == [["old-request"]]
    errors = []
    while not output_queue.empty():
        errors.append(output_queue.get_nowait())
    assert [(error.request_id, error.stage_id, error.error) for error in errors] == [
        ("old-request", 0, "stage replica disappeared")
    ]
    assert old.shutdown_calls == 1
    assert pool.clients[0] is None


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [RuntimeError("injected"), asyncio.CancelledError()], ids=["error", "cancelled"])
async def test_unregister_preserves_removal_failure_after_cleaning_requests(monkeypatch, failure):
    class Client:
        def __init__(self, input_addr: str) -> None:
            self.client_addresses = {"input_address": input_addr}
            self.shutdown_calls = 0

        def shutdown(self) -> None:
            self.shutdown_calls += 1

    old = Client("tcp://old")
    pool = StagePool(0, [old])
    pool.bind_session_replica("old-session", 0)
    pool.bind_request_to_replica("old-request", 0)
    controller = _controller(monkeypatch, pool, FakeHub())
    output_queue: asyncio.Queue = asyncio.Queue()
    cleanup_calls = []
    lock_free_during_cleanup = []

    async def fail_removed(_stage_id: int, _replica_id: int) -> None:
        raise failure

    async def cleanup(request_ids: list[str]) -> None:
        cleanup_calls.append(list(request_ids))
        lock_free_during_cleanup.append(controller._replica_lifecycle_locks == {})

    controller.install_membership_handlers(
        output_queue=output_queue,
        cleanup_callback=cleanup,
        replica_removed_callback=fail_removed,
    )

    with pytest.raises(type(failure)):
        await controller.handle_unregister(0, "tcp://old")

    assert old.shutdown_calls == 1
    assert pool.clients[0] is None
    assert pool.is_session_stale("old-session") is True
    assert cleanup_calls == [["old-request"]]
    assert lock_free_during_cleanup == [True]
    errors = []
    while not output_queue.empty():
        errors.append(output_queue.get_nowait())
    assert [(error.request_id, error.stage_id, error.error) for error in errors] == [
        ("old-request", 0, "stage replica disappeared")
    ]
    assert controller._replica_lifecycle_locks == {}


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
