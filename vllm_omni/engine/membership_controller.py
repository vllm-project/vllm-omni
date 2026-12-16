# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""MembershipController: distributed replica lifecycle management.

Extracted from Orchestrator to keep request-flow code free of distributed
concerns. Owns the OmniCoordClientForHub, watches for replica
disappearances, and handles register/unregister by building head-side
clients via an injected factory and mutating StagePool membership.
"""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine
from contextlib import asynccontextmanager
from typing import Any

from vllm.logger import init_logger

from vllm_omni.distributed.omni_coordinator import (
    LoadBalancer,
)
from vllm_omni.distributed.omni_coordinator.messages import ReplicaStatus
from vllm_omni.distributed.omni_coordinator.omni_coord_client_for_hub import OmniCoordClientForHub
from vllm_omni.engine.messages import ErrorMessage, OutputQueueWriter
from vllm_omni.engine.stage_client import StagePoolClient
from vllm_omni.engine.stage_pool import StagePool

logger = init_logger(__name__)

RemoteReplicaFactory = Callable[[int, int], Any]


class MembershipController:
    """Manages dynamic replica attach/detach for distributed mode.

    Constructed by DistStageRuntime and passed to Orchestrator.
    The Orchestrator delegates register/unregister messages here.
    """

    WATCH_INTERVAL_S: float = 0.5

    def __init__(
        self,
        stage_pools: list[StagePool],
        coordinator_pub_address: str,
        load_balancer_factory: Callable[[], LoadBalancer],
        remote_replica_factory: RemoteReplicaFactory,
    ) -> None:
        self._stage_pools = stage_pools
        self._remote_replica_factory = remote_replica_factory
        self._membership_tasks: set[asyncio.Task[None]] = set()
        self._attaching_remote_replicas: set[tuple[int, int]] = set()
        self._attached_remote_replicas: set[tuple[int, int]] = set()
        self._retiring_remote_replicas: set[tuple[int, int]] = set()
        self._remote_replica_keys_by_input_addr: dict[str, tuple[int, int]] = {}
        self._watch_generation = 0
        self._attach_start_generation: dict[tuple[int, int], int] = {}
        self._attach_tokens: dict[tuple[int, int], object] = {}
        self._replica_lifecycle_locks: dict[tuple[int, int | None], asyncio.Lock] = {}
        self._replica_lifecycle_lock_users: dict[tuple[int, int | None], int] = {}
        self._up_generation_by_input_addr: dict[tuple[int, str], int] = {}
        self._observed_up_attached_addrs: set[tuple[int, str]] = set()
        self._shutdown_event = asyncio.Event()
        self._watcher_task: asyncio.Task[None] | None = None
        self._output_queue: OutputQueueWriter | None = None
        self._cleanup_callback: Callable[[list[str]], Awaitable[None]] | None = None
        self._replica_removed_callback: Callable[[int, int], Awaitable[None] | None] | None = None
        self._replica_added_callback: Callable[[int, int, StagePoolClient], Coroutine[Any, Any, None]] | None = None

        self._hub: OmniCoordClientForHub | None = OmniCoordClientForHub(coordinator_pub_address)
        factory = load_balancer_factory
        for pool in self._stage_pools:
            pool.attach_hub(self._hub)
            pool.attach_load_balancer(factory())

    def start(self) -> asyncio.Task[None]:
        """Start the replica watcher as a background task. Returns the task."""
        self._watcher_task = asyncio.create_task(self._watch_replica_list(), name="membership-watcher")
        return self._watcher_task

    async def handle_register(self, stage_id: int, replica_id: int) -> None:
        """Handle a register_remote_replica message (fire-and-forget)."""
        if self._shutdown_event.is_set():
            logger.info(
                "[MembershipController] ignoring register during shutdown stage=%d replica=%d",
                stage_id,
                replica_id,
            )
            return

        key = (stage_id, replica_id)
        if key in self._attached_remote_replicas and key not in self._retiring_remote_replicas:
            logger.info(
                "[MembershipController] ignoring register for attached replica stage=%d replica=%d",
                stage_id,
                replica_id,
            )
            return
        if key in self._attaching_remote_replicas:
            logger.info(
                "[MembershipController] ignoring register while attach is in flight stage=%d replica=%d",
                stage_id,
                replica_id,
            )
            return

        token = object()
        self._attaching_remote_replicas.add(key)
        self._attach_tokens[key] = token
        self._attach_start_generation[key] = self._watch_generation
        self._spawn_task(
            self._register_once(stage_id, replica_id, token),
            label=f"register-s{stage_id}-r{replica_id}",
        )

    async def handle_unregister(
        self,
        stage_id: int,
        input_addr: str,
        output_queue: OutputQueueWriter | None = None,
        cleanup_callback: Callable[[list[str]], Awaitable[None]] | None = None,
        observed: tuple[int | None, Any] | None = None,
    ) -> None:
        """Handle an unregister_remote_replica message."""
        pool = self._pool_for_stage_id(stage_id)
        if pool is None:
            return
        effective_output_queue = output_queue if output_queue is not None else self._output_queue
        effective_cleanup_callback = cleanup_callback if cleanup_callback is not None else self._cleanup_callback
        replica_id, client = observed or (
            pool.get_replica_id_by_addr(input_addr),
            pool.get_client_by_addr(input_addr),
        )
        async with self._replica_lifecycle(stage_id, replica_id):
            if (
                pool.get_replica_id_by_addr(input_addr) != replica_id
                or pool.get_client_by_addr(input_addr) is not client
            ):
                return
            affected, detach_error = await self._detach_replica_locked(stage_id, pool, input_addr, replica_id, client)
        await self._complete_detachment_preserving_failure(
            stage_id,
            affected,
            effective_output_queue,
            effective_cleanup_callback,
            detach_error,
        )

    @asynccontextmanager
    async def _replica_lifecycle(self, stage_id: int, replica_id: int | None) -> AsyncIterator[None]:
        key = (stage_id, replica_id)
        lock = self._replica_lifecycle_locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._replica_lifecycle_locks[key] = lock
        self._replica_lifecycle_lock_users[key] = self._replica_lifecycle_lock_users.get(key, 0) + 1
        try:
            async with lock:
                yield
        finally:
            users = self._replica_lifecycle_lock_users[key] - 1
            if users == 0:
                self._replica_lifecycle_lock_users.pop(key, None)
                if self._replica_lifecycle_locks.get(key) is lock:
                    self._replica_lifecycle_locks.pop(key, None)
            else:
                self._replica_lifecycle_lock_users[key] = users

    async def _detach_replica_locked(
        self,
        stage_id: int,
        pool: StagePool,
        input_addr: str,
        replica_id: int | None,
        client: Any,
    ) -> tuple[list[str], BaseException | None]:
        affected = pool.invalidate_addr(input_addr)
        self._detach_replica(stage_id, input_addr)
        detach_error: BaseException | None = None
        try:
            if client is not None and replica_id is not None and self._replica_removed_callback is not None:
                # Ordering matters: a session owner closes the sessions pinned to this
                # replica before the generic per-request cleanup runs, so the client
                # observes a typed session close rather than an anonymous abort.
                removed = self._replica_removed_callback(stage_id, replica_id)
                if inspect.isawaitable(removed):
                    await removed
        except (Exception, asyncio.CancelledError) as error:
            detach_error = error
        finally:
            if replica_id is not None:
                affected = list(dict.fromkeys([*affected, *pool.release_replica_bindings(replica_id)]))
        return affected, detach_error

    async def _complete_detachment(
        self,
        stage_id: int,
        affected: list[str],
        output_queue: OutputQueueWriter | None,
        cleanup_callback: Callable[[list[str]], Awaitable[None]] | None,
    ) -> None:
        first_error: BaseException | None = None
        if affected and cleanup_callback is not None:
            try:
                await cleanup_callback(affected)
            except (Exception, asyncio.CancelledError) as error:
                first_error = error
        if affected and output_queue is not None:
            for req_id in affected:
                try:
                    await output_queue.put(
                        ErrorMessage(error="stage replica disappeared", request_id=req_id, stage_id=stage_id)
                    )
                except (Exception, asyncio.CancelledError) as error:
                    if first_error is None:
                        first_error = error
        if first_error is not None:
            raise first_error

    async def _complete_detachment_preserving_failure(
        self,
        stage_id: int,
        affected: list[str],
        output_queue: OutputQueueWriter | None,
        cleanup_callback: Callable[[list[str]], Awaitable[None]] | None,
        detach_error: BaseException | None,
    ) -> None:
        completion_error: BaseException | None = None
        try:
            await self._complete_detachment(stage_id, affected, output_queue, cleanup_callback)
        except (Exception, asyncio.CancelledError) as error:
            completion_error = error
        if detach_error is not None:
            if completion_error is not None:
                raise detach_error from completion_error
            raise detach_error
        if completion_error is not None:
            raise completion_error

    def shutdown(self) -> None:
        """Signal stop and close the hub."""
        self._shutdown_event.set()
        if self._hub is not None:
            self._hub.close()
            self._hub = None
        if self._watcher_task is not None and not self._watcher_task.done():
            self._watcher_task.cancel()

    async def drain_tasks(self, timeout: float = 10.0) -> None:
        """Wait for in-flight membership tasks to complete."""
        if self._membership_tasks:
            await asyncio.wait(self._membership_tasks, timeout=timeout)

    # ---- Internal ----

    def _spawn_task(self, coro: Coroutine[Any, Any, None], *, label: str) -> None:
        task = asyncio.create_task(coro, name=f"membership-{label}")
        self._membership_tasks.add(task)

        def _on_done(t: asyncio.Task[None]) -> None:
            self._membership_tasks.discard(t)
            if t.cancelled():
                return
            exc = t.exception()
            if exc is not None:
                logger.error("[MembershipController] %s task crashed", label, exc_info=exc)

        task.add_done_callback(_on_done)

    async def _watch_replica_list(self) -> None:
        """Convert hub replica disappearances into unregister actions."""
        last_up: set[tuple[int, str]] = set()
        while not self._shutdown_event.is_set():
            try:
                hub = self._hub
                if hub is None:
                    return
                snap = hub.get_replica_list()
                self._watch_generation += 1
                current = {(rep.stage_id, rep.input_addr) for rep in snap.replicas if rep.status == ReplicaStatus.UP}
                attached = {
                    (stage_id, input_addr)
                    for input_addr, (stage_id, _replica_id) in self._remote_replica_keys_by_input_addr.items()
                }
                self._observed_up_attached_addrs.update(attached & current)
                attaching_stages = {stage_id for stage_id, _replica_id in self._attaching_remote_replicas}
                for addr_key in current:
                    if addr_key[0] in attaching_stages:
                        self._up_generation_by_input_addr[addr_key] = self._watch_generation

                # Preserve watcher cleanup for untracked/static clients. A
                # controller-attached client is eligible only after this
                # attachment has been observed UP at least once.
                untracked_disappeared = (last_up - current) - attached
                confirmed_attached_disappeared = self._observed_up_attached_addrs - current
                for stage_id, addr in untracked_disappeared | confirmed_attached_disappeared:
                    pool = self._pool_for_stage_id(stage_id)
                    observed = None
                    if pool is not None:
                        observed = (pool.get_replica_id_by_addr(addr), pool.get_client_by_addr(addr))
                    retiring_key = self._remote_replica_keys_by_input_addr.get(addr)
                    if observed is not None and retiring_key is not None and retiring_key == (stage_id, observed[0]):
                        self._retiring_remote_replicas.add(retiring_key)
                    self._spawn_task(
                        self.handle_unregister(stage_id, addr, observed=observed),
                        label=f"unregister-s{stage_id}",
                    )
                last_up = current
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("[MembershipController] _watch_replica_list iteration failed")

            try:
                await asyncio.sleep(self.WATCH_INTERVAL_S)
            except asyncio.CancelledError:
                raise

    async def _register_once(self, stage_id: int, replica_id: int, token: object) -> None:
        key = (stage_id, replica_id)
        attach_start_generation = self._attach_start_generation[key]
        try:
            await self._do_register(stage_id, replica_id, attach_start_generation)
        finally:
            if self._attach_tokens.get(key) is token:
                self._attaching_remote_replicas.discard(key)
                self._attach_tokens.pop(key, None)
                self._attach_start_generation.pop(key, None)
                if not any(attaching_stage_id == stage_id for attaching_stage_id, _ in self._attaching_remote_replicas):
                    self._up_generation_by_input_addr = {
                        addr_key: generation
                        for addr_key, generation in self._up_generation_by_input_addr.items()
                        if addr_key[0] != stage_id
                    }

    def _mark_replica_attached(
        self,
        stage_id: int,
        replica_id: int,
        input_addr: str,
        attach_start_generation: int,
    ) -> None:
        key = (stage_id, replica_id)
        self._retiring_remote_replicas.discard(key)
        self._attached_remote_replicas.add(key)
        self._remote_replica_keys_by_input_addr[input_addr] = key
        addr_key = (stage_id, input_addr)
        if self._up_generation_by_input_addr.get(addr_key, -1) > attach_start_generation:
            self._observed_up_attached_addrs.add(addr_key)

    def _is_current_attachment(
        self,
        stage_id: int,
        replica_id: int,
        input_addr: str,
        client: Any,
    ) -> bool:
        key = (stage_id, replica_id)
        pool = self._pool_for_stage_id(stage_id)
        return (
            not self._shutdown_event.is_set()
            and key in self._attached_remote_replicas
            and self._remote_replica_keys_by_input_addr.get(input_addr) == key
            and pool is not None
            and 0 <= replica_id < len(pool.clients)
            and pool.clients[replica_id] is client
        )

    async def _do_register(
        self,
        stage_id: int,
        replica_id: int,
        attach_start_generation: int | None = None,
    ) -> str | None:
        pool = self._pool_for_stage_id(stage_id)
        if pool is None:
            logger.warning("[MembershipController] register: stage_id %d out of range", stage_id)
            return None
        client = await asyncio.to_thread(self._remote_replica_factory, stage_id, replica_id)
        if self._shutdown_event.is_set():
            try:
                client.shutdown()
            except Exception:
                logger.exception(
                    "[MembershipController] failed to shutdown late replica client stage=%d replica=%d",
                    stage_id,
                    replica_id,
                )
            return None
        if attach_start_generation is None:
            attach_start_generation = self._attach_start_generation.get((stage_id, replica_id), self._watch_generation)
        affected: list[str] = []
        detach_error: BaseException | None = None
        try:
            input_addr = StagePool._client_input_addr(client)
            if input_addr is None:
                raise RuntimeError(
                    f"remote replica factory for stage {stage_id} produced a client without input address"
                )
            async with self._replica_lifecycle(stage_id, replica_id):
                current_client = pool.clients[replica_id] if 0 <= replica_id < len(pool.clients) else None
                if current_client is not None and current_client is not client:
                    current_addr = StagePool._client_input_addr(current_client)
                    if current_addr is None:
                        raise RuntimeError(f"stage {stage_id} replica {replica_id} has a client without input address")
                    affected, detach_error = await self._detach_replica_locked(
                        stage_id,
                        pool,
                        current_addr,
                        replica_id,
                        current_client,
                    )
                if detach_error is None:
                    pool.add_client(input_addr, client, replica_id=replica_id)
                    self._mark_replica_attached(stage_id, replica_id, input_addr, attach_start_generation)
                    self._attaching_remote_replicas.discard((stage_id, replica_id))
            if detach_error is not None:
                await self._complete_detachment_preserving_failure(
                    stage_id,
                    affected,
                    self._output_queue,
                    self._cleanup_callback,
                    detach_error,
                )
        except (Exception, asyncio.CancelledError):
            try:
                client.shutdown()
            except Exception:
                logger.exception(
                    "[MembershipController] failed to shutdown rejected replica client stage=%d replica=%d",
                    stage_id,
                    replica_id,
                )
            raise
        completion_error: BaseException | None = None
        try:
            await self._complete_detachment(stage_id, affected, self._output_queue, self._cleanup_callback)
        except (Exception, asyncio.CancelledError) as error:
            completion_error = error
        logger.info(
            "[MembershipController] attached remote replica stage=%d replica=%d addr=%s",
            stage_id,
            replica_id,
            input_addr,
        )
        if self._replica_added_callback is not None and self._is_current_attachment(
            stage_id, replica_id, input_addr, client
        ):
            self._spawn_task(
                self._replica_added_callback(stage_id, replica_id, client),
                label=f"replica-added-s{stage_id}-r{replica_id}",
            )
        if completion_error is not None:
            raise completion_error
        return input_addr

    def _detach_replica(self, stage_id: int, input_addr: str) -> None:
        key = self._remote_replica_keys_by_input_addr.pop(input_addr, None)
        if key is not None:
            self._retiring_remote_replicas.discard(key)
            self._attached_remote_replicas.discard(key)
            self._observed_up_attached_addrs.discard((stage_id, input_addr))
        pool = self._pool_for_stage_id(stage_id)
        if pool is None:
            return
        client = pool.remove_client(input_addr)
        if client is None:
            return
        try:
            client.shutdown()
        except Exception:
            logger.exception("[MembershipController] failed to shutdown client stage=%d addr=%s", stage_id, input_addr)
        logger.info("[MembershipController] detached replica stage=%d addr=%s", stage_id, input_addr)

    def install_membership_handlers(
        self,
        *,
        output_queue: OutputQueueWriter,
        cleanup_callback: Callable[[list[str]], Awaitable[None]],
        replica_removed_callback: Callable[[int, int], Awaitable[None] | None] | None = None,
        replica_added_callback: Callable[[int, int, StagePoolClient], Coroutine[Any, Any, None]] | None = None,
    ) -> None:
        """Install replica lifecycle callbacks and request cleanup sinks."""
        self._output_queue = output_queue
        self._cleanup_callback = cleanup_callback
        self._replica_removed_callback = replica_removed_callback
        self._replica_added_callback = replica_added_callback

    def _pool_for_stage_id(self, stage_id: int) -> StagePool | None:
        if not (0 <= stage_id < len(self._stage_pools)):
            return None
        return self._stage_pools[stage_id]
