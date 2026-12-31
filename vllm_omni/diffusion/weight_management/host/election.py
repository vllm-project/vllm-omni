# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Atomic Linux sharing elections and transferable nonblocking listeners."""

from __future__ import annotations

import errno
import logging
import os
import queue
import selectors
import socket
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Literal, cast

from ..errors import FinalizeError, LifecycleError
from . import forksafe
from .cohort import CohortAnchor, CohortClaim, confirmed_claims
from .coupling import CohortPlan
from .layout import HostDemand
from .protocol import (
    HandoffReceiver,
    Packet,
    ProtocolError,
    close_fds,
    grant_packets,
    handoff_packets,
    make_packet,
    peer_credentials,
    receive_packet,
    send_packet,
)
from .share import SharePlan as SharePlan
from .share import ShareSet, data_endpoint
from .sysapi import F_GET_SEALS, REQUIRED_SEALS

logger = logging.getLogger(__name__)

ELECTION_TIMEOUT_SECONDS = 30.0


@dataclass(frozen=True)
class ElectionRecord:
    """Picklable fixed election result and exact demand for pure admission."""

    rank: int
    outcome: Literal["none", "writer", "remote", "private"]
    share_fingerprint: str | None
    writer_pid: int | None
    writer_stage_id: int | None
    remote_sealed: bool | None
    remote_bytes_remaining: int | None
    available_bytes: int | None
    demand: HostDemand
    reason: str | None
    component_digest: str = ""
    owner_startup_id: str = ""


@dataclass
class ElectionResources:
    """Sole owner of listener or external connection and received descriptors."""

    listener: WriterListener | None = None
    connection: socket.socket | None = None
    handoff: HandoffReceiver | None = None
    anchor: CohortAnchor | None = None

    def receive_files(self, count: int, *, grant: tuple[int, str] | None = None) -> HandoffReceiver:
        """Own partial batches through failure and reuse any early sealed handoff."""
        assert self.connection is not None
        if self.handoff is None:
            self.handoff = HandoffReceiver(count, grant=grant)
        while not self.handoff.complete:
            self.handoff.receive(self.connection)
        return self.handoff

    def close(self) -> None:
        """Release all locally held resources without a collective."""
        if self.anchor is not None:
            self.anchor.close()
            self.anchor = None
        if self.listener is not None:
            self.listener.close()
            self.listener = None
        if self.connection is not None:
            forksafe.close_resource(self.connection)
            self.connection = None
        if self.handoff is not None:
            self.handoff.close()
            self.handoff = None


class Election:
    """Own resources before allocation and transfer them once on success."""

    def __init__(
        self,
        record: ElectionRecord,
        share_set: ShareSet | None = None,
        resources: ElectionResources | None = None,
        *,
        cohort_plans: tuple[CohortPlan, ...] = (),
        claims: tuple[CohortClaim, ...] = (),
        finish: Callable[[Mapping[str, CohortClaim]], Election] | None = None,
    ) -> None:
        """Retain the immutable admission record and optional resource owner."""
        self._pid = os.getpid()
        self._record = record
        self._cohort_plans = cohort_plans
        self._claims = claims
        self._finish = finish
        self.outcome = record.outcome
        self.share_set = share_set
        self._resources: ElectionResources | None = resources if resources is not None else ElectionResources()

    def cohort_record(self) -> tuple[CohortClaim, ...]:
        """Return only this rank's kernel-authenticated component anchor claims."""
        return self._claims

    def complete(self, records: Sequence[tuple[CohortClaim, ...]]) -> None:
        """Fix perSet ownership after propagating all component claims replica-wide."""
        if self._pid != os.getpid() or self._resources is None:
            raise LifecycleError("cannot complete a closed or transferred election")
        claims = confirmed_claims(self._cohort_plans, records)
        if self._finish is not None:
            completed = self._finish(claims)
            resources = completed.take_resources()
            resources.anchor = self._resources.anchor
            self._resources.anchor = None
            self._resources.close()
            self._resources = resources
            self._record = completed.record()
            self.outcome = self._record.outcome
            self._finish = None

    def record(self) -> ElectionRecord:
        """Return the original demand snapshot without another system read."""
        if self._finish is not None:
            raise LifecycleError("coupled election requires confirmed anchor claims")
        return self._record

    def take_resources(self) -> ElectionResources:
        """Move resource ownership after successful allocation, exactly once."""
        if self._pid != os.getpid() or self._resources is None or self._finish is not None:
            raise LifecycleError("election resources already closed or transferred, or awaiting cohort completion")
        resources = self._resources
        self._resources = None
        return resources

    def close(self) -> None:
        """Abort preallocation ownership locally; transferred ownership is untouched."""
        if self._resources is not None:
            self._resources.close()
            self._resources = None


@dataclass
class _Client:
    """One selector-owned peer and its bounded outgoing queue."""

    socket: socket.socket
    pid: int
    deadline: float
    authenticated: bool = False
    outgoing: deque[Packet] = field(default_factory=deque)
    close_after_send: bool = False
    access: Literal["waiter", "producer"] = "waiter"
    rank: int | None = None
    quiescent: bool = False


class WriterListener:
    """Serve authenticated waiters without blocking seal or other clients."""

    def __init__(
        self,
        bound_socket: socket.socket,
        *,
        share_set: ShareSet,
        deployment_id: str,
        expected_digest: str,
        rank: int,
        stage_id: int,
        total_bytes: int,
        file_count: int,
        member_pids: Mapping[int, int],
        component_digest: str = "",
        owner_startup_id: str = "",
    ) -> None:
        """Take the bound socket and start the daemon that owns its socket I/O."""
        self._socket = bound_socket
        self._set = share_set
        self._deployment_id = deployment_id
        self._expected_digest = expected_digest
        self._component_digest = component_digest
        self._owner_startup_id = owner_startup_id
        self._rank = rank
        self._stage_id = stage_id
        self._pid = os.getpid()
        self._total_bytes = total_bytes
        self._file_count = file_count
        self._member_pids = dict(member_pids)
        self._sealed: tuple[Packet, ...] | None = None
        self._held_fds: tuple[int, ...] = ()
        self._commands: queue.SimpleQueue[tuple[str, object]] = queue.SimpleQueue()
        self._lock = threading.Lock()
        self._completion = threading.Condition(self._lock)
        self._quiescent: dict[int, str] = {}
        self._grants: dict[int, tuple[Packet, ...]] = {}
        self._producer_files: tuple[tuple[str, int, int], ...] | None = None
        self._closed = False
        self._failure: BaseException | None = None
        self._selector = forksafe.create_selector()
        self._clients: dict[int, _Client] = {}
        wakeup = None
        try:
            wakeup = forksafe.socket_pair()
            self._wake_read, self._wake_write = wakeup
            for connection in (self._socket, self._wake_read, self._wake_write):
                connection.setblocking(False)
            self._selector.register(self._socket, selectors.EVENT_READ, "listen")
            self._selector.register(self._wake_read, selectors.EVENT_READ, "wake")
            self._thread = threading.Thread(target=self._run, name="vllm-omni-hwm-listener", daemon=True)
            self._thread.start()
        except BaseException:
            forksafe.close_resource(self._selector)
            forksafe.close_resource(self._socket)
            if wakeup is not None:
                for connection in wakeup:
                    forksafe.close_resource(connection)
            raise

    def _require_live(self) -> None:
        """Fail before acquiring any lock inherited from a vanished thread."""
        if self._pid != os.getpid():
            raise LifecycleError("writer listener belongs to another process")

    def _notify(self, command: str, value: object) -> None:
        """Enqueue a notification; a full wake socket already guarantees a wakeup."""
        self._commands.put((command, value))
        try:
            self._wake_write.send(b"!")
        except BlockingIOError:
            pass

    def publish_handoff(self, final_digest: str, files: Sequence[tuple[str, int, int]]) -> None:
        """Retain sealed read-only descriptors and queue handoff without socket waits."""
        self._require_live()
        import fcntl

        held: list[tuple[str, int, int]] = []
        seals = REQUIRED_SEALS
        with self._lock:
            if self._closed or self._failure is not None:
                raise LifecycleError("writer listener is closed or failed")
            if self._held_fds:
                raise LifecycleError("writer handoff already published")
            try:
                if len(files) != self._file_count or sum(size for _, _, size in files) != self._total_bytes:
                    raise ProtocolError("handoff differs from advertised storage")
                for key, fd, size in files:
                    stat = os.fstat(fd)
                    if (
                        stat.st_size != size
                        or stat.st_uid != os.geteuid()
                        or fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_ACCMODE != os.O_RDONLY
                        or fcntl.fcntl(fd, F_GET_SEALS) & seals != seals
                    ):
                        raise ProtocolError("handoff requires exact sealed read-only files")
                    held.append((key, forksafe.duplicate_fd(fd), size))
                packets = handoff_packets(final_digest, held)
                self._held_fds = tuple(fd for _, fd, _ in held)
                self._producer_files = tuple(held)
                self._notify("seal", packets)
            except BaseException:
                close_fds([fd for _, fd, _ in held])
                self._held_fds = ()
                raise

    def configure_producers(self, group_digest: str, files: Sequence[tuple[str, int, int]]) -> None:
        """Queue real file grants after allocation; borrowed FDs stay storage-owned."""
        self._require_live()
        grants = {rank: grant_packets(rank, group_digest, files) for rank in self._set.members if rank != self._rank}
        with self._lock:
            if self._closed or self._failure is not None:
                raise LifecycleError("writer listener is closed or failed")
            self._notify("grants", (grants, tuple(files)))

    def wait_for_quiescence(self, final_digest: str, timeout: float) -> None:
        """Bound the completion phase until every producer dropped its RW mappings."""
        self._require_live()
        deadline = time.monotonic() + timeout
        expected = set(self._set.members) - {self._rank}
        with self._completion:
            while set(self._quiescent) != expected:
                if self._failure is not None or self._closed:
                    raise FinalizeError("shared producer failed before quiescence") from self._failure
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self._failure = TimeoutError("shared producer quiescence timed out")
                    self._notify("close", None)
                    raise FinalizeError("shared producer quiescence timed out")
                self._completion.wait(remaining)
            if self._failure is not None or any(value != final_digest for value in self._quiescent.values()):
                raise FinalizeError("shared producer final digest mismatch or failure") from self._failure

    def _drop(self, client: _Client) -> None:
        """Remove one peer and its borrowed outgoing descriptor references."""
        self._clients.pop(client.socket.fileno(), None)
        if client.authenticated and client.access == "producer" and self._sealed is None and not self._closed:
            with self._completion:
                self._failure = ProtocolError("producer disconnected before shared seal")
                self._completion.notify_all()
        self._selector.unregister(client.socket)
        forksafe.close_resource(client.socket)

    def _watch(self, client: _Client) -> None:
        """Watch writability only while a peer has pending packets."""
        events = selectors.EVENT_READ | (selectors.EVENT_WRITE if client.outgoing else 0)
        self._selector.modify(client.socket, events, client)

    def _accept(self) -> None:
        """Accept and verify one kernel peer without waiting for HELLO."""
        connection = forksafe.accept_socket(self._socket)
        try:
            connection.setblocking(False)
            pid, _, _ = peer_credentials(connection)
            client = _Client(connection, pid, time.monotonic() + 60)
            self._selector.register(connection, selectors.EVENT_READ, client)
            self._clients[connection.fileno()] = client
        except (OSError, ProtocolError):
            forksafe.close_resource(connection)

    def _hello(self, client: _Client) -> None:
        """Validate identity before registering a waiter or exposing any descriptors."""
        packet = receive_packet(client.socket)
        message = packet.message
        if client.authenticated:
            close_fds(packet.fds)
            if (
                client.access != "producer"
                or client.quiescent
                or message["type"] != "QUIESCENT"
                or message["rank"] != client.rank
            ):
                raise ProtocolError("unexpected message from authenticated peer")
            with self._completion:
                assert client.rank is not None
                client.quiescent = True
                self._quiescent[client.rank] = cast(str, message["final_digest"])
                self._completion.notify_all()
            return
        if (
            message["type"] != "HELLO"
            or message["pid"] != client.pid
            or message["deployment_id"] != self._deployment_id
            or message["share_fingerprint"] != self._set.share_fingerprint
            or message["expected_digest"] != self._expected_digest
            or message["component_digest"] != self._component_digest
            or message["owner_startup_id"] != self._owner_startup_id
        ):
            close_fds(packet.fds)
            raise ProtocolError("HELLO identity mismatch")
        if message["access"] == "producer":
            rank = cast(int, message["rank"])
            if (
                rank not in self._set.members
                or rank == self._rank
                or any(peer.authenticated and peer.rank == rank for peer in self._clients.values())
                or self._member_pids.get(rank) != client.pid
                or message["stage_id"] != self._stage_id
            ):
                raise ProtocolError("producer is outside the elected replica")
            if self._sealed is not None:
                raise ProtocolError("producer connected after sealing")
            client.access = "producer"
            client.rank = rank
        client.authenticated = True
        with self._lock:
            remaining = self._total_bytes
            if self._producer_files is not None and self._sealed is None:
                remaining = sum(max(0, size - os.fstat(fd).st_blocks * 512) for _, fd, size in self._producer_files)
        client.outgoing.append(
            make_packet(
                "STATUS",
                writer_pid=self._pid,
                writer_stage_id=self._stage_id,
                writer_rank=self._rank,
                sealed=self._sealed is not None,
                bytes_remaining=0 if self._sealed is not None else remaining,
                total_bytes=self._total_bytes,
                file_count=self._file_count,
                component_digest=self._component_digest,
                owner_startup_id=self._owner_startup_id,
            )
        )
        if client.access == "producer" and client.rank in self._grants:
            client.outgoing.extend(self._grants[client.rank])
        if self._sealed is not None:
            client.outgoing.extend(self._sealed)
            client.close_after_send = True
        self._watch(client)

    def _wake(self) -> bool:
        """Apply immutable main-thread notifications on the listener thread."""
        while True:
            try:
                self._wake_read.recv(4096)
            except BlockingIOError:
                break
        while not self._commands.empty():
            command, value = self._commands.get_nowait()
            if command == "close":
                return False
            if command == "grants":
                self._grants, files = cast(
                    tuple[dict[int, tuple[Packet, ...]], tuple[tuple[str, int, int], ...]], value
                )
                with self._lock:
                    if not self._held_fds:
                        self._producer_files = files
                for client in self._clients.values():
                    if client.authenticated and client.access == "producer":
                        assert client.rank is not None
                        client.outgoing.extend(self._grants[client.rank])
                        self._watch(client)
            elif command == "seal":
                self._sealed = cast(tuple[Packet, ...], value)
                for client in self._clients.values():
                    if client.authenticated:
                        client.outgoing.extend(self._sealed)
                        client.close_after_send = True
                        self._watch(client)
        return True

    def _run(self) -> None:
        """Drain ready peers and release all socket resources on any exit."""
        try:
            running = True
            while running:
                for key, events in self._selector.select(0.25):
                    if key.data == "listen":
                        try:
                            self._accept()
                        except BlockingIOError:
                            pass
                    elif key.data == "wake":
                        running = self._wake()
                        if not running:
                            break
                    else:
                        client = cast(_Client, key.data)
                        try:
                            if events & selectors.EVENT_READ:
                                self._hello(client)
                            if events & selectors.EVENT_WRITE and client.outgoing:
                                send_packet(client.socket, client.outgoing[0])
                                client.outgoing.popleft()
                                if client.close_after_send and not client.outgoing:
                                    self._drop(client)
                                else:
                                    self._watch(client)
                        except BlockingIOError:
                            pass
                        except (OSError, ProtocolError) as error:
                            logger.debug("host sharing peer closed: %s", error)
                            self._drop(client)
                if self._failure is not None:
                    break
                now = time.monotonic()
                for client in tuple(self._clients.values()):
                    if not client.authenticated and now >= client.deadline:
                        self._drop(client)
        except BaseException as error:
            self._failure = error
            logger.exception("host sharing listener failed")
        finally:
            with self._completion:
                if self._sealed is None and self._failure is None:
                    self._failure = LifecycleError("writer listener stopped before seal")
                self._completion.notify_all()
            abort = make_packet(
                "ABORT",
                writer_pid=self._pid,
                writer_stage_id=self._stage_id,
                reason="writer listener closed before handoff",
            )
            for client in tuple(self._clients.values()):
                if client.authenticated and not client.close_after_send:
                    try:
                        send_packet(client.socket, abort)
                    except (OSError, ProtocolError):
                        pass
                self._drop(client)
            forksafe.close_resource(self._selector)
            forksafe.close_resource(self._socket)
            forksafe.close_resource(self._wake_read)

    def close(self) -> None:
        """Stop the daemon and close all retained descriptors idempotently."""
        if self._pid != os.getpid():
            self._closed = True
            return
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._completion.notify_all()
            if self._thread.is_alive():
                try:
                    self._notify("close", None)
                except OSError:
                    pass
        self._thread.join()
        forksafe.close_resource(self._wake_write)
        close_fds(self._held_fds)
        self._held_fds = ()


def connect_peer(
    share_set: ShareSet,
    *,
    deployment_id: str,
    expected_digest: str,
    rank: int,
    stage_id: int,
    demand: HostDemand,
    file_count: int,
    component_digest: str = "",
    owner_startup_id: str = "",
    timeout: float = 30.0,
    writer: ElectionRecord | None = None,
    access: str = "waiter",
    resources: ElectionResources | None = None,
) -> tuple[ElectionResources, Mapping[str, object]]:
    """Connect to an occupied name and authenticate STATUS before adopting it."""
    if resources is None:
        resources = ElectionResources()
    connection = resources.connection = forksafe.create_socket()
    try:
        connection.settimeout(timeout)
        connection.connect(share_set.socket_name if writer is None else data_endpoint(share_set, owner_startup_id))
        pid, _, _ = peer_credentials(connection, expected_pid=None if writer is None else writer.writer_pid)
        send_packet(
            connection,
            make_packet(
                "HELLO",
                deployment_id=deployment_id,
                share_fingerprint=share_set.share_fingerprint,
                expected_digest=expected_digest,
                pid=os.getpid(),
                stage_id=stage_id,
                rank=rank,
                access=access,
                component_digest=component_digest,
                owner_startup_id=owner_startup_id,
            ),
        )
        packet = receive_packet(connection)
        message = packet.message
        if (
            message["type"] != "STATUS"
            or message["writer_pid"] != pid
            or message["component_digest"] != component_digest
            or message["owner_startup_id"] != owner_startup_id
            or (writer is not None and message["writer_stage_id"] != writer.writer_stage_id)
            or (access == "producer" and (message["writer_rank"] != share_set.representative or message["sealed"]))
            or message["file_count"] != file_count
            or message["total_bytes"] != demand.local_bytes
            or cast(int, message["bytes_remaining"]) > demand.local_bytes
            or (message["sealed"] and message["bytes_remaining"] != 0)
        ):
            close_fds(packet.fds)
            raise ProtocolError("writer STATUS mismatch" if writer is None else "fixed writer STATUS mismatch")
        if writer is None:
            if message["sealed"]:
                resources.receive_files(file_count)
            connection.settimeout(None)
        return resources, message
    except BaseException:
        resources.close()
        raise


def elect_shared(
    share_set: ShareSet,
    *,
    deployment_id: str,
    expected_digest: str,
    rank: int,
    stage_id: int,
    demand: HostDemand,
    available_bytes: int | None,
    file_count: int,
    member_pids: Mapping[int, int],
    component_digest: str = "",
    owner_startup_id: str = "",
    owner: bool | None = None,
    cohort_plans: tuple[CohortPlan, ...] = (),
) -> Election:
    """Bind atomically as representative or adopt a credential-verified external writer."""
    if owner_startup_id:
        share_set = replace(share_set, socket_name=data_endpoint(share_set, owner_startup_id))
    record = ElectionRecord(
        rank,
        "none",
        share_set.share_fingerprint,
        None,
        None,
        None,
        None,
        available_bytes,
        demand,
        None,
        component_digest,
        owner_startup_id,
    )
    if rank != share_set.representative:
        return Election(record, share_set, cohort_plans=cohort_plans)

    def connect(timeout: float = 30.0) -> Election:
        resources, status = connect_peer(
            share_set,
            deployment_id=deployment_id,
            expected_digest=expected_digest,
            rank=rank,
            stage_id=stage_id,
            demand=demand,
            file_count=file_count,
            component_digest=component_digest if owner is False else "",
            owner_startup_id=owner_startup_id if owner is False else "",
            timeout=timeout,
        )
        return Election(
            replace(
                record,
                outcome="remote",
                writer_pid=cast(int, status["writer_pid"]),
                writer_stage_id=cast(int, status["writer_stage_id"]),
                remote_sealed=cast(bool, status["sealed"]),
                remote_bytes_remaining=cast(int, status["bytes_remaining"]),
            ),
            share_set,
            resources,
            cohort_plans=cohort_plans,
        )

    if owner is False:
        deadline = time.monotonic() + ELECTION_TIMEOUT_SECONDS
        while True:
            try:
                return connect(max(0.001, deadline - time.monotonic()))
            except OSError as error:
                if error.errno not in (errno.ECONNREFUSED, errno.EAGAIN, errno.ENOENT) or time.monotonic() >= deadline:
                    raise
                time.sleep(0.01)
    for attempt in range(20):
        try:
            bound = forksafe.create_socket()
        except OSError as error:
            if owner is not None:
                raise
            return Election(replace(record, outcome="private", reason=str(error)), share_set, cohort_plans=cohort_plans)
        try:
            bound.bind(share_set.socket_name)
        except OSError as error:
            forksafe.close_resource(bound)
            if owner is not None:
                raise ProtocolError("selected cohort owner cannot bind its sharing set") from error
            if error.errno != errno.EADDRINUSE:
                return Election(
                    replace(record, outcome="private", reason=str(error)), share_set, cohort_plans=cohort_plans
                )
        except BaseException:
            forksafe.close_resource(bound)
            raise
        else:
            try:
                bound.listen(128)
                listener = WriterListener(
                    bound,
                    share_set=share_set,
                    deployment_id=deployment_id,
                    expected_digest=expected_digest,
                    rank=rank,
                    stage_id=stage_id,
                    total_bytes=demand.local_bytes,
                    file_count=file_count,
                    member_pids=member_pids,
                    component_digest=component_digest,
                    owner_startup_id=owner_startup_id,
                )
            except OSError as error:
                forksafe.close_resource(bound)
                if owner is not None:
                    raise
                return Election(
                    replace(record, outcome="private", reason=str(error)), share_set, cohort_plans=cohort_plans
                )
            except BaseException:
                forksafe.close_resource(bound)
                raise
            return Election(
                replace(record, outcome="writer", writer_pid=os.getpid(), writer_stage_id=stage_id),
                share_set,
                ElectionResources(listener=listener),
                cohort_plans=cohort_plans,
            )
        try:
            return connect()
        except (OSError, ProtocolError) as error:
            if isinstance(error, OSError) and error.errno in (errno.ECONNREFUSED, errno.EAGAIN) and attempt < 19:
                time.sleep(0.05)
                continue
            return Election(replace(record, outcome="private", reason=str(error)), share_set, cohort_plans=cohort_plans)
    raise AssertionError("bounded election retry exhausted without a decision")
