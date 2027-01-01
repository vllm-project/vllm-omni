# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Bounded authenticated common-anchor election for coupled TP sharing sets."""

from __future__ import annotations

import errno
import os
import selectors
import socket
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

from ..errors import LifecycleError
from . import forksafe
from .coupling import CohortPlan
from .protocol import Packet, ProtocolError, close_fds, make_packet, peer_credentials, receive_packet, send_packet

COHORT_TIMEOUT_SECONDS = 30.0


@dataclass(frozen=True)
class CohortClaim:
    """Opaque startup owner selected for one normalized TP component."""

    component_digest: str
    owner_startup_id: str


def confirmed_claims(plans: Sequence[CohortPlan], records: Sequence[tuple[CohortClaim, ...]]) -> dict[str, CohortClaim]:
    """Require exactly one anchor claim at its confirmed replica-local rank."""
    expected = {plan.digest: plan.anchor_rank for plan in plans}
    claims: dict[str, CohortClaim] = {}
    for rank, row in enumerate(records):
        for claim in row:
            if (
                not isinstance(claim, CohortClaim)
                or expected.get(claim.component_digest) != rank
                or claim.component_digest in claims
                or len(claim.owner_startup_id) != 32
                or any(char not in "0123456789abcdef" for char in claim.owner_startup_id)
            ):
                raise ProtocolError("inconsistent cohort anchor claim")
            claims[claim.component_digest] = claim
    if claims.keys() != expected.keys():
        raise ProtocolError("missing cohort anchor claim")
    return claims


class CohortAnchor:
    """Own one anchor listener or adopted peer until Election/Storage closes it."""

    def __init__(self, connection: socket.socket, claim: CohortClaim, deployment_id: str, *, listening: bool) -> None:
        """Take socket ownership and start a bounded nonblocking server if elected."""
        self.claim = claim
        self._socket = connection
        self._deployment_id = deployment_id
        self._pid = os.getpid()
        self._closed = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        if listening:
            selector = forksafe.create_selector()
            try:
                self._socket.setblocking(False)
                selector.register(self._socket, selectors.EVENT_READ)
                self._thread = threading.Thread(
                    target=self._serve,
                    args=(selector,),
                    name="vllm-omni-hwm-cohort",
                    daemon=True,
                )
                self._thread.start()
            except BaseException:
                forksafe.close_resource(selector)
                raise

    def _serve(self, selector: selectors.BaseSelector) -> None:
        """Authenticate each peer without blocking other replicas or local close."""
        peers: dict[socket.socket, tuple[int, float, Packet | None]] = {}
        try:
            while not self._stop.is_set():
                for key, events in selector.select(0.05):
                    connection = cast(socket.socket, key.fileobj)
                    if connection is self._socket:
                        try:
                            peer = forksafe.accept_socket(connection)
                            try:
                                peer.setblocking(False)
                                pid, _, _ = peer_credentials(peer)
                                selector.register(peer, selectors.EVENT_READ)
                                peers[peer] = (pid, time.monotonic() + COHORT_TIMEOUT_SECONDS, None)
                            except BaseException:
                                forksafe.close_resource(peer)
                                raise
                        except (OSError, ProtocolError):
                            continue
                    else:
                        try:
                            pid, deadline, outgoing = peers[connection]
                            if events & selectors.EVENT_READ:
                                packet = receive_packet(connection)
                                close_fds(packet.fds)
                                message = packet.message
                                if (
                                    outgoing is not None
                                    or message["type"] != "COHORT_HELLO"
                                    or message["pid"] != pid
                                    or message["deployment_id"] != self._deployment_id
                                    or message["component_digest"] != self.claim.component_digest
                                ):
                                    raise ProtocolError("cohort HELLO identity mismatch")
                                outgoing = make_packet(
                                    "COHORT_STATUS",
                                    deployment_id=self._deployment_id,
                                    component_digest=self.claim.component_digest,
                                    writer_pid=self._pid,
                                    owner_startup_id=self.claim.owner_startup_id,
                                )
                                peers[connection] = (pid, deadline, outgoing)
                                selector.modify(connection, selectors.EVENT_READ | selectors.EVENT_WRITE)
                            if events & selectors.EVENT_WRITE:
                                assert outgoing is not None
                                send_packet(connection, outgoing)
                                selector.modify(connection, selectors.EVENT_READ)
                                peers[connection] = (pid, float("inf"), outgoing)
                        except BlockingIOError:
                            pass
                        except (OSError, ProtocolError):
                            selector.unregister(connection)
                            peers.pop(connection)
                            forksafe.close_resource(connection)
                for peer, (_, deadline, _) in tuple(peers.items()):
                    if time.monotonic() >= deadline:
                        selector.unregister(peer)
                        peers.pop(peer)
                        forksafe.close_resource(peer)
        finally:
            for peer in peers:
                forksafe.close_resource(peer)
            forksafe.close_resource(selector)
            forksafe.close_resource(self._socket)

    def close(self) -> None:
        """Close locally; a fork child never acquires inherited synchronization."""
        if self._pid != os.getpid() or self._closed:
            return
        self._closed = True
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        forksafe.close_resource(self._socket)


def elect_anchor(plan: CohortPlan, deployment_id: str, startup_id: str) -> CohortAnchor:
    """Atomically choose one startup before any component ShareSet may bind."""
    if len(startup_id) != 32 or any(char not in "0123456789abcdef" for char in startup_id):
        raise LifecycleError("coupled sharing requires a fresh confirmed startup identity")
    connection = forksafe.create_socket()
    try:
        try:
            connection.bind(plan.socket_name)
        except OSError as error:
            if error.errno != errno.EADDRINUSE:
                raise
        else:
            connection.listen(128)
            return CohortAnchor(connection, CohortClaim(plan.digest, startup_id), deployment_id, listening=True)
        deadline = time.monotonic() + COHORT_TIMEOUT_SECONDS
        while True:
            connection.settimeout(max(0.001, deadline - time.monotonic()))
            try:
                connection.connect(plan.socket_name)
                break
            except OSError as error:
                if error.errno not in (errno.ECONNREFUSED, errno.EAGAIN) or time.monotonic() >= deadline:
                    raise
                time.sleep(0.01)
        pid, _, _ = peer_credentials(connection)
        send_packet(
            connection,
            make_packet(
                "COHORT_HELLO",
                deployment_id=deployment_id,
                component_digest=plan.digest,
                pid=os.getpid(),
                startup_id=startup_id,
            ),
        )
        packet = receive_packet(connection)
        close_fds(packet.fds)
        status = packet.message
        if (
            status["type"] != "COHORT_STATUS"
            or status["writer_pid"] != pid
            or status["deployment_id"] != deployment_id
            or status["component_digest"] != plan.digest
        ):
            raise ProtocolError("cohort STATUS identity mismatch")
        claim = CohortClaim(plan.digest, cast(str, status["owner_startup_id"]))
        connection.settimeout(None)
        return CohortAnchor(connection, claim, deployment_id, listening=False)
    except BaseException:
        forksafe.close_resource(connection)
        raise
