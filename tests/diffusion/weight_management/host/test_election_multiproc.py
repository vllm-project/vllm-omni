# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Real subprocess election, authenticated handoff and listener cleanup."""

import fcntl
import multiprocessing
import os
import secrets
import socket

import pytest

from vllm_omni.diffusion.weight_management.host.election import elect_shared
from vllm_omni.diffusion.weight_management.host.layout import HostDemand
from vllm_omni.diffusion.weight_management.host.protocol import (
    HandoffReceiver,
    ProtocolError,
    make_packet,
    peer_credentials,
    receive_packet,
    send_packet,
)
from vllm_omni.diffusion.weight_management.host.share import ShareSet
from vllm_omni.diffusion.weight_management.host.sysapi import F_ADD_SEALS, F_GET_SEALS, REQUIRED_SEALS

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def share_set():
    digest = secrets.token_hex(16)
    return ShareSet(digest, b"\0vllm-omni-hwm/" + b"a" * 32 + b"/" + digest.encode(), "machine", (0,), 0)


def elect(item):
    return elect_shared(
        item,
        deployment_id="a" * 32,
        expected_digest="expected",
        rank=0,
        stage_id=7,
        demand=HostDemand(4, 0, 0, 0, 0),
        available_bytes=1000,
        file_count=1,
        member_pids={0: os.getpid()},
    )


def child_waiter(item, pipe):
    election = elect(item)
    try:
        pipe.send((election.record().outcome, election.record().writer_pid))
        resources = election.take_resources()
        try:
            receiver = resources.handoff or HandoffReceiver(1)
            while not receiver.complete:
                receiver.receive(resources.connection)
            fd = receiver.files[0][1]
            pipe.send(
                (
                    os.pread(fd, 4, 0),
                    os.fstat(fd).st_ino,
                    fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_ACCMODE,
                    fcntl.fcntl(fd, F_GET_SEALS),
                )
            )
            receiver.close()
        finally:
            resources.close()
    except BaseException as error:
        pipe.send(("error", repr(error)))
        raise
    finally:
        election.close()
        pipe.close()


def test_subprocess_remote_election_sealed_fd_and_owner_transfer():
    item = share_set()
    owner = elect(item)
    assert owner.record().outcome == "writer"
    resources = owner.take_resources()
    owner.close()
    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe()
    process = ctx.Process(target=child_waiter, args=(item, child))
    fd = os.memfd_create("election", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
    ro = -1
    try:
        process.start()
        child.close()
        assert parent.poll(120)
        assert parent.recv() == ("remote", os.getpid())
        os.write(fd, b"hwm!")
        seals = REQUIRED_SEALS
        fcntl.fcntl(fd, F_ADD_SEALS, seals)
        ro = os.open(f"/proc/self/fd/{fd}", os.O_RDONLY | os.O_CLOEXEC)
        resources.listener.publish_handoff("final", [("dit/f32", ro, 4)])
        assert parent.poll(120)
        assert parent.recv() == (b"hwm!", os.fstat(fd).st_ino, os.O_RDONLY, seals)
        process.join(30)
        assert process.exitcode == 0
    finally:
        if process.is_alive():
            process.kill()
            process.join()
        resources.close()
        resources.close()
        os.close(fd)
        if ro >= 0:
            os.close(ro)
        parent.close()
    replacement = elect(item)
    assert replacement.outcome == "writer"
    replacement.close()


def test_slow_hello_does_not_block_other_clients_and_bad_identity_is_rejected():
    item = share_set()
    owner = elect(item)
    slow = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    bad = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    try:
        slow.connect(item.socket_name)
        remote = elect(item)
        assert remote.outcome == "remote"
        remote.close()
        bad.settimeout(2)
        bad.connect(item.socket_name)
        send_packet(
            bad,
            make_packet(
                "HELLO",
                deployment_id="a" * 32,
                share_fingerprint=item.share_fingerprint,
                expected_digest="expected",
                pid=os.getpid() + 1,
                rank=0,
                stage_id=7,
                access="waiter",
            ),
        )
        with pytest.raises(ProtocolError, match="disconnected"):
            receive_packet(bad)
    finally:
        slow.close()
        bad.close()
        owner.close()


def test_peer_pid_verification_uses_kernel_credentials():
    left, right = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    try:
        assert peer_credentials(left)[0] == os.getpid()
        with pytest.raises(ProtocolError, match="credentials"):
            peer_credentials(right, expected_pid=os.getpid() + 1)
    finally:
        left.close()
        right.close()


def race_election(item, barrier, release, pipe):
    barrier.wait(timeout=120)
    election = elect(item)
    try:
        pipe.send((election.outcome, os.getpid(), election.record().writer_pid))
        if not release.wait(120):
            raise RuntimeError("parent did not release election")
    finally:
        election.close()
        pipe.close()


def test_simultaneous_representatives_elect_exactly_one_writer():
    item = share_set()
    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(2)
    release = ctx.Event()
    pipes = [ctx.Pipe() for _ in range(2)]
    processes = [ctx.Process(target=race_election, args=(item, barrier, release, child)) for _, child in pipes]
    try:
        for process in processes:
            process.start()
        for _, child in pipes:
            child.close()
        outcomes = []
        for parent, _ in pipes:
            assert parent.poll(120)
            outcomes.append(parent.recv())
        assert sorted(item[0] for item in outcomes) == ["remote", "writer"]
        writer = next(item[1] for item in outcomes if item[0] == "writer")
        assert {item[2] for item in outcomes} == {writer}
        release.set()
        for process in processes:
            process.join(30)
            assert process.exitcode == 0
    finally:
        release.set()
        for process in processes:
            if process.is_alive():
                process.kill()
                process.join()
        for parent, child in pipes:
            parent.close()
            child.close()


def test_already_sealed_election_retains_handoff_after_writer_close():
    item = share_set()
    owner = elect(item)
    owned = owner.take_resources()
    fd = os.memfd_create("already-sealed", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
    ro = -1
    remote = None
    try:
        os.write(fd, b"safe")
        fcntl.fcntl(fd, F_ADD_SEALS, REQUIRED_SEALS)
        ro = os.open(f"/proc/self/fd/{fd}", os.O_RDONLY | os.O_CLOEXEC)
        owned.listener.publish_handoff("final", [("file", ro, 4)])
        remote = elect(item)
        assert remote.record().remote_sealed
        owner.close()
        owned.close()
        resources = remote.take_resources()
        try:
            assert resources.handoff.complete
            assert os.pread(resources.handoff.files[0][1], 4, 0) == b"safe"
        finally:
            resources.close()
    finally:
        owner.close()
        owned.close()
        if remote is not None:
            remote.close()
        os.close(fd)
        if ro >= 0:
            os.close(ro)


@pytest.mark.parametrize(
    "field,value",
    [
        ("deployment_id", "b" * 32),
        ("share_fingerprint", "c" * 32),
        ("expected_digest", "wrong"),
        ("access", "producer"),
    ],
)
def test_invalid_hello_closes_only_that_peer(field, value):
    item = share_set()
    owner = elect(item)
    bad = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    try:
        bad.settimeout(2)
        bad.connect(item.socket_name)
        fields = dict(
            deployment_id="a" * 32,
            share_fingerprint=item.share_fingerprint,
            expected_digest="expected",
            pid=os.getpid(),
            rank=1,
            stage_id=7,
            access="waiter",
        )
        fields[field] = value
        send_packet(bad, make_packet("HELLO", **fields))
        with pytest.raises(ProtocolError, match="disconnected"):
            receive_packet(bad)
        valid = elect(item)
        assert valid.outcome == "remote"
        valid.close()
    finally:
        bad.close()
        owner.close()


def test_preseal_close_aborts_waiters_and_releases_owned_fds():
    before = len(os.listdir("/proc/self/fd"))
    item = share_set()
    owner = elect(item)
    remote = elect(item)
    resources = remote.take_resources()
    try:
        owner.close()
        packet = receive_packet(resources.connection)
        assert packet.message["type"] == "ABORT"
        assert packet.message["writer_pid"] == os.getpid()
        assert not packet.fds
    finally:
        owner.close()
        remote.close()
        resources.close()
    assert len(os.listdir("/proc/self/fd")) == before
