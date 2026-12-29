# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Bounded v1 grants carry scheduling digests rather than model-sized name lists."""

import fcntl
import os
import socket
from dataclasses import replace

import pytest

from tests.diffusion.weight_management.host.test_layout import Entry, request
from vllm_omni.diffusion.weight_management.host.layout import build_layout
from vllm_omni.diffusion.weight_management.host.protocol import (
    MAX_PACKET_BYTES,
    HandoffReceiver,
    Packet,
    ProtocolError,
    close_fds,
    encode_message,
    grant_packets,
    send_packet,
)
from vllm_omni.diffusion.weight_management.host.record import LocalKey
from vllm_omni.diffusion.weight_management.host.share import assign_groups, contribution_groups, sharing_fingerprint
from vllm_omni.diffusion.weight_management.interfaces import RankFingerprints
from vllm_omni.diffusion.weight_management.loader import ExpectedManifest, WriteGroup

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def test_grants_for_thousands_of_grouped_outputs_keep_control_packets_bounded():
    entries = tuple(replace(Entry(f"encoder.tensor_{index:05d}_" + "x" * 40), aliases=()) for index in range(2000))
    names = tuple(entry.name for entry in entries)
    expected = ExpectedManifest(1, entries, (WriteGroup("opaque", names),))
    layout = build_layout(request(*names), expected)
    assert sum(len(name) for name in names) > MAX_PACKET_BYTES
    fds = []
    try:
        files = []
        for file in layout.local_files:
            fd = os.memfd_create("grant-size", os.MFD_ALLOW_SEALING | os.MFD_CLOEXEC)
            fds.append(fd)
            files.append((file.key, fd, file.size))
        packets = grant_packets(1, expected.write_groups_digest(), files)
        assert len(packets) == 1
        assert len(encode_message(packets[0].message)) < 1024
        assert packets[0].message["protocol"] == 1
    finally:
        close_fds(fds)


def test_multiple_grant_batches_receive_cloexec_fds_without_sealed_handoff_semantics():
    left, right = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET | socket.SOCK_CLOEXEC)
    fds = [os.memfd_create("grant-batch", os.MFD_ALLOW_SEALING | os.MFD_CLOEXEC) for _ in range(65)]
    receiver = HandoffReceiver(65, grant=(3, "groups"))
    try:
        packets = grant_packets(3, "groups", [(f"file/{index:03d}", fd, 0) for index, fd in enumerate(fds)])
        assert [len(packet.fds) for packet in packets] == [64, 1]
        for packet in packets:
            send_packet(left, packet)
            receiver.receive(right)
        assert receiver.complete and len(receiver.files) == 65
        assert all(fcntl.fcntl(fd, fcntl.F_GETFD) & fcntl.FD_CLOEXEC for _, fd, _ in receiver.files)
    finally:
        receiver.close()
        close_fds(fds)
        left.close()
        right.close()


@pytest.mark.parametrize("rank,digest", [(2, "groups"), (1, "wrong")])
def test_wrong_owner_or_control_digest_rejects_and_releases_all_received_grant_fds(rank, digest):
    fd = os.memfd_create("bad-grant", os.MFD_ALLOW_SEALING | os.MFD_CLOEXEC)
    packet = grant_packets(rank, digest, [("file", fd, 0)])[0]
    receiver = HandoffReceiver(1, grant=(1, "groups"))
    with pytest.raises(ProtocolError):
        receiver.add(Packet(packet.message, (fd,)))
    with pytest.raises(OSError):
        os.fstat(fd)
    receiver.close()


def test_atomic_output_groups_do_not_change_physical_or_content_sharing_identity():
    entries = (Entry("encoder.a"), Entry("encoder.b"), Entry("encoder.c"))
    group = WriteGroup("opaque", ("encoder.b", "encoder.a"))
    ordinary = ExpectedManifest(1, entries)
    grouped = ExpectedManifest(1, entries, (group,))
    first = build_layout(request(*(entry.name for entry in entries)), ordinary)
    second = build_layout(request(*(entry.name for entry in entries)), grouped)
    assert first.plan_fingerprint == second.plan_fingerprint
    groups = contribution_groups(frozenset(entry.name for entry in entries), grouped)
    owners = assign_groups(groups, (0, 1), {entry.name: 4 for entry in entries}, {})
    assert owners["encoder.a"] == owners["encoder.b"]
    assert owners["encoder.c"] != owners["encoder.a"]
    key = LocalKey("boot", (1, 2), (3, 4), (5, 6), os.geteuid())
    fingerprint = RankFingerprints(0, {"encoder": "content"}, first.plan_fingerprint, {})
    assert sharing_fingerprint(key, fingerprint) == sharing_fingerprint(
        key, replace(fingerprint, write_groups=(group,), local_host_tensors=tuple(entry.name for entry in entries))
    )


def test_partial_local_host_group_rejects_before_assignment():
    from vllm_omni.diffusion.weight_management.errors import PreflightError

    expected = ExpectedManifest(
        1, (Entry("encoder.a"), Entry("encoder.b")), (WriteGroup("opaque", ("encoder.a", "encoder.b")),)
    )
    with pytest.raises(PreflightError, match="mixes local host"):
        contribution_groups(frozenset({"encoder.a"}), expected)


def test_balance_whole_writes_after_fixed_tp_ownership():
    """Large matrices interleaved with small tensors must not pile up on one producer."""
    sizes = {"a": 99, "scale": 1, "b": 1, "c": 100, "d": 1}
    groups = (("a", "scale"), ("b",), ("c",), ("d",))
    for fixed in ({}, {"a": 3, "scale": 3}):
        owners = assign_groups(groups, (2, 3), sizes, fixed)
        assert owners == assign_groups(groups[::-1], (2, 3), sizes, fixed)
        assert fixed.items() <= owners.items()
        assert owners["a"] == owners["scale"] != owners["c"]
        assert [sum(size for name, size in sizes.items() if owners[name] == rank) for rank in (2, 3)] == [101, 101]
