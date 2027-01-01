# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Cohort sockets reject stale epochs, malformed claims and credential mismatches."""

import os
import secrets
import socket
from dataclasses import replace

import pytest

from tests.diffusion.weight_management.host.test_election_multiproc import share_set
from vllm_omni.diffusion.weight_management.host import election as election_module
from vllm_omni.diffusion.weight_management.host.cohort import CohortClaim, confirmed_claims, elect_anchor
from vllm_omni.diffusion.weight_management.host.coupling import CohortPlan
from vllm_omni.diffusion.weight_management.host.election import elect_shared
from vllm_omni.diffusion.weight_management.host.layout import HostDemand
from vllm_omni.diffusion.weight_management.host.protocol import ProtocolError, make_packet, receive_packet, send_packet
from vllm_omni.diffusion.weight_management.host.share import data_endpoint

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def plan():
    """Create a fresh bounded abstract anchor address."""
    digest = secrets.token_hex(16)
    return CohortPlan(digest, b"\0hwm-cohort-protocol-test/" + digest.encode(), 0, ())


@pytest.mark.parametrize("mismatch", ["deployment", "digest", "pid"])
def test_anchor_authenticates_the_complete_identity_and_preserves_its_owner(mismatch):
    """An invalid client cannot receive a claim or replace the existing gate."""
    item = plan()
    startup = secrets.token_hex(16)
    owner = elect_anchor(item, "a" * 32, startup)
    bad = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET | socket.SOCK_CLOEXEC)
    remote = None
    try:
        bad.settimeout(2)
        bad.connect(item.socket_name)
        send_packet(
            bad,
            make_packet(
                "COHORT_HELLO",
                deployment_id="b" * 32 if mismatch == "deployment" else "a" * 32,
                component_digest="b" * 32 if mismatch == "digest" else item.digest,
                pid=os.getpid() + int(mismatch == "pid"),
                startup_id=secrets.token_hex(16),
            ),
        )
        with pytest.raises(ProtocolError, match="disconnected"):
            receive_packet(bad)
        remote = elect_anchor(item, "a" * 32, secrets.token_hex(16))
        assert remote.claim == CohortClaim(item.digest, startup)
        assert not os.get_inheritable(owner._socket.fileno())
        assert not os.get_inheritable(remote._socket.fileno())
    finally:
        bad.close()
        if remote is not None:
            remote.close()
        owner.close()


def test_anchor_claims_are_unique_and_only_the_confirmed_rank_can_submit():
    """Replica exchange rejects missing, duplicated and misplaced anchor claims."""
    item = plan()
    claim = CohortClaim(item.digest, "a" * 32)
    assert confirmed_claims((item,), ((claim,), ())) == {item.digest: claim}
    for records in (((), ()), ((claim, claim), ()), ((), (claim,))):
        with pytest.raises(ProtocolError):
            confirmed_claims((item,), records)
    with pytest.raises(ProtocolError):
        confirmed_claims((item,), ((replace(claim, owner_startup_id="not-an-epoch"),), ()))


def test_selected_losing_role_never_binds_a_missing_listener(monkeypatch):
    """A dead owner is an error; it cannot turn a consumer into a new writer."""
    item = share_set()
    monkeypatch.setattr(election_module, "ELECTION_TIMEOUT_SECONDS", 0.05)
    with pytest.raises(OSError):
        elect_shared(
            item,
            deployment_id="a" * 32,
            expected_digest="expected",
            rank=0,
            stage_id=0,
            demand=HostDemand(4, 0, 0, 0, 0),
            available_bytes=1000,
            file_count=1,
            member_pids={0: os.getpid()},
            component_digest="c" * 32,
            owner_startup_id="d" * 32,
            owner=False,
        )
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as probe:
        probe.bind(data_endpoint(item, "d" * 32))


def test_per_set_hello_rejects_a_stale_selected_owner_epoch():
    """A wrong epoch cannot authenticate even at the selected owner's data endpoint."""
    item = share_set()
    owner = elect_shared(
        item,
        deployment_id="a" * 32,
        expected_digest="expected",
        rank=0,
        stage_id=0,
        demand=HostDemand(4, 0, 0, 0, 0),
        available_bytes=1000,
        file_count=1,
        member_pids={0: os.getpid()},
        component_digest="c" * 32,
        owner_startup_id="d" * 32,
        owner=True,
    )
    bad = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET | socket.SOCK_CLOEXEC)
    try:
        bad.settimeout(2)
        bad.connect(data_endpoint(item, "d" * 32))
        send_packet(
            bad,
            make_packet(
                "HELLO",
                deployment_id="a" * 32,
                share_fingerprint=item.share_fingerprint,
                expected_digest="expected",
                pid=os.getpid(),
                stage_id=0,
                rank=0,
                access="waiter",
                component_digest="c" * 32,
                owner_startup_id="e" * 32,
            ),
        )
        with pytest.raises(ProtocolError, match="disconnected"):
            receive_packet(bad)
    finally:
        bad.close()
        owner.close()
