# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Real Python forks release host resources without harming reused child handles."""

import ctypes
import gc
import mmap
import os

import pytest

from tests.diffusion.weight_management.host.lifecycle import fd_links, fork_check, mapped
from tests.diffusion.weight_management.host.test_layout import Entry
from tests.diffusion.weight_management.host.test_local_storage import allocate
from tests.diffusion.weight_management.host.test_shared_storage import (
    admitted_singleton,
    final_manifest,
    fingerprints,
    manager_inputs,
    targets,
    write,
)
from vllm_omni.diffusion.weight_management.errors import LifecycleError
from vllm_omni.diffusion.weight_management.host.election import Election
from vllm_omni.diffusion.weight_management.host.protocol import close_fds
from vllm_omni.diffusion.weight_management.host.sysapi import SysApi
from vllm_omni.diffusion.weight_management.interfaces import Elections, Topology

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def test_shared_mapping_does_not_hide_an_unregistered_duplicate_fd():
    """Mapping a host file must not install an inaccessible CPython-owned fd."""
    api = SysApi()
    fd = api.create_memfd("fork-no-hidden-fd", mmap.PAGESIZE)
    before = fd_links()
    mapping = api.map_file(fd, mmap.PAGESIZE, read_only=False)
    try:
        assert fd_links() == before
    finally:
        try:
            mapping.close()
        except BufferError:
            pass
        close_fds((fd,))


def test_child_drops_memfd_and_stale_owner_preserves_reused_descriptor():
    """Fork cleanup and later inherited cleanup must close each owned handle once."""
    fd = SysApi().create_memfd("fork-reused-fd", mmap.PAGESIZE)

    def check() -> None:
        """Reuse the old number only after the child hook has released it."""
        with pytest.raises(OSError):
            os.fstat(fd)
        replacement = os.open("/dev/null", os.O_RDONLY | os.O_CLOEXEC)
        if replacement != fd:
            os.dup2(replacement, fd, inheritable=False)
        close_fds((fd,))
        assert os.fstat(fd).st_ino == os.fstat(replacement).st_ino

    try:
        fork_check(check)
        assert os.fstat(fd).st_size == mmap.PAGESIZE
    finally:
        close_fds((fd,))


def test_inherited_private_storage_cannot_unmap_a_reused_dontfork_address():
    """Inherited mmap destructors must leave new child mappings at the same address."""
    storage = allocate(Entry("encoder.a"))
    address = storage.view("encoder.a").data_ptr() // mmap.PAGESIZE * mmap.PAGESIZE

    def check() -> None:
        """Reserve the exact removed page, then destroy the inherited storage."""
        assert not mapped(address)
        with pytest.raises(LifecycleError):
            storage.view("encoder.a")
        libc = ctypes.CDLL(None, use_errno=True)
        libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
        libc.mmap.restype = ctypes.c_void_p
        replacement = libc.mmap(
            address,
            mmap.PAGESIZE,
            mmap.PROT_READ | mmap.PROT_WRITE,
            mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS | 0x100000,
            -1,
            0,
        )
        assert replacement == address, ctypes.get_errno()
        storage.close()
        gc.collect()
        assert mapped(address)

    try:
        fork_check(check)
        assert mapped(address)
        assert storage.view("encoder.a").shape == (2, 3)
    finally:
        storage.close()


def remote_election(deployment: str) -> Election:
    """Connect a second public manager to the existing local writer."""
    manager, _, layout, record = manager_inputs(0, 1, deployment)
    topology = Topology(deployment, True, 0, 1, (record,), ())
    sharing = manager.share_plan(topology, fingerprints(layout, 1))
    return manager.elect(sharing)


@pytest.mark.parametrize("sealed", [False, True])
def test_child_releases_listener_wakeup_selector_and_shared_backing(sealed: bool):
    """A public writer's complete resource set disappears only in the child."""
    before = fd_links()
    manager, expected, layout, sharing, election, elections = admitted_singleton()
    storage = manager.allocate(layout, sharing, elections)
    storage.connect_writer()
    if sealed:
        tensors, owned = targets(storage)
        write(storage, tensors)
        storage.seal(final_manifest(expected, tensors, owned))
    remote = remote_election(sharing.deployment_id)
    assert remote.outcome == "remote"
    added = {fd: link for fd, link in fd_links().items() if fd not in before}
    assert any("memfd:vllm-omni-hwm" in link for link in added.values())
    assert any("socket:" in link for link in added.values())

    def check() -> None:
        """Inspect handles before new child resources can reuse their numbers."""
        actual = fd_links()
        assert not {fd: link for fd, link in added.items() if actual.get(fd) == link}
        with pytest.raises(LifecycleError):
            storage.view("encoder.a")
        storage.close()
        election.close()

    try:
        fork_check(check)
        if not sealed:
            assert storage.view("encoder.a").shape == (2, 3)
    finally:
        remote.close()
        storage.close()
        election.close()


def test_last_derived_tensor_releases_private_mapping_after_storage_close():
    """Detached casts keep the actual exporter alive until their final storage dies."""
    import torch

    storage = allocate(Entry("encoder.a"))
    tensor = storage.view("encoder.a")
    address = tensor.data_ptr() // mmap.PAGESIZE * mmap.PAGESIZE
    retained = tensor.as_strided((6,), (1,)).view(torch.uint8).detach()
    storage.close()
    del tensor
    gc.collect()
    assert mapped(address)
    del retained
    gc.collect()
    assert not mapped(address)


def test_closed_owner_is_unregistered_before_an_unrelated_fd_reuses_its_number():
    """An ordinary parent close must remove the old ownership generation."""
    fd = SysApi().create_memfd("fork-closed-owner", mmap.PAGESIZE)
    close_fds((fd,))
    replacement = os.open("/dev/null", os.O_RDONLY | os.O_CLOEXEC)
    try:
        if replacement != fd:
            os.dup2(replacement, fd, inheritable=False)

        def check() -> None:
            """An unrelated descriptor must survive fork cleanup."""
            os.fstat(fd)

        fork_check(check)
        os.fstat(fd)
    finally:
        os.close(replacement)
        if replacement != fd:
            os.close(fd)


def test_partial_handoff_descriptors_close_in_child_and_parent_receipt_survives():
    """Received batches are owned immediately, including incomplete handoffs."""
    import socket

    from vllm_omni.diffusion.weight_management.host.protocol import HandoffReceiver, handoff_packets, send_packet

    source = SysApi().create_memfd("fork-partial-receive", mmap.PAGESIZE)
    left, right = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET | socket.SOCK_CLOEXEC)
    receiver = HandoffReceiver(65)
    packets = handoff_packets("digest", [(f"file{i:03}", source, mmap.PAGESIZE) for i in range(65)])
    send_packet(left, packets[0])
    receiver.receive(right)
    numbers = [fd for _, fd, _ in receiver.files]
    assert len(numbers) == 64 and not receiver.complete

    def check() -> None:
        """Close inherited batch state after one of its old numbers is reused."""
        for fd in numbers:
            with pytest.raises(OSError):
                os.fstat(fd)
        replacement = os.open("/dev/null", os.O_RDONLY | os.O_CLOEXEC)
        if replacement != numbers[0]:
            os.dup2(replacement, numbers[0], inheritable=False)
        receiver.close()
        os.fstat(numbers[0])

    try:
        fork_check(check)
        send_packet(left, packets[1])
        receiver.receive(right)
        assert receiver.complete
        assert all(os.fstat(fd).st_size == mmap.PAGESIZE for _, fd, _ in receiver.files)
    finally:
        receiver.close()
        close_fds((source,))
        left.close()
        right.close()


def test_inherited_socket_gc_cannot_close_a_reused_descriptor():
    """The child hook invalidates the native socket object before its later GC."""
    from vllm_omni.diffusion.weight_management.host import forksafe

    owners = [forksafe.create_socket()]
    number = owners[0].fileno()

    def check() -> None:
        """Collect the stale native object after reusing its old descriptor number."""
        assert owners[0].fileno() == -1
        replacement = os.open("/dev/null", os.O_RDONLY | os.O_CLOEXEC)
        if replacement != number:
            os.dup2(replacement, number, inheritable=False)
        owners.clear()
        gc.collect()
        os.fstat(number)

    try:
        fork_check(check)
        assert owners[0].fileno() == number
    finally:
        forksafe.close_resource(owners[0])


def test_child_cleanup_bypasses_listener_locks_owned_by_a_vanished_thread():
    """Public child operations must check ownership before taking listener locks."""
    import threading

    _, _, _, _, election, _ = admitted_singleton()
    resources = election.take_resources()
    listener = resources.listener
    assert listener is not None
    ready, release = threading.Event(), threading.Event()

    def hold() -> None:
        """Keep a real parent listener lock unavailable to the forked child."""
        with listener._lock:
            ready.set()
            release.wait(20)

    thread = threading.Thread(target=hold)
    thread.start()
    assert ready.wait(2)

    def check() -> None:
        """Fail calls promptly and close without taking the inherited lock."""
        with pytest.raises(LifecycleError):
            listener.publish_handoff("unused", ())
        resources.close()
        assert not any(thread.name == "vllm-omni-hwm-listener" for thread in threading.enumerate())

    try:
        fork_check(check)
    finally:
        release.set()
        thread.join(2)
        resources.close()
        election.close()
    assert not thread.is_alive()


def test_fork_during_timed_receive_does_not_wait_for_the_socket_timeout():
    """A thread waiting for a packet must never own the process fork lock."""
    import threading

    from vllm_omni.diffusion.weight_management.host import forksafe
    from vllm_omni.diffusion.weight_management.host.protocol import make_packet, receive_packet, send_packet

    left, right = forksafe.socket_pair()
    right.settimeout(15)
    ready = threading.Event()
    result = []

    def receive() -> None:
        """Wait in the real protocol receive path while another thread forks."""
        ready.set()
        result.append(receive_packet(right).message["type"])

    thread = threading.Thread(target=receive)
    thread.start()
    assert ready.wait(2)
    try:
        fork_check(lambda: None)
        send_packet(left, make_packet("ABORT", writer_pid=os.getpid(), writer_stage_id=0, reason="test"))
        thread.join(2)
        assert result == ["ABORT"]
    finally:
        forksafe.close_resource(left)
        thread.join(2)
        forksafe.close_resource(right)
    assert not thread.is_alive()


def test_forks_during_listener_accept_and_peer_cleanup_release_all_hwm_sockets():
    """Churn accepted peers while real forks inspect their own surviving handles."""
    import threading

    from vllm_omni.diffusion.weight_management.host import forksafe

    before = fd_links()
    _, _, _, sharing, election, _ = admitted_singleton()
    shared = sharing.set_for(0)
    assert shared is not None
    stop, ready = threading.Event(), threading.Event()

    def churn() -> None:
        """Create and close ordinary HWM peers through the same registry boundary."""
        while not stop.is_set():
            connection = forksafe.create_socket()
            try:
                connection.settimeout(0.2)
                connection.connect(shared.socket_name)
                ready.set()
            except OSError:
                pass
            finally:
                forksafe.close_resource(connection)

    thread = threading.Thread(target=churn)
    thread.start()
    assert ready.wait(2)

    def check() -> None:
        """Every extra socket belongs to HWM and must have been closed by the hook."""
        assert not {fd: link for fd, link in fd_links().items() if fd not in before and "socket:" in link}

    try:
        for _ in range(8):
            fork_check(check)
    finally:
        stop.set()
        thread.join(2)
        election.close()
    assert not thread.is_alive()


def test_election_bind_failure_releases_the_new_socket(monkeypatch):
    import socket
    from unittest.mock import Mock

    before = fd_links()
    monkeypatch.setattr(socket.socket, "bind", Mock(side_effect=RuntimeError("bind failed")))
    with pytest.raises(RuntimeError, match="bind failed"):
        admitted_singleton()
    assert fd_links() == before


def test_add_seals_fault_aborts_before_irreversible_kernel_seals(monkeypatch):
    """The exact seal fault boundary poisons storage and releases protocol owners."""
    from vllm_omni.diffusion.weight_management.errors import FinalizeError

    manager, expected, layout, sharing, election, elections = admitted_singleton()
    from unittest.mock import Mock

    monkeypatch.setattr(manager._sysapi, "seal_file", Mock(side_effect=OSError("seal failed")))
    storage = manager.allocate(layout, sharing, elections)
    try:
        storage.connect_writer()
        tensors, owned = targets(storage)
        write(storage, tensors)
        with pytest.raises(FinalizeError) as caught:
            storage.seal(final_manifest(expected, tensors, owned))
        assert "seal failed" in str(caught.value.__cause__)
        with pytest.raises(LifecycleError):
            storage.view("encoder.a")
    finally:
        storage.close()
        election.close()


def test_waiter_bind_fault_releases_received_handoff_descriptors(monkeypatch):
    """A finalization failure after complete receipt leaves no waiter-owned backing."""
    from vllm_omni.diffusion.weight_management.errors import FinalizeError

    manager, expected, layout, sharing, election, elections = admitted_singleton()
    storage = manager.allocate(layout, sharing, elections)
    storage.connect_writer()
    tensors, owned = targets(storage)
    write(storage, tensors)
    storage.seal(final_manifest(expected, tensors, owned))
    waiter, other_expected, other_layout, record = manager_inputs(0, 1, sharing.deployment_id)
    topology = Topology(sharing.deployment_id, True, 0, 1, (record,), ())
    other_sharing = waiter.share_plan(topology, fingerprints(other_layout, 1))
    other_election = waiter.elect(other_sharing)
    other_elections = Elections(other_election, (other_election.record(),))
    waiter.admit(topology, other_sharing, other_elections, other_layout)
    received = waiter.allocate(other_layout, other_sharing, other_elections)
    try:
        received.connect_writer()
        from unittest.mock import Mock

        monkeypatch.setattr(received, "_adopt_files", Mock(side_effect=OSError("adoption failed")))
        other_tensors, other_owned = targets(received)
        write(received, other_tensors)
        with pytest.raises(FinalizeError) as caught:
            received.seal(final_manifest(other_expected, other_tensors, other_owned))
        assert "adoption failed" in str(caught.value.__cause__)
        with pytest.raises(LifecycleError):
            received.view("encoder.a")
    finally:
        received.close()
        other_election.close()
        storage.close()
        election.close()


def test_repeated_manager_creation_does_not_register_duplicate_fork_hooks(monkeypatch):
    """The first factory installs hooks and subsequent factories reuse them."""
    from tests.diffusion.weight_management.fakes import make_startup_context
    from vllm_omni.diffusion.weight_management.host import HostWeightManagerImpl

    HostWeightManagerImpl(make_startup_context())

    def unexpected(**kwargs: object) -> None:
        """Reject any additional registration after the first manager exists."""
        raise AssertionError("fork hooks registered more than once")

    monkeypatch.setattr(os, "register_at_fork", unexpected)
    HostWeightManagerImpl(make_startup_context())
    HostWeightManagerImpl(make_startup_context())


def test_retained_close_error_does_not_keep_mapping_after_last_tensor_release():
    """A BufferError traceback must not become an additional buffer exporter."""
    import torch

    api = SysApi()
    fd = api.create_memfd("fork-close-traceback", mmap.PAGESIZE)
    mapping = api.map_file(fd, mmap.PAGESIZE, read_only=False)
    retained = torch.frombuffer(mapping.buffer, dtype=torch.uint8).detach()
    address = retained.data_ptr()
    try:
        with pytest.raises(BufferError) as caught:
            mapping.close()
        assert mapped(address)
        del retained
        gc.collect()
        assert isinstance(caught.value, BufferError)
        assert not mapped(address)
    finally:
        try:
            mapping.close()
        except BufferError:
            pass
        close_fds((fd,))
