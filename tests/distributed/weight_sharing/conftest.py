# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import functools
import importlib

import pytest

from tests.distributed.weight_sharing.helpers import load_weight_sharing


@functools.cache
def _pidfd_getfd_allowed() -> bool:
    """Probe the seccomp/capability gate that expandable-segment CUDA IPC hits."""
    import ctypes
    import errno
    import os

    libc = ctypes.CDLL(None, use_errno=True)
    if not hasattr(libc, "pidfd_getfd"):
        return True  # glibc < 2.36 has no wrapper; let the tests decide.
    try:
        pidfd = os.pidfd_open(os.getpid())
    except OSError as exc:
        return exc.errno not in (errno.EPERM, errno.EACCES, errno.ENOSYS)
    try:
        fd = libc.pidfd_getfd(pidfd, 0, 0)
    finally:
        os.close(pidfd)
    if fd < 0:
        return ctypes.get_errno() not in (errno.EPERM, errno.EACCES, errno.ENOSYS)
    os.close(fd)
    return True


@pytest.fixture(scope="session")
def weight_sharing():
    return load_weight_sharing()


@pytest.fixture
def contracts(weight_sharing):
    return importlib.import_module(f"{weight_sharing.__name__}.contracts")


@pytest.fixture(
    params=[
        pytest.param(False, id="native"),
        # HIP rejects expandable-segment IPC imports with hipErrorInvalidValue.
        pytest.param(True, id="expandable", marks=pytest.mark.nvidia_only),
    ]
)
def ipc_allocator(request, monkeypatch):
    # Set before spawning: each CUDA worker initializes its own allocator.
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    monkeypatch.setenv("PYTORCH_ALLOC_CONF", f"backend:native,expandable_segments:{request.param}")
    monkeypatch.setenv("TORCH_CUDA_EXPANDABLE_SEGMENTS_IPC", "1")
    if request.param and not _pidfd_getfd_allowed():
        pytest.skip("expandable-segments CUDA IPC needs pidfd_getfd")
    return request.param
