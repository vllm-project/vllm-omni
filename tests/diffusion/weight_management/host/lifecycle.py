# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Helpers to check host resource lifetimes across Python forks."""

import os
import select
import signal
import traceback
from collections.abc import Callable
from pathlib import Path

import pytest


def fork_check(check: Callable[[], None]) -> None:
    """Run assertions in a bounded child without executing inherited exit handlers."""
    read_end, write_end = os.pipe2(os.O_CLOEXEC)
    pid = os.fork()
    if pid == 0:
        os.close(read_end)
        try:
            check()
        except BaseException:
            os.write(write_end, traceback.format_exc().encode()[:4000])
            os._exit(1)
        os.write(write_end, b"ok")
        os._exit(0)
    os.close(write_end)
    try:
        if not select.select([read_end], [], [], 10)[0]:
            os.kill(pid, signal.SIGKILL)
            pytest.fail("fork child did not complete within 10 seconds")
        result = os.read(read_end, 16384)
    finally:
        os.close(read_end)
        _, status = os.waitpid(pid, 0)
    assert status == 0, result.decode()
    assert result == b"ok"


def fd_links() -> dict[int, str]:
    """Read actual live descriptor links, excluding the proc directory iterator."""
    result = {}
    for entry in Path("/proc/self/fd").iterdir():
        try:
            result[int(entry.name)] = os.readlink(entry)
        except FileNotFoundError:
            pass
    return result


def mapped(address: int) -> bool:
    """Check whether an address has backing without dereferencing a DONTFORK hole."""
    return any(
        int(bounds[0], 16) <= address < int(bounds[1], 16)
        for line in Path("/proc/self/maps").read_text().splitlines()
        for bounds in (line.split()[0].split("-"),)
    )
