# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Small operating-system boundary for Linux host observations."""

from __future__ import annotations

import os
import socket
from pathlib import Path

F_ADD_SEALS = 1033
F_SEAL_SEAL = 0x0001
F_SEAL_SHRINK = 0x0002
F_SEAL_GROW = 0x0004
F_SEAL_WRITE = 0x0008
REQUIRED_SEALS = F_SEAL_SEAL | F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE


class SysApi:
    """Read the current process through a replaceable proc filesystem root."""

    def __init__(self, *, proc_root: Path = Path("/proc")) -> None:
        """Use proc_root for proc observations without opening files."""
        self.proc_root = proc_root

    def read_text(self, path: Path) -> str:
        """Read one kernel text file."""
        return path.read_text(encoding="utf-8")

    def identity(self, path: Path) -> tuple[int, int]:
        """Return the device/inode identity, following namespace links."""
        stat = path.stat()
        return stat.st_dev, stat.st_ino

    def euid(self) -> int:
        """Return this process's effective user ID."""
        return os.geteuid()

    def pid(self) -> int:
        """Return this process's current PID."""
        return os.getpid()

    def hostname(self) -> str:
        """Return the diagnostic hostname."""
        return socket.gethostname()

    def probe_memfd(self) -> None:
        """Verify sealing support and close the ephemeral descriptor on every path."""
        import fcntl

        fd = os.memfd_create("vllm-omni-hwm-probe", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
        try:
            fcntl.fcntl(fd, getattr(fcntl, "F_ADD_SEALS", F_ADD_SEALS), REQUIRED_SEALS)
        finally:
            os.close(fd)
