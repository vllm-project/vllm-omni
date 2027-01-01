# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Check distributed-port leases before parallel model workers start listening."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def test_master_port_is_locked_before_model_startup(diffusion_master_port: int) -> None:
    """Another process cannot lease the test's port during the startup gap."""
    assert os.environ["MASTER_PORT"] == str(diffusion_master_port)
    owner = getattr(os, "getuid", lambda: 0)()
    lock_path = Path(tempfile.gettempdir()) / f"vllm-omni-test-port-{owner}-{diffusion_master_port}.lock"
    script = (
        "import sys\nfrom filelock import FileLock, Timeout\n"
        "try:\n FileLock(sys.argv[1]).acquire(timeout=0)\n"
        "except Timeout:\n sys.exit(73)\n"
    )
    result = subprocess.run([sys.executable, "-c", script, str(lock_path)], timeout=15, check=False)
    assert result.returncode == 73


def test_master_port_replaces_inherited_setting(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A worker must not reuse an inherited master-port setting from another model."""
    monkeypatch.setenv("MASTER_PORT", "invalid-inherited-port")
    port = request.getfixturevalue("diffusion_master_port")
    assert 0 < port < 65536
    assert os.environ["MASTER_PORT"] == str(port)
