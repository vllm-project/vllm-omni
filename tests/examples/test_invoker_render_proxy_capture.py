# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_invoker_render_browser_proxy_capture():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is required for browser protocol tests")
    assert node is not None
    subprocess.run(
        [node, "--test", str(Path(__file__).with_suffix(".mjs"))],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
