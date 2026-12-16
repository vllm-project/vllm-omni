# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Browser tests for the Gradio video player's keyboard and touch camera controls."""

import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.example]


def test_streaming_video_camera_browser():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for the Gradio camera browser test")
    assert node is not None
    tests = Path(__file__).resolve().parent
    checks = (
        "const fs = require('node:fs');"
        "const { chromium } = require('playwright');"
        "require('faye-websocket');"
        "fs.accessSync(process.env.CHROMIUM_EXECUTABLE_PATH || chromium.executablePath(), fs.constants.X_OK);"
    )
    if subprocess.run([node, "-e", checks], cwd=tests, capture_output=True).returncode:
        pytest.skip("Install Node playwright and faye-websocket, plus Chromium (or set CHROMIUM_EXECUTABLE_PATH)")
    subprocess.run([node, "--test", str(Path(__file__).with_suffix(".cjs"))], check=True, timeout=120)
