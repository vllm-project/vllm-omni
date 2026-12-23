# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Tests for the vLive browser demo: its control loop in Node.js and the whole page in Chromium."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from vllm_omni.engine.duplex.config import DuplexSessionConfig
from vllm_omni.engine.duplex.realtime_commands import translate_realtime_command

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.example]

TESTS = Path(__file__).resolve().parent


def _node() -> str:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for the vLive browser demo tests")
    assert node is not None
    return node


@pytest.mark.parametrize("script", ["vlive_web_agent.mjs", "vlive_web_form.mjs", "vlive_web_steps.mjs"])
def test_vlive_web_agent(script):
    subprocess.run([_node(), "--test", str(TESTS / script)], check=True, timeout=60)


@pytest.mark.parametrize(
    ("module", "task", "tools"),
    [("screen.mjs", "squares", ["click", "wait"]), ("form.mjs", "form", ["click", "type_text", "wait"])],
)
def test_vlive_web_session_update_is_a_valid_duplex_session(module, task, tools):
    app = TESTS.parents[1] / "apps/vlive/web"
    agent, screen = (json.dumps((app / name).as_uri()) for name in ("agent.mjs", module))
    script = (
        f"Promise.all([import({agent}), import({screen})])"
        f".then(([m, s]) => console.log(JSON.stringify(m.sessionUpdate('qwen', 16000, s.{task}))))"
    )
    result = subprocess.run([_node(), "-e", script], check=True, capture_output=True, text=True, timeout=10)
    message = json.loads(result.stdout)
    command = translate_realtime_command(message)
    config = DuplexSessionConfig.from_realtime(command.patch)
    assert command.patch == message["session"]
    assert config.modalities == ["text"]
    assert config.overlap_policy == "barge_in_on_speech"
    assert config.extra_body["auto_response"] is False
    assert config.extra_body["realtime_turn_detection"]["type"] == "server_vad"
    assert [tool["name"] for tool in config.extra_body["realtime_tools"]] == tools


def test_vlive_web_page():
    node = _node()
    checks = (
        "const { chromium } = require('playwright');"
        "require('node:fs').accessSync(process.env.CHROMIUM_EXECUTABLE_PATH || chromium.executablePath());"
    )
    if subprocess.run([node, "-e", checks], cwd=TESTS, capture_output=True).returncode:
        pytest.skip("Install Node playwright and Chromium (or set CHROMIUM_EXECUTABLE_PATH)")
    subprocess.run([node, "--test", str(TESTS / "vlive_web_page.cjs")], check=True, timeout=120)
