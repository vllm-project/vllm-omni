# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Tests for the realtime agent test bench: its control loop in Node.js and the whole page in Chromium."""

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
    # Older versions lack mock timers, or fail in them when the page clears a timer that isn't set.
    checks = "require('node:test').mock.timers.enable({ apis: ['setTimeout'] }); clearTimeout(null);"
    if node is None or subprocess.run([node, "-e", checks], capture_output=True).returncode:
        pytest.skip("The realtime agent test bench needs a recent Node.js (20.18 or 22 LTS)")
    assert node is not None
    return node


@pytest.mark.parametrize(
    "script", ["realtime_agent_web_agent.mjs", "realtime_agent_web_form.mjs", "realtime_agent_web_steps.mjs"]
)
def test_realtime_agent_web_agent(script):
    subprocess.run([_node(), "--test", str(TESTS / script)], check=True, timeout=60)


@pytest.mark.parametrize(
    ("module", "task", "tools"),
    [("screen.mjs", "squares", ["click", "wait"]), ("form.mjs", "form", ["click", "type_text", "wait"])],
)
def test_realtime_agent_web_session_update_is_a_valid_duplex_session(module, task, tools):
    app = TESTS.parents[1] / "examples/online_serving/realtime_agent_web"
    model, screen = (json.dumps((app / name).as_uri()) for name in ("qwen3_omni.mjs", module))
    script = (
        f"Promise.all([import({model}), import({screen})])"
        f".then(([m, s]) => console.log(JSON.stringify(m.qwen3Omni.session('qwen', 16000, s.{task}))))"
    )
    result = subprocess.run([_node(), "-e", script], check=True, capture_output=True, text=True, timeout=10)
    session = json.loads(result.stdout)
    command = translate_realtime_command({"type": "session.update", "session": session})
    config = DuplexSessionConfig.from_realtime(command.patch)
    assert command.patch == session
    assert config.modalities == ["text"]
    assert config.overlap_policy == "barge_in_on_speech"
    assert config.extra_body["auto_response"] is False
    assert config.extra_body["realtime_turn_detection"]["type"] == "server_vad"
    assert [tool["name"] for tool in config.extra_body["realtime_tools"]] == tools


def test_realtime_agent_web_page():
    node = _node()
    checks = (
        "const { chromium } = require('playwright');"
        "require('node:fs').accessSync(process.env.CHROMIUM_EXECUTABLE_PATH || chromium.executablePath());"
    )
    if subprocess.run([node, "-e", checks], cwd=TESTS, capture_output=True).returncode:
        pytest.skip("Install Node playwright and Chromium (or set CHROMIUM_EXECUTABLE_PATH)")
    subprocess.run([node, "--test", str(TESTS / "realtime_agent_web_page.cjs")], check=True, timeout=120)
