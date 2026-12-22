# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Check that the launchers only parameterize the upstream CLI."""

import subprocess
from pathlib import Path

import pytest

pytestmark = [pytest.mark.cpu, pytest.mark.core_model]
ROOT = Path(__file__).resolve().parents[3]
LIVE = ROOT / "apps/vlive"


def launch(tmp_path: Path, launcher="backend.sh", **overrides):
    deploy = LIVE / "backends" / "single_model" / "deploy"
    cli = tmp_path / "vllm"
    cli.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    cli.chmod(0o700)
    env = {"PATH": f"{tmp_path}:/bin:/usr/bin", "MODEL": "/models/test with spaces", **overrides}
    return subprocess.run(
        ["bash", str(deploy / launcher), "--served-model-name", "test model"],
        check=False,
        env=env,
        cwd=tmp_path,
        text=True,
        capture_output=True,
    )


def test_mac_launcher_can_open_while_services_are_offline(tmp_path: Path):
    """No macOS permissions, server or actual launch needed."""
    home = tmp_path / "home"
    (home / "Applications/vLive.app").mkdir(parents=True)
    (home / "Library/Logs/vLive").mkdir(parents=True)
    for name, command in {
        "codesign": "exit 0",
        "plutil": "echo org.vllm.vlive.prototype",
        "pgrep": "exit 1",
        "curl": "exit 1",
        "open": """printf '%s\\n' "$@"
while [ "$#" -gt 0 ]; do
    if [ "$1" = "--stdout" ]; then echo '{"event":"idle"}' > "$2"; exit 0; fi
    shift
done
exit 1""",
    }.items():
        stub = tmp_path / name
        stub.write_text("#!/bin/sh\n" + command + "\n")
        stub.chmod(0o700)

    root = tmp_path / "repo/apps/vlive"
    (root / "client").mkdir(parents=True)
    script = root / "run.sh"
    script.write_bytes((LIVE / "run.sh").read_bytes())
    build = tmp_path / "repo/.local_private/vlive"
    build.mkdir(parents=True)
    (build / "apple-development.sha1").write_text("A" * 40)
    run = subprocess.run(
        ["bash", str(script)],
        env={
            "HOME": str(home),
            "PATH": f"{tmp_path}:/usr/bin:/bin",
            "VLIVE_STREAM_PORT": "18635",
            "VLIVE_MODEL_LABEL": "Example Model",
        },
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert run.returncode == 0, run.stderr
    assert "VLIVE_STREAM_PORT=18635" in run.stdout.splitlines()
    assert "VLIVE_MODEL_LABEL=Example Model" in run.stdout.splitlines()


def test_configurable_chat_backend(tmp_path: Path):
    template = tmp_path / "my template.jinja"
    template.write_text("{{ messages }}")
    env = dict(
        MODEL="org/compatible",
        VLIVE_MODEL_NAME="custom model",
        VLIVE_CHAT_TEMPLATE=str(template),
        VLIVE_MODEL_PORT="9101",
        VLIVE_TOOL_PARSER="other_parser",
        VLIVE_MAX_NUM_SEQS="4",
    )
    run = launch(tmp_path, "backend.sh", **env)
    assert run.returncode == 0, run.stderr
    args = run.stdout.splitlines()
    assert args[:4] == ["serve", "org/compatible", "--served-model-name", "custom model"]
    assert args[args.index("--port") + 1] == "9101"
    assert args[args.index("--chat-template") + 1] == str(template)
    assert args[args.index("--tool-call-parser") + 1] == "other_parser"
    assert args[args.index("--max-num-seqs") + 1] == "4"
    assert args[-2:] == ["--served-model-name", "test model"]
    for bad in ("0", "70000", "not-a-port"):
        assert launch(tmp_path, "backend.sh", VLIVE_MODEL_PORT=bad).returncode != 0
    assert launch(tmp_path, "backend.sh", VLIVE_CHAT_TEMPLATE="missing").returncode != 0
