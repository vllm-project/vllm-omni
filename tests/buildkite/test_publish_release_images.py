# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
import os
import subprocess
from pathlib import Path

import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def registry_commands(tmp_path, monkeypatch):
    trace = tmp_path / "commands.jsonl"
    stub = tmp_path / "stub"
    stub.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "name = Path(sys.argv[0]).name\n"
        "with open(os.environ['COMMAND_TRACE'], 'a') as log:\n"
        "    log.write(json.dumps([name, *sys.argv[1:]]) + '\\n')\n"
        "if name == 'aws': print('test-token')\n"
        "if name == 'buildkite-agent': print('0.34.0')\n"
        "if name == 'curl':\n"
        "    if 'POST' in sys.argv: print(json.dumps({'access_token': 'test-token'}))\n"
        "    elif 'DELETE' in sys.argv: print('\\n204')\n"
        "    else:\n"
        "        tags = [{'name': f'{prefix}{i:04}', 'last_updated': f'2026-12-{i+1:02}'}\n"
        "                for prefix in ('nightly-', 'cu135-nightly-') for i in range(16)]\n"
        "        print(json.dumps({'results': tags if 'page=1&' in sys.argv[-1] else []}))\n"
    )
    stub.chmod(0o755)
    for name in ("docker", "aws", "buildkite-agent", "curl", "sleep"):
        (tmp_path / name).symlink_to(stub)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("COMMAND_TRACE", str(trace))
    monkeypatch.setenv("BUILDKITE_COMMIT", "abcdef123456")
    monkeypatch.setenv("RELEASE_DOCKERHUB_TOKEN", "test-token")
    monkeypatch.setenv("DOCKERHUB_USERNAME", "test-user")
    return trace


@pytest.mark.parametrize(
    "mode,variant,repo,tag,source_suffix,architectures",
    [
        ("nightly", "", "vllm/vllm-omni", "nightly", "", ["x86_64", "aarch64"]),
        ("nightly", "cu135", "vllm/vllm-omni", "cu135-nightly", "-cu135", ["x86_64", "aarch64"]),
        ("nightly", "xpu", "vllm/vllm-omni-xpu", "nightly", "-xpu", []),
        ("release", "", "vllm/vllm-omni", "latest", "", ["x86_64", "aarch64"]),
    ],
)
def test_publish_images(registry_commands, mode, variant, repo, tag, source_suffix, architectures):
    subprocess.run(
        ["bash", str(ROOT / ".buildkite/release/scripts/publish-release-images.sh"), mode, variant], check=True
    )
    commands = [json.loads(line) for line in registry_commands.read_text().splitlines()]
    pulls = [args[2] for args in commands if args[:2] == ["docker", "pull"]]
    sources = [
        f"public.ecr.aws/q9t5s3a7/vllm-omni-release-repo:abcdef123456-{arch}{source_suffix}" for arch in architectures
    ]
    assert pulls == (sources or ["public.ecr.aws/q9t5s3a7/vllm-omni-release-repo:abcdef123456-xpu"])
    if architectures:
        manifests = [args for args in commands if args[:3] == ["docker", "manifest", "create"]]
        expected_tags = [tag, f"{tag}-abcdef123456"] if mode == "nightly" else ["latest", "v0.34.0"]
        assert [args[3] for args in manifests] == [f"{repo}:{value}" for value in expected_tags]
        for args in manifests:
            arch_base = tag if mode == "nightly" else args[3].split(":", 1)[1]
            assert args[4:] == [f"{repo}:{arch_base}-{arch}" for arch in architectures]
    else:
        assert ["docker", "push", f"{repo}:{tag}-abcdef123456"] in commands
        assert not any(args[:2] == ["docker", "manifest"] for args in commands)


def test_cu135_release_is_rejected(registry_commands):
    result = subprocess.run(
        ["bash", str(ROOT / ".buildkite/release/scripts/publish-release-images.sh"), "release", "cu135"],
        check=False,
    )
    assert result.returncode == 2
    commands = [json.loads(line) for line in registry_commands.read_text().splitlines()]
    assert not any(args[0] == "docker" for args in commands)


@pytest.mark.parametrize("prefix", ["nightly-", "cu135-nightly-"])
def test_cleanup_keeps_tag_families_separate(registry_commands, prefix):
    subprocess.run(
        ["bash", str(ROOT / ".buildkite/release/scripts/cleanup-nightly-builds.sh"), "vllm/vllm-omni", prefix],
        check=True,
    )
    commands = [json.loads(line) for line in registry_commands.read_text().splitlines()]
    deletions = [args[-1].rsplit("/", 1)[1] for args in commands if args[0] == "curl" and "DELETE" in args]
    assert set(deletions) == {f"{prefix}0000", f"{prefix}0001"}
