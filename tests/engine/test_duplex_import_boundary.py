# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
REPO_ROOT = Path(__file__).resolve().parents[2]


def _assert_isolated_import_succeeds(script: str) -> None:
    # These tests validate Python import/package boundaries and do not use a
    # GPU. Other tests in the combined entrypoints/engine suite may temporarily
    # configure only one of the CUDA/ROCm visibility variables. Do not let an
    # unrelated, inconsistent device-selection environment prevent the child
    # interpreter from reaching the boundary assertion.
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["HIP_VISIBLE_DEVICES"] = ""
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        # The CLI probe imports the whole vllm + benchmark graph; on a loaded
        # shared host that alone can take over a minute.
        timeout=180,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_isolated_import_ignores_conflicting_gpu_visibility(monkeypatch: pytest.MonkeyPatch) -> None:
    """Import-boundary checks must not depend on GPU state leaked by prior tests."""
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")

    _assert_isolated_import_succeeds("""
import os

assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
assert os.environ["HIP_VISIBLE_DEVICES"] == ""
""")


def test_api_server_defers_realtime_connection_import() -> None:
    _assert_isolated_import_succeeds("""
import sys

import vllm_omni.entrypoints.openai.api_server

assert "vllm_omni.entrypoints.openai.realtime.connection" not in sys.modules
from vllm_omni.entrypoints.openai.realtime import OpenAIFullDuplexConnection
from vllm_omni.entrypoints.openai.realtime import connection

assert OpenAIFullDuplexConnection is connection.OpenAIFullDuplexConnection
""")


def test_turn_based_stack_has_no_duplex_vocabulary() -> None:
    # The generic bases and the turn-based siblings (AsyncOmni / AsyncOmniEngine /
    # Orchestrator) carry no duplex code: importing them must not load the
    # engine-side duplex package, the model plugins or the client library.
    _assert_isolated_import_succeeds("""
import sys

import vllm_omni.engine.async_omni_engine
import vllm_omni.engine.omni_engine_base
import vllm_omni.engine.orchestrator
import vllm_omni.entrypoints.async_omni
import vllm_omni.entrypoints.async_omni_base

forbidden_prefixes = (
    "vllm_omni.engine.duplex",
    "vllm_omni.engine.duplex_omni_engine",
    "vllm_omni.engine.duplex_orchestrator",
    "vllm_omni.entrypoints.duplex",
    "vllm_omni.entrypoints.duplex_omni",
    "vllm_omni.clients",
    "vllm_omni.model_executor.common.duplex",
    "vllm_omni.model_executor.models.minicpmo_4_5.duplex",
    "vllm_omni.model_executor.models.nemotron_voicechat.duplex",
    "vllm_omni.model_executor.models.personaplex.duplex",
    "vllm_omni.model_executor.models.sage_interaction.duplex",
)
loaded = sorted(
    name
    for name in sys.modules
    if any(name == prefix or name.startswith(prefix + ".") for prefix in forbidden_prefixes)
)
if loaded:
    raise SystemExit("turn-based imports loaded duplex modules: " + ", ".join(loaded))
""")


def test_duplex_stack_loads_the_framework_but_not_the_model_plugins() -> None:
    # The duplex siblings import the engine-side duplex framework eagerly;
    # model plugins still load only through PipelineConfig.duplex_plugin, and
    # the client-side package never enters the server import graph.
    _assert_isolated_import_succeeds("""
import sys

import vllm_omni.engine.duplex_omni_engine
import vllm_omni.engine.duplex_orchestrator
import vllm_omni.entrypoints.duplex_omni
import vllm_omni.entrypoints.duplex.serving

expected_eager = (
    "vllm_omni.engine.duplex.commands",
    "vllm_omni.engine.duplex.events",
    "vllm_omni.engine.duplex.session.engine_session",
    "vllm_omni.engine.duplex.session.manager",
    "vllm_omni.engine.duplex.plugin",
)
missing = sorted(name for name in expected_eager if name not in sys.modules)
if missing:
    raise SystemExit("duplex framework modules not imported eagerly: " + ", ".join(missing))

forbidden_prefixes = (
    "vllm_omni.clients",
    "vllm_omni.model_executor.common.duplex",
    "vllm_omni.model_executor.models.minicpmo_4_5.duplex",
    "vllm_omni.model_executor.models.nemotron_voicechat.duplex",
    "vllm_omni.model_executor.models.personaplex.duplex",
    "vllm_omni.model_executor.models.sage_interaction.duplex",
    "vllm_omni.model_executor.models.response_judge",
    "vllm_omni.engine.duplex.response_judge",
)
loaded = sorted(
    name
    for name in sys.modules
    if any(name == prefix or name.startswith(prefix + ".") for prefix in forbidden_prefixes)
)
if loaded:
    raise SystemExit("duplex imports loaded plugin-only or client modules: " + ", ".join(loaded))
""")


def test_cli_import_graph_stays_clear_of_the_client_package() -> None:
    # `vllm-omni serve` imports the CLI package, whose __init__ eagerly pulls
    # in the benchmark patch module and every benchmark subcommand. None of
    # that may drag the client-side vllm_omni.clients package into the server
    # process; the benchmark runtime imports it lazily at execution time.
    _assert_isolated_import_succeeds("""
import sys

import vllm_omni.entrypoints.cli.main

loaded = sorted(
    name
    for name in sys.modules
    if name == "vllm_omni.clients" or name.startswith("vllm_omni.clients.")
)
if loaded:
    raise SystemExit("CLI import graph loaded the client package: " + ", ".join(loaded))
""")


def test_client_package_stays_clear_of_the_server_import_graph() -> None:
    # vllm_omni.clients.duplex advertises a lightweight dependency set
    # (pybase64 + websockets). Importing it and exercising the code paths
    # that previously reached into the server tree (timing_summary once
    # imported vllm_omni.metrics, dragging in prometheus_client) must not
    # load any vllm_omni module outside the client package.
    _assert_isolated_import_succeeds("""
import base64
import sys

import vllm_omni  # the package __init__ loads its own baseline graph

baseline = set(sys.modules)

from vllm_omni.clients.duplex import EventCollector
from vllm_omni.clients.realtime import RealtimeDuplexClient
from vllm_omni.clients.video_stacking import unit_subframe_offsets

assert unit_subframe_offsets(1) == []
collector = RealtimeDuplexClient("ws://unused").events
assert isinstance(collector, EventCollector)
chunk = base64.b64encode(b"\\x00\\x00" * 2400).decode("ascii")
collector.add({"type": "response.created", "response_id": "r1"}, received_at_s=1.0)
collector.add({"type": "response.output_audio.delta", "response_id": "r1", "delta": chunk}, received_at_s=1.1)
collector.add({"type": "response.output_audio.delta", "response_id": "r1", "delta": chunk}, received_at_s=1.2)
summary = collector.timing_summary(after_s=0.0, response_id="r1")
if "audio_output" not in summary or "request_metrics" not in summary:
    raise SystemExit("timing_summary produced no audio_output/request_metrics sections")

added = sorted(
    name
    for name in set(sys.modules) - baseline
    if name.startswith("vllm_omni.") and not name.startswith("vllm_omni.clients")
)
if added:
    raise SystemExit("the client package pulled in server modules: " + ", ".join(added))
""")


def test_response_judge_module_loads_no_model_code() -> None:
    # The response judge's logic and configuration live in engine/duplex;
    # its model classes stay under model_executor and are loaded lazily by
    # the registry. Importing the judge module must not pull them in.
    _assert_isolated_import_succeeds("""
import sys

import vllm_omni  # the package __init__ loads its own baseline graph

baseline = set(sys.modules)

import vllm_omni.engine.duplex.response_judge

added = sorted(
    name
    for name in set(sys.modules) - baseline
    if name.startswith(("vllm_omni.model_executor", "vllm.model_executor"))
)
if added:
    raise SystemExit("the response judge module pulled in model code: " + ", ".join(added))
""")


def test_stable_duplex_contract_boundaries() -> None:
    # These schema/module-location assertions do not depend on import order.
    # Check them together instead of importing the serving stack in three children.
    _assert_isolated_import_succeeds("""
import importlib.util
import dataclasses

from vllm_omni.engine import messages
from vllm_omni.outputs import OmniRequestOutput

legacy_modules = (
    "vllm_omni.engine.duplex_contracts",
    "vllm_omni.engine.duplex_lease",
    "vllm_omni.engine.resumable",
)
present = [name for name in legacy_modules if importlib.util.find_spec(name) is not None]
if present:
    raise SystemExit("stable duplex modules still exist: " + ", ".join(present))

duplex_exports = sorted(name for name in vars(messages) if name.startswith("Duplex"))
if duplex_exports:
    raise SystemExit("stable messages still expose duplex contracts: " + ", ".join(duplex_exports))

fields = {field.name for field in dataclasses.fields(OmniRequestOutput)}
if "duplex_output_decision" in fields:
    raise SystemExit("stable output declares duplex_output_decision")

if importlib.util.find_spec("vllm_omni.model_executor.duplex_sampling") is None:
    raise SystemExit("model_executor duplex_sampling helper module is missing")
""")
    assert not (REPO_ROOT / "vllm_omni" / "experimental" / "fullduplex" / "model_executor.py").exists()


def test_runtime_package_does_not_bundle_the_browser_demo() -> None:
    assert not (REPO_ROOT / "vllm_omni" / "experimental" / "fullduplex" / "web").exists()


def test_engine_duplex_uses_canonical_contract_module_names() -> None:
    engine_dir = REPO_ROOT / "vllm_omni" / "engine" / "duplex"
    core_dir = REPO_ROOT / "vllm_omni" / "experimental" / "fullduplex" / "core"

    for name in (
        "commands.py",
        "contracts.py",
        "events.py",
        "messages.py",
        "plugin.py",
        "intermediate.py",
    ):
        assert (engine_dir / name).is_file()
    # one session and everything that runs it lives in the session subpackage
    for name in (
        "__init__.py",
        "engine_session.py",
        "manager.py",
        "runner.py",
        "context.py",
        "emitter.py",
        "model_channel.py",
        "control.py",
        "append_task.py",
        "helpers.py",
        "lease.py",
    ):
        assert (engine_dir / "session" / name).is_file()
    assert not (engine_dir / "session.py").exists()
    for removed in ("control_plane.py", "control_client.py", "runtime.py"):
        assert not (engine_dir / removed).exists()
    # the duplex_ prefix is dropped inside the duplex package
    assert not (engine_dir / "duplex_session.py").exists()
    assert not (engine_dir / "duplex_lease.py").exists()
    assert not (engine_dir / "duplex_types.py").exists()
    # the experimental package retains only the joyvl framework; stale
    # __pycache__ leftovers may exist, so assert on source files, not the dir
    old_engine_dir = REPO_ROOT / "vllm_omni" / "experimental" / "fullduplex" / "engine"
    assert not list(old_engine_dir.glob("*.py"))
    old_personaplex_dir = REPO_ROOT / "vllm_omni" / "experimental" / "fullduplex" / "personaplex"
    assert not list(old_personaplex_dir.glob("**/*.py"))
    assert not (core_dir / "identity.py").exists()
