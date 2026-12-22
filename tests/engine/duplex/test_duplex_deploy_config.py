# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Focused tests for typed deployment-only runtime configuration."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from tests.helpers.stage_config import get_deploy_duplex_max_sessions
from vllm_omni.config.stage_config import (
    DuplexSessionRuntimeConfig,
    load_deploy_config,
)
from vllm_omni.engine.duplex.replica_placement import DuplexReplicaPlacement

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_model_custom_options_round_trip_through_deploy_yaml(tmp_path):
    deploy_path = tmp_path / "deploy.yaml"
    deploy_path.write_text(
        "duplex_session:\n  model_custom_options:\n    history_policy: incremental\nstages: []\n",
        encoding="utf-8",
    )
    config = load_deploy_config(deploy_path).duplex_session
    assert config.model_custom_options == {"history_policy": "incremental"}


def test_model_custom_options_requires_mapping():
    with pytest.raises(ValueError, match="model_custom_options"):
        DuplexSessionRuntimeConfig(model_custom_options=[])


def test_duplex_session_runtime_defaults_are_typed_and_immutable(tmp_path) -> None:
    deploy_path = tmp_path / "duplex.yaml"
    deploy_path.write_text("duplex_session: {}\nstages: []\n", encoding="utf-8")

    deploy = load_deploy_config(deploy_path)

    assert isinstance(deploy.duplex_session, DuplexSessionRuntimeConfig)
    assert deploy.duplex_session.idle_ttl_s == 300.0
    assert deploy.duplex_session.disconnect_grace_s == 30.0
    assert deploy.duplex_session.reaper_interval_s == 5.0
    assert deploy.duplex_session.resume_replay_ttl_s == 60.0
    assert deploy.duplex_session.resume_replay_max_bytes_per_session == 8 * 1024 * 1024
    assert deploy.duplex_session.max_pending_input_bytes_per_session == 16 * 1024 * 1024
    assert deploy.duplex_session.max_pending_turns_per_session == 4
    assert deploy.duplex_session.max_sessions == 1
    assert deploy.duplex_session.replica_policy == "legacy"
    assert deploy.duplex_session.max_sessions_per_replica is None
    assert deploy.duplex_session.replica_groups is None
    assert deploy.duplex_session.worker_max_sessions == 1
    assert deploy.duplex_session.completed_append_cache_size == 256
    assert deploy.duplex_session.default_turn_detection is None
    assert deploy.duplex_session.history_ms_per_token is None
    assert deploy.duplex_session.server_vad_model_path is None
    with pytest.raises(FrozenInstanceError):
        deploy.duplex_session.idle_ttl_s = 1.0  # type: ignore[misc]


def test_qwen_duplex_defaults_to_semantic_vad_and_token_rate_calibration() -> None:
    deploy_path = Path(__file__).parents[3] / "vllm_omni/deploy/qwen3_omni_duplex.yaml"

    deploy = load_deploy_config(deploy_path)

    assert deploy.duplex_session.default_turn_detection == {"type": "semantic_vad", "eagerness": "high"}
    assert deploy.duplex_session.history_ms_per_token == 383
    assert deploy.duplex_session.history_calibration_timeout_ms == 1000
    assert deploy.duplex_session.history_asr_url is None


@pytest.mark.parametrize(
    ("override", "expected"),
    [
        ("", {"type": "semantic_vad", "eagerness": "high"}),
        ("default_turn_detection: null", None),
        ("default_turn_detection: {type: server_vad}", {"type": "server_vad"}),
    ],
)
def test_qwen_vad_overlay(tmp_path, override, expected) -> None:
    base = Path(__file__).parents[3] / "vllm_omni/deploy/qwen3_omni_duplex.yaml"
    overlay = tmp_path / "local.yaml"
    overlay.write_text(
        f"base_config: {base.as_posix()}\nduplex_session:\n"
        "  server_vad_model_path: /silero.onnx\n  semantic_vad_model_path: /smart-turn.onnx\n"
        f"  {override}\n",
        encoding="utf-8",
    )
    session = load_deploy_config(overlay).duplex_session
    assert session.server_vad_model_path == "/silero.onnx"
    assert session.default_turn_detection == expected
    assert session.history_ms_per_token == 383


@pytest.mark.parametrize(
    ("override", "rate", "timeout", "asr_url"),
    [
        ("history_ms_per_token: null", None, 1000, None),
        ("history_ms_per_token: 260\n  history_calibration_timeout_ms: 750", 260, 750, None),
        ("history_asr_url: http://localhost/asr\n  history_asr_model: asr", None, 1000, "http://localhost/asr"),
    ],
)
def test_qwen_history_calibration_overlay(tmp_path, override, rate, timeout, asr_url) -> None:
    base = Path(__file__).parents[3] / "vllm_omni/deploy/qwen3_omni_duplex.yaml"
    overlay = tmp_path / "history.yaml"
    overlay.write_text(f"base_config: {base.as_posix()}\nduplex_session:\n  {override}\n", encoding="utf-8")

    session = load_deploy_config(overlay).duplex_session
    assert session.history_ms_per_token == rate
    assert session.history_calibration_timeout_ms == timeout
    assert session.history_asr_url == asr_url
    assert session.default_turn_detection == {"type": "semantic_vad", "eagerness": "high"}
    if rate is not None:
        local = tmp_path / "local.yaml"
        local.write_text("base_config: history.yaml\nduplex_session:\n  max_sessions: 2\n", encoding="utf-8")
        inherited = load_deploy_config(local).duplex_session
        assert inherited.history_ms_per_token == rate
        assert inherited.history_calibration_timeout_ms == timeout


@pytest.mark.parametrize("value", [[], "semantic_vad", True])
def test_default_turn_detection_requires_an_object(value: object) -> None:
    with pytest.raises(ValueError, match="default_turn_detection"):
        DuplexSessionRuntimeConfig(default_turn_detection=value)


def test_duplex_session_runtime_accepts_disabled_idle_expiry(tmp_path) -> None:
    deploy_path = tmp_path / "duplex.yaml"
    deploy_path.write_text("duplex_session:\n  idle_ttl_s: null\nstages: []\n", encoding="utf-8")

    deploy = load_deploy_config(deploy_path)

    assert deploy.duplex_session.idle_ttl_s is None


def test_duplex_session_runtime_loads_replica_placement_fields(tmp_path) -> None:
    deploy_path = tmp_path / "duplex.yaml"
    deploy_path.write_text(
        "session_mode: duplex\n"
        "duplex_session:\n"
        "  max_sessions: 9\n"
        "  replica_policy: least_sessions\n"
        "  max_sessions_per_replica: 3\n"
        "  replica_groups:\n"
        "    - {0: 0, 1: 0}\n"
        "    - {0: 1, 1: 0}\n"
        "stages: []\n",
        encoding="utf-8",
    )

    config = load_deploy_config(deploy_path).duplex_session

    assert config.replica_policy == "least_sessions"
    assert config.max_sessions == 9
    assert config.max_sessions_per_replica == 3
    assert config.worker_max_sessions == 3
    assert config.replica_groups == [{0: 0, 1: 0}, {0: 1, 1: 0}]


@pytest.mark.parametrize("groups_yaml", ["", "  replica_groups: null\n"])
def test_deploy_yaml_joins_unequal_replica_counts_without_explicit_groups(tmp_path, groups_yaml) -> None:
    deploy_path = tmp_path / "duplex.yaml"
    deploy_path.write_text(
        "session_mode: duplex\n"
        "duplex_session:\n"
        "  replica_policy: least_sessions\n"
        "  max_sessions_per_replica: 3\n"
        f"{groups_yaml}"
        "stages:\n"
        "  - {stage_id: 0, num_replicas: 1}\n"
        "  - {stage_id: 1, num_replicas: 3}\n"
        "  - {stage_id: 2, num_replicas: 1}\n",
        encoding="utf-8",
    )
    deploy = load_deploy_config(deploy_path)
    config = deploy.duplex_session
    assert config.replica_groups is None
    assert config.max_sessions_per_replica is not None
    placement = DuplexReplicaPlacement(
        stage_replica_counts=[stage.num_replicas for stage in deploy.stages],
        max_sessions_per_replica=config.max_sessions_per_replica,
        replica_groups=config.replica_groups,
    )
    assert placement.snapshot()["groups"] is None
    assert placement.snapshot()["stage_replica_counts"] == (1, 3, 1)
    assert [dict(placement.reserve(f"s{index}").replicas) for index in range(3)] == [
        {0: 0, 1: 0, 2: 0},
        {0: 0, 1: 1, 2: 0},
        {0: 0, 1: 2, 2: 0},
    ]


@pytest.mark.parametrize("policy", ["round_robin", "", None, True])
def test_duplex_replica_policy_rejects_unknown_values(policy) -> None:
    with pytest.raises(ValueError, match="duplex_session.replica_policy"):
        DuplexSessionRuntimeConfig(replica_policy=policy)


def test_duplex_least_sessions_requires_replica_capacity() -> None:
    with pytest.raises(ValueError, match="max_sessions_per_replica is required"):
        DuplexSessionRuntimeConfig(replica_policy="least_sessions")


@pytest.mark.parametrize("capacity", [0, -1, True, False, 1.5, "2"])
def test_duplex_replica_capacity_rejects_non_positive_or_non_integer_values(capacity) -> None:
    with pytest.raises(ValueError, match="max_sessions_per_replica must be an integer >= 1"):
        DuplexSessionRuntimeConfig(replica_policy="least_sessions", max_sessions_per_replica=capacity)


@pytest.mark.parametrize(
    "groups",
    [
        [],
        {0: 0},
        [{0: 0}, []],
        [{}],
        [{"0": 0}],
        [{True: 0}],
        [{-1: 0}],
        [{0: "0"}],
        [{0: True}],
        [{0: -1}],
    ],
)
def test_duplex_replica_groups_reject_malformed_mappings(groups) -> None:
    with pytest.raises(ValueError, match="duplex_session.replica_groups"):
        DuplexSessionRuntimeConfig(
            replica_policy="least_sessions",
            max_sessions_per_replica=1,
            replica_groups=groups,
        )


def test_duplex_session_runtime_accepts_local_server_vad_model(tmp_path) -> None:
    deploy_path = tmp_path / "duplex.yaml"
    deploy_path.write_text(
        "duplex_session:\n  server_vad_model_path: /models/silero_vad.onnx\nstages: []\n",
        encoding="utf-8",
    )

    deploy = load_deploy_config(deploy_path)

    assert deploy.duplex_session.server_vad_model_path == "/models/silero_vad.onnx"


def test_duplex_session_runtime_rejects_empty_server_vad_model_path(tmp_path) -> None:
    deploy_path = tmp_path / "duplex.yaml"
    deploy_path.write_text(
        "duplex_session:\n  server_vad_model_path: ''\nstages: []\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="server_vad_model_path"):
        load_deploy_config(deploy_path)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("idle_ttl_s", 0),
        ("idle_ttl_s", -1),
        ("disconnect_grace_s", 0),
        ("reaper_interval_s", -1),
        ("resume_replay_ttl_s", 0),
        ("resume_replay_max_bytes_per_session", -1),
        ("max_pending_input_bytes_per_session", 0),
        ("max_pending_turns_per_session", -1),
        ("max_sessions", 0),
        ("completed_append_cache_size", 0),
    ],
)
def test_duplex_session_runtime_rejects_non_positive_values(tmp_path, name: str, value: int) -> None:
    deploy_path = tmp_path / "duplex.yaml"
    deploy_path.write_text(f"duplex_session:\n  {name}: {value}\nstages: []\n", encoding="utf-8")

    with pytest.raises(ValueError, match=rf"duplex_session\.{name} must be positive"):
        load_deploy_config(deploy_path)


@pytest.mark.parametrize(
    ("deploy_yaml", "expected"),
    [
        ("minicpmo_4_5.yaml", 16),
        ("minicpmo_4_5_duplex_h200.yaml", 16),
        ("minicpmo_4_5_8x4090.yaml", 1),
        ("minicpmo_4_5_3gpu_stage1_replicas.yaml", 16),
    ],
)
def test_deploy_duplex_max_sessions_tracks_the_deploy_config(deploy_yaml: str, expected: int) -> None:
    # Guards the admission probe. A capacity edit, a config that declares none,
    # or an overlay inheriting one from its base must surface here rather than
    # as another nightly duplex admission timeout.
    assert get_deploy_duplex_max_sessions(deploy_yaml) == expected


@pytest.mark.parametrize(
    "patch",
    [
        {"history_asr_url": "file:///tmp/model", "history_asr_model": "asr"},
        {"history_asr_url": "http://localhost/transcribe"},
        {"history_calibration_timeout_ms": 0},
        {"history_calibration_timeout_ms": float("nan")},
        {"history_audio_max_bytes_per_session": True},
        {"history_asr_max_concurrency": 0},
        {"history_asr_max_concurrency": True},
        {"history_asr_max_concurrency": 1.5},
        {"history_ms_per_token": 0},
        {"history_ms_per_token": True},
        {"history_ms_per_token": "260"},
        {"history_ms_per_token": float("nan")},
        {"history_ms_per_token": float("inf")},
        {"history_ms_per_token": 260, "history_asr_url": "http://localhost/transcribe", "history_asr_model": "asr"},
    ],
)
def test_history_calibration_requires_bounded_server_configuration(patch):
    with pytest.raises(ValueError):
        DuplexSessionRuntimeConfig(**patch)


def test_context_keep_media_turns_defaults_to_none_and_loads(tmp_path) -> None:
    deploy_path = tmp_path / "duplex.yaml"
    deploy_path.write_text("duplex_session:\n  context_keep_media_turns: 2\nstages: []\n", encoding="utf-8")

    assert DuplexSessionRuntimeConfig().context_keep_media_turns is None
    assert DuplexSessionRuntimeConfig(context_keep_media_turns=0).context_keep_media_turns == 0
    assert load_deploy_config(deploy_path).duplex_session.context_keep_media_turns == 2


@pytest.mark.parametrize("value", [-1, True, "2", 1.5])
def test_context_keep_media_turns_validation(value) -> None:
    with pytest.raises(ValueError, match="duplex_session.context_keep_media_turns must be an integer >= 0 or null"):
        DuplexSessionRuntimeConfig(context_keep_media_turns=value)
