# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Drift checks for the reviewed environment-variable inventory."""

import builtins
from pathlib import Path

import pytest

from tools.pre_commit.check_environment_variables import (
    LEGACY_PUBLIC_OMNI_NAMES,
    _environment_accesses,
)
from vllm_omni.config.environment_variable_inventory import (
    ENVIRONMENT_VARIABLE_INVENTORY,
    EnvironmentVariableCategory,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_REPO_ROOT = Path(__file__).parents[2]
_PACKAGE_ROOT = _REPO_ROOT / "vllm_omni"
_INVENTORY_MODULE = _PACKAGE_ROOT / "config" / "environment_variable_inventory.py"
_REFERENCE_PAGE = _REPO_ROOT / "docs" / "configuration" / "environment_variables.md"


def test_new_public_omni_names_use_project_prefix():
    """Grandfather legacy names without allowing more prefix exceptions."""
    public_names = {
        name
        for name, item in ENVIRONMENT_VARIABLE_INVENTORY.items()
        if item.category is EnvironmentVariableCategory.PUBLIC_OMNI
    }

    assert {name for name in public_names if not name.startswith("VLLM_OMNI_")} == LEGACY_PUBLIC_OMNI_NAMES


def test_statically_resolvable_environment_accesses_are_classified():
    discovered: set[str] = set()
    for path in _PACKAGE_ROOT.rglob("*.py"):
        discovered.update(_environment_accesses(path))

    assert discovered - ENVIRONMENT_VARIABLE_INVENTORY.keys() == set()


def test_model_and_benchmark_inventory_entries_are_still_referenced():
    """Reject transitional rows after their implementation has disappeared."""
    package_source = "\n".join(
        path.read_text(encoding="utf-8") for path in _PACKAGE_ROOT.rglob("*.py") if path != _INVENTORY_MODULE
    )
    transitional_categories = {
        EnvironmentVariableCategory.MODEL_SPECIFIC,
        EnvironmentVariableCategory.BENCHMARK_TRANSITIONAL,
    }

    stale_names = {
        name
        for name, item in ENVIRONMENT_VARIABLE_INVENTORY.items()
        if item.category in transitional_categories and name not in package_source
    }

    assert stale_names == set()


def test_environment_scanner_covers_indirection_aliases_membership_and_casing(tmp_path: Path):
    expected_by_path = {
        "metrics/definitions.py": {
            "VLLM_OMNI_BENCH_AUDIO_CHANNELS",
            "VLLM_OMNI_BENCH_AUDIO_SAMPLE_RATE",
        },
        "entrypoints/openai/video_stream_envs.py": {
            "VLLM_VIDEO_ASYNC_CHUNK",
            "VLLM_VIDEO_AUDIO_DELTA_MODE",
        },
        "model_executor/models/moss_tts/modeling_moss_tts_local_depth.py": {"VLLM_OMNI_MOSS_LOCAL_SHORT_ATTN"},
        "distributed/ray_utils/utils.py": {"RAY_RAYLET_PID"},
    }
    for relative_path, expected in expected_by_path.items():
        assert expected <= _environment_accesses(_PACKAGE_ROOT / relative_path)

    lowercase_key = tmp_path / "lowercase_key.py"
    lowercase_key.write_text(
        'import os\n\nif "model_stage" in os.environ:\n    stage = os.environ["model_stage"]\n',
        encoding="utf-8",
    )
    assert _environment_accesses(lowercase_key) == {"model_stage"}


def test_generated_server_storage_environment_names_are_classified():
    from vllm_omni.config.server_settings import FileBackend

    generated_names = {
        f"VLLM_OMNI_SERVER_STORAGE__{field_name.upper()}"
        for field_name in FileBackend.model_fields
        if field_name != "type"
    }
    assert generated_names <= ENVIRONMENT_VARIABLE_INVENTORY.keys()


def test_public_omni_variables_are_in_the_reference_page():
    reference = _REFERENCE_PAGE.read_text(encoding="utf-8")
    missing = {
        name
        for name, item in ENVIRONMENT_VARIABLE_INVENTORY.items()
        if item.is_public_omni and f"`{name}`" not in reference
    }
    assert missing == set()


def test_secret_values_are_marked_for_redaction():
    assert {name for name, item in ENVIRONMENT_VARIABLE_INVENTORY.items() if item.redact_value} == {
        "FDB_EXAMINER_API_KEY",
        "HF_TOKEN",
        "HUGGINGFACE_HUB_TOKEN",
        "OPENAI_API_KEY",
        "VLLM_API_KEY",
    }


def test_collect_env_reports_only_safe_public_omni_values(monkeypatch):
    from collect_env import get_env_vars

    monkeypatch.setenv("DIFFUSION_CACHE_BACKEND", "tea_cache")
    monkeypatch.setenv("FDB_EXAMINER_API_KEY", "examiner-secret")
    monkeypatch.setenv("HF_TOKEN", "hf-secret")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-secret")
    monkeypatch.setenv("VLLM_API_KEY", "model-secret")
    monkeypatch.setenv("VLLM_OMNI_REPLICA_ID", "internal-replica")

    report = get_env_vars()

    assert "DIFFUSION_CACHE_BACKEND=tea_cache" in report.splitlines()
    assert "examiner-secret" not in report
    assert "hf-secret" not in report
    assert "openai-secret" not in report
    assert "model-secret" not in report
    assert "VLLM_OMNI_REPLICA_ID" not in report


@pytest.mark.parametrize("error_type", [ImportError, OSError, AssertionError, RuntimeError])
def test_collect_env_survives_inventory_import_error(monkeypatch, error_type):
    from collect_env import get_env_vars

    real_import = builtins.__import__

    def fail_inventory_import(name, *args, **kwargs):
        if name == "vllm_omni.config.environment_variable_inventory":
            raise error_type("broken vllm-omni installation")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fail_inventory_import)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")

    assert "CUDA_VISIBLE_DEVICES=0" in get_env_vars().splitlines()
