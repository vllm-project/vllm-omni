# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Unit tests for the ``--additional-config`` guard helpers."""

from __future__ import annotations

import pytest

from vllm_omni.entrypoints.cli.additional_config_guard import dedicated_flags, misplaced_omni_fields

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

TOP_LEVEL_FIELDS = frozenset({"vae_use_tiling", "model", "dtype"})
PARALLEL_FIELDS = frozenset({"vae_patch_parallel_size", "vae_parallel_mode", "ulysses_degree"})
FLAGS = {
    "vae_patch_parallel_size": "--vae-patch-parallel-size",
    "vae_parallel_mode": "--vae-parallel-mode",
    "vae_use_tiling": "--vae-use-tiling",
}


def _paths(additional_config: dict) -> tuple[str, ...]:
    return misplaced_omni_fields(
        additional_config,
        top_level_fields=TOP_LEVEL_FIELDS,
        parallel_fields=PARALLEL_FIELDS,
    )


def test_reports_top_level_and_parallel_diffusion_fields() -> None:
    assert _paths(
        {
            "vae_use_tiling": True,
            "parallel_config": {"vae_patch_parallel_size": 2, "ulysses_degree": 4},
        }
    ) == ("parallel_config.ulysses_degree", "parallel_config.vae_patch_parallel_size", "vae_use_tiling")


def test_reports_top_level_parallel_field_name() -> None:
    assert misplaced_omni_fields(
        {"vae_patch_parallel_size": 2},
        top_level_fields=TOP_LEVEL_FIELDS | PARALLEL_FIELDS,
        parallel_fields=PARALLEL_FIELDS,
    ) == ("vae_patch_parallel_size",)


def test_reports_top_level_field_nested_under_parallel_config() -> None:
    assert misplaced_omni_fields(
        {"parallel_config": {"vae_use_tiling": True}},
        top_level_fields=TOP_LEVEL_FIELDS,
        parallel_fields=TOP_LEVEL_FIELDS,
    ) == ("parallel_config.vae_use_tiling",)


def test_does_not_report_parallel_config_container_itself() -> None:
    assert (
        misplaced_omni_fields(
            {"parallel_config": {"unknown_field": 1}},
            top_level_fields=TOP_LEVEL_FIELDS | {"parallel_config"},
            parallel_fields=PARALLEL_FIELDS,
        )
        == ()
    )


def test_ignores_platform_plugin_keys() -> None:
    assert _paths({"torchair_graph_config": {"enabled": True}, "parallel_config": {"ep_size": 8}}) == ()


def test_ignores_unknown_nested_keys_and_non_mapping_parallel_config() -> None:
    assert _paths({"parallel_config": {"unknown_field": 1}}) == ()
    assert _paths({"parallel_config": "not-a-mapping"}) == ()


def test_empty_config_reports_nothing() -> None:
    assert _paths({}) == ()


def test_dedicated_flags_maps_leaf_names() -> None:
    paths = ("parallel_config.vae_patch_parallel_size", "vae_use_tiling", "parallel_config.ulysses_degree")
    assert dedicated_flags(paths, flags_by_field=FLAGS) == ("--vae-patch-parallel-size", "--vae-use-tiling")
