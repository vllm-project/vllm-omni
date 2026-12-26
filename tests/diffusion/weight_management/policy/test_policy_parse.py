# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Basic module policy choices and transport contracts."""

from __future__ import annotations

import io
import json
import subprocess
import sys
from dataclasses import FrozenInstanceError, replace

import pytest
import torch

from vllm_omni.diffusion.weight_management.errors import ConfigError
from vllm_omni.diffusion.weight_management.policy import (
    ComponentSetting,
    HostPolicy,
    Mode,
    Preset,
    merge_offload_pair,
    parse_policy_choice,
)

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

HOST = HostPolicy(True, 0)


@pytest.mark.parametrize("preset", [None, "none", Preset.NONE])
def test_none_disables_offload(preset):
    assert parse_policy_choice(preset, None, host=HOST) is None


@pytest.mark.parametrize("preset", ["module", Preset.MODULE])
def test_module_preset_selects_only_published_roles(preset):
    policy = parse_policy_choice(preset, None, host=HOST)
    assert policy is not None
    assert [s.key for s in policy.selectors] == ["dit", "image_encoder", "text_encoder"]
    assert all(s.setting == ComponentSetting(Mode.MODULE) for s in policy.selectors)
    assert all((s.by, s.if_absent, s.if_no_blocks) == ("role", "ignore", "error") for s in policy.selectors)
    assert policy.host is HOST
    assert policy.pending_resident_layers == 0
    assert policy.origin.preset is Preset.MODULE
    assert policy.execution_facts().enabled


@pytest.mark.parametrize("preset", ["unknown", 1, False, []])
def test_unknown_preset_is_a_config_error(preset):
    with pytest.raises(ConfigError) as caught:
        parse_policy_choice(preset, None, host=HOST)
    assert type(caught.value) is ConfigError
    assert caught.value.what == (
        f"unknown --diffusion-offload preset {preset!r}; choose from: none, module, layerwise, distributed-layerwise"
    )
    assert caught.value.phase == "config"
    assert (caught.value.stage_id, caught.value.rank, caught.value.world_size) == (None, None, None)


@pytest.mark.parametrize("preset,transfer", [("layerwise", "rank-local"), ("distributed-layerwise", "allgather")])
def test_advanced_presets_are_pure_values(preset, transfer):
    policy = parse_policy_choice(preset, None, host=HOST)
    assert policy.execution_facts().enabled
    assert len(policy.selectors) == 1
    assert policy.selectors[0].setting.mode is Mode.LAYER
    assert policy.selectors[0].setting.weight_transfer == transfer


def test_custom_policy_normalization_and_canonical_roundtrip():
    units = ["adaln", "blocks", "adaln"]
    source = {
        "mode": "layer",
        "components": {
            "transformer": {"units": units},
            "dit": {"resident_layers": 2},
            "vae": None,
        },
    }
    policy = parse_policy_choice(None, source, host=HOST)
    assert policy.execution_facts().enabled
    assert [s.key for s in policy.selectors] == ["dit", "vae", "transformer"]
    assert policy.selectors[-1].setting.units == ("adaln", "blocks")
    canonical = json.loads(policy.origin.canonical)
    assert canonical == {
        "components": {
            "dit": {"mode": "layer", "weight_transfer": "rank-local", "resident_layers": 2, "units": []},
            "transformer": {
                "mode": "layer",
                "weight_transfer": "rank-local",
                "resident_layers": 0,
                "units": ["adaln", "blocks"],
            },
            "vae": None,
        }
    }
    assert parse_policy_choice(None, policy.origin.canonical, host=HOST) == policy
    units.append("mutated")
    assert policy.selectors[-1].setting.units == ("adaln", "blocks")


@pytest.mark.parametrize("preset", ["module", "none"])
def test_same_source_inputs_are_mutually_exclusive(preset):
    with pytest.raises(ConfigError) as caught:
        parse_policy_choice(preset, {}, host=HOST)
    assert caught.value.what == (
        "--diffusion-offload and --diffusion-offload-policy are mutually exclusive within one config source"
    )
    assert caught.value.fix == "keep only one of them"


def test_policy_is_frozen_comparable_and_picklable():
    policy = parse_policy_choice("module", None, host=HOST)
    assert policy is not None
    assert policy == replace(policy, origin=replace(policy.origin, canonical="different provenance"))
    assert policy != replace(policy, host=HostPolicy(False, 0))
    with pytest.raises(FrozenInstanceError):
        policy.pending_resident_layers = 1
    with pytest.raises(FrozenInstanceError):
        policy.host.pin_cpu_memory = False
    with pytest.raises(FrozenInstanceError):
        policy.selectors[0].setting.units = ("unsupported",)
    buffer = io.BytesIO()
    torch.save(policy, buffer)
    buffer.seek(0)
    assert torch.load(buffer, weights_only=False) == policy


def test_policy_import_is_isolated_from_legacy_and_concrete_implementations():
    code = """
import json, sys
import vllm_omni
baseline = set(sys.modules)
from vllm_omni.diffusion.weight_management import policy
forbidden = (
    'vllm_omni.host_weight_runtime', 'vllm_omni.diffusion.offloader',
    'vllm_omni.diffusion.weight_management.loader', 'vllm_omni.diffusion.weight_management.host',
    'vllm_omni.diffusion.weight_management.offload', 'vllm_omni.diffusion.weight_management.components',
    'vllm_omni.diffusion.weight_management.startup', 'vllm_omni.diffusion.data',
)
print(json.dumps(sorted(m for m in set(sys.modules) - baseline
                       if any(m == p or m.startswith(p + '.') for p in forbidden))))
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=180)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout.strip().splitlines()[-1]) == []


@pytest.mark.parametrize(
    "source,what",
    [
        ([], "diffusion_offload_policy must be a JSON object or a mapping, got list"),
        (
            "{",
            "diffusion_offload_policy is not valid JSON: Expecting property name enclosed in double quotes: "
            "line 1 column 2 (char 1)",
        ),
        (
            {"components": {"dit": {"mode": "layer"}}, "extra": 1},
            "unknown diffusion_offload_policy field(s): extra; choose from: components, mode",
        ),
        ({}, "diffusion_offload_policy requires a non-empty 'components' mapping"),
        ({"components": {"": None}}, "diffusion_offload_policy.components keys must be non-empty strings"),
        (
            {"components": {"other": None}},
            "role 'other' cannot be selected for offload; components with role other stay on the accelerator",
        ),
        ({"components": {"dit": []}}, "components.dit must be a mapping or null, got list"),
        (
            {"components": {"dit": {"mode": "layer", "extra": 1}}},
            "unknown setting(s) extra for components.dit; choose from: mode, resident_layers, units, weight_transfer",
        ),
        ({"components": {"dit": {"mode": "bad"}}}, "components.dit.mode must be one of: layer, module; got 'bad'"),
        (
            {"mode": "layer", "components": {"dit": {"weight_transfer": "bad"}}},
            "components.dit.weight_transfer must be one of: allgather, rank-local; got 'bad'",
        ),
        (
            {"mode": "layer", "components": {"dit": {"resident_layers": True}}},
            "components.dit.resident_layers must be a non-negative integer; got True",
        ),
        (
            {"mode": "layer", "components": {"dit": {"units": [""]}}},
            "components.dit.units must be a non-empty string or a non-empty list of non-empty strings",
        ),
        ({"components": {"dit": {}}}, "components.dit has no mode"),
        (
            {"mode": "module", "components": {"dit": {"weight_transfer": "allgather"}}},
            "components.dit: mode='module' cannot use weight_transfer='allgather'; "
            "AllGather is used only by streamed blocks",
        ),
        (
            {"mode": "layer", "components": {"dit": {"weight_transfer": "allgather", "resident_layers": 1}}},
            "components.dit: resident_layers=1 requires weight_transfer='rank-local'",
        ),
        ({"mode": "module", "components": {"dit": {"units": "adaln"}}}, "components.dit: units requires mode='layer'"),
        (
            {"mode": "layer", "components": {"dit": {"units": "adaln", "resident_layers": 1}}},
            "components.dit: units cannot be combined with resident_layers",
        ),
    ],
)
def test_document_diagnostics(source, what):
    from vllm_omni.diffusion.weight_management.policy import parse_policy_document

    with pytest.raises(ConfigError) as caught:
        parse_policy_document(source)
    assert caught.value.what == what
    assert caught.value.phase == "config"
    assert caught.value.rank is caught.value.world_size is None


@pytest.mark.parametrize("value", [None, False, 1, {}, [1], "", ["valid", 1]])
def test_invalid_units(value):
    with pytest.raises(ConfigError, match="units must be"):
        parse_policy_choice(None, {"mode": "layer", "components": {"dit": {"units": value}}}, host=HOST)


def test_null_only_disables_and_scalar_units_and_order_are_normalized():
    assert parse_policy_choice(None, {"components": {"dit": None}}, host=HOST) is None
    first = parse_policy_choice(
        None, {"components": {"name": {"mode": "layer", "units": "adaln"}, "dit": {"mode": "module"}}}, host=HOST
    )
    second = parse_policy_choice(
        None, {"components": {"dit": {"mode": "module"}, "name": {"units": ["adaln"], "mode": "layer"}}}, host=HOST
    )
    assert first == second
    assert first.origin.canonical == second.origin.canonical
    assert first.selectors[1].setting.units == ("adaln",)


def test_document_and_nonempty_selection_own_immutable_pickle_state():
    from vllm_omni.diffusion.weight_management.policy import ComponentRef, parse_policy_document, resolve_selection

    document = parse_policy_document({"mode": "layer", "components": {"dit": {"resident_layers": 2}}})
    with pytest.raises(FrozenInstanceError):
        document.canonical = "changed"
    policy = parse_policy_choice(None, document.canonical, host=HOST)
    selection = resolve_selection(policy, [ComponentRef("transformer", "dit", False)], pipeline="P")
    buffer = io.BytesIO()
    torch.save((document, selection), buffer)
    buffer.seek(0)
    restored_document, restored = torch.load(buffer, weights_only=False)
    assert restored_document == document
    assert restored == selection and restored.resident_layers == {"dit": 2}
    with pytest.raises(TypeError):
        restored.resident_layers["dit"] = 3


@pytest.mark.parametrize("components", [{"dit": None}, {"dit": {"mode": "layer"}}])
def test_invalid_top_level_mode_reports_its_own_field_even_if_unused(components):
    with pytest.raises(ConfigError) as caught:
        parse_policy_choice(None, {"mode": "bad", "components": components}, host=HOST)
    assert caught.value.what == "diffusion_offload_policy.mode must be one of: layer, module; got 'bad'"


PRESET = {"diffusion_offload": "module"}
CUSTOM = {"diffusion_offload_policy": {"components": {"dit": {"mode": "layer"}}}}


@pytest.mark.parametrize("base", [PRESET, CUSTOM])
@pytest.mark.parametrize(
    "overlay",
    [
        {},
        {"diffusion_offload": None},
        {"diffusion_offload_policy": None},
        {"diffusion_offload": None, "diffusion_offload_policy": None},
    ],
)
def test_null_policy_choices_preserve_lower_source(base, overlay):
    merged = merge_offload_pair(base, {**overlay, "pin_cpu_memory": False})
    assert merged == {**base, "pin_cpu_memory": False}
    assert parse_policy_choice(merged.get("diffusion_offload"), merged.get("diffusion_offload_policy"), host=HOST)


@pytest.mark.parametrize("base,overlay", [(CUSTOM, PRESET), (PRESET, CUSTOM), (CUSTOM, {"diffusion_offload": "none"})])
def test_higher_choice_replaces_the_entire_pair(base, overlay):
    original = base.copy()
    merged = merge_offload_pair(base, overlay)
    assert base == original
    assert merged == overlay
    policy = parse_policy_choice(merged.get("diffusion_offload"), merged.get("diffusion_offload_policy"), host=HOST)
    assert (policy is None) == (overlay.get("diffusion_offload") == "none")


@pytest.mark.parametrize("conflicting_base", [True, False])
def test_reject_conflicting_choices_in_either_source(conflicting_base):
    conflict = {**PRESET, **CUSTOM}
    with pytest.raises(ConfigError, match="mutually exclusive"):
        merge_offload_pair(conflict, PRESET) if conflicting_base else merge_offload_pair(CUSTOM, conflict)
