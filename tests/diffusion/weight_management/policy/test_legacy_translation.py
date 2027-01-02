# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import ast
from dataclasses import replace
from itertools import product
from pathlib import Path

import pytest

from vllm_omni.diffusion.offloader.config import parse_diffusion_offload_config
from vllm_omni.diffusion.weight_management.errors import ConfigError
from vllm_omni.diffusion.weight_management.policy import (
    LEGACY_RESIDENT_DIT_MODELS,
    HostPolicy,
    Mode,
    WeightTransfer,
    parse_legacy_offload_config,
    parse_policy_choice,
    translate_legacy_flags,
)

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]
HOST = HostPolicy(True, 42)


INVALID_COMPONENTS: tuple[object, ...] = (None, "dit", {"dit": {}}, [], [1], ["vae"])
INVALID_PINS: tuple[object, ...] = (1, "yes", [])

INVALID = [
    [],
    {},
    {"components": ["dit"]},
    {"mode": "layer"},
    {1: None},
    {"extra": 1},
    {"mode": None, "components": ["dit"]},
    {"mode": "bad", "components": ["dit"]},
    *({"mode": "layer", "components": c} for c in INVALID_COMPONENTS),
    *(
        {"mode": "layer", "components": ["dit"], "layer_options": o}
        for o in (
            [],
            {1: {}},
            {"text_encoder": {}},
            {"dit": []},
            {"dit": {1: 1}},
            {"dit": {"extra": 1}},
            {"dit": {"weight_transfer": 1}},
            {"dit": {"weight_transfer": "bad"}},
            *({"dit": {"resident_layers": n}} for n in (-1, 1.0, True, None)),
            {"dit": {"weight_transfer": "allgather", "resident_layers": 1}},
        )
    ),
    {"mode": "layer", "components": ["text_encoder"], "layer_options": {"text_encoder": {"resident_layers": 1}}},
    {"mode": "module", "components": ["dit"], "layer_options": {"dit": {}}},
    *({"mode": "layer", "components": ["dit"], "pin_memory": p} for p in INVALID_PINS),
]


@pytest.mark.parametrize("role", ["dit", "text_encoder"])
@pytest.mark.parametrize("budget", [0, 512])
def test_legacy_translation_rejects_unsupported_pin_budget(role, budget):
    config = {"mode": "layer", "components": [role], "layer_options": {role: {"pin_memory_budget_bytes": budget}}}
    assert parse_diffusion_offload_config(config).layer_options[role].pin_memory_budget_bytes == budget
    with pytest.raises(ConfigError, match=f"pin_memory_budget_bytes for {role}"):
        parse_legacy_offload_config(config, host=HOST)


@pytest.mark.parametrize("value", INVALID)
def test_legacy_translation_preserves_parser_diagnostic(value):
    with pytest.raises((TypeError, ValueError)) as old:
        parse_diffusion_offload_config(value)
    with pytest.raises(ConfigError) as new:
        parse_legacy_offload_config(value, host=HOST)
    assert new.value.what == str(old.value)


@pytest.mark.parametrize(
    "mode,components,transfer,pin",
    tuple(
        product(
            ("module", "layer"),
            (["dit"], ["text_encoder"], ["text_encoder", "dit", "dit"]),
            (None, "allgather", "rank-local"),
            (None, True, False),
        )
    ),
)
def test_independent_old_schema_translates_valid_settings(mode, components, transfer, pin):
    value = {"mode": mode, "components": components}
    if mode == "layer" and transfer is not None:
        value["layer_options"] = {c: {"weight_transfer": transfer} for c in components}
    if pin is not None:
        value["pin_memory"] = pin
    old = parse_diffusion_offload_config(value)
    new = parse_legacy_offload_config(value, host=HOST)
    assert new.origin.kind == "legacy"
    assert new.origin.legacy_fields == ("diffusion_offload_config",)
    assert {s.key for s in new.selectors} == old.components
    for selector in new.selectors:
        assert selector.setting.mode.value == old.mode.value
        assert selector.setting.weight_transfer.value == (
            old.layer_options[selector.key].weight_transfer or "rank-local"
        )
        assert (selector.if_absent, selector.if_no_blocks) == ("error", "error")
    assert new.host == replace(HOST, pin_cpu_memory=True if pin is None else pin)
    assert parse_policy_choice(None, new.origin.canonical, host=new.host) == new


@pytest.mark.parametrize("cpu,layer,dlo,no_allgather", tuple(product((False, True), repeat=4)))
def test_old_boolean_priority_and_role_controls(cpu, layer, dlo, no_allgather):
    result = translate_legacy_flags(
        host=HOST,
        enable_cpu_offload=cpu,
        enable_layerwise_offload=layer,
        enable_distributed_layerwise_offload=dlo,
        dlo_use_allgather=not no_allgather,
    )
    if not any((cpu, layer, dlo)):
        assert result is None
        return
    settings = {s.key: s.setting for s in result.selectors}
    assert "vae" not in settings
    if dlo or layer:
        assert set(settings) == {"dit", "text_encoder"}
        assert settings["dit"].mode is Mode.LAYER
        assert settings["dit"].weight_transfer is (
            WeightTransfer.ALLGATHER if dlo and not no_allgather else WeightTransfer.RANK_LOCAL
        )
        assert settings["text_encoder"].weight_transfer is WeightTransfer.RANK_LOCAL
        assert next(s for s in result.selectors if s.key == "text_encoder").if_no_blocks == "skip"
    else:
        assert set(settings) == {"dit", "text_encoder", "image_encoder"}
        assert all(s.mode is Mode.MODULE for s in settings.values())
    assert result.origin.kind == "legacy"
    assert result.origin.legacy_fields == tuple(sorted(result.origin.legacy_fields))


@pytest.mark.parametrize(
    "model,count",
    [
        ("MiniMaxH3Pipeline", 2),
        ("TaoMateH3Pipeline", 2),
        ("TaoMateR1Pipeline", 2),
        ("MiniMaxH3ModularPipeline", 2),
        ("MiniMaxH3ImagePipeline", 2),
        ("Kandinsky6TI2VAPipeline", 2),
        ("MOSSImagePipeline", 2),
        ("PAN2ModularPipeline", 2),
        ("Other", 0),
        (None, 0),
    ],
)
def test_pending_count_resolves_without_mutating_source(model, count):
    result = translate_legacy_flags(
        host=HOST, enable_distributed_layerwise_offload=True, dlo_use_allgather=False, dlo_resident_layers=2
    )
    assert result.pending_resident_layers == 2
    assert all(s.setting.resident_layers == 0 for s in result.selectors)
    resolved = result.resolve_for_model(model)
    assert result.pending_resident_layers == 2
    assert resolved.pending_resident_layers == 0
    assert next(s.setting.resident_layers for s in resolved.selectors if s.key == "dit") == count
    assert resolved.resolve_for_model(model) is resolved
    assert str(count) in resolved.origin.canonical


def test_non_distributed_count_is_ignored_and_old_invalid_tuning_rejected():
    result = translate_legacy_flags(
        host=HOST, enable_layerwise_offload=True, dlo_use_allgather=False, dlo_resident_layers=2
    )
    assert result.pending_resident_layers == 0
    assert all(s.setting.resident_layers == 0 for s in result.selectors)
    for count in (True, -1, 1.5):
        with pytest.raises(ConfigError, match="dlo_resident_layers must be a non-negative integer"):
            translate_legacy_flags(host=HOST, dlo_resident_layers=count)
    with pytest.raises(ConfigError, match="requires the DiT DLO transfer to be rank-local"):
        translate_legacy_flags(host=HOST, enable_distributed_layerwise_offload=True, dlo_resident_layers=2)


def test_pending_model_registry_matches_current_declared_resident_paths():
    root = Path(__file__).resolve().parents[4]
    registry = ast.parse((root / "vllm_omni/diffusion/registry.py").read_text())
    declaration = next(
        node
        for node in registry.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "_DIFFUSION_MODELS" for target in node.targets)
    )
    models = ast.literal_eval(declaration.value)
    parents = {}
    resident = set()
    registered = {}
    for name, (folder, module, cls_name) in models.items():
        tree = ast.parse(
            (root / "vllm_omni/diffusion/models" / Path(*folder.split(".")) / (module + ".py")).read_text()
        )
        aliases = {
            target.id: node.value.id
            for node in tree.body
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Name)
            for target in node.targets
            if isinstance(target, ast.Name)
        }
        cls_name = aliases.get(cls_name, cls_name)
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == cls_name)
        registered[name] = cls_name
        parents[cls_name] = {base.id for base in cls.bases if isinstance(base, ast.Name)}
        if any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "OffloadPlan"
            and any(keyword.arg == "resident_dit_paths" for keyword in node.keywords)
            for node in ast.walk(cls)
        ):
            resident.add(cls_name)
        elif any(
            isinstance(node, ast.Name) and node.id == "_offload_plan" and isinstance(node.ctx, ast.Store)
            for node in ast.walk(cls)
        ):
            parents[cls_name].clear()
    while inherited := {cls for cls, bases in parents.items() if bases & resident} - resident:
        resident.update(inherited)
    assert LEGACY_RESIDENT_DIT_MODELS == {name for name, cls in registered.items() if cls in resident}


def test_structured_resident_counts_and_absent_config():
    assert parse_legacy_offload_config(None, host=HOST) is None
    value = {"mode": "layer", "components": ["dit", "text_encoder"], "layer_options": {"dit": {"resident_layers": 3}}}
    old = parse_diffusion_offload_config(value)
    new = parse_legacy_offload_config(value, host=HOST)
    assert (
        next(s.setting.resident_layers for s in new.selectors if s.key == "dit")
        == old.layer_options["dit"].resident_layers
    )
    assert new.pending_resident_layers == 0
    assert not new.any_allgather()
    assert translate_legacy_flags(host=HOST, enable_distributed_layerwise_offload=True).any_allgather()


@pytest.mark.parametrize(
    "extra,error,message",
    [
        ({"pin_memory": 1}, TypeError, "diffusion_offload_config.pin_memory must be a bool"),
        (
            {"extra": True},
            ValueError,
            "Unknown diffusion_offload_config field(s): extra; "
            "choose from: mode, components, layer_options, pin_memory",
        ),
    ],
)
def test_historical_config_diagnostics(extra, error, message):
    value = {"mode": "layer", "components": ["dit"], **extra}
    with pytest.raises(error) as old:
        parse_diffusion_offload_config(value)
    assert str(old.value) == message
    with pytest.raises(ConfigError) as new:
        parse_legacy_offload_config(value, host=HOST)
    assert new.value.what == message
