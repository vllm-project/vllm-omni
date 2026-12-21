# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from dataclasses import replace

import pytest
from torch import nn

from vllm_omni.diffusion.weight_management.components import (
    AdapterLocation,
    ComponentDecl,
    FixedAdapter,
    ShardGroupSpec,
)
from vllm_omni.diffusion.weight_management.errors import ConstructionError
from vllm_omni.diffusion.weight_management.loader.catalog import _validate_fields

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.mark.parametrize(
    "change,match",
    [
        ({"role": "unknown"}, "role"),
        ({"path": ["transformer"]}, "path"),
        ({"repeated_blocks": ("a", "a")}, "unique"),
        ({"unit_groups": {"good": ["a.*"]}}, "pattern"),
        ({"shard_group": ShardGroupSpec("g", 2, -1)}, "shard_group"),
        ({"shard_group": ShardGroupSpec("g", True, 0)}, "shard_group"),
        ({"repeated_blocks": ["a"]}, "repeated_blocks"),
        ({"repeated_blocks": ("missing",)}, "missing"),
        ({"repeated_blocks": ("own",)}, "ModuleList"),
        ({"repeated_blocks": ("a", "a.0")}, "nested"),
        ({"unit_groups": {"bad-name": ("a.*",)}}, "identifier"),
        ({"unit_groups": {"good": ("a.**",)}}, "pattern"),
        ({"unit_groups": {"good": ("a.x*",)}}, "pattern"),
        ({"unit_groups": {"good": ("a..x",)}}, "pattern"),
        ({"shard_group": ShardGroupSpec("g", 0, 0)}, "shard_group"),
        ({"shard_group": ShardGroupSpec("g", 2, 2)}, "shard_group"),
    ],
)
def test_closed_typed_field_negative_cases(change, match):
    model = nn.Module()
    model.transformer = nn.Module()
    model.transformer.a = nn.ModuleList([nn.Linear(2, 2)])
    model.transformer.own = nn.Linear(2, 2)
    decl = replace(ComponentDecl("dit", "dit", "transformer"), **change)
    with pytest.raises(ConstructionError, match=match):
        _validate_fields(model, decl, {}, None, set())


def test_rank_local_validation_of_adapters_and_shard_coordinates():
    model = nn.Module()
    source = AdapterLocation("weights", None, None, "diffusers")
    adapter = FixedAdapter("style", source, ("proj",), "fuse")
    group = ShardGroupSpec("g", 2, 0)
    decl = ComponentDecl("dit", "dit", "", fixed_adapters=(adapter,), shard_group=group)
    groups: dict[str, ShardGroupSpec] = {}
    assert not _validate_fields(model, decl, groups, None, set())
    model.proj = nn.Linear(2, 2)
    assert _validate_fields(model, decl, groups, None, set())
    with pytest.raises(ConstructionError, match="inconsistent"):
        _validate_fields(model, replace(decl, shard_group=replace(group, rank=1)), groups, None, set())
    with pytest.raises(ConstructionError, match="matches no layer"):
        _validate_fields(
            model, replace(decl, fixed_adapters=(replace(adapter, targets=("missing",)),)), groups, None, set()
        )
