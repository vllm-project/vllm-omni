# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Pure module-policy selection over catalog references."""

from __future__ import annotations

import io
from dataclasses import FrozenInstanceError, replace

import pytest
import torch

from vllm_omni.diffusion.weight_management.errors import PlanningError
from vllm_omni.diffusion.weight_management.policy import (
    ComponentRef,
    ComponentSetting,
    HostPolicy,
    Mode,
    SelectedComponent,
    Selector,
    parse_policy_choice,
    resolve_selection,
)

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.fixture
def policy():
    result = parse_policy_choice("module", None, host=HostPolicy(True, 0))
    assert result is not None
    return result


def test_module_preset_preserves_declaration_order_and_ignores_absence(policy):
    refs = [
        ComponentRef("encoder", "text_encoder", False),
        ComponentRef("decoder", "vae", False),
        ComponentRef("auxiliary", "other", False),
        ComponentRef("transformer", "dit", False),
    ]
    result = resolve_selection(policy, refs, pipeline="MiniMaxH3Pipeline")
    assert result.selected == (
        SelectedComponent("encoder", "text_encoder", "text_encoder", ComponentSetting(Mode.MODULE), "error"),
        SelectedComponent("transformer", "dit", "dit", ComponentSetting(Mode.MODULE), "error"),
    )
    assert result.resident_layers == {}
    assert result.unmatched == ()
    assert resolve_selection(policy, [], pipeline="MiniMaxH3Pipeline").selected == ()


def test_named_null_excludes_before_hsdp_and_role_remains_matched(policy):
    policy = replace(
        policy,
        selectors=(
            Selector("dit", "role", ComponentSetting(Mode.MODULE), "error", "error"),
            Selector("transformer", "name", None, "error", "error"),
        ),
    )
    result = resolve_selection(policy, [ComponentRef("transformer", "dit", True)], pipeline="Pipeline")
    assert result.selected == ()
    assert result.unmatched == ()


def test_named_setting_replaces_null_role_and_retains_its_controls(policy):
    policy = replace(
        policy,
        selectors=(
            Selector("dit", "role", None, "error", "error"),
            Selector("transformer", "name", ComponentSetting(Mode.MODULE), "error", "skip"),
        ),
    )
    result = resolve_selection(policy, [ComponentRef("transformer", "dit", False)], pipeline="Pipeline")
    assert result.selected == (
        SelectedComponent("transformer", "dit", "transformer", ComponentSetting(Mode.MODULE), "skip"),
    )
    assert result.unmatched == ()


def test_strict_unmatched_keys_are_sorted_including_null_selectors(policy):
    policy = replace(
        policy,
        selectors=(
            *policy.selectors,
            Selector("z_absent", "name", None, "error", "error"),
            Selector("a_absent", "name", ComponentSetting(Mode.MODULE), "error", "error"),
        ),
    )
    result = resolve_selection(policy, [], pipeline="Pipeline")
    assert result.unmatched == ("a_absent", "z_absent")


def test_selected_hsdp_is_rejected(policy):
    with pytest.raises(PlanningError) as caught:
        resolve_selection(policy, [ComponentRef("transformer", "dit", True)], pipeline="Pipeline")
    assert caught.value.what == (
        "component 'transformer' is managed by HSDP and cannot be offloaded under --weight-backend unified"
    )
    assert "either keep HSDP and remove 'dit'" in caught.value.fix
    assert caught.value.phase == "plan"


@pytest.mark.parametrize("setting", [None, ComponentSetting(Mode.MODULE)])
def test_name_cannot_select_other_role_even_with_null(policy, setting):
    policy = replace(policy, selectors=(Selector("auxiliary", "name", setting, "error", "error"),))
    with pytest.raises(PlanningError) as caught:
        resolve_selection(policy, [ComponentRef("auxiliary", "other", True)], pipeline="Pipeline")
    assert caught.value.what == "component 'auxiliary' has role 'other' and cannot be selected by key 'auxiliary'"


def test_layer_selection_counts_resident_per_role_and_name_replaces_whole_setting():
    policy = parse_policy_choice(
        None,
        {
            "mode": "layer",
            "components": {"dit": {"resident_layers": 2}, "second": {}, "text_encoder": {"resident_layers": 3}},
        },
        host=HostPolicy(True, 0),
    )
    result = resolve_selection(
        policy,
        [
            ComponentRef("first", "dit", False),
            ComponentRef("second", "dit", False),
            ComponentRef("encoder", "text_encoder", False),
        ],
        pipeline="P",
    )
    assert [s.setting.resident_layers for s in result.selected] == [2, 0, 3]
    assert result.resident_layers == {"dit": 2, "text_encoder": 3}
    assert result.unmatched == ()


def test_conflicting_nonzero_counts_fail_per_role():
    policy = parse_policy_choice(
        None,
        {"mode": "layer", "components": {"dit": {"resident_layers": 2}, "second": {"resident_layers": 3}}},
        host=HostPolicy(True, 0),
    )
    with pytest.raises(PlanningError, match="resident layers are counted per role"):
        resolve_selection(
            policy, [ComponentRef("first", "dit", False), ComponentRef("second", "dit", False)], pipeline="P"
        )


def test_selection_and_refs_are_frozen_and_picklable(policy):
    refs = [ComponentRef("transformer", "dit", False)]
    result = resolve_selection(policy, refs, pipeline="Pipeline")
    with pytest.raises(TypeError):
        result.resident_layers["dit"] = 1
    with pytest.raises(FrozenInstanceError):
        result.selected = ()
    with pytest.raises(FrozenInstanceError):
        refs[0].name = "changed"
    buffer = io.BytesIO()
    torch.save((policy, refs, result), buffer)
    buffer.seek(0)
    restored_policy, restored_refs, restored_result = torch.load(buffer, weights_only=False)
    assert restored_result == result
    assert restored_result == resolve_selection(restored_policy, restored_refs, pipeline="Pipeline")


@pytest.mark.parametrize(
    "dp,cache,role,transfer,rejected",
    [
        (2, True, "text_encoder", "allgather", True),
        (1, True, "text_encoder", "allgather", False),
        (2, False, "text_encoder", "allgather", False),
        (2, True, "image_encoder", "allgather", False),
        (2, True, "text_encoder", "rank-local", False),
    ],
)
def test_named_encoder_cache_validation_uses_explicit_facts(dp, cache, role, transfer, rejected):
    policy = parse_policy_choice(
        None, {"components": {"encoder": {"mode": "layer", "weight_transfer": transfer}}}, host=HostPolicy(True, 0)
    )
    if rejected:
        with pytest.raises(PlanningError, match="text encoder component 'encoder'"):
            resolve_selection(
                policy,
                [ComponentRef("encoder", role, False)],
                pipeline="P",
                data_parallel_size=dp,
                enable_prompt_embed_cache=cache,
            )
    else:
        assert (
            len(
                resolve_selection(
                    policy,
                    [ComponentRef("encoder", role, False)],
                    pipeline="P",
                    data_parallel_size=dp,
                    enable_prompt_embed_cache=cache,
                ).selected
            )
            == 1
        )
