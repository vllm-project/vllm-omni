# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Tests for applying strategy specs onto merged stage configs."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from vllm_omni.config.composable_parallel import (
    Broadcast,
    FanInByStage,
    MeshAxisSpec,
    RouteByStage,
    StrategyApplyError,
    StrategySpec,
    TakeRank,
    apply_strategy_specs,
    check_device_layout,
)
from vllm_omni.config.omni_config import OmniStageParallelConfig, OmniStageRuntimeConfig
from vllm_omni.config.stage_config import StageConfig

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _tp(size: int) -> StrategySpec:
    return StrategySpec("tp", MeshAxisSpec("tp", size), Broadcast(), TakeRank())


def _stage_replica(size: int, policy: str = "round_robin") -> StrategySpec:
    return StrategySpec("stage_replica", MeshAxisSpec("stage_replica", size), RouteByStage(policy), FanInByStage())


def _structured_stage(
    stage_id: int,
    model_stage: str,
    *,
    tp: int | None = 1,
    dp: int | None = 1,
    pp: int | None = 1,
    devices: str | None = None,
    num_replicas: int = 1,
) -> SimpleNamespace:
    return SimpleNamespace(
        stage_id=stage_id,
        model_stage=model_stage,
        parallel_config=OmniStageParallelConfig(
            tensor_parallel_size=tp,
            data_parallel_size=dp,
            pipeline_parallel_size=pp,
        ),
        runtime_config=OmniStageRuntimeConfig(
            devices=devices,
            num_replicas=num_replicas,
        ),
    )


def _stage(stage_id: int, model_stage: str, engine_args=None, runtime=None) -> StageConfig:
    return StageConfig(
        stage_id=stage_id,
        model_stage=model_stage,
        yaml_engine_args=dict(engine_args or {}),
        yaml_runtime=dict(runtime or {"num_replicas": 1}),
    )


def _qwen_stages() -> list[StageConfig]:
    return [
        _stage(0, "thinker"),
        _stage(1, "talker"),
        _stage(2, "code2wav"),
    ]


def test_apply_tp_by_role():
    stages = _qwen_stages()
    apply_strategy_specs(stages, {"thinker": [_tp(2)]})
    assert stages[0].yaml_engine_args["tensor_parallel_size"] == 2
    # untouched roles keep their config
    assert "tensor_parallel_size" not in stages[1].yaml_engine_args


def test_apply_stage_replica_sets_num_replicas_and_surfaces_lb():
    stages = _qwen_stages()
    result = apply_strategy_specs(stages, {"talker": [_stage_replica(2, "round_robin")]})
    assert stages[1].yaml_runtime["num_replicas"] == 2
    assert result.omni_lb_policy == "round-robin"


def test_only_declared_axes_are_written():
    stages = _qwen_stages()
    # strategy declares only stage_replica -> tp must not be forced.
    apply_strategy_specs(stages, {"talker": [_stage_replica(2)]})
    assert "tensor_parallel_size" not in stages[1].yaml_engine_args


def test_conflict_on_explicit_tp():
    stages = _qwen_stages()
    stages[0].yaml_engine_args["tensor_parallel_size"] = 4
    with pytest.raises(StrategyApplyError):
        apply_strategy_specs(stages, {"thinker": [_tp(2)]})


def test_equal_explicit_value_is_noop():
    stages = _qwen_stages()
    stages[0].yaml_engine_args["tensor_parallel_size"] = 2
    apply_strategy_specs(stages, {"thinker": [_tp(2)]})
    assert stages[0].yaml_engine_args["tensor_parallel_size"] == 2


def test_explicit_none_conflicts_with_derived_value():
    # An explicit YAML ``null`` (``tensor_parallel_size: null``) is a *present*
    # value, not a missing key, so a strategy deriving a non-None size must raise
    # rather than silently clobber the explicit None.
    stages = _qwen_stages()
    stages[0].yaml_engine_args["tensor_parallel_size"] = None
    with pytest.raises(StrategyApplyError):
        apply_strategy_specs(stages, {"thinker": [_tp(2)]})


def test_missing_key_is_filled_without_conflict():
    # A genuinely absent key (never set in the YAML) is filled by the strategy
    # and must NOT raise — the contrast case to an explicit None.
    stages = _qwen_stages()
    assert "tensor_parallel_size" not in stages[0].yaml_engine_args
    apply_strategy_specs(stages, {"thinker": [_tp(2)]})
    assert stages[0].yaml_engine_args["tensor_parallel_size"] == 2


def test_num_replicas_conflict():
    stages = _qwen_stages()
    stages[1].yaml_runtime["num_replicas"] = 3
    with pytest.raises(StrategyApplyError):
        apply_strategy_specs(stages, {"talker": [_stage_replica(2)]})


def test_device_count_ok_template():
    stages = _qwen_stages()
    stages[0].yaml_runtime["devices"] = "0,1"
    apply_strategy_specs(stages, {"thinker": [_tp(2)]})
    assert stages[0].yaml_engine_args["tensor_parallel_size"] == 2


def test_device_count_ok_pool():
    # tp=2 -> world=2; 2 replicas -> pool of 4 device ids is valid.
    stages = _qwen_stages()
    stages[1].yaml_runtime["devices"] = "0,1,2,3"
    apply_strategy_specs(stages, {"talker": [_tp(2), _stage_replica(2)]})
    assert stages[1].yaml_runtime["num_replicas"] == 2


def test_device_count_mismatch():
    stages = _qwen_stages()
    stages[0].yaml_runtime["devices"] = "0,1,2"
    with pytest.raises(StrategyApplyError):
        apply_strategy_specs(stages, {"thinker": [_tp(2)]})


def test_unknown_role_raises():
    stages = _qwen_stages()
    with pytest.raises(StrategyApplyError):
        apply_strategy_specs(stages, {"nonexistent": [_tp(2)]})


def test_conflicting_lb_policy_across_roles():
    stages = _qwen_stages()
    with pytest.raises(StrategyApplyError):
        apply_strategy_specs(
            stages,
            {
                "talker": [_stage_replica(2, "round_robin")],
                "code2wav": [_stage_replica(2, "least_queue")],
            },
        )


@pytest.mark.parametrize("devices", ["0,1,2,3", "0,1,2,3,4,5,6,7"])
def test_partial_strategy_validates_against_existing_yaml_parallel_size(devices: str):
    stages = _qwen_stages()
    stages[0].yaml_engine_args["tensor_parallel_size"] = 4
    stages[0].yaml_runtime["devices"] = devices

    apply_strategy_specs(stages, {"thinker": [_stage_replica(2)]})

    assert stages[0].yaml_engine_args["tensor_parallel_size"] == 4
    assert stages[0].yaml_runtime["num_replicas"] == 2


def test_partial_strategy_rejects_device_count_inconsistent_with_existing_yaml_parallel_size():
    # Effective world size is tp=4 (world=4), so with stage_replica=2 only 4 or 8
    # devices are valid — 2 devices must be rejected rather than passing against
    # the default tp=1 world size.
    stages = _qwen_stages()
    stages[0].yaml_engine_args["tensor_parallel_size"] = 4
    stages[0].yaml_runtime["devices"] = "0,1"

    with pytest.raises(StrategyApplyError, match="world size is 4"):
        apply_strategy_specs(stages, {"thinker": [_stage_replica(2)]})


def test_partial_strategy_validates_against_existing_structured_parallel_size():
    valid_template = _structured_stage(0, "thinker", tp=4, devices="0,1,2,3")
    apply_strategy_specs([valid_template], {"thinker": [_stage_replica(2)]})
    assert valid_template.parallel_config.tensor_parallel_size == 4
    assert valid_template.runtime_config.num_replicas == 2

    valid_pool = _structured_stage(0, "thinker", tp=4, devices="0,1,2,3,4,5,6,7")
    apply_strategy_specs([valid_pool], {"thinker": [_stage_replica(2)]})
    assert valid_pool.runtime_config.num_replicas == 2

    invalid = _structured_stage(0, "thinker", tp=4, devices="0,1")
    with pytest.raises(StrategyApplyError, match="world size is 4"):
        apply_strategy_specs([invalid], {"thinker": [_stage_replica(2)]})


def test_partial_strategy_combines_declared_and_existing_structured_axes():
    stage = _structured_stage(0, "thinker", tp=1, dp=2, devices="0,1,2,3")
    apply_strategy_specs([stage], {"thinker": [_tp(2)]})
    assert stage.parallel_config.tensor_parallel_size == 2
    assert stage.parallel_config.data_parallel_size == 2


@pytest.mark.parametrize(
    ("engine_args", "devices"),
    [
        ({"tensor_parallel_size": 4}, "0,1,2,3"),
        ({"data_parallel_size": 2}, "0,1,2,3"),
        ({"pipeline_parallel_size": 2}, "0,1,2,3"),
        ({"tensor_parallel_size": 2, "pipeline_parallel_size": 2}, "0,1,2,3"),
    ],
)
def test_partial_strategy_validates_against_existing_yaml_parallel_axes(engine_args: dict[str, int], devices: str):
    stages = _qwen_stages()
    stages[0].yaml_engine_args.update(engine_args)
    stages[0].yaml_runtime["devices"] = devices

    apply_strategy_specs(stages, {"thinker": [_stage_replica(2)]})

    for key, value in engine_args.items():
        assert stages[0].yaml_engine_args[key] == value
    assert stages[0].yaml_runtime["num_replicas"] == 2


@pytest.mark.parametrize("explicit_tp", [0, -2, False])
def test_yaml_explicit_nonpositive_tp_rejected_while_unset_falls_back(explicit_tp: int | bool):
    # Explicit non-positive tensor_parallel_size (e.g. YAML ``tensor_parallel_size: 0``)
    # must not silently fall back to 1 and accept a 2-device pool for stage_replica(2).
    stages = _qwen_stages()
    stages[0].yaml_engine_args["tensor_parallel_size"] = explicit_tp
    stages[0].yaml_runtime["devices"] = "0,1"

    with pytest.raises(StrategyApplyError, match=r"role 'thinker'.*tensor_parallel_size"):
        apply_strategy_specs(stages, {"thinker": [_stage_replica(2)]})


@pytest.mark.parametrize("yaml_tp_kwargs", [{}, {"tensor_parallel_size": None}])
def test_yaml_unset_tp_falls_back_to_default_and_accepts_two_devices(yaml_tp_kwargs: dict[str, int | None]):
    stages = _qwen_stages()
    stages[0].yaml_engine_args.update(yaml_tp_kwargs)
    stages[0].yaml_runtime["devices"] = "0,1"

    apply_strategy_specs(stages, {"thinker": [_stage_replica(2)]})

    assert stages[0].yaml_runtime["num_replicas"] == 2


@pytest.mark.parametrize(
    ("axis", "bad_value"),
    [
        ("data_parallel_size", 0),
        ("data_parallel_size", -1),
        ("pipeline_parallel_size", 0),
        ("pipeline_parallel_size", -2),
        ("num_replicas", 0),
        ("num_replicas", -1),
    ],
)
def test_yaml_explicit_nonpositive_axis_rejected(axis: str, bad_value: int):
    stages = _qwen_stages()
    stages[0].yaml_runtime["devices"] = "0,1"
    if axis == "num_replicas":
        stages[0].yaml_runtime["num_replicas"] = bad_value
        specs: list[StrategySpec] = []
    else:
        stages[0].yaml_engine_args[axis] = bad_value
        specs = [_stage_replica(2)]

    with pytest.raises(StrategyApplyError, match=rf"role 'thinker'.*{axis}"):
        apply_strategy_specs(stages, {"thinker": specs})


@pytest.mark.parametrize(
    ("axis", "bad_value"),
    [
        ("tensor_parallel_size", 0),
        ("tensor_parallel_size", -2),
        ("data_parallel_size", 0),
        ("pipeline_parallel_size", -1),
        ("num_replicas", 0),
    ],
)
def test_structured_explicit_nonpositive_axis_rejected(axis: str, bad_value: int):
    stage = _structured_stage(0, "thinker", tp=1, devices="0,1")
    if axis == "num_replicas":
        stage.runtime_config.num_replicas = bad_value
        specs: list[StrategySpec] = []
    else:
        setattr(stage.parallel_config, axis, bad_value)
        specs = [_stage_replica(2)]

    with pytest.raises(StrategyApplyError, match=rf"role 'thinker'.*{axis}"):
        apply_strategy_specs([stage], {"thinker": specs})


def test_structured_unset_tp_falls_back_and_accepts_two_devices():
    stage = _structured_stage(0, "thinker", tp=1, devices="0,1")
    stage.parallel_config.tensor_parallel_size = None  # type: ignore[assignment]

    apply_strategy_specs([stage], {"thinker": [_stage_replica(2)]})

    assert stage.runtime_config.num_replicas == 2


@pytest.mark.parametrize("devices", ["0,1", None])
@pytest.mark.parametrize(
    ("kwargs", "axis"),
    [
        ({"tensor_parallel_size": 0}, "tensor_parallel_size"),
        ({"data_parallel_size": -1}, "data_parallel_size"),
        ({"pipeline_parallel_size": 0}, "pipeline_parallel_size"),
        ({"num_replicas": 0}, "num_replicas"),
    ],
)
def test_check_device_layout_rejects_nonpositive_sizes_directly(
    devices: str | None,
    kwargs: dict[str, int],
    axis: str,
):
    params: dict[str, int] = {
        "tensor_parallel_size": 1,
        "data_parallel_size": 1,
        "pipeline_parallel_size": 1,
        "num_replicas": 1,
    }
    params.update(kwargs)

    with pytest.raises(StrategyApplyError, match=rf"role 'thinker'.*{axis}"):
        check_device_layout(
            devices,
            tensor_parallel_size=params["tensor_parallel_size"],
            data_parallel_size=params["data_parallel_size"],
            pipeline_parallel_size=params["pipeline_parallel_size"],
            num_replicas=params["num_replicas"],
            role="thinker",
        )
