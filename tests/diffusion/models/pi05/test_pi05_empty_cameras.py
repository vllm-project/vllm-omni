# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU regression tests for ``Pi05Config`` ``empty_cameras`` validation."""

from __future__ import annotations

import json
from collections import UserList
from pathlib import Path
from types import MappingProxyType

import pytest

from vllm_omni.diffusion.models.pi.pi05.config import (
    Pi05Config,
    UnsupportedCheckpointCapabilityError,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _libero_input_features(*, include_empty_camera: bool = True) -> dict[str, object]:
    features: dict[str, object] = {
        "observation.images.image": {"type": "VISUAL", "shape": [3, 256, 256]},
        "observation.images.image2": {"type": "VISUAL", "shape": [3, 256, 256]},
        "observation.state": {"type": "STATE", "shape": [8]},
    }
    if include_empty_camera:
        features["observation.images.empty_camera_0"] = {"type": "VISUAL", "shape": [3, 224, 224]}
    return features


def _libero_config(
    *,
    include_empty_camera: bool = True,
    input_features: object | None = None,
    empty_cameras: object = 1,
    image_resolution: object = (224, 224),
) -> dict[str, object]:
    resolved_features = (
        _libero_input_features(include_empty_camera=include_empty_camera) if input_features is None else input_features
    )
    resolved_resolution: object = list(image_resolution) if isinstance(image_resolution, tuple) else image_resolution
    return {
        "type": "pi05",
        "dtype": "bfloat16",
        "chunk_size": 50,
        "n_action_steps": 50,
        "n_obs_steps": 1,
        "image_resolution": resolved_resolution,
        "empty_cameras": empty_cameras,
        "input_features": resolved_features,
        "output_features": {
            "action": {"type": "ACTION", "shape": [7]},
        },
    }


def test_accepts_materialized_lerobot_libero_finetuned_config() -> None:
    config = Pi05Config.from_model_config(_libero_config())
    assert config.dtype == "bfloat16"
    assert config.image_resolution == (224, 224)
    assert (config.state_dim, config.action_dim) == (8, 7)
    assert config.image_feature_keys == [
        "observation.images.image",
        "observation.images.image2",
        "observation.images.empty_camera_0",
    ]


def test_from_pretrained_accepts_materialized_and_rejects_unmaterialized(tmp_path: Path) -> None:
    accepted_dir = tmp_path / "materialized"
    accepted_dir.mkdir()
    (accepted_dir / "config.json").write_text(json.dumps(_libero_config()), encoding="utf-8")
    config = Pi05Config.from_pretrained(accepted_dir)
    assert config.image_feature_keys == [
        "observation.images.image",
        "observation.images.image2",
        "observation.images.empty_camera_0",
    ]

    rejected_dir = tmp_path / "unmaterialized"
    rejected_dir.mkdir()
    (rejected_dir / "config.json").write_text(
        json.dumps(_libero_config(include_empty_camera=False)),
        encoding="utf-8",
    )
    with pytest.raises(UnsupportedCheckpointCapabilityError, match=r"empty_cameras=1"):
        Pi05Config.from_pretrained(rejected_dir)


def test_accepts_multiple_materialized_empty_cameras() -> None:
    features = _libero_input_features(include_empty_camera=True)
    features["observation.images.empty_camera_1"] = {"type": "VISUAL", "shape": (3, 224, 224)}
    raw = _libero_config(input_features=features, empty_cameras=2)

    config = Pi05Config.from_model_config(raw)
    assert config.image_feature_keys == [
        "observation.images.image",
        "observation.images.image2",
        "observation.images.empty_camera_0",
        "observation.images.empty_camera_1",
    ]


def test_accepts_materialized_empty_camera_with_custom_or_default_resolution() -> None:
    features = _libero_input_features(include_empty_camera=False)
    features["observation.images.empty_camera_0"] = {"type": "VISUAL", "shape": [3, 256, 256]}
    custom = _libero_config(input_features=features, image_resolution=[256, 256])
    assert Pi05Config.from_model_config(custom).image_resolution == (256, 256)

    default_res = _libero_config()
    del default_res["image_resolution"]
    assert Pi05Config.from_model_config(default_res).image_resolution == (224, 224)


def test_accepts_materialized_empty_camera_with_mapping_and_sequence_containers() -> None:
    raw = _libero_config(
        image_resolution=UserList([224, 224]),
        input_features=MappingProxyType(
            {
                "observation.images.image": MappingProxyType({"type": "VISUAL", "shape": UserList([3, 256, 256])}),
                "observation.state": MappingProxyType({"type": "STATE", "shape": UserList([8])}),
                "observation.images.empty_camera_0": MappingProxyType(
                    {"type": "VISUAL", "shape": UserList([3, 224, 224])}
                ),
            }
        ),
    )
    config = Pi05Config.from_model_config(raw)
    assert config.image_feature_keys == [
        "observation.images.image",
        "observation.images.empty_camera_0",
    ]


@pytest.mark.parametrize("empty_cameras", [0, None])
def test_accepts_zero_or_none_empty_cameras_without_slots(empty_cameras: int | None) -> None:
    raw = _libero_config(include_empty_camera=False, empty_cameras=empty_cameras)
    config = Pi05Config.from_model_config(raw)
    assert config.image_feature_keys == [
        "observation.images.image",
        "observation.images.image2",
    ]


def test_accepts_omitted_empty_cameras() -> None:
    raw = _libero_config(include_empty_camera=False)
    del raw["empty_cameras"]
    config = Pi05Config.from_model_config(raw)
    assert config.image_feature_keys == [
        "observation.images.image",
        "observation.images.image2",
    ]


def test_rejects_unmaterialized_empty_cameras() -> None:
    with pytest.raises(UnsupportedCheckpointCapabilityError, match=r"empty_cameras=1"):
        Pi05Config.from_model_config(_libero_config(include_empty_camera=False))


@pytest.mark.parametrize(
    "present_slots",
    [
        [],
        ["observation.images.empty_camera_0"],
        ["observation.images.empty_camera_1"],
    ],
    ids=["none", "missing_slot_1", "missing_slot_0"],
)
def test_rejects_partially_materialized_empty_cameras(present_slots: list[str]) -> None:
    features = _libero_input_features(include_empty_camera=False)
    for slot in present_slots:
        features[slot] = {"type": "VISUAL", "shape": [3, 224, 224]}
    raw = _libero_config(input_features=features, empty_cameras=2)
    with pytest.raises(UnsupportedCheckpointCapabilityError, match=r"empty_cameras=2"):
        Pi05Config.from_model_config(raw)


@pytest.mark.parametrize(
    "slot_entry",
    [
        None,
        "VISUAL",
        {"shape": [3, 224, 224]},
        {"type": "STATE", "shape": [3, 224, 224]},
        {"type": "visual", "shape": [3, 224, 224]},
        {"type": None, "shape": [3, 224, 224]},
        {"type": "VISUAL"},
        {"type": "VISUAL", "shape": None},
        {"type": "VISUAL", "shape": [3, 256, 256]},
        {"type": "VISUAL", "shape": [1, 224, 224]},
        {"type": "VISUAL", "shape": [224, 224]},
        {"type": "VISUAL", "shape": [1, 3, 224, 224]},
        {"type": "VISUAL", "shape": [3, 224.0, 224.0]},
        {"type": "VISUAL", "shape": [3, True, 224]},
        {"type": "VISUAL", "shape": "322"},
    ],
)
def test_rejects_mismatched_empty_camera_feature_schema(slot_entry: object) -> None:
    features = _libero_input_features(include_empty_camera=False)
    features["observation.images.empty_camera_0"] = slot_entry
    raw = _libero_config(input_features=features)
    with pytest.raises(UnsupportedCheckpointCapabilityError, match=r"empty_cameras=1"):
        Pi05Config.from_model_config(raw)


@pytest.mark.parametrize("input_features", [None, {}, []])
def test_rejects_empty_cameras_with_missing_or_invalid_input_features(input_features: object) -> None:
    raw = _libero_config()
    raw["input_features"] = input_features
    with pytest.raises(UnsupportedCheckpointCapabilityError, match=r"empty_cameras=1"):
        Pi05Config.from_model_config(raw)


@pytest.mark.parametrize(
    "bad_value",
    [True, False, -1, 1.0, 0.0, "1", "", [1]],
    ids=["true", "false", "negative", "float_one", "float_zero", "str_one", "str_empty", "list"],
)
def test_rejects_invalid_empty_cameras_values_even_when_slot_exists(bad_value: object) -> None:
    raw = _libero_config(empty_cameras=bad_value)
    with pytest.raises(UnsupportedCheckpointCapabilityError, match=r"empty_cameras="):
        Pi05Config.from_model_config(raw)


@pytest.mark.parametrize(
    "image_resolution",
    [None, "224x224", [224], [0, 0], [-224, -224], [True, True], [224.0, 224.0]],
)
def test_rejects_empty_cameras_with_invalid_image_resolution(image_resolution: object) -> None:
    raw = _libero_config(image_resolution=image_resolution)
    with pytest.raises(UnsupportedCheckpointCapabilityError, match=r"empty_cameras=1"):
        Pi05Config.from_model_config(raw)


def test_non_square_image_resolution_still_raises_value_error() -> None:
    features = _libero_input_features(include_empty_camera=False)
    features["observation.images.empty_camera_0"] = {"type": "VISUAL", "shape": [3, 224, 256]}
    raw = _libero_config(input_features=features, image_resolution=[224, 256])
    with pytest.raises(ValueError, match="square image_resolution"):
        Pi05Config.from_model_config(raw)


def test_coexists_with_other_unsupported_capability_checks() -> None:
    materialized = dict(_libero_config(), use_visual_memory=True)
    with pytest.raises(UnsupportedCheckpointCapabilityError) as exc_info:
        Pi05Config.from_model_config(materialized)
    assert "use_visual_memory=True" in str(exc_info.value)
    assert "empty_cameras" not in str(exc_info.value)

    unmaterialized = dict(_libero_config(include_empty_camera=False), use_visual_memory=True)
    with pytest.raises(UnsupportedCheckpointCapabilityError) as exc_info:
        Pi05Config.from_model_config(unmaterialized)
    assert "use_visual_memory=True" in str(exc_info.value)
    assert "empty_cameras=1" in str(exc_info.value)
