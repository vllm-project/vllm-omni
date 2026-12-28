# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU checks for the OpenPI handshake advertised by π0 deployments."""

import pytest
from omegaconf import OmegaConf

from vllm_omni.diffusion.models.pi.pi0.config import Pi0Config

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize(
    "policy",
    [
        None,
        {},
        {"action_space": "joint_position"},
        {"action_horizon": 8},
        {"action_dim": 14},
        {"action_horizon": 8, "action_dim": 14},
        {"action_horizon": None, "action_dim": None, "image_resolution": None, "max_cameras": None},
        {"image_resolution": [224, 224], "max_cameras": 3},
        {"image_resolution": (224, 224)},
    ],
)
def test_pi0_optional_handshake_fields(policy):
    raw = {"chunk_size": 8, "max_action_dim": 14, "policy_server_config": policy}
    config = Pi0Config.from_model_config(raw)
    assert (config.chunk_size, config.max_action_dim) == (8, 14)
    assert not hasattr(config, "policy_server_config")


@pytest.mark.parametrize(
    "overrides,policy,error",
    [
        ({}, {"action_horizon": 8}, r"action_horizon=8.*chunk_size=50"),
        ({}, {"action_dim": 14}, r"action_dim=14.*max_action_dim=32"),
        ({"chunk_size": 8}, {"action_horizon": 50}, r"action_horizon=50.*chunk_size=8"),
        ({"max_action_dim": 14}, {"action_dim": 32}, r"action_dim=32.*max_action_dim=14"),
        ({"max_cameras": 2}, {"max_cameras": 3}, r"max_cameras=3.*max_cameras=2"),
        (
            {"image_resolution": [256, 256]},
            {"image_resolution": [224, 224]},
            r"image_resolution=\[224, 224\].*image_resolution=\[256, 256\]",
        ),
        ({}, {"image_resolution": 224}, r"policy_server_config\.image_resolution=224"),
        ({}, {"image_resolution": "224x224"}, r"image_resolution='224x224' does not match"),
        ({}, {"image_resolution": b"224x224"}, r"image_resolution=b'224x224' does not match"),
    ],
)
def test_pi0_rejects_mismatched_handshake_fields(overrides, policy, error):
    with pytest.raises(ValueError, match=error):
        Pi0Config.from_model_config({**overrides, "policy_server_config": policy})


@pytest.mark.parametrize(
    "field,value",
    [
        ("action_horizon", True),
        ("action_dim", True),
        ("max_cameras", True),
        ("image_resolution", [True, 1]),
        ("image_resolution", [1, False]),
    ],
)
def test_pi0_rejects_boolean_handshake_values(field, value):
    raw = {"chunk_size": 1, "max_action_dim": 1, "max_cameras": 1, "image_resolution": [1, 1]}
    with pytest.raises(ValueError, match=rf"policy_server_config\.{field}.*boolean"):
        Pi0Config.from_model_config({**raw, "policy_server_config": {field: value}})


@pytest.mark.parametrize(
    "field,value",
    [
        ("action_horizon", 50.0),
        ("action_dim", 32.0),
        ("max_cameras", 3.0),
        ("image_resolution", [224.0, 224]),
        ("image_resolution", [224, 224.0]),
    ],
)
def test_pi0_rejects_float_handshake_values(field, value):
    with pytest.raises(ValueError, match=rf"policy_server_config\.{field}.*integer"):
        Pi0Config.from_model_config({"policy_server_config": {field: value}})


@pytest.mark.parametrize("declared", [1, None])
def test_pi0_single_camera_handshake(declared):
    raw = {"max_cameras": 1, "policy_server_config": {"max_cameras": declared}}
    assert Pi0Config.from_model_config(raw).max_cameras == 1


def test_pi0_omegaconf_rejects_boolean_resolution():
    raw = OmegaConf.create({"image_resolution": [1, 1], "policy_server_config": {"image_resolution": [True, 1]}})
    with pytest.raises(ValueError, match=r"policy_server_config\.image_resolution.*boolean"):
        Pi0Config.from_model_config(dict(raw))


def test_pi0_omegaconf_handshake():
    raw = OmegaConf.create(
        {
            "chunk_size": 8,
            "image_resolution": [256, 256],
            "max_cameras": 2,
            "policy_server_config": {"action_horizon": 8, "image_resolution": [256, 256], "max_cameras": 2},
        }
    )
    config = Pi0Config.from_model_config(dict(raw))
    assert config.image_resolution == (256, 256)
    raw.policy_server_config.action_horizon = 50
    with pytest.raises(ValueError, match=r"action_horizon=50.*chunk_size=8"):
        Pi0Config.from_model_config(dict(raw))
