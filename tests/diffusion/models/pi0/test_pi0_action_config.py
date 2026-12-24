# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU checks for the action shape advertised by π0 deployments."""

import pytest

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
    ],
)
def test_pi0_optional_action_shape(policy):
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
    ],
)
def test_pi0_rejects_mismatched_action_shape(overrides, policy, error):
    with pytest.raises(ValueError, match=error):
        Pi0Config.from_model_config({**overrides, "policy_server_config": policy})
