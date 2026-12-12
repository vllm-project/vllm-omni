# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest

from vllm_omni.distributed.omni_connectors import load_omni_transfer_config

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _shm(extra):
    return {"name": "SharedMemoryConnector", "extra": extra}


def _config(stage0_output, stage1_input):
    return {
        "stages": [
            {"stage_id": 0, "output_connectors": {"to_stage_1": stage0_output}},
            {"stage_id": 1, "input_connectors": {"from_stage_0": stage1_input}},
        ],
    }


def test_equal_declarations_are_accepted():
    cfg = load_omni_transfer_config(
        config_dict=_config(_shm({"wakeup_scope": "same"}), _shm({"wakeup_scope": "same"})),
        deployment_scope="deploy-x",
    )
    assert set(cfg.connectors) == {("0", "1")}
    assert cfg.connectors[("0", "1")].extra["wakeup_scope"] == "same"


def test_conflicting_extras_raise_with_details():
    with pytest.raises(ValueError) as excinfo:
        load_omni_transfer_config(
            config_dict=_config(_shm({"wakeup_scope": "alpha"}), _shm({"wakeup_scope": "beta"})),
            deployment_scope="deploy-x",
        )
    message = str(excinfo.value)
    assert "Conflicting connector options for edge 0->1" in message
    assert "wakeup_scope='alpha'" in message
    assert "wakeup_scope='beta'" in message
    assert "output_connectors of stage 0" in message
    assert "input_connectors of stage 1" in message


def test_conflicting_names_raise():
    with pytest.raises(ValueError, match="Connector type mismatch"):
        load_omni_transfer_config(
            config_dict=_config(
                _shm({"wakeup_scope": "alpha"}),
                {"name": "MooncakeTransferEngineConnector", "extra": {}},
            ),
            deployment_scope="deploy-x",
        )


def test_role_only_difference_is_accepted():
    cfg = load_omni_transfer_config(
        config_dict=_config(_shm({"role": "sender"}), _shm({"role": "receiver"})),
        deployment_scope="deploy-x",
    )
    assert set(cfg.connectors) == {("0", "1")}


def test_global_reference_conflicting_with_inline_is_rejected():
    config = {
        "connectors": {"shm": _shm({"wakeup_scope": "alpha"})},
        "stages": [
            {"stage_id": 0, "output_connectors": {"to_stage_1": "shm"}},
            {"stage_id": 1, "input_connectors": {"from_stage_0": _shm({"wakeup_scope": "beta"})}},
        ],
    }
    with pytest.raises(ValueError, match="Conflicting connector options"):
        load_omni_transfer_config(config_dict=config, deployment_scope="deploy-x")


def test_auto_configured_edges_do_not_override_explicit_registration():
    config = {
        "stages": [
            {
                "stage_id": 0,
                "output_connectors": {"to_stage_1": _shm({"wakeup_scope": "alpha"})},
                "engine_input_source": [],
            },
            {
                "stage_id": 1,
                "input_connectors": {"from_stage_0": _shm({"wakeup_scope": "alpha"})},
                "engine_input_source": [0],
            },
        ],
    }
    cfg = load_omni_transfer_config(config_dict=config, deployment_scope="deploy-x")
    assert set(cfg.connectors) == {("0", "1")}
    assert cfg.connectors[("0", "1")].extra["wakeup_scope"] == "alpha"
