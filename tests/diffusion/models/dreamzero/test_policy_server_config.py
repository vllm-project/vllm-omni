# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""DreamZero checks the advertised action chunk shape against the checkpoint at load."""

from pathlib import Path

import pytest
import yaml

from tests.helpers.client import DREAMZERO_ACTION_HORIZON
from tests.helpers.stage_config import get_deploy_config_path
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.models.dreamzero import pipeline_dreamzero
from vllm_omni.diffusion.models.dreamzero.pipeline_dreamzero import DreamZeroPipeline
from vllm_omni.diffusion.models.dreamzero.transform import ensure_transforms_loaded
from vllm_omni.diffusion.models.dreamzero.transform.base import TRANSFORMS, RobotPolicyTransform
from vllm_omni.experimental.ar_diffusion.engine import AR_DIFFUSION_MODEL_RUNNER_CLS

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

CHECKPOINT = {"action_horizon": DREAMZERO_ACTION_HORIZON, "action_dim": 32}


def _pipeline(embodiment: str = "roboarena") -> DreamZeroPipeline:
    ensure_transforms_loaded()
    pipeline = DreamZeroPipeline.__new__(DreamZeroPipeline)
    pipeline.default_robot_embodiment = embodiment
    return pipeline


@pytest.mark.parametrize(
    ("handshake", "checkpoint", "message"),
    [
        ({"action_horizon": 24}, {**CHECKPOINT, "action_horizon": 48}, r"action_horizon=24 .*action_horizon \(48\)"),
        ({"action_dim": 32}, CHECKPOINT, r"action_dim=32 .*width \(8\)"),
        ({"action_dim": 8}, {**CHECKPOINT, "action_dim": 7}, r"action_dim=8 .*width \(7\)"),
        ({"action_horizon": 24}, {**CHECKPOINT, "action_horizon": 16}, r"action_horizon=24 .*action_horizon \(16\)"),
        ({"action_dim": 7}, CHECKPOINT, r"action_dim=7 .*width \(8\)"),
    ],
    ids=["other-horizon", "padded-dim", "narrow-checkpoint", "shorter-checkpoint", "narrow-handshake"],
)
def test_load_check_rejects_a_handshake_that_disagrees(handshake, checkpoint, message) -> None:
    with pytest.raises(ValueError, match=rf"^policy_server_config\.{message}"):
        _pipeline()._validate_policy_server_config(handshake, checkpoint)


@pytest.mark.parametrize("handshake", [None, {"action_space": "joint_position"}])
def test_load_check_ignores_undeclared_shape_fields(handshake) -> None:
    _pipeline("unregistered")._validate_policy_server_config(handshake, {})


class _SixDofTransform(RobotPolicyTransform):
    ACTION_DIM = 6


def test_load_check_uses_the_default_embodiment_width(monkeypatch) -> None:
    monkeypatch.setitem(TRANSFORMS, "six_dof", _SixDofTransform())
    pipeline = _pipeline("six_dof")
    pipeline._validate_policy_server_config({"action_dim": 6}, CHECKPOINT)
    with pytest.raises(ValueError, match=r"action_dim=8 .*width \(6\)"):
        pipeline._validate_policy_server_config({"action_dim": 8}, CHECKPOINT)


def test_load_check_rejects_an_unregistered_default_embodiment() -> None:
    with pytest.raises(KeyError, match="Unknown transform 'unregistered'"):
        _pipeline("unregistered")._validate_policy_server_config({"action_dim": 8}, CHECKPOINT)


class _TokenizerReachedError(Exception):
    pass


@pytest.mark.parametrize(
    ("checkpoint_horizon", "expected", "message"),
    [
        (48, ValueError, r"^policy_server_config\.action_horizon=24 "),
        (DREAMZERO_ACTION_HORIZON, _TokenizerReachedError, None),
    ],
    ids=["mismatch", "match"],
)
def test_shipped_handshake_is_checked_before_the_tokenizer(monkeypatch, checkpoint_horizon, expected, message) -> None:
    action_head = {
        "action_horizon": checkpoint_horizon,
        "action_dim": CHECKPOINT["action_dim"],
        "diffusion_model_cfg": {},
    }
    monkeypatch.setattr(
        DreamZeroPipeline, "_load_repo_json", staticmethod(lambda *args: {"action_head_cfg": {"config": action_head}})
    )

    def tokenizer_reached(*args, **kwargs):
        raise _TokenizerReachedError

    monkeypatch.setattr(pipeline_dreamzero.AutoTokenizer, "from_pretrained", tokenizer_reached)
    monkeypatch.setattr(pipeline_dreamzero, "UMT5EncoderModel", tokenizer_reached)
    (stage,) = yaml.safe_load(Path(get_deploy_config_path("dreamzero.yaml")).read_text())["stages"]
    od_config = OmniDiffusionConfig(
        model="GEAR-Dreams/DreamZero-DROID",
        model_config=stage["model_config"],
        diffusion_model_runner_cls=AR_DIFFUSION_MODEL_RUNNER_CLS,
    )

    with pytest.raises(expected, match=message):
        DreamZeroPipeline(od_config=od_config)
