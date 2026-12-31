# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
from dataclasses import replace

import numpy as np
import pytest

from tests.diffusion.models.lingbot_va.fakes import camera_observation, native_actions
from vllm_omni.diffusion.models.lingbot_va.backend import LingBotBackendError, LingBotNativeBackend
from vllm_omni.diffusion.models.lingbot_va.checkpoint_backend import (
    LingBotCheckpointBackend,
    build_policy_identity,
)
from vllm_omni.diffusion.models.lingbot_va.native_runtime import LingBotLiberoRuntimeConfig
from vllm_omni.diffusion.models.lingbot_va.protocol import LingBotContextFeedback, LingBotObservation

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _checkpoint(tmp_path):
    for component in ("transformer", "vae"):
        directory = tmp_path / component
        directory.mkdir(parents=True)
        (directory / "config.json").write_text(json.dumps({"component": component, "version": [1, 2]}))
    return tmp_path


class _Runtime:
    def __init__(self) -> None:
        self.ops: list[tuple[object, ...]] = []
        self.fail_on: str | None = None

    def _run(self, op: str, *args: object) -> None:
        self.ops.append((op, *args))
        if self.fail_on == op:
            raise RuntimeError(f"injected {op}")

    def reset(self, prompt, seed):
        self._run("reset", prompt, seed)

    def infer_actions(self, observation):
        self._run("infer", observation)
        return native_actions()

    def update_context(self, feedback):
        self._run("update", feedback)

    def close(self):
        self._run("close")


def _observation() -> LingBotObservation:
    obs = camera_observation(3, 5)
    return LingBotObservation(obs["observation.images.agentview_rgb"], obs["observation.images.eye_in_hand_rgb"])


def _feedback() -> LingBotContextFeedback:
    return LingBotContextFeedback((_observation(),), native_actions())


def test_identity_binds_checkpoint_configs_and_runtime_constants(tmp_path) -> None:
    root = _checkpoint(tmp_path)
    identity = build_policy_identity(root)
    assert identity.name == "robbyant/lingbot-va-posttrain-libero-long"
    assert identity.revision.startswith("0e89d1e753019988aba484e8da2dc0810e264d9f;runtime-")
    assert len(identity.config_sha256) == 64

    changed_runtime = replace(LingBotLiberoRuntimeConfig(), action_q99=(1.0,) * 30)
    assert build_policy_identity(root, runtime_config=changed_runtime).revision != identity.revision
    (root / "vae" / "config.json").write_text('{"changed": true}')
    assert build_policy_identity(root).config_sha256 != identity.config_sha256
    with pytest.raises(FileNotFoundError, match="config.json"):
        build_policy_identity(root / "missing")
    with pytest.raises(ValueError, match="model_name"):
        build_policy_identity(root, model_name=" ")


def test_runtime_config_requires_statistics_for_all_30_channels() -> None:
    config = LingBotLiberoRuntimeConfig()
    assert len(config.action_q01) == len(config.action_q99) == 30
    assert config.action_q01[7:] == config.action_q99[7:] == (0.0,) * 23
    with pytest.raises(ValueError, match="30 action channels"):
        replace(config, action_q99=(1.0,) * 7)


def test_injected_runtime_follows_native_backend_protocol(tmp_path) -> None:
    root = _checkpoint(tmp_path)
    runtime = _Runtime()
    backend = LingBotCheckpointBackend(checkpoint=root, runtime=runtime)
    assert isinstance(backend, LingBotNativeBackend)
    observation = _observation()
    feedback = _feedback()
    backend.reset(prompt="task", seed=100)
    actions = backend.infer_actions(observation)
    backend.update_context(feedback)
    backend.close()
    assert [op[0] for op in runtime.ops] == ["reset", "infer", "update", "close"]
    assert runtime.ops[0][1:] == ("task", 100)
    assert runtime.ops[1][1] is observation
    assert runtime.ops[2][1] is feedback
    assert np.array_equal(actions, native_actions())


@pytest.mark.parametrize("method", ["reset", "infer_actions", "update_context", "close"])
def test_runtime_failures_surface_as_backend_errors(tmp_path, method) -> None:
    operation = {"reset": "reset", "infer_actions": "infer", "update_context": "update", "close": "close"}[method]
    runtime = _Runtime()
    runtime.fail_on = operation
    backend = LingBotCheckpointBackend(checkpoint=_checkpoint(tmp_path), runtime=runtime)
    with pytest.raises(LingBotBackendError, match="injected"):
        if method == "reset":
            backend.reset(prompt="task", seed=None)
        elif method == "infer_actions":
            backend.infer_actions(_observation())
        elif method == "update_context":
            backend.update_context(_feedback())
        else:
            backend.close()


def test_backend_rejects_non_numpy_runtime_result(tmp_path) -> None:
    runtime = _Runtime()
    runtime.infer_actions = lambda observation: [[1.0]]  # type: ignore[method-assign]
    backend = LingBotCheckpointBackend(checkpoint=_checkpoint(tmp_path), runtime=runtime)
    with pytest.raises(LingBotBackendError, match="expected NumPy"):
        backend.infer_actions(_observation())


def test_checkpoint_loader_rejects_incomplete_local_checkpoint(tmp_path) -> None:
    root = _checkpoint(tmp_path)
    with pytest.raises(LingBotBackendError, match="component is missing"):
        LingBotCheckpointBackend(checkpoint=root)
