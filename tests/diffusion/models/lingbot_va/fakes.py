# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Deterministic CPU backend used by LingBot-VA adapter tests."""

from __future__ import annotations

import numpy as np

from vllm_omni.diffusion.models.lingbot_va.protocol import (
    AGENT_CAMERA_KEY,
    CAMERA_HEIGHT,
    CAMERA_WIDTH,
    WRIST_CAMERA_KEY,
)
from vllm_omni.diffusion.models.lingbot_va.session import LingBotPolicyIdentity

TEST_POLICY = LingBotPolicyIdentity(
    name="lingbot-va",
    revision="7c6ffa9bfc4b83582cafc860fab4c82cc7deeeeb",
    config_sha256="b" * 64,
)


def camera_observation(agent_value: int = 0, wrist_value: int = 1) -> dict[str, np.ndarray]:
    return {
        AGENT_CAMERA_KEY: np.full((CAMERA_HEIGHT, CAMERA_WIDTH, 3), agent_value, dtype=np.uint8),
        WRIST_CAMERA_KEY: np.full((CAMERA_HEIGHT, CAMERA_WIDTH, 3), wrist_value, dtype=np.uint8),
    }


def native_actions(offset: int = 0) -> np.ndarray:
    base = np.arange(7 * 4 * 4, dtype=np.float32).reshape(7, 4, 4)
    return np.ascontiguousarray(base + np.float32(offset))


class FakeLingBotBackend:
    """Records adapter operations and returns distinct deterministic chunks."""

    def __init__(self, identity: LingBotPolicyIdentity = TEST_POLICY) -> None:
        self._identity = identity
        self.ops: list[dict[str, object]] = []
        self.fail_on: str | None = None
        self.next_action: np.ndarray | None = None
        self.closed = False
        self._infer_count = 0

    @property
    def policy_identity(self) -> LingBotPolicyIdentity:
        return self._identity

    def _record(self, op: str, **details: object) -> None:
        self.ops.append({"op": op, **details})
        if self.fail_on == op:
            raise RuntimeError(f"injected {op} failure")

    def reset(self, *, prompt: str, seed: int | None) -> None:
        self._record("reset", prompt=prompt, seed=seed)
        self._infer_count = 0
        self.closed = False

    def infer_actions(self, observation):
        self._record("infer", agent_value=int(observation.agentview_rgb[0, 0, 0]))
        if self.next_action is not None:
            return self.next_action
        offset = 1000 * self._infer_count
        self._infer_count += 1
        return native_actions(offset)

    def update_context(self, feedback) -> None:
        self._record(
            "update",
            frames=len(feedback.key_frames),
            state=feedback.state.copy(),
            first_agent=int(feedback.key_frames[0].agentview_rgb[0, 0, 0]),
        )

    def close(self) -> None:
        self._record("close")
        self.closed = True
