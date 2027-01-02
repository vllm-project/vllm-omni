# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Observation profiles and request pacing for the robot serving benchmark.

Everything here is pure (no sockets, no clocks), so it can be unit tested.

The OpenPI handshake advertises image resolution and action shape, but not the
observation keys a policy expects. A profile fills that gap with a small
template: the leaves say what to generate (a camera frame, a state vector, the
instruction), and the structure is copied as is into every request.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Image:
    """A uint8 HWC camera frame at the handshake's ``image_resolution``.

    ``leading`` prepends dimensions, e.g. ``(1, 2)`` for GR00T's (batch, time).
    ``history > 1`` sends that many frames, stacked, on every request of a
    session but the first, as DreamZero clients do.
    """

    leading: tuple[int, ...] = ()
    history: int = 1


@dataclass(frozen=True)
class Array:
    """A numeric vector: random in [-1, 1], or constant ``fill``, or ``values``
    broadcast along the last dimension.

    ``state=True`` marks the main proprioceptive state, whose last dimension
    ``--state-dim`` may override (the right width depends on the checkpoint).
    """

    shape: tuple[int, ...]
    dtype: str = "float32"
    fill: float | None = None
    values: tuple[float, ...] | None = None
    state: bool = False


@dataclass(frozen=True)
class Prompt:
    """The language instruction, wrapped in ``nest`` levels of lists."""

    nest: int = 0


@dataclass(frozen=True)
class ObsProfile:
    """Observation layout of one served policy, filled in by ``ObservationFactory``."""

    name: str
    template: Mapping[str, Any]
    default_image_resolution: tuple[int, int]
    default_prompt: str
    description: str = ""


_PI_TEMPLATE: Mapping[str, Any] = {
    "observation.images.base_0_rgb": Image(),
    "observation.images.left_wrist_0_rgb": Image(),
    "observation.images.right_wrist_0_rgb": Image(),
    "state": Array((32,), state=True),
    "prompt": Prompt(),
}
_GR00T_IDENTITY_EEF_9D = Array((1, 1, 9), values=(0, 0, 0, 1, 0, 0, 0, 1, 0))

PROFILES: dict[str, ObsProfile] = {
    profile.name: profile
    for profile in (
        ObsProfile(
            name="pi0",
            description="π0 base: three cameras and a 32-wide state (examples/online_serving/pi0).",
            template=_PI_TEMPLATE,
            default_image_resolution=(224, 224),
            default_prompt="pick up the red block and place it in the bin",
        ),
        ObsProfile(
            name="pi05",
            description=(
                "π0.5 (lerobot/pi05_base, vllm_omni/deploy/pi05.yaml): three cameras and a 32-wide state. "
                "The state width must match the checkpoint; set it with --state-dim for fine-tuned ones."
            ),
            template=_PI_TEMPLATE,
            default_image_resolution=(224, 224),
            default_prompt="put the bowl on the plate",
        ),
        ObsProfile(
            name="gr00t-droid",
            description=(
                "GR00T-N1.7, OXE_DROID embodiment (tests/helpers/client.py); "
                "eef_9d is zero position with identity rotation."
            ),
            template={
                "video": {
                    "exterior_image_1_left": Image(leading=(1, 2)),
                    "wrist_image_left": Image(leading=(1, 2)),
                },
                "state": {
                    "eef_9d": _GR00T_IDENTITY_EEF_9D,
                    "gripper_position": Array((1, 1, 1), fill=0.0),
                    "joint_position": Array((1, 1, 7), state=True),
                },
                "language": {"annotation.language.language_instruction": Prompt(nest=2)},
            },
            default_image_resolution=(180, 320),
            default_prompt="pick up the object",
        ),
        ObsProfile(
            name="dreamzero-droid",
            description=(
                "DreamZero-DROID (examples/online_serving/dreamzero/openpi_client.py): two exterior "
                "cameras and a wrist camera, one frame on a session's first request and four after."
            ),
            template={
                "observation/exterior_image_0_left": Image(history=4),
                "observation/exterior_image_1_left": Image(history=4),
                "observation/wrist_image_left": Image(history=4),
                "observation/joint_position": Array((7,), state=True),
                "observation/cartesian_position": Array((6,), fill=0.0),
                "observation/gripper_position": Array((1,)),
                "prompt": Prompt(),
            },
            default_image_resolution=(180, 320),
            default_prompt=(
                "Move the pan forward and use the brush in the middle of the plates to brush the inside of the pan"
            ),
        ),
    )
}


def image_resolution(handshake: Mapping[str, Any], profile: ObsProfile) -> tuple[int, int]:
    """(H, W) from the handshake, else the profile default."""
    value = handshake.get("image_resolution")
    if value is None:
        return profile.default_image_resolution
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"handshake image_resolution must be [H, W], got {value!r}")
    height, width = (int(v) for v in value)
    if height < 1 or width < 1:
        raise ValueError(f"handshake image_resolution must be positive, got {value!r}")
    return height, width


def _has_history(node: Any) -> bool:
    """Whether a template sends frame history after a session's first request."""
    if isinstance(node, Mapping):
        return any(_has_history(value) for value in node.values())
    return isinstance(node, Image) and node.history > 1


class ObservationFactory:
    """Builds one robot's observations from a profile, reproducibly.

    Robot ``robot_id`` draws from a generator seeded by ``(seed, robot_id)``, so
    the same stream can be replayed by a single robot to compare actions.
    ``static=True`` reuses the first observation (cheapest client side).
    """

    def __init__(
        self,
        profile: ObsProfile,
        handshake: Mapping[str, Any],
        *,
        robot_id: int,
        seed: int = 0,
        prompt: str | None = None,
        state_dim: int | None = None,
        static: bool = False,
    ) -> None:
        self.profile = profile
        self.resolution = image_resolution(handshake, profile)
        self.prompt = prompt if prompt is not None else profile.default_prompt
        self.state_dim = state_dim
        self.static = static
        self._rng = np.random.default_rng([seed, robot_id])
        self._cached: dict[bool, dict[str, Any]] = {}
        self._has_history = _has_history(profile.template)

    def next(self, first: bool = True) -> dict[str, Any]:
        """The robot's next observation, as a fresh dict. ``first`` marks the
        first request of a session, which carries no frame history."""
        first = first or not self._has_history
        if self.static and first in self._cached:
            return dict(self._cached[first])
        obs = self._build(self.profile.template, first)
        if self.static:
            self._cached[first] = obs
        return dict(obs)

    def _build(self, node: Any, first: bool) -> Any:
        """Fill one template node: images, arrays and prompts become values."""
        if isinstance(node, Mapping):
            return {key: self._build(value, first) for key, value in node.items()}
        if isinstance(node, Image):
            height, width = self.resolution
            frames = () if first or node.history == 1 else (node.history,)
            return self._rng.integers(0, 256, size=(*node.leading, *frames, height, width, 3), dtype=np.uint8)
        if isinstance(node, Array):
            shape = node.shape
            if node.state and self.state_dim is not None:
                shape = (*shape[:-1], self.state_dim)
            if node.values is not None:
                return np.broadcast_to(np.asarray(node.values, dtype=node.dtype), shape).copy()
            if node.fill is not None:
                return np.full(shape, node.fill, dtype=node.dtype)
            return self._rng.uniform(-1.0, 1.0, size=shape).astype(node.dtype)
        if isinstance(node, Prompt):
            value: Any = self.prompt
            for _ in range(node.nest):
                value = [value]
            return value
        return node


MODES = ("closed", "paced", "async")


@dataclass(frozen=True)
class Pacing:
    """How a robot consumes action chunks and when it asks for the next one.

    - ``closed``: ask again as soon as a chunk arrives (peak load; no robot time).
    - ``paced``: execute ``exec_steps`` actions at ``control_hz``, then send the
      next observation and hold still until the reply (synchronous execution).
    - ``async``: send the next observation while ``prefetch_steps`` actions of
      the current chunk are still left; the reply must arrive before they run out.
    """

    mode: str
    control_hz: float = 0.0
    exec_steps: int = 0
    prefetch_steps: int = 0

    def __post_init__(self) -> None:
        """Reject mode and step combinations that cannot pace a robot."""
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {self.mode!r}")
        if self.mode == "closed":
            return
        if not (self.control_hz > 0 and math.isfinite(self.control_hz)):
            raise ValueError(f"{self.mode} mode needs control_hz > 0")
        if self.exec_steps < 1:
            raise ValueError(f"{self.mode} mode needs exec_steps >= 1")
        if self.mode == "paced" and self.prefetch_steps != 0:
            raise ValueError("paced mode does not prefetch; use async mode with prefetch_steps")
        if self.mode == "async" and not 1 <= self.prefetch_steps <= self.exec_steps:
            raise ValueError("async mode needs 1 <= prefetch_steps <= exec_steps")

    @property
    def step_s(self) -> float:
        """Seconds per action at ``control_hz`` (0 in closed mode)."""
        return 1.0 / self.control_hz if self.mode != "closed" else 0.0

    @property
    def chunk_s(self) -> float:
        """Wall time to execute one chunk's ``exec_steps`` actions."""
        return self.exec_steps * self.step_s

    @property
    def budget_s(self) -> float:
        """How long the robot can keep moving after sending an observation."""
        return self.prefetch_steps * self.step_s

    def default_slo_s(self) -> float | None:
        """The natural deadline of a request, if the mode has one.

        In async mode the chunk must arrive before the prefetched actions run
        out. Paced and closed modes have no deadline of their own.
        """
        return self.budget_s if self.mode == "async" else None

    def after_reply(
        self, t_send: float, t_recv: float, runs_out: float | None = None, ok: bool = True
    ) -> tuple[float, float, float]:
        """Return ``(stall_s, next_send, runs_out)`` for a request sent at
        ``t_send`` and answered at ``t_recv``.

        ``runs_out`` is when the robot's current chunk is used up, ``None`` if
        it has none (a session's first request). ``stall_s`` is the time the
        robot had no action to execute before the reply, so a send that went out
        late is counted too. The new chunk starts once the old one is used up or
        the reply arrives, whichever is later; the next request goes out when
        ``prefetch_steps`` of its actions are left. A failed request (``ok`` false)
        brings no chunk, so the robot asks again at once.
        """
        if t_recv < t_send:
            raise ValueError("reply before send")
        if self.mode == "closed":
            return 0.0, t_recv, t_recv
        runs_out = t_send if runs_out is None else runs_out
        stall_s = max(0.0, t_recv - runs_out)
        if not ok:
            return stall_s, t_recv, max(runs_out, t_recv)
        chunk_end = max(t_recv, runs_out) + self.chunk_s
        return stall_s, chunk_end - self.budget_s, chunk_end

    def start_offset(self, robot_id: int, num_robots: int) -> float:
        """Spread robots' first requests evenly over one chunk period, so that
        paced robots do not all arrive at the same instant."""
        if self.mode == "closed" or num_robots <= 1:
            return 0.0
        return self.chunk_s * robot_id / num_robots
