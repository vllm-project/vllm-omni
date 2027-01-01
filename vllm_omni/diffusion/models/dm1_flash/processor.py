# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""PiperX observations, DM1-Flash prompt construction and TCP restoration.

Joint frames adapted from Dexmal dexinf 5fe8c90, geometry/profiles.rs (Apache-2.0).
Translations are in metres and quaternions are scalar-first.
"""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import regex as re
import torch
from scipy.spatial.transform import Rotation
from tokenizers import Tokenizer

CAMERAS = ("head", "left_wrist", "right_wrist")
LABELS = ("Head image: ", "Left Wrist image: ", "Right Wrist image: ")
SYSTEM = (
    "<|im_start|>system\nYou are a robot assistant. Use the task instructions and available "
    "observations to guide your actions.<|im_end|>\n<|im_start|>user\n"
)
_OFFSETS = np.array(
    [[0, 0, 0.123], [0, 0, 0], [0.28503, 0, 0], [0.27364, 0, 0], [0.07466, 0, 0], [0, -0.035, 0], [0, 0, 0.14224]]
)
_FRAMES = Rotation.from_quat(
    np.roll(
        [
            [2.6794896585028633e-8, 0, 0, 0.9999999999999997],
            [0.7054776906589412, 0.7054777121328968, -0.04797093868020739, 0.04797097777198833],
            [0.15117460508505787, 0, 0, 0.9885070757346033],
            [0.9991873758073309, 0, 0, 0.040306178524634466],
            [0.5000000133974483, -0.4999999999999998, 0.4999999999999998, 0.49999998660255174],
            [0.7071067906599741, 0.707106771713121, 0, 0],
            [0.5, 0.5, -0.5, 0.5],
        ],
        -1,
        axis=1,
    )
)
_ACTIVE = np.r_[7:14, 21:28]


def task_body(instruction: str) -> str:
    if not isinstance(instruction, str) or not 1 <= len(instruction.strip()) <= 4096:
        raise ValueError("DM1-Flash requires a task of 1 to 4096 characters")
    if "<|" in instruction or "<reference_image_object>" in instruction:
        raise ValueError("Invalid DM1-Flash task marker")
    text = re.sub(r"^(?:task\s*:\s*)+", "", instruction.strip(), flags=re.I)
    lines = (re.sub(r"[ \t\r\f\v]+", " ", line.strip()) for line in text.split("\n"))
    text = "\n".join(filter(None, lines)).rstrip(".!?。！？…").strip()
    if text.lower() in ("", "none", "null", "nan"):
        raise ValueError("Empty DM1-Flash task")
    return text


def tcp_anchor(state, space: str) -> np.ndarray:
    """Convert left/right feedback into canonical contact poses in each arm's base."""
    values = np.asarray(state, dtype=np.float64)
    if values.shape != (14,) or not np.isfinite(values).all():
        raise ValueError("PiperX requires 14 finite state values, left arm first")
    poses = values.reshape(2, 7).copy()
    if space == "joint":
        pos = np.zeros((2, 3))
        rot = Rotation.identity(2)
        for i, offset in enumerate(_OFFSETS):
            pos += rot.apply(offset)
            rot = rot * _FRAMES[i]
            if i < 6:
                rot = rot * Rotation.from_euler("z", poses[:, i : i + 1])
        poses[:, :3] = pos
        poses[:, 3:6] = rot.as_rotvec()
    elif space != "tcp" or np.abs(poses[:, :3]).max() > 4:
        raise ValueError("Expected joint radians or canonical TCP feedback in metres and radians")
    opening = poses[:, 6]
    opening[opening == np.float32(0.07)] = 0.07
    if np.any((opening < 0) | (opening > 0.07)):
        raise ValueError("PiperX opening must be in [0, 0.07] metres")
    return poses


def restore_tcp(raw: np.ndarray, anchor: np.ndarray, limits: np.ndarray) -> np.ndarray:
    """The policy predicts deltas relative to one measurement, never a cumulative sum."""
    if raw.shape != (50, 64) or not np.isfinite(raw).all():
        raise ValueError("Expected finite DM1-Flash output [50,64]")
    lo, hi = limits[:, _ACTIVE]
    x = raw[:, _ACTIVE].astype(np.float32)
    delta = ((x + 1) * 0.5 * (hi - lo) + lo).reshape(50, 2, 7)
    grip = np.clip(x[:, 6::7], lo[6::7], hi[6::7])
    absolute = np.empty_like(delta)
    for arm in range(2):
        r = Rotation.from_rotvec(anchor[arm, 3:6])
        absolute[:, arm, :3] = anchor[arm, :3] + r.apply(delta[:, arm, :3])
        absolute[:, arm, 3:6] = (r * Rotation.from_rotvec(delta[:, arm, 3:6])).as_rotvec()
        absolute[:, arm, 6] = np.clip(anchor[arm, 6] / 0.07 + grip[:, arm].astype(np.float64), 0, 1) * 0.07
    if not np.isfinite(absolute).all():
        raise ValueError("Non-finite restored TCP targets")
    return absolute.reshape(50, 14)


class Processor:
    def __init__(self, directory: Path):
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.pad = self.tokenizer.token_to_id("<|image_pad|>")
        if self.pad != 248056:
            raise ValueError("Incompatible DM1-Flash tokenizer")
        stats = json.loads((directory / "norm_stats.json").read_text())["norm_stats"]["action"]
        self.limits = np.asarray([stats["min"], stats["max"]], dtype=np.float32)
        if (
            self.limits.shape != (2, 64)
            or not np.isfinite(self.limits).all()
            or np.any(self.limits[0] > self.limits[1])
        ):
            raise ValueError("Invalid action normalization bounds")
        self.encode = lru_cache(maxsize=32)(self._encode)

    def _encode(self, task: str):
        """Encode only the user prefix consumed by the Non-Thinking action expert."""
        image = "<|vision_start|>" + "<|image_pad|>" * 300 + "<|vision_end|>"
        text = SYSTEM + f"Task: {task}.\n" + "".join(label + image for label in LABELS)
        ids = self.tokenizer.encode(text, add_special_tokens=False).ids
        if len(ids) > 4096:
            raise ValueError("Prompt exceeds DM1-Flash context")
        indices = np.flatnonzero(np.asarray(ids) == self.pad)
        if indices.size != 900:
            raise ValueError("Expected 300 patches per camera")
        axis = np.tile(np.arange(len(ids)), (3, 1))
        for group in indices.reshape(3, 300):
            start = group[0]
            axis[:, group] = axis[0, start] + np.stack(
                (np.zeros(300, dtype=int), np.arange(300) // 20, np.arange(300) % 20)
            )
            axis[:, group[-1] + 1 :] -= 280
        return (
            torch.tensor(ids, dtype=torch.long, device="cpu"),
            torch.from_numpy(indices),
            torch.from_numpy(axis),
            int(axis.max()) + 1,
        )

    def prepare(self, obs):
        if obs.get("robot", "piperx") != "piperx" or obs.get("control", "tcp") != "tcp":
            raise ValueError("DM1-Flash currently supports PiperX TCP output")
        if any(k in obs for k in ("history", "history_images", "video")):
            raise ValueError("DM1-Flash expects a synchronized current observation without history")
        thinking = any(obs.get(flag, False) is not False for flag in ("enable_cot", "enable_thinking", "thinking"))
        if thinking or obs.get("mode", "no_cot") != "no_cot":
            raise ValueError("DM1-Flash supports only Non-Thinking mode (enable_cot=False)")
        images = obs.get("images")
        if not isinstance(images, dict) or set(images) != set(CAMERAS):
            raise ValueError(f"images must contain exactly {CAMERAS}")
        views = [np.asarray(images[c]) for c in CAMERAS]
        if any(v.shape != (480, 640, 3) or v.dtype != np.uint8 for v in views):
            raise ValueError("Expected 480x640 RGB uint8 frames")
        anchor = tcp_anchor(obs.get("state"), obs.get("state_space", "joint"))
        return self.encode(task_body(obs.get("prompt"))), torch.from_numpy(np.stack(views)), anchor
