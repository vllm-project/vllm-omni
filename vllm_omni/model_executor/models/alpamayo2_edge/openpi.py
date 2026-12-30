# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Reasoning-stage prompt for Alpamayo 2 Edge OpenPI observations."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from transformers import AutoTokenizer

from vllm_omni.model_executor.models.alpamayo2_edge.processing import CAMERA_FRAME_COUNTS, build_trajectory_prompt

if TYPE_CHECKING:
    from vllm.config import ModelConfig


def _squeeze_leading(array: np.ndarray, ndim: int) -> np.ndarray:
    while array.ndim > ndim and array.shape[0] == 1:
        array = array[0]
    return array


def checked_camera_layout(policy_server_config: Mapping[str, Any]) -> dict[int, int]:
    layout = {
        int(camera): int(count)
        for camera, count in zip(
            policy_server_config["camera_indices"], policy_server_config["frames_per_camera"], strict=True
        )
    }
    if layout != CAMERA_FRAME_COUNTS:
        raise ValueError(f"policy_server_config camera layout {layout} must match the model's {CAMERA_FRAME_COUNTS}")
    return layout


class Alpamayo2EdgeOpenPIPrompt:
    """Build the reasoning stage's prompt from an OpenPI observation.

    Observation keys: ``image_frames``, ``N`` uint8 ``(3, H, W)`` frames (a
    list, since frames resized to their camera's pixel budget differ in size,
    or one ``(N, 3, H, W)`` array), with one ``camera_indices`` entry and one
    ``image_timestamps_us`` capture time per frame (any order), ``nav_text``
    (the navigation instruction),
    ``ego_history_xyz`` ``(20, 3)`` and ``ego_history_rot`` ``(20, 3, 3)``.
    Frames per camera are the model's (the deploy config's
    ``policy_server_config`` must match them); history length comes from it.
    The expert stage reads the ego history from the same observation.
    """

    def __init__(self, model_config: ModelConfig, policy_server_config: Mapping[str, Any]) -> None:
        self.config = model_config.hf_config
        self.camera_frame_counts = checked_camera_layout(policy_server_config)
        self.history_steps = int(policy_server_config["history_steps"])
        self.tokenizer = AutoTokenizer.from_pretrained(model_config.tokenizer, revision=model_config.tokenizer_revision)

    def build_prompt(self, obs: Mapping[str, Any]) -> dict[str, Any]:
        frames = [np.asarray(frame) for frame in obs["image_frames"]]
        for frame in frames:
            if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[0] != 3:
                raise ValueError(
                    f"image_frames must be uint8 (3, H, W) frames, one array or a list, got {frame.dtype} {frame.shape}"
                )
        cameras = np.asarray(obs["camera_indices"]).reshape(-1)
        timestamps = np.asarray(obs["image_timestamps_us"]).reshape(-1)
        if len(cameras) != len(frames) or len(timestamps) != len(frames):
            raise ValueError(
                f"camera_indices and image_timestamps_us must have one entry per frame ({len(frames)}), "
                f"got {len(cameras)} and {len(timestamps)}"
            )
        if not np.issubdtype(timestamps.dtype, np.integer):
            raise ValueError(f"image_timestamps_us must be integer microseconds, got {timestamps.dtype}")
        counts = dict(Counter(int(camera) for camera in cameras))
        if counts != self.camera_frame_counts:
            raise ValueError(f"camera_indices must hold frames per camera {self.camera_frame_counts}, got {counts}")
        nav_text = obs.get("nav_text")
        if isinstance(nav_text, bytes):
            nav_text = nav_text.decode()
        if not isinstance(nav_text, str) or not nav_text.strip():
            raise ValueError("nav_text must be a nonempty navigation instruction")
        history_xyz = _squeeze_leading(np.asarray(obs["ego_history_xyz"], dtype=np.float32), 2)
        history_rot = _squeeze_leading(np.asarray(obs["ego_history_rot"], dtype=np.float32), 3)
        if history_xyz.shape != (self.history_steps, 3) or history_rot.shape != (self.history_steps, 3, 3):
            raise ValueError(
                f"ego_history_xyz and ego_history_rot must be ({self.history_steps}, 3) and "
                f"({self.history_steps}, 3, 3), got {history_xyz.shape} and {history_rot.shape}"
            )
        return build_trajectory_prompt(
            self.tokenizer,
            self.config,
            frames=[torch.from_numpy(frame) for frame in frames],
            camera_indices=cameras.astype(np.int64).tolist(),
            timestamps_us=timestamps.astype(np.int64).tolist(),
            nav_text=nav_text,
            ego_history_xyz=torch.from_numpy(history_xyz),
        )
