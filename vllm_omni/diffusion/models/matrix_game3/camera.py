# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Camera trajectory, Plücker rays and memory retrieval for Matrix-Game 3.0.

Ported from ``utils/utils.py`` and ``utils/cam_utils.py`` of the reference
``Matrix-Game-3`` code. Poses are integrated from keyboard/mouse actions.
"""

from __future__ import annotations

import math

import numpy as np
import torch

_MOVE_STEP = 12.35  # world units per frame for one WASD direction
_DIAGONAL_STEP = 8.73  # _MOVE_STEP / sqrt(2)
_MOUSE_DEGREES = 15.0  # degrees per unit of mouse input
_MOUSE_DEADZONE = 0.02
# Maps the camera axes (x right, y down, z forward) onto the world frame.
_CAMERA_TO_WORLD = np.array([[0, 0, 1], [1, 0, 0], [0, -1, 0]], dtype=np.float64)


def poses_from_actions(keyboard: np.ndarray, mouse: np.ndarray) -> torch.Tensor:
    """Integrate per-frame actions into camera-to-world matrices [T, 4, 4] (float64).

    ``keyboard`` [T, 6] starts with W/S/A/D; ``mouse`` [T, 2] is (pitch, yaw) speed.
    """
    poses = np.zeros((len(keyboard), 5), dtype=np.float32)  # x, y, z, pitch, yaw
    for i in range(len(keyboard) - 1):
        x, y, z, pitch, yaw = poses[i]
        w, s, a, d = keyboard[i][:4]
        delta_pitch, delta_yaw = (_MOUSE_DEGREES * v if abs(v) >= _MOUSE_DEADZONE else 0.0 for v in mouse[i][:2])
        new_yaw = yaw + delta_yaw
        while new_yaw > 180:
            new_yaw -= 360
        while new_yaw < -180:
            new_yaw += 360
        forward = _MOVE_STEP if w > 0.5 and s < 0.5 else -_MOVE_STEP if s > 0.5 and w < 0.5 else 0.0
        right = _MOVE_STEP if d > 0.5 and a < 0.5 else -_MOVE_STEP if a > 0.5 and d < 0.5 else 0.0
        if forward and right:
            forward, right = math.copysign(_DIAGONAL_STEP, forward), math.copysign(_DIAGONAL_STEP, right)
        heading = np.deg2rad(float((yaw + new_yaw) / 2.0))
        poses[i + 1] = (
            x + math.cos(heading) * forward - math.sin(heading) * right,
            y + math.sin(heading) * forward + math.cos(heading) * right,
            z,
            pitch + delta_pitch,
            new_yaw,
        )

    pitch, yaw = np.radians(poses[:, 3].astype(np.float64)), np.radians(poses[:, 4].astype(np.float64))
    c2w = np.tile(np.eye(4), (len(poses), 1, 1))
    for i in range(len(poses)):
        rz = np.array([[np.cos(yaw[i]), -np.sin(yaw[i]), 0], [np.sin(yaw[i]), np.cos(yaw[i]), 0], [0, 0, 1]])
        ry = np.array([[np.cos(pitch[i]), 0, np.sin(pitch[i])], [0, 1, 0], [-np.sin(pitch[i]), 0, np.cos(pitch[i])]])
        c2w[i, :3, :3] = rz @ ry @ _CAMERA_TO_WORLD
        c2w[i, :3, 3] = poses[i, :3].astype(np.float64) * 0.01
    return torch.from_numpy(c2w)


def intrinsics(height: int, width: int) -> tuple[float, float, float, float]:
    """(fx, fy, cx, cy) of the 90-degree field of view camera."""
    tangent = np.tan(np.deg2rad(90) / 2)
    return width / (2 * tangent), height / (2 * tangent), width / 2, height / 2


def _invert(poses: torch.Tensor) -> torch.Tensor:
    inverse = torch.eye(4, dtype=poses.dtype, device=poses.device).repeat(poses.shape[0], 1, 1)
    inverse[:, :3, :3] = poses[:, :3, :3].transpose(-1, -2)
    inverse[:, :3, 3:] = -inverse[:, :3, :3] @ poses[:, :3, 3:]
    return inverse


def relative_poses(c2ws: torch.Tensor, framewise: bool) -> torch.Tensor:
    """Poses relative to the first one (or to the previous one), translations scaled to unit max norm."""
    relative = _invert(c2ws[:1]) @ c2ws
    relative[0] = torch.eye(4, dtype=c2ws.dtype, device=c2ws.device)
    if framewise:
        relative[1:] = _invert(relative[:-1]) @ relative[1:]
    max_norm = relative[:, :3, 3].norm(dim=-1).max()
    if max_norm > 0:
        relative[:, :3, 3] /= max_norm
    return relative


def plucker_rays(poses: torch.Tensor, height: int, width: int, latent_height: int, latent_width: int) -> torch.Tensor:
    """Per-pixel (origin, direction) rays folded to latent resolution: [1, 6 * f_h * f_w, F, lat_h, lat_w]."""
    fx, fy, cx, cy = intrinsics(height, width)
    ys, xs = torch.meshgrid(
        torch.arange(height, dtype=poses.dtype, device=poses.device) + 0.5,
        torch.arange(width, dtype=poses.dtype, device=poses.device) + 0.5,
        indexing="ij",
    )
    directions = torch.stack([(xs - cx) / fx, (ys - cy) / fy, torch.ones_like(xs)], dim=-1)
    directions = directions / directions.norm(dim=-1, keepdim=True)
    rays_d = torch.einsum("hwj,fij->fhwi", directions, poses[:, :3, :3])
    rays_o = poses[:, None, None, :3, 3].expand_as(rays_d)
    rays = torch.cat([rays_o, rays_d], dim=-1)  # [F, H, W, 6]
    frames, fold_h, fold_w = poses.shape[0], height // latent_height, width // latent_width
    rays = rays.view(frames, latent_height, fold_h, latent_width, fold_w, 6)
    return rays.permute(5, 2, 4, 0, 1, 3).reshape(1, -1, frames, latent_height, latent_width)


def select_memory_frames(c2ws: torch.Tensor, start_frame: int, query_frames: list[int]) -> list[int]:
    """For each query frame, the earlier frame (in ``[1, start_frame)``) whose view overlaps it most."""
    width, height, near, far = 1280, 720, 0.1, 30.0
    fx, fy = intrinsics(height, width)[:2]
    c2ws = c2ws.float()
    candidates = torch.arange(1, start_frame, device=c2ws.device)
    w2c = _invert(c2ws[candidates])

    grid = torch.linspace(-1, 1, 10, device=c2ws.device)
    gx, gy, gz = torch.meshgrid(grid, grid, torch.linspace(near, far, 10, device=c2ws.device), indexing="ij")
    gx, gy, gz = gx.reshape(-1), gy.reshape(-1), gz.reshape(-1)
    points = torch.stack([gx * gz * (width / (2 * fx)), gy * gz * (height / (2 * fy)), gz])

    selected = []
    for frame in query_frames:
        world = c2ws[frame, :3, :3] @ points + c2ws[frame, :3, 3:]
        local = w2c[:, :3, :3] @ world + w2c[:, :3, 3:]
        x, y, z = local.unbind(1)
        u = x * fx / z.clamp(min=1e-6) + width / 2
        v = y * fy / z.clamp(min=1e-6) + height / 2
        visible = (z > near) & (z < far) & (u >= 0) & (u <= width) & (v >= 0) & (v <= height)
        selected.append(int(candidates[visible.float().mean(dim=1).argmax()]))
    return selected
