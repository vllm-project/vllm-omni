# SPDX-License-Identifier: LicenseRef-SAM-License
# SPDX-FileCopyrightText: Copyright (c) Meta Platforms, Inc. and affiliates.
"""Conversions from the network's continuous pose vector to MHR rig parameters.

The decoder predicts rotations in continuous form: 6D (two matrix columns) for
3-DoF joints and (sin, cos) for 1-DoF joints. The rig takes Euler angles. The
index tables are the reference's and fix the layout of the 133 body pose
parameters and of the 27 parameters of one hand:

* ``BODY_3DOF_IDXS``: the (x, y, z) parameter indices of each 3-DoF body joint.
* ``BODY_1DOF_ROT_IDXS`` and ``BODY_1DOF_TRANS_IDXS``: the 1-DoF rotations and
  translations.
* ``BODY_HAND_IDXS``: the body pose parameters that belong to the hands. The
  body head zeroes them and poses the hands from the separate hand vector.
* ``HAND_DOFS``: the degrees of freedom of the 16 joints of one hand, in rig
  order.

Key functions: ``rot6d_to_rotmat`` and ``rotmat_to_euler_zyx`` for the global
rotation, ``body_cont_to_params`` and ``hand_cont_to_params`` for the joints.

Derived from facebookresearch/sam-3d-body, commit
b5c765a0d89d789985e186d396315e7590887b94:
  sam_3d_body/models/modules/mhr_utils.py
  sam_3d_body/models/modules/geometry_utils.py (rot6d_to_rotmat)
Distributed under the SAM License, NOT under Apache-2.0. See LICENSE and
NOTICE in this directory.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

BODY_POSE_DIM = 133
BODY_CONT_DIM = 260
HAND_CONT_DIM = 54

# fmt: off
BODY_3DOF_IDXS = (
    (0, 2, 4), (6, 8, 10), (12, 13, 14), (15, 16, 17), (18, 19, 20), (21, 22, 23), (24, 25, 26), (27, 28, 29),
    (34, 35, 36), (37, 38, 39), (44, 45, 46), (53, 54, 55), (64, 65, 66), (85, 69, 73), (86, 70, 79), (87, 71, 82),
    (88, 72, 76), (91, 92, 93), (112, 96, 100), (113, 97, 106), (114, 98, 109), (115, 99, 103), (130, 131, 132),
)
BODY_1DOF_ROT_IDXS = (
    1, 3, 5, 7, 9, 11, 30, 31, 32, 33, 40, 41, 42, 43, 47, 48, 49, 50, 51, 52, 56, 57, 58, 59, 60, 61, 62, 63, 67, 68,
    74, 75, 77, 78, 80, 81, 83, 84, 89, 90, 94, 95, 101, 102, 104, 105, 107, 108, 110, 111, 116, 117, 118, 119, 120,
    121, 122, 123,
)
BODY_1DOF_TRANS_IDXS = (124, 125, 126, 127, 128, 129)
BODY_HAND_IDXS = tuple(range(62, 116))
HAND_DOFS = (3, 1, 1, 3, 1, 1, 3, 1, 1, 3, 1, 1, 2, 3, 1, 1)
# fmt: on

_NUM_3DOF = 3 * len(BODY_3DOF_IDXS)
_NUM_1DOF = len(BODY_1DOF_ROT_IDXS)


def _hand_masks() -> tuple[list[int], list[int], list[int], list[int]]:
    """Locate the joints of one hand in its continuous and its parameter vector.

    Returns:
        Four index lists: the entries of 3-DoF joints and of 1- and 2-DoF
        joints in the 54-d continuous vector, then the same two groups in the
        27-d parameter vector.
    """
    cont_3dof, cont_1dof, param_3dof, param_1dof = [], [], [], []
    cont, param = 0, 0
    for dofs in HAND_DOFS:
        (cont_3dof if dofs == 3 else cont_1dof).extend(range(cont, cont + 2 * dofs))
        (param_3dof if dofs == 3 else param_1dof).extend(range(param, param + dofs))
        cont, param = cont + 2 * dofs, param + dofs
    return cont_3dof, cont_1dof, param_3dof, param_1dof


_HAND_CONT_3DOF, _HAND_CONT_1DOF, _HAND_PARAM_3DOF, _HAND_PARAM_1DOF = _hand_masks()


def rot6d_to_rotmat(x: torch.Tensor) -> torch.Tensor:
    """Complete a 6D rotation to a rotation matrix by Gram-Schmidt.

    Args:
        x: ``[B, 6]``, the first matrix column followed by the second.

    Returns:
        ``[B, 3, 3]`` rotation matrices.
    """
    x = x.reshape(-1, 2, 3).permute(0, 2, 1).contiguous()
    a1, a2 = x[:, :, 0], x[:, :, 1]
    b1 = F.normalize(a1)
    b2 = F.normalize(a2 - torch.einsum("bi,bi->b", b1, a2).unsqueeze(-1) * b1)
    b3 = torch.linalg.cross(b1, b2)
    return torch.stack((b1, b2, b3), dim=-1)


def rotmat_to_euler_zyx(rotmat: torch.Tensor) -> torch.Tensor:
    """Read intrinsic ZYX Euler angles off rotation matrices.

    The reference calls ``roma.rotmat_to_euler("ZYX", R)``; this closed form
    gives the same angles to float rounding away from the gimbal lock at
    ``y = +-pi/2``.

    Args:
        rotmat: ``[B, 3, 3]`` rotation matrices.

    Returns:
        ``[B, 3]`` angles ``(z, y, x)`` with ``R = Rz(z) @ Ry(y) @ Rx(x)``.
    """
    z = torch.atan2(rotmat[:, 1, 0], rotmat[:, 0, 0])
    y = torch.atan2(-rotmat[:, 2, 0], torch.hypot(rotmat[:, 0, 0], rotmat[:, 1, 0]))
    x = torch.atan2(rotmat[:, 2, 1], rotmat[:, 2, 2])
    return torch.stack((z, y, x), dim=-1)


def xyz_euler_from_6d(poses: torch.Tensor) -> torch.Tensor:
    """Convert 6D joint rotations to XYZ Euler angles.

    Args:
        poses: ``[..., 6]``, the first matrix column followed by the second.

    Returns:
        ``[..., 3]`` angles ``(x, y, z)`` with ``R = Rz(z) @ Ry(y) @ Rx(x)``.
        At the gimbal lock ``z`` is 0 and ``x`` carries the whole rotation.
    """
    x_raw, y_raw = poses[..., :3], poses[..., 3:]
    x = F.normalize(x_raw, dim=-1)
    z = F.normalize(torch.cross(x, y_raw, dim=-1), dim=-1)
    y = torch.cross(z, x, dim=-1)
    matrix = torch.stack([x, y, z], dim=-1)

    sy = torch.sqrt(matrix[..., 0, 0] * matrix[..., 0, 0] + matrix[..., 1, 0] * matrix[..., 1, 0])
    singular = (sy < 1e-6).float()
    euler_x = torch.atan2(matrix[..., 2, 1], matrix[..., 2, 2])
    euler_y = torch.atan2(-matrix[..., 2, 0], sy)
    euler_z = torch.atan2(matrix[..., 1, 0], matrix[..., 0, 0])
    singular_x = torch.atan2(-matrix[..., 1, 2], matrix[..., 1, 1])
    return torch.stack(
        [
            euler_x * (1 - singular) + singular_x * singular,
            euler_y,
            euler_z * (1 - singular),
        ],
        dim=-1,
    )


def body_cont_to_params(body_pose_cont: torch.Tensor) -> torch.Tensor:
    """Convert the continuous body pose to rig pose parameters.

    Args:
        body_pose_cont: ``[B, 260]``: 6D rotations of the 3-DoF joints, (sin,
            cos) pairs of the 1-DoF rotations, then the 1-DoF translations.

    Returns:
        ``[B, 133]`` Euler angles and translations in the rig's layout.

    Raises:
        ValueError: The last dimension is not 260.
    """
    if body_pose_cont.shape[-1] != BODY_CONT_DIM:
        raise ValueError(f"expected a {BODY_CONT_DIM}-d continuous body pose, got {body_pose_cont.shape[-1]}")
    device = body_pose_cont.device
    cont_3dof = body_pose_cont[..., : 2 * _NUM_3DOF].unflatten(-1, (-1, 6))
    cont_1dof = body_pose_cont[..., 2 * _NUM_3DOF : 2 * _NUM_3DOF + 2 * _NUM_1DOF].unflatten(-1, (-1, 2))
    params = body_pose_cont.new_zeros(*body_pose_cont.shape[:-1], BODY_POSE_DIM)
    params[..., torch.tensor(BODY_3DOF_IDXS, device=device).flatten()] = xyz_euler_from_6d(cont_3dof).flatten(-2, -1)
    params[..., torch.tensor(BODY_1DOF_ROT_IDXS, device=device)] = torch.atan2(cont_1dof[..., 0], cont_1dof[..., 1])
    params[..., torch.tensor(BODY_1DOF_TRANS_IDXS, device=device)] = body_pose_cont[
        ..., 2 * _NUM_3DOF + 2 * _NUM_1DOF :
    ]
    return params


def hand_cont_to_params(hand_cont: torch.Tensor) -> torch.Tensor:
    """Convert the continuous pose of one hand to rig pose parameters.

    Args:
        hand_cont: ``[B, 54]``, per joint a 6D rotation (3-DoF joints) or (sin,
            cos) pairs (1- and 2-DoF joints).

    Returns:
        ``[B, 27]`` Euler angles ordered by joint.

    Raises:
        ValueError: The last dimension is not 54.
    """
    if hand_cont.shape[-1] != HAND_CONT_DIM:
        raise ValueError(f"expected a {HAND_CONT_DIM}-d continuous hand pose, got {hand_cont.shape[-1]}")
    cont_3dof = hand_cont[..., _HAND_CONT_3DOF].unflatten(-1, (-1, 6))
    cont_1dof = hand_cont[..., _HAND_CONT_1DOF].unflatten(-1, (-1, 2))
    params = hand_cont.new_zeros(*hand_cont.shape[:-1], HAND_CONT_DIM // 2)
    params[..., _HAND_PARAM_3DOF] = xyz_euler_from_6d(cont_3dof).flatten(-2, -1)
    params[..., _HAND_PARAM_1DOF] = torch.atan2(cont_1dof[..., 0], cont_1dof[..., 1])
    return params
