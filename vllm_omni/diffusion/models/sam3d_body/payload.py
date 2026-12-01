# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The ``video_bodies`` payload the SAM 3D Body pipeline hands to the API server.

``VideoBodiesPayload`` is the dictionary that crosses the worker boundary.
``BODY_FIELDS`` names its per-body float32 arrays, in response order, and maps
each to the network output it is read from; the pipeline fills them and the
API server renders them, so both sides share this one list.

This module is torch-free.
"""

from __future__ import annotations

from typing import TypedDict

import numpy as np

BODY_FIELDS: dict[str, str] = {
    "focal_length": "focal_length",
    "camera_translation": "pred_cam_t",
    "keypoints_3d": "pred_keypoints_3d",
    "keypoints_2d": "pred_keypoints_2d",
    "global_rotation": "global_rot",
    "body_pose": "body_pose",
    "hand_pose": "hand",
    "shape": "shape",
    "scale": "scale",
}


class VideoBodiesPayload(TypedDict, total=False):
    """Bodies of one request.

    ``width``, ``height``, ``fps`` and ``num_frames`` describe the video and
    ``frames`` lists the requested frame indices in order. The remaining
    entries hold one row per body, ordered by frame and then by request order,
    and are absent when the request lists no person: ``frame_index`` and ``id``
    (int32), ``box`` (float32 ``[N, 4]``) and the float32 arrays of
    ``BODY_FIELDS``. ``vertices`` (float16 ``[N, V, 3]``) and ``faces`` (int32
    ``[F, 3]``) are present when meshes were requested; ``vertices`` only when
    there is at least one body.
    """

    width: int
    height: int
    fps: float | None
    num_frames: int
    frames: list[int]
    frame_index: np.ndarray
    id: np.ndarray
    box: np.ndarray
    focal_length: np.ndarray
    camera_translation: np.ndarray
    keypoints_3d: np.ndarray
    keypoints_2d: np.ndarray
    global_rotation: np.ndarray
    body_pose: np.ndarray
    hand_pose: np.ndarray
    shape: np.ndarray
    scale: np.ndarray
    vertices: np.ndarray
    faces: np.ndarray
