# SPDX-License-Identifier: LicenseRef-SAM-License
# SPDX-FileCopyrightText: Copyright (c) Meta Platforms, Inc. and affiliates.
"""Person-crop preprocessing: from a pixel box to the square network input.

``crop_transform`` turns an ``[x0, y0, x1, y1]`` box into the crop geometry,
``warp_crop`` cuts the crop out of an image or mask, and ``default_intrinsics``
is the camera assumed when none is given.

As in the reference, a box is read as corner coordinates: its width is
``x1 - x0``. It is enlarged by ``BBOX_PADDING``, widened or heightened to the
``PRIOR_ASPECT_RATIO`` of 3:4 and then made square. The arithmetic keeps the
reference's precision step by step (float32 box arithmetic, a float32 point
triple for the affine fit), so crops and crop geometry are bit-identical to it.

Derived from facebookresearch/sam-3d-body, commit
b5c765a0d89d789985e186d396315e7590887b94:
  sam_3d_body/data/transforms/common.py (GetBBoxCenterScale, TopdownAffine)
  sam_3d_body/data/transforms/bbox_utils.py (bbox_xyxy2cs, fix_aspect_ratio, get_warp_matrix)
  sam_3d_body/data/utils/prepare_batch.py (default camera intrinsics)
Distributed under the SAM License, NOT under Apache-2.0. See LICENSE and
NOTICE in this directory.
"""

from __future__ import annotations

import cv2
import numpy as np

BBOX_PADDING = 1.25
PRIOR_ASPECT_RATIO = 0.75


def crop_transform(box: np.ndarray, size: int, min_side: float = 0.0) -> tuple[np.ndarray, np.float32, np.ndarray]:
    """Compute the square crop around a pixel box.

    Args:
        box: ``[x0, y0, x1, y1]`` corner coordinates in image pixels.
        size: Side of the network input in pixels.
        min_side: Lower bound of the crop side in image pixels. The reference
            has none; a box that collapses to a point needs one to keep the
            affine fit defined.

    Returns:
        ``(center, side, affine)``: the crop center ``[2]`` and side length in
        image pixels (float32) and the ``[2, 3]`` float64 matrix that maps
        image pixels to pixels of the ``size`` x ``size`` crop. The affine fit
        uses three point pairs: the center, the point half a side above it and
        their right-angle companion.
    """
    x0, y0, x1, y1 = np.asarray(box, dtype=np.float32)
    center = np.array([x0 + x1, y0 + y1], dtype=np.float32) * np.float32(0.5)
    width, height = (x1 - x0) * np.float32(BBOX_PADDING), (y1 - y0) * np.float32(BBOX_PADDING)
    aspect = np.float32(PRIOR_ASPECT_RATIO)
    if width > height * aspect:
        height = width / aspect
    else:
        width = height * aspect
    side = np.float32(max(width, height, np.float32(min_side)))

    src = np.zeros((3, 2), dtype=np.float32)
    src[0] = center
    src[1] = center.astype(np.float64) + np.array([0.0, float(side) * -0.5])
    src[2] = _third_point(src[0], src[1])
    dst = np.zeros((3, 2), dtype=np.float32)
    dst[0] = [size * 0.5, size * 0.5]
    dst[1] = [size * 0.5, 0.0]
    dst[2] = _third_point(dst[0], dst[1])
    return center, side, cv2.getAffineTransform(src, dst)


def _third_point(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return ``a - b`` rotated by 90 degrees around ``b``, as a float32 ``[2]`` point."""
    direction = a - b
    return b + np.array([-direction[1], direction[0]], dtype=np.float32)


def warp_crop(image: np.ndarray, affine: np.ndarray, size: int) -> np.ndarray:
    """Cut a bilinear crop out of an image or mask.

    Args:
        image: ``[H, W]`` or ``[H, W, C]`` uint8.
        affine: ``[2, 3]`` image-to-crop matrix from ``crop_transform``.
        size: Side of the crop in pixels.

    Returns:
        The ``size`` x ``size`` uint8 crop; pixels outside the image are 0.
    """
    return cv2.warpAffine(image, affine, (size, size), flags=cv2.INTER_LINEAR)


def default_intrinsics(width: int, height: int) -> np.ndarray:
    """Build the reference's intrinsics for an unknown camera.

    Args:
        width: Image width in pixels.
        height: Image height in pixels.

    Returns:
        A float32 ``[3, 3]`` pinhole matrix whose focal length is the image
        diagonal and whose principal point is the image center.
    """
    focal = (height**2 + width**2) ** 0.5
    return np.array([[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]], dtype=np.float32)
