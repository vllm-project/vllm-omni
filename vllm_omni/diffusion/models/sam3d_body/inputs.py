# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Request inputs of SAM 3D Body: per-frame person prompts, masks and camera intrinsics.

``parse_frames`` validates the ``frames`` structure, which is the ``frames``
array of a ``/v1/videos/segmentations`` response, so tracked people can be
passed on unchanged::

    [{"frame_index": 0, "instances": [{"id": 0, "box": [x0, y0, x1, y1], "mask": {"size": [h, w], "counts": [...]}}]}]

``parse_intrinsics`` validates camera matrices and ``decode_rle`` decodes a
mask. Geometry is validated after the cast to float32, the precision the
network computes in, so that a value which only overflows or collapses there
is rejected or handled before any model work.

Limits, and what they bound:

* ``MAX_VIDEO_FRAMES``: one video runs inside a single uninterruptible
  forward, so its length is capped like the sibling video endpoints.
* ``MAX_BODIES``: person instances per request over all frames. At the
  measured cost per body this bounds a request to about half a minute of GPU
  time and its JSON response to about 30 MB.
* ``MAX_BODIES_WITH_VERTICES``: with meshes, a body adds 110 kB of float16
  vertices, about 150 MB of base64 at this cap.
* ``MAX_BOX_COORDINATE``, ``MIN_FOCAL_LENGTH``, ``MAX_INTRINSIC``: magnitudes
  in pixels beyond any real video, which keep the crop and ray arithmetic
  finite.

Only torch-free code lives here: the API server validates requests with it
before the upload reaches the model.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass

import numpy as np

MAX_VIDEO_FRAMES = 2048
MAX_BODIES = 4096
MAX_BODIES_WITH_VERTICES = 1024
MAX_BOX_COORDINATE = 1e6
MIN_FOCAL_LENGTH = 1.0
MAX_INTRINSIC = 1e7
_INT32_MIN, _INT32_MAX = -(2**31), 2**31 - 1
_FLOAT64_INT_LIMIT = int(sys.float_info.max)


@dataclass(frozen=True)
class BodyPrompt:
    """One person on one frame.

    Attributes:
        id: Instance id, within int32.
        box: ``(x0, y0, x1, y1)`` in pixels, float32-exact, with ``x0 <= x1``
            and ``y0 <= y1``.
        mask_size: ``(height, width)`` of the mask, or ``None`` without a mask.
        mask_counts: COCO uncompressed RLE run lengths, or ``None``.
    """

    id: int
    box: tuple[float, float, float, float]
    mask_size: tuple[int, int] | None = None
    mask_counts: tuple[int, ...] | None = None


def _is_int(value: object) -> bool:
    """Tell whether ``value`` is an integer and not a boolean."""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: object) -> bool:
    """Tell whether ``value`` is a number that float64 holds as a finite value.

    Booleans are not numbers here. An integer beyond the float64 range, which
    JSON can spell and Python cannot convert, is not one either; the check
    never raises.
    """
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return -_FLOAT64_INT_LIMIT <= value <= _FLOAT64_INT_LIMIT
    return isinstance(value, float) and math.isfinite(value)


def _parse_box(where: str, box: object) -> tuple[float, float, float, float]:
    """Validate one pixel box.

    Args:
        where: Prefix of the error message naming the frame.
        box: The request's ``box`` value.

    Returns:
        ``(x0, y0, x1, y1)`` as float32-exact Python floats.

    Raises:
        ValueError: ``box`` is not four finite numbers, a coordinate exceeds
            ``MAX_BOX_COORDINATE`` in magnitude, or ``x0 > x1`` or ``y0 > y1``.
    """
    if not isinstance(box, (list, tuple)) or len(box) != 4 or not all(_is_number(value) for value in box):
        raise ValueError(f"{where}: box must be [x0, y0, x1, y1] in pixels, got {box!r}")
    with np.errstate(over="ignore"):
        x0, y0, x1, y1 = (float(value) for value in np.array(box, dtype=np.float64).astype(np.float32))
    if not all(abs(value) <= MAX_BOX_COORDINATE for value in (x0, y0, x1, y1)):
        raise ValueError(f"{where}: box {box!r} has a coordinate beyond {MAX_BOX_COORDINATE:.0e} pixels")
    if x0 > x1 or y0 > y1:
        raise ValueError(f"{where}: box {box!r} needs x0 <= x1 and y0 <= y1")
    return x0, y0, x1, y1


def _parse_instance(frame_index: int, instance: object) -> BodyPrompt:
    """Validate one instance of a frame.

    Keys other than ``id``, ``box`` and ``mask`` (such as ``score``) are
    ignored.

    Args:
        frame_index: The frame the instance belongs to, for error messages.
        instance: The request's instance object.

    Returns:
        The prompt.

    Raises:
        ValueError: The instance is not an object with an int32 ``id`` and a
            valid ``box``, or its ``mask`` is not COCO uncompressed RLE whose
            runs cover ``size``.
    """
    where = f"SAM 3D Body frame {frame_index}"
    if not isinstance(instance, dict):
        raise ValueError(f"{where}: every instance needs an integer 'id' and a 'box'")
    instance_id = instance.get("id")
    if not isinstance(instance_id, int) or isinstance(instance_id, bool):
        raise ValueError(f"{where}: every instance needs an integer 'id' and a 'box'")
    if not _INT32_MIN <= instance_id <= _INT32_MAX:
        raise ValueError(f"{where}: id {instance_id} does not fit in 32 bits")
    box = _parse_box(where, instance.get("box"))
    mask = instance.get("mask")
    if mask is None:
        return BodyPrompt(instance_id, box)
    size = mask.get("size") if isinstance(mask, dict) else None
    counts = mask.get("counts") if isinstance(mask, dict) else None
    if (
        not isinstance(size, (list, tuple))
        or len(size) != 2
        or not all(_is_int(value) and value > 0 for value in size)
        or not isinstance(counts, (list, tuple))
        or not all(_is_int(value) and value >= 0 for value in counts)
        or sum(counts) != size[0] * size[1]
    ):
        raise ValueError(
            f"{where}: mask must be COCO uncompressed RLE, "
            '{"size": [height, width], "counts": [...]} with column-major runs that cover the image'
        )
    return BodyPrompt(instance_id, box, (size[0], size[1]), tuple(counts))


def parse_frames(frames: object) -> dict[int, list[BodyPrompt]]:
    """Validate the ``frames`` request structure.

    Args:
        frames: The decoded JSON value.

    Returns:
        ``{frame_index: prompts}`` in frame order. Frames without instances
        are kept (they come back empty).

    Raises:
        ValueError: The structure is malformed, a frame or an id within a
            frame repeats, a frame index reaches ``MAX_VIDEO_FRAMES``, or the
            request lists more than ``MAX_BODIES`` instances in total.
    """
    if not isinstance(frames, list) or not frames:
        raise ValueError(
            "SAM 3D Body frames must be a non-empty list of "
            '{"frame_index": i, "instances": [{"id": .., "box": [x0, y0, x1, y1], "mask": ..}]}'
        )
    parsed: dict[int, list[BodyPrompt]] = {}
    total = 0
    for frame in frames:
        index = frame.get("frame_index") if isinstance(frame, dict) else None
        instances = frame.get("instances") if isinstance(frame, dict) else None
        if not isinstance(index, int) or isinstance(index, bool) or index < 0 or not isinstance(instances, list):
            raise ValueError("SAM 3D Body frames entries need a non-negative integer 'frame_index' and 'instances'")
        if index in parsed:
            raise ValueError(f"SAM 3D Body frames lists frame {index} more than once")
        if index >= MAX_VIDEO_FRAMES:
            raise ValueError(f"SAM 3D Body accepts at most {MAX_VIDEO_FRAMES} frames, got frame_index {index}")
        total += len(instances)
        if total > MAX_BODIES:
            raise ValueError(f"SAM 3D Body accepts at most {MAX_BODIES} person instances per request")
        prompts = [_parse_instance(index, instance) for instance in instances]
        if len({prompt.id for prompt in prompts}) != len(prompts):
            raise ValueError(f"SAM 3D Body frame {index}: instance ids must be distinct")
        parsed[index] = prompts
    return dict(sorted(parsed.items()))


def check_vertices_limit(prompts: dict[int, list[BodyPrompt]]) -> None:
    """Check that a request may return meshes.

    Args:
        prompts: The parsed frames.

    Raises:
        ValueError: The request lists more than ``MAX_BODIES_WITH_VERTICES``
            instances.
    """
    if sum(len(people) for people in prompts.values()) > MAX_BODIES_WITH_VERTICES:
        raise ValueError(
            f"SAM 3D Body returns the meshes of at most {MAX_BODIES_WITH_VERTICES} person instances per request"
        )


def _parse_matrix(value: object, what: str) -> np.ndarray:
    """Validate one camera matrix.

    Args:
        value: The request's matrix.
        what: Name of the matrix for error messages.

    Returns:
        The float32 ``[3, 3]`` matrix.

    Raises:
        ValueError: ``value`` is not a 3x3 list of finite numbers, or, after
            the cast to float32, not a pinhole matrix
            ``[[fx, 0, cx], [0, fy, cy], [0, 0, 1]]`` with focal lengths in
            ``[MIN_FOCAL_LENGTH, MAX_INTRINSIC]`` and a principal point within
            ``MAX_INTRINSIC`` pixels.
    """
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 3
        or not all(isinstance(row, (list, tuple)) and len(row) == 3 for row in value)
        or not all(_is_number(entry) for row in value for entry in row)
    ):
        raise ValueError(f"SAM 3D Body {what} must be a 3x3 matrix [[fx, 0, cx], [0, fy, cy], [0, 0, 1]] in pixels")
    with np.errstate(over="ignore"):
        matrix = np.array(value, dtype=np.float64).astype(np.float32)
    pinhole = matrix[0, 1] == 0 and matrix[1, 0] == 0 and matrix[2].tolist() == [0.0, 0.0, 1.0]
    focal = all(MIN_FOCAL_LENGTH <= matrix[axis, axis] <= MAX_INTRINSIC for axis in (0, 1))
    center = all(abs(matrix[axis, 2]) <= MAX_INTRINSIC for axis in (0, 1))
    if not (pinhole and focal and center):
        raise ValueError(
            f"SAM 3D Body {what} must be a pinhole matrix [[fx, 0, cx], [0, fy, cy], [0, 0, 1]] without skew, "
            f"with focal lengths from {MIN_FOCAL_LENGTH:g} to {MAX_INTRINSIC:.0e} pixels and a principal point "
            f"within {MAX_INTRINSIC:.0e} pixels, got {value!r}"
        )
    return matrix


def parse_intrinsics(intrinsics: object, frame_indices: list[int]) -> dict[int, np.ndarray] | None:
    """Validate the camera intrinsics of a request.

    Three forms are accepted: one 3x3 matrix for all frames (rows of numbers),
    a list with one 3x3 matrix per video frame, indexed by frame index (rows of
    rows), or an object that maps frame indices to 3x3 matrices.

    Args:
        intrinsics: The decoded JSON value, or ``None``.
        frame_indices: The requested frames; each needs a matrix.

    Returns:
        ``{frame_index: matrix}`` for the requested frames, or ``None`` to use
        the default intrinsics for every frame.

    Raises:
        ValueError: The value has none of the three forms, an object key is
            not a frame index or names a frame twice (``"0"`` and ``"00"``), a
            requested frame has no matrix, or a matrix is invalid.
    """
    if intrinsics is None:
        return None
    per_frame: dict[int, object] = {}
    if isinstance(intrinsics, dict):
        for key, value in intrinsics.items():
            if not (_is_int(key) or (isinstance(key, str) and key.isdecimal())):
                raise ValueError(f"SAM 3D Body intrinsics keys must be frame indices, got {key!r}")
            if int(key) in per_frame:
                raise ValueError(f"SAM 3D Body intrinsics list frame {int(key)} more than once")
            per_frame[int(key)] = value
    elif isinstance(intrinsics, (list, tuple)):
        if all(
            isinstance(row, (list, tuple)) and not any(isinstance(entry, (list, tuple, dict)) for entry in row)
            for row in intrinsics
        ):
            matrix = _parse_matrix(intrinsics, "intrinsics")
            return dict.fromkeys(frame_indices, matrix)
        per_frame = dict(enumerate(intrinsics))
    else:
        raise ValueError(
            "SAM 3D Body intrinsics must be one 3x3 matrix, a list of 3x3 matrices (one per video frame) "
            "or an object mapping frame indices to 3x3 matrices"
        )
    missing = [index for index in frame_indices if index not in per_frame]
    if missing:
        raise ValueError(f"SAM 3D Body intrinsics are missing for frame {missing[0]}")
    return {index: _parse_matrix(per_frame[index], f"intrinsics of frame {index}") for index in frame_indices}


def decode_rle(counts: tuple[int, ...] | list[int], height: int, width: int) -> np.ndarray:
    """Decode a COCO uncompressed RLE mask.

    Args:
        counts: Column-major run lengths, the first counting background; they
            must sum to ``height * width``.
        height: Mask height in pixels.
        width: Mask width in pixels.

    Returns:
        The ``[height, width]`` uint8 mask of zeros and ones.
    """
    values = (np.arange(len(counts)) % 2).astype(np.uint8)
    return np.repeat(values, counts).reshape((height, width), order="F")
