# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Helpers for ``/v1/videos/bodies``: read the person prompts, validate the pipeline payload, build the response.

``read_json_form_field`` and ``parse_video_bodies_prompts`` turn the request's
JSON fields into pipeline ``extra_args``; ``extract_video_bodies`` and
``render_video_bodies_response`` turn the pipeline's ``VideoBodiesPayload``
into the response body.

Limits: ``VIDEO_BODIES_MAX_BYTES`` bounds the video upload, which is streamed
to request-scoped local storage that the worker decodes.
``VIDEO_BODIES_MAX_JSON_BYTES`` bounds a ``frames`` or ``intrinsics`` file
part. SAM 3 masks of two people in a 480x832 clip measured 1.8 kB of JSON per
instance on average and 4.4 kB at most, and run counts grow with the mask
width; the limit leaves 8 kB per instance at the request cap of 4096
instances.

Decoding and rendering run in worker threads but hold the interpreter lock, so
they still delay the server's other requests: by about 0.1 s for 4096
instances at the measured mask size, by about half a second for a ``frames``
part at the limit, and by about 0.7 s while the response for 4096 bodies is
rendered.
"""

from __future__ import annotations

import io
import json
import time
import zipfile
from collections.abc import Mapping
from http import HTTPStatus
from typing import cast

import numpy as np
import pybase64 as base64
from fastapi import HTTPException, Request, UploadFile

from vllm_omni.diffusion.models.sam3d_body.inputs import check_vertices_limit, parse_frames, parse_intrinsics
from vllm_omni.diffusion.models.sam3d_body.payload import BODY_FIELDS, VideoBodiesPayload
from vllm_omni.entrypoints.openai.app_state import _get_diffusion_od_config
from vllm_omni.entrypoints.openai.protocol.videos import VideoBodiesFrame, VideoBodiesResponse, VideoBody

VIDEO_BODIES_MAX_BYTES = 512 * 1024 * 1024
VIDEO_BODIES_MAX_JSON_BYTES = 32 * 1024 * 1024
VIDEO_BODIES_CONVENTION = (
    "Lengths in meters, camera axes x right, y down, z forward (OpenCV). keypoints_3d and vertices are relative "
    "to the body root; add camera_translation for camera coordinates. keypoints_2d = K @ (p / p.z) for "
    "p = keypoints_3d + camera_translation, in input-video pixels."
)
_MESH_ENTRIES = ("vertices", "faces", "frame_index", "id")


def supports_video_bodies(raw_request: Request, engine_client: object) -> bool:
    """Tell whether the served diffusion model declares ``/v1/videos/bodies`` support.

    Args:
        raw_request: The incoming request, for the application state.
        engine_client: The engine client serving the model.

    Returns:
        True when the model's metadata sets ``supports_video_bodies``.
    """
    from vllm_omni.diffusion.model_metadata import get_diffusion_model_metadata

    od_config = _get_diffusion_od_config(raw_request, engine_client)
    model_class_name = getattr(od_config, "model_class_name", None)
    return isinstance(model_class_name, str) and get_diffusion_model_metadata(model_class_name).supports_video_bodies


async def read_json_form_field(value: UploadFile | str | None, field: str) -> str | bytes | None:
    """Read a JSON form field that was sent inline or as a file part.

    Multipart form fields are limited to 1 MiB by the framework; larger JSON
    has to be uploaded as a file.

    Args:
        value: The form value.
        field: Name of the field, for the error message.

    Returns:
        The JSON text, or ``None`` when the field is absent.

    Raises:
        HTTPException: 400 when a file part exceeds
            ``VIDEO_BODIES_MAX_JSON_BYTES``.
    """
    if value is None or isinstance(value, str):
        return value
    data = await value.read(VIDEO_BODIES_MAX_JSON_BYTES + 1)
    if len(data) > VIDEO_BODIES_MAX_JSON_BYTES:
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail=f"{field} exceeds the {VIDEO_BODIES_MAX_JSON_BYTES // (1024 * 1024)} MiB size limit.",
        )
    return data


def parse_video_bodies_prompts(
    frames: str | bytes | None, intrinsics: str | bytes | None, return_vertices: bool
) -> dict[str, object]:
    """Decode and validate the ``frames`` and ``intrinsics`` JSON of a request.

    The pipeline validates the same structures again, against the decoded
    video.

    Args:
        frames: JSON text of the people to reconstruct.
        intrinsics: JSON text of the camera intrinsics, or ``None``.
        return_vertices: Whether the request asks for meshes, which lowers the
            instance cap.

    Returns:
        The decoded values keyed ``frames`` and, when given, ``intrinsics``,
        ready to be passed on as pipeline ``extra_args``.

    Raises:
        ValueError: ``frames`` is missing, a field is not valid JSON or is
            nested beyond what the interpreter can decode or describe, or a
            structure is invalid (see ``parse_frames``, ``parse_intrinsics``
            and ``check_vertices_limit``).
    """
    if frames is None or not frames.strip():
        raise ValueError("Provide 'frames': the people to reconstruct, as JSON.")
    decoded: dict[str, object] = {}
    for field, text in (("frames", frames), ("intrinsics", intrinsics)):
        if text is None or not text.strip():
            continue
        try:
            decoded[field] = json.loads(text)
        except RecursionError as error:
            raise ValueError(f"'{field}' is nested too deeply") from error
        except ValueError as error:
            raise ValueError(f"'{field}' must be valid JSON") from error
    try:
        prompts = parse_frames(decoded["frames"])
        parse_intrinsics(decoded.get("intrinsics"), list(prompts))
    except RecursionError as error:
        raise ValueError("'frames' or 'intrinsics' is nested too deeply") from error
    if return_vertices:
        check_vertices_limit(prompts)
    return decoded


def extract_video_bodies(result: object) -> VideoBodiesPayload:
    """Take the pipeline's ``video_bodies`` payload out of an engine result.

    Args:
        result: The engine's final output for the request.

    Returns:
        The payload.

    Raises:
        HTTPException: 500 when the model returned something else.
    """
    multimodal_output = getattr(result, "multimodal_output", None)
    payload = multimodal_output.get("video_bodies") if isinstance(multimodal_output, dict) else None
    if not isinstance(payload, dict) or not isinstance(payload.get("frames"), list):
        raise HTTPException(
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR.value,
            detail="The served model returned no video bodies output.",
        )
    return cast(VideoBodiesPayload, payload)


def _json_floats(values: np.ndarray) -> list:
    """Convert a float32 array to nested Python floats that print compactly.

    Each value becomes the double whose shortest decimal representation is the
    shortest one that round-trips the float32 value, so the JSON carries
    ``0.1`` instead of ``0.10000000149011612`` and still decodes to the same
    float32.
    """
    return np.asarray(values, dtype=np.float32).astype("U32").astype(np.float64).tolist()


def encode_vertices_npz(payload: VideoBodiesPayload) -> bytes:
    """Pack the meshes of a payload into an NPZ archive.

    Float16 vertices barely compress, so the fastest deflate level is used.

    Args:
        payload: A payload that holds ``vertices``.

    Returns:
        The archive with ``vertices``, the shared ``faces`` and the
        ``frame_index`` and ``id`` of the body each mesh belongs to.
    """
    arrays = cast(Mapping[str, np.ndarray], payload)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for name in _MESH_ENTRIES:
            with archive.open(f"{name}.npy", "w", force_zip64=True) as entry:
                np.lib.format.write_array(entry, np.ascontiguousarray(arrays[name]))
    return buffer.getvalue()


def build_video_bodies_response(payload: VideoBodiesPayload, model_name: str | None) -> VideoBodiesResponse:
    """Build the response model for a payload.

    The keypoint names and skeleton come from the SAM-licensed package and are
    imported here rather than at module load, so the API server, which imports
    this module for every model, loads that package only when it answers a
    body request.

    Args:
        payload: The pipeline's payload.
        model_name: Served model name to report.

    Returns:
        The response, with one entry per requested frame in frame order and
        the meshes as a base64 NPZ when the payload holds them.
    """
    from vllm_omni.diffusion.models.sam3d_body.sam_licensed.keypoints import KEYPOINT_NAMES, SKELETON

    frames: dict[int, list[VideoBody]] = {int(index): [] for index in payload["frames"]}
    num_bodies = len(payload["id"]) if "id" in payload else 0
    arrays = cast(Mapping[str, np.ndarray], payload)
    fields = {name: _json_floats(arrays[name]) for name in ("box", *BODY_FIELDS)} if num_bodies else {}
    for row in range(num_bodies):
        frames[int(payload["frame_index"][row])].append(
            VideoBody(id=int(payload["id"][row]), **{name: values[row] for name, values in fields.items()})
        )
    return VideoBodiesResponse(
        created=int(time.time()),
        model=model_name,
        width=int(payload["width"]),
        height=int(payload["height"]),
        num_frames=int(payload["num_frames"]),
        fps=payload.get("fps"),
        keypoint_names=list(KEYPOINT_NAMES),
        skeleton=[list(link) for link in SKELETON],
        convention=VIDEO_BODIES_CONVENTION,
        frames=[VideoBodiesFrame(frame_index=index, bodies=bodies) for index, bodies in frames.items()],
        vertices=(base64.b64encode(encode_vertices_npz(payload)).decode("ascii") if "vertices" in payload else None),
    )


def render_video_bodies_response(payload: VideoBodiesPayload, model_name: str | None) -> bytes:
    """Render the response for a payload as JSON bytes.

    Args:
        payload: The pipeline's payload.
        model_name: Served model name to report.

    Returns:
        The UTF-8 JSON body.
    """
    return build_video_bodies_response(payload, model_name).model_dump_json().encode()
