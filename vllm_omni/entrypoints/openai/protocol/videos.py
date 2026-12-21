# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""
OpenAI-compatible protocol definitions for video generation.

This module provides Pydantic models for a video generation endpoint that
mirrors the OpenAI Images API shape, with vllm-omni extensions for diffusion
video models (e.g., Wan2.2).
"""

import math
import mimetypes
import time
import uuid
from enum import Enum
from functools import lru_cache
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, StringConstraints, field_validator, model_validator
from typing_extensions import Self

from vllm_omni.entrypoints.openai.image_api_utils import parse_size
from vllm_omni.entrypoints.openai.protocol.images import SegmentationRLE
from vllm_omni.inputs.data import DIFFUSION_QUALITY_LEVELS

# Bound int request fields to avoid overflow issues.
_INT64_MIN = -(2**63)
_INT64_MAX = 2**63 - 1


class VideoGenerationStatus(str, Enum):
    QUEUED = "queued"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"


SizeStr = Annotated[str, StringConstraints(pattern=r"^\d+x\d+$")]
SecondStr = Annotated[str, StringConstraints(pattern=r"^[1-9]\d*$")]
DEFAULT_FPS = 24


@lru_cache
def file_extension(media_type: str):
    media_type = str(media_type).split(";", 1)[0].strip().lower()
    ext = mimetypes.guess_extension(media_type, strict=False)

    if ext is None:
        raise ValueError(f"No recognized file extension for media_type {media_type}")

    # Keep naming stable for unknown/unsupported MIME types.
    return ext.lstrip(".")


class VideoParams(BaseModel):
    """Optional block for video-specific parameters."""

    width: int | None = Field(default=None, ge=1, le=_INT64_MAX, description="Video width in pixels")
    height: int | None = Field(default=None, ge=1, le=_INT64_MAX, description="Video height in pixels")
    num_frames: int | None = Field(default=None, ge=1, le=_INT64_MAX, description="Number of frames")
    fps: float | None = Field(
        default=None,
        ge=1,
        le=_INT64_MAX,
        allow_inf_nan=False,
        description="Frames per second for output video",
    )

    @property
    def size(self) -> str | None:
        if self.width and self.height:
            return f"{self.width}x{self.height}"
        else:
            return None


class StreamingPacingConfig(BaseModel):
    """Canonical request-level playback pacing policy for realtime video."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    mode: Literal["client_playhead"] = "client_playhead"
    max_lead_ms: float = Field(default=1000.0, gt=0, le=10_000, allow_inf_nan=False)
    max_output_bytes: int = Field(default=64 * 1024 * 1024, gt=0, le=_INT64_MAX, strict=True)
    idle_timeout_s: float = Field(default=30.0, gt=0, le=86_400, allow_inf_nan=False)


class FileImageReference(BaseModel):
    model_config = ConfigDict(extra="forbid")
    file_id: str


class UrlImageReference(BaseModel):
    model_config = ConfigDict(extra="forbid")
    image_url: str


ImageReference = UrlImageReference | FileImageReference


class FileVideoReference(BaseModel):
    model_config = ConfigDict(extra="forbid")
    file_id: str


class UrlVideoReference(BaseModel):
    model_config = ConfigDict(extra="forbid")
    video_url: str


VideoReference = UrlVideoReference | FileVideoReference


class UrlAudioReference(BaseModel):
    model_config = ConfigDict(extra="forbid")
    audio_url: str


AudioReference = UrlAudioReference


class TimelineGuideUpload(BaseModel):
    """Reference to one repeated ``guide_files`` multipart upload."""

    model_config = ConfigDict(extra="forbid")
    upload_index: int = Field(
        strict=True,
        ge=0,
        le=_INT64_MAX,
        description="Zero-based index into the request's guide_files uploads.",
    )


class TimelineGuide(BaseModel):
    """One ordered timeline guide entry addressing uploaded guide media."""

    model_config = ConfigDict(extra="forbid")
    frame_index: int = Field(
        strict=True,
        ge=_INT64_MIN,
        le=_INT64_MAX,
        description=(
            "Pixel-frame start of this guide in the output timeline. Negative values count back from "
            "the aligned output end."
        ),
    )
    image: TimelineGuideUpload | None = Field(
        default=None, description="Still-image guide source; cannot be combined with video."
    )
    video: TimelineGuideUpload | None = Field(
        default=None, description="Clip guide source; cannot be combined with image."
    )
    audio: TimelineGuideUpload | None = Field(
        default=None,
        description="Audio guide source starting at the same frame. A video's soundtrack is never used.",
    )

    @model_validator(mode="after")
    def validate_sources(self) -> "TimelineGuide":
        if self.image is not None and self.video is not None:
            raise ValueError("A timeline guide cannot contain both image and video")
        if self.image is None and self.video is None and self.audio is None:
            raise ValueError("A timeline guide requires at least one of image, video, or audio")
        return self


class VideoGenerationRequest(BaseModel):
    """
    OpenAI-style video generation request.

    Follows the OpenAI Images API conventions with extensions for video.
    """

    # OpenAI standard fields
    model: str | None = Field(
        default=None,
        description="Model to use (optional, uses server's configured model if omitted)",
    )
    prompt: str = Field(..., description="Text description of the desired video(s)")
    seconds: SecondStr | None = Field(
        default=None,
        description="Clip duration in seconds (OpenAI-compatible, e.g., 4, 8, 12)",
    )
    size: SizeStr | None = Field(
        default=None,
        description="Video dimensions in WIDTHxHEIGHT format (e.g., '1280x720')",
    )

    output_size: SizeStr | None = Field(default=None, description="Delivery size for source-video refinement.")

    image_reference: ImageReference | list[ImageReference] | None = Field(
        default=None,
        description=(
            "Optional image reference or ordered list of references. MiniMax H3 uses the list order for "
            "FL2VA first/last frames and Ref2VA image labels."
        ),
    )
    video_reference: VideoReference | list[VideoReference] | None = Field(
        default=None,
        description="Optional video reference or ordered list of Ref2VA video references.",
    )
    audio_reference: AudioReference | list[AudioReference] | None = Field(
        default=None,
        description="Optional audio reference or ordered list of Ref2VA audio references.",
    )

    # Video params block for extensibility
    video_params: VideoParams | None = Field(default=None, description="Optional video-specific parameters")

    # User specific tracking field
    user: str | None = Field(default=None, description="User identifier for tracking")

    # Video-specific fields (top-level for OpenAI-style compatibility)
    width: int | None = Field(default=None, ge=1, le=_INT64_MAX, description="Video width in pixels")
    height: int | None = Field(default=None, ge=1, le=_INT64_MAX, description="Video height in pixels")
    fps: float | None = Field(
        default=None,
        ge=1,
        le=_INT64_MAX,
        allow_inf_nan=False,
        description="Frames per second for output video",
    )
    num_frames: int | None = Field(default=None, ge=1, le=_INT64_MAX, description="Number of frames to generate")
    streaming_pacing: StreamingPacingConfig | None = Field(
        default=None,
        description="Canonical realtime playback pacing policy; requires session.playback feedback.",
    )
    streaming_buffer_seconds: float | None = Field(
        default=None,
        gt=0,
        le=10,
        strict=True,
        allow_inf_nan=False,
        description="Maximum generated media lead, including the next chunk; requires session.playback updates.",
    )
    aspect_ratio: str | None = Field(
        default=None,
        description=(
            "MiniMax H3 output ratio. T2VA requires 21:9, 16:9, 4:3, 1:1, 3:4, or 9:16; "
            "FL2VA follows the input image; Ref2VA defaults to 16:9. "
            "Cosmos3-Nano-Transfer-Auto accepts auto (default, detected from the first camera's WSM input), "
            "1:1, 4:3, 3:4, 16:9, or 9:16 at the selected 480p or 720p resolution."
        ),
    )
    short_edge: int | None = Field(
        default=None,
        ge=1,
        le=_INT64_MAX,
        description="MiniMax H3 output short edge in pixels",
    )
    num_outputs_per_prompt: int = Field(
        default=1,
        ge=1,
        le=10,
        description="Number of videos to generate. MiniMax H3 supports 1 through 10.",
    )
    start_time_seconds: float | None = Field(
        default=None,
        ge=0.0,
        description="Start offset for a single MiniMax H3 reference video.",
    )

    # vllm-omni extensions for diffusion control
    quality: str | None = Field(
        default=None,
        description=(
            "Request-level generation quality intent. Supported values are "
            "'lossless' and 'high'; exact behavior is model-specific. "
            "When omitted, the model chooses its default policy."
        ),
    )

    @field_validator("quality")
    @classmethod
    def validate_quality(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if value not in DIFFUSION_QUALITY_LEVELS:
            raise ValueError(f"quality must be one of {list(DIFFUSION_QUALITY_LEVELS)}, got {value!r}")
        return value

    @model_validator(mode="after")
    def normalize_streaming_pacing(self) -> "VideoGenerationRequest":
        """Canonicalize pacing into ``streaming_pacing``; derive the lead alias."""
        if self.streaming_pacing is not None and self.streaming_buffer_seconds is not None:
            raise ValueError("use streaming_pacing or streaming_buffer_seconds, not both")
        if self.streaming_buffer_seconds is not None:
            self.streaming_pacing = StreamingPacingConfig(max_lead_ms=self.streaming_buffer_seconds * 1000.0)
        if self.streaming_pacing is not None and self.streaming_pacing.enabled:
            self.streaming_buffer_seconds = self.streaming_pacing.max_lead_ms / 1000.0
        else:
            self.streaming_buffer_seconds = None
        return self

    negative_prompt: str | None = Field(default=None, description="Text describing what to avoid in the video")
    num_inference_steps: int | None = Field(
        default=None,
        ge=1,
        le=200,
        description="Number of diffusion sampling steps (uses model defaults if not specified)",
    )
    guidance_scale: float | None = Field(
        default=None,
        ge=0.0,
        le=20.0,
        description="Classifier-free guidance scale (uses model defaults if not specified)",
    )
    guidance_scale_2: float | None = Field(
        default=None,
        ge=0.0,
        le=20.0,
        description="High-noise CFG scale for video models (Wan2.2)",
    )
    boundary_ratio: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Boundary split ratio for low/high DiT (Wan2.2)",
    )
    flow_shift: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description="Scheduler flow_shift for video models (Wan2.2)",
    )
    true_cfg_scale: float | None = Field(
        default=None,
        ge=0.0,
        le=20.0,
        description="True CFG scale (model-specific parameter, may be ignored if not supported)",
    )
    seed: int | None = Field(default=None, ge=_INT64_MIN, le=_INT64_MAX, description="Random seed for reproducibility")
    generate_sound: bool = Field(
        default=False,
        description="Request model-generated audio for video models that support sound generation.",
    )
    sound_duration: float | None = Field(
        default=None,
        gt=0.0,
        description="Duration in seconds for model-generated audio. Defaults to the generated video duration.",
    )

    # vllm-omni extensions for post-generation frame interpolation.
    enable_frame_interpolation: bool = Field(
        default=False,
        description="Enable post-generation RIFE frame interpolation before MP4 encoding.",
    )
    frame_interpolation_exp: int = Field(
        default=1,
        ge=1,
        le=_INT64_MAX,
        description="Interpolation exponent: 1=2x temporal resolution, 2=4x, etc.",
    )
    frame_interpolation_scale: float = Field(
        default=1.0,
        gt=0.0,
        description="RIFE inference scale. Use 0.5 for high-resolution inputs to save memory.",
    )
    frame_interpolation_model_path: str | None = Field(
        default=None,
        description=(
            "Local directory or Hugging Face repo ID containing RIFE flownet.pkl weights. "
            "Defaults to elfgum/RIFE-4.22.lite."
        ),
    )

    # vllm-omni extension for per-request LoRA.
    lora: dict[str, Any] | list[dict[str, Any]] | None = Field(
        default=None,
        description=(
            "Optional LoRA adapter(s) for this request: a single object or a "
            "list of objects to stack multiple adapters. Expected shape: "
            "{name/path/scale/int_id}. Field names are flexible "
            "(e.g. name|lora_name|adapter, path|lora_path|local_path, "
            "scale|lora_scale, int_id|lora_int_id)."
        ),
    )

    # Timeline guides for guide-capable models (MiniMax H3). The multipart
    # parser validates the ``timeline_guides`` manifest against the
    # ``guide_files`` uploads and attaches the decoded guide media and the
    # request-owned temporary files here.
    _timeline_guide_input: Any = PrivateAttr(default=None)

    # Cleanup paths are populated by the multipart parser, never by clients.
    _control_reference_paths: list[str] = PrivateAttr(default_factory=list)
    # MiniMax H3 control uploads by role (``control_path``/``source_path``/``mask_path``),
    # forwarded in ``multi_modal_data`` so client-supplied ``extra_params`` cannot name paths.
    _minimax_h3_control_media: dict[str, str] = PrivateAttr(default_factory=dict)

    # Generic model-specific parameters
    extra_params: dict[str, Any] | None = Field(
        default=None,
        description=("Optional model-specific parameters passed directly to the model's extra_args. "),
    )
    return_stage_metrics: bool | None = Field(
        default=None,
        description="Whether to include server-side stage metrics in async video metadata.",
    )

    def resolve_video_params(
        self,
        *,
        default_fps: float | None = DEFAULT_FPS,
        default_num_frames: int | None = None,
    ) -> VideoParams:
        """Resolve explicit fields with optional model-owned defaults.

        Callers that know the active diffusion pipeline can supply its native
        frame contract. Other callers retain the generic 24 fps behavior.
        """
        vp = VideoParams(width=self.width, height=self.height, fps=self.fps, num_frames=self.num_frames)

        if self.video_params is not None:
            vp.width = vp.width or self.video_params.width
            vp.height = vp.height or self.video_params.height
            vp.fps = vp.fps or self.video_params.fps
            vp.num_frames = vp.num_frames or self.video_params.num_frames

        if self.size:
            vp.width, vp.height = parse_size(self.size)

        if vp.fps is None:
            vp.fps = default_fps

        if vp.num_frames is None:
            if default_num_frames is not None:
                vp.num_frames = default_num_frames
            elif self.seconds is not None and vp.fps is not None:
                vp.num_frames = int(float(self.seconds) * float(vp.fps))

        return vp


class VideoAction(BaseModel):
    """Generated action sequence returned by action-capable video models."""

    data: list[Any] = Field(..., description="JSON-serializable nested action values")
    shape: list[int] = Field(..., description="Shape of the returned action data")
    dtype: str | None = Field(default=None, description="Source action dtype, if available")
    raw_action_dim: int | None = Field(default=None, description="Raw action dimension requested by the model")
    action_mode: str | None = Field(default=None, description="Action generation mode")
    domain_id: int | None = Field(default=None, description="Action embodiment domain id")


class VideoSharedMemoryHandle(BaseModel):
    """Same-host handle for one uint8 video in shared memory."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    name: str = Field(min_length=1)
    shape: tuple[int, int, int, int]
    dtype: Literal["uint8"] = "uint8"
    nbytes: int = Field(gt=0)
    expires_at: float = Field(gt=0)

    @model_validator(mode="after")
    def _validate_shape_and_size(self) -> Self:
        if any(dimension <= 0 for dimension in self.shape) or self.shape[-1] != 3:
            raise ValueError("shape must be positive (frames, height, width, 3)")
        if math.prod(self.shape) != self.nbytes:
            raise ValueError("nbytes must match the uint8 video shape")
        return self


class VideoData(BaseModel):
    """Single generated video data."""

    b64_json: str | None = Field(default=None, description="Base64-encoded video artifact")
    url: str | None = Field(default=None, description="URL of the stored video artifact")
    shm_handle: VideoSharedMemoryHandle | None = Field(
        default=None,
        description="Same-host shared-memory handle for raw uint8 frames.",
    )
    revised_prompt: str | None = Field(default=None, description="Revised prompt (OpenAI compatibility, always null)")
    action: VideoAction | None = Field(default=None, description="Generated action sequence metadata, if any")

    @model_validator(mode="after")
    def _validate_single_transport_payload(self) -> Self:
        if sum(value is not None for value in (self.b64_json, self.url, self.shm_handle)) > 1:
            raise ValueError("only one video transport payload may be set")
        return self


class VideoGenerationResponse(BaseModel):
    """OpenAI-style video generation response."""

    created: int = Field(..., description="Unix timestamp of when the generation completed")
    data: list[VideoData] = Field(..., description="Array of generated videos")
    stage_durations: dict[str, float] = Field(
        default_factory=dict,
        description="Profiler stage durations reported by the diffusion pipeline.",
    )
    peak_memory_mb: float = Field(
        default=0.0,
        description="Peak device memory usage in MB reported by the diffusion pipeline.",
    )


class VideoError(BaseModel):
    code: int | str = Field(..., description="A machine-readable error code that was returned.")
    message: str = Field(..., description="A human-readable description of the error that was returned.")


class VideoLidarArtifact(BaseModel):
    """Download descriptor for numeric LiDAR generated with an async video job."""

    url: str
    file_name: str
    format: Literal["safetensors"] = "safetensors"
    media_type: Literal["application/octet-stream"] = "application/octet-stream"
    shape: list[int]
    dtype: Literal["float32"] = "float32"
    fps: float = Field(gt=0, allow_inf_nan=False)
    num_frames: int = Field(ge=1)
    channels: list[str]
    units: list[str]
    apply_validity_mask: bool
    validity_threshold: float = Field(gt=0, lt=1, allow_inf_nan=False)
    start_time_seconds: float = 0.0
    range_projection: dict[str, Any]


class VideoResponse(BaseModel):
    """Stored metadata for an async video generation job."""

    # OpenAI standard fields
    model: str = Field(..., description="Model name used for video generation.")
    prompt: str = Field(..., description="The prompt that was used to generate the video.")
    id: str = Field(
        default_factory=lambda: f"video_gen_{uuid.uuid4().hex}", description="Unique id for a video request"
    )
    object: Literal["video"] = Field(default="video", description="Object type identifier.")
    status: VideoGenerationStatus = Field(
        default=VideoGenerationStatus.QUEUED, description="Current lifecycle status of the video job."
    )
    size: SizeStr | None = Field(default=None, description="Requested output size in WIDTHxHEIGHT format.")
    progress: int = Field(default=0, description="Best-effort progress indicator from 0 to 100.")
    seconds: SecondStr = Field(default="4", description="Requested clip length in seconds.")
    quality: str = Field(default="default", description="Requested quality level for generation.")
    completed_at: int | None = Field(
        default=None, description="Unix timestamp (seconds) for when the job completed, if finished."
    )
    created_at: int = Field(
        default_factory=lambda: int(time.time()),
        description="Unix timestamp (seconds) for when the job was created.",
    )
    remixed_from_video_id: str | None = Field(
        default=None,
        description="Optional source video id for remix/edit flows.",
    )
    error: VideoError | None = Field(
        default=None,
        description="Error payload that explains why generation failed, if applicable.",
    )

    # vLLM specific fields
    media_type: Literal["video/mp4", "video/webm"] = Field(
        default="video/mp4",
        description="MIME type of the generated artifact.",
    )

    expires_at: int | None = Field(default=None, description="Unix timestamp when this record is considered expired.")
    file_name: str | None = Field(
        default=None,
        description="Filename of the saved output video files for this job.",
    )
    inference_time_s: float | None = Field(default=None, description="End-to-end inference time in seconds.")
    fps: float | None = Field(default=None, description="Resolved output video frames per second, if known.")
    num_frames: int | None = Field(default=None, description="Resolved number of output video frames, if known.")
    duration_s: float | None = Field(default=None, description="Resolved output video duration in seconds, if known.")
    metrics: dict[str, Any] | None = Field(
        default=None,
        description="Optional profiler and stage metrics for benchmark clients.",
    )
    stage_durations: dict[str, float] = Field(
        default_factory=dict,
        description="Profiler stage durations reported by the diffusion pipeline.",
    )
    peak_memory_mb: float = Field(
        default=0.0,
        description="Peak device memory usage in MB reported by the diffusion pipeline.",
    )
    action: VideoAction | None = Field(default=None, description="Generated action sequence metadata, if any")
    lidar: VideoLidarArtifact | None = Field(default=None, description="Generated numeric LiDAR artifact, if requested")

    @property
    def file_extension(self) -> str:
        return file_extension(self.media_type)


class VideoDeleteResponse(BaseModel):
    id: str = Field(description="Identifier of the deleted video.")
    deleted: bool = Field(description="Indicates that the video resource was deleted.")
    object: Literal["video.deleted"] = Field(
        default="video.deleted", description="The object type that signals the deletion response."
    )


class VideoListResponse(BaseModel):
    """Paginated-style wrapper for listing stored video jobs."""

    first_id: str | None = Field(..., description="The ID of the first item in the list.")
    last_id: str | None = Field(..., description="The ID of the last item in the list.")
    has_more: bool = Field(..., description="Whether there are more items available.")
    data: list[VideoResponse] = Field(..., description="Array of video job records.")
    object: Literal["list"] = Field(default="list", description="Object type identifier for list responses.")


class VideoSegmentationInstance(BaseModel):
    id: int = Field(..., description="Object id, stable across the frames of one video")
    score: float = Field(..., description="Detection confidence in [0, 1] of the object when it was first found")
    box: list[float] = Field(..., description="[x0, y0, x1, y1] in input-video pixels")
    mask: SegmentationRLE


class VideoSegmentationFrame(BaseModel):
    frame_index: int
    instances: list[VideoSegmentationInstance]


class VideoSegmentationObject(BaseModel):
    id: int
    prompt: str = Field(..., description="The text prompt whose concept this object matched")
    mask_video: str | None = Field(
        None, description="Base64 H.264 MP4 of the object's mask over the whole video (white inside), if requested"
    )


class VideoSegmentationResponse(BaseModel):
    """Every tracked instance of the prompted concepts, frame by frame."""

    created: int = Field(..., description="Unix timestamp of when segmentation completed")
    model: str | None = Field(None, description="Served model name")
    width: int = Field(..., description="Input video width in pixels")
    height: int = Field(..., description="Input video height in pixels")
    num_frames: int
    fps: float | None = Field(None, description="Input frame rate, when the container reports one")
    objects: list[VideoSegmentationObject]
    frames: list[VideoSegmentationFrame]


class VideoDepthCameras(BaseModel):
    """One pinhole camera per returned depth map."""

    convention: str = Field(
        ...,
        description=(
            "'opencv_world_to_camera': extrinsics map world to camera coordinates (x right, y down, "
            "z forward) and the world frame is the first returned frame's camera"
        ),
    )
    intrinsics: list[list[list[float]]] = Field(
        ..., description="[num_frames, 3, 3] camera matrices in pixels of the returned depth maps"
    )
    extrinsics: list[list[list[float]]] = Field(..., description="[num_frames, 3, 4] world-to-camera [R | t]")


class VideoDepthResponse(BaseModel):
    """Per-frame depth of a video, as a video and optionally as raw values."""

    created: int = Field(..., description="Unix timestamp of when depth estimation completed")
    model: str | None = Field(None, description="Served model name")
    width: int = Field(..., description="Depth map width in pixels (the input after the max_res bound)")
    height: int = Field(..., description="Depth map height in pixels (the input after the max_res bound)")
    num_frames: int = Field(..., description="Number of returned depth maps")
    fps: float | None = Field(
        None,
        description="Frame rate of the returned maps (the input rate over the frame stride), when the container "
        "reports one",
    )
    frame_indices: list[int] | None = Field(None, description="Input frame index of every returned depth map")
    metric: bool = Field(..., description="True: depth in meters. False: unitless values, see 'inverse'")
    inverse: bool | None = Field(
        None, description="True: values are inverse depth (larger is nearer). False: values grow with distance"
    )
    depth_min: float = Field(..., description="Smallest depth value over the whole video")
    depth_max: float = Field(..., description="Largest depth value over the whole video")
    video: str = Field(
        ...,
        description="Base64 H.264 MP4 of the depth, normalized by depth_min and depth_max over the whole video",
    )
    depth: str | None = Field(
        None,
        description="Base64 NPZ, if requested: float16 'depth' [num_frames, height, width] and, from models that "
        "predict it, 'conf' of the same shape",
    )
    cameras: VideoDepthCameras | None = Field(None, description="Cameras, from models that estimate them")


class VideoBody(BaseModel):
    """One reconstructed person on one frame; lengths are in meters, angles in radians."""

    id: int = Field(..., description="Instance id from the request")
    box: list[float] = Field(..., description="[x0, y0, x1, y1] in input-video pixels the person crop was taken around")
    focal_length: float = Field(..., description="Focal length in pixels the body was reconstructed with")
    camera_translation: list[float] = Field(
        ..., description="[x, y, z] of the body root in the camera frame (x right, y down, z forward)"
    )
    keypoints_3d: list[list[float]] = Field(..., description="70 [x, y, z] keypoints relative to the body root")
    keypoints_2d: list[list[float]] = Field(..., description="70 [u, v] keypoints in input-video pixels")
    global_rotation: list[float] = Field(..., description="Root orientation as 3 MHR Euler angles (ZYX order)")
    body_pose: list[float] = Field(..., description="133 MHR body pose parameters; the hand entries are zero")
    hand_pose: list[float] = Field(..., description="108 MHR hand pose coefficients, left hand then right hand")
    shape: list[float] = Field(..., description="45 MHR identity shape coefficients")
    scale: list[float] = Field(..., description="28 MHR skeleton scale coefficients")


class VideoBodiesFrame(BaseModel):
    """The bodies reconstructed on one requested frame, in request order."""

    frame_index: int
    bodies: list[VideoBody]


class VideoBodiesResponse(BaseModel):
    """3D human bodies for the person boxes of a video."""

    created: int = Field(..., description="Unix timestamp of when body estimation completed")
    model: str | None = Field(None, description="Served model name")
    width: int = Field(..., description="Input video width in pixels")
    height: int = Field(..., description="Input video height in pixels")
    num_frames: int
    fps: float | None = Field(None, description="Input frame rate, when the container reports one")
    keypoint_names: list[str] = Field(..., description="Names of the 70 keypoints, in output order")
    skeleton: list[list[int]] = Field(..., description="Pairs of keypoint indices joined by a bone")
    convention: str = Field(..., description="Units and coordinate frames of the 3D outputs")
    frames: list[VideoBodiesFrame]
    vertices: str | None = Field(
        None,
        description=(
            "Base64 NPZ, if requested: float16 'vertices' [num_bodies, 18439, 3] relative to each body root, "
            "int32 'faces' [36874, 3], and int32 'frame_index' and 'id' [num_bodies] naming each body"
        ),
    )
