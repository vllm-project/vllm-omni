# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""SAM 3D Body: a 3D human body for every person box of a video.

``Sam3DBodyPipeline`` serves the DINOv3-H+ checkpoint. A request carries a
video in ``multi_modal_data["video"]`` (a file path, a ``[T, H, W, 3]`` uint8
RGB array or a list of RGB arrays or PIL images) and, in ``extra_args``, the
people to reconstruct: ``frames`` in the layout of a video segmentation
response (per frame, instances with an ``id``, a pixel ``box`` and optionally
an RLE ``mask``), plus optional camera ``intrinsics``, ``use_masks`` and
``return_vertices``. The pipeline returns
``DiffusionOutput(output={"video_bodies": ...})``, a dictionary (see
``estimate``) with, per person and frame, 70 3D keypoints, their projection, the
camera-frame translation and the MHR rig parameters, and on request the
18439-vertex mesh.

This is the reference's body-only inference (``inference_type="body"``): every
person crop is independent, so crops from all frames and people are batched.
Boxes are used as given, as corner coordinates like the reference reads them.
The hand decoder, the ViT-H checkpoint and the reference's detector, segmentor
and field-of-view estimator are not part of this pipeline.

Constants:

* ``CHUNK_SIZE``: person crops per network forward. A crop adds about 55 MiB
  of activations to 2.5 GiB of weights and rig; 64 crops run within a few
  percent of the per-body throughput of much larger batches while the
  allocator's reservation stays far below a 24 GB GPU's memory.
* ``VERTEX_DTYPE``: meshes cross the worker boundary in float16, half the
  bytes. Vertices are root-relative and within 2 m of the root, so rounding
  moves a vertex by at most 0.5 mm.
* ``MIN_CROP_SIDE``: lower bound of the crop side in video pixels. An
  inclusive pixel box of a one-pixel mask has zero width and height; without
  the bound its crop transform would be undefined.
* ``SUPPORTED_DTYPES``: the checkpoint stores the backbone in bfloat16 and the
  reference runs it that way; everything after it is float32. ``--dtype
  float32`` runs the backbone in float32 as well. Other values are rejected.
* ``SKIPPED_WEIGHT_PREFIXES`` and ``SKIPPED_WEIGHTS``: checkpoint tensors that
  are not served. The hand decoder with its heads, tokens and embeddings
  refines the hands in the reference's full (body + hands) inference;
  ``hand_cls_embed`` and ``bbox_embed`` read the body decoder's hand-box tokens
  to crop the hands for it. The listed ``head_pose`` constants are the wrist
  frame of the hand decoder's rig evaluation and the rest rotations used to
  merge its wrists into the body.

The network code under ``sam_licensed/`` and the checkpoints are under Meta's
SAM License, not Apache-2.0; see ``sam_licensed/NOTICE``.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, ClassVar

import av
import numpy as np
import PIL.Image
import torch
import yaml
from torch import nn
from vllm.logger import init_logger
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.transformers_utils.repo_utils import get_hf_file_bytes

from vllm_omni.diffusion.data import DiffusionOutput, OmniDiffusionConfig
from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
from vllm_omni.diffusion.models.sam3d_body.backbone import (
    BACKBONE_TENSORS_NOT_IN_CHECKPOINT,
    convert_backbone_state_dict,
)
from vllm_omni.diffusion.models.sam3d_body.checkpoints import (
    CHECKPOINT_FILE,
    CONFIG_FILE,
    MHR_ASSET,
    is_sam3d_body_checkpoint,
)
from vllm_omni.diffusion.models.sam3d_body.inputs import (
    BODY_FIELDS,
    MAX_VIDEO_FRAMES,
    BodyPrompt,
    check_vertices_limit,
    decode_rle,
    parse_frames,
    parse_intrinsics,
)
from vllm_omni.diffusion.models.sam3d_body.sam_licensed.sam3d_body_model import Sam3DBody, Sam3DBodyConfig
from vllm_omni.diffusion.models.sam3d_body.sam_licensed.transforms import (
    crop_transform,
    default_intrinsics,
    warp_crop,
)
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.model_executor.model_loader.weight_utils import download_weights_from_hf_specific

logger = init_logger(__name__)

CHUNK_SIZE = 64
VERTEX_DTYPE = np.float16
MIN_CROP_SIDE = 16.0
SUPPORTED_DTYPES = (torch.bfloat16, torch.float32)

SKIPPED_WEIGHT_PREFIXES = (
    "head_pose_hand.",
    "init_pose_hand.",
    "head_camera_hand.",
    "init_camera_hand.",
    "init_to_token_mhr_hand.",
    "prev_to_token_mhr_hand.",
    "decoder_hand.",
    "hand_pe_layer.",
    "ray_cond_emb_hand.",
    "keypoint_embedding_hand.",
    "keypoint_posemb_linear_hand.",
    "keypoint_feat_linear_hand.",
    "keypoint3d_embedding_hand.",
    "keypoint3d_posemb_linear_hand.",
    "hand_cls_embed.",
    "bbox_embed.",
)
SKIPPED_WEIGHTS = (
    "head_pose.joint_rotation",
    "head_pose.right_wrist_coords",
    "head_pose.root_coords",
    "head_pose.local_to_world_wrist",
    "head_pose.nonhand_param_idxs",
)
_BACKBONE_PREFIX = "backbone.encoder."


@contextmanager
def _default_sdpa_kernels() -> Iterator[None]:
    """Run attention with PyTorch's default kernel selection, as the reference implementation does.

    vLLM disables the cuDNN scaled-dot-product-attention kernel process-wide
    when it initializes CUDA. With PyTorch's defaults the bfloat16 backbone's
    attention runs on that kernel; any other kernel rounds differently, which
    moves the outputs by fractions of a millimeter on average and up to
    centimeters against the reference. The setting is enabled for the body of
    the ``with`` block and restored afterwards, also when the body raises.
    """
    if torch.backends.cuda.cudnn_sdp_enabled():
        yield
        return
    torch.backends.cuda.enable_cudnn_sdp(True)
    try:
        yield
    finally:
        torch.backends.cuda.enable_cudnn_sdp(False)


def _too_many_frames() -> ValueError:
    """Build the error for a video longer than ``MAX_VIDEO_FRAMES``."""
    return ValueError(f"SAM 3D Body accepts at most {MAX_VIDEO_FRAMES} frames")


def _bool_option(extra: dict[str, object], key: str, default: bool) -> bool:
    """Read a boolean request option.

    Args:
        extra: The request's ``extra_args``.
        key: Name of the option.
        default: Value when the option is absent.

    Returns:
        The option.

    Raises:
        ValueError: The option is present and not a boolean.
    """
    value = extra.get(key, default)
    if not isinstance(value, bool):
        raise ValueError(f"SAM 3D Body {key} must be a boolean, got {value!r}")
    return value


def _rgb_frame(frame: object, index: int) -> np.ndarray:
    """Return a decoded frame as a contiguous RGB array.

    Args:
        frame: A PIL image (converted to RGB) or a uint8 ``[H, W, 3]`` array.
        index: Frame index, for the error message.

    Returns:
        The uint8 ``[H, W, 3]`` array.

    Raises:
        ValueError: An array frame is not uint8 ``[H, W, 3]``.
    """
    if isinstance(frame, PIL.Image.Image):
        return np.asarray(frame.convert("RGB"))
    if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
        described = f"{frame.dtype} {list(frame.shape)}" if isinstance(frame, np.ndarray) else type(frame).__name__
        raise ValueError(f"SAM 3D Body frame {index} must be a uint8 [H, W, 3] RGB array, got {described}")
    return np.ascontiguousarray(frame)


def _count_frames(path: str) -> int:
    """Count the frames of a container that does not report them (Matroska, WebM, still images) from its packets."""
    with av.open(path) as container:
        return sum(1 for packet in container.demux(container.streams.video[0]) if packet.size)


def _video_frames(video: object, wanted: set[int]) -> tuple[Iterator[np.ndarray | None], float | None, int]:
    """Open a video.

    MP4 reports its frame count; Matroska, WebM and still images report 0 and
    are counted from their packets, so that the frame cap and out-of-range
    prompts are rejected before any frame is decoded or reconstructed.

    Args:
        video: A file path, a ``[T, H, W, 3]`` uint8 array, or a list or tuple
            of uint8 ``[H, W, 3]`` arrays or PIL images.
        wanted: Indices of the frames to return as pixels.

    Returns:
        ``(frames, fps, num_frames)``: an iterator over all frames in order,
        yielding RGB uint8 ``[H, W, 3]`` for frames in ``wanted`` and for frame
        0 (which fixes the frame size) and ``None`` for the others; the frame
        rate if the container reports one; and the frame count.

    Raises:
        ValueError: The type is not supported, the file has no video stream,
            the video has more than ``MAX_VIDEO_FRAMES`` frames, or (from the
            iterator) a decoded frame is not uint8 RGB.
        av.error.FFmpegError: The file cannot be opened or demuxed.
    """
    if isinstance(video, np.ndarray) and video.ndim == 4 or isinstance(video, (list, tuple)):
        if len(video) > MAX_VIDEO_FRAMES:
            raise _too_many_frames()
        return (
            (_rgb_frame(frame, index) if index == 0 or index in wanted else None for index, frame in enumerate(video)),
            None,
            len(video),
        )
    if not isinstance(video, str):
        described = f"array of shape {list(video.shape)}" if isinstance(video, np.ndarray) else type(video).__name__
        raise ValueError(f"SAM 3D Body cannot read a video of type {described}")
    container = av.open(video)
    try:
        if not container.streams.video:
            raise ValueError("SAM 3D Body input has no video stream")
        stream = container.streams.video[0]
        num_frames = stream.frames or _count_frames(video)
        if num_frames > MAX_VIDEO_FRAMES:
            raise _too_many_frames()
    except BaseException:
        container.close()
        raise
    fps = float(stream.average_rate) if stream.average_rate else None

    def decode() -> Iterator[np.ndarray | None]:
        """Decode the stream, converting only the wanted frames, and close the container when done."""
        with container:
            for index, frame in enumerate(container.decode(stream)):
                if index >= MAX_VIDEO_FRAMES:
                    raise _too_many_frames()
                yield frame.to_ndarray(format="rgb24") if index == 0 or index in wanted else None

    return decode(), fps, num_frames


@dataclass
class _Crop:
    """One person crop and the geometry the network is conditioned on.

    Attributes:
        frame_index: Frame the person is on.
        id: Instance id from the request.
        box: Float32 ``[4]`` box the crop was taken around.
        image: Uint8 ``[S, S, 3]`` RGB crop.
        mask: Uint8 ``[S, S]`` mask crop of zeros and ones, or ``None``.
        center: Float32 ``[2]`` crop center in video pixels.
        side: Crop side length in video pixels.
        affine: ``[2, 3]`` video-to-crop pixel transform.
        cam_int: Float32 ``[3, 3]`` intrinsics of the frame.
    """

    frame_index: int
    id: int
    box: np.ndarray
    image: np.ndarray
    mask: np.ndarray | None
    center: np.ndarray
    side: np.float32
    affine: np.ndarray
    cam_int: np.ndarray


class Sam3DBodyPipeline(nn.Module):
    """Serves the DINOv3-H+ SAM 3D Body checkpoint in body-only mode.

    The pipeline owns the network (``model``), the MHR rig (``rig``), video
    decoding, crop preprocessing and batching. It keeps no per-request state.
    ``dummy_run_num_frames`` is 0 because the engine's startup warm-up sends a
    text prompt, and this pipeline only accepts videos with person boxes;
    ``setup_compile`` warms the network up instead.
    """

    dummy_run_num_frames: ClassVar[int] = 0

    def __init__(self, *, od_config: OmniDiffusionConfig):
        """Build the network and load the body rig.

        The weights are loaded afterwards by the diffusion loader through
        ``weights_sources`` and ``load_weights``. The Transformers mask token
        is absent from the checkpoint and unused at inference; it is marked
        optional and stays at its zero initialization.

        The rig, ``assets/mhr_model.pt``, is Meta's Momentum Human Rig as a
        TorchScript archive, byte-identical to the one in the Apache-2.0 MHR
        release v1.2.2; ``torch.jit.load`` restores its compiled graph, which
        maps shape, rig parameters and expression to the 18439-vertex mesh and
        the joint states. It runs under ``torch.inference_mode`` with the
        network.

        Args:
            od_config: Serving config. ``model`` is a SAM 3D Body repository
                id or local directory; ``dtype`` is the backbone precision.

        Raises:
            ValueError: ``model`` is not a SAM 3D Body checkpoint, has no
                ``model_config.yaml``, describes an unsupported checkpoint
                (see ``Sam3DBodyConfig.from_dict``), or ``dtype`` is not in
                ``SUPPORTED_DTYPES``.
        """
        super().__init__()
        self.od_config = od_config
        model = od_config.model
        if not is_sam3d_body_checkpoint(model):
            raise ValueError(f"{model!r} is not a SAM 3D Body checkpoint")
        if od_config.dtype not in SUPPORTED_DTYPES:
            raise ValueError(
                f"SAM 3D Body runs its backbone in bfloat16 (the default) or float32; got --dtype {od_config.dtype}"
            )
        config_bytes = get_hf_file_bytes(CONFIG_FILE, model, od_config.revision)
        if config_bytes is None:
            raise ValueError(f"SAM 3D Body checkpoint {model!r} has no {CONFIG_FILE}")
        self.config = Sam3DBodyConfig.from_dict(yaml.safe_load(config_bytes))
        self.model = Sam3DBody(self.config).float()
        self.model.backbone.to(od_config.dtype)
        for name in BACKBONE_TENSORS_NOT_IN_CHECKPOINT:
            self.model.backbone.get_parameter(name).is_checkpoint_optional = True
        root = model
        if not os.path.isdir(model):
            root = download_weights_from_hf_specific(model, None, [MHR_ASSET], od_config.revision)
        self.rig = torch.jit.load(os.path.join(root, MHR_ASSET), map_location=self._device)
        self.weights_sources = [
            DiffusersPipelineLoader.ComponentSource(
                model_or_path=model,
                subfolder=None,
                revision=od_config.revision,
                prefix="model.",
                allow_patterns_overrides=[CHECKPOINT_FILE],
            )
        ]

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load ``model.ckpt`` strictly.

        Every checkpoint tensor is loaded or on the skip lists, and every
        tensor of the network is loaded or listed in
        ``BACKBONE_TENSORS_NOT_IN_CHECKPOINT``. The backbone tensors are
        collected and converted as a whole (see
        ``convert_backbone_state_dict``).

        Args:
            weights: ``(name, tensor)`` pairs of the checkpoint, names
                prefixed with ``model.``.

        Returns:
            The loaded parameter and buffer names, prefixed with ``model.``.

        Raises:
            ValueError: A checkpoint tensor is unexpected or has the wrong
                shape, or a tensor of the network is missing.
        """
        targets = self.model.state_dict()
        backbone: dict[str, torch.Tensor] = {}
        loaded: set[str] = set()

        def load(name: str, tensor: torch.Tensor) -> None:
            """Copy ``tensor`` into the network tensor ``name``; raises ``ValueError`` on a name or shape mismatch."""
            if name not in targets:
                raise ValueError(f"Unexpected SAM 3D Body weight {name!r}")
            if targets[name].shape != tensor.shape:
                raise ValueError(
                    f"SAM 3D Body weight {name!r} has shape {tuple(tensor.shape)}, "
                    f"expected {tuple(targets[name].shape)}"
                )
            default_weight_loader(targets[name], tensor)
            loaded.add(name)

        for prefixed_name, tensor in weights:
            name = prefixed_name.removeprefix("model.")
            if name.startswith(SKIPPED_WEIGHT_PREFIXES) or name in SKIPPED_WEIGHTS:
                continue
            if name.startswith(_BACKBONE_PREFIX):
                backbone[name.removeprefix(_BACKBONE_PREFIX)] = tensor
            else:
                load(name, tensor)
        for name, tensor in convert_backbone_state_dict(backbone).items():
            load(f"backbone.{name}", tensor)

        absent = {f"backbone.{name}" for name in BACKBONE_TENSORS_NOT_IN_CHECKPOINT}
        missing = sorted(set(targets) - loaded - absent)
        if missing:
            raise ValueError(f"SAM 3D Body checkpoint is missing weights: {missing}")
        return {f"model.{name}" for name in loaded}

    def setup_compile(self) -> None:
        """Warm the network up before the first request; nothing is compiled.

        The model runner calls this hook once after loading unless the server
        runs with ``--enforce-eager``. The first forward pays for CUDA library
        initialization, attention kernel selection and TorchScript's
        optimization of the rig, and each new batch size for a further kernel
        selection; running one crop and one full chunk here moves that cost
        from the first request to startup.
        """
        size = self.config.image_size
        crop = _Crop(
            frame_index=0,
            id=0,
            box=np.array([0, 0, size, size], dtype=np.float32),
            image=np.zeros((size, size, 3), dtype=np.uint8),
            mask=None,
            center=np.full(2, size / 2, dtype=np.float32),
            side=np.float32(size),
            affine=np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
            cam_int=default_intrinsics(size, size),
        )
        for count in (1, CHUNK_SIZE):
            self._run_network([crop] * count)
        logger.info("SAM 3D Body warm-up done for batches of 1 and %d crops", CHUNK_SIZE)

    @property
    def _device(self) -> torch.device:
        """The device the network lives on."""
        return self.model.init_pose.weight.device

    def _crop(
        self, frame: np.ndarray, frame_index: int, prompt: BodyPrompt, cam_int: np.ndarray, use_masks: bool
    ) -> _Crop:
        """Cut one person out of a frame.

        The crop is taken around the prompt's box as given; its side is at
        least ``MIN_CROP_SIDE``.

        Args:
            frame: RGB uint8 ``[H, W, 3]`` frame.
            frame_index: Index of the frame.
            prompt: The person.
            cam_int: Float32 ``[3, 3]`` intrinsics of the frame.
            use_masks: Whether to decode and crop the prompt's mask.

        Returns:
            The crop.

        Raises:
            ValueError: The mask's size differs from the frame's, or the box
                lies entirely outside the frame.
        """
        height, width = frame.shape[:2]
        mask = None
        if use_masks and prompt.mask_counts is not None:
            if prompt.mask_size != (height, width):
                raise ValueError(
                    f"SAM 3D Body frame {frame_index}: mask size {list(prompt.mask_size or ())} does not match "
                    f"the {width}x{height} video (expected [{height}, {width}])"
                )
            mask = decode_rle(prompt.mask_counts, height, width)
        x0, y0, x1, y1 = prompt.box
        if x1 < 0 or y1 < 0 or x0 >= width or y0 >= height:
            raise ValueError(
                f"SAM 3D Body frame {frame_index}: box {list(prompt.box)} lies outside the {width}x{height} video"
            )
        size = self.config.image_size
        box = np.array(prompt.box, dtype=np.float32)
        center, side, affine = crop_transform(box, size, MIN_CROP_SIDE)
        return _Crop(
            frame_index=frame_index,
            id=prompt.id,
            box=box,
            image=warp_crop(frame, affine, size),
            mask=None if mask is None else warp_crop(mask, affine, size),
            center=center,
            side=side,
            affine=affine,
            cam_int=cam_int,
        )

    @torch.inference_mode()
    def _run_network(self, crops: list[_Crop]) -> dict[str, torch.Tensor]:
        """Run the network on a batch of crops under PyTorch's default attention kernels.

        Args:
            crops: At most ``CHUNK_SIZE`` crops.

        Returns:
            The outputs of ``Sam3DBody.forward``, one row per crop.
        """
        device = self._device
        size = self.config.image_size

        def tensor(values: list[np.ndarray] | list[np.float32] | list[float]) -> torch.Tensor:
            """Stack per-crop values into a float32 tensor on the network's device."""
            return torch.from_numpy(np.stack(values)).to(device=device, dtype=torch.float32)

        empty = np.zeros((size, size), dtype=np.uint8)
        with _default_sdpa_kernels():
            return self.model(
                images=tensor([crop.image for crop in crops]).permute(0, 3, 1, 2).div(255),
                masks=tensor([empty if crop.mask is None else crop.mask for crop in crops]).unsqueeze(1),
                mask_scores=tensor([0.0 if crop.mask is None else 1.0 for crop in crops]),
                bbox_center=tensor([crop.center for crop in crops]),
                bbox_scale=tensor([crop.side for crop in crops]),
                affine=tensor([crop.affine for crop in crops]),
                cam_int=tensor([crop.cam_int for crop in crops]),
                rig=self.rig,
            )

    def _reconstruct(self, crops: list[_Crop], return_vertices: bool) -> dict[str, np.ndarray]:
        """Reconstruct the bodies of a batch of crops.

        Args:
            crops: At most ``CHUNK_SIZE`` crops.
            return_vertices: Whether to include the meshes.

        Returns:
            Arrays keyed like the payload of ``estimate``, one row per crop:
            ``frame_index``, ``id``, ``box``, the float32 arrays of
            ``BODY_FIELDS`` and, on request, ``vertices`` in ``VERTEX_DTYPE``.

        Raises:
            ValueError: The network returned a non-finite value for a crop,
                which a degenerate box or camera can cause.
        """
        output = self._run_network(crops)
        result = {key: output[name].float().cpu().numpy() for key, name in BODY_FIELDS.items()}
        finite = np.all([np.isfinite(values).reshape(len(crops), -1).all(axis=1) for values in result.values()], axis=0)
        if not finite.all():
            bad = crops[int(np.argmin(finite))]
            raise ValueError(
                f"SAM 3D Body frame {bad.frame_index}: no finite body for id {bad.id}; check its box and intrinsics"
            )
        result["frame_index"] = np.array([crop.frame_index for crop in crops], dtype=np.int32)
        result["id"] = np.array([crop.id for crop in crops], dtype=np.int32)
        result["box"] = np.stack([crop.box for crop in crops])
        if return_vertices:
            result["vertices"] = output["pred_vertices"].cpu().numpy().astype(VERTEX_DTYPE)
        return result

    def estimate(
        self,
        video: object,
        prompts: dict[int, list[BodyPrompt]],
        intrinsics: dict[int, np.ndarray] | None = None,
        use_masks: bool = True,
        return_vertices: bool = False,
    ) -> dict[str, Any]:
        """Reconstruct every prompted person of a video.

        Crops are reconstructed as soon as ``CHUNK_SIZE`` of them are ready,
        so host memory holds at most one chunk of crops whatever the number of
        people on a frame.

        Args:
            video: See ``_video_frames``.
            prompts: ``{frame_index: prompts}`` from ``parse_frames``.
            intrinsics: ``{frame_index: matrix}`` from ``parse_intrinsics``,
                or ``None`` for the default intrinsics of the frame size.
            use_masks: Whether to give the prompts' masks to the network.
            return_vertices: Whether to return the meshes.

        Returns:
            The ``video_bodies`` payload. ``width``, ``height``, ``fps`` and
            ``num_frames`` describe the video and ``frames`` lists the
            requested frame indices in order. The remaining entries hold one
            row per body, ordered by frame and then by request order, and are
            absent when the request lists no person: ``frame_index`` and
            ``id`` (int32), ``box`` (float32 ``[N, 4]``) and the float32
            arrays of ``BODY_FIELDS``. ``vertices`` (float16 ``[N, V, 3]``)
            and ``faces`` (int32 ``[F, 3]``) are present when meshes were
            requested; ``vertices`` only when there is at least one body.

        Raises:
            ValueError: The video cannot be used (see ``_video_frames``), a
                prompted frame is outside it, meshes are requested for too
                many instances, or a prompt does not fit its frame (see
                ``_crop`` and ``_reconstruct``).
            av.error.FFmpegError: The file cannot be opened or decoded.
        """
        if return_vertices:
            check_vertices_limit(prompts)
        frames, fps, expected_frames = _video_frames(video, set(prompts))
        last_prompted = max(prompts)
        if last_prompted >= expected_frames:
            raise ValueError(f"SAM 3D Body frame_index {last_prompted} is outside the {expected_frames}-frame video")
        pending: list[_Crop] = []
        chunks: list[dict[str, np.ndarray]] = []
        num_frames = width = height = 0
        for index, frame in enumerate(frames):
            num_frames += 1
            if frame is None:
                continue
            if index == 0:
                height, width = frame.shape[:2]
            for prompt in prompts.get(index, ()):
                cam_int = default_intrinsics(width, height) if intrinsics is None else intrinsics[index]
                pending.append(self._crop(frame, index, prompt, cam_int, use_masks))
                if len(pending) == CHUNK_SIZE:
                    chunks.append(self._reconstruct(pending, return_vertices))
                    pending = []
        if last_prompted >= num_frames:
            raise ValueError(f"SAM 3D Body video ended after {num_frames} frames, before frame {last_prompted}")
        if pending:
            chunks.append(self._reconstruct(pending, return_vertices))

        result: dict[str, Any] = {
            "width": width,
            "height": height,
            "fps": fps,
            "num_frames": num_frames,
            "frames": list(prompts),
        }
        if chunks:
            result.update({key: np.concatenate([chunk[key] for chunk in chunks]) for key in chunks[0]})
        if return_vertices:
            result["faces"] = self.model.head_pose.faces.cpu().numpy().astype(np.int32)
        return result

    def forward(self, req: DiffusionRequestBatch) -> DiffusionOutput:
        """Serve one request.

        Args:
            req: A batch with exactly one prompt whose ``multi_modal_data``
                holds the ``video`` and whose sampling params carry
                ``frames`` and the optional ``intrinsics``, ``use_masks`` and
                ``return_vertices`` in ``extra_args``.

        Returns:
            ``DiffusionOutput(output={"video_bodies": payload})``, or an
            output with ``error`` and status 400 for an invalid request,
            including one whose ``frames`` or ``intrinsics`` hold a number
            beyond float64 or are nested too deeply to describe.
        """
        if len(req.prompts) != 1:
            return DiffusionOutput(error="SAM 3D Body takes exactly one video per request.", error_status_code=400)
        prompt = req.prompts[0]
        data = {} if isinstance(prompt, str) else (prompt.get("multi_modal_data") or {})
        if data.get("video") is None:
            return DiffusionOutput(error="SAM 3D Body requires an input video.", error_status_code=400)
        try:
            extra = dict(getattr(req.sampling_params, "extra_args", None) or {})
            try:
                prompts = parse_frames(extra.get("frames"))
                intrinsics = parse_intrinsics(extra.get("intrinsics"), list(prompts))
            except RecursionError as error:
                raise ValueError("SAM 3D Body frames or intrinsics are nested too deeply") from error
            result = self.estimate(
                data["video"],
                prompts,
                intrinsics,
                use_masks=_bool_option(extra, "use_masks", True),
                return_vertices=_bool_option(extra, "return_vertices", False),
            )
        except (TypeError, ValueError, av.error.FFmpegError) as error:
            return DiffusionOutput(error=str(error), error_status_code=400)
        return DiffusionOutput(output={"video_bodies": result})
