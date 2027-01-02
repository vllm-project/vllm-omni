# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace

import torch

from vllm_omni.diffusion.media import (
    DiffusionMediaOutput,
    FloatVideoConsumer,
    VideoTensorEncoding,
    VideoTensorLayout,
    VideoTransportConstraints,
    VideoValueRange,
)
from vllm_omni.diffusion.postprocess.rife_interpolator import interpolate_video_tensor
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

_BF16_VIDEO_CHUNK_BYTES = 32 << 20


def _bf16_video_to_numpy(tensor: torch.Tensor):
    """Denormalize BF16 without mutating the input and return planar-backed BTHWC float32."""
    b, c, t, h, w = tensor.shape
    video = tensor.detach().permute(0, 2, 1, 3, 4)
    out = torch.empty((b, t, c, h, w), dtype=torch.float32, device="cpu")
    bytes_per_frame_group = b * c * h * w * tensor.element_size()
    chunk = max(1, _BF16_VIDEO_CHUNK_BYTES // bytes_per_frame_group)
    for start in range(0, t, chunk):
        stop = start + chunk
        frames = video[:, start:stop].mul(0.5).add_(0.5).clamp_(0.0, 1.0)
        out[:, start:stop].copy_(frames)
    return out.permute(0, 1, 3, 4, 2).numpy()


def finalize_diffusion_media(
    media: DiffusionMediaOutput,
    *,
    sampling_params: OmniDiffusionSamplingParams,
) -> dict[str, object]:
    """Finalize typed video media without invoking a model postprocessor."""
    media.validate()
    if not media.prepared_for_transport:
        raise ValueError("Diffusion media reached the engine before transport preparation")

    video = media.video
    metadata = deepcopy(media.metadata)
    consumers = video.constraints.pending_float_consumers
    if FloatVideoConsumer.FRAME_INTERPOLATION in consumers:
        if video.spec.encoding is not VideoTensorEncoding.NORMALIZED_FLOAT:
            raise ValueError("Frame interpolation requires NORMALIZED_FLOAT video")
        # RIFE guesses [0,1] vs [-1,1] from the tensor's min/max, so relying on
        # the sample content misclassifies both an all-nonnegative [-1,1] clip
        # (read as [0,1]) and a [0,1] clip whose single bf16 value overshoots 1
        # (read as [-1,1]). Always map to unit range per the declared spec and
        # clamp to [0,1] before RIFE, then restore the declared range so
        # downstream denormalization is correct regardless of the sample.
        to_negative_one = video.spec.value_range is VideoValueRange.NEGATIVE_ONE_TO_ONE
        if to_negative_one:
            interp_input = video.tensor.mul(0.5).add(0.5).clamp_(0.0, 1.0)
        else:
            interp_input = video.tensor.clamp(0.0, 1.0)
        interpolated, multiplier = interpolate_video_tensor(
            interp_input,
            exp=sampling_params.frame_interpolation_exp,
            scale=sampling_params.frame_interpolation_scale,
            model_path=sampling_params.frame_interpolation_model_path,
        )
        if to_negative_one:
            interpolated = interpolated.mul(2.0).sub(1.0)
        consumers = consumers - {FloatVideoConsumer.FRAME_INTERPOLATION}
        video = replace(
            video,
            tensor=interpolated,
            constraints=VideoTransportConstraints(pending_float_consumers=frozenset(consumers)),
        )
        metadata["video"] = {**metadata.get("video", {}), "video_fps_multiplier": multiplier}

    if consumers:
        names = sorted(consumer.value for consumer in consumers)
        raise ValueError(f"Video has pending float consumers at finalization: {names}")

    output_type = getattr(sampling_params, "output_type", None) or "np"
    if output_type == "latent":
        raise ValueError("Latent output cannot be finalized from VideoMediaOutput")

    if video.spec.encoding is VideoTensorEncoding.UINT8_FRAMES:
        if video.spec.layout is not VideoTensorLayout.BTHWC:
            raise ValueError("UINT8_FRAMES video must use BTHWC layout")
        if output_type != "np":
            raise ValueError(f"UINT8_FRAMES finalization does not support output_type={output_type!r}")
        frames = video.tensor.detach().cpu().numpy()
    else:
        if video.spec.layout is not VideoTensorLayout.BCTHW:
            raise ValueError("NORMALIZED_FLOAT video must use BCTHW layout")
        do_denormalize = video.spec.value_range is VideoValueRange.NEGATIVE_ONE_TO_ONE
        if (
            output_type == "np"
            and do_denormalize
            and video.tensor.device.type == "cpu"
            and video.tensor.dtype == torch.bfloat16
        ):
            frames = _bf16_video_to_numpy(video.tensor)
        else:
            from diffusers.video_processor import VideoProcessor

            frames = VideoProcessor(vae_scale_factor=8).postprocess_video(
                video.tensor,
                output_type=output_type,
                do_denormalize=[do_denormalize] * video.tensor.shape[2],
            )

    return {
        "payload": {"video": frames},
        "metadata": metadata,
    }
