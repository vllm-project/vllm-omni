# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
from __future__ import annotations

from collections.abc import Sequence

from vllm_omni.diffusion.sched.sigma_schedule import DMD2SigmaSchedule


def _align_frame_count(frame_count: int) -> int:
    """Snap ``frame_count`` up to the MiniMax H3 17n+5 frame boundary."""
    if frame_count <= 0:
        return 1
    current = int(frame_count)
    while current % 17 != 5:
        current += 1
    return current


def _video_latent_t(frame_count: int) -> int:
    if frame_count <= 5:
        return 2
    return ((int(frame_count) - 5) // 17) * 5 + 2


def _frame_count_from_video_latent_t(out_t: int) -> int:
    if out_t == 1:
        return 1
    if out_t < 2 or (out_t - 2) % 5 != 0:
        raise ValueError("MiniMax H3 video latent T must be 1 or match 5n+2")
    return 17 * ((int(out_t) - 2) // 5) + 5


def _audio_latent_t(duration_seconds: float) -> int:
    # Rounding happens at the 40 Hz audio latent boundary.
    return int(round(float(duration_seconds) * 40.0))


def _time_shift_sigmas(
    *,
    num_steps: int = 50,
    shift_scale: float = 6.0,
    base_schedule: Sequence[float] | None = None,
) -> list[float]:
    """Build N + 1 sigma boundaries for N denoiser evaluations.

    ``base_schedule`` supplies the rectified-flow positions explicitly and takes
    precedence over ``num_steps``. Distilled checkpoints need it because their
    few-step schedule is not the uniform one ``num_steps`` produces; validation
    and the shift itself live in the shared :class:`DMD2SigmaSchedule`.
    """
    if shift_scale <= 0:
        raise ValueError("MiniMax H3 shift_scale must be > 0")

    if base_schedule is not None:
        return DMD2SigmaSchedule.from_positions(base_schedule).shifted_sigmas(shift_scale)

    import torch

    if num_steps <= 0:
        raise ValueError("MiniMax H3 num_steps must be > 0")

    # Requests count denoiser evaluations, not sigma points. Include both
    # endpoints so even a one-step request traverses the full [1.0, 0.0] range.
    base = torch.linspace(
        1.0,
        0.0,
        int(num_steps) + 1,
        device="cpu",
        dtype=torch.float32,
    )
    shifted = float(shift_scale) * base / (1 + (float(shift_scale) - 1) * base)
    # In float32 the first sigma can round one ulp above 1 (flow_shift 2.14, for example), which the
    # sampler rejects. The last sigma is exactly 0 and the others are positive, so only 1 needs a clamp.
    return shifted.clamp(max=1.0).tolist()


class MiniMaxH3ShapePlanner:
    """Compute MiniMax H3 frame, latent-shape, and time-shift values."""

    def align_frame_count(self, frame_count: int) -> int:
        return _align_frame_count(frame_count)

    def video_latent_t(self, frame_count: int) -> int:
        return _video_latent_t(frame_count)

    def frame_count_from_video_latent_t(self, out_t: int) -> int:
        return _frame_count_from_video_latent_t(out_t)

    def audio_latent_t(self, duration_seconds: float) -> int:
        return _audio_latent_t(duration_seconds)

    def time_shift_sigmas(
        self,
        *,
        num_steps: int = 50,
        shift_scale: float = 6.0,
        base_schedule: Sequence[float] | None = None,
    ) -> list[float]:
        return _time_shift_sigmas(
            num_steps=num_steps,
            shift_scale=shift_scale,
            base_schedule=base_schedule,
        )


MINIMAX_H3_SHAPE_PLANNER = MiniMaxH3ShapePlanner()

MINIMAX_H3_REQUEST_FPS = 24


def minimax_h3_requested_num_frames(sampling: object) -> int | None:
    """Recover the caller's frame request before 17n+5 alignment.

    ``resolve_minimax_h3_shape`` snaps ``num_frames``/``duration_seconds`` up
    to the chunked VAE grid, so the aligned count loses the original request.
    This resolver owns the request-side precedence and the duration-to-frames
    conversion so the trim target cannot drift from the alignment input.
    ``None`` means the request took the task default (or no explicit length).
    """
    from collections.abc import Mapping

    extra = getattr(sampling, "extra_args", None) or {}
    target = extra.get("target")
    target = target if isinstance(target, Mapping) else {}
    duration = target.get("duration_seconds", extra.get("duration_seconds", extra.get("duration")))
    if duration is not None:
        try:
            return int(round(float(duration) * MINIMAX_H3_REQUEST_FPS))
        except (TypeError, ValueError):
            return None
    num_frames = getattr(sampling, "num_frames", None)
    try:
        num_frames = int(num_frames) if num_frames is not None else 0
    except (TypeError, ValueError):
        return None
    return num_frames if num_frames > 1 else None


# Default denoise step count when a request omits ``num_inference_steps``;
# the diffusion-stage resolver and the split-stage intake must agree on it.
MINIMAX_H3_DEFAULT_NUM_INFERENCE_STEPS = 50


def minimax_h3_align_frame_count(frame_count: int) -> int:
    return MINIMAX_H3_SHAPE_PLANNER.align_frame_count(frame_count)


def minimax_h3_frame_count_from_video_latent_t(out_t: int) -> int:
    return MINIMAX_H3_SHAPE_PLANNER.frame_count_from_video_latent_t(out_t)


def minimax_h3_time_shift_sigmas(
    *,
    num_steps: int = 50,
    shift_scale: float = 6.0,
    base_schedule: Sequence[float] | None = None,
) -> list[float]:
    return MINIMAX_H3_SHAPE_PLANNER.time_shift_sigmas(
        num_steps=num_steps,
        shift_scale=shift_scale,
        base_schedule=base_schedule,
    )
