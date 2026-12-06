# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""
Character animation example using Wan-Animate-2.

Animates a reference image with the motion of a driving video.

Usage:
    python wan_animate.py \
        --model Wan-AI/Wan2.2-Animate-2-14B-Diffusers \
        --image reference.png \
        --video driving.mp4 \
        --prompt "A person dancing" \
        --enable-layerwise-offload
"""

import argparse
import time
from pathlib import Path

import numpy as np
import PIL.Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Animate a reference image with a driving video (Wan-Animate-2).")
    parser.add_argument("--model", required=True, help="Local path or HuggingFace ID of the Diffusers checkpoint.")
    parser.add_argument("--image", required=True, help="Path to the reference image.")
    parser.add_argument("--video", required=True, help="Path to the driving video.")
    parser.add_argument("--prompt", default="", help="Text prompt describing the scene.")
    parser.add_argument("--negative-prompt", default="", help="Negative prompt, used when guidance scale > 1.")
    parser.add_argument("--height", type=int, default=480, help="Output height (default: 480).")
    parser.add_argument("--width", type=int, default=832, help="Output width (default: 832).")
    parser.add_argument("--num-frames", type=int, default=17, help="Driving frames to use, 4k+1 (default: 17).")
    parser.add_argument("--num-inference-steps", type=int, default=20, help="Denoising steps (default: 20).")
    parser.add_argument(
        "--guidance-scale",
        type=float,
        default=3.0,
        help="CFG scale (default: 3.0). Use 1.0 for the distilled checkpoint.",
    )
    parser.add_argument("--flow-shift", type=float, default=5.0, help="Scheduler flow shift (default: 5.0).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--fps", type=int, default=16, help="Frames per second of the saved MP4 (default: 16).")
    parser.add_argument("--output", default="wan_animate_output.mp4", help="Path to save the output video.")
    parser.add_argument(
        "--enable-layerwise-offload",
        action="store_true",
        help="Offload DiT blocks to CPU layer by layer; needed to fit the 14B model on a 24 GB GPU.",
    )
    parser.add_argument("--enforce-eager", action="store_true", help="Disable torch.compile.")
    return parser.parse_args()


def load_driving_frames(path: str, num_frames: int) -> list[PIL.Image.Image]:
    from vllm.assets.video import video_to_ndarrays

    return [PIL.Image.fromarray(frame) for frame in video_to_ndarrays(path, num_frames=num_frames)]


def extract_video_array(outputs) -> np.ndarray:
    output = outputs[0] if isinstance(outputs, list) else outputs
    images = output.images
    if not images:
        raise ValueError("No video frames found in Omni output.")
    video = np.asarray(images[0] if isinstance(images, list) and len(images) == 1 else images)
    if video.ndim == 5:
        video = video[0]
    if video.ndim != 4 or video.shape[-1] not in (3, 4):
        raise ValueError(f"Expected video shape [frames, height, width, channels], got {video.shape}.")
    return video


def main() -> None:
    args = parse_args()

    # Keep heavy imports below argument parsing so ``--help`` works without the runtime.
    from diffusers.utils import export_to_video

    from vllm_omni.entrypoints.omni import Omni
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    reference = PIL.Image.open(args.image).convert("RGB")
    driving = load_driving_frames(args.video, args.num_frames)

    omni = Omni(
        model=args.model,
        model_class_name="WanAnimate2Pipeline",
        flow_shift=args.flow_shift,
        enable_layerwise_offload=args.enable_layerwise_offload,
        enforce_eager=args.enforce_eager,
    )
    try:
        start = time.perf_counter()
        outputs = omni.generate(
            {
                "prompt": args.prompt,
                "negative_prompt": args.negative_prompt,
                "multi_modal_data": {"image": reference, "video": driving},
            },
            OmniDiffusionSamplingParams(
                height=args.height,
                width=args.width,
                num_frames=args.num_frames,
                num_inference_steps=args.num_inference_steps,
                guidance_scale=args.guidance_scale,
                seed=args.seed,
            ),
        )
        print(f"Generation time: {time.perf_counter() - start:.2f} s")
    finally:
        omni.close()

    frames = extract_video_array(outputs)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    export_to_video(frames, str(output_path), fps=args.fps)
    print(f"Saved {frames.shape[0]} frames to {output_path}")


if __name__ == "__main__":
    main()
