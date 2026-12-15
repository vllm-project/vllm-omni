# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""SenseNova-Realita V1.0 RefA2V: a reference image, driving speech and per-segment motion prompts -> a talking video.

The sample is one item of the official manifest format (``examples/examples.json`` of
OpenSenseNova/SenseNova-Realita): ``reference_image``, ``audio_path``, ``global_text``, ``height``, ``width``
and ``segments`` of ``{end_frame, motion_text}``. Relative paths resolve against the manifest.

Usage:
    python refa2v.py --model sensenova/SenseNova-Realita-V1.0 \
        --manifest examples.json --sample 27_refa2v --output 27_refa2v.mp4
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from vllm_omni.diffusion.utils.media_utils import mux_video_audio_bytes
from vllm_omni.entrypoints.omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="sensenova/SenseNova-Realita-V1.0")
    parser.add_argument("--manifest", required=True, help="JSON list in the official manifest format.")
    parser.add_argument("--sample", default=None, help="sample_id to run (default: the first item).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="realita_refa2v.mp4")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = Path(args.manifest).resolve()
    items = json.loads(manifest.read_text(encoding="utf-8"))
    item = next(entry for entry in items if args.sample in (None, entry.get("sample_id")))
    references = item["reference_image"]
    reference = references[0] if isinstance(references, list) else references

    omni = Omni(model=args.model, model_class_name="SenseNovaRealitaPipeline")
    outputs = omni.generate(
        {
            "prompt": item["global_text"],
            "multi_modal_data": {
                "image": Image.open(manifest.parent / reference),
                "audio": str(manifest.parent / item["audio_path"]),
            },
        },
        OmniDiffusionSamplingParams(
            height=item["height"],
            width=item["width"],
            seed=args.seed,
            extra_args={"segments": item["segments"], "source_fps": item.get("fps", 24)},
        ),
    )
    output = outputs[0] if isinstance(outputs, list) else outputs
    media = output.multimodal_output or {}
    frames = np.asarray(output.images[0] if isinstance(output.images, list) else output.images)
    while frames.ndim > 4:
        frames = frames[0]
    frames = (frames * 255).round().clip(0, 255).astype(np.uint8)
    video = mux_video_audio_bytes(
        frames, media["audio"], fps=float(media["fps"]), audio_sample_rate=int(media["audio_sample_rate"])
    )
    Path(args.output).write_bytes(video)
    print(f"saved {args.output}: {frames.shape[0]} frames at {media['fps']} fps")


if __name__ == "__main__":
    main()
