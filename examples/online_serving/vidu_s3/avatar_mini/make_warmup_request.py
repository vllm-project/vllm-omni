# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Write a startup warmup request using the official Avatar example."""

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--num-frames", type=int, default=25)
    parser.add_argument("--resolution", choices=("384", "512"), default="512")
    args = parser.parse_args()
    if args.num_frames < 13 or (args.num_frames - 1) % 12:
        parser.error("--num-frames must be at least 13 and equal to 1 + 12*N")

    assets = args.assets.resolve()
    request = {
        "type": "session.start",
        "prompt": json.dumps(
            json.loads((assets / "avatar_example_prompt.json").read_text(encoding="utf-8")), ensure_ascii=False
        ),
        "format": "m4s",
        "fps": 24,
        "num_frames": args.num_frames,
        "seed": 42,
        "extra_params": {
            "image_path": str(assets / "avatar_example_image.png"),
            "audio_path": str(assets / "avatar_example_audio.wav"),
            "backbone_resolution": args.resolution,
            "video_codec_options": {"preset": "ultrafast", "tune": "zerolatency", "threads": "4"},
        },
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(request, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
