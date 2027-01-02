# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Generate one FLUX.3 accuracy image in an isolated process."""

import argparse

from vllm_omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

PROMPT = "A photorealistic red fox sitting in a snowy forest at sunrise, soft golden light, detailed fur, cinematic composition."


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--quantized", action="store_true")
    args = parser.parse_args()
    config = {"quantization": "mxfp8"} if args.quantized else {}
    model = Omni(model=args.model, enforce_eager=True, **config)
    results = model.generate(
        PROMPT,
        OmniDiffusionSamplingParams(height=512, width=512, num_inference_steps=16, seed=42),
    )
    assert len(results) == 1 and len(results[0].images) == 1
    image = results[0].images[0]
    assert image.mode == "RGB" and image.size == (512, 512)
    image.save(args.output)


if __name__ == "__main__":
    main()
