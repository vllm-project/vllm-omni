# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Shared input and vendor reference for ImageSR real-checkpoint tests."""

import os
from pathlib import Path

import pytest
import torch
from PIL import Image, ImageDraw

from vllm_omni.platforms import current_omni_platform

MODEL_PATH = os.getenv("KANDINSKY_IMAGESR_MODEL_PATH", "")
UPSCALE_FACTORS = (1, 2, 4)
CREATIVITY = 4


def make_imagesr_input() -> Image.Image:
    image = Image.new("RGB", (321, 257), (20, 40, 90))
    ImageDraw.Draw(image).text((9, 10), "ImageSR 2.0", fill=(255, 255, 255))
    return image


@pytest.fixture(scope="session")
def imagesr_reference() -> dict[int, bytes]:
    vendor = pytest.importorskip("kandinsky_image_sr", exc_type=ModuleNotFoundError)
    assert Path(MODEL_PATH).is_dir(), "KANDINSKY_IMAGESR_MODEL_PATH must point to a local BF16 checkpoint directory"
    image = make_imagesr_input()
    pipeline = vendor.KandinskyImageSRPipeline.from_pretrained(MODEL_PATH, local_files_only=True, dtype=torch.bfloat16)
    try:
        pipeline.to("cuda")
        return {
            factor: pipeline(image=image, upscale_factor=factor, creativity=CREATIVITY, output_type="pil")
            .images[0]
            .convert("RGB")
            .tobytes()
            for factor in UPSCALE_FACTORS
        }
    finally:
        del pipeline
        current_omni_platform.empty_cache()
