# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The published Kandinsky ImageSR 2.0 checkpoint has exactly the tensors the native transformer expects.

Needs ``KANDINSKY_IMAGE_SR_MODEL_DIR`` (a local snapshot); skipped without it.
"""

import json
import os
from pathlib import Path

import pytest
import torch
from safetensors import safe_open

from tests.diffusion.models.kandinsky_image_sr_omni.checkpoint_layout import BAKED_26, checkpoint_layout

pytestmark = [pytest.mark.local_model, pytest.mark.cpu, pytest.mark.diffusion]

SAFETENSORS_DTYPES = {"BF16": torch.bfloat16, "F32": torch.float32}


def test_layout_matches_real_header():
    model_dir = os.environ.get("KANDINSKY_IMAGE_SR_MODEL_DIR", "")
    if not model_dir:
        pytest.skip("KANDINSKY_IMAGE_SR_MODEL_DIR is not set")
    root = Path(model_dir)
    config = json.loads((root / "transformer" / "config.json").read_text())
    assert config["_class_name"] == "KandinskyImageSRBakedTransformer3DModel"
    assert tuple(config["baked_timesteps"]) == BAKED_26
    real = {}
    with safe_open(root / "transformer" / "diffusion_pytorch_model.safetensors", framework="pt") as handle:
        for name in handle.keys():
            tensor_slice = handle.get_slice(name)
            real[name] = (tuple(tensor_slice.get_shape()), SAFETENSORS_DTYPES[tensor_slice.get_dtype()])
    assert len(real) == 707
    assert real == checkpoint_layout(config)
