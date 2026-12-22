# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""GPU checks for Qwen-Image 2.1 RGBA postprocessing."""

import json
from types import SimpleNamespace

import pytest
import torch
from diffusers.image_processor import VaeImageProcessor

from tests.helpers.device import DEVICE_TYPE
from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.models.qwen_image_21.pipeline_qwen_image_21 import get_qwen_image_21_post_process_func

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


@hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
@torch.inference_mode()
def test_qwen21_bf16_postprocess_rgba(tmp_path):
    vae_dir = tmp_path / "vae"
    vae_dir.mkdir()
    (vae_dir / "config.json").write_text(json.dumps({"temperal_downsample": [False] * 4}))
    process = get_qwen_image_21_post_process_func(SimpleNamespace(model=str(tmp_path)))
    ref = VaeImageProcessor(vae_scale_factor=16)
    probe = torch.tensor([-2.0, 0.0, 0.5, 2.0], dtype=torch.bfloat16, device=DEVICE_TYPE).view(1, 4, 1, 1)
    (pixel,) = process(probe)
    assert pixel.mode == "RGBA"
    assert pixel.getpixel((0, 0)) == (0, 128, 191, 255)

    # Exercise every finite BF16 input, including rounding ties and clipping.
    values = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(torch.bfloat16).nan_to_num()
    images = values.view(2, 4, 64, 128).to(DEVICE_TYPE)
    for image in (images, images.contiguous(memory_format=torch.channels_last)):
        before = image.clone()
        actual = process({"payload": {"image": image}, "metadata": {"tag": 1}})
        assert actual["metadata"] == {"tag": 1}
        output = actual["payload"]["image"]
        expected = ref.postprocess(image)
        assert len(output) == len(expected)
        for a, b in zip(output, expected, strict=True):
            assert a.mode == b.mode == "RGBA"
            assert a.size == b.size
            assert a.tobytes() == b.tobytes()
        assert torch.equal(image, before)
