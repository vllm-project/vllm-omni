# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import numpy as np
import pytest
import torch
from PIL import Image

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3_image as pipeline
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


@hardware_test(res={"npu": "A2"}, num_cards=1)
@pytest.mark.parametrize(("width", "height", "oom"), [(691, 779, False), (1024, 711, False), (691, 779, True)])
def test_npu_downsize_preserves_cpu_rgb(width, height, oom, mocker):
    if not current_omni_platform.is_npu():
        pytest.skip("Requires Ascend")
    rng = np.random.default_rng(83)
    array = rng.integers(0, 256, (1024, 1024, 3), dtype=np.uint8)
    expected = np.asarray(Image.fromarray(array).resize((width, height), Image.Resampling.LANCZOS))
    tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).contiguous().to("npu")
    if oom:
        kernel = mocker.patch.object(pipeline, "resize_lanczos_uint8", side_effect=torch.OutOfMemoryError)
    else:
        kernel = mocker.spy(pipeline, "resize_lanczos_uint8")
    actual = pipeline.minimax_h3_resize_image_output(tensor, width, height)
    kernel.assert_called_once()
    assert actual.device.type == "cpu" and actual.is_contiguous()
    np.testing.assert_array_equal(actual[0].permute(1, 2, 0).numpy(), expected)
