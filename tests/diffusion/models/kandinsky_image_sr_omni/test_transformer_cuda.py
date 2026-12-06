# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Kandinsky ImageSR transformer built on a CUDA device keeps the reference RoPE tables bit for bit.

The reference builds its RoPE frequency tables on the CPU and moves them; ``torch.exp`` on CUDA differs from the CPU
result in the last bits, and over 50 blocks that grows into a visible gap on a real tile.
"""

import pytest
import torch
from vllm.utils.torch_utils import set_default_torch_dtype

from tests.diffusion.models.kandinsky_image_sr_omni.checkpoint_layout import REAL_TRANSFORMER_CONFIG
from tests.diffusion.models.kandinsky_image_sr_omni.fixtures import sdpa_diffusion_config
from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.models.kandinsky6.kandinsky6_transformer import RoPE3D
from vllm_omni.diffusion.models.kandinsky_image_sr.kandinsky_image_sr_transformer import (
    KandinskyImageSRTransformer3DModel,
)

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_rope_tables_built_on_cuda_equal_cpu_tables(dist_env):
    config = {**REAL_TRANSFORMER_CONFIG, "num_visual_blocks": 1}
    with set_default_torch_dtype(torch.bfloat16), torch.device("cuda"), sdpa_diffusion_config():
        model = KandinskyImageSRTransformer3DModel.from_config(config)
    with torch.device("cpu"):
        cpu_rope = RoPE3D(tuple(config["axes_dims"]))
    for index in range(3):
        table = getattr(model.visual_rope_embeddings, f"args_{index}")
        assert table.device.type == "cuda"
        assert table.dtype == torch.float32
        assert torch.equal(table.cpu(), getattr(cpu_rope, f"args_{index}"))
