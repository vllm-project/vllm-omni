# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.distributed.autoencoders.wan_decoder_utils import _resample_forward_channels_last
from vllm_omni.diffusion.models.dreamzero.wan_vae_feat_cache_patch import _wan_resample_forward_tensorized
from vllm_omni.diffusion.models.lance.wan_vae import Resample
from vllm_omni.diffusion.models.qwen_image.autoencoder_kl_qwenimage import QwenImageResample
from vllm_omni.diffusion.models.qwen_image_21.autoencoder_kl_qwenimage21 import QwenImage21Resample

pytestmark = [pytest.mark.cpu, pytest.mark.core_model, pytest.mark.diffusion]


@pytest.mark.parametrize(
    "forward",
    [
        _resample_forward_channels_last,
        _wan_resample_forward_tensorized,
        Resample.forward,
        QwenImageResample.forward,
        QwenImage21Resample.forward,
    ],
)
def test_resample_cache_index_lifetime(forward):
    layer = SimpleNamespace(mode="upsample3d", resample=torch.nn.Identity())
    x = torch.ones(1, 2, 1, 2, 2)
    other = SimpleNamespace(mode="upsample3d", resample=torch.nn.Identity())
    for current in (layer, other, layer):
        cache = [None]
        forward(current, x, feat_cache=cache)
        assert cache[0] is not None

    cache = [None, None]
    cursor = [0]
    forward(layer, x, feat_cache=cache, feat_idx=cursor)
    forward(other, x, feat_cache=cache, feat_idx=cursor)
    assert cursor == [2]
    assert all(entry is not None for entry in cache)
