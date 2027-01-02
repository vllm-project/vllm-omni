# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Device-level Pillow parity and tap-cache tests for MiniMax-H3-Image resize."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image

from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3_image as h3i
from vllm_omni.diffusion.models.minimax_h3.image_resize import _device_lanczos_taps, resize_lanczos_uint8
from vllm_omni.platforms import current_omni_platform

pytestmark = [
    pytest.mark.core_model,
    pytest.mark.diffusion,
    *hardware_marks(res={"cuda": "L4", "npu": "A3"}, num_cards=1),
]


@pytest.fixture(scope="module")
def accelerator_device() -> torch.device:
    if not (current_omni_platform.is_cuda() or current_omni_platform.is_npu()):
        pytest.skip("requires a CUDA or Ascend NPU accelerator")
    return current_omni_platform.get_torch_device()


@pytest.mark.parametrize(
    ("src_size", "dst_size", "pattern"),
    [
        ((340, 192), (160, 90), "checker"),
        ((2048, 2048), (1024, 1024), "random"),
        ((2720, 1536), (1280, 720), "random"),
    ],
)
def test_resize_image_output_device_matches_pillow(
    accelerator_device: torch.device,
    src_size: tuple[int, int],
    dst_size: tuple[int, int],
    pattern: str,
) -> None:
    width, height = src_size
    target_w, target_h = dst_size
    if pattern == "checker":
        yy, xx = np.mgrid[0:height, 0:width]
        checker = (((yy // 2) + (xx // 2)) % 2 * 255).astype(np.uint8)
        array = np.stack([checker, 255 - checker, checker], axis=-1)
    else:
        array = np.random.default_rng(width + height).integers(0, 256, (height, width, 3), dtype=np.uint8)

    expected = np.asarray(Image.fromarray(array).resize((target_w, target_h), Image.Resampling.LANCZOS))
    inp = torch.from_numpy(array.copy()).permute(2, 0, 1)[None].contiguous().to(accelerator_device)

    out = h3i.minimax_h3_resize_image_output(inp, target_w, target_h)

    assert out.device == inp.device
    assert out.device.type == accelerator_device.type
    assert out.dtype == torch.uint8
    assert tuple(out.shape) == (1, 3, target_h, target_w)
    assert np.array_equal(out[0].permute(1, 2, 0).cpu().numpy(), expected)


def test_device_lanczos_taps_cache_reuse_on_device(accelerator_device: torch.device) -> None:
    array = np.random.default_rng(11).integers(0, 256, (192, 340, 3), dtype=np.uint8)
    inp = torch.from_numpy(array.copy()).permute(2, 0, 1)[None].contiguous().to(accelerator_device)

    _device_lanczos_taps.cache_clear()
    try:
        first = resize_lanczos_uint8(inp, 160, 90)
        assert _device_lanczos_taps.cache_info().currsize == 2

        second = resize_lanczos_uint8(inp, 160, 90)
        assert torch.equal(second, first)
        assert _device_lanczos_taps.cache_info().hits == 2

        taps_4k = _device_lanczos_taps(4096, 2048, inp.device)
        entry_bytes = sum(t.numel() * t.element_size() for group in taps_4k for t in group)
        assert taps_4k[0][0].device == inp.device
        assert entry_bytes < 512 * 1024
    finally:
        _device_lanczos_taps.cache_clear()
