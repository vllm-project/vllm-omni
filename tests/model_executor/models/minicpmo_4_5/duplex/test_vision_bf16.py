# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from PIL import Image

from vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0 import MiniCPMO45Stage0DuplexRuntime
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.vision_bf16 import BF16VisionFrameProcessor

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize(
    "enabled,device,dtype,use_fast",
    [
        (True, "cuda:0", torch.bfloat16, True),
        (False, "cuda:0", torch.bfloat16, False),
        (True, "cuda:0", torch.float16, False),
        (True, "cpu", torch.bfloat16, False),
    ],
)
def test_cuda_frame_packing_respects_config_and_tower_dtype(enabled, device, dtype, use_fast):
    processor = SimpleNamespace(process_image=Mock(return_value="checkpoint"))
    weight = SimpleNamespace(device=torch.device(device), dtype=dtype)
    stage = SimpleNamespace(
        processor=processor,
        config=SimpleNamespace(duplex_bf16_vision_input=enabled),
        get_vision_hidden_states=Mock(),
        vpm=SimpleNamespace(parameters=lambda: iter([weight])),
    )
    packed = SimpleNamespace(process=Mock(return_value="packed"))
    with patch.object(BF16VisionFrameProcessor, "try_create", return_value=packed):
        runtime = MiniCPMO45Stage0DuplexRuntime(stage, device=device)
    frame = Image.new("RGB", (8, 8))
    assert runtime._preprocess_frames([frame]) == ["packed" if use_fast else "checkpoint"]
    assert packed.process.call_count == int(use_fast)


class MiniCPMVImageProcessor:
    patch_size = 2
    mean = (0.5, 0.25, 0.75)
    std = (0.5, 0.5, 0.5)

    def __init__(self):
        self.tile_sizes = [(8, 8)]

    def get_sliced_images(self, image, max_slices):
        return [image.resize(size) for size in self.tile_sizes]

    @staticmethod
    def normalize(image, mean, std, input_data_format):
        return (image - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)


class CheckpointProcessor:
    def __init__(self):
        self.image_processor = MiniCPMVImageProcessor()
        self.calls = 0
        self.corrupt = None

    def process_image(self, images, *, max_slice_nums):
        self.calls += 1
        (image,) = images
        pixels = []
        grids = []
        p = self.image_processor.patch_size
        for tile in self.image_processor.get_sliced_images(image, max_slice_nums):
            rgb = np.asarray(tile, dtype=np.float32) / 255
            normalized = self.image_processor.normalize(rgb, self.image_processor.mean, self.image_processor.std, None)
            chw = torch.from_numpy(normalized.transpose(2, 0, 1).copy())
            unfolded = torch.nn.functional.unfold(chw, p, stride=p).reshape(3, p, p, -1)
            pixels.append(unfolded.permute(0, 1, 3, 2).reshape(3, p, -1))
            grids.append((tile.height // p, tile.width // p))
        result = {
            "pixel_values": [pixels],
            "image_sizes": [[torch.tensor(image.size)]],
            "tgt_sizes": [torch.tensor(grids)],
        }
        if self.corrupt == "pixels":
            pixels[-1][0, 0, 0] = 100
        elif self.corrupt == "grids":
            result["tgt_sizes"][0][0, 0] += 1
        elif self.corrupt == "sizes":
            result["image_sizes"][0][0][0] += 1
        return result


def test_qualified_layout_reuses_lookup_on_different_pixels():
    processor = CheckpointProcessor()
    fast = BF16VisionFrameProcessor.try_create(processor)
    assert fast is not None
    frame = Image.new("RGB", (16, 18), (2, 150, 235))
    assert fast.process(frame, 1)["pixel_values"][0][0].dtype == torch.float32
    different = Image.fromarray(np.random.default_rng(1).integers(0, 256, (18, 16, 3), dtype=np.uint8))
    result = fast.process(different, 1)
    assert processor.calls == 1
    assert result["pixel_values"][0][0].dtype == torch.bfloat16
    assert fast._equal_input(result, processor.process_image([different], max_slice_nums=1))


@pytest.mark.parametrize("mismatch", ["pixels", "grids", "sizes"])
def test_same_slice_limit_cannot_qualify_a_different_tile_layout(mismatch):
    processor = CheckpointProcessor()
    fast = BF16VisionFrameProcessor.try_create(processor)
    assert fast is not None
    frame = Image.new("RGB", (16, 18))
    fast.process(frame, 2)
    assert fast.process(frame, 2)["pixel_values"][0][0].dtype == torch.bfloat16
    processor.image_processor.tile_sizes = [(8, 8), (6, 4), (6, 4)]
    processor.corrupt = mismatch
    for _ in range(2):
        assert fast.process(frame, 2)["pixel_values"][0][0].dtype == torch.float32
    assert processor.calls == 3


def test_packing_failure_falls_back_to_checkpoint():
    processor = CheckpointProcessor()
    fast = BF16VisionFrameProcessor.try_create(processor)
    assert fast is not None
    frame = Image.new("RGB", (16, 18))
    fast.process(frame, 1)
    with patch.object(fast, "_pack", side_effect=RuntimeError):
        assert fast.process(frame, 1)["pixel_values"][0][0].dtype == torch.float32
    assert processor.calls == 2


def test_full_layout_cache_slices_a_new_frame_size_only_in_checkpoint(monkeypatch):
    monkeypatch.setattr("vllm_omni.model_executor.models.minicpmo_4_5.duplex.vision_bf16._MAX_VERIFIED_LAYOUTS", 1)
    processor = CheckpointProcessor()
    fast = BF16VisionFrameProcessor.try_create(processor)
    assert fast is not None
    admitted = Image.new("RGB", (16, 18))
    fast.process(admitted, 1)
    assert fast.process(admitted, 1)["pixel_values"][0][0].dtype == torch.bfloat16

    new_size = Image.new("RGB", (18, 20), (29, 131, 252))
    expected = processor.process_image([new_size], max_slice_nums=1)
    image_processor = processor.image_processor
    with patch.object(image_processor, "get_sliced_images", wraps=image_processor.get_sliced_images) as sliced:
        actual = fast.process(new_size, 1)
    sliced.assert_called_once()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    image_processor.tile_sizes = [(6, 4)]
    result = fast.process(admitted, 1)
    assert result["pixel_values"][0][0].dtype == torch.float32
    assert result["tgt_sizes"][0].tolist() == [[2, 3]]


def test_unknown_processor_skips_acceleration():
    assert BF16VisionFrameProcessor.try_create(object()) is None
