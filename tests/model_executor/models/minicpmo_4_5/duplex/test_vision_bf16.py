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


@pytest.mark.parametrize(
    "device,packing,prefetch,compatible,budget,workers",
    [
        ("cuda:0", True, True, True, 8, (2, 4)),
        ("cuda:0", True, True, True, 4, (2, 2)),
        ("cuda:0", True, True, True, 3, (0, 3)),
        ("cuda:0", True, False, True, 8, (0, None)),
        ("cuda:0", False, True, True, 8, (0, None)),
        ("cuda:0", True, True, False, 8, (0, None)),
        ("cpu", True, True, True, 8, (0, None)),
    ],
)
def test_cuda_vision_prefetch_budget(device, packing, prefetch, compatible, budget, workers):
    stage = SimpleNamespace(
        processor=SimpleNamespace(),
        config=SimpleNamespace(
            duplex_bf16_vision_input=packing, duplex_vision_cpu_prefetch_batches=4096 if prefetch else 0
        ),
    )
    with (
        patch.object(BF16VisionFrameProcessor, "try_create", return_value=object() if compatible else None),
        patch("vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0._vision_cpu_budget", return_value=budget),
    ):
        runtime = MiniCPMO45Stage0DuplexRuntime(stage, device=device)
    assert (runtime._vision_prefetch_workers, runtime._vision_cpu_workers) == workers
    assert runtime.vision_cpu_prefetch_enabled is (workers[0] > 0)
    assert runtime._early_vision_capacity == (4096 if workers[1] is not None else 32)


def test_ready_frame_prefetch_retains_a_full_c64_wave(monkeypatch):
    from concurrent.futures import Future

    stage = SimpleNamespace(
        processor=SimpleNamespace(),
        config=SimpleNamespace(duplex_bf16_vision_input=True, duplex_vision_cpu_prefetch_batches=64),
    )
    with (
        patch.object(BF16VisionFrameProcessor, "try_create", return_value=object()),
        patch("vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0._vision_cpu_budget", return_value=8),
    ):
        runtime = MiniCPMO45Stage0DuplexRuntime(stage, device="cuda:0")

    def submit(fn, frames, discarded, *_args):
        ready: Future[list[str]] = Future()
        ready.set_result(list(frames))
        return ready

    monkeypatch.setattr(
        "vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0._frame_preprocess_pool",
        lambda *a, **kw: SimpleNamespace(submit=submit),
    )
    for i in range(64):
        runtime.prefetch_vision_cpu(
            {"duplex": {"session_id": str(i), "seq": 0, "data_plane": True, "payload": {"video_frames": [str(i)]}}}
        )
    for i in range(64):
        ready = runtime._take_early_vision_frames((str(i), None, 0), (str(i),))
        assert ready is not None and ready.result() == [str(i)]
    assert not runtime._early_vision_frames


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


def test_all_rgb_intensities_keep_the_checkpoint_patch_order():
    processor = CheckpointProcessor()
    fast = BF16VisionFrameProcessor.try_create(processor)
    assert fast is not None
    values = np.arange(256, dtype=np.uint8).reshape(8, 32)
    frame = Image.fromarray(np.stack([values, values[::-1], values[:, ::-1]], axis=-1))
    fast.process(frame, 1)
    result = fast.process(frame, 1)
    assert result["pixel_values"][0][0].dtype == torch.bfloat16
    assert fast._equal_input(result, processor.process_image([frame], max_slice_nums=1))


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
