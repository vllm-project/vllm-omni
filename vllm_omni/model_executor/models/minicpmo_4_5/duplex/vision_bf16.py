# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Prepare BF16 duplex frame inputs with the checkpoint's original resizing."""

from threading import Lock
from typing import Any

import numpy as np
import torch
from PIL import Image
from transformers.image_utils import ChannelDimension
from vllm.logger import init_logger

logger = init_logger(__name__)


class BF16VisionFrameProcessor:
    """Resize normally, then combine patch packing, normalization and casting."""

    def __init__(self, processor: Any) -> None:
        self.processor = processor
        self.image_processor = processor.image_processor
        intensities = np.arange(256, dtype=np.float32) / 255
        rgb = np.broadcast_to(intensities[None, :, None], (1, 256, 3))
        normalized = self.image_processor.normalize(
            image=rgb,
            mean=self.image_processor.mean,
            std=self.image_processor.std,
            input_data_format=ChannelDimension.LAST,
        )
        self._lookup = torch.from_numpy(normalized[0].T.copy()).to(torch.bfloat16).view(torch.uint16).numpy()
        self._verified: dict[int, bool] = {}
        self._lock = Lock()

    @classmethod
    def try_create(cls, processor: Any) -> "BF16VisionFrameProcessor | None":
        try:
            return cls(processor)
        except Exception:  # noqa: BLE001
            logger.warning_once("MiniCPM-o BF16 frame qualification failed, keeping the checkpoint processor")
            return None

    @staticmethod
    def _equal_input(candidate: dict[str, Any], baseline: Any) -> bool:
        (expected_patches,) = baseline["pixel_values"]
        (actual_patches,) = candidate["pixel_values"]
        return (
            torch.equal(candidate["tgt_sizes"][0], baseline["tgt_sizes"][0])
            and torch.equal(candidate["image_sizes"][0][0], baseline["image_sizes"][0][0])
            and len(expected_patches) == len(actual_patches)
            and all(
                torch.equal(actual, expected.to(torch.bfloat16))
                for actual, expected in zip(actual_patches, expected_patches, strict=True)
            )
        )

    def _prepare(self, frame: Image.Image, max_slices: int) -> dict[str, Any] | None:
        if frame.mode != "RGB":
            return None
        patch_size = self.image_processor.patch_size
        patches = []
        grids = []
        for tile in self.image_processor.get_sliced_images(frame, max_slices):
            width, height = tile.size
            if tile.mode != "RGB" or width % patch_size or height % patch_size:
                return None
            grid_h, grid_w = height // patch_size, width // patch_size
            rgb = np.asarray(tile)
            grid = rgb.transpose(2, 0, 1).reshape(3, grid_h, patch_size, grid_w, patch_size)
            packed = np.ascontiguousarray(grid.transpose(0, 2, 1, 3, 4)).reshape(3, patch_size, -1)
            bits = self._lookup[np.arange(3)[:, None, None], packed]
            patches.append(torch.from_numpy(bits).view(torch.bfloat16))
            grids.append((grid_h, grid_w))
        if not patches:
            return None
        return {
            "pixel_values": [patches],
            "image_sizes": [[torch.tensor(frame.size)]],
            "tgt_sizes": [torch.tensor(grids)],
        }

    def process(self, frame: Image.Image, max_slices: int) -> Any:
        candidate = None
        if self._verified.get(max_slices) is not False:
            try:
                candidate = self._prepare(frame, max_slices)
            except Exception:  # noqa: BLE001
                logger.warning_once("MiniCPM-o BF16 frame preparation failed, using the checkpoint processor")
        if candidate is None:
            return self.processor.process_image([frame], max_slice_nums=max_slices)
        if self._verified.get(max_slices) is True:
            return candidate
        with self._lock:
            baseline = self.processor.process_image([frame], max_slice_nums=max_slices)
            try:
                self._verified[max_slices] = self._equal_input(candidate, baseline)
            except Exception:  # noqa: BLE001
                self._verified[max_slices] = False
        return candidate if self._verified[max_slices] else baseline
