# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Prepare CPU BF16 patches using the checkpoint's original frame slicing."""

from threading import Lock
from typing import Any

import numpy as np
import torch
from PIL import Image
from transformers.image_utils import ChannelDimension
from vllm.logger import init_logger

logger = init_logger(__name__)
_MAX_VERIFIED_LAYOUTS = 128
_FrameInput = tuple[int, tuple[int, int]]
_FrameLayout = tuple[_FrameInput, tuple[tuple[int, int], ...]]


class BF16VisionFrameProcessor:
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
        self._verified: dict[_FrameLayout, bool] = {}
        self._checked_inputs: set[_FrameInput] = set()
        self._lock = Lock()

    @classmethod
    def try_create(cls, processor: Any) -> "BF16VisionFrameProcessor | None":
        if type(getattr(processor, "image_processor", None)).__name__ != "MiniCPMVImageProcessor":
            return None
        try:
            return cls(processor)
        except Exception:  # noqa: BLE001
            logger.warning_once("MiniCPM-o could not initialize BF16 frame preprocessing")
            return None

    @staticmethod
    def _equal_input(candidate: dict[str, Any], baseline: Any) -> bool:
        (expected_patches,) = baseline["pixel_values"]
        (actual_patches,) = candidate["pixel_values"]
        (expected_grids,) = baseline["tgt_sizes"]
        (actual_grids,) = candidate["tgt_sizes"]
        ((expected_size,),) = baseline["image_sizes"]
        ((actual_size,),) = candidate["image_sizes"]
        return (
            torch.equal(actual_grids, expected_grids)
            and torch.equal(actual_size, expected_size)
            and len(expected_patches) == len(actual_patches)
            and all(
                torch.equal(actual.view(torch.int16), expected.to(torch.bfloat16).view(torch.int16))
                for actual, expected in zip(actual_patches, expected_patches, strict=True)
            )
        )

    def _pack(self, tiles: list[Image.Image], size: tuple[int, int], patch_size: int) -> dict[str, Any]:
        patches = []
        grids = []
        for tile in tiles:
            width, height = tile.size
            grid_h, grid_w = height // patch_size, width // patch_size
            rgb = np.asarray(tile)
            grid = rgb.transpose(2, 0, 1).reshape(3, grid_h, patch_size, grid_w, patch_size)
            packed = grid.transpose(0, 2, 1, 3, 4)
            bits = np.empty(packed.shape, dtype=np.uint16)
            # RGB is uint8, so every index fits the 256-entry table. Take
            # can write directly to the destination without a bounds buffer.
            for table, channel, target in zip(self._lookup, packed, bits, strict=True):
                np.take(table, channel, out=target, mode="clip")
            bits = bits.reshape(3, patch_size, -1)
            patches.append(torch.from_numpy(bits).view(torch.bfloat16))
            grids.append((grid_h, grid_w))
        return {
            "pixel_values": [patches],
            "image_sizes": [[torch.tensor(size, device="cpu")]],
            "tgt_sizes": [torch.tensor(grids, device="cpu")],
        }

    def _prepare(self, frame: Image.Image, max_slices: int) -> tuple[_FrameLayout, bool, dict[str, Any]] | None:
        if frame.mode != "RGB":
            return None
        frame_input = (max_slices, frame.size)
        if len(self._verified) >= _MAX_VERIFIED_LAYOUTS and frame_input not in self._checked_inputs:
            return None
        patch_size = self.image_processor.patch_size
        tiles = self.image_processor.get_sliced_images(frame, max_slices)
        if not tiles or any(
            tile.mode != "RGB" or tile.width % patch_size or tile.height % patch_size for tile in tiles
        ):
            return None
        layout = (frame_input, tuple(tile.size for tile in tiles))
        verified = self._verified.get(layout)
        if verified is False:
            return None
        if verified is None:
            with self._lock:
                if len(self._verified) >= _MAX_VERIFIED_LAYOUTS and layout not in self._verified:
                    return None
        return layout, verified is True, self._pack(tiles, frame.size, patch_size)

    def process(self, frame: Image.Image, max_slices: int) -> Any:
        try:
            build = self._prepare(frame, max_slices)
        except Exception:  # noqa: BLE001
            logger.warning_once("MiniCPM-o BF16 frame preprocessing failed, using the checkpoint processor")
            build = None
        if build is None:
            return self.processor.process_image([frame], max_slice_nums=max_slices)
        layout, verified, prepared = build
        if verified:
            logger.info_once("[duplex-bf16-vision] used a qualified BF16 frame layout")
            return prepared
        reference = self.processor.process_image([frame], max_slice_nums=max_slices)
        try:
            matches = self._equal_input(prepared, reference)
        except Exception:  # noqa: BLE001
            matches = False
        with self._lock:
            if layout in self._verified or len(self._verified) < _MAX_VERIFIED_LAYOUTS:
                self._checked_inputs.add(layout[0])
                self._verified[layout] = self._verified.get(layout, True) and matches
        return reference
