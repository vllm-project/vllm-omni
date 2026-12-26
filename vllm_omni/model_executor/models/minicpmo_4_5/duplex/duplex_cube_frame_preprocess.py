# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Guarded Stage 0 route for exact fused Ascend camera preprocessing."""

from dataclasses import dataclass
from time import perf_counter
from typing import Any

import numpy as np
import torch
from PIL import Image
from vllm.logger import init_logger

logger = init_logger(__name__)
GEOMETRIES = {
    (640, 360): (602, 336),
    (1280, 720): (602, 336),
    (1364, 720): (616, 322),
    (1920, 1080): (602, 336),
    (2522, 1080): (686, 294),
}
EDGE = 14


@dataclass(frozen=True, slots=True)
class PreparedCubeFrame:
    pixels: torch.Tensor
    source: tuple[int, int]


class CubeFramePreprocessor:
    """Queue pinned RGB on the CPU pool and materialize BF16 on the vision stream."""

    def __init__(self, processor: Any) -> None:
        self.processor = processor
        self._disabled = set()
        self._qualified = set()
        self._kernels = {}

    def warmup(self, device: str) -> None:
        if torch.device(device).type != "npu":
            return
        try:
            from vllm_omni.platforms.npu.models.minicpmo_cube_bicubic import warmup_cube_bicubic

            started = perf_counter()
            warmup_cube_bicubic(device)
        except Exception:  # noqa: BLE001
            self._disabled.update(GEOMETRIES)
            logger.warning("MiniCPM-o could not warm the duplex bicubic rounding kernel; using CPU", exc_info=True)
        else:
            logger.info("MiniCPM-o warmed the duplex bicubic rounding kernel in %.3fs", perf_counter() - started)

    def _eligible(self, frame: Image.Image, max_slices: int) -> bool:
        shape = frame.size
        target = GEOMETRIES.get(shape)
        if target is None or shape in self._disabled or max_slices != 1 or frame.mode != "RGB":
            return False
        image_processor = self.processor.image_processor
        return (
            image_processor.slice_mode
            and image_processor.patch_size == EDGE
            and tuple(
                image_processor.find_best_resize(shape, image_processor.scale_resolution, EDGE, allow_upscale=True)
            )
            == target
        )

    def stage(self, frame: Image.Image, max_slices: int) -> PreparedCubeFrame | None:
        if not self._eligible(frame, max_slices):
            return None
        shape = frame.size
        try:
            pixels = torch.empty((shape[1], shape[0], 3), dtype=torch.uint8, pin_memory=True)
            np.copyto(pixels.numpy(), np.asarray(frame))
        except RuntimeError:
            return None
        return PreparedCubeFrame(pixels, shape)

    def materialize(self, item: Any, device: torch.device, dtype: torch.dtype) -> Any:
        if not isinstance(item, PreparedCubeFrame):
            return item

        def baseline():
            image = Image.fromarray(item.pixels.numpy())
            if device.type != "npu" or dtype != torch.bfloat16:
                return self.processor.processor.process_image([image], max_slice_nums=1)
            return self.processor.process(image, 1)

        shape = item.source
        target = GEOMETRIES.get(shape)
        if target is None or shape in self._disabled or device.type != "npu" or dtype != torch.bfloat16:
            return baseline()
        try:
            kernel_key = (device, shape)
            kernel = self._kernels.get(kernel_key)
            if kernel is None:
                from vllm_omni.platforms.npu.models.minicpmo_cube_bicubic import DuplexNpuCubeBicubic

                kernel = DuplexNpuCubeBicubic(shape, target, EDGE, self.processor._lookup, device)
                self._kernels[kernel_key] = kernel
            pixels = item.pixels.unsqueeze(0).to(device, non_blocking=True)
            (patch,) = kernel(pixels)
            output = {
                "pixel_values": [[patch]],
                "image_sizes": [[torch.tensor(shape)]],
                "tgt_sizes": [torch.tensor([(target[1] // EDGE, target[0] // EDGE)])],
            }
            if shape not in self._qualified:
                reference = baseline()
                actual = {**output, "pixel_values": [[patch.cpu()]]}
                if not self.processor._equal_input(actual, reference):
                    self._disabled.add(shape)
                    logger.warning("MiniCPM-o fused cube frame input differs from its CPU reference")
                    return reference
                self._qualified.add(shape)
                logger.info("[duplex-cube-frame] qualified exact BF16 input for geometry %s", shape)
            return output
        except Exception:  # noqa: BLE001
            self._disabled.add(shape)
            logger.warning("MiniCPM-o fused cube frame preparation failed; using CPU", exc_info=True)
            return baseline()
