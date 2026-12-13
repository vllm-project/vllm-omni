# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Fuse Qwen's per-row, per-step FP32 CUDA uniform draws without changing RNG.

For a 2048-element draw, ATen's CUDA DistributionTemplates uses one Philox
subsequence per element and consumes four counter positions per call. Recreate
that mapping for all rows and residual steps in one launch. The owning worker
alone accesses these request-local generators; their offsets advance exactly
as in the original nested uniform_ calls. Other shapes and shared generators
retain the native implementation.
"""

from collections.abc import Sequence

import numpy as np
import torch
from vllm.triton_utils import tl, triton

from vllm_omni.utils.device_copy import DeviceStager


@triton.jit(do_not_specialize=("active_rows",), do_not_specialize_on_alignment=("active_rows",))
def _seeded_uniform_kernel(output, metadata, active_rows, steps: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0)
    step = tl.program_id(1)
    x = tl.program_id(2) * block + tl.arange(0, block)
    if row < active_rows:
        seed = tl.load(metadata + row * 2).to(tl.uint64)
        offset = tl.load(metadata + row * 2 + 1).to(tl.uint64) + step * 4
        counter = offset // 4
        zeros = tl.full((block,), 0, tl.uint32)
        bits, _, _, _ = tl.philox(
            seed,
            counter.to(tl.uint32) + zeros,
            (counter >> 32).to(tl.uint32) + zeros,
            x.to(tl.uint32),
            zeros,
        )
        # curand_uniform4 uses (0, 1], then ATen maps the upper bound to from.
        uniform = tl.fma(bits.to(tl.float32), 2.3283064365386963e-10, 1.1641532182693481e-10)
        value = tl.fma(uniform, 1.0, 1e-20)
        value = tl.where(value == 1.0, 1e-20, value)
    else:
        value = tl.full((block,), 0.5, tl.float32)
    tl.store(output + (row * steps + step) * 2048 + x, value)


class SeededMTPUniforms:
    """Worker-owned metadata staging for the opt-in 2048-vocabulary path."""

    def __init__(self) -> None:
        self._metadata = DeviceStager(dtype=torch.int64, capacity=256)

    def draw(self, output: torch.Tensor, generators: Sequence[torch.Generator | None]) -> bool:
        rows = len(generators)
        if (
            not output.is_cuda
            or torch.version.hip is not None
            or output.dtype != torch.float32
            or output.ndim != 3
            or output.shape[2] != 2048
            or not output.is_contiguous()
            or not 0 < rows <= output.shape[0]
            or any(g is None or g.device != output.device for g in generators)
            or len({id(g) for g in generators}) != rows
        ):
            return False
        # ATen's grid must fit all eight 256-thread blocks, with no grid stride.
        properties = torch.cuda.get_device_properties(output.device)
        if properties.multi_processor_count * (properties.max_threads_per_multi_processor // 256) < 8:
            return False
        resolved = [g for g in generators if g is not None]
        records = [(g.initial_seed(), g.get_offset()) for g in resolved]
        if any(offset % 4 or offset > (1 << 64) - 1 - output.shape[1] * 4 for _, offset in records):
            return False
        metadata = self._metadata(np.asarray(records, dtype=np.uint64).view(np.int64), output.device)
        _seeded_uniform_kernel[(output.shape[0], output.shape[1], 8)](output, metadata, rows, output.shape[1], 256)
        for generator, (_, offset) in zip(resolved, records, strict=True):
            generator.set_offset(offset + output.shape[1] * 4)
        return True
