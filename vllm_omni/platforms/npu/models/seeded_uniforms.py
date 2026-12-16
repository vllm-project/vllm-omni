# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Reuse identical request-local random draws on the Qwen3-Omni Talker stream."""

from collections import OrderedDict
from collections.abc import Sequence

import torch


class SeededUniformCache:
    """Cache at most 30 MiB of immutable FP32 residual noise per Talker.

    The worker owns the generators. Each miss uses the original fifteen
    uniform_ calls and records the backend's actual next offset. Hits advance
    the request generator to that offset, including after request reordering.
    No noise is cached from the process-global or shared-generator path.
    """

    def __init__(self) -> None:
        self._frames: OrderedDict[tuple[int, int], tuple[torch.Tensor, int]] = OrderedDict()
        self._stream = None

    def draw(self, output: torch.Tensor, generators: Sequence[torch.Generator | None]) -> bool:
        rows = len(generators)
        if (
            output.device.type != "npu"
            or output.dtype != torch.float32
            or output.shape[1:] != (15, 2048)
            or not output.is_contiguous()
            or not 0 < rows <= output.shape[0]
            or any(g is None or g.device != output.device for g in generators)
            or len({id(g) for g in generators}) != rows
            or torch.npu.is_current_stream_capturing()
        ):
            return False
        stream = torch.npu.current_stream(output.device)
        if self._stream is None:
            self._stream = stream
        elif self._stream != stream:
            return False

        frames = []
        for generator in generators:
            assert generator is not None
            key = (generator.initial_seed(), generator.get_offset())
            entry = self._frames.get(key)
            if entry is None:
                frame = output.new_empty((15, 2048))
                for step in range(15):
                    frame[step : step + 1].uniform_(1e-20, 1.0 - 1e-20, generator=generator)
                self._frames[key] = (frame, generator.get_offset())
                if len(self._frames) > 256:
                    self._frames.popitem(last=False)
            else:
                frame, offset = entry
                self._frames.move_to_end(key)
                generator.set_offset(offset)
            frames.append(frame)
        torch.stack(frames, out=output[:rows])
        if rows < output.shape[0]:
            output[rows:].fill_(0.5)
        return True
