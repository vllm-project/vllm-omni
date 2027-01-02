# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
from dataclasses import dataclass

from vllm_omni.model_executor.models.bagel.model_state import BagelModelState


@dataclass
class ScheduledViews:
    patch_ranges: list[tuple[int, int]]
    image_shape: tuple[int, int]
    end: int


class SenseNovaVisionModelState(BagelModelState):
    def _get_img2img_layout(self, features, start: int, end: int) -> ScheduledViews | None:
        """Clip every overlapping view to the scheduled window, in row-local coordinates."""
        ranges = []
        shape = None
        last_view_offset = -1
        for feature in features:
            pos = feature.mm_position
            if feature.modality != "img2img" or pos.offset >= end or pos.offset + pos.length <= start:
                continue
            vae, _, height, width = self._edit_layouts[feature.identifier]
            # The reference decodes every point map on the last input view's grid.
            if pos.offset > last_view_offset:
                last_view_offset = pos.offset
                shape = (height, width)
            # Exclude both VAE markers; the separator and ViT follow them.
            left = max(start, pos.offset + 1)
            right = min(end, pos.offset + vae - 1)
            if left < right:
                ranges.append((left - start, right - start))
        return ScheduledViews(ranges, shape, end) if shape is not None else None
