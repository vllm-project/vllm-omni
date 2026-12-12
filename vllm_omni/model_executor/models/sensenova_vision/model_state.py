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
    def prepare_inputs(self, input_batch, req_states):
        inputs = super().prepare_inputs(input_batch, req_states)
        layouts = []
        for row, req_id in enumerate(input_batch.req_ids):
            start = int(input_batch.num_computed_tokens_np[row])
            end = start + int(input_batch.num_scheduled_tokens[row])
            ranges = []
            shape = None
            for feature in self.encoder_cache.mm_features.get(req_id, ()):
                pos = feature.mm_position
                if feature.modality != "img2img" or pos.offset >= end or pos.offset + pos.length <= start:
                    continue
                vae, _, height, width = self._edit_layouts[feature.identifier]
                if shape is None:
                    shape = (height, width)
                # Exclude both VAE markers; the separator and ViT follow them.
                left = max(start, pos.offset + 1)
                right = min(end, pos.offset + vae - 1)
                if left < right:
                    ranges.append((left - start, right - start))
            layouts.append(ScheduledViews(ranges, shape, end) if shape else None)
        inputs["img2img_layouts"] = layouts
        return inputs
