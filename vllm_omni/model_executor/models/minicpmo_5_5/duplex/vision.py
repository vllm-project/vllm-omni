# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Worker-side patch packing and position buckets for MiniCPM-o 5.5."""

import numpy as np
import torch
from PIL import Image
from vllm.model_executor.models.idefics2_vision_model import Idefics2VisionEmbeddings

from .geometry import frame_grid


def prepare_frame(frame: Image.Image) -> dict:
    """Pack one RGB frame in row-major NaViT patch order.

    Match the checkpoint's PIL bicubic resampling. Tensor interpolation can
    differ by two RGB levels and alter MoE routing even with the same grid.
    """
    rows, cols = frame_grid(*frame.size)
    patch = 14
    image = frame.convert("RGB").resize((cols * patch, rows * patch), Image.Resampling.BICUBIC)
    pixels = torch.from_numpy(np.array(image, dtype=np.float32))
    pixels.div_(255).sub_(0.5).div_(0.5)
    pixels = pixels.reshape(rows, patch, cols, patch, 3).permute(4, 1, 0, 2, 3)
    grid = torch.tensor([[rows, cols]], dtype=torch.long)
    return {"pixel_values": [[pixels.reshape(3, patch, -1)]], "tgt_sizes": [grid]}


class DuplexVisionEmbeddings(Idefics2VisionEmbeddings):
    """Map each patch to its NaViT bucket without floating-point boundaries."""

    def get_position_ids(self, patch_attention_mask, tgt_sizes=None):
        if tgt_sizes is None:
            return super().get_position_ids(patch_attention_mask)
        mask = patch_attention_mask.flatten(1)
        h, w = tgt_sizes.to(device=mask.device, dtype=torch.long).clamp_min(1).split(1, dim=1)
        indices = torch.arange(mask.shape[1], device=mask.device)
        side = self.num_patches_per_side
        rows = (indices // w) * side // h
        cols = (indices % w) * side // w
        return torch.where(mask, rows * side + cols, 0)
