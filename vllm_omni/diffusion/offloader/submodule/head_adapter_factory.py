# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Select model adapters and share receive buffers across sequential blocks."""

import torch


def supports_block_group(blocks):
    names = {type(block).__name__ for block in blocks}
    return "MiniMaxH3DiTBlock" in names and names <= {"MiniMaxH3DiTBlock", "MiniMaxH3TokenRefinerBlock"}


class HeadAdapterFactory:
    def __init__(self, group, buckets=2, *, tensor_transforms=None):
        self.tensor_transforms = tensor_transforms
        self.group, self.buckets = group, buckets
        self.stream = torch.npu.Stream()
        self.workspaces = {}

    def __call__(self, block):
        if type(block).__name__ == "MiniMaxH3TokenRefinerBlock":
            return []
        if type(block).__name__ != "MiniMaxH3DiTBlock":
            raise ValueError(f"No verified head adapter for {type(block).__name__}")
        from .models.minimax_h3.h3_bucket_adapter import H3BucketAdapter

        return [
            H3BucketAdapter(
                block.attn,
                self.group,
                self.buckets,
                stream=self.stream,
                workspaces=self.workspaces,
                tensor_transforms=self.tensor_transforms,
            )
        ]
