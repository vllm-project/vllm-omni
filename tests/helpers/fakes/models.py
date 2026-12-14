# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Reusable lightweight torch model placeholders for tests."""

import torch


class EmbeddingModel(torch.nn.Module):
    """Convert token ids to float embeddings with a test-controlled shape."""

    def __init__(self, *, preserve_shape: bool = False) -> None:
        super().__init__()
        self.marker = torch.nn.Parameter(torch.zeros(()))
        self.preserve_shape = preserve_shape

    def embed_tokens(self, input_ids: torch.Tensor) -> torch.Tensor:
        values = input_ids.to(torch.float32)
        if self.preserve_shape:
            return values.reshape(*values.shape, 1)
        return values.reshape(-1, 1)


def make_embedding_model(*, preserve_shape: bool = False) -> EmbeddingModel:
    """Create a minimal embedding model fake."""
    return EmbeddingModel(preserve_shape=preserve_shape)
