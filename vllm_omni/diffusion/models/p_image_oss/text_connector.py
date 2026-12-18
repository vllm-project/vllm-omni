# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""P-Image-OSS text connector: five Qwen3-VL hidden states -> DiT text conditioning.

Native port of Diffusers ``PImageOSSTextConnector`` (Diffusers 40992e40). The
parameter names match the ``text_connector/`` checkpoint, so the default weight
loader fills them without a name map.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn

# The released checkpoint stores every connector tensor in float32, and the
# reference runs the connector in float32. Pipelines are built under the
# serving dtype (bf16), so every parameter pins its dtype explicitly.
_FP32 = torch.float32


class PImageOSSTextConnector(nn.Module):
    """Concatenate, standardize, project and destandardize the encoder's hidden states.

    Args:
        hidden_state_indices: Which text-encoder hidden states are read, in the
            numbering of HF ``output_hidden_states`` (``0`` is the embedding
            output, ``i`` the output of decoder layer ``i``, the last one the
            final normed state). The encoder captures exactly these.
        text_hidden_size: Hidden size of the text encoder.
        out_channels: Width of the conditioning the DiT reads (``text_dim``).
    """

    def __init__(
        self,
        hidden_state_indices: Sequence[int] = (13, 19, 25, 31, 36),
        text_hidden_size: int = 2560,
        out_channels: int = 5120,
    ) -> None:
        super().__init__()
        self.hidden_state_indices = tuple(hidden_state_indices)
        in_channels = len(self.hidden_state_indices) * text_hidden_size

        self.input_mean = nn.Parameter(torch.zeros(in_channels, dtype=_FP32), requires_grad=False)
        self.input_std = nn.Parameter(torch.ones(in_channels, dtype=_FP32), requires_grad=False)
        self.proj = nn.Linear(in_channels, out_channels, bias=False, dtype=_FP32)
        self.proj.weight.requires_grad_(False)
        self.output_mean = nn.Parameter(torch.zeros(out_channels, dtype=_FP32), requires_grad=False)
        self.output_std = nn.Parameter(torch.ones(out_channels, dtype=_FP32), requires_grad=False)
        self.sink_embedding = nn.Parameter(torch.zeros(out_channels, dtype=_FP32), requires_grad=False)

    def forward(self, hidden_states: Sequence[torch.Tensor]) -> torch.Tensor:
        """Map the captured hidden states of one prompt to its conditioning.

        Args:
            hidden_states: One ``[num_tokens, text_hidden_size]`` tensor per entry
                of ``hidden_state_indices``, in that order.

        Returns:
            ``[num_tokens, out_channels]`` float32 conditioning. Row 0 is the
            attention-sink token and is replaced by ``sink_embedding``.
        """
        if len(hidden_states) != len(self.hidden_state_indices):
            raise ValueError(
                f"expected {len(self.hidden_state_indices)} hidden states "
                f"(layers {self.hidden_state_indices}), got {len(hidden_states)}"
            )
        x = torch.cat(list(hidden_states), dim=-1).to(_FP32)
        x = (x - self.input_mean) / self.input_std
        x = self.proj(x) * self.output_std + self.output_mean
        return torch.cat([self.sink_embedding[None], x[1:]], dim=0)
