# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Continuous speech embeddings for SherryOmni 1.0."""

import torch
import torch.nn.functional as F
from torch import nn

from .encoder import SherryEncoder
from .weights import PROJECTIONS


class SherryProjection(nn.Module):
    """Retain the trained FP32 residual and BF16 addition order without hooks."""

    def __init__(self, base: nn.Linear):
        super().__init__()
        self.base = base
        self.a = nn.Linear(base.in_features, 8, bias=False, dtype=torch.float32)
        self.b = nn.Linear(8, base.out_features, bias=False, dtype=torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        return out + (2 * self.b(self.a(x.float()))).to(out)


class SherryProjector(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.ModuleList(
            [
                nn.RMSNorm(2560, eps=1e-6, dtype=torch.float32),
                nn.Linear(2560, 3072, bias=False, dtype=torch.float32),
                nn.RMSNorm(1536, eps=1e-6, dtype=torch.float32),
                nn.Linear(1536, 2048, bias=False, dtype=torch.float32),
                nn.RMSNorm(2048, eps=1e-6, dtype=torch.float32),
            ]
        )

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        if frames.ndim != 2 or frames.shape[1] != 1280 or not frames.shape[0]:
            raise ValueError("Expected one nonempty sequence of 1280-wide encoder states")
        # Pair within an utterance, never across adjacent requests in a batch.
        paired = F.pad(frames.float(), (0, 0, 0, frames.shape[0] % 2)).reshape(-1, 2560)
        norm, up, mid, down, out = self.project
        gate, value = up(norm(paired)).chunk(2, dim=-1)
        return out(down(mid(F.silu(gate) * value))) * 0.0115


class SherryAcousticTower(nn.Module):
    """FastConformer only: the output goes directly into Qwen4 prefill."""

    def __init__(self, encoder_config):
        super().__init__()
        config = encoder_config if isinstance(encoder_config, dict) else encoder_config.to_dict()
        required = {
            "subsampling_factor": 8,
            "hidden_size": 1280,
            "num_hidden_layers": 48,
            "num_attention_heads": 8,
            "subsampling_conv_stride": 2,
            "subsampling_conv_kernel_size": 3,
            "hidden_act": "silu",
        }
        if any(config.get(k) != v for k, v in required.items()):
            raise ValueError("Incompatible SherryOmni 1.0 encoder configuration")
        self.encoder = SherryEncoder(**config).bfloat16()
        for layer in self.encoder.layers:
            for name in PROJECTIONS:
                setattr(layer.self_attn, name, SherryProjection(getattr(layer.self_attn, name)))
        self.projector = SherryProjector()

    def forward(
        self, input_features: torch.Tensor | list[torch.Tensor], attention_mask: torch.Tensor | list[torch.Tensor]
    ) -> list[torch.Tensor]:
        # vLLM stacks equal shapes but keeps independently processed clips
        # of different durations as lists. Pad only the time dimension.
        if isinstance(input_features, list):
            input_features = nn.utils.rnn.pad_sequence(input_features, batch_first=True)
        if isinstance(attention_mask, list):
            attention_mask = nn.utils.rnn.pad_sequence(attention_mask, batch_first=True)
        output, masks = self.encoder(input_features.bfloat16(), attention_mask)
        return [self.projector(frames[mask.bool()]).bfloat16() for frames, mask in zip(output, masks, strict=True)]
