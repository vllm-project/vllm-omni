# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from .attention_ops import varlen_attention_with_sink
from .mh_moe import Magi2MultiHeadMoE
from .mindie_fused_mhmoe import MindieFusedMHMoEAdapter, fused_mhmoe_enabled
from .normalization import MultiModalityRMSNorm
from .rope import apply_rotary_emb

__all__ = [
    "Magi2MultiHeadMoE",
    "MindieFusedMHMoEAdapter",
    "MultiModalityRMSNorm",
    "apply_rotary_emb",
    "fused_mhmoe_enabled",
    "varlen_attention_with_sink",
]
