# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""UMT5 encoder rules validated against the tiny checked-in configuration."""

import torch

from .types import KeepFp32, RuleTable

TABLE = RuleTable(
    cls="transformers.UMT5EncoderModel",
    version=1,
    validated_with={"transformers": "5.22.0"},
    tied=(("encoder.embed_tokens.weight", "shared.weight"),),
    keep_fp32=(KeepFp32("*.wo.weight", "checkpoint", (torch.float16,)),),
)
