# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Load both Qwen3.5 backbones with or without a conditional generation head."""

from .types import Conversion, RuleTable

TABLE = RuleTable(
    cls="transformers.Qwen3_5Model",
    version=1,
    validated_with={"transformers": "5.22.0"},
    ignore_on_load=(r"^(mtp|lm_head)\.",),
    conversions=(Conversion("rename", r"\1", src=r"^model\.(.*)$"),),
)
