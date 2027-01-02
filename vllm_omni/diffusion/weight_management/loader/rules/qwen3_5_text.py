# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Load the Qwen3.5 language backbone from a multimodal checkpoint."""

from .types import Conversion, RuleTable

TABLE = RuleTable(
    cls="transformers.Qwen3_5TextModel",
    version=1,
    validated_with={"transformers": "5.22.0"},
    ignore_on_load=(r"^(model\.visual|mtp|lm_head)\.",),
    conversions=(Conversion("rename", r"\1", src=r"^model\.language_model\.(.*)$"),),
)
