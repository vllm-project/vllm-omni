# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# SPDX-FileCopyrightText: Copyright (c) 2026 Alibaba Group Holding Limited.
"""Model-owned Triton operators for SparkStreamer-H3."""

from __future__ import annotations

from .block_sparse import block_map_to_compact_lut, block_sparse_attention_lut

__all__ = [
    "block_map_to_compact_lut",
    "block_sparse_attention_lut",
]
