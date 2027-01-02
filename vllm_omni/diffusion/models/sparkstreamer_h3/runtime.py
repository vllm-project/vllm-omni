# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# SPDX-FileCopyrightText: Copyright (c) 2026 Alibaba Group Holding Limited.
# Raw KV history handling adapted from SolarWM, Copyright 2026 SolarWM Contributors (Apache-2.0).

from __future__ import annotations

from typing import TYPE_CHECKING

from .av_cache import SparkARServingKVCache as _AVCache

if TYPE_CHECKING:
    from .config import SparkStreamerConfig

HISTORY_CHUNKS = 5


def apply_runtime_config(cfg: SparkStreamerConfig) -> None:
    global HISTORY_CHUNKS
    HISTORY_CHUNKS = max(1, int(cfg.history_chunks))


def kv_window_bytes(
    layers: int,
    rows_per_chunk: int,
    heads: int = 40,
    head_dim: int = 128,
    dtype_bytes: int = 2,
    chunks: int | None = None,
) -> int:
    window = HISTORY_CHUNKS if chunks is None else chunks
    return layers * window * 2 * rows_per_chunk * heads * head_dim * dtype_bytes


class SparkARServingKVCache(_AVCache):
    def __init__(self, num_layers: int, *, history_chunks: int | None = None):
        super().__init__(num_layers, history_chunks=HISTORY_CHUNKS if history_chunks is None else history_chunks)


__all__ = [
    "HISTORY_CHUNKS",
    "SparkARServingKVCache",
    "apply_runtime_config",
    "kv_window_bytes",
]
