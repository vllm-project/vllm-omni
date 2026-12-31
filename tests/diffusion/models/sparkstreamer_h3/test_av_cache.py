# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# SPDX-FileCopyrightText: Copyright (c) 2026 Alibaba Group Holding Limited.
"""CPU tests for SparkStreamer-H3 AV caching."""

from __future__ import annotations

import pytest
import torch

from vllm_omni.diffusion.models.sparkstreamer_h3.av_cache import SparkARServingKVCache

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def test_audio_kv_stream_commits_with_the_video_and_keeps_five_chunks():
    cache = SparkARServingKVCache(2)
    for chunk in range(7):
        for layer in range(2):
            cache.stage(layer, chunk, torch.zeros(1, 4, 1, 2), torch.zeros(1, 4, 1, 2))
            cache.stage_audio(
                layer, chunk, torch.full((1, 2 + chunk, 1, 2), float(chunk)), torch.zeros(1, 2 + chunk, 1, 2)
            )
        cache.commit_chunk(chunk)
    history = cache.audio_history(0, 7)
    assert [entry[0] for entry in history] == [2, 3, 4, 5, 6]
    assert [entry[1].shape[1] for entry in history] == [4, 5, 6, 7, 8]
    cache.stage(0, 7, torch.zeros(1, 4, 1, 2), torch.zeros(1, 4, 1, 2))
    cache.stage(1, 7, torch.zeros(1, 4, 1, 2), torch.zeros(1, 4, 1, 2))
    cache.stage_audio(0, 7, torch.zeros(1, 2, 1, 2), torch.zeros(1, 2, 1, 2))
    with pytest.raises(RuntimeError, match="audio KV commit"):
        cache.commit_chunk(7)
    cache.abort()
    assert not cache.pending
    assert not cache.audio_pending

    assert cache.chunk_index == 7
    assert [entry[0] for entry in cache.history(0, 7)] == [2, 3, 4, 5, 6]


def test_video_only_window_owns_staged_values_and_resets():
    cache = SparkARServingKVCache(1, history_chunks=1)
    for chunk in range(2):
        key = torch.full((1, 2, 1, 2), float(chunk))
        cache.stage(0, chunk, key, -key)
        key.zero_()
        assert len(cache.history(0, chunk)) == chunk
        cache.commit_chunk(chunk)
    ((index, k, v),) = cache.history(0, 2)
    assert index == 1
    assert torch.all(k == 1) and torch.all(v == -1)
    assert cache.audio_history(0, 2) == []
    with pytest.raises(ValueError, match="first video chunk"):
        cache.stage_audio(0, 2, k, v)
    cache.clear()
    assert cache.history(0, 0) == []


def test_missing_audio_does_not_publish_video_and_can_be_retried():
    cache = SparkARServingKVCache(1)
    x = torch.ones(1, 2, 1, 2)
    cache.stage(0, 0, x, x)
    cache.stage_audio(0, 0, x, x)
    cache.commit_chunk(0)
    cache.stage(0, 1, x, x)
    with pytest.raises(RuntimeError, match="audio KV commit"):
        cache.commit_chunk(1)
    assert len(cache.history(0, 1)) == len(cache.audio_history(0, 1)) == 1
    cache.stage_audio(0, 1, x, x)
    cache.commit_chunk(1)
    assert len(cache.history(0, 2)) == len(cache.audio_history(0, 2)) == 2


def test_invalid_staging_and_partial_commit_do_not_advance():
    cache = SparkARServingKVCache(2)
    x = torch.ones(1, 2, 1, 2)
    with pytest.raises(ValueError):
        cache.stage(0, 1, x, x)
    with pytest.raises(ValueError):
        cache.stage(2, 0, x, x)
    with pytest.raises(ValueError):
        cache.stage_audio(0, 0, x, x.double())
    cache.stage(0, 0, x, x)
    with pytest.raises(ValueError):
        cache.stage(0, 0, x, x)
    with pytest.raises(RuntimeError):
        cache.commit_chunk(0)
    assert cache.history(0, 0) == []
