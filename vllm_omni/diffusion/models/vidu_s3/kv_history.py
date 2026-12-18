# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from collections.abc import Iterable

import torch

from vllm_omni.experimental.ar_diffusion.kv_cache.segmented import ARDiffusionSegmentedKVState

HEAD_AUDIO, BODY_AUDIO, BODY_FRAMES = 8, 25, 3
CACHE_FRAME_LIMITS = {"avatar": (4, 19), "editing": (1, 7)}


class ViduS3PagedHistory:
    """Borrow each layer's retained chunks and publish one new chunk into the runner's KV pages."""

    def __init__(self, cache: ARDiffusionSegmentedKVState, video_tokens: int, audio_tokens: int = 0):
        self.cache = cache
        self.num_tokens = video_tokens + audio_tokens
        cache.prepare_layer_views(self.num_tokens, 0)
        lengths = [handle.num_tokens for handle in cache.handles]
        self.layers = []
        for keys, values in cache.retained_layer_views():
            chunks = []
            if lengths:
                for i, (key, value) in enumerate(zip(keys.split(lengths), values.split(lengths), strict=True)):
                    if audio_tokens:
                        audio = HEAD_AUDIO if i == 0 else BODY_AUDIO
                        chunks.append((key[:-audio], value[:-audio], key[-audio:], value[-audio:]))
                    else:
                        chunks.append((key, value))
            self.layers.append(tuple(chunks))

    def append(self, layers: Iterable[tuple[torch.Tensor, ...]], *, sink_chunks: int, window_chunks: int) -> None:
        (chunk,) = self.cache.begin_commit((self.num_tokens,))
        try:
            for i, (key, value, *audio) in enumerate(layers):
                if audio:
                    key = torch.cat((key, audio[0]))
                    value = torch.cat((value, audio[1]))
                self.cache.assemble(i, key[:0], value[:0], key, value)
                self.cache.stage(i)
            keep = (*self.cache.handles, chunk)
            if len(keep) > sink_chunks + window_chunks:
                keep = keep[:sink_chunks] + keep[-window_chunks:]
            self.cache.commit(retain=keep)
        except BaseException:
            self.cache.rollback()
            raise
