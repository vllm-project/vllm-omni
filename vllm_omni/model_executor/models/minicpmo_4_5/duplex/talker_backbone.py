# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CUDA graph replay of the device-only native Talker decoder on a bound K-step attention view."""

from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import torch
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.v1.attention.backends.flash_attn import FlashAttentionBackend

from vllm_omni.worker.talker_cuda_graph import FlashAttentionKVTransaction

logger = init_logger(__name__)


@dataclass
class _BackboneBucket:
    embeddings: torch.Tensor
    metadata: dict
    transaction: FlashAttentionKVTransaction
    positions: torch.Tensor | None = None
    graph: torch.cuda.CUDAGraph | None = None
    output: torch.Tensor | None = None
    failed: bool = False


class NativeTalkerGraphs:
    def __init__(self, max_num_seqs: int = 8) -> None:
        self.max_buckets = min(max_num_seqs, 16)
        self.buckets: OrderedDict[tuple, _BackboneBucket] = OrderedDict()
        self.current: _BackboneBucket | None = None
        self.pending: torch.Tensor | None = None

    def bind(self, embeddings: torch.Tensor) -> None:
        """The worker has already bound its one-query FlashAttention metadata and persistent input buffers."""
        self.current = None
        context = get_forward_context()
        metadata = context.attn_metadata
        if not embeddings.is_cuda or not isinstance(metadata, dict) or not metadata:
            return
        caches = {}
        rows = embeddings.shape[0]
        for name, item in metadata.items():
            layer = context.no_compile_layers.get(name)
            if getattr(layer, "attn_backend", None) is not FlashAttentionBackend:
                return
            cache = getattr(layer, "kv_cache", None)
            if not isinstance(cache, torch.Tensor) or not cache.is_cuda or cache.ndim != 4:
                return
            if item.max_query_len != 1 or item.slot_mapping.numel() != rows or item.seq_lens.numel() != rows:
                return
            caches[name] = cache
        # Holding the tensors and metadata in the bucket also prevents object-ID reuse.
        key = (id(embeddings), id(metadata), tuple((id(c), c.data_ptr()) for c in caches.values()))
        bucket = self.buckets.get(key)
        if bucket is None:
            transaction = FlashAttentionKVTransaction(
                caches, {name: item.slot_mapping for name, item in metadata.items()}
            )
            bucket = self.buckets[key] = _BackboneBucket(embeddings, metadata, transaction)
            if len(self.buckets) > self.max_buckets:
                self.buckets.popitem(last=False)
        self.buckets.move_to_end(key)
        self.current = bucket

    def forward(self, model: Any, positions: torch.Tensor, embeddings: torch.Tensor) -> torch.Tensor | None:
        if embeddings is self.pending:
            self.pending = None
            self.bind(embeddings)
        bucket = self.current
        if bucket is None or bucket.failed or embeddings is not bucket.embeddings:
            return None
        if get_forward_context().attn_metadata is not bucket.metadata:
            return None
        if torch.cuda.is_current_stream_capturing():
            return None
        if bucket.graph is not None:
            if positions is not bucket.positions:
                return None
            bucket.graph.replay()
            return bucket.output

        def backbone():
            return model(input_ids=None, positions=positions, intermediate_tensors=None, inputs_embeds=embeddings)

        try:
            saved = bucket.transaction.snapshot()
        except torch.OutOfMemoryError:
            bucket.failed = True
            logger.warning("Insufficient memory for the Talker KV snapshot; using eager execution for this view")
            return None
        except ValueError:
            bucket.failed = True
            return None
        try:
            stream = torch.cuda.Stream(device=embeddings.device)
            current = torch.cuda.current_stream(embeddings.device)
            stream.wait_stream(current)
            try:
                with torch.cuda.stream(stream):
                    backbone()
            finally:
                current.wait_stream(stream)
            bucket.transaction.restore(saved)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                output = backbone()
        except (RuntimeError, ValueError):
            bucket.failed = True
            logger.warning(
                "Native Talker decoder graph capture failed; using eager execution for this view", exc_info=True
            )
            return None
        finally:
            bucket.transaction.restore(saved)
        bucket.graph, bucket.positions, bucket.output = graph, positions, output
        logger.info("Captured native Talker decoder graph for %d rows", len(positions))
        graph.replay()
        # The K-step frame loop snapshots this buffer before the next replay.
        return output
