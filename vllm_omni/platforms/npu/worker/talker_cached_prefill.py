# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Qualify cached native Talker prefill against the ordinary forward path."""

from collections.abc import Callable
from copy import copy
from dataclasses import dataclass

import torch
from vllm.logger import init_logger
from vllm_ascend.attention.attention_v1 import AscendAttentionState, AscendMetadata
from vllm_ascend.worker.v2.input_batch import AscendInputBatch

from vllm_omni.platforms.npu.attention.static_shape_backend import OmniStaticShapeAttentionBackendImpl
from vllm_omni.platforms.npu.worker.prefill_graph import (
    PREFILL_CAPTURE_FREE_BYTES,
    PrefillGraph,
    _kv_rows,
    _read_indices,
)

logger = init_logger(__name__)
_CAPACITY = 512
_MIN_CONTEXTS = 2
_MAX_CHECKS = 4


@dataclass
class _Prefill:
    embeds: torch.Tensor
    positions: torch.Tensor
    metadata: dict[str, AscendMetadata]
    context: int


def _prefill(runner, inputs: dict, batch: AscendInputBatch) -> _Prefill | None:
    size = batch.num_tokens
    if (
        batch.is_dummy
        or batch.num_reqs != 1
        or not 2 <= size <= 8
        or batch.num_tokens_after_padding != size
        or runner.vllm_config.cache_config.block_size != 128
        or runner.lora_config is not None
        or runner.use_aux_hidden_state_outputs
        or inputs.get("intermediate_tensors") is not None
        or torch.npu.is_current_stream_capturing()
    ):
        return None
    infos = inputs.get("model_intermediate_buffer")
    if (
        not isinstance(infos, (list, tuple))
        or len(infos) != 1
        or not isinstance(infos[0], dict)
        or infos[0].get("native_duplex") is not True
    ):
        return None
    lengths = batch.seq_lens_np
    if lengths is None or not len(lengths):
        return None
    context = int(lengths[0])
    if not size < context <= _CAPACITY:
        return None
    embeds, positions = inputs.get("inputs_embeds"), inputs.get("positions")
    if (
        embeds is None
        or embeds.dtype != torch.bfloat16
        or embeds.ndim != 2
        or embeds.shape[0] < size
        or positions is None
        or positions.ndim != 1
        or positions.numel() < size
    ):
        return None
    metadata = runner.model_state.attn_metadata
    if isinstance(metadata, list) and len(metadata) == 1:
        metadata = metadata[0]
    if not isinstance(metadata, dict) or not metadata:
        return None
    first = next(iter(metadata.values()))
    if first.block_tables is None or first.block_tables.shape[0] < 1 or first.block_tables.shape[1] * 128 < context:
        return None
    if not all(
        layer.attn_state
        in (
            AscendAttentionState.PrefillCacheHit,
            AscendAttentionState.ChunkedPrefill,
            AscendAttentionState.DecodeOnly,
        )
        and layer.causal
        and list(layer.actual_seq_lengths_q) == [size]
        and list(layer.seq_lens_list)[:1] == [context]
        and layer.slot_mapping.ndim == 1
        and layer.slot_mapping.numel() >= size
        and layer.block_tables is not None
        and layer.block_tables.data_ptr() == first.block_tables.data_ptr()
        and layer.attn_mask is first.attn_mask
        for layer in metadata.values()
    ):
        return None
    normalized = {}
    for name, layer in metadata.items():
        row = normalized[name] = copy(layer)
        row.slot_mapping = layer.slot_mapping[:size]
        row.block_tables = first.block_tables[:1]
        row.seq_lens = first.seq_lens[:1]
        row.seq_lens_list = [context]
        row.num_actual_tokens = size
    return _Prefill(embeds[:size], positions[:size], normalized, context)


def _cache_rows(prefill: _Prefill, layers: dict) -> list[tuple[str, torch.Tensor]]:
    rows = []
    for name in prefill.metadata:
        impl = getattr(layers.get(name), "impl", None)
        if (
            not isinstance(impl, OmniStaticShapeAttentionBackendImpl)
            or impl.use_bnsd_kv_cache
            or impl.sinks is not None
            or impl.sliding_window is not None
            or impl.kv_sharing_target_layer_name
        ):
            raise ValueError("Cached Talker prefill requires native paged attention")
        for cache in (impl.key_cache, impl.value_cache):
            if cache is None or cache.ndim != 4 or not cache.is_contiguous():
                raise ValueError("Cached Talker prefill requires contiguous KV")
            rows.append((name, cache.flatten(0, 1)))
    return rows


def _restore_kv(rows: list[tuple[str, torch.Tensor]], indices: dict[str, torch.Tensor], values) -> None:
    for (name, cache), value in zip(rows, values, strict=True):
        cache.index_copy_(0, indices[name], value)


class CachedTalkerPrefill:
    def __init__(self) -> None:
        self._graphs: dict[int, PrefillGraph] = {}
        self._contexts: dict[int, set[int]] = {}
        self._checks: dict[int, int] = {}
        self._rejected: set[int] = set()

    def run(self, runner, inputs: dict, batch: AscendInputBatch, forward: Callable[[], torch.Tensor]) -> torch.Tensor:
        prefill = _prefill(runner, inputs, batch)
        if prefill is None or batch.num_tokens in self._rejected:
            return forward()

        size = batch.num_tokens
        graph = self._graphs.get(size)
        contexts = self._contexts.setdefault(size, set())
        talker = getattr(runner.model, "talker", runner.model)
        if graph is not None and len(contexts) >= _MIN_CONTEXTS:
            try:
                graph.bind(prefill.embeds, prefill.positions, None, prefill.metadata)
            except (KeyError, RuntimeError, TypeError, ValueError):
                self._rejected.add(size)
                logger.exception("Cached Talker prefill binding failed")
                return forward()
            talker._flush_deferred_cleanup()
            graph.replay_cached(prefill.metadata)
            runner._kstep_ran_last = False
            logger.info_once("MiniCPM-o cached Talker prefill is replaying qualified graphs")
            return graph.hidden.clone()

        checks = self._checks.get(size, 0)
        if checks >= _MAX_CHECKS or (graph is None and torch.npu.mem_get_info()[0] < PREFILL_CAPTURE_FREE_BYTES):
            return forward()
        self._checks[size] = checks + 1

        layers = runner.vllm_config.compilation_config.static_forward_context
        try:
            rows = _cache_rows(prefill, layers)
            indices = _read_indices(prefill.metadata)
            groups = {(id(indices[name]), cache.shape[0]): indices[name] for name, cache in rows}
            if any(int(slots.min()) < 0 or int(slots.max()) >= count for (_, count), slots in groups.items()):
                raise ValueError("Cached Talker prefill received a padded or out-of-range slot")
            initial_kv = _kv_rows(rows, indices)
        except (AttributeError, RuntimeError, TypeError, ValueError):
            self._rejected.add(size)
            logger.exception("Cached Talker prefill could not snapshot KV")
            return forward()

        expected = forward()
        if not isinstance(expected, torch.Tensor):
            self._rejected.add(size)
            return expected
        expected_hidden = expected.clone()
        expected_kv = _kv_rows(rows, indices)
        try:
            if graph is None:
                if not hasattr(runner, "_prefill_graph_warmup_stream"):
                    runner._prefill_graph_warmup_stream = torch.npu.Stream()
                graph = PrefillGraph(
                    runner,
                    talker.tts_model,
                    prefill.embeds,
                    prefill.positions,
                    None,
                    prefill.metadata,
                    layers,
                    cached_capacity=_CAPACITY,
                )
                self._graphs[size] = graph
            else:
                graph.bind(prefill.embeds, prefill.positions, None, prefill.metadata)
        except (AttributeError, ImportError, RuntimeError, TypeError, ValueError):
            self._rejected.add(size)
            logger.exception("Cached Talker prefill qualification failed before replay")
            _restore_kv(rows, indices, expected_kv)
            return expected

        _restore_kv(rows, indices, initial_kv)
        graph.replay_cached(prefill.metadata)
        hidden_matches = torch.equal(expected_hidden, graph.hidden)
        kv_matches = all(torch.equal(a, b) for a, b in zip(expected_kv, _kv_rows(rows, indices), strict=True))
        _restore_kv(rows, indices, expected_kv)
        if hidden_matches and kv_matches:
            contexts.add(prefill.context)
        else:
            self._rejected.add(size)
            logger.warning("Cached Talker prefill failed parity at query length %d", size)
        return expected
