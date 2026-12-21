# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Bucketed NPUGraph runner with a shared memory pool for Qwen3-VL text encoding."""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist
import torch.nn as nn
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm_omni.diffusion.models.minimax_h3.encoder import MiniMaxH3Qwen3VLEncoder

logger = init_logger(__name__)

DEFAULT_TE_GRAPH_BUCKETS: tuple[int, ...] = (32, 64, 96, 128, 192, 256, 384, 512)


def is_npu_graph_supported() -> bool:
    npu = getattr(torch, "npu", None)
    return npu is not None and all(
        hasattr(npu, attr) for attr in ("NPUGraph", "graph", "Stream", "stream", "current_stream", "synchronize")
    )


def _is_npu_device(device: torch.device) -> bool:
    return device.type == "npu"


def _text_only_positions(seq_len: int, device: torch.device) -> torch.Tensor:
    return torch.arange(seq_len, device=device, dtype=torch.long).view(1, 1, seq_len).expand(3, 1, -1).contiguous()


def _weight_signature(module: nn.Module) -> tuple[tuple[int, torch.dtype, torch.device], ...]:
    candidates: list[nn.Parameter] = []
    embed = getattr(module, "embed_tokens", None)
    embed_weight = getattr(embed, "weight", None)
    if isinstance(embed_weight, nn.Parameter):
        candidates.append(embed_weight)
    layers = getattr(module, "layers", None)
    if layers:
        for layer in (layers[0], layers[-1]):
            param = next(layer.parameters(), None)
            if param is not None:
                candidates.append(param)
    if not candidates:
        param = next(module.parameters(), None)
        if param is not None:
            candidates.append(param)
    return tuple((param.data_ptr(), param.dtype, param.device) for param in candidates)


def _normalize_buckets(buckets: Sequence[int]) -> tuple[int, ...]:
    if not buckets:
        raise ValueError("buckets must be a non-empty sequence of positive integers")
    normalized: list[int] = []
    for value in buckets:
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"bucket length must be a positive integer, got {value!r}")
        normalized.append(value)
    return tuple(sorted(set(normalized)))


@dataclass
class _CapturedBucket:
    graph: Any
    static_ids: torch.Tensor
    static_positions: torch.Tensor
    static_output: torch.Tensor


class BucketedNPUTextEncoderGraph:
    """Bucketed ``NPUGraph`` runner with a shared memory pool for Qwen3-VL text encoding."""

    def __init__(
        self,
        encoder: MiniMaxH3Qwen3VLEncoder,
        *,
        buckets: Sequence[int] = DEFAULT_TE_GRAPH_BUCKETS,
        warmup_iters: int = 2,
        group_sync: Callable[[torch.Tensor], torch.Tensor | None] | None = None,
    ) -> None:
        self.encoder = encoder
        self.buckets: tuple[int, ...] = _normalize_buckets(buckets)
        self.max_bucket: int = self.buckets[-1]
        self.warmup_iters: int = max(1, int(warmup_iters))
        self._group_sync = group_sync
        self._graph_pool: Any = None
        self._graphs: dict[int, _CapturedBucket] = {}
        self._inv_freq: torch.Tensor | None = None
        self._weight_sig: tuple[tuple[int, torch.dtype, torch.device], ...] | None = None

    @property
    def captured_buckets(self) -> tuple[int, ...]:
        return tuple(sorted(self._graphs))

    @property
    def graph_pool(self) -> Any:
        return self._graph_pool

    def select_bucket(self, seq_len: int) -> int | None:
        if seq_len <= 0:
            return None
        for bucket in self.buckets:
            if seq_len <= bucket:
                return bucket
        return None

    def reset(self) -> None:
        self._graphs.clear()
        self._graph_pool = None
        self._inv_freq = None
        self._weight_sig = None

    def _sync_weights(self) -> bool:
        text_model = getattr(self.encoder, "text_model", None)
        if text_model is None:
            return False
        signature = _weight_signature(text_model)
        if not signature or any(not _is_npu_device(dev) for _, _, dev in signature):
            return False
        if self._weight_sig is not None and signature != self._weight_sig:
            logger.info("MiniMax H3 text encoder weights changed; resetting captured NPUGraph buckets")
            self.reset()
        self._weight_sig = signature
        return True

    def _sync_flags(self, flags: torch.Tensor) -> bool:
        if self._group_sync is not None:
            reduced = self._group_sync(flags)
            if reduced is not None and reduced is not flags:
                flags.copy_(reduced)
            return True
        cpu_group = getattr(getattr(self.encoder, "encoder_group", None), "cpu_group", None)
        if cpu_group is None or not (dist.is_available() and dist.is_initialized()):
            return False
        dist.all_reduce(flags, op=dist.ReduceOp.MIN, group=cpu_group)
        return True

    def _coordinate_bucket(self, local_eligible: bool, bucket: int | None) -> tuple[bool, bool]:
        local_has_bucket = local_eligible and bucket is not None and bucket in self._graphs
        group = getattr(self.encoder, "encoder_group", None)
        tp_size = max(int(getattr(self.encoder, "tp_size", 1)), int(getattr(group, "world_size", 1)))
        if tp_size <= 1 and self._group_sync is None:
            return local_eligible, local_has_bucket
        bucket_id = int(bucket) if (local_eligible and bucket is not None) else 0
        flags = torch.tensor(
            [int(local_eligible), int(local_has_bucket), bucket_id, -bucket_id],
            dtype=torch.int32,
        )
        if not self._sync_flags(flags):
            return False, False
        all_eligible = bool(flags[0].item())
        all_cached = bool(flags[1].item())
        same_bucket = int(flags[2].item()) > 0 and int(flags[2].item()) == -int(flags[3].item())
        return (all_eligible and same_bucket), (all_eligible and same_bucket and all_cached)

    def can_run(
        self,
        input_ids: torch.Tensor,
        *,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        video_grid_thw: torch.Tensor | None = None,
    ) -> bool:
        if not self.encoder.is_loaded or torch.is_grad_enabled():
            return False
        if (
            pixel_values is not None
            or image_grid_thw is not None
            or pixel_values_videos is not None
            or video_grid_thw is not None
        ):
            return False
        if input_ids.ndim != 1 or self.select_bucket(int(input_ids.shape[0])) is None:
            return False
        if not _is_npu_device(self.encoder.device_target):
            return False
        if getattr(self.encoder, "_omni_layerwise_enabled", False):
            return False
        if getattr(self.encoder.text_model, "block_offloader", None) is not None:
            return False
        if os.environ.get("TASK_QUEUE_ENABLE") == "2" or os.environ.get("ASCEND_LAUNCH_BLOCKING") == "1":
            return False
        if not is_npu_graph_supported():
            return False
        npu = getattr(torch, "npu", None)
        checker = getattr(npu, "is_current_stream_capturing", None)
        if callable(checker) and checker():
            return False
        return self._sync_weights()

    def _ensure_pool_and_inv_freq(self, device: torch.device) -> tuple[Any, torch.Tensor | None]:
        npu = getattr(torch, "npu", None)
        assert npu is not None
        if self._graph_pool is None and hasattr(npu, "graph_pool_handle"):
            self._graph_pool = npu.graph_pool_handle()
        if self._inv_freq is None:
            rotary = getattr(self.encoder.text_model, "rotary_emb", None)
            get_inv_freq = getattr(rotary, "_get_inv_freq", None)
            if callable(get_inv_freq):
                self._inv_freq = get_inv_freq(device).contiguous()
        return self._graph_pool, self._inv_freq

    def _run_body(
        self,
        static_ids: torch.Tensor,
        static_positions: torch.Tensor,
        inv_freq: torch.Tensor | None,
    ) -> torch.Tensor:
        text_model = self.encoder.text_model
        inputs_embeds = text_model.embed_tokens(static_ids)
        if inv_freq is None:
            hidden = text_model(inputs_embeds, static_positions)[0]
        else:
            hidden = text_model(inputs_embeds, static_positions, rotary_inv_freq=inv_freq)[0]
        return hidden.to(torch.bfloat16)

    def _capture_bucket(self, bucket: int) -> _CapturedBucket:
        npu = getattr(torch, "npu", None)
        assert npu is not None
        device = self.encoder.device_target
        pool, inv_freq = self._ensure_pool_and_inv_freq(device)

        static_ids = torch.zeros((1, bucket), dtype=torch.long, device=device)
        static_positions = _text_only_positions(bucket, device)

        capture_stream = npu.Stream(device=device)
        current_stream = npu.current_stream(device)
        capture_stream.wait_stream(current_stream)
        with torch.inference_mode(), npu.stream(capture_stream):
            for _ in range(self.warmup_iters):
                _ = self._run_body(static_ids, static_positions, inv_freq)
        current_stream.wait_stream(capture_stream)
        npu.synchronize(device)

        graph = npu.NPUGraph()
        graph_ctx = npu.graph(graph, pool=pool) if pool is not None else npu.graph(graph)
        with torch.inference_mode(), graph_ctx:
            static_output = self._run_body(static_ids, static_positions, inv_freq)
        graph.replay()
        npu.synchronize(device)

        entry = _CapturedBucket(
            graph=graph,
            static_ids=static_ids,
            static_positions=static_positions,
            static_output=static_output,
        )
        self._graphs[bucket] = entry
        logger.info(
            "MiniMax H3 text encoder captured NPUGraph bucket=%d (%d/%d captured)",
            bucket,
            len(self._graphs),
            len(self.buckets),
        )
        return entry

    def warmup(self, buckets: Sequence[int] | None = None) -> tuple[int, ...]:
        targets = _normalize_buckets(buckets) if buckets is not None else self.buckets
        with torch.inference_mode():
            captured: list[int] = []
            for bucket in sorted(targets, reverse=True):
                probe = torch.zeros((bucket,), dtype=torch.long)
                local_eligible = self.can_run(probe)
                all_eligible, all_cached = self._coordinate_bucket(local_eligible, bucket if local_eligible else None)
                if not all_eligible:
                    return tuple(captured)
                if not all_cached:
                    self._graphs.pop(bucket, None)
                    self._capture_bucket(bucket)
                captured.append(bucket)
            return tuple(captured)

    def encode(
        self,
        input_ids: torch.Tensor,
        *,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        video_grid_thw: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        local_eligible = self.can_run(
            input_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw,
        )
        bucket = self.select_bucket(int(input_ids.shape[0])) if local_eligible else None
        all_eligible, all_cached = self._coordinate_bucket(local_eligible, bucket)
        if not all_eligible:
            return None

        assert bucket is not None
        if not all_cached:
            self._graphs.pop(bucket, None)
            entry = self._capture_bucket(bucket)
        else:
            entry = self._graphs[bucket]

        seq_len = int(input_ids.shape[0])
        ids_1d = input_ids.to(dtype=torch.long) if input_ids.dtype != torch.long else input_ids
        entry.static_ids[0, :seq_len].copy_(ids_1d, non_blocking=(ids_1d.device == entry.static_ids.device))
        if seq_len < bucket:
            entry.static_ids[0, seq_len:].zero_()
        entry.graph.replay()
        return entry.static_output[:seq_len].clone()


__all__ = [
    "BucketedNPUTextEncoderGraph",
    "DEFAULT_TE_GRAPH_BUCKETS",
    "is_npu_graph_supported",
]
