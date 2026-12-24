# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Stage 0 consumer adapter routing Qwen3-Omni vision/audio encoding to independent encoders."""

from __future__ import annotations

import math
import weakref
from contextlib import ExitStack
from typing import Any

import torch
from torch.utils._pytree import tree_map_only
from vllm.logger import init_logger

from vllm_omni.distributed.ec_transfer.client import (
    EncoderClient,
    parse_encoder_rpc_timeout,
)
from vllm_omni.distributed.ec_transfer.prefetch import ExternalMMFeaturePrefetcher

from .encoder_inputs import (
    DEFAULT_QWEN3_ENCODER_TOKEN_BUDGET,
    QWEN3_IPC_BUFFER_BYTES,
    prepare_image_ipc,
    prepare_video_ipc,
)

logger = init_logger(__name__)

_DEFAULT_DEFER_SECONDS = 0.080
# 3584 DeepStack vision tokens * 16 KiB/token = 56 MiB, fitting inside the 64 MiB IPC slot.
_DEFAULT_PREFETCH_BATCH_TOKENS = 3584


def _parse_defer_seconds(additional_config: dict[str, Any] | None) -> float:
    raw = (additional_config or {}).get("duplex_encoder_defer_seconds", _DEFAULT_DEFER_SECONDS)
    if type(raw) not in (int, float) or not math.isfinite(raw) or raw < 0:
        raise ValueError("duplex_encoder_defer_seconds must be a finite non-negative number")
    return float(raw)


def _managed_encoder_options(vllm_config: Any, config: dict[str, Any]) -> dict[str, Any]:
    options = dict(config)
    if "max_num_batched_tokens" not in options:
        sched = getattr(vllm_config, "scheduler_config", None)
        options["max_num_batched_tokens"] = max(
            DEFAULT_QWEN3_ENCODER_TOKEN_BUDGET,
            int(getattr(sched, "max_num_batched_tokens", DEFAULT_QWEN3_ENCODER_TOKEN_BUDGET)),
        )
    if "gpu_memory_utilization" not in options:
        options["gpu_memory_utilization"] = 0.08
    return options


class Qwen3OmniEncoderClient:
    """Bridge Qwen3-Omni Thinker multimodal encoding and async prefetch to ``EncoderClient``."""

    def __init__(
        self,
        vllm_config: Any,
        *,
        encoder_config: dict[str, Any] | None,
        encoder_endpoints: tuple[str, ...],
        device: torch.device | str,
    ) -> None:
        self.device = torch.device(device)
        extra = getattr(vllm_config, "additional_config", None) or {}
        timeout_s = parse_encoder_rpc_timeout(extra)
        self.input_defer_seconds = _parse_defer_seconds(extra)
        tp_group = None
        if vllm_config.parallel_config.tensor_parallel_size > 1:
            from vllm.distributed import get_tp_group

            tp_group = get_tp_group()
        enable_prefetch = tp_group is None and bool(extra.get("duplex_encoder_prefetch", True))
        self.prefetcher: ExternalMMFeaturePrefetcher | None = None
        with ExitStack() as resources:
            self._client = EncoderClient(
                vllm_config.model_config,
                encoder_endpoints,
                module=f"{__package__}.encoder_engine",
                options={} if encoder_endpoints else _managed_encoder_options(vllm_config, encoder_config or {}),
                device=self.device,
                timeout_s=timeout_s,
                background=enable_prefetch,
                tp_group=tp_group,
                ipc_preparers={"image": prepare_image_ipc, "video": prepare_video_ipc},
                ipc_buffer_bytes=QWEN3_IPC_BUFFER_BYTES,
            )
            resources.callback(self._client.close)
            if enable_prefetch and self._client.early:
                max_batch_tokens = int(
                    extra.get("duplex_encoder_prefetch_batch_tokens", _DEFAULT_PREFETCH_BATCH_TOKENS)
                )
                self.prefetcher = ExternalMMFeaturePrefetcher(
                    lambda modality, kwargs: self.encode_mm_inputs(modality, kwargs, early=True),
                    self.device,
                    max_tokens_per_batch=max_batch_tokens,
                    thread_name_prefix="qwen3-ec-prefetch",
                )
                resources.callback(self.prefetcher.close)
            # Interrupt blocked RPCs before joining prefetch threads and freeing IPC buffers.
            resources.callback(self._client.interrupt)
            self._finalize = weakref.finalize(self, resources.pop_all().close)

    def close(self) -> None:
        self._finalize()

    def encode_mm_inputs(
        self,
        modality: str,
        mm_kwargs: dict[str, Any],
        *,
        early: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        cpu_kwargs = tree_map_only(
            torch.Tensor,
            lambda t: t.detach().cpu() if t.device.type != "cpu" else t,
            mm_kwargs,
        )
        outputs = self._client.call_stateless(modality, cpu_kwargs, early=early)
        return tuple(outputs)

    def embed_multimodal(self, **kwargs: Any) -> tuple[torch.Tensor, ...]:
        if not kwargs:
            return ()
        outputs: tuple[torch.Tensor, ...] = ()
        seen: set[str] = set()
        for key in kwargs:
            if key in ("pixel_values", "image_embeds") and "image" not in seen:
                seen.add("image")
                sub = {k: kwargs[k] for k in ("pixel_values", "image_embeds", "image_grid_thw") if k in kwargs}
                outputs += self.encode_mm_inputs("image", sub)
            elif key in ("pixel_values_videos", "video_embeds") and "video" not in seen:
                seen.add("video")
                sub = {
                    k: kwargs[k]
                    for k in ("pixel_values_videos", "video_embeds", "video_grid_thw", "second_per_grid_ts")
                    if k in kwargs
                }
                outputs += self.encode_mm_inputs("video", sub)
            elif key == "input_audio_features" and "audio" not in seen:
                seen.add("audio")
                sub = {
                    k: kwargs[k]
                    for k in ("input_audio_features", "audio_feature_lengths", "feature_attention_mask")
                    if k in kwargs
                }
                outputs += self.encode_mm_inputs("audio", sub)
        return outputs
