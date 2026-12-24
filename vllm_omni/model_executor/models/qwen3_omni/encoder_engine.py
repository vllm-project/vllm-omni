# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Standalone Qwen3-Omni multimodal encoder using the vLLM V1 encoder-only engine."""

from __future__ import annotations

import argparse
from typing import Any

import torch
from torch.utils._pytree import tree_map_only
from vllm.config import ECTransferConfig
from vllm.logger import init_logger
from vllm.model_executor.models.registry import ModelRegistry
from vllm.v1.engine.core import EngineCore
from vllm.v1.executor.uniproc_executor import UniProcExecutor
from vllm.v1.request import Request

from vllm_omni.distributed.ec_transfer.server import (
    EncoderProducerMixin,
    EncoderWork,
    add_encoder_server_args,
    build_encoder_engine_args,
    serve_encoder_engine,
)
from vllm_omni.engine.arg_utils import OmniEngineArgs

from .encoder_inputs import (
    DEFAULT_QWEN3_ENCODER_TOKEN_BUDGET,
    estimate_qwen3_encoder_rows,
    unpack_ipc_payload,
)
from .qwen3_omni_moe_thinker import Qwen3OmniMoeThinkerForConditionalGeneration

logger = init_logger(__name__)

# Host-side layout metadata stays on CPU to avoid D2H synchronization in prepare_encoder_metadata.
_CPU_METADATA_KEYS = frozenset({"image_grid_thw", "video_grid_thw", "audio_feature_lengths"})


class Qwen3OmniDuplexEncoder(EncoderProducerMixin, Qwen3OmniMoeThinkerForConditionalGeneration):
    """V1 encoder-only producer holding only Qwen3-Omni's vision and audio towers."""

    def __init__(self, *, vllm_config, prefix: str = ""):
        super().__init__(vllm_config=vllm_config, prefix=prefix, encoder_only=True)
        self._encoder_device = torch.device(vllm_config.device_config.device)
        self._init_encoder_producer()

    @property
    def encoder_device(self) -> torch.device:
        return self._encoder_device

    def encoder_capabilities(self) -> dict[str, Any]:
        return {
            "model": "qwen3_omni",
            "deepstack_num_level": self.deepstack_num_level,
            "visual_dim": self.visual_dim,
        }

    def prepare_request(self, work: EncoderWork, index: int, budget: int) -> Request:
        if work.operation in ("image_ipc", "video_ipc") and work.slot is not None:
            work.operation, work.payload = unpack_ipc_payload(work.operation, work.payload, work.slot.buffer)
        if work.operation not in ("image", "video", "audio"):
            raise ValueError(f"Unknown Qwen3-Omni encoder operation {work.operation!r}")
        rows = estimate_qwen3_encoder_rows(
            work.operation,
            work.payload,
            spatial_merge_size=self.config.vision_config.spatial_merge_size,
        )
        modality = "audio" if work.operation == "audio" else "image"
        return work.request(index, modality, rows, budget)

    def dispatch_encoder_work(self, operation: str, payload: dict[str, Any]):
        if operation not in ("image", "video", "audio"):
            raise ValueError(f"Unknown Qwen3-Omni encoder operation {operation!r}")
        device = self._encoder_device
        inputs: dict[str, Any] = {}
        for key, value in payload.items():
            if key in _CPU_METADATA_KEYS:
                inputs[key] = value
            else:
                inputs[key] = tree_map_only(
                    torch.Tensor,
                    lambda t, dev=device: t if t.device == dev else t.to(dev, non_blocking=True),
                    value,
                )
        return Qwen3OmniMoeThinkerForConditionalGeneration.embed_multimodal(self, **inputs)

    def load_weights(self, weights):
        return super().load_weights(
            (name, weight)
            for name, weight in weights
            if name.startswith(("thinker.visual.", "thinker.audio_tower.", "visual.", "audio_tower."))
        )


def _create_engine(args, transfer: ECTransferConfig) -> EngineCore:
    ModelRegistry.register_model("Qwen3OmniDuplexEncoder", Qwen3OmniDuplexEncoder)
    engine_args = build_encoder_engine_args(
        args,
        transfer,
        model_arch="Qwen3OmniDuplexEncoder",
        model_stage="thinker",
        engine_args_cls=OmniEngineArgs,
        enforce_eager=True,
        limit_mm_per_prompt={"image": 1, "audio": 1, "video": 0},
    )
    return EngineCore(engine_args.create_engine_config(), UniProcExecutor, collect_stats=False)


def _parse_args():
    parser = add_encoder_server_args(
        argparse.ArgumentParser(description=__doc__),
        default_max_num_batched_tokens=DEFAULT_QWEN3_ENCODER_TOKEN_BUDGET,
    )
    return parser.parse_args()


def main() -> None:
    serve_encoder_engine(_parse_args(), _create_engine)


if __name__ == "__main__":
    main()
