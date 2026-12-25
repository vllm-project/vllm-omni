# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Standalone MiniCPM-o duplex encoder using the vLLM V1 encoder-only engine."""

from __future__ import annotations

import argparse
from types import SimpleNamespace

import torch
from torch.utils._pytree import tree_map_only
from transformers import BatchFeature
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

from ..config import patch_minicpmo_remote_config
from ..minicpmo_4_5_omni_llm import MiniCPMO45OmniLLMForConditionalGeneration
from .encoder_inputs import _DEFAULT_ENCODER_TOKEN_BUDGET, _audio_rows, _mapped_vision_inputs
from .stage0 import MiniCPMO45Stage0DuplexRuntime, _MiniCPMO45AudioEncodeRequest

logger = init_logger(__name__)


class _ProducerRuntime(MiniCPMO45Stage0DuplexRuntime):
    def _token_embedding_dtype(self):
        return next(self.thinker.parameters()).dtype

    def dispatch(self, operation, payload):
        if operation == "audio":
            created = set()
            for session_id, idx, _ in payload:
                if session_id is None:
                    continue
                if idx == 0:
                    created.add(session_id)
                elif session_id not in self.sessions and session_id not in created:
                    raise KeyError(session_id)
            requests = []
            for session_id, idx, features in payload:
                state = None
                if session_id is not None:
                    if idx == 0:
                        self.sessions[session_id] = SimpleNamespace(audio_past_key_values=None)
                    state = self.sessions[session_id]
                feature = BatchFeature(features)
                feature.chunk_idx = idx
                requests.append(_MiniCPMO45AudioEncodeRequest(feature, state))
            return self._stage_audio_embeddings_batch(requests)
        if operation == "vision":
            return self._encode_processed_vision_batch(payload)
        if operation == "reference":
            return self._stage_ref_audio_embeddings(payload)
        if operation == "multimodal":
            inputs = tree_map_only(torch.Tensor, lambda t: t.to(self.device), payload)
            return self.thinker.get_multimodal_embeddings(**inputs)
        raise ValueError(f"Unknown duplex encoder operation {operation!r}")


class MiniCPMODuplexEncoder(EncoderProducerMixin, MiniCPMO45OmniLLMForConditionalGeneration):
    """One UniProcExecutor owns both the pending CPU batches and the encoder weights."""

    def __init__(self, *, vllm_config, prefix: str = ""):
        patch_minicpmo_remote_config(vllm_config.model_config.hf_config)
        super().__init__(vllm_config=vllm_config, prefix=prefix, encoder_only=True)
        with torch.device("cpu"):
            self.runtime = _ProducerRuntime(
                self, model_path=vllm_config.model_config.model, device=str(vllm_config.device_config.device)
            )
        self._init_encoder_producer()

    @property
    def encoder_device(self):
        return self.runtime.device

    def encoder_capabilities(self) -> bool:
        return self.runtime.batches_audio_encoder()

    @staticmethod
    def scope_payload(peer: str, operation: str, payload):
        if operation != "audio":
            return payload, ()
        scoped = [(None if sid is None else (peer, sid), index, features) for sid, index, features in payload]
        return scoped, [sid for sid, _, _ in scoped if sid is not None]

    def prepare_request(self, work: EncoderWork, index: int, budget: int) -> Request:
        """Reserve encoder rows for an atomic duplex batch in the V1 scheduler."""
        if work.operation == "vision_ipc" and work.slot is not None:
            work.payload = _mapped_vision_inputs(work.payload, work.slot.buffer)
            work.operation = "vision"
        modality = "audio" if work.operation in ("audio", "reference") else "image"
        if work.operation == "vision":
            rows = self.config.query_num * sum(
                len(slices) for frame in work.payload for slices in frame["pixel_values"]
            )
        elif work.operation == "audio":
            rows = sum(_audio_rows(features) for _, _, features in work.payload)
        elif work.operation == "reference":
            rows = (len(work.payload) + 639) // 640
        elif work.operation == "multimodal":
            rows = budget
            work.exclusive = True
        else:
            raise ValueError(f"Unknown duplex encoder operation {work.operation!r}")
        return work.request(index, modality, rows, budget)

    def discard_state(self, work: EncoderWork) -> None:
        if work.operation == "release":
            self.runtime.sessions.pop(work.payload, None)
        elif work.operation == "audio":
            for session, _, _ in work.payload:
                self.runtime.sessions.pop(session, None)

    def load_weights(self, weights):
        loaded = super().load_weights(
            (key, value)
            for key, value in weights
            if key.startswith(("vpm.", "resampler.", "apm.", "audio_projection_layer."))
        )
        if torch.device(self.encoder_device).type == "cuda":
            self.runtime.build_audio_cuda_graph()
        return loaded

    def dispatch_encoder_work(self, operation: str, payload):
        return self.runtime.dispatch(operation, payload)

    def _can_merge_work(self, work: EncoderWork) -> tuple[bool, set]:
        if work.operation == "vision":
            return bool(self.runtime.thinker.vision_packed_encode), set()
        if work.operation == "audio":
            owners = {sid for sid, _, _ in work.payload}
            compatible = (
                self.runtime.batches_audio_encoder()
                and None not in owners
                and len(owners) == len(work.payload)
                and all(idx == 0 or sid in self.runtime.sessions for sid, idx, _ in work.payload)
            )
            return compatible, owners
        return False, set()

    def _encode_group(self, group: list[EncoderWork]) -> list[torch.Tensor]:
        if len(group) == 1:
            return [self._encode_work(group[0])]
        operation = group[0].operation
        payload = [item for work in group for item in work.payload]
        try:
            output = self._dispatch_timed(group, operation, payload)
            if output is None or len(output) != len(payload):
                raise ValueError("Encoder returned an incomplete batch")
        except Exception as exc:  # noqa: BLE001
            if operation == "vision":
                return [self._encode_work(work) for work in group]
            return [self._failed_work(work, exc) for work in group]
        parts = []
        start = 0
        for work in group:
            end = start + len(work.payload)
            parts.append(self._encode_work(work, output[start:end]))
            start = end
        return parts

    def embed_multimodal(self, *, duplex_slot=None, **kwargs):
        if duplex_slot is None:
            return super().embed_multimodal(**kwargs)
        works = [self.pending[i] for i in duplex_slot.tolist()]
        if len(works) == 1:
            return [self._encode_work(works[0])]
        results: list[torch.Tensor] = []
        group: list[EncoderWork] = []
        owners: set = set()
        for work in works:
            compatible, work_owners = self._can_merge_work(work)
            if group and (not compatible or work.operation != group[0].operation or owners.intersection(work_owners)):
                results.extend(self._encode_group(group))
                group.clear()
                owners.clear()
            if compatible:
                group.append(work)
                owners.update(work_owners)
            else:
                results.append(self._encode_work(work))
        if group:
            results.extend(self._encode_group(group))
        return results


def _create_engine(args, transfer: ECTransferConfig) -> EngineCore:
    ModelRegistry.register_model("MiniCPMODuplexEncoder", MiniCPMODuplexEncoder)
    engine_args = build_encoder_engine_args(
        args,
        transfer,
        model_arch="MiniCPMODuplexEncoder",
        model_stage="llm",
        session_mode="duplex",
        duplex_max_sessions=args.duplex_max_sessions or max(args.max_num_seqs, 16),
        limit_mm_per_prompt={"image": 1, "audio": 1, "video": 0},
        hf_overrides={"vision_packed_encode": True, **args.hf_overrides},
        additional_config={"vision_resampler_max_frames": args.vision_resampler_max_frames},
    )
    return EngineCore(engine_args.create_engine_config(), UniProcExecutor, collect_stats=False)


def _parse_args():
    parser = add_encoder_server_args(
        argparse.ArgumentParser(description=__doc__),
        default_max_num_batched_tokens=_DEFAULT_ENCODER_TOKEN_BUDGET,
    )
    parser.add_argument("--duplex-max-sessions", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--vision-resampler-max-frames", type=int, help=argparse.SUPPRESS)
    return parser.parse_args()


def main() -> None:
    serve_encoder_engine(_parse_args(), _create_engine)


if __name__ == "__main__":
    main()
