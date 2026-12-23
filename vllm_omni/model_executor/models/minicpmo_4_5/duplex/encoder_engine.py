# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Standalone MiniCPM-o duplex encoder using the vLLM V1 encoder-only engine."""

from __future__ import annotations

import argparse
from time import monotonic_ns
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

from vllm_omni.distributed.ec_transfer.engine import EncoderWork
from vllm_omni.distributed.ec_transfer.server import add_encoder_server_args, serve_encoder_engine
from vllm_omni.distributed.ec_transfer.transport import pack_embeddings
from vllm_omni.engine.arg_utils import OmniEngineArgs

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


class MiniCPMODuplexEncoder(MiniCPMO45OmniLLMForConditionalGeneration):
    """One UniProcExecutor owns both the pending CPU batches and the encoder weights."""

    def __init__(self, *, vllm_config, prefix: str = ""):
        patch_minicpmo_remote_config(vllm_config.model_config.hf_config)
        super().__init__(vllm_config=vllm_config, prefix=prefix, encoder_only=True)
        with torch.device("cpu"):
            self.runtime = _ProducerRuntime(
                self, model_path=vllm_config.model_config.model, device=str(vllm_config.device_config.device)
            )
        self.pending: list[EncoderWork] = []
        self.pending_by_key: dict[str, EncoderWork] = {}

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
        return super().load_weights(
            (key, value)
            for key, value in weights
            if key.startswith(("vpm.", "resampler.", "apm.", "audio_projection_layer."))
        )

    def embed_multimodal(self, *, duplex_slot=None, **kwargs):
        if duplex_slot is None:
            return super().embed_multimodal(**kwargs)
        works = [self.pending[i] for i in duplex_slot.tolist()]
        if len(works) == 1:
            return [self._encode(works[0])]
        results = []
        group: list[EncoderWork] = []
        sessions = set()
        for work in works:
            compatible = work.operation == "vision" and self.runtime.thinker.vision_packed_encode
            owners = set()
            if work.operation == "audio":
                owners = {sid for sid, _, _ in work.payload}
                compatible = (
                    self.runtime.batches_audio_encoder()
                    and None not in owners
                    and len(owners) == len(work.payload)
                    and all(idx == 0 or sid in self.runtime.sessions for sid, idx, _ in work.payload)
                )
            if group and (not compatible or work.operation != group[0].operation or sessions.intersection(owners)):
                results.extend(self._encode_group(group))
                group.clear()
                sessions.clear()
            if compatible:
                group.append(work)
                sessions.update(owners)
            else:
                results.append(self._encode(work))
        if group:
            results.extend(self._encode_group(group))
        return results

    def _dispatch(self, group: list[EncoderWork], payload):
        """Time the host dispatch once per batch, outside the queue and EC transfer."""
        operation = group[0].operation
        if not any(work.spans is not None for work in group):
            return self.runtime.dispatch(operation, payload)
        start = monotonic_ns()
        try:
            return self.runtime.dispatch(operation, payload)
        finally:
            end = monotonic_ns()
            for work in group:
                if work.spans is not None:
                    work.spans.append((start, end))

    def _encode_group(self, group: list[EncoderWork]) -> list[torch.Tensor]:
        """Run compatible slots once, keeping the EC descriptor private to each request."""
        if len(group) == 1:
            return [self._encode(group[0])]
        operation = group[0].operation
        payload = [item for work in group for item in work.payload]
        try:
            output = self._dispatch(group, payload)
            if output is None or len(output) != len(payload):
                raise ValueError("MiniCPM-o encoder returned an incomplete batch")
        except Exception as exc:  # noqa: BLE001
            if operation == "vision":
                return [self._encode(work) for work in group]
            return [self._failed_work(work, exc) for work in group]
        results = []
        start = 0
        for work in group:
            end = start + len(work.payload)
            results.append(self._encode(work, output[start:end]))
            start = end
        return results

    def _encode(self, work: EncoderWork, output=None) -> torch.Tensor:
        try:
            if output is None:
                output = self._dispatch([work], work.payload)
            packed, layout, rows = pack_embeddings(output)
            work.descriptor = (work.key if packed is not None else None, layout, rows)
            if packed is not None:
                return packed
        except Exception as exc:  # noqa: BLE001
            return self._failed_work(work, exc)
        return next(self.parameters()).new_empty((0, self.config.hidden_size))

    def _failed_work(self, work, exc):
        work.error = str(exc) or type(exc).__name__
        return next(self.parameters()).new_empty((0, self.config.hidden_size))


def _create_engine(args, transfer: ECTransferConfig) -> EngineCore:
    ModelRegistry.register_model("MiniCPMODuplexEncoder", MiniCPMODuplexEncoder)
    engine_args = OmniEngineArgs(
        model=args.model,
        revision=args.revision,
        model_arch="MiniCPMODuplexEncoder",
        model_stage="llm",
        session_mode="duplex",
        duplex_max_sessions=max(args.max_num_seqs, 16),
        trust_remote_code=args.trust_remote_code,
        dtype=args.dtype,
        worker_cls="auto",
        ec_transfer_config=transfer,
        mm_encoder_only=True,
        enforce_eager=True,
        enable_prefix_caching=False,
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=args.max_num_batched_tokens,
        max_model_len=args.max_num_batched_tokens,
        async_scheduling=False,
        distributed_executor_backend="uni",
        gpu_memory_utilization=args.gpu_memory_utilization,
        limit_mm_per_prompt={"image": 1, "audio": 1, "video": 0},
        hf_overrides={"vision_packed_encode": True, **args.hf_overrides},
        additional_config={"vision_resampler_max_frames": args.vision_resampler_max_frames},
        mm_processor_cache_gb=0,
    )
    return EngineCore(engine_args.create_engine_config(), UniProcExecutor, collect_stats=False)


def _parse_args():
    parser = add_encoder_server_args(
        argparse.ArgumentParser(description=__doc__),
        default_max_num_batched_tokens=_DEFAULT_ENCODER_TOKEN_BUDGET,
    )
    parser.add_argument("--vision-resampler-max-frames", type=int, help=argparse.SUPPRESS)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    transfer = ECTransferConfig(
        **(
            args.ec_transfer_config
            if args.ec_transfer_config is not None
            else {"ec_connector": "ECExampleConnector", "ec_role": "ec_producer"}
        )
    )
    if not transfer.is_encode_only or transfer.ec_connector != "ECExampleConnector":
        raise ValueError("MiniCPM-o requires an ECExampleConnector ec_producer")
    serve_encoder_engine(args, _create_engine, transfer=transfer)


if __name__ == "__main__":
    main()
