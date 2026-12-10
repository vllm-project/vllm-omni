# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""One single-host MiniCPM-o duplex E worker and its combined P/D consumer.

Only the parent and its exec'd child hold the anonymous control socket. Encoder
outputs travel through vLLM's ECExampleConnector. A unique cache ID denotes one
invocation, since identical audio features can have different streaming history.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import traceback
import weakref
from dataclasses import dataclass
from multiprocessing.connection import Connection
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import torch
from safetensors import safe_open
from torch.utils._pytree import tree_flatten, tree_map_only, tree_unflatten, treespec_dumps, treespec_loads
from transformers import BatchFeature
from vllm.config import CompilationConfig, ECTransferConfig, MultiModalConfig
from vllm.distributed.ec_transfer.ec_connector.base import ECConnectorRole
from vllm.distributed.ec_transfer.ec_connector.example_connector import (
    ECExampleConnector,
    ECExampleConnectorMetadata,
    MMMeta,
)
from vllm.logger import init_logger
from vllm.utils.platform_utils import cuda_get_device_properties

from vllm_omni.distributed.omni_connectors.utils.serialization import OmniMsgpackDecoder, OmniMsgpackEncoder

from .stage0 import MiniCPMO45Stage0DuplexRuntime, _MiniCPMO45AudioEncodeRequest

logger = init_logger(__name__)


@dataclass
class _EncoderSettings:
    model_path: str
    revision: str | None
    cache_dir: str | None
    storage: str
    hf_config: dict
    vision_attention: str | None
    audio_attention: str | None
    dtype: str
    eager: bool
    sessions: int
    image_limit: int
    extra: dict | None
    device_index: int


def _connector(directory, role):
    transfer = ECTransferConfig(
        ec_connector="ECExampleConnector", ec_role=role, ec_connector_extra_config={"shared_storage_path": directory}
    )
    config = SimpleNamespace(model_config=None, ec_transfer_config=transfer)
    return ECExampleConnector(config, ECConnectorRole.WORKER)


_encoder = OmniMsgpackEncoder()
_decoder = OmniMsgpackDecoder()


def _send(channel, value):
    channel.send_bytes(_encoder.encode(value))


def _receive(channel):
    return _decoder.decode(channel.recv_bytes())


def _publish(connector, output):
    leaves, layout = tree_flatten(output)
    layout = treespec_dumps(layout)
    tensors = [t for t in leaves if t is not None]
    if not tensors:
        return None, layout, [None] * len(leaves)
    rows = [None if t is None else t.shape[0] for t in leaves]
    key = uuid4().hex
    connector.save_caches({key: torch.cat(tensors).contiguous()}, key)
    return key, layout, rows


def _consume(connector, directory, descriptor):
    key, layout, rows = descriptor
    layout = treespec_loads(layout)
    if key is None:
        return tree_unflatten(rows, layout)
    metadata = ECExampleConnectorMetadata()
    metadata.add_mm_data(MMMeta.make_meta(key, sum(r for r in rows if r is not None)))
    cache = {}
    connector.bind_connector_metadata(metadata)
    try:
        connector.start_load_caches(cache)
        pieces = iter(cache[key].split([r for r in rows if r is not None]))
        return tree_unflatten([None if r is None else next(pieces) for r in rows], layout)
    finally:
        connector.clear_connector_metadata()
        shutil.rmtree(Path(directory) / key)


def _close_worker(channel, process, storage):
    channel.close()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
    finally:
        storage.cleanup()


class EncoderConsumerRuntime(MiniCPMO45Stage0DuplexRuntime):
    def __init__(self, stage_model, **kwargs):
        from vllm.platforms import current_platform

        super().__init__(stage_model, **kwargs)
        self._lock = threading.Lock()
        self._storage = tempfile.TemporaryDirectory(prefix="minicpmo-ec-", dir="/dev/shm")
        self._consumer = _connector(self._storage.name, "ec_consumer")
        parent, child = socket.socketpair()
        self._channel = Connection(parent.detach())
        with child:
            self._process = subprocess.Popen(
                [sys.executable, "-m", __name__, str(child.fileno())], pass_fds=(child.fileno(),)
            )
        self.close = weakref.finalize(self, _close_worker, self._channel, self._process, self._storage)
        try:
            mc = stage_model.vllm_config.model_config
            device_index = current_platform.current_device()
            config = self.thinker.config
            _send(
                self._channel,
                _EncoderSettings(
                    model_path=self.model_path,
                    revision=mc.revision,
                    cache_dir=stage_model.vllm_config.load_config.download_dir,
                    storage=self._storage.name,
                    hf_config=config.to_dict(),
                    vision_attention=getattr(mc, "_attn_implementation", None)
                    or config.vision_config._attn_implementation,
                    audio_attention=config.audio_config._attn_implementation,
                    dtype=str(mc.dtype).removeprefix("torch."),
                    eager=mc.enforce_eager,
                    sessions=self.thinker._duplex_max_sessions,
                    image_limit=mc.multimodal_config.get_limit_per_prompt("image"),
                    extra=stage_model.vllm_config.additional_config,
                    device_index=device_index,
                ),
            )
            self._batch_audio, self._audio_graph, producer_gpu = self._reply()
            gpu = str(cuda_get_device_properties(device_index, ("uuid",), init_cuda=True)[0])
            if gpu != producer_gpu:
                raise RuntimeError(f"MiniCPM-o encoder and PD must share a GPU: {producer_gpu} vs {gpu}")
            logger.info(
                "MiniCPM-o EC consumer pid=%d connected to encoder producer pid=%d GPU=%s",
                os.getpid(),
                self._process.pid,
                gpu,
            )
        except BaseException:
            self.close()
            raise

    def _reply(self):
        if not self._channel.poll(600):
            self.close()
            raise TimeoutError("MiniCPM-o encoder instance timed out")
        ok, result = _receive(self._channel)
        if not ok:
            raise RuntimeError(f"MiniCPM-o encoder instance failed:\n{result}")
        return result

    def _call(self, operation, payload):
        with self._lock:
            _send(self._channel, (operation, payload))
            result = self._reply()
            if operation == "release":
                return None
            return _consume(self._consumer, self._storage.name, result)

    def build_audio_cuda_graph(self):
        return self._audio_graph

    def batches_audio_encoder(self):
        return self._batch_audio

    def _stage_audio_embeddings_batch(self, requests, *, streams=None):
        units = [
            (
                None if r.state is None else r.state.session_id,
                int(getattr(r.batch_feature, "chunk_idx", 0)),
                {k: r.batch_feature[k] for k in ("audio_features", "audio_feature_lens")},
            )
            for r in requests
        ]
        return self._call("audio", units)

    def _stage_audio_embeddings(self, batch_feature, *, state=None):
        return self._stage_audio_embeddings_batch([_MiniCPMO45AudioEncodeRequest(batch_feature, state)])[0]

    def _stage_ref_audio_embeddings(self, ref_audio, *, state=None):
        return self._call("reference", ref_audio)

    def _encode_processed_vision_batch(self, processed):
        frames = [{k: frame[k] for k in ("pixel_values", "tgt_sizes")} for frame in processed]
        return self._call("vision", frames)

    def multimodal_embeddings(self, inputs):
        return self._call("multimodal", inputs)

    def release_encoder_state(self, session_id):
        self._call("release", session_id)


class _ProducerRuntime(MiniCPMO45Stage0DuplexRuntime):
    def _token_embedding_dtype(self):
        return next(self.thinker.parameters()).dtype

    def dispatch(self, operation, payload):
        if operation == "audio":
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


def _weights(model_path, revision=None, cache_dir=None):
    from vllm.model_executor.model_loader.weight_utils import download_weights_from_hf

    root = Path(model_path)
    if not root.is_dir():
        root = Path(
            download_weights_from_hf(model_path, cache_dir, ["*.safetensors", "*.safetensors.index.json"], revision)
        )
    index = root / "model.safetensors.index.json"
    prefixes = ("apm.", "audio_projection_layer.", "vpm.", "resampler.")
    if index.exists():
        weight_map = json.loads(index.read_text())["weight_map"]
        shards = sorted({shard for name, shard in weight_map.items() if name.startswith(prefixes)})
    else:
        shards = ["model.safetensors"]
    for shard in shards:
        with safe_open(root / shard, framework="pt", device="cpu") as handle:
            for name in handle.keys():
                if name.startswith(prefixes):
                    yield name, handle.get_tensor(name)


def _serve(channel, *, device=None):
    from vllm.platforms import current_platform

    from ..minicpmo_4_5_omni_llm import MiniCPMO45OmniLLMForConditionalGeneration, MiniCPMOConfig

    settings = _EncoderSettings(**_receive(channel))
    if device is None:
        device = f"cuda:{settings.device_index}"
        current_platform.set_device(torch.device(device))
    dtype = getattr(torch, settings.dtype)
    config = MiniCPMOConfig.from_dict(settings.hf_config)
    config.vision_config._attn_implementation = settings.vision_attention
    config.audio_config._attn_implementation = settings.audio_attention
    mc = SimpleNamespace(
        hf_config=config,
        dtype=dtype,
        enforce_eager=settings.eager,
        multimodal_config=MultiModalConfig(limit_per_prompt={"image": settings.image_limit}),
        duplex_max_sessions=settings.sessions,
        session_mode="duplex",
    )
    vc = SimpleNamespace(
        model_config=mc,
        additional_config=settings.extra,
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
        compilation_config=CompilationConfig(),
    )
    from vllm.utils.torch_utils import set_default_torch_dtype

    with set_default_torch_dtype(dtype), torch.device(device):
        model = MiniCPMO45OmniLLMForConditionalGeneration(vllm_config=vc, encoder_only=True)
    loaded = model.load_weights(_weights(settings.model_path, settings.revision, settings.cache_dir))
    missing = set(dict(model.named_parameters())) - loaded
    if missing:
        raise ValueError(f"Missing MiniCPM-o encoder parameters: {sorted(missing)}")
    model.eval()
    runtime = _ProducerRuntime(model, model_path=settings.model_path, device=device)
    connector = _connector(settings.storage, "ec_producer")
    graph = runtime.build_audio_cuda_graph()
    gpu = (
        str(cuda_get_device_properties(settings.device_index, ("uuid",), init_cuda=True)[0])
        if torch.device(device).type == "cuda"
        else None
    )
    _send(channel, (True, (runtime.batches_audio_encoder(), graph, gpu)))
    seen = set()
    while True:
        operation, payload = _receive(channel)
        if operation == "release":
            runtime.sessions.pop(payload, None)
            result = None
        else:
            if operation not in seen:
                logger.info("MiniCPM-o EC producer pid=%d serving %s", os.getpid(), operation)
                seen.add(operation)
            result = _publish(connector, runtime.dispatch(operation, payload))
        _send(channel, (True, result))


if __name__ == "__main__":
    with Connection(int(sys.argv[1])) as channel, torch.inference_mode():
        try:
            _serve(channel)
        except (EOFError, BrokenPipeError, ConnectionResetError):
            pass
        except Exception:
            _send(channel, (False, traceback.format_exc()))
            raise
