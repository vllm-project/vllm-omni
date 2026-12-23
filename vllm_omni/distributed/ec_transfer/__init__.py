# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Distributed encoder-cache (EC) transfer and independent encoder engine transport.

Peer to ``vllm_omni.distributed.kv_transfer`` (P/D KV transfer) and
``vllm_omni.distributed.omni_connectors`` (inter-stage transport).
"""

from .client import EncoderClient, EncoderEndpoint, connect_encoder, launch_local_encoder
from .connector import (
    FALLBACK_CONNECTOR_KEY,
    FALLBACK_MODULE_PATH_KEY,
    EncoderIPCConnector,
    wrap_ec_transfer_config,
)
from .engine import EncoderProducer, EncoderWork, run_encoder_step
from .errors import EncoderBatchRejectedError, EncoderRequestError
from .server import EncoderConnection, EncoderServer
from .transport import (
    DEFAULT_RPC_TIMEOUT_S,
    IPC_BUFFER_BYTES,
    RELEASE_TIMEOUT_S,
    EncoderChannel,
    IpcInputs,
    IpcSlot,
    capture_encoder_work,
    check_socket_directory,
    consume_embeddings,
    create_ec_connector,
    cuda_ipc_buffer,
    ec_temp_dir,
    mapped_tensors,
    pack_embeddings,
    receive_message,
    resolve_encoder_revision,
    send_message,
    stage_tensors,
    thread_codec,
)

__all__ = [
    "DEFAULT_RPC_TIMEOUT_S",
    "FALLBACK_CONNECTOR_KEY",
    "FALLBACK_MODULE_PATH_KEY",
    "IPC_BUFFER_BYTES",
    "RELEASE_TIMEOUT_S",
    "EncoderBatchRejectedError",
    "EncoderChannel",
    "EncoderClient",
    "EncoderConnection",
    "EncoderEndpoint",
    "EncoderIPCConnector",
    "EncoderProducer",
    "EncoderRequestError",
    "EncoderServer",
    "EncoderWork",
    "IpcInputs",
    "IpcSlot",
    "capture_encoder_work",
    "check_socket_directory",
    "connect_encoder",
    "consume_embeddings",
    "create_ec_connector",
    "cuda_ipc_buffer",
    "ec_temp_dir",
    "launch_local_encoder",
    "mapped_tensors",
    "pack_embeddings",
    "receive_message",
    "resolve_encoder_revision",
    "run_encoder_step",
    "send_message",
    "stage_tensors",
    "thread_codec",
    "wrap_ec_transfer_config",
]
