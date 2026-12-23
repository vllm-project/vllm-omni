# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Distributed encoder-cache (EC) transfer and independent encoder engine transport.

Peer to ``vllm_omni.distributed.kv_transfer`` (P/D KV transfer) and
``vllm_omni.distributed.omni_connectors`` (inter-stage transport).
"""

from .client import (
    EncoderClient,
    EncoderEndpoint,
    create_replica_executor,
    parse_encoder_rpc_timeout,
    validate_encoder_config,
)
from .connector import EncoderIPCConnector, wrap_ec_transfer_config
from .engine import EncoderProducer, EncoderWork, run_encoder_step
from .errors import EncoderBatchRejectedError, EncoderRequestError
from .server import EncoderServer, add_encoder_server_args, serve_encoder_engine
from .transport import (
    EncoderChannel,
    IpcInputs,
    capture_encoder_work,
    mapped_tensors,
    pack_embeddings,
)

__all__ = [
    "EncoderBatchRejectedError",
    "EncoderChannel",
    "EncoderClient",
    "EncoderEndpoint",
    "EncoderIPCConnector",
    "EncoderProducer",
    "EncoderRequestError",
    "EncoderServer",
    "EncoderWork",
    "IpcInputs",
    "add_encoder_server_args",
    "capture_encoder_work",
    "create_replica_executor",
    "mapped_tensors",
    "pack_embeddings",
    "parse_encoder_rpc_timeout",
    "run_encoder_step",
    "serve_encoder_engine",
    "validate_encoder_config",
    "wrap_ec_transfer_config",
]
