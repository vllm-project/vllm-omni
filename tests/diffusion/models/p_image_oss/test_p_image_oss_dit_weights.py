# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""P-Image-OSS's transformer checkpoint loads into the MiniMax-H3 DiT.

P-Image-OSS ships a Diffusers ``MiniMaxH3Transformer3DModel`` checkpoint, so
its pipeline reuses ``MiniMaxH3DiTModel`` instead of porting a new DiT. These
tests build the full-size DiT on the meta device and feed it tensors with the
checkpoint's exact names, shapes and dtypes, without downloading any weights.
"""

from __future__ import annotations

import socket
from collections.abc import Iterator

import pytest
import torch
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed import (
    destroy_distributed_environment,
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)

from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig, TransformerConfig
from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import MiniMaxH3DiTModel

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

_NUM_LAYERS = 50
_NUM_REFINER_LAYERS = 2

# transformer/config.json of PrunaAI/P-Image-OSS at revision e6030847.
_CONFIG: dict[str, object] = {
    "_class_name": "MiniMaxH3Transformer3DModel",
    "attention_head_dim": 128,
    "audio_in_channels": 32,
    "ffn_dim": 14336,
    "final_norm_eps": 1e-05,
    "freq_dim": 256,
    "hidden_size": 5376,
    "in_channels": 24,
    "norm_eps": 1e-05,
    "num_attention_heads": 56,
    "num_layers": _NUM_LAYERS,
    "num_refiner_layers": _NUM_REFINER_LAYERS,
    "patch_size": [1, 2, 2],
    "qk_norm_eps": 1e-05,
    "rope_freq_dim": 16,
    "rope_theta": 10000.0,
    "text_dim": 5120,
    "time_embed_dim": 2688,
    "time_embed_hidden_dim": 5376,
}

# The checkpoint's 638 tensors, read from the safetensors headers at the same
# revision and grouped by repeated block. Shapes are (out, in) as stored.
_TOP_LEVEL = {
    "audio_proj_in.bias": ((5376,), torch.float32),
    "audio_proj_in.weight": ((5376, 32), torch.float32),
    "audio_proj_out.bias": ((32,), torch.float32),
    "audio_proj_out.weight": ((32, 5376), torch.float32),
    "context_embedder.bias": ((5376,), torch.bfloat16),
    "context_embedder.weight": ((5376, 5120), torch.bfloat16),
    "norm_out.linear.bias": ((10752,), torch.bfloat16),
    "norm_out.linear.weight": ((10752, 2688), torch.bfloat16),
    "norm_out.norm.weight": ((5376,), torch.bfloat16),
    "proj_in.bias": ((5376,), torch.float32),
    "proj_in.weight": ((5376, 96), torch.float32),
    "proj_out.bias": ((96,), torch.float32),
    "proj_out.weight": ((96, 5376), torch.float32),
    "time_embedder.linear_1.bias": ((5376,), torch.float32),
    "time_embedder.linear_1.weight": ((5376, 256), torch.float32),
    "time_embedder.linear_2.bias": ((2688,), torch.float32),
    "time_embedder.linear_2.weight": ((2688, 5376), torch.float32),
    "token_refiner.final_norm.weight": ((5376,), torch.bfloat16),
}
_REFINER_BLOCK = {
    "attn.norm_k.weight": ((128,), torch.bfloat16),
    "attn.norm_q.weight": ((128,), torch.bfloat16),
    "attn.to_k.weight": ((7168, 5376), torch.bfloat16),
    "attn.to_out.0.weight": ((5376, 7168), torch.bfloat16),
    "attn.to_q.weight": ((7168, 5376), torch.bfloat16),
    "attn.to_v.weight": ((7168, 5376), torch.bfloat16),
    "ff.net.0.proj.weight": ((28672, 5376), torch.bfloat16),
    "ff.net.2.weight": ((5376, 14336), torch.bfloat16),
    "norm1.weight": ((5376,), torch.bfloat16),
    "norm2.weight": ((5376,), torch.bfloat16),
}
_TRANSFORMER_BLOCK = {
    "adaln_proj.linear.bias": ((96768,), torch.bfloat16),
    "adaln_proj.linear.weight": ((96768, 2688), torch.bfloat16),
    **_REFINER_BLOCK,
}


def _checkpoint() -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
    tensors = dict(_TOP_LEVEL)
    for i in range(_NUM_REFINER_LAYERS):
        tensors |= {f"token_refiner.refiner_blocks.{i}.{k}": v for k, v in _REFINER_BLOCK.items()}
    for i in range(_NUM_LAYERS):
        tensors |= {f"transformer_blocks.{i}.{k}": v for k, v in _TRANSFORMER_BLOCK.items()}
    return tensors


def _meta_weights(
    tensors: dict[str, tuple[tuple[int, ...], torch.dtype]],
) -> Iterator[tuple[str, torch.Tensor]]:
    for name, (shape, dtype) in tensors.items():
        yield name, torch.empty(shape, dtype=dtype, device="meta")


@pytest.fixture(scope="module", autouse=True)
def _single_rank_tp():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    init_distributed_environment(
        world_size=1, rank=0, local_rank=0, distributed_init_method=f"tcp://127.0.0.1:{port}", backend="gloo"
    )
    initialize_model_parallel(1, 1)
    yield
    destroy_model_parallel()
    destroy_distributed_environment()


def _build_dit() -> MiniMaxH3DiTModel:
    od_config = OmniDiffusionConfig(
        tf_model_config=TransformerConfig.from_dict(_CONFIG),
        parallel_config=DiffusionParallelConfig(),
    )
    with set_current_vllm_config(VllmConfig()), torch.device("meta"):
        return MiniMaxH3DiTModel(od_config)


def test_checkpoint_manifest_has_638_tensors():
    assert len(_checkpoint()) == 638


def test_checkpoint_fills_every_dit_parameter():
    model = _build_dit()

    loaded = model.load_weights(_meta_weights(_checkpoint()))

    parameters = {name for name, _ in model.named_parameters()}
    buffers = {name for name, _ in model.named_buffers()}
    assert parameters - loaded == set()
    assert loaded <= parameters | buffers


def test_checkpoint_shape_mismatch_is_rejected():
    model = _build_dit()
    tensors = _checkpoint()
    tensors["transformer_blocks.0.attn.to_q.weight"] = ((7168, 5375), torch.bfloat16)

    with pytest.raises((AssertionError, RuntimeError, ValueError)):
        model.load_weights(_meta_weights(tensors))
