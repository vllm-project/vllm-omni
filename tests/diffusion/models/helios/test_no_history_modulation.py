# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Regression tests for no-history block modulation on materialized segments.

The modulation materialization change keeps ``temb.ndim == 4`` even for the
ordinary no-history forward (``temb`` is ``[B, S, 6, D]`` expanded from a
single timestep vector).  In that path the per-segment scale/shift/gate
tensors are singleton segment vectors ``[B, 1, D]``; they must broadcast over
the token axis directly.  Adding another ``unsqueeze(1)`` broadcasts them
into ``[B, 1, 1, D]`` and inflates the activations to ``[B, 1, S, D]`` --
the token count ends up on the head-split axis.  These tests pin the direct
broadcast shape and its numerical equivalence with the pre-PR 3-dim ``temb``
path.
"""

import socket

import pytest
import torch
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed import parallel_state

from vllm_omni.diffusion.models.helios.helios_transformer import HeliosTransformerBlock

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

BATCH, SEQ, DIM, HEADS = 2, 6, 32, 4


@pytest.fixture
def model_parallel(monkeypatch):
    """One-rank gloo group plus a platform-agnostic SDPA attention backend."""
    from vllm_omni.diffusion.attention.backends.registry import DiffusionAttentionBackendEnum
    from vllm_omni.platforms import current_omni_platform

    platform_cls = type(current_omni_platform)
    monkeypatch.setattr(
        platform_cls,
        "get_diffusion_attn_backend_cls",
        classmethod(
            lambda cls, selected_backend, head_size, allow_trtllm_default=False: (
                DiffusionAttentionBackendEnum.TORCH_SDPA.get_path()
            )
        ),
    )
    # SDPAImpl.forward dispatches per platform; tests run without a resolved
    # vLLM platform, so pretend CUDA — torch SDPA handles CPU tensors fine.
    monkeypatch.setattr(platform_cls, "is_cuda", classmethod(lambda cls: True))

    if parallel_state.model_parallel_is_initialized():
        yield
        return
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    parallel_state.init_distributed_environment(
        world_size=1, rank=0, local_rank=0, distributed_init_method=f"tcp://127.0.0.1:{port}", backend="gloo"
    )
    with set_current_vllm_config(VllmConfig()):
        parallel_state.ensure_model_parallel_initialized(1, 1)
    try:
        yield
    finally:
        parallel_state.destroy_model_parallel()
        parallel_state.destroy_distributed_environment()


def _block() -> HeliosTransformerBlock:
    torch.manual_seed(11)
    return HeliosTransformerBlock(dim=DIM, ffn_dim=64, num_heads=HEADS).eval()


def _no_history_inputs():
    torch.manual_seed(23)
    hidden_states = torch.randn(BATCH, SEQ, DIM)
    encoder_hidden_states = torch.randn(BATCH, 5, DIM)
    temb_vec = torch.randn(BATCH, 6, DIM)
    return hidden_states, encoder_hidden_states, temb_vec


@pytest.mark.cpu
def test_no_history_4d_temb_forward_keeps_token_shape(model_parallel):
    """A no-history forward must return [B, S, D], not [B, 1, S, D]."""
    block = _block()
    hidden_states, encoder_hidden_states, temb_vec = _no_history_inputs()
    temb = temb_vec.unsqueeze(2).expand(BATCH, SEQ, 6, DIM)

    out = block(
        hidden_states,
        encoder_hidden_states,
        temb,
        rotary_emb=None,
        original_context_length=None,
    )

    assert out.shape == (BATCH, SEQ, DIM)
    assert torch.isfinite(out).all()


@pytest.mark.cpu
def test_no_history_4d_temb_matches_3d_temb_path(model_parallel):
    """The segment broadcast must be numerically identical to the [B, 6, D] path."""
    block = _block()
    hidden_states, encoder_hidden_states, temb_vec = _no_history_inputs()

    out_3d = block(
        hidden_states,
        encoder_hidden_states,
        temb_vec,
        rotary_emb=None,
        original_context_length=None,
    )
    temb_4d = temb_vec.unsqueeze(2).expand(BATCH, SEQ, 6, DIM)
    out_4d = block(
        hidden_states,
        encoder_hidden_states,
        temb_4d,
        rotary_emb=None,
        original_context_length=None,
    )

    torch.testing.assert_close(out_4d, out_3d, rtol=0, atol=0)


@pytest.mark.cpu
def test_history_segmented_forward_keeps_token_shape(model_parallel):
    """The two-segment history path must keep [B, T, D] activations."""
    block = _block()
    torch.manual_seed(31)
    history_len, current_len = 2, 4
    total = history_len + current_len
    hidden_states = torch.randn(BATCH, total, DIM)
    encoder_hidden_states = torch.randn(BATCH, 5, DIM)
    temb = torch.randn(BATCH, total, 6, DIM)

    out = block(
        hidden_states,
        encoder_hidden_states,
        temb,
        rotary_emb=None,
        original_context_length=current_len,
    )

    assert out.shape == (BATCH, total, DIM)
    assert torch.isfinite(out).all()
