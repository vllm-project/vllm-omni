# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Regression tests for compact per-segment block modulation (see helios_transformer.py)."""

import socket

import pytest
import torch
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed import parallel_state

from vllm_omni.diffusion.models.helios.helios_transformer import (
    HeliosOutputNorm,
    HeliosTransformerBlock,
)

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
def test_no_history_compact_temb_forward_keeps_token_shape(model_parallel):
    """A no-history forward must return [B, S, D], not [B, 1, S, D]."""
    block = _block()
    hidden_states, encoder_hidden_states, temb_vec = _no_history_inputs()
    temb = temb_vec.unsqueeze(1)
    assert temb.shape == (BATCH, 1, 6, DIM)

    out = block(
        hidden_states,
        encoder_hidden_states,
        temb,
        rotary_emb=None,
        original_context_length=None,
        modulation_history_length=None,
    )

    assert out.shape == (BATCH, SEQ, DIM)
    assert torch.isfinite(out).all()


@pytest.mark.cpu
def test_no_history_compact_temb_matches_3d_temb_path(model_parallel):
    """The single-segment broadcast must be numerically identical to the [B, 6, D] path."""
    block = _block()
    hidden_states, encoder_hidden_states, temb_vec = _no_history_inputs()

    out_3d = block(
        hidden_states,
        encoder_hidden_states,
        temb_vec,
        rotary_emb=None,
        original_context_length=None,
    )
    temb_compact = temb_vec.unsqueeze(1)
    out_compact = block(
        hidden_states,
        encoder_hidden_states,
        temb_compact,
        rotary_emb=None,
        original_context_length=None,
        modulation_history_length=None,
    )

    torch.testing.assert_close(out_compact, out_3d, rtol=0, atol=0)


@pytest.mark.cpu
def test_history_segmented_forward_keeps_token_shape(model_parallel):
    """The two-segment history path must keep [B, T, D] activations."""
    block = _block()
    torch.manual_seed(31)
    history_len, current_len = 2, 4
    total = history_len + current_len
    hidden_states = torch.randn(BATCH, total, DIM)
    encoder_hidden_states = torch.randn(BATCH, 5, DIM)
    temb = torch.randn(BATCH, 2, 6, DIM)
    assert temb.shape == (BATCH, 2, 6, DIM)

    out = block(
        hidden_states,
        encoder_hidden_states,
        temb,
        rotary_emb=None,
        original_context_length=current_len,
        modulation_history_length=history_len,
    )

    assert out.shape == (BATCH, total, DIM)
    assert torch.isfinite(out).all()


@pytest.mark.cpu
def test_history_two_equal_segments_match_single_segment_broadcast(model_parallel):
    """With identical segments, the per-segment cat path equals the broadcast path."""
    block = _block()
    torch.manual_seed(31)
    history_len, current_len = 2, 4
    total = history_len + current_len
    hidden_states = torch.randn(BATCH, total, DIM)
    encoder_hidden_states = torch.randn(BATCH, 5, DIM)
    temb_vec = torch.randn(BATCH, 6, DIM)

    out_single = block(
        hidden_states,
        encoder_hidden_states,
        temb_vec.unsqueeze(1),
        rotary_emb=None,
        original_context_length=current_len,
        modulation_history_length=None,
    )
    temb_two = torch.stack((temb_vec, temb_vec), dim=1)
    out_two = block(
        hidden_states,
        encoder_hidden_states,
        temb_two,
        rotary_emb=None,
        original_context_length=current_len,
        modulation_history_length=history_len,
    )

    torch.testing.assert_close(out_two, out_single, rtol=0, atol=0)


@pytest.mark.cpu
def test_output_norm_compact_temb_matches_legacy_expanded_layout():
    """HeliosOutputNorm on a [B, 1, D] segment vector must equal the legacy slice."""
    torch.manual_seed(47)
    norm = HeliosOutputNorm(DIM).eval()
    history_len, current_len = 3, 5
    total = history_len + current_len
    hidden_states = torch.randn(BATCH, total, DIM)
    temb_t0 = torch.randn(BATCH, DIM)
    temb_cur = torch.randn(BATCH, DIM)

    temb_expanded = torch.cat(
        (temb_t0.unsqueeze(1).expand(BATCH, history_len, DIM), temb_cur.unsqueeze(1).expand(BATCH, current_len, DIM)),
        dim=1,
    )
    temb_sliced = temb_expanded[:, -current_len:, :]
    shift, scale = (norm.scale_shift_table.unsqueeze(0) + temb_sliced.unsqueeze(2)).chunk(2, dim=2)
    shift, scale = shift.squeeze(2), scale.squeeze(2)
    hidden = hidden_states[:, -current_len:, :]
    out_legacy = (norm.norm(hidden.float()) * (1 + scale) + shift).type_as(hidden)

    out_compact = norm(hidden_states, temb_cur.unsqueeze(1), current_len)

    torch.testing.assert_close(out_compact, out_legacy, rtol=0, atol=0)


@pytest.mark.cpu
def test_output_norm_zero_context_uses_full_sequence():
    """original_context_length == 0 keeps the legacy full-sequence slice."""
    torch.manual_seed(53)
    norm = HeliosOutputNorm(DIM).eval()
    total = 4
    hidden_states = torch.randn(BATCH, total, DIM)
    temb_vec = torch.randn(BATCH, DIM)

    temb_expanded = temb_vec.unsqueeze(1).expand(BATCH, total, DIM)
    shift, scale = (norm.scale_shift_table.unsqueeze(0) + temb_expanded.unsqueeze(2)).chunk(2, dim=2)
    shift, scale = shift.squeeze(2), scale.squeeze(2)
    out_legacy = (norm.norm(hidden_states.float()) * (1 + scale) + shift).type_as(hidden_states)

    out_compact = norm(hidden_states, temb_vec.unsqueeze(1), 0)

    assert out_compact.shape == hidden_states.shape
    torch.testing.assert_close(out_compact, out_legacy, rtol=0, atol=0)
