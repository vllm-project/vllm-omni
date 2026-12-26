# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Regression tests for block modulation on compact condition rows.

``HeliosTransformerBlock`` takes the modulation as compact per-condition rows
plus a ``modulation_indices`` row index per flattened token, rather than a
``[B, S, 6, D]`` tensor expanded over the sequence.  One row serves the
no-history forward; two (history, current) serve a segmented one.  These tests
pin the forward's output shape and the numerical equivalence of the indexed
path with the original per-token calculation, which is computed here from the
expanded layout so that it depends on neither implementation.
"""

import socket

import pytest
import torch
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed import parallel_state

from vllm_omni.diffusion.models.helios.helios_transformer import (
    HeliosTransformerBlock,
    _make_compact_modulation,
)

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

BATCH, SEQ, DIM, HEADS = 2, 6, 32, 4


@pytest.fixture
def model_parallel(monkeypatch):
    """One-rank gloo group plus a platform-agnostic SDPA attention backend."""
    from vllm_omni.diffusion.attention import selector as _attn_selector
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

    cached_get_backend_cls = _attn_selector._cached_get_backend_cls
    log_backend_resolution = _attn_selector._log_backend_resolution
    cached_get_backend_cls.cache_clear()
    log_backend_resolution.cache_clear()
    monkeypatch.setattr(
        _attn_selector,
        "_cached_get_backend_cls",
        lambda *_args, **_kwargs: DiffusionAttentionBackendEnum.TORCH_SDPA.get_class(),
    )

    created_group = False
    if not parallel_state.model_parallel_is_initialized():
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        parallel_state.init_distributed_environment(
            world_size=1, rank=0, local_rank=0, distributed_init_method=f"tcp://127.0.0.1:{port}", backend="gloo"
        )
        with set_current_vllm_config(VllmConfig()):
            parallel_state.ensure_model_parallel_initialized(1, 1)
        created_group = True
    try:
        yield
    finally:
        cached_get_backend_cls.cache_clear()
        log_backend_resolution.cache_clear()
        if created_group:
            parallel_state.destroy_model_parallel()
            parallel_state.destroy_distributed_environment()


def _block() -> HeliosTransformerBlock:
    block = HeliosTransformerBlock(dim=DIM, ffn_dim=64, num_heads=HEADS).eval()
    generator = torch.Generator().manual_seed(11)
    with torch.no_grad():
        for param in block.parameters():
            param.normal_(0, 0.05, generator=generator)
    return block


def _no_history_inputs():
    torch.manual_seed(23)
    hidden_states = torch.randn(BATCH, SEQ, DIM)
    encoder_hidden_states = torch.randn(BATCH, 5, DIM)
    temb_vec = torch.randn(BATCH, 6, DIM)
    return hidden_states, encoder_hidden_states, temb_vec


def _per_token_reference(
    block: HeliosTransformerBlock,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    temb: torch.Tensor,
    original_context_length: int | None,
) -> torch.Tensor:
    """The original per-token block arithmetic over an expanded [B, S, 6, D] temb."""
    shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = (
        block.scale_shift_table.unsqueeze(0) + temb.float()
    ).chunk(6, dim=2)
    shift_msa = shift_msa.squeeze(2)
    scale_msa = scale_msa.squeeze(2)
    gate_msa = gate_msa.squeeze(2)
    c_shift_msa = c_shift_msa.squeeze(2)
    c_scale_msa = c_scale_msa.squeeze(2)
    c_gate_msa = c_gate_msa.squeeze(2)

    ref = (block.norm1(hidden_states.float()) * (1 + scale_msa) + shift_msa).type_as(hidden_states)
    attn_output = block.attn1(ref, None, original_context_length)
    ref = (hidden_states.float() + attn_output * gate_msa).type_as(hidden_states)
    attn_output = block.attn2(block.norm2(ref.float()).type_as(ref), encoder_hidden_states, encoder_key_value=None)
    ref = ref + attn_output
    ff_norm = (block.norm3(ref.float()) * (1 + c_scale_msa) + c_shift_msa).type_as(ref)
    ff_output = block.ffn(ff_norm)
    return (ref.float() + ff_output.float() * c_gate_msa).type_as(ref)


@pytest.mark.cpu
def test_no_history_forward_keeps_token_shape(model_parallel):
    """A no-history forward must return [B, S, D], not [B, 1, S, D]."""
    block = _block()
    hidden_states, encoder_hidden_states, temb_vec = _no_history_inputs()
    assert temb_vec.shape == (BATCH, 6, DIM)
    modulation, indices = _make_compact_modulation(temb_vec, None, SEQ, 0)
    assert modulation.shape == (BATCH, 6, DIM)
    assert indices.shape == (BATCH * SEQ,)

    out = block(
        hidden_states,
        encoder_hidden_states,
        modulation,
        indices,
        rotary_emb=None,
        original_context_length=None,
    )

    assert out.shape == (BATCH, SEQ, DIM)
    assert torch.isfinite(out).all()


@pytest.mark.cpu
def test_no_history_compact_matches_per_token_modulation(model_parallel):
    """One compact row must equal the original per-token calculation."""
    block = _block()
    hidden_states, encoder_hidden_states, temb_vec = _no_history_inputs()
    modulation, indices = _make_compact_modulation(temb_vec, None, SEQ, 0)

    out = block(
        hidden_states,
        encoder_hidden_states,
        modulation,
        indices,
        rotary_emb=None,
        original_context_length=None,
    )

    temb = temb_vec.unsqueeze(1).expand(-1, SEQ, -1, -1)
    ref = _per_token_reference(block, hidden_states, encoder_hidden_states, temb, None)

    assert out.shape == (BATCH, SEQ, DIM)
    torch.testing.assert_close(out, ref, rtol=0, atol=0)


@pytest.mark.cpu
def test_history_segmented_forward_matches_per_token_modulation(model_parallel):
    """Per-segment modulation must equal the original per-token calculation."""
    block = _block()
    torch.manual_seed(31)
    history_len, current_len = 2, 4
    total = history_len + current_len
    hidden_states = torch.randn(BATCH, total, DIM)
    encoder_hidden_states = torch.randn(BATCH, 5, DIM)
    history_vec = torch.randn(BATCH, 6, DIM)
    current_vec = torch.randn(BATCH, 6, DIM)
    assert not torch.allclose(history_vec, current_vec)
    temb = torch.cat(
        (
            history_vec.unsqueeze(1).expand(-1, history_len, -1, -1),
            current_vec.unsqueeze(1).expand(-1, current_len, -1, -1),
        ),
        dim=1,
    )
    assert temb.shape == (BATCH, total, 6, DIM)

    modulation, indices = _make_compact_modulation(current_vec, history_vec, total, history_len)
    assert modulation.shape == (BATCH * 2, 6, DIM)
    assert indices.shape == (BATCH * total,)

    out = block(
        hidden_states,
        encoder_hidden_states,
        modulation,
        indices,
        rotary_emb=None,
        original_context_length=current_len,
    )

    ref = _per_token_reference(block, hidden_states, encoder_hidden_states, temb, current_len)

    assert out.shape == (BATCH, total, DIM)
    torch.testing.assert_close(out, ref, rtol=0, atol=0)
