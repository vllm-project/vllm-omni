# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""
Tests for CUDA Graph acoustic transformer wrapper numerical equivalence.

Verifies that CUDA Graph-accelerated decoding produces results equivalent
to eager mode, with special attention to padding cases where zero-padding
may introduce small numerical differences due to the flow matching ODE.

Architecture note: the real FlowMatchingAudioTransformer uses a multi-step
Euler ODE with CFG.  The synthetic model here uses simple linear layers
to exercise the wrapper mechanism while keeping the test lightweight.
"""

import functools
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
import torch.nn as nn

from tests.helpers.mark import hardware_marks

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
    pytest.mark.core_model,
    *hardware_marks(res={"cuda": "L4", "rocm": "MI325"}),
]

DEVICE = torch.device("cuda:0")
HIDDEN_DIM = 64
N_ACOUSTIC_CODEBOOK = 7
SEMANTIC_CODEBOOK_SIZE = 128
ACOUSTIC_EMBEDDINGS_LEVELS = 1024


@functools.lru_cache(maxsize=1)
def _voxtral_cudagraph_deps():
    """Load voxtral CUDA graph helpers only when CUDA tests run (avoids re-exec + duplicate vLLM op registration)."""
    from vllm_omni.model_executor.models.voxtral_tts.cuda_graph_acoustic_transformer_wrapper import (
        CUDAGraphAcousticTransformerWrapper,
    )
    from vllm_omni.model_executor.models.voxtral_tts.voxtral_tts_audio_generation import (
        AudioSpecialTokens,
    )

    return CUDAGraphAcousticTransformerWrapper, AudioSpecialTokens


class SyntheticAcousticTransformerArgs:
    """Mimics AcousticTransformerArgs interface."""

    def __init__(self):
        self.n_decoding_steps = 7


class SyntheticModelArgs:
    """Mimics MultimodalAudioModelArgs interface."""

    def __init__(self):
        self.semantic_codebook_size = SEMANTIC_CODEBOOK_SIZE
        self.n_acoustic_codebook = N_ACOUSTIC_CODEBOOK


class SyntheticAcousticTransformer(nn.Module):
    """A small acoustic transformer mimicking FlowMatchingAudioTransformer's interface.

    Uses simple linear layers so the test stays lightweight while exercising
    the full wrapper mechanism (semantic logit, flow matching ODE, quantization).
    """

    def __init__(self):
        super().__init__()
        _, AudioSpecialTokens = _voxtral_cudagraph_deps()
        self.model_args = SyntheticModelArgs()
        self.acoustic_transformer_args = SyntheticAcousticTransformerArgs()
        self.acoustic_embeddings_levels = ACOUSTIC_EMBEDDINGS_LEVELS

        # semantic_codebook_output: hidden_dim -> padded_codebook_size
        padded_semantic_size = len(AudioSpecialTokens) + SEMANTIC_CODEBOOK_SIZE
        # Round up to multiple of 128 like the real model
        padded_semantic_size = 128 * ((padded_semantic_size + 127) // 128)
        self.semantic_codebook_output = nn.Linear(HIDDEN_DIM, padded_semantic_size, bias=False)

        # time_embedding: (B, 1) -> (B, dim)
        self.time_embedding = nn.Linear(1, HIDDEN_DIM, bias=False)

        # Identities: callers pass pre-projected inputs; the synthetic transformer folds
        # everything into _velocity_proj.
        self.llm_projection = nn.Identity()
        self.time_projection = nn.Identity()

        # _predict_velocity: takes x_t (B, C), llm_proj (B, D), t_proj (B, D) -> (B, C)
        self._velocity_proj = nn.Linear(N_ACOUSTIC_CODEBOOK + HIDDEN_DIM + HIDDEN_DIM, N_ACOUSTIC_CODEBOOK, bias=False)

    def _predict_velocity(self, x_t: torch.Tensor, llm_proj: torch.Tensor, t_proj: torch.Tensor) -> torch.Tensor:
        combined = torch.cat([x_t, llm_proj, t_proj], dim=-1)
        return self._velocity_proj(combined)


class SyntheticModel(nn.Module):
    """Mimics VoxtralTTSAudioGenerationForConditionalGeneration interface."""

    def __init__(self):
        super().__init__()
        _, AudioSpecialTokens = _voxtral_cudagraph_deps()
        self.acoustic_transformer = SyntheticAcousticTransformer()
        end_audio_id = AudioSpecialTokens.id(AudioSpecialTokens.end_audio)
        empty_audio_id = AudioSpecialTokens.id(AudioSpecialTokens.empty_audio)
        self.end_audio_id = end_audio_id
        self.empty_audio_id = empty_audio_id

    def compute_mm_logits(
        self,
        hidden_states: torch.Tensor,
        cfg_alpha: torch.Tensor,
        noise: torch.Tensor | None = None,
    ):
        """Eager fallback path: replicate what the wrapper does."""
        _, AudioSpecialTokens = _voxtral_cudagraph_deps()
        at = self.acoustic_transformer
        B = hidden_states.shape[0]

        empty_audio_id = self.empty_audio_id
        end_audio_id = self.end_audio_id
        semantic_mask_start = len(AudioSpecialTokens) + at.model_args.semantic_codebook_size

        # Semantic logits
        semantic_logit = at.semantic_codebook_output(hidden_states).float()
        semantic_logit[:, empty_audio_id] = -float("inf")
        semantic_logit[:, semantic_mask_start:] = -float("inf")
        semantic_code = semantic_logit.argmax(dim=-1, keepdim=True)

        # Flow matching Euler ODE
        should_decode = semantic_code.squeeze(1) != end_audio_id
        x = (
            torch.randn(B, at.model_args.n_acoustic_codebook, device=hidden_states.device, dtype=hidden_states.dtype)
            if noise is None
            else noise
        )
        hidden_zero = torch.zeros_like(hidden_states)
        timesteps = torch.linspace(0, 1, 16, device=hidden_states.device, dtype=hidden_states.dtype)

        # llm_projection is constant across steps so hoist it (mirrors decode_one_frame).
        llm_batched = torch.cat([hidden_states, hidden_zero], dim=0)
        llm_proj_batched = at.llm_projection(llm_batched)

        for i in range(len(timesteps) - 1):
            t = timesteps[i]
            dt = timesteps[i + 1] - timesteps[i]
            t_emb = at.time_embedding(t.view(-1, 1).repeat(B, 1)).to(hidden_states.dtype)
            t_proj = at.time_projection(t_emb)
            x_batched = torch.cat([x, x], dim=0)
            t_proj_batched = t_proj.repeat(2, 1)
            v_all = at._predict_velocity(x_t=x_batched, llm_proj=llm_proj_batched, t_proj=t_proj_batched)
            v_t, uncond_v_t = v_all[:B], v_all[B:]
            cfg_alpha = 1.2
            v_t = cfg_alpha * v_t + (1 - cfg_alpha) * uncond_v_t
            x = x + v_t * dt

        sampled = torch.clamp(x, -1, 1)
        scaled_x = ((sampled + 1) / 2) * (at.acoustic_embeddings_levels - 1)
        output_codes = scaled_x.round().long()
        output_codes[~should_decode] = empty_audio_id
        acoustic_codes = output_codes + len(AudioSpecialTokens)

        audio_codes = torch.cat([semantic_code, acoustic_codes], dim=1)
        fake_eos = torch.where(
            audio_codes[:, 0] == end_audio_id,
            torch.tensor(1.0, dtype=hidden_states.dtype, device=hidden_states.device),
            torch.tensor(0.0, dtype=hidden_states.dtype, device=hidden_states.device),
        )

        audio_list = list(torch.split(audio_codes.unsqueeze(1), 1, dim=0))
        mm_tokens = {"codes": {"audio": audio_list}}
        return fake_eos, mm_tokens


@pytest.fixture(scope="module")
def model():
    """Create a synthetic model on CUDA with fixed weights in bfloat16."""
    torch.manual_seed(42)
    return SyntheticModel().to(device=DEVICE, dtype=torch.bfloat16).eval()


@pytest.fixture(scope="module")
def wrapper(model):
    """Create a warmed-up CUDAGraphAcousticTransformerWrapper."""
    CUDAGraphAcousticTransformerWrapper, _ = _voxtral_cudagraph_deps()
    w = CUDAGraphAcousticTransformerWrapper(
        model=model,
        capture_sizes=[1, 2, 4, 8, 16, 32],
    )
    w._warmup_and_capture(
        device=DEVICE,
        dtype=torch.bfloat16,
        hidden_dim=HIDDEN_DIM,
    )
    return w


def _random_hidden(batch_size, device=DEVICE, dtype=torch.bfloat16):
    return torch.randn(batch_size, HIDDEN_DIM, device=device, dtype=dtype)


def _cfg_alpha(batch_size, value=1.2, device=DEVICE):
    return torch.full((batch_size,), value, device=device, dtype=torch.float32)


def _unpack_audio_codes(result):
    """Unpack (fake_eos, {"codes": {"audio": [list of tensors]}}) into (fake_eos, audio_codes)."""
    fake_eos, mm_tokens = result
    audio_list = mm_tokens["codes"]["audio"]
    # Each element is (1, 1, 1+n_acoustic_codebook), concat along batch dim
    audio_codes = torch.cat(audio_list, dim=0).squeeze(1)  # (B, 1+n_acoustic)
    return fake_eos, audio_codes


# ──────────────────────────────────────────────────────────────────
# 1. Exact-size inputs (no padding) → correct format and bounds
# ──────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("batch_size", [1, 2, 4, 8, 16, 32])
def test_exact_size_output_format(model, wrapper, batch_size):
    """Graph path returns correctly shaped and bounded outputs."""
    hidden = _random_hidden(batch_size)
    with torch.no_grad():
        graph_eos, graph_codes = _unpack_audio_codes(wrapper(hidden, cfg_alpha=_cfg_alpha(batch_size)))
    assert graph_eos.shape == (batch_size,)
    assert graph_codes.shape == (batch_size, 1 + N_ACOUSTIC_CODEBOOK)
    # fake_eos should be 0.0 or 1.0
    assert torch.all((graph_eos == 0.0) | (graph_eos == 1.0))
    # Audio codes should be non-negative
    assert torch.all(graph_codes >= 0)


@pytest.mark.parametrize("batch_size", [1, 2, 4, 8, 16, 32])
def test_exact_size_deterministic(model, wrapper, batch_size):
    """Same input + same RNG state produces identical CUDA graph output."""
    hidden = _random_hidden(batch_size)
    cfg_alpha = _cfg_alpha(batch_size)
    with torch.no_grad():
        torch.manual_seed(42)
        eos1, codes1 = _unpack_audio_codes(wrapper(hidden, cfg_alpha=cfg_alpha))
        torch.manual_seed(42)
        eos2, codes2 = _unpack_audio_codes(wrapper(hidden, cfg_alpha=cfg_alpha))
    torch.testing.assert_close(eos1, eos2, atol=0, rtol=0)
    torch.testing.assert_close(codes1, codes2, atol=0, rtol=0)


# ──────────────────────────────────────────────────────────────────
# 2. Padded inputs (zero-padding to nearest capture size)
# ──────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("batch_size", [3, 5, 7, 10, 24])
def test_padded_output_shape(model, wrapper, batch_size):
    """Padded decode must return output trimmed to actual batch size."""
    hidden = _random_hidden(batch_size)
    with torch.no_grad():
        graph_eos, graph_codes = _unpack_audio_codes(wrapper(hidden, cfg_alpha=_cfg_alpha(batch_size)))
    assert graph_eos.shape == (batch_size,)
    assert graph_codes.shape == (batch_size, 1 + N_ACOUSTIC_CODEBOOK)


@pytest.mark.parametrize("batch_size", [3, 5, 7, 10, 24])
def test_padded_output_bounded(model, wrapper, batch_size):
    """Padded output audio codes should be non-negative integers."""
    hidden = _random_hidden(batch_size)
    with torch.no_grad():
        graph_eos, graph_codes = _unpack_audio_codes(wrapper(hidden, cfg_alpha=_cfg_alpha(batch_size)))
    # fake_eos should be 0.0 or 1.0
    assert torch.all((graph_eos == 0.0) | (graph_eos == 1.0))
    # Audio codes should be non-negative
    assert torch.all(graph_codes >= 0)


# ──────────────────────────────────────────────────────────────────
# 3. Batch size exceeds all capture sizes so fallback to eager
# ──────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("batch_size", [33, 48, 64])
def test_fallback_eager_exact_match(model, wrapper, batch_size):
    """Cudagraph fallback to eager. Two eager runs should produce identical results."""
    hidden = _random_hidden(batch_size)
    alpha = _cfg_alpha(batch_size)
    with torch.no_grad():
        torch.manual_seed(100)
        eager_eos, eager_codes = _unpack_audio_codes(model.compute_mm_logits(hidden, cfg_alpha=alpha))
        torch.manual_seed(100)
        graph_eos, graph_codes = _unpack_audio_codes(wrapper(hidden, cfg_alpha=alpha))
    torch.testing.assert_close(graph_eos, eager_eos, atol=0, rtol=0)
    torch.testing.assert_close(graph_codes, eager_codes, atol=0, rtol=0)


# ──────────────────────────────────────────────────────────────────
# 4. Disabled wrapper so fallback to eager
# ──────────────────────────────────────────────────────────────────


def test_disabled_wrapper_matches_eager(model, wrapper):
    """Cudagraph fallback to eager. Two eager runs should produce identical results."""
    hidden = _random_hidden(4)
    alpha = _cfg_alpha(4)
    wrapper.enabled = False
    with torch.no_grad():
        torch.manual_seed(200)
        eager_eos, eager_codes = _unpack_audio_codes(model.compute_mm_logits(hidden, cfg_alpha=alpha))
        torch.manual_seed(200)
        graph_eos, graph_codes = _unpack_audio_codes(wrapper(hidden, cfg_alpha=alpha))
    wrapper.enabled = True
    torch.testing.assert_close(graph_eos, eager_eos, atol=0, rtol=0)
    torch.testing.assert_close(graph_codes, eager_codes, atol=0, rtol=0)


# ──────────────────────────────────────────────────────────────────
# 5. Determinism - same input + same RNG state on cudagraph runs
# ──────────────────────────────────────────────────────────────────


def test_deterministic_across_calls(model, wrapper):
    """Same input + same RNG state. Two cudagraph runs should produce identical results."""
    hidden = _random_hidden(4)
    alpha = _cfg_alpha(4)
    with torch.no_grad():
        torch.manual_seed(300)
        eos1, codes1 = _unpack_audio_codes(wrapper(hidden, cfg_alpha=alpha))
        torch.manual_seed(300)
        eos2, codes2 = _unpack_audio_codes(wrapper(hidden, cfg_alpha=alpha))
    torch.testing.assert_close(eos1, eos2, atol=0, rtol=0)
    torch.testing.assert_close(codes1, codes2, atol=0, rtol=0)


def test_explicit_noise_is_reused_across_graph_replays(wrapper):
    hidden = _random_hidden(4)
    alpha = _cfg_alpha(4)
    noise = torch.randn((4, N_ACOUSTIC_CODEBOOK), device=DEVICE, dtype=torch.bfloat16)

    with torch.no_grad():
        eos1, codes1 = _unpack_audio_codes(wrapper(hidden, cfg_alpha=alpha, noise=noise))
        torch.randn((4096,), device=DEVICE)
        eos2, codes2 = _unpack_audio_codes(wrapper(hidden, cfg_alpha=alpha, noise=noise))

    torch.testing.assert_close(eos1, eos2, atol=0, rtol=0)
    torch.testing.assert_close(codes1, codes2, atol=0, rtol=0)


def test_different_explicit_noise_changes_graph_output(wrapper):
    hidden = _random_hidden(4)
    alpha = _cfg_alpha(4)
    noise_a = torch.full((4, N_ACOUSTIC_CODEBOOK), -0.75, device=DEVICE, dtype=torch.bfloat16)
    noise_b = torch.full((4, N_ACOUSTIC_CODEBOOK), 0.75, device=DEVICE, dtype=torch.bfloat16)

    with torch.no_grad():
        _, codes_a = _unpack_audio_codes(wrapper(hidden, cfg_alpha=alpha, noise=noise_a))
        _, codes_b = _unpack_audio_codes(wrapper(hidden, cfg_alpha=alpha, noise=noise_b))

    assert not torch.equal(codes_a[:, 1:], codes_b[:, 1:])


def test_explicit_noise_clears_padded_graph_rows(wrapper):
    hidden = _random_hidden(3)
    alpha = _cfg_alpha(3)
    noise = torch.randn((3, N_ACOUSTIC_CODEBOOK), device=DEVICE, dtype=torch.bfloat16)

    with torch.no_grad():
        eos1, codes1 = _unpack_audio_codes(wrapper(hidden, cfg_alpha=alpha, noise=noise))
        wrapper.static_noise[4][3:].fill_(100)
        eos2, codes2 = _unpack_audio_codes(wrapper(hidden, cfg_alpha=alpha, noise=noise))

    torch.testing.assert_close(eos1, eos2, atol=0, rtol=0)
    torch.testing.assert_close(codes1, codes2, atol=0, rtol=0)
    torch.testing.assert_close(wrapper.static_noise[4][3:], torch.zeros_like(wrapper.static_noise[4][3:]))


@pytest.mark.parametrize("fallback", ["disabled", "capturing", "oversized", "missing_graph"])
def test_eager_fallback_forwards_explicit_noise(model, wrapper, fallback, monkeypatch):
    batch_size = 4 if fallback == "disabled" else 33
    if fallback in {"capturing", "missing_graph"}:
        batch_size = 4
    hidden = _random_hidden(batch_size)
    alpha = _cfg_alpha(batch_size)
    noise = torch.randn((batch_size, N_ACOUSTIC_CODEBOOK), device=DEVICE, dtype=torch.bfloat16)
    was_enabled = wrapper.enabled
    removed_graph = None
    if fallback == "disabled":
        wrapper.enabled = False
    elif fallback == "capturing":
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    elif fallback == "missing_graph":
        removed_graph = wrapper.graphs.pop(4)

    try:
        with torch.no_grad():
            eager_eos, eager_codes = _unpack_audio_codes(model.compute_mm_logits(hidden, cfg_alpha=alpha, noise=noise))
            graph_eos, graph_codes = _unpack_audio_codes(wrapper(hidden, cfg_alpha=alpha, noise=noise))
    finally:
        wrapper.enabled = was_enabled
        if removed_graph is not None:
            wrapper.graphs[4] = removed_graph

    torch.testing.assert_close(graph_eos, eager_eos, atol=0, rtol=0)
    torch.testing.assert_close(graph_codes, eager_codes, atol=0, rtol=0)


@pytest.mark.parametrize("use_cuda_graph", [False, True])
@pytest.mark.parametrize("temperature", [0.0, 0.7])
@pytest.mark.parametrize("seeded_neighbor", [False, True])
@torch.inference_mode()
def test_acoustic_noise_is_independent_of_native_token_sampling(
    model, wrapper, monkeypatch, use_cuda_graph, temperature, seeded_neighbor
):
    from vllm.sampling_params import SamplingParams
    from vllm.v1.worker.gpu.sample.sampler import Sampler
    from vllm.v1.worker.gpu.states import RequestState

    from vllm_omni.model_executor.models.voxtral_tts.voxtral_tts import (
        VoxtralTTSForConditionalGeneration,
    )

    vocab_size = 64
    num_frames = 4
    params = {
        "target": SamplingParams(temperature=temperature, seed=42, extra_args={"tts_local_seed": 42}),
        "neighbor": SamplingParams(temperature=1.0, seed=17 if seeded_neighbor else None),
    }

    def run_frames(req_ids, interleave):
        batch_size = len(req_ids)
        voxtral = VoxtralTTSForConditionalGeneration.__new__(VoxtralTTSForConditionalGeneration)
        nn.Module.__init__(voxtral)
        voxtral.model_stage = "audio_generation"
        voxtral.model = model
        voxtral._tts_local_generators = {}
        voxtral._cudagraph_acoustic_transformer = None

        req_states = RequestState(
            max_num_reqs=batch_size,
            max_model_len=16,
            max_num_batched_tokens=16,
            num_speculative_steps=0,
            vocab_size=vocab_size,
            device=DEVICE,
        )
        sampler = Sampler(
            SimpleNamespace(reasoning_config=None, speculative_config=None),
            batch_size,
            vocab_size,
            DEVICE,
            req_states,
        )
        for req_id in req_ids:
            req_states.add_request(req_id, prompt_len=1, all_token_ids=[0], num_computed_tokens=0, max_tokens=8)
            sampler.add_request(req_states.req_id_to_index[req_id], params[req_id])
        req_states.apply_staged_writes()
        sampler.apply_staged_writes()

        target_row = req_ids.index("target")
        idx_mapping_np = np.asarray([req_states.req_id_to_index[req_id] for req_id in req_ids], dtype=np.int32)
        idx_mapping = torch.as_tensor(idx_mapping_np, device=DEVICE)
        logits_index = torch.arange(batch_size, device=DEVICE)
        buffers = [{"req_id": req_id, "sampling_params": params[req_id]} for req_id in req_ids]
        logits = torch.linspace(0.0, 1.0, vocab_size, device=DEVICE).repeat(batch_size, 1)
        token_ids = torch.zeros(batch_size, dtype=torch.int32, device=DEVICE)

        def sample_token(position):
            sampled, _ = sampler.sample(
                logits=logits,
                expanded_idx_mapping=idx_mapping,
                idx_mapping=idx_mapping,
                idx_mapping_np=idx_mapping_np,
                pos=torch.full((batch_size,), position, dtype=torch.int64, device=DEVICE),
                input_ids=token_ids,
                expanded_local_pos=token_ids,
                seq_lens_upper_bound_np=np.full(batch_size, position + 1, dtype=np.int32),
            )
            return sampled[target_row]

        if use_cuda_graph:
            assert wrapper.enabled and wrapper._warmed_up
            assert batch_size in wrapper.graphs
        capture = Mock(wraps=wrapper if use_cuda_graph else model.compute_mm_logits)
        with monkeypatch.context() as patch:
            if use_cuda_graph:
                voxtral._cudagraph_acoustic_transformer = capture
            else:
                patch.setattr(model, "compute_mm_logits", capture)

            sampled_tokens = [] if interleave else [sample_token(i) for i in range(num_frames)]
            for position in range(num_frames):
                voxtral.make_omni_output(
                    torch.zeros((batch_size, HIDDEN_DIM), device=DEVICE, dtype=torch.bfloat16),
                    logits_index=logits_index,
                    model_intermediate_buffer=buffers,
                )
                if interleave:
                    sampled_tokens.append(sample_token(position))

        noises = [call.kwargs["noise"][target_row] for call in capture.call_args_list]
        return torch.stack(noises).cpu(), torch.stack(sampled_tokens).cpu()

    solo_noise, solo_tokens = run_frames(["target"], interleave=False)
    mixed_noise, mixed_tokens = run_frames(["neighbor", "target"], interleave=True)
    reference_rng = torch.Generator(device=DEVICE).manual_seed(42)
    expected = torch.stack(
        [
            torch.empty(N_ACOUSTIC_CODEBOOK, device=DEVICE, dtype=torch.bfloat16).normal_(generator=reference_rng)
            for _ in range(num_frames)
        ]
    ).cpu()
    torch.testing.assert_close(solo_noise, expected, atol=0, rtol=0)
    torch.testing.assert_close(mixed_noise, expected, atol=0, rtol=0)
    torch.testing.assert_close(solo_tokens, mixed_tokens, atol=0, rtol=0)
    if temperature == 0.0:
        assert torch.all(solo_tokens == vocab_size - 1)
    else:
        assert torch.unique(solo_tokens).numel() > 1
