# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CUDA zero-host-sync, parity, BF16, and CUDA Graph tests for ISTFT callers."""

from __future__ import annotations

from contextlib import contextmanager

import pytest
import torch

from tests.helpers.mark import hardware_marks
from tests.model_executor.models.common.test_istft import fold_same_reference
from vllm_omni.model_executor.models.common.istft import retain_istft_tensors
from vllm_omni.platforms.interface import pause_gc_during_capture

pytestmark = [
    pytest.mark.core_model,
    *hardware_marks(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1),
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
]


@contextmanager
def _no_host_sync():
    previous = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        yield
    finally:
        torch.cuda.set_sync_debug_mode(previous)


def _make_small_mimo_tokenizer(seed: int):
    from vllm_omni.model_executor.models.mimo_audio.config_mimo_audio import MiMoAudioTokenizerConfig
    from vllm_omni.model_executor.models.mimo_audio.modeling_audio_tokenizer import MiMoAudioTokenizer

    torch.manual_seed(seed)
    cfg = MiMoAudioTokenizerConfig(
        d_model=64,
        encoder_layers=1,
        encoder_attention_heads=2,
        encoder_ffn_dim=128,
        decoder_layers=1,
        decoder_attention_heads=2,
        decoder_ffn_dim=128,
        vocoder_dim=64,
        vocoder_intermediate_dim=128,
        vocoder_num_layers=1,
        vocoder_attention_heads=2,
        num_quantizers=1,
        codebook_size=[64],
    )
    return MiMoAudioTokenizer(cfg).cuda().bfloat16().eval()


def _build_mimo_reference_mask(tokenizer, code_len: int, device: torch.device) -> torch.Tensor:
    from vllm_omni.model_executor.models.mimo_audio.modeling_audio_tokenizer import TransformerVocos

    voc_len = tokenizer._compute_vocoder_seq_len(code_len)
    model_dtype = next(tokenizer.parameters()).dtype
    return TransformerVocos.build_vocoder_attn_mask(
        voc_len,
        voc_len,
        tuple(tokenizer.config.vocoder_attn_window_size),
        device,
        model_dtype,
    )


def test_ace_music_istft_sync_free_and_cudagraph_on_cuda() -> None:
    from vllm_omni.model_executor.models.ace_music_flash.audio_decoder import istft_center_true

    torch.manual_seed(0)
    n_fft, hop, frames = 4096, 480, 512
    orig_len = 128 * 1920
    window = torch.hann_window(n_fft, device="cuda")
    spec_a = torch.randn(2, n_fft // 2 + 1, frames, device="cuda", dtype=torch.complex64)
    spec_b = torch.randn(2, n_fft // 2 + 1, frames, device="cuda", dtype=torch.complex64)
    expected_a = torch.istft(
        spec_a, n_fft=n_fft, hop_length=hop, win_length=n_fft, window=window, center=True, length=orig_len + hop // 2
    )[:, :orig_len]
    expected_b = torch.istft(
        spec_b, n_fft=n_fft, hop_length=hop, win_length=n_fft, window=window, center=True, length=orig_len + hop // 2
    )[:, :orig_len]

    # Warmup builds the cached envelope once.
    istft_center_true(spec_a, n_fft, hop, n_fft, window, orig_len)
    with _no_host_sync():
        actual = istft_center_true(spec_a, n_fft, hop, n_fft, window, orig_len)
    assert torch.equal(actual, expected_a)

    spec_buf = spec_a.clone()
    graph = torch.cuda.CUDAGraph()
    try:
        with pause_gc_during_capture(), retain_istft_tensors() as _retained:
            with torch.cuda.graph(graph):
                captured = istft_center_true(spec_buf, n_fft, hop, n_fft, window, orig_len)
        graph.replay()
        assert torch.equal(captured, expected_a)

        spec_buf.copy_(spec_b)
        graph.replay()
        assert torch.equal(captured, expected_b)
    finally:
        torch.accelerator.synchronize()
        graph.reset()


def test_ear_tts_spec_to_wav_sync_free_and_cudagraph_on_cuda() -> None:
    from vllm_omni.model_executor.models.nemotron_voicechat.nemo_vendored.ear_tts_vae_codec import spec_to_wav

    torch.manual_seed(1)
    n_fft, hop, frames = 1024, 256, 37
    window = torch.hann_window(n_fft, device="cuda")
    spec = torch.randn(2, n_fft // 2 + 1, frames, device="cuda", dtype=torch.complex64)
    expected = fold_same_reference(spec, n_fft, hop, n_fft, window, constrain_value_range=True)

    spec_to_wav(spec, n_fft, hop, n_fft, constrain_value_range=True)
    with _no_host_sync():
        actual = spec_to_wav(spec, n_fft, hop, n_fft, constrain_value_range=True)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)

    # Window eviction test: capture input A, apply 65-window cache pressure and allocator reuse,
    # then copy a distinct input B into the captured buffer and verify replay against a clean reference.
    win_small = torch.hann_window(32, device="cuda")
    spec_a = torch.randn(1, 17, 16, device="cuda", dtype=torch.complex64)
    spec_b = torch.randn(1, 17, 16, device="cuda", dtype=torch.complex64)
    expected_a = fold_same_reference(spec_a, 32, 8, 32, win_small, constrain_value_range=True)
    expected_b = fold_same_reference(spec_b, 32, 8, 32, win_small, constrain_value_range=True)

    _ = spec_to_wav(spec_a, 32, 8, 32, constrain_value_range=True)
    spec_buf = spec_a.clone()
    graph = torch.cuda.CUDAGraph()
    try:
        with pause_gc_during_capture(), retain_istft_tensors() as _retained:
            with torch.cuda.graph(graph):
                captured = spec_to_wav(spec_buf, 32, 8, 32, constrain_value_range=True)
        graph.replay()
        torch.testing.assert_close(captured, expected_a, atol=1e-6, rtol=1e-5)

        for win_len in range(36, 296, 4):
            other_spec = torch.randn(1, win_len // 2 + 1, 16, device="cuda", dtype=torch.complex64)
            _ = spec_to_wav(other_spec, win_len, win_len // 4, win_len, constrain_value_range=True)
        _ = [torch.zeros(32, device="cuda", dtype=torch.float32) for _ in range(1024)]

        spec_buf.copy_(spec_b)
        graph.replay()
        torch.testing.assert_close(captured, expected_b, atol=1e-6, rtol=1e-5)
    finally:
        torch.accelerator.synchronize()
        graph.reset()


@pytest.mark.parametrize("padding", ["same", "center"])
def test_mimo_istft_sync_free_and_cudagraph_on_cuda(padding: str) -> None:
    from vllm_omni.model_executor.models.mimo_audio.modeling_audio_tokenizer import ISTFT

    torch.manual_seed(2)
    istft = ISTFT(n_fft=1024, hop_length=256, win_length=1024, padding=padding).to("cuda")
    spec_a = torch.randn(2, 513, 33, device="cuda", dtype=torch.complex64)
    spec_b = torch.randn(2, 513, 33, device="cuda", dtype=torch.complex64)
    if padding == "same":
        ref_a = fold_same_reference(spec_a, 1024, 256, 1024, istft.window)
        ref_b = fold_same_reference(spec_b, 1024, 256, 1024, istft.window)
    else:
        ref_a = torch.istft(spec_a, 1024, 256, 1024, istft.window, center=True)
        ref_b = torch.istft(spec_b, 1024, 256, 1024, istft.window, center=True)

    _ = istft(spec_a)
    with _no_host_sync():
        actual = istft(spec_a)
    torch.testing.assert_close(actual, ref_a, atol=1e-6, rtol=1e-5)

    # Warm both padding modes before capture so capture hits the eager cache and eviction exercises retention.
    istft_cg = ISTFT(n_fft=1024, hop_length=256, win_length=1024, padding=padding).to("cuda")
    _ = istft_cg.forward_fixed(spec_a)
    spec_buf = spec_a.clone()
    graph = torch.cuda.CUDAGraph()
    try:
        with pause_gc_during_capture(), retain_istft_tensors() as _retained:
            with torch.cuda.graph(graph):
                captured = istft_cg.forward_fixed(spec_buf)
        graph.replay()
        torch.testing.assert_close(captured, ref_a, atol=1e-6, rtol=1e-5)

        for other_frames in range(34, 100):
            other_spec = torch.randn(1, 513, other_frames, device="cuda", dtype=torch.complex64)
            _ = istft_cg.forward_fixed(other_spec)
        _ = torch.empty(1024 * 1024, device="cuda", dtype=torch.float32).fill_(123.0)

        spec_buf.copy_(spec_b)
        graph.replay()
        torch.testing.assert_close(captured, ref_b, atol=1e-6, rtol=1e-5)
    finally:
        torch.accelerator.synchronize()
        graph.reset()


@pytest.mark.skipif(torch.version.hip is not None, reason="ROCm rocFFT requires eager warmup before graph capture")
def test_mimo_cold_cudagraph_capture_does_not_poison_eager_cache_on_cuda() -> None:
    from vllm_omni.model_executor.models.mimo_audio.modeling_audio_tokenizer import ISTFT

    torch.manual_seed(6)
    spec_a = torch.randn(1, 513, 33, device="cuda", dtype=torch.complex64)
    spec_b = torch.randn(1, 513, 33, device="cuda", dtype=torch.complex64)
    istft_cold = ISTFT(n_fft=1024, hop_length=240, win_length=1024, padding="same").to("cuda")
    expected_a = fold_same_reference(spec_a, 1024, 240, 1024, istft_cold.window)
    expected_b = fold_same_reference(spec_b, 1024, 240, 1024, istft_cold.window)

    # Capture cold on a fresh instance without warming it first.
    spec_buf = spec_a.clone()
    graph = torch.cuda.CUDAGraph()
    try:
        with pause_gc_during_capture(), retain_istft_tensors() as _retained:
            with torch.cuda.graph(graph):
                captured = istft_cold.forward_fixed(spec_buf)

        # Eager call before the first replay must not read uninitialized graph-captured storage.
        eager_before_replay = istft_cold.forward_fixed(spec_a)
        assert torch.isfinite(eager_before_replay).all()
        assert torch.equal(eager_before_replay, expected_a)

        graph.replay()
        assert torch.equal(captured, expected_a)

        spec_buf.copy_(spec_b)
        graph.replay()
        assert torch.equal(captured, expected_b)

        eager_after_replay = istft_cold.forward_fixed(spec_b)
        assert torch.equal(eager_after_replay, expected_b)
    finally:
        torch.accelerator.synchronize()
        graph.reset()


def test_mimo_istft_bf16_bitwise_parity_on_cuda() -> None:
    from vllm_omni.model_executor.models.mimo_audio.modeling_audio_tokenizer import ISTFT

    torch.manual_seed(2)
    istft = ISTFT(n_fft=1024, hop_length=240, win_length=1024, padding="same").cuda().bfloat16().eval()
    spec = torch.randn(1, 513, 128, device="cuda", dtype=torch.complex64)
    expected = fold_same_reference(spec, 1024, 240, 1024, istft.window)

    with torch.no_grad():
        actual_fwd = istft(spec)
        actual_fixed = istft.forward_fixed(spec)

    assert torch.equal(actual_fwd, expected)
    assert torch.equal(actual_fixed, expected)


def test_mimo_istft_head_bf16_parity_on_cuda() -> None:
    from vllm_omni.model_executor.models.mimo_audio.modeling_audio_tokenizer import ISTFTHead

    torch.manual_seed(2)
    head = ISTFTHead(512, 1024, 240).cuda().bfloat16().eval()
    hidden = torch.randn(1, 128, 512, device="cuda", dtype=torch.bfloat16)

    with torch.no_grad():
        actual_fwd = head(hidden)
        actual_fixed = head.forward_fixed(hidden)

        proj = head.out(hidden).transpose(1, 2)
        mag, phase = proj.chunk(2, dim=1)
        mag = torch.exp(mag).clip(max=1e2)
        cos_p, sin_p = torch.cos(phase), torch.sin(phase)
        spec = mag.float() * (cos_p.float() + 1j * sin_p.float())
        expected = fold_same_reference(spec, 1024, 240, 1024, head.istft.window).to(cos_p.dtype)

    assert torch.equal(actual_fwd, expected)
    assert torch.equal(actual_fixed, expected)


def test_cuda_window_address_reuse_does_not_return_stale_envelope() -> None:
    from vllm_omni.model_executor.models.ace_music_flash.audio_decoder import istft_center_true

    torch.manual_seed(5)
    n_fft, hop, frames = 4096, 480, 16
    orig_len = frames * hop
    spec = torch.randn(1, n_fft // 2 + 1, frames, device="cuda", dtype=torch.complex64)

    hann = torch.hann_window(n_fft, device="cuda")
    _ = istft_center_true(spec, n_fft, hop, n_fft, hann, orig_len)
    del hann

    rect = torch.ones(n_fft, device="cuda")
    expected = torch.istft(
        spec, n_fft=n_fft, hop_length=hop, win_length=n_fft, window=rect, center=True, length=orig_len + hop // 2
    )[:, :orig_len]
    actual = istft_center_true(spec, n_fft, hop, n_fft, rect, orig_len)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)


def test_ear_tts_failed_capture_does_not_pollute_window_cache_on_cuda() -> None:
    from vllm_omni.model_executor.models.nemotron_voicechat.nemo_vendored.ear_tts_vae_codec import spec_to_wav

    # Use a window length disjoint from all other tests so this test starts cold without touching private caches.
    n_fft, hop, frames = 300, 75, 16
    torch.manual_seed(7)
    spec = torch.randn(1, n_fft // 2 + 1, frames, device="cuda", dtype=torch.complex64)
    # Warm only the cuFFT plan before attempting a cold capture.
    _ = torch.fft.irfft(spec, n=n_fft, dim=-2, norm="backward")
    torch.accelerator.synchronize()

    graph = torch.cuda.CUDAGraph()
    try:
        with pytest.raises((RuntimeError, torch.AcceleratorError), match="capture|abort"):
            with pause_gc_during_capture(), torch.cuda.graph(graph):
                _ = spec_to_wav(spec, n_fft, hop, n_fft, constrain_value_range=True)
                raise RuntimeError("abort capture before replay")
    finally:
        torch.accelerator.synchronize()
        graph.reset()

    # Eager retry without clearing any caches must succeed and match a clean reference.
    actual = spec_to_wav(spec, n_fft, hop, n_fft, constrain_value_range=True)
    assert torch.isfinite(actual).all()
    expected = fold_same_reference(
        spec, n_fft, hop, n_fft, torch.hann_window(n_fft, device="cuda"), constrain_value_range=True
    )
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)


@torch.no_grad()
def test_mimo_cudagraph_wrapper_preserves_graphs_on_unrelated_partial_load() -> None:
    from vllm_omni.model_executor.models.mimo_audio.cuda_graph_decoder_wrapper import CUDAGraphMiMoDecoderWrapper

    tokenizer = _make_small_mimo_tokenizer(seed=8)
    device = torch.device("cuda")
    codes = torch.randint(0, 64, (1, 16), device=device, dtype=torch.long)

    wrapper = CUDAGraphMiMoDecoderWrapper(tokenizer, enabled=True, capture_sizes=[16])
    wrapper.warmup(device)
    assert wrapper.is_ready

    # Partial load omitting the ISTFT window must keep graphs ready and accurate without re-warming.
    unrelated_weight = tokenizer.decoder.layer_norm.weight.clone()
    tokenizer.load_state_dict({"decoder.layer_norm.weight": unrelated_weight}, strict=False)

    actual = wrapper.decode(codes)
    ref_mask = _build_mimo_reference_mask(tokenizer, 16, device)
    expected = tokenizer.decode_fixed(codes, 16, vocoder_attn_mask=ref_mask)
    assert torch.equal(actual, expected)
    assert wrapper.is_ready
    wrapper.invalidate_graphs()


@torch.no_grad()
def test_mimo_cudagraph_wrapper_invalidates_on_window_reload_on_cuda() -> None:
    from vllm_omni.model_executor.models.mimo_audio.cuda_graph_decoder_wrapper import CUDAGraphMiMoDecoderWrapper

    tokenizer = _make_small_mimo_tokenizer(seed=9)
    device = torch.device("cuda")
    codes = torch.randint(0, 64, (1, 16), device=device, dtype=torch.long)

    wrapper = CUDAGraphMiMoDecoderWrapper(tokenizer, enabled=True, capture_sizes=[16])
    wrapper.warmup(device)
    assert wrapper.is_ready

    initial_mask = _build_mimo_reference_mask(tokenizer, 16, device)
    assert torch.equal(wrapper.decode(codes), tokenizer.decode_fixed(codes, 16, vocoder_attn_mask=initial_mask))

    # Reload the ISTFT window and verify eager worker fallback releases stale graphs immediately.
    ones_window = torch.ones(tokenizer.config.window_size, device=device, dtype=torch.bfloat16)
    tokenizer.load_state_dict({"decoder.vocoder.head.istft.window": ones_window}, strict=False)
    assert not wrapper.is_ready
    assert not wrapper.graphs
    assert not wrapper.retained_istft_tensors
    assert torch.equal(wrapper.decode(codes), tokenizer.decode(codes))

    # Recapture on the existing wrapper and compare against an independent reference mask.
    wrapper.warmup(device)
    assert wrapper.is_ready
    recaptured_mask = _build_mimo_reference_mask(tokenizer, 16, device)
    assert torch.equal(wrapper.decode(codes), tokenizer.decode_fixed(codes, 16, vocoder_attn_mask=recaptured_mask))

    # Direct in-place window mutation (outside load_state_dict) must also invalidate on the first decode().
    hann_window = torch.hann_window(tokenizer.config.window_size, device=device, dtype=torch.bfloat16)
    tokenizer.decoder.vocoder.head.istft.window.copy_(hann_window)
    after_mutate_out = wrapper.decode(codes)
    assert torch.equal(after_mutate_out, tokenizer.decode(codes))
    assert not wrapper.is_ready


@torch.no_grad()
def test_mimo_cudagraph_wrapper_survives_istft_cache_eviction_on_cuda() -> None:
    from vllm_omni.model_executor.models.mimo_audio.cuda_graph_decoder_wrapper import CUDAGraphMiMoDecoderWrapper

    tokenizer = _make_small_mimo_tokenizer(seed=10)
    device = torch.device("cuda")
    codes_a = torch.randint(0, 64, (1, 16), device=device, dtype=torch.long)
    codes_b = torch.randint(0, 64, (1, 16), device=device, dtype=torch.long)

    wrapper = CUDAGraphMiMoDecoderWrapper(tokenizer, enabled=True, capture_sizes=[16])
    wrapper.warmup(device)
    assert wrapper.is_ready

    # Compute independent eager reference for codes_b before applying cache eviction pressure.
    ref_mask = _build_mimo_reference_mask(tokenizer, 16, device)
    expected_b = tokenizer.decode_fixed(codes_b, 16, vocoder_attn_mask=ref_mask)

    _ = wrapper.decode(codes_a)

    # Evict the 32-frame captured envelope from the 64-entry LRU cache without revisiting 32.
    istft = tokenizer.decoder.vocoder.head.istft
    n_bins = tokenizer.config.nfft // 2 + 1
    for other_frames in range(40, 110):
        other_spec = torch.randn(1, n_bins, other_frames, device=device, dtype=torch.complex64)
        _ = istft.forward_fixed(other_spec)
    _ = [torch.full((1024 * 64,), 123.0, device=device, dtype=torch.float32) for _ in range(16)]

    # Wrapper must retain its own captured tensors so replaying codes_b matches without re-warming.
    actual_b = wrapper.decode(codes_b)
    assert torch.equal(actual_b, expected_b)
    wrapper.invalidate_graphs()
