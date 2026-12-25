# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU parity and edge-case tests for host-sync-free ISTFT helpers and callers."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from vllm_omni.model_executor.models.common.istft import (
    compute_istft_envelope,
    overlap_add_istft,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def fold_same_reference(
    spec: torch.Tensor,
    n_fft: int,
    hop_length: int,
    win_length: int,
    window: torch.Tensor,
    *,
    constrain_value_range: bool = False,
) -> torch.Tensor:
    pad = (win_length - hop_length) // 2
    t_frames = spec.size(-1)
    ifft = torch.fft.irfft(spec, n=n_fft, dim=-2, norm="backward")
    window_unsqz = window.unsqueeze(-1)
    if constrain_value_range:
        ifft = torch.where(ifft >= 0, torch.minimum(ifft, window_unsqz), torch.maximum(ifft, -window_unsqz))
    ifft = ifft * window_unsqz
    output_size = (t_frames - 1) * hop_length + win_length
    wav = F.fold(ifft, output_size=(1, output_size), kernel_size=(1, win_length), stride=(1, hop_length))[
        ..., 0, 0, pad:-pad
    ]
    window_sq = window.square().expand(1, t_frames, -1).transpose(1, 2)
    envelope = F.fold(
        window_sq, output_size=(1, output_size), kernel_size=(1, win_length), stride=(1, hop_length)
    ).squeeze()[pad:-pad]
    return wav / envelope


@pytest.mark.parametrize("n_fft,hop_length,n_frames", [(16, 4, 12), (1024, 256, 37), (4096, 480, 64)])
@pytest.mark.parametrize("length", [None, "exact", "trimmed"])
def test_center_istft_matches_torch_istft(n_fft: int, hop_length: int, n_frames: int, length: str | None) -> None:
    torch.manual_seed(0)
    window = torch.hann_window(n_fft)
    spec = torch.randn(2, n_fft // 2 + 1, n_frames, dtype=torch.complex64)
    target_len: int | None
    if length is None:
        target_len = None
    elif length == "exact":
        target_len = hop_length * (n_frames - 1)
    else:
        target_len = hop_length * (n_frames - 1) + hop_length // 2

    expected = torch.istft(spec, n_fft=n_fft, hop_length=hop_length, win_length=n_fft, window=window, length=target_len)
    envelopes: dict = {}
    actual = overlap_add_istft(
        spec, n_fft, hop_length, window, padding="center", length=target_len, envelopes=envelopes
    )
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("constrain", [False, True])
def test_same_istft_matches_fold_reference(ndim: int, constrain: bool) -> None:
    torch.manual_seed(1)
    n_fft, hop_length, n_frames = 1024, 256, 25
    window = torch.hann_window(n_fft)
    shape = (n_fft // 2 + 1, n_frames) if ndim == 2 else (3, n_fft // 2 + 1, n_frames)
    spec = torch.randn(shape, dtype=torch.complex64)

    expected = fold_same_reference(spec, n_fft, hop_length, n_fft, window, constrain_value_range=constrain)
    envelopes: dict = {}
    actual = overlap_add_istft(
        spec,
        n_fft,
        hop_length,
        window,
        padding="same",
        constrain_value_range=constrain,
        envelopes=envelopes,
    )
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)


def test_nola_underflow_raises_on_first_compute() -> None:
    zero_window = torch.zeros(16)
    with pytest.raises(RuntimeError, match="NOLA"):
        compute_istft_envelope(zero_window, 16, 4, 8, padding="center", check_nola=True)


def test_caller_parity_cpu() -> None:
    from vllm_omni.model_executor.models.ace_music_flash.audio_decoder import istft_center_true
    from vllm_omni.model_executor.models.mimo_audio.modeling_audio_tokenizer import ISTFT
    from vllm_omni.model_executor.models.nemotron_voicechat.nemo_vendored.ear_tts_vae_codec import spec_to_wav

    torch.manual_seed(2)
    # 1. ace_music_flash.istft_center_true
    n_fft, hop, frames = 4096, 480, 16
    orig_len = 4 * 1920
    window = torch.hann_window(n_fft)
    spec_ace = torch.randn(2, n_fft // 2 + 1, frames, dtype=torch.complex64)
    ref_ace = torch.istft(
        spec_ace, n_fft=n_fft, hop_length=hop, win_length=n_fft, window=window, center=True, length=orig_len + hop // 2
    )[:, :orig_len]
    out_ace = istft_center_true(spec_ace, n_fft, hop, n_fft, window, orig_len)
    torch.testing.assert_close(out_ace, ref_ace, atol=1e-6, rtol=1e-5)

    # 2. ear_tts_vae_codec.spec_to_wav
    spec_ear = torch.randn(2, 513, 21, dtype=torch.complex64)
    ref_ear = fold_same_reference(spec_ear, 1024, 256, 1024, torch.hann_window(1024), constrain_value_range=True)
    out_ear = spec_to_wav(spec_ear, 1024, 256, 1024, constrain_value_range=True)
    torch.testing.assert_close(out_ear, ref_ear, atol=1e-6, rtol=1e-5)

    # 3. mimo_audio ISTFT (both same and center)
    for pad_mode in ("same", "center"):
        mimo_istft = ISTFT(n_fft=1024, hop_length=256, win_length=1024, padding=pad_mode)
        spec_mimo = torch.randn(2, 513, 23, dtype=torch.complex64)
        if pad_mode == "same":
            ref_mimo = fold_same_reference(spec_mimo, 1024, 256, 1024, mimo_istft.window)
        else:
            ref_mimo = torch.istft(spec_mimo, 1024, 256, 1024, mimo_istft.window, center=True)
        torch.testing.assert_close(mimo_istft(spec_mimo), ref_mimo, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(mimo_istft.forward_fixed(spec_mimo), ref_mimo, atol=1e-6, rtol=1e-5)


def test_window_replacement_and_inplace_mutation_do_not_reuse_stale_envelope() -> None:
    from vllm_omni.model_executor.models.ace_music_flash.audio_decoder import istft_center_true

    torch.manual_seed(3)
    n_fft, hop, frames = 256, 64, 12
    orig_len = frames * hop
    spec = torch.randn(1, n_fft // 2 + 1, frames, dtype=torch.complex64)

    hann = torch.hann_window(n_fft)
    out_hann = istft_center_true(spec, n_fft, hop, n_fft, hann, orig_len)
    ref_hann = torch.istft(
        spec, n_fft=n_fft, hop_length=hop, win_length=n_fft, window=hann, center=True, length=orig_len + hop // 2
    )[:, :orig_len]
    torch.testing.assert_close(out_hann, ref_hann, atol=1e-6, rtol=1e-5)

    # Replacing with a different window of the same shape/device/dtype must not reuse the Hann envelope.
    rect = torch.ones(n_fft)
    out_rect = istft_center_true(spec, n_fft, hop, n_fft, rect, orig_len)
    ref_rect = torch.istft(
        spec, n_fft=n_fft, hop_length=hop, win_length=n_fft, window=rect, center=True, length=orig_len + hop // 2
    )[:, :orig_len]
    torch.testing.assert_close(out_rect, ref_rect, atol=1e-6, rtol=1e-5)

    # Mutating the same window tensor in-place must also invalidate the cached envelope.
    hann.fill_(1.0)
    out_mutated = istft_center_true(spec, n_fft, hop, n_fft, hann, orig_len)
    torch.testing.assert_close(out_mutated, ref_rect, atol=1e-6, rtol=1e-5)


def test_nola_checked_after_unchecked_cache_population() -> None:
    from vllm_omni.model_executor.models.mimo_audio.modeling_audio_tokenizer import ISTFT

    torch.manual_seed(4)
    spec = torch.randn(1, 9, 8, dtype=torch.complex64)

    # MiMo center-padded forward and forward_fixed must both reject invalid overlap on first call.
    istft_checked_first = ISTFT(16, 16, 16, padding="center")
    with pytest.raises(RuntimeError, match="NOLA"):
        istft_checked_first(spec)

    istft_fixed_center = ISTFT(16, 16, 16, padding="center")
    with pytest.raises(RuntimeError, match="NOLA"):
        istft_fixed_center.forward_fixed(spec)

    # Direct helper: unchecked cache population followed by a checked call must still validate and raise.
    envelopes: dict[tuple, object] = {}
    hann = torch.hann_window(16)
    _ = overlap_add_istft(spec, 16, 16, hann, padding="center", check_nola=False, envelopes=envelopes)
    with pytest.raises(RuntimeError, match="NOLA"):
        overlap_add_istft(spec, 16, 16, hann, padding="center", check_nola=True, envelopes=envelopes)
    # Repeated checked call must continue to reject the invalid entry.
    with pytest.raises(RuntimeError, match="NOLA"):
        overlap_add_istft(spec, 16, 16, hann, padding="center", check_nola=True, envelopes=envelopes)


def test_inference_mode_window_reload_and_replacement() -> None:
    from vllm_omni.model_executor.models.ace_music_flash.audio_decoder import istft_center_true
    from vllm_omni.model_executor.models.mimo_audio.modeling_audio_tokenizer import ISTFT

    torch.manual_seed(5)
    n_fft, hop, frames = 256, 64, 12
    orig_len = frames * hop
    spec = torch.randn(1, n_fft // 2 + 1, frames, dtype=torch.complex64)

    with torch.inference_mode():
        mimo = ISTFT(n_fft, hop, n_fft, padding="center")
        _ = mimo(spec)
        mimo.load_state_dict({"window": torch.ones(n_fft)})
        reloaded = mimo(spec)
        expected_mimo = torch.istft(spec, n_fft=n_fft, hop_length=hop, win_length=n_fft, window=torch.ones(n_fft))
        torch.testing.assert_close(reloaded, expected_mimo, atol=1e-6, rtol=1e-5)

        hann = torch.hann_window(n_fft)
        _ = istft_center_true(spec, n_fft, hop, n_fft, hann, orig_len)
        rect = torch.ones(n_fft)
        replaced = istft_center_true(spec, n_fft, hop, n_fft, rect, orig_len)
        expected_ace = torch.istft(
            spec,
            n_fft=n_fft,
            hop_length=hop,
            win_length=n_fft,
            window=rect,
            center=True,
            length=orig_len + hop // 2,
        )[:, :orig_len]
        torch.testing.assert_close(replaced, expected_ace, atol=1e-6, rtol=1e-5)


def test_non_pointer_mode_bypasses_cache_without_explicit_key() -> None:
    torch.manual_seed(6)
    n_fft, hop, frames = 4, 2, 3
    spec = torch.randn(1, n_fft // 2 + 1, frames, dtype=torch.complex64)
    ones = torch.ones(n_fft)
    twos = torch.full((n_fft,), 2.0)
    envelopes: dict[tuple, object] = {}

    out_ones = overlap_add_istft(spec, n_fft, hop, ones, envelopes=envelopes, cache_by_window_ptr=False)
    out_twos = overlap_add_istft(spec, n_fft, hop, twos, envelopes=envelopes, cache_by_window_ptr=False)
    ref_ones = torch.istft(spec, n_fft=n_fft, hop_length=hop, win_length=n_fft, window=ones, center=True)
    ref_twos = torch.istft(spec, n_fft=n_fft, hop_length=hop, win_length=n_fft, window=twos, center=True)

    torch.testing.assert_close(out_ones, ref_ones, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(out_twos, ref_twos, atol=1e-6, rtol=1e-5)
    assert len(envelopes) == 0

    # Supplying distinct explicit keys caches each window independently without collision.
    cached_ones = overlap_add_istft(
        spec, n_fft, hop, ones, envelopes=envelopes, cache_by_window_ptr=False, window_cache_key="ones"
    )
    cached_twos = overlap_add_istft(
        spec, n_fft, hop, twos, envelopes=envelopes, cache_by_window_ptr=False, window_cache_key="twos"
    )
    torch.testing.assert_close(cached_ones, ref_ones, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(cached_twos, ref_twos, atol=1e-6, rtol=1e-5)
    assert len(envelopes) == 2
