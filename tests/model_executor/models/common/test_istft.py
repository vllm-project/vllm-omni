# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU parity and edge-case tests for host-sync-free ISTFT helpers and callers."""

from __future__ import annotations

import threading
import warnings
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
import torch.nn.functional as F

from vllm_omni.model_executor.models.common.istft import (
    _MAX_ENVELOPE_CACHE,
    compute_istft_envelope,
    get_cached_window,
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


@pytest.mark.parametrize(
    "n_fft,hop_length,win_length,n_frames",
    [(64, 16, 32, 10), (128, 16, 48, 15), (32, 8, 21, 9), (33, 8, 20, 9)],
)
@pytest.mark.parametrize("length_mode", [None, "exact", "trimmed"])
def test_center_istft_short_window_matches_torch_istft(
    n_fft: int,
    hop_length: int,
    win_length: int,
    n_frames: int,
    length_mode: str | None,
) -> None:
    torch.manual_seed(7)
    window = torch.hann_window(win_length)
    spec = torch.randn(2, n_fft // 2 + 1, n_frames, dtype=torch.complex64)
    target_len: int | None
    if length_mode is None:
        target_len = None
    elif length_mode == "exact":
        target_len = hop_length * (n_frames - 1)
    else:
        target_len = hop_length * (n_frames - 1) - hop_length // 2

    expected = torch.istft(
        spec,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=True,
        length=target_len,
    )
    envelopes: OrderedDict = OrderedDict()
    actual = overlap_add_istft(
        spec,
        n_fft,
        hop_length,
        window,
        win_length=win_length,
        padding="center",
        length=target_len,
        envelopes=envelopes,
    )
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)

    actual_uncached = overlap_add_istft(
        spec,
        n_fft,
        hop_length,
        window,
        win_length=win_length,
        padding="center",
        length=target_len,
        cache_by_window_ptr=False,
    )
    torch.testing.assert_close(actual_uncached, expected, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("target_len", [52, 53, 57, 60, 72])
def test_center_istft_right_padding_beyond_avail_matches_torch_istft(ndim: int, target_len: int) -> None:
    torch.manual_seed(8)
    n_fft, hop_length, n_frames = 16, 4, 12
    expected_len = n_fft + hop_length * (n_frames - 1)
    avail = expected_len - n_fft // 2
    assert avail == 52

    window = torch.hann_window(n_fft)
    shape = (n_fft // 2 + 1, n_frames) if ndim == 2 else (2, n_fft // 2 + 1, n_frames)
    spec = torch.randn(shape, dtype=torch.complex64)

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The length of signal is shorter", category=UserWarning)
        expected = torch.istft(
            spec,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=n_fft,
            window=window,
            center=True,
            length=target_len,
        )
    envelopes: OrderedDict = OrderedDict()
    actual = overlap_add_istft(
        spec,
        n_fft,
        hop_length,
        window,
        padding="center",
        length=target_len,
        envelopes=envelopes,
    )
    assert actual.shape == expected.shape
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    if target_len > avail:
        assert torch.count_nonzero(actual[..., avail:]) == 0


@pytest.mark.parametrize("cache_cls", [OrderedDict, dict])
def test_envelope_cache_lru_retains_hot_entries_for_ordered_dict_and_plain_dict(
    cache_cls: type[OrderedDict] | type[dict],
) -> None:
    torch.manual_seed(9)
    n_fft, hop = 32, 8
    window = torch.hann_window(n_fft)
    envelopes = cache_cls()

    hot_frames = 8
    hot_spec = torch.randn(1, n_fft // 2 + 1, hot_frames, dtype=torch.complex64)
    _ = overlap_add_istft(hot_spec, n_fft, hop, window, envelopes=envelopes)
    hot_entry = next(iter(envelopes.values()))

    # Fill the remaining 63 slots so hot_frames sits at the oldest LRU position.
    for frames in range(9, 9 + _MAX_ENVELOPE_CACHE - 1):
        spec = torch.randn(1, n_fft // 2 + 1, frames, dtype=torch.complex64)
        _ = overlap_add_istft(spec, n_fft, hop, window, envelopes=envelopes)
    assert len(envelopes) == _MAX_ENVELOPE_CACHE

    # Touch the prewarmed hot bucket to promote it to MRU before tail lengths arrive.
    _ = overlap_add_istft(hot_spec, n_fft, hop, window, envelopes=envelopes)

    evicted_count = 10
    first_tail = 9 + _MAX_ENVELOPE_CACHE - 1
    for frames in range(first_tail, first_tail + evicted_count):
        spec = torch.randn(1, n_fft // 2 + 1, frames, dtype=torch.complex64)
        _ = overlap_add_istft(spec, n_fft, hop, window, envelopes=envelopes)

    assert len(envelopes) == _MAX_ENVELOPE_CACHE
    cached_frames = {key[0]: entry for key, entry in envelopes.items()}
    assert hot_frames in cached_frames
    assert cached_frames[hot_frames] is hot_entry
    for cold_evicted in range(9, 9 + evicted_count):
        assert cold_evicted not in cached_frames

    # Updating an existing key after in-place window mutation must also promote it to MRU.
    oldest_surviving = 9 + evicted_count
    oldest_spec = torch.randn(1, n_fft // 2 + 1, oldest_surviving, dtype=torch.complex64)
    window.mul_(0.5)
    _ = overlap_add_istft(oldest_spec, n_fft, hop, window, envelopes=envelopes)
    refreshed_entry = {key[0]: entry for key, entry in envelopes.items()}[oldest_surviving]
    assert list(envelopes.keys())[-1][0] == oldest_surviving
    assert refreshed_entry is not hot_entry


def test_hift_generator_istft_uses_ordered_dict_lru_cache() -> None:
    from tests.model_executor.models.cosyvoice3.test_cosyvoice3_incremental_hift import _make_hift

    torch.manual_seed(10)
    hift = _make_hift()
    hift._use_cached_istft = True
    n_bins = hift.istft_params["n_fft"] // 2 + 1

    hot_frames = 12
    mag_hot = torch.rand(1, n_bins, hot_frames)
    phase_hot = torch.randn(1, n_bins, hot_frames)
    _ = hift._istft(mag_hot, phase_hot)
    assert isinstance(hift._istft_envelopes, OrderedDict)
    hot_entry = next(iter(hift._istft_envelopes.values()))

    for frames in range(13, 13 + _MAX_ENVELOPE_CACHE - 1):
        _ = hift._istft(torch.rand(1, n_bins, frames), torch.randn(1, n_bins, frames))
    # Touch hot bucket, then stream 8 additional tail lengths past capacity.
    _ = hift._istft(mag_hot, phase_hot)
    for frames in range(13 + _MAX_ENVELOPE_CACHE - 1, 13 + _MAX_ENVELOPE_CACHE + 7):
        _ = hift._istft(torch.rand(1, n_bins, frames), torch.randn(1, n_bins, frames))

    assert len(hift._istft_envelopes) == _MAX_ENVELOPE_CACHE
    cached_frames = {key[0]: entry for key, entry in hift._istft_envelopes.items()}
    assert cached_frames[hot_frames] is hot_entry
    assert 13 not in cached_frames


def test_istft_input_validation_and_short_window_key_isolation() -> None:
    torch.manual_seed(11)
    n_fft, hop, frames = 32, 8, 10
    spec = torch.randn(2, n_fft // 2 + 1, frames, dtype=torch.complex64)
    short_win = torch.hann_window(16)
    full_win = torch.hann_window(n_fft)
    envelopes: OrderedDict = OrderedDict()

    # Short window with win_length=None must raise rather than colliding with win_length=n_fft.
    with pytest.raises(ValueError, match="window length"):
        overlap_add_istft(
            spec,
            n_fft,
            hop,
            short_win,
            win_length=None,
            envelopes=envelopes,
            cache_by_window_ptr=False,
            window_cache_key="hann",
        )
    with pytest.raises(ValueError, match="window length"):
        compute_istft_envelope(short_win, n_fft, hop, frames, win_length=None)
    assert len(envelopes) == 0

    # Explicit win_length keeps short and full windows distinct even under a shared function key.
    out_short = overlap_add_istft(
        spec,
        n_fft,
        hop,
        short_win,
        win_length=16,
        envelopes=envelopes,
        cache_by_window_ptr=False,
        window_cache_key="hann",
    )
    out_full = overlap_add_istft(
        spec,
        n_fft,
        hop,
        full_win,
        win_length=n_fft,
        envelopes=envelopes,
        cache_by_window_ptr=False,
        window_cache_key="hann",
    )
    ref_short = torch.istft(spec, n_fft=n_fft, hop_length=hop, win_length=16, window=short_win, center=True)
    ref_full = torch.istft(spec, n_fft=n_fft, hop_length=hop, win_length=n_fft, window=full_win, center=True)
    torch.testing.assert_close(out_short, ref_short, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(out_full, ref_full, atol=1e-6, rtol=1e-5)
    assert len(envelopes) == 2

    with pytest.raises(ValueError, match="1D"):
        overlap_add_istft(spec, n_fft, hop, full_win.unsqueeze(0))
    with pytest.raises(ValueError, match="1D"):
        compute_istft_envelope(torch.tensor(1.0), n_fft, hop, frames)
    with pytest.raises(ValueError, match="n_frames"):
        compute_istft_envelope(full_win, n_fft, hop, 0)
    with pytest.raises(ValueError, match="n_frames"):
        overlap_add_istft(torch.randn(1, n_fft // 2 + 1, 0, dtype=torch.complex64), n_fft, hop, full_win)
    with pytest.raises(ValueError, match="length must be >= 0"):
        overlap_add_istft(spec, n_fft, hop, full_win, length=-1)
    with pytest.raises(ValueError, match="length must be >= 0"):
        compute_istft_envelope(full_win, n_fft, hop, frames, length=-5)
    with pytest.raises(ValueError, match="n_fft"):
        compute_istft_envelope(full_win, 0, hop, frames)
    with pytest.raises(ValueError, match="hop_length"):
        compute_istft_envelope(full_win, n_fft, 0, frames)
    with pytest.raises(ValueError, match="win_length"):
        compute_istft_envelope(full_win, n_fft, hop, frames, win_length=0)
    with pytest.raises(ValueError, match="win_length"):
        compute_istft_envelope(torch.hann_window(n_fft + 4), n_fft, hop, frames, win_length=n_fft + 4)
    with pytest.raises(ValueError, match="win_length"):
        get_cached_window(0, torch.hann_window, torch.device("cpu"))

    empty_3d = overlap_add_istft(spec, n_fft, hop, full_win, length=0)
    empty_2d = overlap_add_istft(spec[0], n_fft, hop, full_win, length=0)
    assert empty_3d.shape == (2, 0)
    assert empty_2d.shape == (0,)


def test_concurrent_global_window_and_envelope_caches_are_thread_safe() -> None:
    num_threads = 8
    barrier = threading.Barrier(num_threads)
    cpu = torch.device("cpu")

    win_lengths = [16 + 4 * idx for idx in range(72)]
    spectra = {
        win_len: torch.ones(1, win_len // 2 + 1, 6 + (idx % 20), dtype=torch.complex64)
        for idx, win_len in enumerate(win_lengths)
    }

    def worker(tid: int) -> None:
        barrier.wait(timeout=10.0)
        for step in range(96):
            win_len = win_lengths[(tid * 11 + step) % len(win_lengths)]
            hop = win_len // 4
            window = get_cached_window(win_len, torch.hann_window, cpu, torch.float32)
            out = overlap_add_istft(
                spectra[win_len],
                win_len,
                hop,
                window,
                win_length=win_len,
                padding="center",
                envelopes=None,
                cache_by_window_ptr=False,
                window_cache_key=torch.hann_window,
            )
            assert out.ndim == 2 and bool(torch.isfinite(out).all())

    with ThreadPoolExecutor(max_workers=num_threads) as pool:
        futures = [pool.submit(worker, tid) for tid in range(num_threads)]
        for future in futures:
            future.result(timeout=30.0)


@pytest.mark.parametrize("check_nola", [True, False])
@pytest.mark.parametrize(
    "n_fft,hop_length,win_length,padding",
    [(16, 20, 16, "same"), (16, 12, 8, "center")],
)
def test_rejects_hop_length_exceeding_win_length(
    n_fft: int,
    hop_length: int,
    win_length: int,
    padding: str,
    check_nola: bool,
) -> None:
    window = torch.hann_window(win_length)
    spec = torch.randn(1, n_fft // 2 + 1, 3, dtype=torch.complex64)
    envelopes: OrderedDict = OrderedDict()

    with pytest.raises(ValueError, match="hop_length"):
        compute_istft_envelope(
            window,
            n_fft,
            hop_length,
            3,
            padding=padding,
            win_length=win_length,
            check_nola=check_nola,
        )
    with pytest.raises(ValueError, match="hop_length"):
        overlap_add_istft(
            spec,
            n_fft,
            hop_length,
            window,
            win_length=win_length,
            padding=padding,
            check_nola=check_nola,
            envelopes=envelopes,
        )
    assert len(envelopes) == 0


@pytest.mark.parametrize("ndim", [2, 3])
def test_validates_one_sided_frequency_dimension(ndim: int) -> None:
    torch.manual_seed(12)
    n_fft, hop_length, n_frames = 16, 4, 6
    window = torch.hann_window(n_fft)
    envelopes: OrderedDict = OrderedDict()

    for bad_bins in (8, 10):
        shape = (bad_bins, n_frames) if ndim == 2 else (2, bad_bins, n_frames)
        bad_spec = torch.randn(shape, dtype=torch.complex64)
        for padding in ("center", "same"):
            with pytest.raises(ValueError, match="frequency bins"):
                overlap_add_istft(bad_spec, n_fft, hop_length, window, padding=padding, envelopes=envelopes)
    assert len(envelopes) == 0

    valid_shape = (n_fft // 2 + 1, n_frames) if ndim == 2 else (2, n_fft // 2 + 1, n_frames)
    valid_spec = torch.randn(valid_shape, dtype=torch.complex64)
    expected = torch.istft(
        valid_spec,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=n_fft,
        window=window,
        center=True,
        onesided=True,
    )
    actual = overlap_add_istft(valid_spec, n_fft, hop_length, window, padding="center", envelopes=envelopes)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    assert len(envelopes) == 1


@pytest.mark.parametrize("ndim", [2, 3])
def test_rejects_real_valued_spectrogram(ndim: int) -> None:
    torch.manual_seed(13)
    n_fft, hop_length, n_frames = 16, 4, 3
    window = torch.hann_window(n_fft)
    envelopes: OrderedDict = OrderedDict()

    shape = (n_fft // 2 + 1, n_frames) if ndim == 2 else (1, n_fft // 2 + 1, n_frames)
    real_spec = torch.randn(shape, dtype=torch.float32)
    for padding in ("center", "same"):
        with pytest.raises(TypeError, match="complex"):
            overlap_add_istft(real_spec, n_fft, hop_length, window, padding=padding, envelopes=envelopes)
    assert len(envelopes) == 0

    complex_spec = torch.complex(real_spec, torch.randn_like(real_spec))
    expected = torch.istft(
        complex_spec,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=n_fft,
        window=window,
        center=True,
        onesided=True,
    )
    actual = overlap_add_istft(complex_spec, n_fft, hop_length, window, padding="center", envelopes=envelopes)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    assert len(envelopes) == 1
