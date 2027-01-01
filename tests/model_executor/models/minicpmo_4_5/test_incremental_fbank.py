# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""``duplex_incremental_fbank`` is bitwise equal to the remote ``StreamingMelProcessorExact`` (skipped without it)."""

import copy
import importlib
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from transformers.dynamic_module_utils import init_hf_modules
from transformers.utils import HF_MODULES_CACHE

from vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0 import MiniCPMO45Stage0DuplexRuntime

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_SR = 16000


@pytest.fixture(scope="module")
def remote() -> ModuleType:  # openbmb/MiniCPM-o-4_5's remote code, from the transformers module cache
    candidates = Path(HF_MODULES_CACHE, "transformers_modules").glob("*/*/processing_minicpmo.py")
    paths = [path for path in candidates if "class StreamingMelProcessorExact" in path.read_text()]
    if not paths:
        pytest.skip("MiniCPM-o 4.5 remote processing code is not in the transformers module cache")
    init_hf_modules()
    path = max(paths, key=lambda path: path.stat().st_mtime)
    return importlib.import_module(".".join(path.relative_to(HF_MODULES_CACHE).with_suffix("").parts))


def _mel(remote: ModuleType, *, incremental: bool) -> Any:
    """Stage 0's streaming configuration, switched over by the runtime as a session's processor is."""
    mel = remote.StreamingMelProcessorExact(
        feature_extractor=remote.MiniCPMAAudioProcessor(),
        chunk_ms=1000,
        first_chunk_ms=1035,
        cnn_redundancy_ms=20,
        enable_sliding_window=True,
        slide_trigger_seconds=30.0,
        slide_stride_seconds=10.0,
    )
    runtime = MiniCPMO45Stage0DuplexRuntime.__new__(MiniCPMO45Stage0DuplexRuntime)
    runtime._incremental_fbank = incremental
    runtime._maybe_enable_incremental_fbank(SimpleNamespace(_streaming_mel_processor=mel))
    assert (type(mel) is not remote.StreamingMelProcessorExact) is incremental
    return mel


@pytest.mark.parametrize("chunks", ["stage0", "random"])
def test_streams_are_bitwise_equal(remote, chunks: str) -> None:
    # Stage 0's chunk sizes, or random ones (unaligned buffer ends); a 66 s stream slides the window twice.
    rng = np.random.default_rng(7)
    audio = (rng.standard_normal(66 * _SR) * 0.05).astype(np.float32)
    audio[_SR * 3 : _SR * 7] *= 20  # loud stretch for the dynamic range
    audio[_SR * 12 : _SR * 14] = 0.0  # digital silence
    audio[_SR * 45 :] *= 1e-3  # quiet tail
    ref, inc = _mel(remote, incremental=False), _mel(remote, incremental=True)
    position, slides = 0, 0
    while position < len(audio):
        size = ref.get_chunk_size() if chunks == "stage0" else int(rng.integers(1, 2 * _SR))
        dropped = ref.left_samples_dropped
        expected, expected_info = ref.process(audio[position : position + size])
        got, got_info = inc.process(audio[position : position + size])
        assert torch.equal(got, expected) and got_info == expected_info, position
        assert torch.equal(inc._extract_full(), remote.StreamingMelProcessorExact._extract_full(inc)), position
        position += size
        slides += ref.left_samples_dropped != dropped
    assert slides >= 2


def test_silence_then_speech_rebuilds_power_cache(remote) -> None:
    ref, inc = _mel(remote, incremental=False), _mel(remote, incremental=True)
    rng = np.random.default_rng(41)
    for i in range(13):
        n = ref.get_chunk_size()
        chunk = np.zeros(n, dtype=np.float32) if i < 10 else rng.standard_normal(n).astype(np.float32)
        expected, expected_info = ref.process(chunk)
        got, got_info = inc.process(chunk)
        assert torch.equal(got, expected) and got_info == expected_info
        if i < 10:
            assert inc._ifb_valid == 0
        else:
            assert inc._ifb_valid > 0


def test_digital_silence_across_floor_switch_and_speech_onset(remote) -> None:
    ref, inc = _mel(remote, incremental=False), _mel(remote, incremental=True)
    for step in range(9):
        samples = np.zeros(ref.get_chunk_size(), dtype=np.float32)
        if step == 6:
            samples[-1000] = 0.01
        expected, expected_info = ref.process(samples)
        got, got_info = inc.process(samples)
        assert torch.equal(got, expected) and got_info == expected_info
        assert torch.equal(inc._extract_full(), ref._extract_full())
        if step < 6:
            assert inc._ifb_valid == 0
        else:
            assert inc._ifb_valid > 0


def test_reused_samples_reset_and_hop_shifts_are_bitwise_equal(remote) -> None:
    inc = _mel(remote, incremental=True)
    audio = np.random.default_rng(845).normal(0, 0.1, 180000).astype(np.float32)
    for start, stop in (
        (0, 400),
        (0, 17057),
        (0, 48480),
        (0, 80118),
        (0, 150012),
        (16000, 155756),  # 100 hops
        (16160, 160000),  # one hop
        (16167, 180000),  # unaligned
    ):
        inc.buffer, inc.left_samples_dropped = audio[start:stop].copy(), start
        assert torch.equal(inc._extract_full(), remote.StreamingMelProcessorExact._extract_full(inc))
    # Same length and right edge, different earlier samples.
    inc.buffer[:7000] = 0
    assert torch.equal(inc._extract_full(), remote.StreamingMelProcessorExact._extract_full(inc))
    inc.reset()
    assert inc._ifb_valid == 0 and inc._ifb_guard is None
    inc.buffer = audio[:48480]
    assert torch.equal(inc._extract_full(), remote.StreamingMelProcessorExact._extract_full(inc))


def test_incremental_fbank_inference_mode_to_worker_thread_parity(remote) -> None:
    from concurrent.futures import ThreadPoolExecutor

    rng = np.random.default_rng(123)
    chunks = [(0.1 * rng.standard_normal(_SR)).astype(np.float32) for _ in range(4)]
    ref, inc = _mel(remote, incremental=False), _mel(remote, incremental=True)
    with torch.inference_mode():
        for chunk in chunks[:2]:
            expected, _ = ref.process(chunk)
            got, _ = inc.process(chunk)
            assert torch.equal(got, expected)
    with ThreadPoolExecutor(max_workers=2) as pool:
        for chunk in chunks[2:]:
            expected, _ = ref.process(chunk)
            got, _ = pool.submit(inc.process, chunk).result()
            assert torch.equal(got, expected)


def test_incremental_fbank_copies_do_not_share_mutable_caches(remote) -> None:
    inc = _mel(remote, incremental=True)
    audio = np.random.default_rng(456).normal(0, 0.1, 80_000).astype(np.float32)
    inc.buffer = audio[:48_000].copy()
    inc.left_samples_dropped = 0
    inc._extract_full()

    copied = copy.copy(inc)
    copied.buffer = audio[16_000:64_000].copy()
    copied.left_samples_dropped = 16_000
    assert torch.equal(copied._extract_full(), remote.StreamingMelProcessorExact._extract_full(copied))

    inc.buffer = audio[:64_000].copy()
    inc.left_samples_dropped = 0
    assert torch.equal(inc._extract_full(), remote.StreamingMelProcessorExact._extract_full(inc))
