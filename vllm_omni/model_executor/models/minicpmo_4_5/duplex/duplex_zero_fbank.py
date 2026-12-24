# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import copy

import numpy as np
import torch
from vllm.logger import init_logger

logger = init_logger(__name__)


def _has_zero_fbank_layout(sample_rate: object, feature_extractor: object) -> bool:
    return (
        sample_rate == 16_000
        and type(feature_extractor).__name__ == "MiniCPMAAudioProcessor"
        and getattr(feature_extractor, "sampling_rate", None) == 16_000
        and getattr(feature_extractor, "n_fft", None) == 400
        and getattr(feature_extractor, "hop_length", None) == 160
        and getattr(getattr(feature_extractor, "mel_filters", None), "shape", None) == (201, 80)
        and getattr(feature_extractor, "dither", None) == 0.0
    )


class _ZeroFbankMixin:
    """Compute the original features analytically for an entirely zero PCM window."""

    _zero_fbank_hits = 0
    _checking_zero_fbank = False

    def _extract_full(self):
        fe, pcm = self.feature_extractor, self.buffer
        if (
            not isinstance(pcm, np.ndarray)
            or pcm.ndim != 1
            or pcm.dtype != np.float32
            or not _has_zero_fbank_layout(self.sample_rate, fe)
            or not fe.n_fft <= len(pcm) <= fe.n_samples
            or np.any(pcm)
        ):
            return super()._extract_full()
        if len(pcm) < 5 * self.sample_rate:
            fe.set_spac_log_norm(log_floor_db=-10)
        else:
            fe.set_spac_log_norm(dynamic_range_db=8)
        if not self._checking_zero_fbank and self._zero_fbank_hits == 0:
            logger.info_once("[duplex-zero-fbank] used the exact all-zero mel shortcut")
        self._zero_fbank_hits += 1
        return torch.full((1, 80, len(pcm) // 160), -1.5, dtype=torch.float32, device="cpu")


_GUARDED_TYPES = {}


def enable_zero_fbank(processor):
    if isinstance(processor, _ZeroFbankMixin):
        return True
    original = type(processor)
    if original.__name__ != "StreamingMelProcessorExact":
        return False
    try:
        return _qualify_zero_fbank(processor, original)
    except Exception:  # noqa: BLE001
        logger.warning_once("MiniCPM-o zero-fbank qualification failed, keeping the checkpoint processor")
        return False


def _qualify_zero_fbank(processor, original):
    fe = getattr(processor, "feature_extractor", None)
    if not _has_zero_fbank_layout(getattr(processor, "sample_rate", None), fe):
        return False
    key = original, type(fe)
    if key not in _GUARDED_TYPES:
        derived = type(f"ZeroFbank{original.__name__}", (_ZeroFbankMixin, original), {})
        probe = copy.copy(processor)
        probe.feature_extractor = copy.copy(fe)
        probe.__class__ = derived
        probe._checking_zero_fbank = True
        for size in (400, 16_037, 79_999, 80_000, 80_159, int(fe.n_samples)):
            probe.buffer = np.zeros(size, dtype=np.float32)
            expected = original._extract_full(probe)
            if expected.dtype != torch.float32 or not torch.equal(expected, probe._extract_full()):
                _GUARDED_TYPES[key] = None
                break
        else:
            _GUARDED_TYPES[key] = derived
    derived = _GUARDED_TYPES[key]
    if derived is None:
        return False
    processor.__class__ = derived
    return True
