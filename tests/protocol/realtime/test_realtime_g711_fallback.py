# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import numpy as np
import pytest

from vllm_omni.protocol.realtime import audio

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _force_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("alaw2lin", "lin2alaw", "lin2ulaw", "ulaw2lin"):
        monkeypatch.setattr(audio, name, None)


@pytest.mark.parametrize(
    ("sample", "encoded", "decoded"),
    [
        (-1, 0x7E, -8),
        (-379, 0x5F, -396),
        (379, 0xE0, 372),
        (16189, 0x90, 15996),
        (16212, 0x90, 15996),
        (16251, 0x90, 15996),
        (16252, 0x8F, 16764),
        (-16212, 0x10, -15996),
        (-31611, 0x00, -32124),
    ],
)
def test_g711_ulaw_fallback_quantizes_boundary_samples(
    monkeypatch: pytest.MonkeyPatch, sample: int, encoded: int, decoded: int
) -> None:
    _force_fallback(monkeypatch)
    raw = np.asarray([sample], dtype="<i2").tobytes()

    encoded_raw = audio.encode_g711_ulaw(raw)

    assert encoded_raw == bytes([encoded])
    assert np.frombuffer(audio.decode_g711_ulaw(encoded_raw), dtype="<i2").item() == decoded


@pytest.mark.parametrize(
    ("sample", "encoded", "decoded"),
    [
        (-32768, 0x2A, -32256),
        (-25600, 0x2D, -25088),
    ],
)
def test_g711_alaw_fallback_handles_negative_full_scale(
    monkeypatch: pytest.MonkeyPatch, sample: int, encoded: int, decoded: int
) -> None:
    _force_fallback(monkeypatch)
    raw = np.asarray([sample], dtype="<i2").tobytes()

    encoded_raw = audio.encode_g711_alaw(raw)

    assert encoded_raw == bytes([encoded])
    assert np.frombuffer(audio.decode_g711_alaw(encoded_raw), dtype="<i2").item() == decoded
