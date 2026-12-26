# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Unit tests for the NumPy G.711 u-law / A-law fallback encoders and decoders."""

from __future__ import annotations

import numpy as np
import pytest

from vllm_omni.protocol.realtime import audio

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize(
    ("sample", "expected_byte", "expected_decoded"),
    [
        (-32768, 0x00, -32124),
        (-16212, 0x10, -15996),
        (-1, 0x7E, -8),
        (0, 0xFF, 0),
        (379, 0xE0, 372),
        (16212, 0x90, 15996),
        (32767, 0x80, 32124),
    ],
)
def test_g711_ulaw_fallback_boundary_samples(
    monkeypatch: pytest.MonkeyPatch,
    sample: int,
    expected_byte: int,
    expected_decoded: int,
) -> None:
    monkeypatch.setattr(audio, "lin2ulaw", None)
    monkeypatch.setattr(audio, "ulaw2lin", None)

    encoded = audio.encode_g711_ulaw(np.asarray([sample], dtype="<i2").tobytes())
    assert encoded == bytes([expected_byte])
    decoded = np.frombuffer(audio.decode_g711_ulaw(encoded), dtype="<i2").item()
    assert decoded == expected_decoded


@pytest.mark.parametrize(
    ("sample", "expected_byte", "expected_decoded"),
    [
        (-32768, 0x2A, -32256),
        (-32767, 0x2A, -32256),
        (-1, 0x55, -8),
        (0, 0xD5, 8),
        (32767, 0xAA, 32256),
    ],
)
def test_g711_alaw_fallback_boundary_samples(
    monkeypatch: pytest.MonkeyPatch,
    sample: int,
    expected_byte: int,
    expected_decoded: int,
) -> None:
    monkeypatch.setattr(audio, "lin2alaw", None)
    monkeypatch.setattr(audio, "alaw2lin", None)

    encoded = audio.encode_g711_alaw(np.asarray([sample], dtype="<i2").tobytes())
    assert encoded == bytes([expected_byte])
    decoded = np.frombuffer(audio.decode_g711_alaw(encoded), dtype="<i2").item()
    assert decoded == expected_decoded


def test_g711_fallbacks_handle_empty_bytes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(audio, "lin2ulaw", None)
    monkeypatch.setattr(audio, "lin2alaw", None)
    monkeypatch.setattr(audio, "ulaw2lin", None)
    monkeypatch.setattr(audio, "alaw2lin", None)

    assert audio.encode_g711_ulaw(b"") == b""
    assert audio.encode_g711_alaw(b"") == b""
    assert audio.decode_g711_ulaw(b"") == b""
    assert audio.decode_g711_alaw(b"") == b""


def test_g711_fallbacks_match_audioop_exhaustively(monkeypatch: pytest.MonkeyPatch) -> None:
    audioop = pytest.importorskip("audioop")

    all_pcm = np.arange(-32768, 32768, dtype="<i2").tobytes()
    all_bytes = bytes(range(256))

    monkeypatch.setattr(audio, "lin2ulaw", None)
    monkeypatch.setattr(audio, "lin2alaw", None)
    monkeypatch.setattr(audio, "ulaw2lin", None)
    monkeypatch.setattr(audio, "alaw2lin", None)

    assert audio.encode_g711_ulaw(all_pcm) == audioop.lin2ulaw(all_pcm, 2)
    assert audio.encode_g711_alaw(all_pcm) == audioop.lin2alaw(all_pcm, 2)
    assert audio.decode_g711_ulaw(all_bytes) == audioop.ulaw2lin(all_bytes, 2)
    assert audio.decode_g711_alaw(all_bytes) == audioop.alaw2lin(all_bytes, 2)
