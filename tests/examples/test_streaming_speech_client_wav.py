# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
import importlib.util
import json
import struct
import wave
from pathlib import Path

import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.example]

_CLIENT_PATH = (
    Path(__file__).resolve().parents[2] / "examples/online_serving/text_to_speech/qwen3_tts/streaming_speech_client.py"
)


def _load_client():
    spec = importlib.util.spec_from_file_location("streaming_speech_client", _CLIENT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _streaming_wav_header(sample_rate: int = 24000, channels: int = 1) -> bytes:
    bits_per_sample = 16
    return struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        0xFFFFFFFF,
        b"WAVE",
        b"fmt ",
        16,
        1,
        channels,
        sample_rate,
        sample_rate * channels * bits_per_sample // 8,
        channels * bits_per_sample // 8,
        bits_per_sample,
        b"data",
        0xFFFFFFFF,
    )


def test_save_streaming_wav_finalizes_placeholder_sizes(tmp_path: Path):
    client = _load_client()
    pcm = b"\x01\x00" * 480

    filename = client.save_audio_file(
        str(tmp_path), "utterance_000_sentence_000", "wav", [_streaming_wav_header(), pcm]
    )
    saved = Path(filename).read_bytes()

    assert filename.endswith(".wav")
    assert saved[:4] == b"RIFF"
    assert struct.unpack_from("<I", saved, 4)[0] == len(saved) - 8
    assert struct.unpack_from("<I", saved, 40)[0] == len(pcm)
    with wave.open(filename, "rb") as wav_file:
        assert wav_file.getnframes() == 480
        assert wav_file.getframerate() == 24000
        assert wav_file.getnchannels() == 1
        assert wav_file.readframes(480) == pcm


def _receive_pcm_frames(mocker, output_dir, frames, *, save_chunks=False):
    ws = mocker.AsyncMock()
    ws.recv.side_effect = [frame if isinstance(frame, bytes) else json.dumps(frame) for frame in frames]
    asyncio.run(
        _load_client().receive_utterance(
            ws, str(output_dir), "pcm", word_timestamps=save_chunks, save_chunks=save_chunks
        )
    )


def _assert_pcm_files(basename: Path, rate: int, channels: int, pcm: bytes):
    assert basename.with_suffix(".pcm").read_bytes() == pcm
    with wave.open(str(basename.with_suffix(".wav")), "rb") as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (rate, channels, 2)
        assert wav.getnframes() == len(pcm) // (channels * 2)
        assert wav.readframes(wav.getnframes()) == pcm


def test_binary_pcm_wav_uses_format_from_each_audio_start(mocker, tmp_path: Path):
    pcm = b"\x01\x00\x02\x00"
    first = {"utterance_index": 0, "sentence_index": 0}
    second = {"utterance_index": 0, "sentence_index": 1}
    frames = [
        {"type": "audio.start", **first, "sample_rate": 48000, "channels": 2},
        pcm,
        {"type": "audio.done", **first},
        {"type": "audio.start", **second},  # Older servers can omit format metadata.
        pcm,
        {"type": "audio.done", **second},
        {"type": "session.done", "utterance_index": 0, "total_sentences": 2},
    ]
    _receive_pcm_frames(mocker, tmp_path, frames)

    _assert_pcm_files(tmp_path / "utterance_000_sentence_000", 48000, 2, pcm)
    _assert_pcm_files(tmp_path / "utterance_000_sentence_001", 24000, 1, pcm)


@pytest.mark.parametrize(
    ("format_on_start", "format_on_chunk"),
    [(True, True), (False, True), (True, False)],
    ids=["format-on-start-and-chunk", "format-on-chunk-only", "format-on-start-only"],
)
def test_timestamped_pcm_wav_preserves_stereo_in_chunk_and_sentence(
    mocker, tmp_path: Path, format_on_start: bool, format_on_chunk: bool
):
    sentence = {"utterance_index": 0, "sentence_index": 0}
    audio_format = {"sample_rate": 48000, "channels": 2}
    frames = [
        {"type": "audio.start", **sentence, **(audio_format if format_on_start else {})},
        {
            "type": "audio.chunk",
            **sentence,
            **(audio_format if format_on_chunk else {}),
            "audio_b64": "AQACAA==",
            "chunk_id": 0,
        },
        {"type": "audio.done", **sentence},
        {"type": "session.done", "utterance_index": 0, "total_sentences": 1},
    ]
    _receive_pcm_frames(mocker, tmp_path, frames, save_chunks=True)

    pcm = b"\x01\x00\x02\x00"
    _assert_pcm_files(tmp_path / "utterance_000_sentence_000_chunk_000", 48000, 2, pcm)
    _assert_pcm_files(tmp_path / "utterance_000_sentence_000", 48000, 2, pcm)
