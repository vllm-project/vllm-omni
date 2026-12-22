# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The user's spoken instructions, made once with espeak-ng and reused for every path."""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from benchmarks.duplex_computer_use.paths import SAMPLE_RATE
from benchmarks.duplex_computer_use.screen import COLOURS
from vllm_omni.clients.duplex import read_pcm16_wav, write_pcm16_wav

UTTERANCES = {
    "first": "Keep clicking the {colour} square every time it moves.",
    "correction": "Now click the {colour} square instead.",
}
_MAX_PAUSE_S = 0.4
_SILENCE = 0.01


def load_voice(directory: Path) -> tuple[dict[str, dict[str, bytes]], dict[str, dict[str, str | None]]]:
    """PCM per utterance and colour, plus each file's checksum and text.

    Missing files are synthesized. ``transcripts.json`` keeps what was synthesized by checksum, so
    a recording from elsewhere has no text instead of a wrong one. A pause near the 500 ms after
    which server VAD ends a turn would split an instruction, so it is refused.
    """
    directory.mkdir(parents=True, exist_ok=True)
    transcripts_path = directory / "transcripts.json"
    transcripts = json.loads(transcripts_path.read_text(encoding="utf-8")) if transcripts_path.exists() else {}
    voice: dict[str, dict[str, bytes]] = {}
    recordings: dict[str, dict[str, str | None]] = {}
    for name, text in UTTERANCES.items():
        voice[name] = {}
        for colour in COLOURS:
            path = directory / f"{name}-{colour}.wav"
            missing = not path.exists()
            if missing:
                write_pcm16_wav(path, _synthesize(text.format(colour=colour)), sample_rate_hz=SAMPLE_RATE)
            pcm = read_pcm16_wav(path, sample_rate_hz=SAMPLE_RATE)
            checksum = hashlib.sha256(pcm).hexdigest()
            if missing:
                transcripts[checksum] = text.format(colour=colour)
                transcripts_path.write_text(json.dumps(transcripts, indent=1), encoding="utf-8")
            pause = longest_pause_s(pcm)
            if pause > _MAX_PAUSE_S:
                raise ValueError(f"{path} has a {pause:.2f} s pause; server VAD would split it")
            voice[name][colour] = pcm
            recordings[path.name] = {"sha256": checksum, "text": transcripts.get(checksum)}
    return voice, recordings


def _synthesize(text: str) -> bytes:
    import soundfile
    from scipy.signal import resample_poly

    with tempfile.TemporaryDirectory() as scratch:
        path = Path(scratch) / "speech.wav"
        try:
            subprocess.run(["espeak-ng", "-v", "en-us", "-s", "150", "-w", str(path), text], check=True)
        except FileNotFoundError as exc:
            raise RuntimeError("install espeak-ng, or put your own WAV files in --voice-dir") from exc
        samples, rate = soundfile.read(path, dtype="float32")
    samples = resample_poly(samples, SAMPLE_RATE, rate)
    loud = np.flatnonzero(np.abs(samples) > _SILENCE)
    samples = samples[loud[0] : loud[-1] + 1]
    return (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2").tobytes()


def longest_pause_s(pcm: bytes) -> float:
    """The longest quiet stretch, edges included."""
    loud = np.flatnonzero(np.abs(np.frombuffer(pcm, dtype="<i2")) > _SILENCE * 32767)
    if not loud.size:
        raise ValueError("the recording is silent")
    edges = np.concatenate(([-1], loud, [len(pcm) // 2]))
    return float(np.diff(edges).max() - 1) / SAMPLE_RATE
