# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Token IDs, pause buckets, and codec constants for Zonos3-Small."""

from __future__ import annotations

import bisect

BOS_TOKEN_ID = 2
EOS_TOKEN_ID = 3
BPE_OFFSET = 4

SPECIAL_TOKENS: dict[str, int] = {
    "system": 40964,
    "user": 40965,
    "assistant": 40966,
    "end": 40967,
    "audio": 40968,
    "tts": 40969,
    "asr": 40970,
    "generate": 40971,
    "caption": 40972,
    "chat": 40973,
    **{f"speaker:{k}": 40974 + k for k in range(1, 17)},
    "stream": 40991,
    "more": 40992,
    "eot": 40993,
    "ahead": 40994,
    "skip": 40995,
    **{f"backchannel:{k}": 40995 + k for k in range(1, 17)},
    **{f"pause:{k}": 41011 + k for k in range(1, 11)},
    "pauses": 41022,
}

SYSTEM_TOKEN_ID = SPECIAL_TOKENS["system"]
USER_TOKEN_ID = SPECIAL_TOKENS["user"]
ASSISTANT_TOKEN_ID = SPECIAL_TOKENS["assistant"]
END_TOKEN_ID = SPECIAL_TOKENS["end"]
AUDIO_TOKEN_ID = SPECIAL_TOKENS["audio"]
TTS_TOKEN_ID = SPECIAL_TOKENS["tts"]
ASR_TOKEN_ID = SPECIAL_TOKENS["asr"]
GENERATE_TOKEN_ID = SPECIAL_TOKENS["generate"]
PAUSES_TOKEN_ID = SPECIAL_TOKENS["pauses"]

CONTEXT_AUDIO_TOKEN_ID = 41087
TEXT_PAD_TOKEN_ID = 41088
TEXT_VOCAB_SIZE = 41088

NUM_CODEBOOKS = 10
CONTEXT_CODEBOOKS = 2
CODEBOOK_SIZE = 4096
AUDIO_EOS_TOKEN_ID = 4096
AUDIO_PAD_TOKEN_ID = 4097
AUDIO_VOCAB_SIZE = CODEBOOK_SIZE + 2
FRAME_WIDTH = NUM_CODEBOOKS + 1

SAMPLE_RATE_HZ = 44100
FRAME_RATE_HZ = 15
SAMPLES_PER_FRAME = SAMPLE_RATE_HZ // FRAME_RATE_HZ
LOGIT_SOFTCAP = 15.0

REFCOMP_X_TTS = 2
REFCOMP_X_USER = 8
MAX_PROMPT_ROWS = 16384

DEFAULT_AUDIO_TOKENIZER_REPO = "Zyphra/ZAC-1-hf"

PAUSE_EDGES: tuple[float, ...] = (0.35, 0.5, 0.65, 0.85, 1.15, 1.5, 2.0, 2.8, 3.7, 5.0)
TRANSLATE_INSTRUCTION = "Translate the speech into {language}."


def audio_frames(num_samples: int) -> int:
    """Number of codec frames for a mono 44.1 kHz clip, including its padded tail."""
    return max(1, -(-num_samples // SAMPLES_PER_FRAME))


def compressed_rows(frames: int, x: int) -> int:
    """Number of model rows that ``frames`` codec frames occupy at compression factor ``x``."""
    frames_i, x_i = int(frames), int(x)
    if frames_i < 0 or x_i < 1:
        raise ValueError(f"frames must be >= 0 and x >= 1, got {frames_i}, {x_i}")
    return -(-frames_i // x_i)


def pause_bucket(seconds: float) -> int | None:
    """Map a silence duration in seconds to pause bucket 1..10, or None under the smallest edge."""
    k = bisect.bisect_right(PAUSE_EDGES, float(seconds) + 1e-9)
    return k or None
