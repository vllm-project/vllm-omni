# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Inference-contract constants for ACE Music V1 Flash.

These values are fixed by the ACE-Music/ACE-Music-V1-Flash checkpoint and its
training contract. Declaring them once here keeps Stage 0 (looped Qwen3.5 LM),
Stage 1 (2B DiT + 48 kHz stereo Conv Decoder), the stage input processor, and
the OpenAI speech adapter strictly aligned.
"""

from __future__ import annotations

# --- Model & loop topology -------------------------------------------------

MODEL_TYPE = "ace_music_v1_flash"
MODEL_IDENTIFIER = "ace-music-v1-flash"

LOOP_PRELUDE_LAYERS = 8
LOOP_CORE_LAYERS = 8
LOOP_CODA_LAYERS = 8
LOOP_PHYSICAL_LAYERS = LOOP_PRELUDE_LAYERS + LOOP_CORE_LAYERS + LOOP_CODA_LAYERS
LOOP_CORE = tuple(range(LOOP_PRELUDE_LAYERS, LOOP_PRELUDE_LAYERS + LOOP_CORE_LAYERS))

DEFAULT_LOOP_DEPTH = 2
SUPPORTED_LOOP_DEPTHS = (1, 2, 3)

# Physical 24-layer Qwen3.5-2B hybrid attention layout (3 GDN + 1 Full Attention x 6).
BASE_LAYER_TYPES: tuple[str, ...] = tuple(
    "full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(LOOP_PHYSICAL_LAYERS)
)

DEFAULT_MAX_MODEL_LEN = 24_576
MAX_PROMPT_CHARS = 4_096

# --- Music token & audio grid ----------------------------------------------

MUSIC_TOKEN_RATE_HZ = 25
AUDIO_FRAME_RATE = MUSIC_TOKEN_RATE_HZ
MUSIC_TOKEN_VOCAB = 32_768
EOS_TOKEN_ID = 248_044
IM_START_TOKEN_ID = 248_045
IM_END_TOKEN_ID = 248_046
THINK_START_TOKEN_ID = 248_068
THINK_END_TOKEN_ID = 248_069
MUSIC_TOKEN_START = 248_077
MUSIC_TOKEN_END = MUSIC_TOKEN_START + MUSIC_TOKEN_VOCAB - 1  # 280844

OUTPUT_SAMPLE_RATE = 48_000
OUTPUT_CHANNELS = 2
SAMPLES_PER_FRAME = OUTPUT_SAMPLE_RATE // AUDIO_FRAME_RATE  # 1920
CODEC_TAIL_SAMPLES = 480

# --- Duration & generation limits ------------------------------------------

MIN_AUTOMATIC_DURATION_SECONDS = 30
MAX_DURATION_SECONDS = 600
MAX_CODE_NEW_TOKENS = MAX_DURATION_SECONDS * MUSIC_TOKEN_RATE_HZ  # 15000
DEFAULT_MAX_CODE_NEW_TOKENS = MAX_CODE_NEW_TOKENS
COT_RETRY_SEED_STRIDE = 1_000_003

STAGE_TOKEN_LIMITS: dict[str, int] = {
    "plan": 1_024,
    "abc": 8_192,
    "music": MAX_CODE_NEW_TOKENS,
}

STAGE_STOPS: dict[str, list[str] | None] = {
    "plan": ["</think>"],
    "abc": ["</abc>"],
    "music": None,
}

PLAN_FIELDS: tuple[str, ...] = (
    "bpm",
    "caption",
    "duration",
    "keyscale",
    "language",
    "timesignature",
)

# --- LM sampling defaults & extra_args keys --------------------------------

SAMPLING_DEFAULTS: dict[str, dict[str, float | int]] = {
    "plan": {"temperature": 1.0, "top_k": 30, "top_p": 0.9, "penalty": 1.0, "window": 0},
    "abc": {"temperature": 0.7, "top_k": 30, "top_p": 0.9, "penalty": 1.005, "window": 100},
    "music": {"temperature": 1.0, "top_k": 100, "top_p": 0.95, "penalty": 1.2, "window": 50},
}

SAMPLING_RANGES: dict[str, tuple[float, float]] = {
    "temperature": (0.05, 2.0),
    "top_k": (1, 1000),
    "top_p": (0.01, 1.0),
    "penalty": (1.0, 2.0),
    "window": (0, 100),
}

MAX_WINDOW_PENALTY_WIDTH = 100
VOCAB_LIMIT_EXTRA_ARG = "ace_vocab_limit"
PENALTY_EXTRA_ARG = "ace_penalty"
WINDOW_EXTRA_ARG = "ace_window"
STAGE_HISTORY_EXTRA_ARG = "ace_stage_history"

# --- Stage 1 acoustic / DiT / decoder contract -----------------------------

DIT_LATENT_CHANNELS = 128
WINDOW_CONTEXT_FRAMES = 256
WINDOW_HOP_FRAMES = 512
WINDOW_TOTAL_FRAMES = WINDOW_CONTEXT_FRAMES + WINDOW_HOP_FRAMES  # 768 (30.72 s)
DEFAULT_REDO_FRAMES = 16
SUPPORTED_REDO_FRAMES = (12, 16, 32)

DEFAULT_DIT_SAMPLER = "ab3"
DEFAULT_DIT_STEPS = 15  # 15 AB3 intervals = 16 DiT NFEs (midpoint startup)
DEFAULT_DIT_CFG_SCALE = 1.0

DECODER_CHUNK_FRAMES = 128
DECODER_CHUNK_OVERLAP = 32
DECODER_FFT_SIZE = 4_096
DECODER_HOP_SIZE = 480

# --- Prompt templates ------------------------------------------------------

SYSTEM_PROMPT = "# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n"
UNCONDITIONAL_USER_PROMPT = "NO USER INPUT"
MUSIC_TOKEN_TASK_INSTRUCTION = "Generate audio semantic tokens based on the given conditions:"

__all__ = [
    "AUDIO_FRAME_RATE",
    "BASE_LAYER_TYPES",
    "CODEC_TAIL_SAMPLES",
    "COT_RETRY_SEED_STRIDE",
    "DECODER_CHUNK_FRAMES",
    "DECODER_CHUNK_OVERLAP",
    "DECODER_FFT_SIZE",
    "DECODER_HOP_SIZE",
    "DEFAULT_DIT_CFG_SCALE",
    "DEFAULT_DIT_SAMPLER",
    "DEFAULT_DIT_STEPS",
    "DEFAULT_LOOP_DEPTH",
    "DEFAULT_MAX_CODE_NEW_TOKENS",
    "DEFAULT_MAX_MODEL_LEN",
    "DEFAULT_REDO_FRAMES",
    "DIT_LATENT_CHANNELS",
    "EOS_TOKEN_ID",
    "IM_END_TOKEN_ID",
    "IM_START_TOKEN_ID",
    "LOOP_CODA_LAYERS",
    "LOOP_CORE",
    "LOOP_CORE_LAYERS",
    "LOOP_PHYSICAL_LAYERS",
    "LOOP_PRELUDE_LAYERS",
    "MAX_CODE_NEW_TOKENS",
    "MAX_DURATION_SECONDS",
    "MAX_PROMPT_CHARS",
    "MAX_WINDOW_PENALTY_WIDTH",
    "MIN_AUTOMATIC_DURATION_SECONDS",
    "MODEL_IDENTIFIER",
    "MODEL_TYPE",
    "MUSIC_TOKEN_END",
    "MUSIC_TOKEN_RATE_HZ",
    "MUSIC_TOKEN_START",
    "MUSIC_TOKEN_TASK_INSTRUCTION",
    "MUSIC_TOKEN_VOCAB",
    "OUTPUT_CHANNELS",
    "OUTPUT_SAMPLE_RATE",
    "PENALTY_EXTRA_ARG",
    "PLAN_FIELDS",
    "SAMPLES_PER_FRAME",
    "SAMPLING_DEFAULTS",
    "SAMPLING_RANGES",
    "STAGE_HISTORY_EXTRA_ARG",
    "STAGE_STOPS",
    "STAGE_TOKEN_LIMITS",
    "SUPPORTED_LOOP_DEPTHS",
    "SUPPORTED_REDO_FRAMES",
    "SYSTEM_PROMPT",
    "THINK_END_TOKEN_ID",
    "THINK_START_TOKEN_ID",
    "UNCONDITIONAL_USER_PROMPT",
    "VOCAB_LIMIT_EXTRA_ARG",
    "WINDOW_CONTEXT_FRAMES",
    "WINDOW_EXTRA_ARG",
    "WINDOW_HOP_FRAMES",
    "WINDOW_TOTAL_FRAMES",
]
