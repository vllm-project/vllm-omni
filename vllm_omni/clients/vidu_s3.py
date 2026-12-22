# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Client-side duplex session preset for Vidu S3 duplex serving (Avatar and Editing)."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from vllm_omni.clients.duplex import AudioFormat, SessionConfig

__all__ = ["create_duplex_session_config"]


def create_duplex_session_config(*, prompt: str, **overrides: Any) -> SessionConfig:
    """Session preset matching ``vidu_s3_{mini,pro}_duplex_{avatar,editing}.yaml``.

    Avatar takes 48 kHz mono float32 speech; Editing takes ``video_frames`` only.
    Each output delta is 48 kHz audio (silence for Editing) whose ``video``
    field carries the JPEG frames that play over it. Sessions are input-clocked:
    each ``input_audio_buffer.processed`` acknowledges one rendered chunk.

    Send the Avatar portrait before speech to prefill the silent head. Changes
    to instructions are asynchronous. Inspect ``video.updates`` on deltas for
    ``prompt.applied`` (revision and zero-based chunk_seq) or ``prompt.failed``.
    A new Avatar portrait is an image item too: the rollout restarts from it in
    place and reports ``reference.switched`` or ``reference.failed``.
    ``DuplexClient.reset_kv`` clears the model history alone (``kv.reset``).
    Editing accepts new instructions and image items without a cancel. The
    next one-frame prefill reports ``editing.switched`` and resets model history
    while preserving the output clock. Subsequent groups contain four frames.
    An Editing cancel discards partial input and starts a new clock.
    """
    # The first chunk (prompt and conditioning encode) can take longer than the
    # default 15 s liveness valve; later chunks take a few seconds.
    extra_body: dict[str, object] = {"clock": "input", "input_clock_unit_timeout_s": 60.0}
    extra_body.update(overrides.pop("extra_body", {}))
    config = SessionConfig(
        modalities=("audio",),
        input_audio=AudioFormat("pcm_f32le", 48_000),
        output_audio=AudioFormat("pcm16", 48_000),
        instructions=prompt,
        extra_body=extra_body,
    )
    return replace(config, **overrides) if overrides else config
