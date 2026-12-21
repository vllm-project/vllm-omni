# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from vllm_omni.diffusion.models.vidu_s3 import conditioning

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def test_read_video_does_not_inherit_stdin(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    seen: dict[str, object] = {}

    def check_output(command, **kwargs):
        seen.update(kwargs)
        return b"frames"

    video = tmp_path / "video.mp4"
    video.write_bytes(b"")
    monkeypatch.setattr(conditioning.shutil, "which", lambda name: "/usr/bin/ffmpeg")
    monkeypatch.setattr(subprocess, "check_output", check_output)
    assert conditioning.read_video(video, "fps=24", None, ["-f", "rawvideo"]) == b"frames"
    # A background process group reading the CI tty is stopped by SIGTTIN.
    assert seen["stdin"] is subprocess.DEVNULL
