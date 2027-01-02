# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import io
import json
import shutil
import subprocess
from email import policy
from email.message import EmailMessage
from email.parser import BytesParser
from pathlib import Path

import pytest
import requests

from tests.e2e.accuracy.magi2.run_regression import INPUTS, check_video, submit

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize(
    ("case", "prompt", "image"),
    [
        ("D01", "sample_000.txt", "sample_000.jpeg"),
        ("D02", "sample_001.txt", "sample_001.jpeg"),
        ("D05", "sample_enhanced_t2v.json", None),
    ],
)
def test_submit_preserves_sample_inputs(
    monkeypatch: pytest.MonkeyPatch, case: str, prompt: str, image: str | None
) -> None:
    url = "http://127.0.0.1:8000/v1/videos"

    def send(request: requests.PreparedRequest, **kwargs: object) -> requests.Response:
        assert request.url == url
        assert request.method == "POST"
        assert isinstance(request.body, bytes)
        content_type = request.headers["Content-Type"].encode("ascii")
        message = BytesParser(policy=policy.default).parsebytes(
            b"Content-Type: " + content_type + b"\r\n\r\n" + request.body
        )
        assert isinstance(message, EmailMessage)
        parts = {part.get_param("name", header="content-disposition"): part for part in message.iter_parts()}
        expected_prompt = (INPUTS / prompt).read_bytes()
        assert expected_prompt.endswith(b"\n")
        assert parts["prompt"].get_payload(decode=True) == expected_prompt.rstrip(b"\n")

        extra: dict[str, str | int] = {"resolution": "720p", "aspect_ratio": "16:9"}
        if image:
            extra["first_frame"] = 0
            assert parts["input_reference"].get_filename() == image
            assert parts["input_reference"].get_payload(decode=True) == (INPUTS / image).read_bytes()
        else:
            assert "input_reference" not in parts
        extra_params = parts["extra_params"].get_payload(decode=True)
        assert isinstance(extra_params, bytes)
        assert json.loads(extra_params) == extra

        response = requests.Response()
        response.status_code = 200
        response.raw = io.BytesIO(b'{"id": "job-1"}')
        return response

    with requests.Session() as session:
        monkeypatch.setattr(session, "send", send)
        assert submit(session, url, "auto", case) == f"{url}/job-1"


@pytest.mark.parametrize(("audio_seconds", "valid"), [("10", True), ("9.97", True), ("0.25", False)])
def test_video_requires_full_audio_coverage(tmp_path: Path, audio_seconds: str, valid: bool) -> None:
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg and ffprobe are required to generate and inspect the test MP4")

    output = tmp_path / "sample.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=1280x720:r=25:d=10",
            "-f",
            "lavfi",
            "-i",
            f"anullsrc=r=44100:cl=stereo:d={audio_seconds}",
            "-c:v",
            "mpeg4",
            "-threads:v",
            "2",
            "-c:a",
            "aac",
            str(output),
        ],
        capture_output=True,
        check=True,
        timeout=60,
    )

    if valid:
        check_video(output)
    else:
        with pytest.raises(ValueError, match=r"Expected about 10 seconds of decoded audio, got 0\.2"):
            check_video(output)
