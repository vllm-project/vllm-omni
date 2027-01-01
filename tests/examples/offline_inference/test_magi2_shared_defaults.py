# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import av
import numpy as np
import pytest
from PIL import Image

pytestmark = [pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.core_model]

REPO_ROOT = Path(__file__).parents[3]


def _load_example(name: str, relative_path: str) -> ModuleType:
    path = REPO_ROOT / relative_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def text_to_video() -> ModuleType:
    return _load_example(
        "magi2_text_to_video_example",
        "examples/offline_inference/text_to_video/text_to_video.py",
    )


@pytest.mark.parametrize(
    ("extra_body", "expected_size"),
    [
        (None, (896, 512)),
        ({"resolution": "540p"}, (896, 512)),
        ({"resolution": "272p"}, (448, 256)),
    ],
)
def test_shared_text_to_video_uses_native_preview_defaults(
    text_to_video: ModuleType,
    extra_body: dict[str, object] | None,
    expected_size: tuple[int, int],
) -> None:
    preset = text_to_video._detect_preset(
        "sand-ai/MAGI-2-preview",
        "Magi2Pipeline",
        extra_body,
    )
    assert (preset["width"], preset["height"]) == expected_size
    assert preset["num_frames"] == 125
    assert preset["num_inference_steps"] == 100
    assert preset["fps"] == 12.5


@pytest.mark.parametrize("runner", ["text_to_video", "image_to_video"])
@pytest.mark.parametrize(
    ("options", "size", "fps", "count"),
    [
        ([], (1280, 720), 25.0, 250),
        (["--fps", "12.5", "--extra-body", '{"resolution":"540p"}'], (896, 512), 12.5, 125),
        (["--frame-rate", "12.5", "--width", "512", "--height", "896"], (512, 896), 12.5, 125),
        (["--extra-body", '{"resolution":"540p","aspect_ratio":"4:3","fps":12.5,"seconds":5}'], (832, 624), 12.5, 65),
        (["--fps", "25", "--extra-body", '{"resolution":"540p","seconds":4}'], (896, 512), 25.0, 102),
        (["--fps", "12.5", "--num-frames", "100"], (1280, 720), 12.5, 101),
        (["--fps", "12.5", "--num-frames", "1"], (1280, 720), 12.5, 1),
        (["--fps", "12.5", "--extra-body", '{"seconds":0.05}'], (1280, 720), 12.5, 1),
    ],
)
def test_base_cli_sampling_and_mp4_timing(
    runner: str,
    options: list[str],
    size: tuple[int, int],
    fps: float,
    count: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    example = _load_example(f"magi2_{runner}", f"examples/offline_inference/{runner}/{runner}.py")
    output = tmp_path / "video.mp4"
    args = [runner, "--model", "sand-ai/MAGI-2", "--model-class-name", "Magi2VideoPipeline", "--output", str(output)]
    if runner == "image_to_video":
        first = tmp_path / "first.png"
        Image.new("RGB", (48, 32)).save(first)
        args.extend(["--image", str(first)])

    def generate(prompt, sampling):
        assert (sampling.width, sampling.height) == size
        assert sampling.fps == sampling.frame_rate == fps
        assert sampling.num_frames == count
        assert sampling.num_inference_steps == 16
        if count == 1:
            assert sampling.extra_args["seconds"] == (1 / fps if "--num-frames" in options else 0.05)
        if runner == "image_to_video":
            assert prompt["multi_modal_data"]["image"].size == (48, 32)
        return [
            example.OmniRequestOutput.from_diffusion(
                request_id="test",
                final_output_type="video",
                images=[np.zeros((count, 16, 16, 3), dtype=np.uint8)],
                multimodal_output={
                    "audio": np.zeros((int(count / fps * 44_100), 2), dtype=np.float32),
                    "audio_sample_rate": 44_100,
                    "fps": fps,
                },
            )
        ]

    monkeypatch.setattr(sys, "argv", args + options)
    monkeypatch.setattr(example, "current_omni_platform", SimpleNamespace(device_type="cpu"))
    monkeypatch.setattr(example, "Omni", lambda **kwargs: SimpleNamespace(generate=generate))
    example.main()
    with av.open(str(output)) as container:
        video = container.streams.video[0]
        audio = container.streams.audio[0]
        assert video.average_rate == fps
        assert video.frames == count
        assert audio.codec_context.sample_rate == 44_100
        assert audio.codec_context.channels == 2


def test_base_cli_rejects_conflicting_rates(text_to_video: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    args = ["text_to_video", "--model-class-name", "Magi2VideoPipeline", "--fps", "25", "--frame-rate", "12.5"]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(ValueError, match="fps"):
        text_to_video.main()


@pytest.mark.parametrize("name", ["text_to_video", "image_to_video"])
@pytest.mark.parametrize("custom", [False, True])
def test_preview_forwards_unified_policy(name, custom, tmp_path, monkeypatch):
    import sys

    from PIL import Image

    example = _load_example(name, f"examples/offline_inference/{name}/{name}.py")
    argv = [name, "--model", str(tmp_path), "--model-class-name", "Magi2Pipeline", "--weight-backend", "unified"]
    if name == "image_to_video":
        image = tmp_path / "source.png"
        Image.new("RGB", (448, 256)).save(image)
        argv.extend(["--image", str(image)])
    if custom:
        argv.extend(["--diffusion-offload-policy", '{"components":{"dit":{"mode":"layer"}}}'])
    else:
        argv.extend(["--diffusion-offload", "layerwise"])
    monkeypatch.setattr(sys, "argv", argv)
    options = {}

    class EngineCreatedError(Exception):
        pass

    def capture(**kwargs):
        options.update(kwargs)
        raise EngineCreatedError

    monkeypatch.setattr(example, "Omni", capture)
    with pytest.raises(EngineCreatedError):
        example.main()
    assert options["weight_backend"] == "unified"
    if custom:
        assert options["diffusion_offload_policy"] == '{"components":{"dit":{"mode":"layer"}}}'
        assert "diffusion_offload" not in options
    else:
        assert options["diffusion_offload"] == "layerwise"
        assert "diffusion_offload_policy" not in options
