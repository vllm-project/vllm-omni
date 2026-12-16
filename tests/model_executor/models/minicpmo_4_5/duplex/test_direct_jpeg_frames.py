# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import binascii
from io import BytesIO

import pytest
from PIL import Image

from vllm_omni.model_executor.models.minicpmo_4_5.duplex import stage0

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
Runtime = stage0.MiniCPMO45Stage0DuplexRuntime


def _frame(mode, fmt):
    buf = BytesIO()
    image = Image.linear_gradient("L").resize((48, 32)).convert(mode)
    image.save(buf, format=fmt)
    return binascii.b2a_base64(buf.getvalue(), newline=False).decode("ascii")


@pytest.mark.parametrize("prefetch", [False, True])
def test_mixed_frames_reuse_rgb_jpeg(monkeypatch, prefetch):
    frames = [_frame("RGB", "JPEG"), _frame("RGBA", "PNG"), _frame("L", "JPEG"), _frame("CMYK", "JPEG")]
    expected = [stage0.open_image(BytesIO(binascii.a2b_base64(frame))).convert("RGB") for frame in frames]
    opened = []
    open_image = stage0.open_image

    def track_open(stream):
        image = open_image(stream)
        opened.append(image)
        return image

    monkeypatch.setattr(stage0, "open_image", track_open)
    if prefetch:
        runtime = object.__new__(Runtime)
        monkeypatch.setattr(runtime, "_preprocess_frames", lambda images: images)
        decoded = runtime._prepare_vision_payload(tuple(frames))
    else:
        decoded = Runtime._decode_video_frames_payload({"video_frames": frames})
    assert decoded is not None
    assert len(opened) == len(frames)
    assert decoded[0] is opened[0]
    for actual, reference in zip(decoded, expected, strict=True):
        assert actual.mode == "RGB"
        assert actual.size == reference.size
        assert actual.tobytes() == reference.tobytes()


@pytest.mark.parametrize("invalid", ["bad base64", "/9j/"])
def test_invalid_frame_keeps_error_and_prefetch_fallback(invalid):
    frames = (_frame("RGB", "JPEG"), invalid)
    with pytest.raises(ValueError, match="invalid omni duplex video frame payload"):
        Runtime._decode_video_frames_payload({"video_frames": list(frames)})
    assert object.__new__(Runtime)._prepare_vision_payload(frames) is None


def test_inline_and_prefetch_use_the_same_decoder():
    runtime = object.__new__(Runtime)
    frames = [_frame("RGB", "JPEG")]
    prepared = [object()]

    class Decoder:
        def stage_encoded(self, inputs):
            assert inputs == tuple(frames)
            return prepared

    runtime._cube = Decoder()
    runtime._prefetched_vision = {}
    assert runtime.frame_kwargs({}, {"video_frames": frames})["prepared_frames"] is prepared
    assert runtime._prepare_vision_payload(tuple(frames)) is prepared


def test_direct_frame_preserves_checkpoint_precision(mocker):
    import torch

    from vllm_omni.model_executor.models.minicpmo_4_5.duplex.duplex_cube_frame_preprocess import (
        CubeFramePreprocessor,
        PreparedCubeFrame,
    )

    wrapper = mocker.Mock()
    cube = CubeFramePreprocessor(wrapper)
    frame = PreparedCubeFrame(torch.zeros((360, 640, 3), dtype=torch.uint8), (640, 360))
    result = cube.materialize(frame, mocker.Mock(type="npu"), torch.float32)
    assert result is wrapper.processor.process_image.return_value
    wrapper.process.assert_not_called()
