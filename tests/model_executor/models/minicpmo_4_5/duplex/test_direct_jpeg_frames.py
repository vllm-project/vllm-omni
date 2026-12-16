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


def test_mixed_frames_reuse_rgb_jpeg(mocker):
    frames = [_frame("RGB", "JPEG"), _frame("RGBA", "PNG"), _frame("L", "JPEG"), _frame("CMYK", "JPEG")]
    opened = []
    open_image = stage0.open_image

    def track_open(stream):
        opened.append(open_image(stream))
        return opened[-1]

    mocker.patch.object(stage0, "open_image", side_effect=track_open)
    decoded = Runtime._decode_video_frames_payload({"video_frames": frames})
    assert decoded[0] is opened[0]
    for actual, source in zip(decoded, opened, strict=True):
        assert actual.mode == "RGB"
        assert actual.tobytes() == source.convert("RGB").tobytes()


def test_invalid_jpeg_falls_back_only_during_prefetch():
    frames = ("/9j/",)
    assert object.__new__(Runtime)._prepare_vision_payload(frames) is None
    with pytest.raises(ValueError, match="invalid omni duplex video frame payload"):
        Runtime._decode_video_frames_payload({"video_frames": list(frames)})


def test_inline_and_prefetch_use_the_same_decoder(mocker):
    runtime = object.__new__(Runtime)
    runtime._prefetched_vision = {}
    runtime._cube = mocker.Mock()
    frames = [_frame("RGB", "JPEG")]
    prepared = runtime._cube.stage_encoded.return_value
    assert runtime.frame_kwargs({}, {"video_frames": frames})["prepared_frames"] is prepared
    assert runtime._prepare_vision_payload(tuple(frames)) is prepared
    assert runtime._cube.stage_encoded.call_args_list == [mocker.call(tuple(frames))] * 2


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
