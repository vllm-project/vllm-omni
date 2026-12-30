# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest

from vllm_omni.model_extras.registry import get_video_generation_defaults, has_request_video_generation_defaults

pytestmark = [pytest.mark.cpu, pytest.mark.core_model]

_BASE = "Magi2VideoPipeline"


@pytest.mark.parametrize(
    ("extra", "fields", "expected"),
    [
        ({}, {}, (1280, 720, 25.0, 250)),
        ({"resolution": "540p", "fps": 12.5}, {}, (896, 512, 12.5, 125)),
        ({"duration": 5, "aspect_ratio": "9:16"}, {"width": 512, "height": 896, "fps": 12.5}, (512, 896, 12.5, 65)),
        ({"resolution": "540p"}, {"seconds": 3, "fps": 25}, (896, 512, 25.0, 78)),
        ({"fps": 12.5}, {"frame_rate": 12.5, "num_frames": 100}, (1280, 720, 12.5, 101)),
        ({"aspect_ratio": "16/9"}, {"aspect_ratio": "16:9", "fps": 12.5, "seconds": 30}, (1280, 720, 12.5, 377)),
    ],
)
def test_base_output_grid(extra, fields, expected):
    assert has_request_video_generation_defaults(_BASE)
    defaults = get_video_generation_defaults(_BASE, extra, request_params=fields)
    assert defaults is not None
    assert (defaults.width, defaults.height, defaults.fps, defaults.num_frames) == expected


@pytest.mark.parametrize(
    ("extra", "fields"),
    [
        ({"resolution": "540p"}, {"width": 1280, "height": 720}),
        ({"fps": 12.5}, {"fps": 25}),
        ({"seconds": 3}, {"num_frames": 250}),
        ({"aspect_ratio": "4:3"}, {"aspect_ratio": "16:9"}),
        ({}, {"width": 896.5, "height": 512}),
        ({}, {"frame_rate": 12}),
        ({"seconds": "nan"}, {}),
    ],
)
def test_base_conflicting_or_invalid_values(extra, fields):
    with pytest.raises(ValueError):
        get_video_generation_defaults(_BASE, extra, request_params=fields)


def test_preview_keeps_fixed_contract():
    assert not has_request_video_generation_defaults("Magi2Pipeline")
    defaults = get_video_generation_defaults("Magi2Pipeline", {"resolution": "272p"}, request_params={"fps": 25})
    assert defaults is not None
    assert (defaults.width, defaults.height, defaults.fps, defaults.num_frames) == (448, 256, 12.5, 125)
