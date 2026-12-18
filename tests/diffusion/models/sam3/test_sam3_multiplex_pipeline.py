# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tests.diffusion.models.sam3.test_sam3_multiplex_tracker import native_checkpoint, tiny_config
from vllm_omni.diffusion.models.sam3 import pipeline_sam3 as pipeline_module
from vllm_omni.diffusion.models.sam3.pipeline_sam3 import Sam3Pipeline
from vllm_omni.diffusion.models.sam3.sam3_multiplex_tracker import (
    Sam3MultiplexTracker,
    Sam3MultiplexTrackerNeck,
)
from vllm_omni.diffusion.models.sam3.sam3_multiplex_video import Sam3MultiplexVideoConfig

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def multiplex_pipeline(with_tracker: bool = True) -> Sam3Pipeline:
    config = tiny_config()
    pipeline = Sam3Pipeline.__new__(Sam3Pipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.tracker = None
    pipeline.multiplex_tracker = Sam3MultiplexTracker(config) if with_tracker else None
    pipeline.multiplex_tracker_neck = Sam3MultiplexTrackerNeck(config, 16) if with_tracker else None
    pipeline.multiplex_video_config = Sam3MultiplexVideoConfig()
    return pipeline


def test_multiplex_video_accepts_exactly_one_text_prompt():
    pipeline = multiplex_pipeline()
    assert pipeline.supports_video
    output = pipeline._forward_video("cat", None, {"prompts": ["dog"]})
    assert output.error_status_code == 400
    assert "exactly one text prompt" in output.error


def test_checkpoint_without_tracker_weights_builds_no_multiplex_tracker_and_answers_400_for_video():
    pipeline = multiplex_pipeline(with_tracker=False)
    assert pipeline._load_multiplex_weights([]) == set()
    assert pipeline.multiplex_tracker is None and pipeline.multiplex_tracker_neck is None
    assert not pipeline.supports_video
    output = pipeline._forward_video("cat", None, {})
    assert output.error_status_code == 400
    assert "tracker.model.*" in output.error


def test_multiplex_weights_build_the_tracker_in_float32_and_report_loaded_names(monkeypatch):
    source = multiplex_pipeline()
    weights = native_checkpoint(source.multiplex_tracker, source.multiplex_tracker_neck)
    pipeline = multiplex_pipeline(with_tracker=False)
    pipeline.config = SimpleNamespace(vision_config=SimpleNamespace(backbone_config=SimpleNamespace(hidden_size=16)))
    monkeypatch.setattr(pipeline_module, "Sam3MultiplexTrackerConfig", tiny_config)
    monkeypatch.setattr(Sam3Pipeline, "_device", property(lambda self: torch.device("cpu")))

    assert pipeline._load_multiplex_weights([]) == set()
    assert pipeline.multiplex_tracker is None

    names = pipeline._load_multiplex_weights(weights)
    assert all(p.dtype == torch.float32 for p in pipeline.multiplex_tracker.parameters())
    assert names == {"multiplex_tracker." + n for n, _ in source.multiplex_tracker.named_parameters()} | {
        "multiplex_tracker_neck." + n for n, _ in source.multiplex_tracker_neck.named_parameters()
    }
    assert pipeline.tracker is None and pipeline.video_config is None


def test_sam3_video_keeps_several_prompts_and_maps_objects_to_them(monkeypatch):
    class FakeSegmenter:
        def __init__(self, *args):
            pass

        def propagate(self, state, frames):
            state.obj_id_to_prompt_id = {0: 0, 1: 1}
            for _ in frames:
                yield None

        def postprocess(self, state, out):
            return {
                "object_ids": torch.tensor([0, 1]),
                "scores": torch.ones(2),
                "boxes": torch.zeros(2, 4),
                "masks": torch.ones(2, 4, 4, dtype=torch.bool),
            }

    monkeypatch.setattr(pipeline_module, "Sam3VideoSegmenter", FakeSegmenter)
    monkeypatch.setattr(pipeline_module, "_video_frames", lambda video: (iter([torch.zeros(3, 4, 4)] * 3), 24.0))
    pipeline = multiplex_pipeline(with_tracker=False)
    pipeline.tracker = pipeline.tracker_neck = pipeline.video_config = object()
    pipeline.detector = SimpleNamespace(
        text_projection=torch.nn.Linear(2, 2),
        encode_text=lambda ids, mask: torch.zeros(1, 4, 2),
    )
    pipeline.tokenizer = lambda *args, **kwargs: {
        "input_ids": torch.zeros(1, 4, dtype=torch.long),
        "attention_mask": torch.ones(1, 4, dtype=torch.long),
    }
    pipeline._pixel_values = lambda frame: frame
    result = pipeline.segment_video(None, ["cat", "dog"])
    assert result["objects"] == {0: "cat", 1: "dog"}
    assert result["num_frames"] == 3
    assert result["frames"][0]["object_ids"] == [0, 1]


def fake_detector_and_tokenizer():
    detector = SimpleNamespace(
        text_projection=torch.nn.Linear(2, 2),
        encode_text=lambda ids, mask: torch.zeros(1, 4, 2),
    )

    def tokenizer(*args, **kwargs):
        return {
            "input_ids": torch.zeros(1, 4, dtype=torch.long),
            "attention_mask": torch.ones(1, 4, dtype=torch.long),
        }

    return detector, tokenizer


def test_pipeline_built_from_a_checkpoint_config_caps_objects_at_128(monkeypatch):
    import transformers

    backbone = SimpleNamespace(image_size=8, hidden_size=16)
    detector_config = SimpleNamespace(vision_config=SimpleNamespace(backbone_config=backbone))
    monkeypatch.setattr(pipeline_module, "get_hf_file_to_dict", lambda name, model: {"model_type": "sam3"})
    monkeypatch.setattr(pipeline_module.Sam3DetectorConfig, "from_dict", classmethod(lambda cls, d: detector_config))
    monkeypatch.setattr(pipeline_module, "Sam3Detector", lambda config: torch.nn.Identity())
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", classmethod(lambda cls, *a, **k: None))

    pipeline = Sam3Pipeline(od_config=SimpleNamespace(model="sam3", revision=None))

    assert pipeline.multiplex_video_config.max_num_objects == 128
    assert pipeline.multiplex_tracker is None and not pipeline.supports_video


@pytest.mark.parametrize("dtype, autocast_enabled", [(torch.bfloat16, True), (torch.float32, False)])
def test_multiplex_video_runs_the_multiplex_segmenter_with_the_pipeline_cap(monkeypatch, dtype, autocast_enabled):
    seen = {}

    class FakeSegmenter:
        def __init__(self, config, detector, tracker, neck):
            seen["config"], seen["tracker"], seen["neck"] = config, tracker, neck

        def propagate(self, state, frames):
            seen["state"] = state
            seen["autocast"] = torch.is_autocast_enabled("cpu")
            for _ in frames:
                yield None

        def postprocess(self, state, out):
            return {
                "object_ids": torch.tensor([3, 5]),
                "scores": torch.ones(2),
                "boxes": torch.zeros(2, 4),
                "masks": torch.ones(2, 4, 4, dtype=torch.bool),
            }

    monkeypatch.setattr(pipeline_module, "Sam3MultiplexVideoSegmenter", FakeSegmenter)
    monkeypatch.setattr(pipeline_module, "_video_frames", lambda video: (iter([torch.zeros(3, 4, 4)] * 3), 24.0))
    monkeypatch.setattr(Sam3Pipeline, "_device", property(lambda self: torch.device("cpu")))
    pipeline = multiplex_pipeline()
    monkeypatch.setattr(Sam3Pipeline, "_dtype", property(lambda self: dtype))
    pipeline.detector, pipeline.tokenizer = fake_detector_and_tokenizer()
    pipeline._pixel_values = lambda frame: frame

    result = pipeline.segment_video(None, ["cat"])

    assert seen["config"].max_num_objects == 128
    assert seen["tracker"] is pipeline.multiplex_tracker and seen["neck"] is pipeline.multiplex_tracker_neck
    assert seen["state"].num_frames == 3 and seen["state"].dtype == torch.float32
    assert seen["autocast"] is autocast_enabled
    assert result["objects"] == {3: "cat", 5: "cat"}
    assert result["num_frames"] == 3 and result["fps"] == 24.0
    assert result["frames"][0]["object_ids"] == [3, 5]


def test_rocm_ck_flash_attention_is_scoped_to_the_call(monkeypatch):
    state = {"backend": "aotriton"}
    monkeypatch.setattr(torch.version, "hip", "7.0", raising=False)

    def preferred(backend=None):
        if backend is not None:
            state["backend"] = backend
        return state["backend"]

    monkeypatch.setattr(torch.backends.cuda, "preferred_rocm_fa_library", preferred)
    with pipeline_module._rocm_ck_flash_attention():
        assert state["backend"] == "ck"
    assert state["backend"] == "aotriton"
    with pytest.raises(RuntimeError, match="boom"), pipeline_module._rocm_ck_flash_attention():
        raise RuntimeError("boom")
    assert state["backend"] == "aotriton", "restored after an error"


def test_rocm_ck_flash_attention_is_a_no_op_without_rocm(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    monkeypatch.setattr(
        torch.backends.cuda, "preferred_rocm_fa_library", lambda *a: pytest.fail("must not touch the ROCm backend")
    )
    with pipeline_module._rocm_ck_flash_attention():
        pass
