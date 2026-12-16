# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import sys
from importlib import import_module
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from vllm_omni.entrypoints import offline_multimodal
from vllm_omni.model_extras import multimodal_chat

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize(
    ("model", "audio", "image", "video", "separator"),
    [
        (
            "qwen2_5_omni",
            "<|audio_bos|><|AUDIO|><|audio_eos|>",
            "<|vision_bos|><|IMAGE|><|vision_eos|>",
            "<|vision_bos|><|VIDEO|><|vision_eos|>",
            "",
        ),
        (
            "qwen3_omni_moe",
            "<|audio_start|><|audio_pad|><|audio_end|>",
            "<|vision_start|><|image_pad|><|vision_end|>",
            "<|vision_start|><|video_pad|><|vision_end|>",
            "",
        ),
        ("minicpmo", "(<audio>./</audio>)", "(<image>./</image>)", "(<video>./</video>)", "\n"),
    ],
    ids=["qwen2.5", "qwen3", "minicpmo"],
)
@pytest.mark.parametrize(
    ("query", "sequence", "question"),
    [
        ("text", (), "Explain the system architecture for a scalable audio generation pipeline. Answer in 15 words."),
        ("use_image", ("image",), "What is the content of this image?"),
        ("use_audio", ("audio",), "What is the content of this audio?"),
        ("use_video", ("video",), "Why is this video funny?"),
        ("use_multi_audios", ("audio", "audio"), "Are these two audio clips the same?"),
        (
            "use_mixed_modalities",
            ("audio", "image", "video"),
            "What is recited in the audio? What is the content of this image? Why is this video funny?",
        ),
    ],
)
def test_prompt_matches_supplied_media(
    model, audio, image, video, separator, query, sequence, question, monkeypatch, tmp_path
):
    image_path = tmp_path / "image.png"
    Image.new("L", (1, 1), 123).save(image_path)
    video_path = tmp_path / "video.mp4"
    video_path.touch()
    audio_path = tmp_path / "audio.wav"
    audio_path.touch()
    waveform = np.array([0.25, -0.25], dtype=np.float32)
    frames = np.zeros((4, 4, 4, 3), dtype=np.uint8)
    video_meta = {"total_num_frames": 4, "fps": 2.0, "duration": 2.0, "frames_indices": [0, 1, 2, 3]}
    decode_audio = Mock(return_value=(waveform, 8000))
    decode_video = Mock(return_value=frames)
    decode_video_meta = Mock(return_value=video_meta)
    monkeypatch.setattr(multimodal_chat, "load_audio", decode_audio)
    monkeypatch.setattr(multimodal_chat, "video_to_ndarrays", decode_video)
    monkeypatch.setattr(multimodal_chat, "video_get_metadata", decode_video_meta)
    demo_clip = (np.ones(3), 16000)
    demo_audio = Mock(return_value=Mock(audio_and_sample_rate=demo_clip))
    monkeypatch.setattr(multimodal_chat, "AudioAsset", demo_audio)
    example_name = "qwen3_omni" if model == "qwen3_omni_moe" else model
    example = import_module(f"examples.offline_inference.{example_name}.end2end")
    argv = [
        "end2end.py",
        "-q",
        query,
        "-a",
        str(audio_path),
        "-i",
        str(image_path),
        "-v",
        str(video_path),
        "--num-frames",
        "4",
        "--num-prompts",
        "2",
        "--sampling-rate",
        "8000",
        "--output-wav",
        str(tmp_path),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    engine = Mock(spec=offline_multimodal.Omni, num_stages=2 if model == "minicpmo" else 3)
    engine.generate.return_value = []
    monkeypatch.setattr(offline_multimodal, "Omni", Mock(return_value=engine))
    example.main(example.parse_args())
    prompt, repeated = engine.generate.call_args.args[0]
    assert repeated is not prompt
    assert repeated["prompt"] == prompt["prompt"]

    markers = {"audio": audio, "image": image, "video": video}
    if model == "minicpmo" and query == "text":
        question = "Say hello, then introduce vLLM-Omni in one sentence."
    user = "".join(markers[kind] + separator for kind in sequence) + question
    tts_bos = "<|tts_bos|>" if model == "minicpmo" else ""
    assert prompt["prompt"].endswith(f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n{tts_bos}")
    data = prompt.get("multi_modal_data", {})
    assert set(data) == set(sequence)
    if sequence:
        assert repeated["multi_modal_data"] is not data
    if "image" in data:
        assert data["image"].getpixel((0, 0)) == (123, 123, 123)
    if "video" in data:
        decode_video.assert_called_once_with(str(video_path), num_frames=4)
        if model == "minicpmo":
            decode_video_meta.assert_not_called()
            assert repeated["multi_modal_data"]["video"] is data["video"] is frames
        else:
            decode_video_meta.assert_called_once_with(str(video_path), num_frames=4)
            actual_frames, actual_meta = data["video"]
            repeated_frames, repeated_meta = repeated["multi_modal_data"]["video"]
            assert actual_frames is frames and repeated_frames is frames
            assert actual_meta == video_meta and repeated_meta == video_meta
            assert repeated_meta is not actual_meta
    if "audio" in data:
        decode_audio.assert_called_once_with(str(audio_path), sr=8000)
        if query == "use_multi_audios":
            assert repeated["multi_modal_data"]["audio"] is not data["audio"]
            clip, second = data["audio"]
            demo_audio.assert_called_once_with("mary_had_lamb")
            np.testing.assert_equal(second, demo_clip)
        else:
            clip = data["audio"]
        np.testing.assert_array_equal(clip[0], waveform)
        assert clip[1] == 8000


@pytest.mark.parametrize("model", ["qwen2_5_omni", "qwen3_omni_moe"])
@pytest.mark.parametrize("local_video", [False, True])
def test_video_audio_keeps_sample_rate_and_uses_one_video_placeholder(model, local_video, monkeypatch, tmp_path):
    waveform = np.array([0.25, -0.25], dtype=np.float32)
    frames = np.zeros((2, 4, 4, 3), dtype=np.uint8)
    video_meta = {
        "total_num_frames": 2,
        "fps": 30.0,
        "duration": 60.0,
        "video_backend": "opencv",
        "frames_indices": [0, 1799],
        "do_sample_frames": False,
    }
    asset = Mock(np_ndarrays=frames, metadata=video_meta)
    asset.get_audio.return_value = waveform
    monkeypatch.setattr(multimodal_chat, "VideoAsset", Mock(return_value=asset))
    video_path = tmp_path / "clip.mp4"
    video_path.touch()
    decode_audio = Mock(return_value=(waveform, 8000))
    decode_video_meta = Mock(return_value=video_meta)
    monkeypatch.setattr(multimodal_chat, "load_audio", decode_audio)
    monkeypatch.setattr(multimodal_chat, "video_to_ndarrays", Mock(return_value=frames))
    monkeypatch.setattr(multimodal_chat, "video_get_metadata", decode_video_meta)

    prompt = multimodal_chat.build_multimodal_prompt(
        model,
        "use_audio_in_video",
        video_path=str(video_path) if local_video else None,
        sampling_rate=8000,
        num_frames=2,
    )
    marker = "<|VIDEO|>" if model == "qwen2_5_omni" else "<|video_pad|>"
    assert prompt["prompt"].count(marker) == 1
    assert "<|AUDIO|>" not in prompt["prompt"] and "<|audio_pad|>" not in prompt["prompt"]
    assert prompt["mm_processor_kwargs"] == {"use_audio_in_video": True}
    actual_frames, actual_meta = prompt["multi_modal_data"]["video"]
    assert actual_frames is frames
    assert actual_meta == video_meta
    samples, rate = prompt["multi_modal_data"]["audio"]
    assert rate == 8000
    np.testing.assert_array_equal(samples, waveform)
    if local_video:
        decode_video_meta.assert_called_once_with(str(video_path), num_frames=2)
        decode_audio.assert_called_once_with(str(video_path), sr=8000)
    else:
        asset.get_audio.assert_called_once_with(sampling_rate=8000)


def test_qwen_local_video_metadata_preserves_sampled_fps(monkeypatch, tmp_path):
    from transformers.video_utils import VideoMetadata

    from vllm_omni.model_executor.models.qwen2_5_omni.qwen2_5_omni_thinker import _presampled_videos_hf_kwargs

    video_path = tmp_path / "long_clip.mp4"
    video_path.touch()
    frames = np.zeros((16, 4, 4, 3), dtype=np.uint8)
    metadata = {
        "total_num_frames": 16,
        "fps": 30.0,
        "duration": 60.0,
        "video_backend": "opencv",
        "frames_indices": np.linspace(0, 1799, 16, dtype=int).tolist(),
        "do_sample_frames": False,
    }
    monkeypatch.setattr(multimodal_chat, "video_to_ndarrays", Mock(return_value=frames))
    monkeypatch.setattr(multimodal_chat, "video_get_metadata", Mock(return_value=metadata))
    monkeypatch.setattr(multimodal_chat, "load_audio", Mock(return_value=(np.zeros(8, dtype=np.float32), 16000)))

    prompt = multimodal_chat.build_multimodal_prompt(
        "qwen2_5_omni", "use_audio_in_video", video_path=str(video_path), num_frames=16
    )
    actual_frames, actual_meta = prompt["multi_modal_data"]["video"]
    assert actual_frames is frames
    video_metadata = VideoMetadata(**{k: v for k, v in actual_meta.items() if k != "do_sample_frames"})
    hf_kwargs = _presampled_videos_hf_kwargs({"video_metadata": [video_metadata]}, {"use_audio_in_video": True})
    assert hf_kwargs["videos_kwargs"]["do_sample_frames"] is False
    assert hf_kwargs["videos_kwargs"]["fps"] == pytest.approx(16.0 / 60.0)


@pytest.mark.parametrize("example_name", ["qwen2_5_omni", "qwen3_omni"])
def test_missing_local_media_fails_before_engine_init(example_name, monkeypatch, tmp_path):
    example = import_module(f"examples.offline_inference.{example_name}.end2end")
    missing = tmp_path / "missing-video.mp4"
    monkeypatch.setattr(
        sys, "argv", ["end2end.py", "--query-type", "use_mixed_modalities", "--video-path", str(missing)]
    )
    factory = Mock()
    monkeypatch.setattr(offline_multimodal, "Omni", factory)
    with pytest.raises(FileNotFoundError, match="missing-video.mp4"):
        example.main(example.parse_args())
    factory.assert_not_called()
