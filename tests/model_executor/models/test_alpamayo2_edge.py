# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU tests for the Alpamayo 2 Edge reasoning stage, registration and prompts."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm.model_executor.models.cosmos3_edge import Cosmos3EdgeForConditionalGeneration
from vllm.multimodal.processing import InputProcessingContext

from vllm_omni.config.pipeline_registry import OMNI_PIPELINES
from vllm_omni.config.stage_config import StageExecutionType
from vllm_omni.diffusion.registry import _DIFFUSION_MODELS
from vllm_omni.model_executor.models.alpamayo2_edge import Alpamayo2EdgeConfig
from vllm_omni.model_executor.models.alpamayo2_edge import openpi as alpamayo_openpi
from vllm_omni.model_executor.models.alpamayo2_edge.alpamayo2_edge import (
    Alpamayo2EdgePolicyForConditionalGeneration,
    Alpamayo2EdgeProcessingInfo,
)
from vllm_omni.model_executor.models.alpamayo2_edge.processing import (
    CAMERA_FRAME_COUNTS,
    build_trajectory_messages,
    build_trajectory_prompt,
    relative_time_labels,
)
from vllm_omni.model_executor.models.registry import _OMNI_MODELS

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

HISTORY_PAD = 99
HISTORY_ID0 = 1000


def _config(**kwargs) -> Alpamayo2EdgeConfig:
    return Alpamayo2EdgeConfig(
        traj_ids={"history_pad": HISTORY_PAD, "history_id0": HISTORY_ID0, "future_start": 5},
        tokens_per_history_traj=6,
        **kwargs,
    )


class _Tokenizer:
    """Renders messages as text and encodes each history placeholder as HISTORY_PAD."""

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
        assert not tokenize and add_generation_prompt and enable_thinking is False
        text = "".join(
            "<image>" if item["type"] == "image" else item["text"]
            for message in messages
            for item in message["content"]
        )
        return text + "<think></think>"

    def encode(self, text):
        return [1] + [HISTORY_PAD] * text.count("<|traj_history|>") + [2]


def test_processing_accepts_native_edge_config():
    native = pytest.importorskip("vllm.transformers_utils.configs.alpamayo2_edge")
    for config in (native.Alpamayo2EdgeConfig(), _config()):
        ctx = InputProcessingContext(model_config=SimpleNamespace(hf_config=config), tokenizer=None)
        assert Alpamayo2EdgeProcessingInfo(ctx).get_hf_config() is config


def test_config_exposes_nested_cosmos3_edge_fields():
    config = Alpamayo2EdgeConfig(
        vlm_config={"text_config": {"hidden_size": 64}, "vision_config": {"hidden_size": 32}, "image_token_id": 7},
        history_vocab_size=10,
        future_vocab_size=30,
    )
    assert config.text_config.hidden_size == 64
    assert config.vision_config.hidden_size == 32
    assert config.image_token_id == 7
    assert config.traj_vocab_size == 40


def test_registered_as_reasoning_and_expert_stages():
    pipeline = OMNI_PIPELINES["alpamayo2_edge"]
    reasoning, expert = pipeline.stages
    assert reasoning.execution_type == StageExecutionType.LLM_AR
    assert reasoning.omni_kv_config == {"need_send_cache": True, "per_sample_kv": True}
    assert expert.execution_type == StageExecutionType.DIFFUSION and expert.input_sources == (0,)
    assert expert.omni_kv_config == {"need_recv_cache": True} and expert.final_output
    assert _OMNI_MODELS["Alpamayo2EdgePolicy"][2] == "Alpamayo2EdgePolicyForConditionalGeneration"
    assert _DIFFUSION_MODELS[expert.model_arch][2] == "Alpamayo2EdgePipeline"


def test_relative_time_labels_round_to_tenths():
    labels = relative_time_labels(torch.tensor([3_000_000, 4_899_990, 4_999_996, 5_000_000]))
    assert labels == ["<t=-2.0s>", "<t=-0.1s>", "<t=0.0s>", "<t=0.0s>"]


def test_trajectory_messages_follow_released_prompt():
    messages = build_trajectory_messages([1, 1, 6], [4_000_000, 5_000_000, 5_000_000], "Turn left in 30m", _config())
    assert [message["role"] for message in messages] == ["system", "user"]
    content = messages[1]["content"]
    assert content[:4] == [
        {"type": "text", "text": "Front camera: "},
        {"type": "text", "text": "<t=-1.0s>"},
        {"type": "image"},
        {"type": "text", "text": "<t=0.0s>"},
    ]
    assert content[5] == {"type": "text", "text": "Front telephoto camera: "}
    assert content[-5]["text"] == "<|traj_history_start|>" + "<|traj_history|>" * 6 + "<|traj_history_end|>"
    assert content[-3]["text"] == "Navigation input is: Turn left in 30m"
    assert content[-1]["text"].endswith("then output the future trajectory.")


def test_trajectory_prompt_sorts_frames_resizes_per_camera_and_fuses_history():
    cameras = [6, 1, 1, 0]
    timestamps = [5_000_000, 5_000_000, 4_000_000, 5_000_000]
    frames = torch.arange(4, dtype=torch.uint8)[:, None, None, None].expand(4, 3, 216, 384).contiguous()
    history = torch.zeros(3, 3)
    history[:, 0] = torch.arange(-2.0, 1.0)
    prompt = build_trajectory_prompt(
        _Tokenizer(),
        _config(),
        frames=frames,
        camera_indices=cameras,
        timestamps_us=timestamps,
        nav_text="Continue straight",
        ego_history_xyz=history,
    )
    images = prompt["multi_modal_data"]["image"]
    assert [int(image[0, 0, 0]) for image in images] == [3, 2, 1, 0]
    assert [tuple(image.shape[-2:]) for image in images] == [(224, 384), (320, 544), (320, 544), (320, 544)]
    ids = prompt["prompt_token_ids"]
    assert ids[0] == 1 and ids[-1] == 2 and HISTORY_PAD not in ids
    assert all(HISTORY_ID0 <= token < HISTORY_ID0 + 1000 for token in ids[1:-1])


def test_trajectory_prompt_rejects_a_history_that_does_not_fill_the_placeholders():
    with pytest.raises(ValueError, match="history placeholders"):
        build_trajectory_prompt(
            _Tokenizer(),
            _config(),
            frames=torch.zeros(1, 3, 32, 32, dtype=torch.uint8),
            camera_indices=[1],
            timestamps_us=[0],
            nav_text="Continue straight",
            ego_history_xyz=torch.zeros(5, 3),
        )


def test_weights_mapper_splits_text_blocks():
    mapper = Alpamayo2EdgePolicyForConditionalGeneration.hf_to_vllm_mapper
    names = [
        "vlm.model.language_model.embed_tokens.weight",
        "vlm.model.language_model.layers.3.input_layernorm.weight",
        "vlm.model.language_model.layers.3.post_attention_layernorm.weight",
        "vlm.model.language_model.layers.3.mlp.fc1.weight",
        "vlm.model.language_model.layers.3.mlp.fc2.weight",
        "vlm.model.language_model.norm.weight",
        "vlm.model.visual.encoder.layers.0.mlp.fc1.weight",
        "vlm.model.projector.linear_fc1.weight",
        "vlm.lm_head.weight",
    ]
    assert mapper.apply_list(names) == [
        "language_model.model.embed_tokens.weight",
        "language_model.model.layers.6.norm.weight",
        "language_model.model.layers.7.norm.weight",
        "language_model.model.layers.7.mixer.up_proj.weight",
        "language_model.model.layers.7.mixer.down_proj.weight",
        "language_model.model.norm_f.weight",
        "visual.encoder.encoder.layers.0.mlp.fc1.weight",
        "visual.projector.linear_fc1.weight",
        "language_model.lm_head.weight",
    ]
    mapped = mapper._map_name_with_shard("vlm.model.language_model.layers.3.self_attn.k_proj.weight")
    assert mapped == ("language_model.model.layers.6.mixer.qkv_proj.weight", "k")


def test_load_weights_skips_expert_and_rejects_unknown_prefixes(monkeypatch):
    received: list[str] = []

    def parent_load(self, weights):
        received.extend(name for name, _ in weights)
        return set(received)

    monkeypatch.setattr(Cosmos3EdgeForConditionalGeneration, "load_weights", parent_load)
    model = Alpamayo2EdgePolicyForConditionalGeneration.__new__(Alpamayo2EdgePolicyForConditionalGeneration)
    weight = torch.zeros(1)
    model.load_weights([("vlm.lm_head.weight", weight), ("expert.action_out_proj.weight", weight)])
    assert received == ["vlm.lm_head.weight"]
    with pytest.raises(ValueError, match="Unexpected Alpamayo 2 Edge weight"):
        model.load_weights([("other.weight", weight)])


def _make_prompt_builder() -> alpamayo_openpi.Alpamayo2EdgeOpenPIPrompt:
    builder = alpamayo_openpi.Alpamayo2EdgeOpenPIPrompt.__new__(alpamayo_openpi.Alpamayo2EdgeOpenPIPrompt)
    builder.config = _config()
    builder.tokenizer = None
    builder.camera_frame_counts = dict(CAMERA_FRAME_COUNTS)
    builder.history_steps = 20
    return builder


def _observation(**overrides):
    cameras = np.array([camera for camera, count in CAMERA_FRAME_COUNTS.items() for _ in range(count)])
    obs = {
        "image_frames": np.zeros((len(cameras), 3, 8, 8), dtype=np.uint8),
        "camera_indices": cameras,
        "image_timestamps_us": np.arange(len(cameras), dtype=np.int64),
        "nav_text": "Turn right in 30m",
        "ego_history_xyz": np.zeros((20, 3)),
        "ego_history_rot": np.tile(np.eye(3), (20, 1, 1)),
    }
    obs.update(overrides)
    return obs


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"image_frames": np.zeros((22, 3, 8, 8), dtype=np.float32)}, "image_frames"),
        ({"image_frames": np.zeros((22, 1, 3, 8, 8), dtype=np.uint8)}, "image_frames"),
        ({"image_frames": [np.zeros((8, 8, 3), dtype=np.uint8)] * 22}, "image_frames"),
        ({"camera_indices": np.zeros(22, dtype=np.int64)}, "frames per camera"),
        ({"camera_indices": np.zeros(21, dtype=np.int64)}, "one entry per frame"),
        ({"image_timestamps_us": np.zeros(22, dtype=np.float32)}, "integer microseconds"),
        ({"nav_text": " "}, "nav_text"),
        ({"ego_history_xyz": np.zeros((16, 3))}, "ego_history"),
    ],
)
def test_openpi_prompt_rejects_invalid_observations(overrides, message):
    with pytest.raises(ValueError, match=message):
        _make_prompt_builder().build_prompt(_observation(**overrides))


def test_openpi_camera_layout_must_match_model():
    cameras = list(CAMERA_FRAME_COUNTS)
    counts = list(CAMERA_FRAME_COUNTS.values())
    assert alpamayo_openpi.checked_camera_layout({"camera_indices": cameras, "frames_per_camera": counts}) == (
        CAMERA_FRAME_COUNTS
    )
    with pytest.raises(ValueError, match="must match the model"):
        alpamayo_openpi.checked_camera_layout({"camera_indices": cameras, "frames_per_camera": [4] * len(cameras)})
    with pytest.raises(ValueError, match="must match the model"):
        alpamayo_openpi.checked_camera_layout({"camera_indices": cameras[:-1], "frames_per_camera": counts[:-1]})


def test_openpi_prompt_builds_reasoning_prompt(monkeypatch):
    calls: dict[str, object] = {}

    def fake_prompt(tokenizer, config, *, frames, camera_indices, timestamps_us, nav_text, ego_history_xyz):
        calls.update(
            frames=[tuple(frame.shape) for frame in frames][:2],
            cameras=len(camera_indices),
            nav=nav_text,
            history=ego_history_xyz.shape,
        )
        return {"prompt_token_ids": [1, 2, 3], "multi_modal_data": {"image": []}}

    monkeypatch.setattr(alpamayo_openpi, "build_trajectory_prompt", fake_prompt)
    frames = [np.zeros((3, 8, 8) if index % 2 else (3, 4, 6), dtype=np.uint8) for index in range(22)]
    prompt = _make_prompt_builder().build_prompt(
        _observation(image_frames=frames, ego_history_xyz=np.zeros((1, 20, 3)), nav_text=b"Turn right in 30m")
    )
    assert calls == {"frames": [(3, 4, 6), (3, 8, 8)], "cameras": 22, "nav": "Turn right in 30m", "history": (20, 3)}
    assert prompt["prompt_token_ids"] == [1, 2, 3]
