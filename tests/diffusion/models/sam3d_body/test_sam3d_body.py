# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU tests for SAM 3D Body: checkpoint recognition and loading, request inputs, preprocessing, the network.

The network runs with tiny random weights and a stand-in body rig (the real
MHR rig is a 700 MB asset of the checkpoint). Random tensors are drawn away
from zero, because zero-initialized weights would make the checks vacuous.
Numerical parity with the reference implementation needs its code and the real
weights; see ``recipes/facebook/SAM-3D-Body-B300.md``.
"""

from __future__ import annotations

import math
import re
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import av
import numpy as np
import PIL.Image
import pytest
import torch
import yaml
from torch import nn

from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.models.sam3d_body import inputs
from vllm_omni.diffusion.models.sam3d_body import pipeline_sam3d_body as P
from vllm_omni.diffusion.models.sam3d_body.backbone import (
    backbone_features,
    build_backbone,
    convert_backbone_state_dict,
)
from vllm_omni.diffusion.models.sam3d_body.checkpoints import is_sam3d_body_checkpoint
from vllm_omni.diffusion.models.sam3d_body.payload import BODY_FIELDS
from vllm_omni.diffusion.models.sam3d_body.sam_licensed import mhr_params
from vllm_omni.diffusion.models.sam3d_body.sam_licensed.keypoints import KEYPOINT_NAMES, SKELETON
from vllm_omni.diffusion.models.sam3d_body.sam_licensed.sam3d_body_model import (
    NUM_KEYPOINTS,
    Sam3DBody,
    Sam3DBodyConfig,
)
from vllm_omni.diffusion.models.sam3d_body.sam_licensed.transforms import (
    crop_transform,
    default_intrinsics,
    warp_crop,
)
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.utils.hf_utils import resolve_native_diffusion_model_class
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.inputs.data import OmniDiffusionSamplingParams, OmniTextPrompt

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

TINY = Sam3DBodyConfig(
    image_size=64,
    backbone_dim=32,
    backbone_depth=2,
    backbone_heads=2,
    backbone_mlp_dim=64,
    decoder_dim=32,
    decoder_depth=3,
    decoder_heads=2,
    decoder_head_dim=8,
    decoder_mlp_dim=32,
    num_vertices=40,
    num_faces=12,
)
RELEASED_CONFIG: dict[str, dict[str, object]] = {
    "MODEL": {
        "IMAGE_SIZE": [512, 512],
        "IMAGE_MEAN": [0.485, 0.456, 0.406],
        "IMAGE_STD": [0.229, 0.224, 0.225],
        "BACKBONE": {"TYPE": "dinov3_vith16plus"},
        "DECODER": {
            "TYPE": "sam",
            "DIM": 1024,
            "DEPTH": 6,
            "HEADS": 8,
            "MLP_DIM": 1024,
            "DIM_HEAD": 64,
            "FFN_TYPE": "origin",
            "ENABLE_TWOWAY": False,
            "REPEAT_PE": True,
            "CONDITION_TYPE": "cliff",
            "USE_INTRIN_CENTER": True,
            "DO_KEYPOINT_TOKENS": True,
            "DO_HAND_DETECT_TOKENS": True,
            "KEYPOINT_TOKEN_UPDATE": "v2",
            "DO_KEYPOINT3D_TOKENS": True,
        },
        "PROMPT_ENCODER": {"PROMPT_KEYPOINTS": "mhr70", "MASK_EMBED_TYPE": "v2", "MASK_PROMPT": "v1"},
        "PERSON_HEAD": {"POSE_TYPE": "mhr", "CAMERA_TYPE": "perspective"},
        "MHR_HEAD": {"MLP_DEPTH": 2, "MLP_CHANNEL_DIV_FACTOR": 1},
        "CAMERA_HEAD": {"MLP_DEPTH": 2, "MLP_CHANNEL_DIV_FACTOR": 1},
    }
}


class FakeRig(nn.Module):
    """Stands in for the MHR rig: a fixed point cloud that moves smoothly with the rig parameters."""

    def __init__(self, num_vertices: int):
        """Draw ``num_vertices`` vertices and 127 joints, in centimeters, from a fixed seed."""
        super().__init__()
        generator = torch.Generator().manual_seed(1)
        self.register_buffer("vertices", torch.randn(num_vertices, 3, generator=generator) * 40)
        self.register_buffer("joints", torch.randn(127, 3, generator=generator) * 40)

    def forward(
        self, shape: torch.Tensor, model_params: torch.Tensor, expression: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the point cloud and joints, shifted by a smooth function of rotation and shape."""
        assert shape.shape[1] == 45 and model_params.shape[1] == 204 and expression.shape[1] == 72
        sway = 10 * torch.tanh(model_params[:, 3:6] + shape[:, :3])[:, None, :]
        skeleton_state = torch.zeros(shape.shape[0], 127, 8)
        skeleton_state[:, :, :3] = self.joints + sway
        skeleton_state[:, :, 6] = 1
        return self.vertices + sway, skeleton_state


def _network(seed: int = 0) -> Sam3DBody:
    """Build a tiny network with random weights and rig constants shaped like the released ones.

    Every keypoint is a convex combination of rig points, and the camera scale
    is about one, which keeps the body in front of the camera.
    """
    torch.manual_seed(seed)
    model = Sam3DBody(TINY).float().eval()
    with torch.no_grad():
        for param in model.parameters():
            if param.is_floating_point():
                param.normal_(0, 0.2)
        model.backbone.rope_embeddings.periods.copy_(torch.tensor([1.0, 3.0, 10.0, 30.0]))
        model.head_pose.keypoint_mapping.copy_(torch.rand_like(model.head_pose.keypoint_mapping).softmax(dim=1))
        model.head_pose.hand_joint_idxs_left.copy_(torch.arange(62, 89))
        model.head_pose.hand_joint_idxs_right.copy_(torch.arange(89, 116))
        model.head_pose.faces.copy_(torch.arange(36).reshape(12, 3))
        model.init_camera.weight.copy_(torch.tensor([[-1.0, 0.0, 0.0]]))
        model.head_camera.proj.layers[1].weight.mul_(0.01)
    return model


def _pipeline() -> P.Sam3DBodyPipeline:
    """Build a pipeline around the tiny network and the stand-in rig, without a checkpoint."""
    pipeline = object.__new__(P.Sam3DBodyPipeline)
    nn.Module.__init__(pipeline)
    pipeline.config = TINY
    pipeline.model = _network()
    pipeline.rig = FakeRig(TINY.num_vertices)
    return pipeline


def _rle(mask: np.ndarray) -> list[int]:
    """Encode a mask as COCO uncompressed RLE counts."""
    flat = mask.flatten(order="F").astype(np.uint8)
    bounds = np.concatenate([[0], np.flatnonzero(np.diff(flat)) + 1, [flat.size]])
    counts = np.diff(bounds).tolist()
    return [0, *counts] if flat[0] else counts


def _video(frames: int = 4, height: int = 48, width: int = 80) -> np.ndarray:
    """Return a random uint8 RGB video ``[frames, height, width, 3]``."""
    return np.random.default_rng(0).integers(0, 255, (frames, height, width, 3), dtype=np.uint8)


def _prompts(video: np.ndarray, with_masks: bool = False) -> list[dict]:
    """Return a ``frames`` structure with two people on every frame, optionally with box-shaped masks."""
    height, width = video.shape[1:3]
    frames = []
    for index in range(len(video)):
        instances = []
        for person in range(2):
            x0, y0 = 6.0 + 30 * person + 2 * index, 4.0 + index
            instance: dict = {"id": person, "box": [x0, y0, x0 + 24, y0 + 36]}
            if with_masks:
                mask = np.zeros((height, width), dtype=bool)
                mask[int(y0) : int(y0) + 37, int(x0) : int(x0) + 25] = True
                instance["mask"] = {"size": [height, width], "counts": _rle(mask)}
            instances.append(instance)
        frames.append({"frame_index": index, "instances": instances})
    return frames


def _nested(depth: int) -> list:
    """Build a list nested ``depth`` levels deep, which the interpreter cannot print."""
    value: list = []
    for _ in range(depth):
        value = [value]
    return value


def _request(video: object, **extra: object) -> DiffusionRequestBatch:
    """Wrap a video and ``extra_args`` into a single-request batch."""
    prompt = OmniTextPrompt(prompt="", multi_modal_data={"video": video})
    params = OmniDiffusionSamplingParams(extra_args=dict(extra))
    return DiffusionRequestBatch([OmniDiffusionRequest(prompt=prompt, sampling_params=params, request_id="bodies")])


def _write_video(path: Path, frames: int) -> str:
    """Write a 64x48 H.264 video of ``frames`` gray frames whose brightness is 40 times the frame index."""
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=24)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        for index in range(frames):
            frame = av.VideoFrame.from_ndarray(np.full((48, 64, 3), 40 * index, np.uint8), format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return str(path)


def test_checkpoints_are_recognized_by_repository_or_layout(tmp_path):
    """A Hub id is matched by name; a local copy needs the state dict, the config and the rig asset."""
    assert is_sam3d_body_checkpoint("facebook/sam-3d-body-dinov3")
    assert is_sam3d_body_checkpoint("Facebook/SAM-3D-Body-DINOv3/")
    assert is_sam3d_body_checkpoint("jetjodh/sam-3d-body-dinov3")
    assert not is_sam3d_body_checkpoint("facebook/sam3")
    assert not is_sam3d_body_checkpoint("jetjodh/sam3")
    assert resolve_native_diffusion_model_class("facebook/sam-3d-body-dinov3") == "Sam3DBodyPipeline"
    assert resolve_native_diffusion_model_class("jetjodh/sam-3d-body-dinov3") == "Sam3DBodyPipeline"
    (tmp_path / "assets").mkdir()
    for name in ("model.ckpt", "model_config.yaml"):
        (tmp_path / name).touch()
    assert not is_sam3d_body_checkpoint(str(tmp_path))
    (tmp_path / "assets" / "mhr_model.pt").touch()
    assert is_sam3d_body_checkpoint(str(tmp_path))
    assert resolve_native_diffusion_model_class(str(tmp_path)) == "Sam3DBodyPipeline"


def test_config_reads_the_released_yaml_and_rejects_other_checkpoints():
    """The released config gives the default sizes; other backbones and decoder variants are refused."""
    assert Sam3DBodyConfig.from_dict(RELEASED_CONFIG) == Sam3DBodyConfig()
    model = RELEASED_CONFIG["MODEL"]
    with pytest.raises(ValueError, match="serve the DINOv3-H\\+ checkpoint"):
        Sam3DBodyConfig.from_dict({"MODEL": {**model, "BACKBONE": {"TYPE": "vit_hmr_512_384"}}})
    decoder = model["DECODER"]
    assert isinstance(decoder, dict)
    with pytest.raises(ValueError, match="two-way attention True is not supported"):
        Sam3DBodyConfig.from_dict({"MODEL": {**model, "DECODER": {**decoder, "ENABLE_TWOWAY": True}}})
    with pytest.raises(ValueError, match="square integer IMAGE_SIZE"):
        Sam3DBodyConfig.from_dict({"MODEL": {**model, "IMAGE_SIZE": [512, 384]}})
    with pytest.raises(ValueError, match="decoder sizes must be integers"):
        Sam3DBodyConfig.from_dict({"MODEL": {**model, "DECODER": {**decoder, "DEPTH": None}}})
    with pytest.raises(ValueError, match="IMAGE_MEAN must list three numbers"):
        Sam3DBodyConfig.from_dict({"MODEL": {**model, "IMAGE_MEAN": [0.5]}})
    with pytest.raises(ValueError, match="patch size of 16"):
        Sam3DBody(Sam3DBodyConfig(patch_size=14))


def _checkpoint(model: Sam3DBody) -> dict[str, torch.Tensor]:
    """Return ``model``'s weights in the released layout.

    The backbone uses the reference's names with a fused ``qkv`` projection,
    an arbitrary stored key bias and a bias mask that zeroes it. Tensors of
    parts that are not served are added.
    """
    state = {name: tensor.clone() for name, tensor in model.state_dict().items() if not name.startswith("backbone.")}
    hf = model.backbone.state_dict()
    encoder = {
        "cls_token": hf["embeddings.cls_token"],
        "storage_tokens": hf["embeddings.register_tokens"],
        "patch_embed.proj.weight": hf["embeddings.patch_embeddings.weight"],
        "patch_embed.proj.bias": hf["embeddings.patch_embeddings.bias"],
        "rope_embed.periods": hf["rope_embeddings.periods"],
        "norm.weight": hf["norm.weight"],
        "norm.bias": hf["norm.bias"],
    }
    names = {
        "norm1.weight": "norm1.weight",
        "norm1.bias": "norm1.bias",
        "norm2.weight": "norm2.weight",
        "norm2.bias": "norm2.bias",
        "attn.proj.weight": "attention.o_proj.weight",
        "attn.proj.bias": "attention.o_proj.bias",
        "ls1.gamma": "layer_scale1.lambda1",
        "ls2.gamma": "layer_scale2.lambda1",
        "mlp.w1.weight": "mlp.gate_proj.weight",
        "mlp.w1.bias": "mlp.gate_proj.bias",
        "mlp.w2.weight": "mlp.up_proj.weight",
        "mlp.w2.bias": "mlp.up_proj.bias",
        "mlp.w3.weight": "mlp.down_proj.weight",
        "mlp.w3.bias": "mlp.down_proj.bias",
    }
    dim = TINY.backbone_dim
    for index in range(TINY.backbone_depth):
        layer = f"model.layer.{index}."
        for upstream, ours in names.items():
            encoder[f"blocks.{index}.{upstream}"] = hf[layer + ours]
        attention = layer + "attention."
        encoder[f"blocks.{index}.attn.qkv.weight"] = torch.cat([hf[f"{attention}{part}_proj.weight"] for part in "qkv"])
        encoder[f"blocks.{index}.attn.qkv.bias"] = torch.cat(
            [hf[f"{attention}q_proj.bias"], torch.full((dim,), 7.0), hf[f"{attention}v_proj.bias"]]
        )
        encoder[f"blocks.{index}.attn.qkv.bias_mask"] = torch.cat([torch.ones(dim), torch.zeros(dim), torch.ones(dim)])
    state.update({f"backbone.encoder.{name}": tensor for name, tensor in encoder.items()})
    state["decoder_hand.layers.0.ln1.weight"] = torch.ones(TINY.decoder_dim)
    state["head_pose_hand.proj.layers.1.bias"] = torch.zeros(3)
    state["bbox_embed.layers.0.weight"] = torch.zeros(2, 2)
    state["head_pose.joint_rotation"] = torch.zeros(127, 3, 3)
    return state


def _source_network() -> Sam3DBody:
    """Return a tiny network whose key biases are zero, as the released bias mask makes them."""
    source = _network()
    for layer in source.backbone.model.layer:
        nn.init.zeros_(layer.attention.k_proj.bias)
    return source


def _loaded(state: dict[str, torch.Tensor]) -> P.Sam3DBodyPipeline:
    """Load a released-layout state dict into a fresh tiny pipeline."""
    pipeline = _pipeline()
    pipeline.model = Sam3DBody(TINY).float().eval()
    pipeline.load_weights((f"model.{name}", tensor) for name, tensor in state.items())
    return pipeline


def test_released_layout_loads_strictly_into_the_transformers_backbone():
    """Every tensor arrives under its Transformers name and the backbone computes the same features."""
    source = _source_network()
    pipeline = _loaded(_checkpoint(source))
    target = pipeline.model.state_dict()
    for name, tensor in source.state_dict().items():
        if name != "backbone.embeddings.mask_token":
            torch.testing.assert_close(target[name], tensor, rtol=0, atol=0, msg=name)
    images = torch.rand(2, 3, TINY.image_size, TINY.image_size)
    torch.testing.assert_close(
        backbone_features(pipeline.model.backbone, images), backbone_features(source.backbone, images)
    )


def test_backbone_conversion_splits_qkv_and_masks_the_bias():
    """The fused projection is split in q, k, v order and the bias is multiplied by its mask."""
    weight, bias = torch.arange(24.0).reshape(6, 4), torch.arange(6.0) + 1
    mask = torch.tensor([1.0, 1.0, 0.0, 0.0, 1.0, 1.0])
    converted = convert_backbone_state_dict(
        {"blocks.3.attn.qkv.weight": weight, "blocks.3.attn.qkv.bias": bias, "blocks.3.attn.qkv.bias_mask": mask}
    )
    prefix = "model.layer.3.attention."
    assert sorted(converted) == sorted(f"{prefix}{part}_proj.{kind}" for part in "qkv" for kind in ("weight", "bias"))
    torch.testing.assert_close(converted[prefix + "k_proj.weight"], weight[2:4])
    torch.testing.assert_close(converted[prefix + "q_proj.bias"], torch.tensor([1.0, 2.0]))
    torch.testing.assert_close(converted[prefix + "k_proj.bias"], torch.zeros(2))
    torch.testing.assert_close(converted[prefix + "v_proj.bias"], torch.tensor([5.0, 6.0]))
    assert convert_backbone_state_dict({"storage_tokens": mask, "blocks.0.mlp.w1.weight": weight}) == {
        "embeddings.register_tokens": mask,
        "model.layer.0.mlp.gate_proj.weight": weight,
    }
    for state, message in (
        ({"blocks.0.attn.qkv.bias": bias}, "has no bias_mask"),
        ({"blocks.0.attn.qkv.bias_mask": mask}, "has no bias to mask"),
        ({"blocks.0.attn.rel_pos": mask}, "Unexpected SAM 3D Body backbone weight"),
        ({"mask_token": mask}, "Unexpected SAM 3D Body backbone weight"),
    ):
        with pytest.raises(ValueError, match=message):
            convert_backbone_state_dict(state)


def test_loading_fails_on_unexpected_missing_or_misshapen_weights():
    """Strict loading names the offending tensor."""
    state = _checkpoint(_network())
    with pytest.raises(ValueError, match="Unexpected SAM 3D Body weight 'head_pose.extra'"):
        _loaded({**state, "head_pose.extra": torch.zeros(1)})
    with pytest.raises(ValueError, match="Unexpected SAM 3D Body backbone weight 'pos_embed'"):
        _loaded({**state, "backbone.encoder.pos_embed": torch.zeros(1)})
    missing = {name: tensor for name, tensor in state.items() if name != "keypoint3d_embedding.weight"}
    with pytest.raises(ValueError, match="missing weights: \\['keypoint3d_embedding.weight'\\]"):
        _loaded(missing)
    no_periods = {name: tensor for name, tensor in state.items() if not name.endswith("rope_embed.periods")}
    with pytest.raises(ValueError, match="backbone.rope_embeddings.periods"):
        _loaded(no_periods)
    with pytest.raises(ValueError, match="'init_camera.weight' has shape \\(1, 4\\), expected \\(1, 3\\)"):
        _loaded({**state, "init_camera.weight": torch.zeros(1, 4)})


def test_backbone_matches_stock_transformers_dinov3_in_float32():
    """With exact RoPE periods and float32 weights, the two reference-specific changes are no-ops."""
    from transformers import DINOv3ViTModel

    torch.manual_seed(0)
    ours = build_backbone(hidden_size=32, num_layers=2, num_heads=2, mlp_dim=64, patch_size=16, image_size=64).eval()
    stock = DINOv3ViTModel(ours.config).eval()
    with torch.no_grad():
        for param in ours.parameters():
            param.normal_(0, 0.2)
        ours.rope_embeddings.periods.copy_(1 / stock.rope_embeddings.inv_freq)
    stock.load_state_dict({k: v for k, v in ours.state_dict().items() if k != "rope_embeddings.periods"})
    images = torch.rand(2, 3, 64, 96)
    with torch.no_grad():
        expected = stock(pixel_values=images).last_hidden_state[:, 5:].reshape(2, 4, 6, 32).permute(0, 3, 1, 2)
        torch.testing.assert_close(backbone_features(ours, images), expected, rtol=1e-4, atol=1e-5)


@pytest.fixture
def checkpoint_dir(tmp_path: Path) -> str:
    """Write a local checkpoint in the released layout: tiny weights, the released config, a scripted rig."""
    (tmp_path / "assets").mkdir()
    torch.save(_checkpoint(_source_network()), tmp_path / "model.ckpt")
    (tmp_path / "model_config.yaml").write_text(yaml.safe_dump(RELEASED_CONFIG))
    torch.jit.script(FakeRig(TINY.num_vertices)).save(str(tmp_path / "assets" / "mhr_model.pt"))
    return str(tmp_path)


def test_pipeline_is_built_from_a_checkpoint_directory(checkpoint_dir, monkeypatch):
    """The constructor reads the config, loads the rig and declares the weight source; warm-up runs both batches."""
    monkeypatch.setattr(Sam3DBodyConfig, "from_dict", classmethod(lambda cls, config: TINY))
    pipeline = P.Sam3DBodyPipeline(od_config=OmniDiffusionConfig(model=checkpoint_dir, dtype=torch.float32))
    [source] = pipeline.weights_sources
    assert (source.model_or_path, source.prefix, source.allow_patterns_overrides) == (
        checkpoint_dir,
        "model.",
        ["model.ckpt"],
    )
    assert pipeline.model.backbone.embeddings.mask_token.is_checkpoint_optional
    assert isinstance(pipeline.rig.rig, torch.jit.ScriptModule) and P.Sam3DBodyPipeline.dummy_run_num_frames == 0
    state = torch.load(Path(checkpoint_dir) / "model.ckpt", weights_only=True)
    loaded = pipeline.load_weights((f"model.{name}", tensor) for name, tensor in state.items())
    assert "model.backbone.model.layer.0.attention.k_proj.bias" in loaded and "model.head_pose.faces" in loaded
    video = _video(frames=1)
    result = pipeline.eval().estimate(video, inputs.parse_frames(_prompts(video)))
    assert result["keypoints_3d"].shape == (2, 70, 3) and np.isfinite(result["keypoints_3d"]).all()

    monkeypatch.setattr(P, "CHUNK_SIZE", 3)
    batches = []
    run_network = pipeline._run_network

    def counted(crops):
        """Record the batch size of a warm-up forward."""
        batches.append(len(crops))
        return run_network(crops)

    monkeypatch.setattr(pipeline, "_run_network", counted)
    pipeline.setup_compile()
    assert batches == [1, 3]


def test_backbone_precision_follows_dtype(checkpoint_dir, monkeypatch):
    """The backbone is bfloat16 by default and float32 on request; everything else is float32; others are refused."""
    monkeypatch.setattr(Sam3DBodyConfig, "from_dict", classmethod(lambda cls, config: TINY))
    default = P.Sam3DBodyPipeline(od_config=OmniDiffusionConfig(model=checkpoint_dir))
    assert {param.dtype for param in default.model.backbone.parameters()} == {torch.bfloat16}
    others = {
        param.dtype
        for name, param in default.model.named_parameters()
        if not name.startswith("backbone.") and param.is_floating_point()
    }
    assert others == {torch.float32}
    full = P.Sam3DBodyPipeline(od_config=OmniDiffusionConfig(model=checkpoint_dir, dtype=torch.float32))
    assert {param.dtype for param in full.model.backbone.parameters()} == {torch.float32}
    with pytest.raises(ValueError, match="bfloat16 \\(the default\\) or float32; got --dtype torch.float16"):
        P.Sam3DBodyPipeline(od_config=OmniDiffusionConfig(model=checkpoint_dir, dtype=torch.float16))
    with pytest.raises(ValueError, match="is not a SAM 3D Body checkpoint"):
        P.Sam3DBodyPipeline(od_config=OmniDiffusionConfig(model=str(Path(checkpoint_dir) / "assets")))


@pytest.fixture
def restore_cudnn_sdp_state() -> Iterator[None]:
    """Restore the process-wide cuDNN attention setting after a test that changes it."""
    original = torch.backends.cuda.cudnn_sdp_enabled()
    try:
        yield
    finally:
        torch.backends.cuda.enable_cudnn_sdp(original)


@pytest.mark.parametrize("initial_state", [False, True])
def test_forward_runs_with_default_attention_kernels_and_restores_the_setting(
    monkeypatch, restore_cudnn_sdp_state, initial_state
):
    """The network sees PyTorch's default kernels; the server's setting is back afterwards, also on failure."""
    pipeline = _pipeline()
    video = _video(frames=1)
    forward = pipeline.model.forward
    seen = []

    def observed(**kwargs):
        """Record the setting the network runs under."""
        seen.append(torch.backends.cuda.cudnn_sdp_enabled())
        return forward(**kwargs)

    monkeypatch.setattr(pipeline.model, "forward", observed)
    torch.backends.cuda.enable_cudnn_sdp(initial_state)
    pipeline.estimate(video, inputs.parse_frames(_prompts(video)))
    assert seen == [True] and torch.backends.cuda.cudnn_sdp_enabled() is initial_state

    def fail(**kwargs):
        """Fail inside the network."""
        assert torch.backends.cuda.cudnn_sdp_enabled()
        raise RuntimeError("forward failed")

    monkeypatch.setattr(pipeline.model, "forward", fail)
    with pytest.raises(RuntimeError, match="forward failed"):
        pipeline.estimate(video, inputs.parse_frames(_prompts(video)))
    assert torch.backends.cuda.cudnn_sdp_enabled() is initial_state


def test_frames_take_a_video_segmentation_response():
    """Instances keep id, box and mask; extra keys are ignored; frames come back in order."""
    mask = np.zeros((4, 6), dtype=bool)
    mask[1:3, 2:5] = True
    frames = [
        {
            "frame_index": 2,
            "instances": [
                {"id": 7, "score": 0.9, "box": [2.0, 1.0, 4.0, 2.0], "mask": {"size": [4, 6], "counts": _rle(mask)}}
            ],
        },
        {"frame_index": 0, "instances": []},
    ]
    parsed = inputs.parse_frames(frames)
    assert list(parsed) == [0, 2] and parsed[0] == []
    [prompt] = parsed[2]
    assert (prompt.id, prompt.box, prompt.mask_size) == (7, (2.0, 1.0, 4.0, 2.0), (4, 6))
    assert prompt.mask_counts is not None
    np.testing.assert_array_equal(inputs.decode_rle(prompt.mask_counts, 4, 6), mask)
    box_only = inputs.parse_frames([{"frame_index": 1, "instances": [{"id": 0, "box": [0, 0, 1, 1]}]}])[1][0]
    assert box_only.mask_counts is None


def test_inclusive_boxes_of_thin_masks_are_accepted():
    """SAM 3 boxes are inclusive: a one-pixel-wide or one-pixel-tall mask has x0 == x1 or y0 == y1."""
    column = np.zeros((6, 8), dtype=bool)
    column[1:5, 3] = True
    frames = [
        {
            "frame_index": 0,
            "instances": [
                {"id": 0, "box": [3.0, 1.0, 3.0, 4.0], "mask": {"size": [6, 8], "counts": _rle(column)}},
                {"id": 1, "box": [5.0, 2.0, 5.0, 2.0]},
                {"id": 2, "box": [10, 10, 10.00000001, 10.00000001]},
            ],
        }
    ]
    prompts = inputs.parse_frames(frames)[0]
    assert [prompt.box for prompt in prompts] == [(3.0, 1.0, 3.0, 4.0), (5.0, 2.0, 5.0, 2.0), (10.0, 10.0, 10.0, 10.0)]


@pytest.mark.parametrize(
    ("frames", "message"),
    [
        (None, "non-empty list"),
        ([], "non-empty list"),
        ([{"instances": []}], "non-negative integer 'frame_index'"),
        ([{"frame_index": -1, "instances": []}], "non-negative integer 'frame_index'"),
        ([{"frame_index": True, "instances": []}], "non-negative integer 'frame_index'"),
        ([{"frame_index": 0, "instances": []}, {"frame_index": 0, "instances": []}], "more than once"),
        ([{"frame_index": 2048, "instances": []}], "at most 2048 frames"),
        ([{"frame_index": 0, "instances": [7]}], "integer 'id'"),
        ([{"frame_index": 0, "instances": [{"box": [0, 0, 1, 1]}]}], "integer 'id'"),
        ([{"frame_index": 0, "instances": [{"id": 4294967296, "box": [0, 0, 1, 1]}]}], "does not fit in 32 bits"),
        ([{"frame_index": 0, "instances": [{"id": -2147483649, "box": [0, 0, 1, 1]}]}], "does not fit in 32 bits"),
        ([{"frame_index": 0, "instances": [{"id": 0, "box": [0, 0, 1]}]}], "box must be"),
        ([{"frame_index": 0, "instances": [{"id": 0, "box": [0, 0, float("nan"), 1]}]}], "box must be"),
        ([{"frame_index": 0, "instances": [{"id": 0, "box": [5, 0, 4, 1]}]}], "x0 <= x1 and y0 <= y1"),
        ([{"frame_index": 0, "instances": [{"id": 0, "box": [0, 0, 1e30, 1e30]}]}], "beyond 1e\\+06 pixels"),
        ([{"frame_index": 0, "instances": [{"id": 0, "box": [0, 0, 1e300, 1]}]}], "beyond 1e\\+06 pixels"),
        (
            [{"frame_index": 0, "instances": [{"id": 0, "box": [0, 0, 1, 1]}, {"id": 0, "box": [0, 0, 2, 2]}]}],
            "ids must be distinct",
        ),
        (
            [
                {
                    "frame_index": 0,
                    "instances": [{"id": 0, "box": [0, 0, 1, 1], "mask": {"size": [2, 2], "counts": [3]}}],
                }
            ],
            "COCO uncompressed RLE",
        ),
        (
            [
                {
                    "frame_index": 0,
                    "instances": [{"id": 0, "box": [0, 0, 1, 1], "mask": {"size": [2, 2], "counts": "4"}}],
                }
            ],
            "COCO uncompressed RLE",
        ),
    ],
)
def test_malformed_frames_are_rejected(frames, message):
    """Each structural defect is reported before any model work."""
    with pytest.raises(ValueError, match=message):
        inputs.parse_frames(frames)


def test_the_number_of_instances_per_request_is_capped(monkeypatch):
    """Instances are counted over all frames; meshes have a lower cap."""
    monkeypatch.setattr(inputs, "MAX_BODIES", 3)
    instances = [{"id": index, "box": [0, 0, 1, 1]} for index in range(2)]
    with pytest.raises(ValueError, match="at most 3 person instances"):
        inputs.parse_frames([{"frame_index": index, "instances": instances} for index in range(2)])
    monkeypatch.setattr(inputs, "MAX_BODIES_WITH_VERTICES", 1)
    prompts = inputs.parse_frames([{"frame_index": 0, "instances": instances}])
    with pytest.raises(ValueError, match="meshes of at most 1 person instances"):
        inputs.check_vertices_limit(prompts)


def test_intrinsics_cover_every_requested_frame():
    """One matrix serves all frames; a list is indexed by frame; an object is keyed by frame index."""
    matrix = [[1500.0, 0, 320], [0, 1500.0, 240], [0, 0, 1]]
    other = [[900.0, 0, 320], [0, 910.0, 240], [0, 0, 1]]
    assert inputs.parse_intrinsics(None, [0, 3]) is None
    shared = inputs.parse_intrinsics(matrix, [0, 3])
    assert shared is not None and list(shared) == [0, 3] and shared[3].dtype == np.float32
    np.testing.assert_array_equal(shared[0], np.array(matrix, np.float32))
    per_frame = inputs.parse_intrinsics([matrix, other, other, other], [0, 3])
    assert per_frame is not None
    np.testing.assert_array_equal(per_frame[3], np.array(other, np.float32))
    keyed = inputs.parse_intrinsics({"0": matrix, "3": other, "9": matrix}, [0, 3])
    assert keyed is not None and list(keyed) == [0, 3]
    np.testing.assert_array_equal(keyed[3], np.array(other, np.float32))


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ([[[1500.0, 0, 320], [0, 1500.0, 240], [0, 0, 1]]], "missing for frame 3"),
        ({"0": [[1500.0, 0, 320], [0, 1500.0, 240], [0, 0, 1]]}, "missing for frame 3"),
        ({"first": [[1500.0, 0, 320], [0, 1500.0, 240], [0, 0, 1]]}, "keys must be frame indices"),
        (
            {"0": [[1500.0, 0, 320], [0, 1500.0, 240], [0, 0, 1]], "00": [[900.0, 0, 320], [0, 900.0, 240], [0, 0, 1]]},
            "list frame 0 more than once",
        ),
        ("1500", "one 3x3 matrix"),
        ([[1, 0, 0], [0, 1, 0]], "3x3 matrix"),
        ([[1500, 0, 320], [0, 1500, 240], [0, 0, 2]], "pinhole matrix"),
        ([[1500, 2, 320], [0, 1500, 240], [0, 0, 1]], "pinhole matrix"),
        ([[-1500, 0, 320], [0, 1500, 240], [0, 0, 1]], "pinhole matrix"),
        ([[1e300, 0, 320], [0, 1e300, 240], [0, 0, 1]], "pinhole matrix"),
        ([[1e-30, 0, 320], [0, 1e-30, 240], [0, 0, 1]], "pinhole matrix"),
        ([[1500, 0, 1e30], [0, 1500, 240], [0, 0, 1]], "pinhole matrix"),
        ([[1500, 0, "320"], [0, 1500, 240], [0, 0, 1]], "3x3 matrix"),
    ],
)
def test_invalid_intrinsics_are_rejected(value, message):
    """Missing frames, colliding keys and matrices that are not finite float32 pinhole cameras are refused."""
    with pytest.raises(ValueError, match=message):
        inputs.parse_intrinsics(value, [0, 3])


def test_default_intrinsics_use_the_image_diagonal():
    """Without a camera, the focal length is the image diagonal and the principal point the center."""
    np.testing.assert_allclose(
        default_intrinsics(640, 480),
        [[math.hypot(640, 480), 0, 320], [0, math.hypot(640, 480), 240], [0, 0, 1]],
        rtol=1e-6,
    )


@pytest.mark.parametrize(
    ("box", "side"),
    [
        ((100.0, 50.0, 200.0, 250.0), 250.0),
        ((0.0, 0.0, 400.0, 100.0), 500.0 / 0.75),
        ((10.0, 10.0, 110.0, 110.0), 125.0 / 0.75),
    ],
)
def test_crop_is_a_padded_square_around_the_box(box, side):
    """Tall boxes give 1.25 x height; wide and square boxes are first heightened to 3:4."""
    center, crop_side, affine = crop_transform(np.array(box, np.float32), 512)
    np.testing.assert_allclose(center, [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
    assert crop_side == pytest.approx(side, rel=1e-6) and crop_side.dtype == np.float32
    scale = 512 / side
    np.testing.assert_allclose(
        affine, [[scale, 0, 256 - scale * center[0]], [0, scale, 256 - scale * center[1]]], atol=1e-4
    )


def test_crop_side_has_a_lower_bound():
    """A box that collapses to a point still gives a finite crop transform."""
    center, side, affine = crop_transform(np.array([5.0, 2.0, 5.0, 2.0], np.float32), 64, min_side=16.0)
    assert side == 16.0 and center.tolist() == [5.0, 2.0]
    np.testing.assert_allclose(affine, [[4, 0, 32 - 4 * 5], [0, 4, 32 - 4 * 2]], atol=1e-5)
    _, unbounded, _ = crop_transform(np.array([0.0, 0.0, 40.0, 40.0], np.float32), 64, min_side=16.0)
    assert unbounded == pytest.approx(50 / 0.75)


def test_crop_warps_images_and_masks_alike():
    """The box fills its share of the crop around the center; beyond the image the crop is black."""
    image = np.zeros((120, 160, 3), dtype=np.uint8)
    image[40:80, 60:100] = (255, 128, 0)
    mask = (image[..., 0] > 0).astype(np.uint8)
    _, side, affine = crop_transform(np.array([60.0, 40.0, 100.0, 80.0], np.float32), 64)
    crop, crop_mask = warp_crop(image, affine, 64), warp_crop(mask, affine, 64)
    assert crop.shape == (64, 64, 3) and crop_mask.shape == (64, 64) and crop_mask.dtype == np.uint8
    half = int(64 * 40 / side / 2)
    assert (crop[32 - half + 1 : 32 + half - 1, 32 - half + 1 : 32 + half - 1] == (255, 128, 0)).all()
    assert set(np.unique(crop_mask)) == {0, 1} and crop_mask[32, 32] == 1 and crop_mask[2, 2] == 0
    assert crop_mask.sum() == pytest.approx((2 * half) ** 2, rel=0.2)


def _rotation(axis: int, angle: torch.Tensor) -> torch.Tensor:
    """Return ``[B, 3, 3]`` rotations by ``angle`` ``[B]`` about the x (0), y (1) or z (2) axis."""
    cos, sin, zero, one = torch.cos(angle), torch.sin(angle), torch.zeros_like(angle), torch.ones_like(angle)
    rows = {
        0: [one, zero, zero, zero, cos, -sin, zero, sin, cos],
        1: [cos, zero, sin, zero, one, zero, -sin, zero, cos],
        2: [cos, -sin, zero, sin, cos, zero, zero, zero, one],
    }[axis]
    return torch.stack(rows, dim=-1).unflatten(-1, (3, 3))


def test_euler_conversions_invert_the_rotation_compositions():
    """For R = Rz(a0) @ Ry(a1) @ Rx(a2) given by its first two columns: ZYX angles are a, XYZ angles are a reversed."""
    torch.manual_seed(0)
    angles = (torch.rand(64, 3) - 0.5) * torch.tensor([6.0, 3.0, 6.0])
    matrix = _rotation(2, angles[:, 0]) @ _rotation(1, angles[:, 1]) @ _rotation(0, angles[:, 2])
    columns = torch.cat([matrix[:, :, 0], matrix[:, :, 1]], dim=-1)
    torch.testing.assert_close(mhr_params.rot6d_to_rotmat(columns), matrix, atol=1e-5, rtol=0)
    torch.testing.assert_close(mhr_params.rotmat_to_euler_zyx(matrix), angles, atol=1e-5, rtol=0)
    torch.testing.assert_close(mhr_params.xyz_euler_from_6d(columns), angles[:, [2, 1, 0]], atol=1e-5, rtol=0)


def test_continuous_pose_maps_to_rig_parameters():
    """Identity rotations give zero parameters; (sin, cos) pairs become angles; translations pass through."""
    identity = torch.tensor([1.0, 0, 0, 0, 1, 0])
    cont = torch.cat([identity.repeat(23), torch.tensor([0.0, 1.0]).repeat(58), torch.zeros(6)])[None]
    assert cont.shape == (1, mhr_params.BODY_CONT_DIM)
    torch.testing.assert_close(mhr_params.body_cont_to_params(cont), torch.zeros(1, 133))
    cont[0, 138 : 138 + 2] = torch.tensor([math.sin(0.3), math.cos(0.3)])
    cont[0, -6:] = torch.arange(6.0)
    params = mhr_params.body_cont_to_params(cont)[0]
    assert params[mhr_params.BODY_1DOF_ROT_IDXS[0]] == pytest.approx(0.3)
    torch.testing.assert_close(params[list(mhr_params.BODY_1DOF_TRANS_IDXS)], torch.arange(6.0))
    hand = torch.zeros(1, mhr_params.HAND_CONT_DIM)
    hand[0, :6] = torch.tensor([1.0, 0, 0, 0, 1, 0])
    hand[0, 6:8] = torch.tensor([math.sin(-0.5), math.cos(-0.5)])
    hand_params = mhr_params.hand_cont_to_params(hand)[0]
    assert hand_params.shape == (27,) and hand_params[3] == pytest.approx(-0.5)
    for convert in (mhr_params.body_cont_to_params, mhr_params.hand_cont_to_params):
        with pytest.raises(ValueError, match="continuous (body|hand) pose"):
            convert(torch.zeros(1, 7))
    assert len(KEYPOINT_NAMES) == NUM_KEYPOINTS == 70 and KEYPOINT_NAMES[41] == "right-wrist"
    assert all(0 <= a < 70 and 0 <= b < 70 for a, b in SKELETON)


def test_pipeline_runs_end_to_end_and_keypoints_reproject():
    """A request returns one row per body, and keypoints_2d = K @ (p / p.z) for p = keypoints_3d + translation."""
    pipeline = _pipeline()
    video = _video()
    intrinsics = [[90.0, 0, 41.0], [0, 95.0, 23.0], [0, 0, 1]]
    output = pipeline.forward(_request(video, frames=_prompts(video), intrinsics=intrinsics, return_vertices=True))
    assert output.error is None
    result = output.output["video_bodies"]
    assert (result["width"], result["height"], result["num_frames"], result["fps"]) == (80, 48, 4, None)
    assert result["frames"] == [0, 1, 2, 3]
    assert result["frame_index"].tolist() == [0, 0, 1, 1, 2, 2, 3, 3] and result["id"].tolist() == [0, 1] * 4
    shapes = {key: result[key].shape[1:] for key in ("keypoints_3d", "keypoints_2d", "camera_translation", "box")}
    assert shapes == {"keypoints_3d": (70, 3), "keypoints_2d": (70, 2), "camera_translation": (3,), "box": (4,)}
    sizes = {key: result[key].shape[1] for key in ("global_rotation", "body_pose", "hand_pose", "shape", "scale")}
    assert sizes == {"global_rotation": 3, "body_pose": 133, "hand_pose": 108, "shape": 45, "scale": 28}
    assert all(result[key].dtype == np.float32 and np.isfinite(result[key]).all() for key in BODY_FIELDS)
    assert (result["focal_length"] == 90.0).all()
    assert result["vertices"].shape == (8, TINY.num_vertices, 3) and result["vertices"].dtype == np.float16
    assert result["faces"].shape == (TINY.num_faces, 3) and result["faces"].dtype == np.int32
    points = result["keypoints_3d"].astype(np.float64) + result["camera_translation"][:, None, :]
    assert (points[..., 2] > 0).all()
    projected = np.einsum("ij,bkj->bki", np.array(intrinsics), points / points[..., 2:])[..., :2]
    np.testing.assert_allclose(result["keypoints_2d"], projected, rtol=1e-4, atol=1e-3)


def test_batching_does_not_change_a_body(monkeypatch):
    """Crops are independent: any chunking of frames and people gives the same bodies."""
    pipeline = _pipeline()
    video = _video()
    frames = _prompts(video, with_masks=True)
    whole = pipeline.estimate(video, inputs.parse_frames(frames))
    monkeypatch.setattr(P, "CHUNK_SIZE", 3)
    chunked = pipeline.estimate(video, inputs.parse_frames(frames))
    alone = pipeline.estimate(video, inputs.parse_frames([{"frame_index": 2, "instances": frames[2]["instances"][1:]}]))
    row = 5
    assert (whole["frame_index"][row], whole["id"][row]) == (2, 1) and alone["frames"] == [2]
    for key in ("keypoints_3d", "keypoints_2d", "camera_translation", "body_pose"):
        np.testing.assert_allclose(chunked[key], whole[key], rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(alone[key][0], whole[key][row], rtol=1e-4, atol=1e-4)


def test_crops_are_reconstructed_chunk_by_chunk_within_a_frame(monkeypatch):
    """Many people on one frame never put more than one chunk of crops in host memory."""
    pipeline = _pipeline()
    video = _video(frames=1)
    people = [{"id": index, "box": [4.0 + index, 4.0, 30.0 + index, 40.0]} for index in range(8)]
    monkeypatch.setattr(P, "CHUNK_SIZE", 3)
    cropped, events = [], []
    crop, reconstruct = pipeline._crop, pipeline._reconstruct

    def counted_crop(*args):
        """Count the crops built so far."""
        cropped.append(1)
        return crop(*args)

    def counted_reconstruct(crops, return_vertices):
        """Record the chunk size and how many crops existed when it ran."""
        events.append((len(crops), len(cropped)))
        return reconstruct(crops, return_vertices)

    monkeypatch.setattr(pipeline, "_crop", counted_crop)
    monkeypatch.setattr(pipeline, "_reconstruct", counted_reconstruct)
    result = pipeline.estimate(video, inputs.parse_frames([{"frame_index": 0, "instances": people}]))
    assert events == [(3, 3), (3, 6), (2, 8)] and result["id"].tolist() == list(range(8))


def test_masks_condition_the_network_and_boxes_are_used_as_given():
    """A mask changes the body; ``use_masks=False`` ignores it; the crop box is always the request's box."""
    pipeline = _pipeline()
    video = _video(frames=1)
    with_masks = _prompts(video, with_masks=True)
    masked = pipeline.estimate(video, inputs.parse_frames(with_masks))
    ignored = pipeline.estimate(video, inputs.parse_frames(with_masks), use_masks=False)
    boxes_only = pipeline.estimate(video, inputs.parse_frames(_prompts(video)))
    np.testing.assert_array_equal(ignored["keypoints_3d"], boxes_only["keypoints_3d"])
    assert np.abs(masked["keypoints_3d"] - boxes_only["keypoints_3d"]).max() > 1e-4
    stray = np.zeros((48, 80), dtype=bool)
    stray[10:40, 50:70] = True
    stray[0:2, 0:2] = True
    stretched = {"id": 0, "box": [0, 0, 69, 39], "mask": {"size": [48, 80], "counts": _rle(stray)}}
    result = pipeline.estimate(video, inputs.parse_frames([{"frame_index": 0, "instances": [stretched]}]))
    np.testing.assert_array_equal(result["box"], [[0, 0, 69, 39]])


def test_degenerate_boxes_give_finite_bodies():
    """Zero-size inclusive boxes are cropped at the minimum side instead of producing NaN."""
    pipeline = _pipeline()
    video = _video(frames=1)
    people = [{"id": 0, "box": [20.0, 10.0, 20.0, 30.0]}, {"id": 1, "box": [10, 10, 10.00000001, 10.00000001]}]
    result = pipeline.estimate(video, inputs.parse_frames([{"frame_index": 0, "instances": people}]))
    assert result["box"].tolist() == [[20.0, 10.0, 20.0, 30.0], [10.0, 10.0, 10.0, 10.0]]
    assert all(np.isfinite(result[key]).all() for key in BODY_FIELDS)


def test_non_finite_bodies_are_an_error_not_a_response(monkeypatch):
    """A body the network could not compute is reported with its frame and id instead of being serialized."""
    pipeline = _pipeline()
    video = _video(frames=2)
    run_network = pipeline._run_network

    def poisoned(crops):
        """Return the network's outputs with the second crop's translation made infinite."""
        output = run_network(crops)
        translation = output["pred_cam_t"].clone()
        translation[1, 2] = float("inf")
        return {**output, "pred_cam_t": translation}

    monkeypatch.setattr(pipeline, "_run_network", poisoned)
    output = pipeline.forward(_request(video, frames=_prompts(video)))
    assert output.error_status_code == 400 and output.output is None
    assert output.error == "SAM 3D Body frame 0: no finite body for id 1; check its box and intrinsics"


def test_frames_without_people_cost_nothing_and_are_reported(monkeypatch):
    """A request that lists only empty frames returns them without running the network."""
    pipeline = _pipeline()
    monkeypatch.setattr(pipeline, "_reconstruct", lambda *_: pytest.fail("ran the network without a person"))
    result = pipeline.estimate(_video(), inputs.parse_frames([{"frame_index": 1, "instances": []}]))
    assert result["frames"] == [1] and result["num_frames"] == 4 and "id" not in result


def test_forward_rejects_bad_requests(monkeypatch):
    """Every invalid request is answered with status 400 and a message naming the problem."""
    monkeypatch.setattr(inputs, "MAX_BODIES_WITH_VERTICES", 4)
    pipeline = _pipeline()
    video = _video()
    person = {"id": 0, "box": [5, 5, 30, 40]}
    wrong_size = {**person, "mask": {"size": [10, 10], "counts": [100]}}
    no_video = DiffusionRequestBatch(
        [
            OmniDiffusionRequest(
                prompt=OmniTextPrompt(prompt=""), sampling_params=OmniDiffusionSamplingParams(), request_id="bodies"
            )
        ]
    )
    for request, message in (
        (no_video, "requires an input video"),
        (_request(video), "frames must be a non-empty list"),
        (_request(video, frames=[{"frame_index": 4, "instances": [person]}]), "frame_index 4 is outside the 4-frame"),
        (_request(video, frames=[{"frame_index": 0, "instances": [wrong_size]}]), "mask size \\[10, 10\\] does not"),
        (
            _request(video, frames=[{"frame_index": 0, "instances": [{"id": 0, "box": [90, 5, 120, 40]}]}]),
            "lies outside the 80x48 video",
        ),
        (_request(video, frames=_prompts(video), use_masks="yes"), "use_masks must be a boolean"),
        (_request(video, frames=_prompts(video), return_vertices=True), "meshes of at most 4 person instances"),
        (_request(video, frames=_prompts(video), intrinsics=[[1, 0, 0]]), "3x3 matrix"),
        (_request(3.5, frames=_prompts(video)), "cannot read a video of type float"),
        (
            _request(video, frames=[{"frame_index": 0, "instances": [{"id": 0, "box": [5, 5, 10**400, 40]}]}]),
            "box must be \\[x0, y0, x1, y1\\]",
        ),
        (
            _request(video, frames=_prompts(video), intrinsics=[[10**400, 0, 40], [0, 10**400, 24], [0, 0, 1]]),
            "3x3 matrix",
        ),
        (
            _request(video, frames=[{"frame_index": 0, "instances": [{"id": 0, "box": _nested(100000)}]}]),
            "nested too deeply",
        ),
        (_request(video[0], frames=_prompts(video)), "cannot read a video of type array of shape \\[48, 80, 3\\]"),
    ):
        output = pipeline.forward(request)
        assert output.error_status_code == 400, message
        assert re.search(message, output.error), output.error


@pytest.mark.parametrize(
    ("video", "described"),
    [
        (np.zeros((2, 8, 8, 1), np.uint8), "uint8 \\[8, 8, 1\\]"),
        (np.zeros((2, 8, 8, 4), np.uint8), "uint8 \\[8, 8, 4\\]"),
        (np.zeros((2, 8, 8, 3), np.float32), "float32 \\[8, 8, 3\\]"),
        ([np.zeros((8, 8), np.uint8)], "uint8 \\[8, 8\\]"),
        (["frame.png"], "str"),
    ],
)
def test_decoded_frames_must_be_uint8_rgb(video, described):
    """Grayscale, RGBA and float videos passed as arrays are refused instead of being misread."""
    frames = [{"frame_index": 0, "instances": [{"id": 0, "box": [1, 1, 6, 6]}]}]
    output = _pipeline().forward(_request(video, frames=frames))
    assert output.error_status_code == 400
    assert re.search(f"frame 0 must be a uint8 \\[H, W, 3\\] RGB array, got {described}", output.error), output.error


def test_only_requested_frames_are_converted_and_a_still_image_is_one_frame(tmp_path):
    """Unlisted frames are counted, not converted; a PNG is a one-frame video; PIL frames are accepted."""
    path = _write_video(tmp_path / "clip.mp4", 6)
    frames, fps, num_frames = P._video_frames(path, {3})
    decoded = list(frames)
    assert (fps, num_frames, len(decoded)) == (24.0, 6, 6)
    assert [frame is not None for frame in decoded] == [True, False, False, True, False, False]
    assert decoded[3] is not None and decoded[3].shape == (48, 64, 3) and abs(int(decoded[3].mean()) - 120) < 8

    still = str(tmp_path / "frame.png")
    image = PIL.Image.fromarray(_video(frames=1)[0])
    image.save(still)
    pipeline = _pipeline()
    prompts = inputs.parse_frames([{"frame_index": 0, "instances": [{"id": 3, "box": [5, 5, 30, 40]}]}])
    result = pipeline.estimate(still, prompts)
    assert (result["num_frames"], result["width"], result["height"]) == (1, 80, 48) and result["id"].tolist() == [3]
    from_pil = pipeline.estimate([image], prompts)
    np.testing.assert_allclose(from_pil["keypoints_3d"], result["keypoints_3d"], atol=1e-5)
    with pytest.raises(ValueError, match="at most 2048 frames"):
        P._video_frames(np.zeros((P.MAX_VIDEO_FRAMES + 1, 2, 2, 3), np.uint8), set())
    with pytest.raises(ValueError, match="no video stream"):
        _write_audio_only(tmp_path / "tone.wav")
        P._video_frames(str(tmp_path / "tone.wav"), set())


def _write_audio_only(path: Path) -> None:
    """Write a short WAV file, a container without a video stream."""
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("pcm_s16le", rate=8000)
        frame = av.AudioFrame.from_ndarray(np.zeros((1, 800), np.int16), format="s16", layout="mono")
        frame.sample_rate = 8000
        for packet in stream.encode(frame):
            container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def test_containers_without_a_frame_count_are_checked_before_any_model_work(tmp_path, monkeypatch):
    """Matroska reports no frame count: frames are counted from packets, so limits apply before decoding."""
    path = _write_video(tmp_path / "clip.mkv", 6)
    with av.open(path) as container:
        assert container.streams.video[0].frames == 0
    assert P._count_frames(path) == 6 and P._video_frames(path, set())[2] == 6
    pipeline = _pipeline()
    monkeypatch.setattr(pipeline, "_crop", lambda *_: pytest.fail("cropped a frame of a rejected request"))
    person = {"id": 0, "box": [5, 5, 30, 40]}
    with pytest.raises(ValueError, match="frame_index 6 is outside the 6-frame video"):
        pipeline.estimate(
            path,
            inputs.parse_frames([{"frame_index": 0, "instances": [person]}, {"frame_index": 6, "instances": [person]}]),
        )
    monkeypatch.setattr(P, "MAX_VIDEO_FRAMES", 5)
    with pytest.raises(ValueError, match="at most 5 frames"):
        pipeline.estimate(path, inputs.parse_frames([{"frame_index": 0, "instances": [person]}]))


def test_importing_checkpoints_and_inputs_does_not_load_the_pipeline():
    """The config resolver imports ``.checkpoints`` for every served model, the API server ``.inputs``."""
    pipeline_module = P.__name__
    code = (
        "import sys\n"
        "import vllm_omni.diffusion.models.sam3d_body.checkpoints\n"
        "import vllm_omni.diffusion.models.sam3d_body.inputs\n"
        "import vllm_omni.diffusion.models.sam3d_body.payload\n"
        f"assert {pipeline_module!r} not in sys.modules\n"
        "from vllm_omni.diffusion.models.sam3d_body import Sam3DBodyPipeline\n"
        f"assert Sam3DBodyPipeline.__module__ == {pipeline_module!r}\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
