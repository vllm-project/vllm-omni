# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Copyright (c) 2026 SandAI. All Rights Reserved.

"""Joint prompt / reference encoder of MAGI-2.

Adapted from SandAI's MAGI-2 inference implementation. Qwen3.5-27B reads the
reference images and videos and the prompt in one chat message, and the DiT is
conditioned on the hidden states (two layers below the top) of the prompt part.

The message is

    <rules> "ref_1 / figure_1: " <image> "\\n" "ref_2 / video_1: " <video> "\\n" "ref_3 / audio_1: [音频素材]\\n" ...
    "User Prompt:\\n" <prompt>

and the features are those of the tokens from the prompt on (the "suffix").
Audio has no Qwen input: its slot is a text placeholder, the waveform reaches
the DiT through the audio VAE.

MAGI-2 Preview conditions on the text-only ``Qwen3_5TextModel`` with a
different tokenization (``conditioning.py``); the two encoders are not
interchangeable.
"""

from __future__ import annotations

import json
import math
import subprocess
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
from PIL import Image

from vllm_omni.errors import OmniClientError

from .references import MAX_REFERENCE_SECONDS, ffmpeg_exe, load_image, media_seconds, video_size
from .weight_loading import MX_DESCRIPTION, iter_mx_tensors, mxfp8_linear, resolve_mxfp_config

if TYPE_CHECKING:
    from vllm.model_executor.layers.quantization.base_config import QuantizationConfig

# The conditioning text format, verbatim: changing (or translating) it changes the features.
RULES = (
    "以下是本次请求的参考素材。ref_N 是全局槽位编号；figure_N、video_N、\n"
    "audio_N 是各模态内的槽位编号。同一行两个编号指同一个参考槽位。\n"
    "请结合参考素材理解后面的 User Prompt。\n\n"
)
USER_PROMPT_LABEL = "User Prompt:"
USER_PROMPT_MARKER = "User Prompt:\n"
AUDIO_PLACEHOLDER = "[音频素材]"
# Qwen samples reference videos at 2 fps, at most 768 frames.
QWEN_VIDEO_FPS = 2.0
QWEN_MAX_VIDEO_FRAMES = 768
MAX_PROMPT_TOKENS = 16384
FEATURE_LAYER = 61  # hidden_states[-3] of the 64 decoder layers
FEATURE_DIM = 5120
NUM_DECODER_LAYERS = 64


def _size_value(size: Any, name: str) -> int:
    value = getattr(size, name, None)
    return int(value if value is not None else size[name])


def _qwen_video_frames(path: str, processor: Any) -> tuple[list[Image.Image], float]:
    """The first 30 s of ``path`` sampled at up to 2 fps, at the size Qwen's own resize gives it."""

    from transformers.models.qwen3_vl.video_processing_qwen3_vl import smart_resize

    width, height = video_size(path)
    seconds = media_seconds(path)
    if not seconds or not math.isfinite(seconds):
        raise OmniClientError(f"cannot find the duration of MAGI-2 reference {path}")
    seconds = min(seconds, MAX_REFERENCE_SECONDS)
    visual = processor.video_processor
    max_frames = min(QWEN_MAX_VIDEO_FRAMES, visual.max_frames)
    fps = min(QWEN_VIDEO_FPS, (max_frames - 1) / seconds)
    height, width = smart_resize(
        num_frames=max(2, min(max_frames, math.ceil(seconds * fps))),
        height=height,
        width=width,
        temporal_factor=visual.temporal_patch_size,
        factor=visual.patch_size * visual.merge_size,
        min_pixels=_size_value(visual.size, "shortest_edge"),
        max_pixels=_size_value(visual.size, "longest_edge"),
    )
    command = [
        ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-threads", "1", "-filter_threads", "1",
        "-t", f"{MAX_REFERENCE_SECONDS:g}", "-i", str(path), "-map", "0:V:0", "-an", "-sn",
        "-vf", f"fps={fps:.10f},scale={width}:{height}:flags=lanczos", "-frames:v", str(max_frames),
        "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1",
    ]  # fmt: skip
    try:
        stdout = subprocess.run(command, capture_output=True, check=True).stdout
    except subprocess.CalledProcessError as exc:
        raise OmniClientError(f"could not decode the frames of MAGI-2 reference {path}") from exc
    frame_bytes = width * height * 3
    if not stdout or len(stdout) % frame_bytes:
        raise OmniClientError(f"could not decode the frames of MAGI-2 reference {path}")
    frames = [
        Image.frombytes("RGB", (width, height), stdout[offset : offset + frame_bytes])
        for offset in range(0, len(stdout), frame_bytes)
    ]
    if len(frames) == 1:
        frames.append(frames[0].copy())
    return frames, fps


@contextmanager
def _reference_sdpa_backend(device: torch.device):
    """Run scaled-dot-product attention on the backend the released features came from.

    The transformer was trained on bf16 Qwen3.5 features computed with
    PyTorch's default CUDA dispatch, which prefers the cuDNN attention kernel.
    vLLM's CUDA platform module switches that kernel off for the whole
    process, and the fallback rounds differently enough to move the features
    by a few percent, so the choice is pinned for the duration of one encode.
    """

    if device.type != "cuda":
        yield
        return
    enabled = torch.backends.cuda.cudnn_sdp_enabled()
    torch.backends.cuda.enable_cudnn_sdp(True)
    try:
        yield
    finally:
        torch.backends.cuda.enable_cudnn_sdp(enabled)


def _find(ids: list[int], needle: list[int], after: int = 0) -> int:
    for index in range(after, len(ids) - len(needle) + 1):
        if ids[index : index + len(needle)] == needle:
            return index
    raise ValueError(f"missing Qwen marker {needle}")


_MXFP8 = "W8A8_MXFP8"
_FLOAT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


class _MXFP8Linear(nn.Module):
    """Keep the serialized projection and its E8M0 scales together during CPU staging."""

    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty_like(linear.weight, dtype=torch.float8_e4m3fn), requires_grad=False)
        self.bias = linear.bias
        shape = (linear.out_features, linear.in_features // 32)
        self.register_buffer("weight_scale", self.weight.new_empty(shape, dtype=torch.uint8))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return mxfp8_linear(x, self.weight, self.weight_scale, self.bias)


def _load_mxfp8_projections(model: nn.Module, root: Path, description: dict) -> None:
    converted = False
    for name, layer in model.named_modules():
        if isinstance(layer, nn.Linear) and description.get(f"model.{name}.weight") == _MXFP8:
            if layer.in_features % 32 or description.get(f"model.{name}.weight_scale") != _MXFP8:
                raise ValueError(f"Invalid MAGI-2 text encoder MXFP8 scale metadata for {name}")
            model.set_submodule(name, _MXFP8Linear(layer))
            converted = True
    if not converted:
        raise ValueError("MAGI-2 text encoder has no MXFP8 projections in its retained layers")

    # Only load retained decoder layers and the vision tower. The export also
    # contains the language-model head, which Qwen3_5Model does not use.
    state = model.state_dict()
    for key, tensor in iter_mx_tensors(root, (f"model.{name}" for name in state)):
        name = key.removeprefix("model.")
        dtype = state[name].dtype
        if tensor.dtype != dtype and (tensor.dtype not in _FLOAT_DTYPES or dtype not in _FLOAT_DTYPES):
            raise ValueError(f"Expected {dtype} for MAGI-2 text encoder {name}, got {tensor.dtype}")
        state[name] = tensor.to(dtype=dtype)
    model.load_state_dict(state, assign=True)


def _load_mxfp8_text_model(root: Path, dtype: torch.dtype, requested: QuantizationConfig | None) -> nn.Module:
    from accelerate import init_empty_weights
    from transformers import AutoModel, Qwen3_5Config

    description = json.loads((root / MX_DESCRIPTION).read_text())
    if description.get("model_quant_type") != _MXFP8 or description.get("group_size") != 32:
        raise ValueError("MAGI-2 text encoder requires W8A8_MXFP8 with group_size=32")
    resolve_mxfp_config(requested, 8)
    config = Qwen3_5Config.from_pretrained(root, local_files_only=True)
    # Keep non-persistent buffers (including RoPE) on CPU. Only parameters
    # start on meta, so the BF16 version of this 27B model is never allocated.
    with init_empty_weights(include_buffers=False):
        model = AutoModel.from_config(config, dtype=dtype, attn_implementation="sdpa")
    del model.language_model.layers[FEATURE_LAYER + 1 :]
    _load_mxfp8_projections(model, root, description)
    return model


class Magi2TextEncoder(nn.Module):
    """Qwen3.5 features of the prompt, read with the reference media in context.

    The module only owns the weights; the pipeline stages it onto the
    accelerator for the duration of :meth:`encode`.
    """

    def __init__(
        self,
        model_path: str,
        *,
        dtype: torch.dtype = torch.bfloat16,
        local_files_only: bool = True,
        quant_config: QuantizationConfig | None = None,
    ) -> None:
        super().__init__()
        from transformers import AutoProcessor, Qwen3_5Model

        self.processor = AutoProcessor.from_pretrained(model_path, local_files_only=local_files_only)
        # Some Qwen3.5 checkpoints store the template only in tokenizer_config.json.
        if not self.processor.chat_template:
            self.processor.chat_template = self.processor.tokenizer.chat_template
        if not self.processor.chat_template:
            raise ValueError("MAGI-2 requires a Qwen3.5 chat template on the processor or tokenizer")
        if (Path(model_path) / MX_DESCRIPTION).is_file():
            self.model = _load_mxfp8_text_model(Path(model_path), dtype, quant_config)
        else:
            self.model = Qwen3_5Model.from_pretrained(
                model_path,
                dtype=dtype,
                attn_implementation="sdpa",
                local_files_only=local_files_only,
            )
            del self.model.language_model.layers[FEATURE_LAYER + 1 :]
        text = self.model.config.text_config
        if text.num_hidden_layers != NUM_DECODER_LAYERS or text.hidden_size != FEATURE_DIM:
            raise ValueError(
                "the MAGI-2 text encoder must be Qwen3.5-27B: "
                f"{NUM_DECODER_LAYERS} decoder layers of width {FEATURE_DIM}"
            )
        self.model.eval().requires_grad_(False)

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    def build_inputs(self, prompt: str, groups: list[dict[str, Any]]) -> tuple[dict[str, Any], int]:
        """Processor tensors of the joint message and the index of the first prompt token."""

        from transformers.video_utils import VideoMetadata

        content: list[dict[str, Any]] = [{"type": "text", "text": RULES}]
        counts = {"image": 0, "video": 0, "audio": 0}
        metadata = []
        for ordinal, group in enumerate(groups, 1):
            kind = next(k for k in ("image", "video", "audio") if k in group)
            counts[kind] += 1
            name = {"image": "figure", "video": "video", "audio": "audio"}[kind]
            content.append({"type": "text", "text": f"ref_{ordinal} / {name}_{counts[kind]}: "})
            if kind == "image":
                content.append({"type": "image", "image": load_image(group["image"])})
            elif kind == "video":
                frames, fps = _qwen_video_frames(group["video"], self.processor)
                content.append({"type": "video", "video": frames})
                width, height = frames[0].size
                metadata.append(
                    VideoMetadata(
                        total_num_frames=len(frames),
                        fps=fps,
                        width=width,
                        height=height,
                        duration=len(frames) / fps,
                        frames_indices=list(range(len(frames))),
                    )
                )
            else:
                content.append({"type": "text", "text": AUDIO_PLACEHOLDER})
            content.append({"type": "text", "text": "\n"})
        content.append({"type": "text", "text": USER_PROMPT_MARKER + prompt})
        options: dict[str, Any] = {"cap_pixels_per_frame": False}
        if metadata:
            options.update(video_metadata=metadata, fps=QWEN_VIDEO_FPS)
        inputs = self.processor.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=True,
            add_generation_prompt=False,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs=options,
        )

        # The chat template tokenizes "\n" + prompt together (BPE may merge them) and trims trailing whitespace; the
        # transformer expects the two tokenized apart, so the tail after the label is rebuilt.
        tokenizer = self.processor.tokenizer
        ids = inputs["input_ids"][0].tolist()
        label = tokenizer.encode(USER_PROMPT_LABEL, add_special_tokens=False)
        separator = _find(ids, label) + len(label)
        end_marker = tokenizer.convert_tokens_to_ids("<|im_end|>")
        prompt_end = max((i for i in range(separator, len(ids)) if ids[i] == end_marker), default=len(ids))
        delimiter = tokenizer.encode("\n", add_special_tokens=False)
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        if len(prompt_ids) > MAX_PROMPT_TOKENS:
            raise OmniClientError(f"MAGI-2 supports at most {MAX_PROMPT_TOKENS} prompt tokens, got {len(prompt_ids)}")
        tail = delimiter + prompt_ids
        for key in ("input_ids", "attention_mask", "mm_token_type_ids"):
            if key in inputs:
                old = inputs[key][0].tolist()
                fill = tail if key == "input_ids" else [int(key == "attention_mask")] * len(tail)
                inputs[key] = torch.tensor([old[:separator] + fill + old[prompt_end:]], dtype=inputs[key].dtype)
        return inputs, separator + len(delimiter)

    def _embed(self, inputs: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Input embeddings and 3D positions.

        The vision tower runs one image / video at a time (HF batches them all
        and keeps their features through every layer).
        """

        model, ids, device = self.model, inputs["input_ids"], self.device
        embeds = model.get_input_embeddings()(ids)
        for kind, key in (("image", "pixel_values"), ("video", "pixel_values_videos")):
            if key not in inputs:
                continue
            grid_thw = inputs[f"{kind}_grid_thw"]
            slots = (
                (ids[0] == getattr(model.config, f"{kind}_token_id"))
                .nonzero()
                .squeeze(1)
                .split((grid_thw.prod(-1) // model.visual.spatial_merge_size**2).tolist())
            )
            for pixels, grid, at in zip(inputs[key].split(grid_thw.prod(-1).tolist()), grid_thw.split(1), slots):
                features = getattr(model, f"get_{kind}_features")(pixels.to(device), grid, return_dict=True)
                embeds[0, at] = features.pooler_output[0].to(embeds.dtype)
        positions = model.compute_3d_position_ids(
            input_ids=ids,
            inputs_embeds=embeds,
            image_grid_thw=inputs.get("image_grid_thw"),
            video_grid_thw=inputs.get("video_grid_thw"),
            attention_mask=inputs["attention_mask"],
            mm_token_type_ids=inputs["mm_token_type_ids"],
        )
        return embeds, positions

    @torch.inference_mode()
    def encode(self, prompt: str, groups: list[dict[str, Any]] | None = None) -> torch.Tensor:
        """``[L, 5120]`` bf16 features of the prompt tokens (on the host)."""

        return self.encode_prepared(self.prepare_features(prompt, groups))

    @torch.inference_mode()
    def prepare_features(
        self, prompt: str, groups: list[dict[str, Any]] | None = None
    ) -> dict[str, torch.Tensor | int]:
        """Encode vision only on the owner. This stage involves no text-TP collectives."""
        inputs, prompt_start = self.build_inputs(prompt, groups or [])
        inputs = {
            key: value if key.startswith("pixel_values") else value.to(self.device)
            for key, value in inputs.items()
            if isinstance(value, torch.Tensor)
        }
        with _reference_sdpa_backend(self.device):
            embeds, positions = self._embed(inputs)
        if positions is None:
            positions = torch.arange(embeds.shape[1], device=embeds.device).unsqueeze(0)
        return {
            "inputs_embeds": embeds.contiguous(),
            "position_ids": positions.contiguous(),
            "attention_mask": inputs["attention_mask"].contiguous(),
            "prompt_start": prompt_start,
        }

    @torch.inference_mode()
    def encode_prepared(self, features: dict[str, Any]) -> torch.Tensor:
        """All ranks of the selected language-model group consume identical inputs."""
        prompt_start = features["prompt_start"]
        # The feature is the output of decoder layer ``FEATURE_LAYER`` (``hidden_states[-3]`` of the 64 layers). A
        # forward hook reads it, because how ``output_hidden_states=[...]`` numbers the states differs between
        # transformers releases.
        captured: list[torch.Tensor] = []

        def capture(_module, _args, output) -> None:
            captured.append(output[0] if isinstance(output, (tuple, list)) else output)

        handle = self.model.language_model.layers[FEATURE_LAYER].register_forward_hook(capture)
        try:
            with _reference_sdpa_backend(self.device):
                self.model(
                    inputs_embeds=features["inputs_embeds"],
                    position_ids=features["position_ids"],
                    attention_mask=features["attention_mask"],
                    use_cache=False,
                )
        finally:
            handle.remove()
        if len(captured) != 1:
            raise RuntimeError("the MAGI-2 text encoder did not run its feature layer exactly once")
        feature = captured[0][0, prompt_start:].to(device="cpu", dtype=torch.bfloat16)
        if not torch.isfinite(feature).all():
            raise RuntimeError("the MAGI-2 text encoder returned nonfinite features")
        return feature

    forward = encode


__all__ = ["FEATURE_DIM", "Magi2TextEncoder"]
