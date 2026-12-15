# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Causal frame-v5 input fragments for the resident Intent producer.

Only tokenization/media preprocessing happens here, never HF model inference.
Each continuation contains NEW media/text plus the previous message delimiter;
no previous video, sampled body, or static prefix is resubmitted.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SPEECH_CUE = "In this chunk, the assistant should say:"


def build_system_prompt(chunk_token, description, explicit_speak):
    description = description.strip()
    if not description or any(t in description for t in ("<|", "<wait>", "<blank>", "<chunk_")):
        raise ValueError("Missing/invalid Assistant description")
    instruction = (
        "Begin every speaking chunk with <speak>. Output <wait> "
        if explicit_speak
        else "Predict what the assistant should say in the next chunk. Output <wait> "
    ) + "if the assistant is waiting or continuing an unfinished utterance."
    prefix = (
        f"{chunk_token} You are the assistant in a real-time full-duplex video call.\n"
        "The assistant's visual appearance and scene are described as follows:\n"
        f'"{description}"\n{instruction}\n'
    )
    return prefix + SPEECH_CUE


def bind_intent_protocol(tokenizer, directory: str, manifest_path: str) -> dict:
    """Bind the operator-selected receipt to its exact tokenizer and adapter."""
    from .intent_adapter import file_sha256

    root = Path(directory)
    manifest = json.loads(Path(manifest_path).read_text())
    for filename, field in (
        ("tokenizer.json", "tokenizer_json_sha256"),
        ("chat_template.jinja", "chat_template_sha256"),
        ("adapter_model.safetensors", "adapter_model_sha256"),
        ("adapter_config.json", "adapter_config_sha256"),
    ):
        if file_sha256(root / filename) != manifest[field]:
            raise ValueError(f"Intent protocol hash mismatch: {filename}")
    chunk = manifest["chunk_tokens"]["708"]
    if tokenizer.encode(chunk["text"], add_special_tokens=False) != [chunk["id"]]:
        raise ValueError("Intent chunk token differs from protocol")
    clock = manifest["chunk_clock"]
    if clock["fps"] != 24 or clock["frames"] != [17]:
        raise ValueError("Intent protocol requires the 17/24 chunk clock")
    tokenizer.duplex_chunk_token = chunk["text"]
    tokenizer.duplex_protocol_manifest = manifest
    return manifest


@dataclass(frozen=True)
class FrameV5Fragment:
    prompt: dict
    expected_token_ids: list[int]
    shared_offsets: tuple[int, ...] | None
    shared_token_ids: tuple[int, ...] | None
    shared_lengths: tuple[int, int]


class NativeFrameV5Serializer:
    def __init__(
        self,
        tokenizer,
        processor,
        *,
        assistant_description,
        total_frames,
        max_pixels=16384,
        fps=24,
    ):
        if isinstance(assistant_description, str):
            description = assistant_description.strip()
        else:
            fields = ("appearance", "environment", "initial_pose")
            if any(
                not isinstance(assistant_description.get(k), str) or not assistant_description[k].strip()
                for k in fields
            ):
                raise ValueError("Missing static assistant description")
            description = " ".join(assistant_description[k].strip() for k in fields)
        if any(t in description for t in ("<|", "<wait>", "<blank>", "<chunk_")):
            raise ValueError("Assistant description contains protocol controls")
        if type(total_frames) is not int or total_frames < 4 or fps != 24 or max_pixels < 56 * 56:
            raise ValueError("Invalid frame-v5 media geometry/clock")
        self.tokenizer, self.processor = tokenizer, processor
        self.video_processor = processor.video_processor
        self.total_frames, self.fps = total_frames, fps
        self.size = {"shortest_edge": 1024, "longest_edge": max_pixels}
        self.video_processor.size = dict(self.size)
        manifest = getattr(tokenizer, "duplex_protocol_manifest", {})
        explicit_speak = manifest.get("training_options", {}).get("explicit_speak_token", False)
        system = build_system_prompt(tokenizer.duplex_chunk_token, description, explicit_speak)
        messages = [dict(role="system", content=system), dict(role="assistant", content="<wait>")]
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        self.prefix = self.encode(rendered)
        offsets = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
        self.shared_offsets = []
        lengths = []
        for value, start in (
            (description, system.index('"' + description + '"') + 1),
            (SPEECH_CUE, system.rindex(SPEECH_CUE)),
        ):
            start += rendered.index(system)
            rows = [i for i, (a, b) in enumerate(offsets) if a < start + len(value) and b > start]
            self.shared_offsets.extend(rows)
            lengths.append(len(rows))
        self.shared_lengths = tuple(lengths)
        self.separator = self.encode("<|im_end|>\n")

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def fragment(self, rgb, *, frame_start, user_token_ids=()):
        """Caller supplies only committed user IDs, never future ASR text.

        Pure/idempotent: frame_start selects first/continuation prefix. Producer
        owns block sequencing, so a preprocessing retry cannot advance state.
        """
        if (
            not isinstance(rgb, np.ndarray)
            or rgb.dtype != np.uint8
            or rgb.ndim != 4
            or rgb.shape[-1] != 3
            or len(rgb) != 17
            or type(frame_start) is not int
            or frame_start < 0
            or frame_start + len(rgb) > self.total_frames
        ):
            raise ValueError("Expected complete uint8 causal codec observation")
        ids = list(user_token_ids)
        forbidden = set(self.tokenizer.all_special_ids)
        if any(type(i) is not int or i < 0 or i >= len(self.tokenizer) or i in forbidden for i in ids):
            raise ValueError("User speech must contain natural committed token IDs")
        body = ids or self.encode("<blank>")
        from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor, smart_resize

        if type(self.video_processor) is not Qwen3VLVideoProcessor or not self.video_processor.do_resize:
            raise ValueError("Grid-only path requires the audited native Qwen3VL processor")
        patch = self.video_processor.patch_size
        temporal = self.video_processor.temporal_patch_size
        if temporal != 2:
            raise ValueError("Frame-v5 requires temporal patch size 2")
        padded_count = len(rgb) + len(rgb) % 2
        height, width = smart_resize(
            padded_count,
            rgb.shape[1],
            rgb.shape[2],
            temporal_factor=temporal,
            factor=patch * self.video_processor.merge_size,
            min_pixels=self.size["shortest_edge"],
            max_pixels=self.size["longest_edge"],
        )
        t, h, w = padded_count // temporal, height // patch, width // patch
        merge = int(self.video_processor.merge_size)
        count = h * w // merge**2
        if t != (len(rgb) + 1) // 2 or count < 1 or h * w % merge**2:
            raise ValueError("Invalid independent frame-v5 visual grid")
        video = "".join(
            f"<{min(frame_start + 2 * j + 1, frame_start + len(rgb) - 1) / self.fps:.1f} seconds>"
            + "<|vision_start|>"
            + "<|video_pad|>" * count
            + "<|vision_end|>"
            for j in range(t)
        )
        prefix = self.prefix if frame_start == 0 else self.separator
        suffix = body + self.encode("<|im_end|>\n<|im_start|>assistant\n")
        expected = list(prefix) + self.encode("<|im_start|>user\n" + video) + suffix
        # vLLM's newer processors expand bare video_pad into timestamp/vision
        # triplets; old processors require the surrounding markers.
        from vllm.model_executor.models.qwen3_vl import Qwen3VLMultiModalProcessor

        expansion = Qwen3VLMultiModalProcessor._expands_only_video_token
        bare = expansion(self.processor) if callable(expansion) else expansion
        placeholder = "<|video_pad|>" if bare else "<|vision_start|><|video_pad|><|vision_end|>"
        prompt = dict(
            prompt_token_ids=list(prefix) + self.encode("<|im_start|>user\n" + placeholder) + suffix,
            multi_modal_data={
                "video": (
                    rgb,
                    dict(
                        fps=float(self.fps),
                        total_num_frames=self.total_frames,
                        frames_indices=list(range(frame_start, frame_start + len(rgb))),
                        do_sample_frames=False,
                    ),
                )
            },
            mm_processor_kwargs=dict(do_sample_frames=False, size=dict(self.size)),
        )
        offsets = tuple(self.shared_offsets) if frame_start == 0 else None
        return FrameV5Fragment(
            prompt,
            expected,
            offsets,
            tuple(expected[i] for i in offsets) if offsets is not None else None,
            self.shared_lengths,
        )
