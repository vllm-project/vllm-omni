# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Regression tests for multistage generation input construction."""

from __future__ import annotations

import asyncio
from io import BytesIO
from types import SimpleNamespace

import pybase64 as base64
import pytest
from PIL import Image
from vllm.sampling_params import SamplingParams

from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture
def serving_chat():
    from vllm_omni.entrypoints.openai.serving_chat import OmniOpenAIServingChat

    return object.__new__(OmniOpenAIServingChat)


def test_edit_references_accept_pil_and_base64_in_order(serving_chat):
    serving_chat._diffusion_engine = SimpleNamespace(stage_configs=[None, None])
    source = Image.new("RGB", (3, 2), color="red")
    source.info["dpi"] = (72, 72)
    encoded = BytesIO()
    Image.new("L", (2, 1), 123).save(encoded, format="PNG")
    _, prompt, _, images = serving_chat._prepare_diffusion_image_request(
        prompt="edit",
        reference_images=[source, "invalid base64", base64.b64encode(encoded.getvalue()).decode()],
    )
    source.close()
    assert prompt["multi_modal_data"]["image"] == images
    assert [(im.mode, im.size, im.getpixel((0, 0))) for im in images] == [
        ("RGB", (3, 2), (255, 0, 0)),
        ("L", (2, 1), 123),
    ]
    assert images[0].format == "PNG" and images[0].info == {}


def test_static_webp_edit_reference_skips_png_save(serving_chat, monkeypatch):
    pytest.importorskip("PIL._webp")
    with BytesIO() as upload:
        Image.new("RGB", (3, 2), (34, 56, 78)).save(upload, format="WEBP", lossless=True)
        upload.seek(0)
        with Image.open(upload) as source:
            with BytesIO() as expected_png:
                source.save(expected_png, format="PNG")
                expected_png.seek(0)
                with Image.open(expected_png) as expected:
                    expected_pixels = expected.tobytes()
                    expected_info = expected.info.copy()

            def unexpected_save(*args, **kwargs):
                pytest.fail("A plain WebP edit reference should pass directly to the engine")

            monkeypatch.setattr(Image.Image, "save", unexpected_save)
            frame = serving_chat._snapshot_edit_reference(source)

    assert frame.format == "PNG"
    assert frame.info == expected_info
    assert frame.tobytes() == expected_pixels


def test_edit_reference_preserves_palette_transparency(serving_chat):
    source = Image.new("P", (2, 1))
    source.putpalette([255, 0, 0, 0, 0, 255])
    source.putdata([0, 1])
    source.info["transparency"] = 0
    frame = serving_chat._snapshot_edit_reference(source)
    source.close()
    assert frame.mode == "P"
    assert frame.info["transparency"] == 0
    assert frame.convert("RGBA").tobytes() == bytes((255, 0, 0, 0, 0, 0, 255, 255))


def test_build_multistage_generation_inputs_applies_stage_specific_overrides(serving_chat):
    from vllm_omni.entrypoints.openai.serving_chat import OmniOpenAIServingChat

    engine = SimpleNamespace(
        stage_configs=[
            SimpleNamespace(stage_type="llm", is_comprehension=True),
            SimpleNamespace(stage_type="diffusion", is_comprehension=False),
            SimpleNamespace(stage_type="diffusion", is_comprehension=False),
        ],
        default_sampling_params_list=[
            SamplingParams(temperature=0.2, seed=11),
            OmniDiffusionSamplingParams(),
            OmniDiffusionSamplingParams(),
        ],
    )
    reference_image = Image.new("RGB", (24, 24), color="green")
    extra_body = {
        "negative_prompt": "blurry",
        "num_outputs_per_prompt": 2,
        "num_inference_steps": 28,
        "guidance_scale": 7.5,
        "true_cfg_scale": 5.0,
        "guidance_scale_2": 1.25,
        "layers": 6,
        "resolution": 1024,
        "lora": {"name": "adapter-a", "path": "/tmp/adapter-a", "scale": 0.6},
    }
    gen_params = OmniDiffusionSamplingParams(height=768, width=1024, seed=0, num_outputs_per_prompt=2)

    engine_prompt, sampling_params_list = OmniOpenAIServingChat._build_multistage_generation_inputs(
        serving_chat,
        engine=engine,
        prompt="draw a robot",
        extra_body=extra_body,
        reference_images=[reference_image],
        gen_params=gen_params,
    )

    assert engine_prompt["prompt"] == "draw a robot"
    assert engine_prompt["modalities"] == ["img2img"]
    assert engine_prompt["negative_prompt"] == "blurry"
    assert engine_prompt["mm_processor_kwargs"] == {
        "target_h": 768,
        "target_w": 1024,
        "vae_generator_seed": 0,
        "modalities": ["img2img"],
    }
    assert engine_prompt["multi_modal_data"]["img2img"].size == (24, 24)

    assert len(sampling_params_list) == 3
    assert sampling_params_list[0].temperature == 0.2
    assert sampling_params_list[0].seed == 0
    assert sampling_params_list[0].extra_args == {"target_h": 768, "target_w": 1024}
    assert sampling_params_list[1] is not gen_params
    assert sampling_params_list[2] is not gen_params
    assert sampling_params_list[1] is not sampling_params_list[2]
    assert sampling_params_list[1].height == 768
    assert sampling_params_list[1].width == 1024
    assert sampling_params_list[1].seed == 0
    assert sampling_params_list[1].num_inference_steps == 28
    assert sampling_params_list[1].guidance_scale == 7.5
    assert sampling_params_list[1].num_outputs_per_prompt == 2
    assert sampling_params_list[1].true_cfg_scale == 5.0
    assert sampling_params_list[1].lora_request.name == "adapter-a"
    assert sampling_params_list[1].lora_scale == 0.6
    assert sampling_params_list[2].height == 768
    assert sampling_params_list[2].width == 1024
    assert sampling_params_list[2].seed == 0
    assert sampling_params_list[2].num_inference_steps == 28
    assert sampling_params_list[2].lora_request.name == "adapter-a"
    assert sampling_params_list[2].lora_scale == 0.6
    assert gen_params.lora_request is None
    assert engine.default_sampling_params_list[1].height is None
    assert engine.default_sampling_params_list[1].lora_request is None
    assert engine.default_sampling_params_list[2].resolution == 640
    assert engine.default_sampling_params_list[2].lora_request is None


@pytest.mark.parametrize(
    ("gen_params", "expected"),
    [
        (
            OmniDiffusionSamplingParams(height=1024, width=1024),
            {"target_h": 1024, "target_w": 1024, "modalities": ["image"]},
        ),
        # /v1/images/generations without ``size``: no height/width/seed.
        (OmniDiffusionSamplingParams(), {"modalities": ["image"]}),
    ],
)
def test_build_multistage_generation_inputs_forwards_modalities_to_mm_processor(serving_chat, gen_params, expected):
    """MM processors such as Ming-Image read ``modalities`` from mm_processor_kwargs.

    The chat image-generation path already forwards them; /v1/images/generations
    must too, with or without ``size``, or Ming-Image skips its image-generation
    template and the thinker2image bridge rejects the prompt.
    """
    from vllm_omni.entrypoints.openai.serving_chat import OmniOpenAIServingChat

    engine = SimpleNamespace(
        stage_configs=[
            SimpleNamespace(stage_type="llm", is_comprehension=True),
            SimpleNamespace(stage_type="diffusion", is_comprehension=False),
        ],
        default_sampling_params_list=[SamplingParams(temperature=0.0), OmniDiffusionSamplingParams()],
    )

    engine_prompt, _ = OmniOpenAIServingChat._build_multistage_generation_inputs(
        serving_chat,
        engine=engine,
        prompt="a red apple",
        extra_body={},
        reference_images=[],
        gen_params=gen_params,
    )

    assert engine_prompt["modalities"] == ["image"]
    assert engine_prompt["mm_processor_kwargs"] == expected


def test_build_multistage_generation_inputs_forwards_img2img_modalities_without_size(serving_chat):
    """/v1/images/edits with the default ``size=auto`` and no seed sends no height/width/seed."""
    from vllm_omni.entrypoints.openai.serving_chat import OmniOpenAIServingChat

    engine = SimpleNamespace(
        stage_configs=[
            SimpleNamespace(stage_type="llm", is_comprehension=True),
            SimpleNamespace(stage_type="diffusion", is_comprehension=False),
        ],
        default_sampling_params_list=[SamplingParams(temperature=0.0), OmniDiffusionSamplingParams()],
    )
    reference = Image.new("RGB", (24, 24))

    engine_prompt, _ = OmniOpenAIServingChat._build_multistage_generation_inputs(
        serving_chat,
        engine=engine,
        prompt="make the apple green",
        extra_body={},
        reference_images=[reference],
        gen_params=OmniDiffusionSamplingParams(),
    )

    assert engine_prompt["mm_processor_kwargs"] == {"modalities": ["img2img"]}
    assert engine_prompt["multi_modal_data"] == {"img2img": reference}


@pytest.mark.parametrize("extra_body", [{}, {"bot_task": "think"}])
def test_build_multistage_generation_inputs_leaves_mm_uuids_to_content_hash(serving_chat, extra_body):
    """Fixed image UUIDs collide across requests with the same processor kwargs.

    Leave UUID generation to vLLM so cache keys depend on image content.
    """
    from vllm_omni.entrypoints.openai.serving_chat import OmniOpenAIServingChat

    engine = SimpleNamespace(
        stage_configs=[
            SimpleNamespace(stage_type="llm", is_comprehension=True),
            SimpleNamespace(stage_type="diffusion", is_comprehension=False),
        ],
        default_sampling_params_list=[SamplingParams(temperature=0.0), OmniDiffusionSamplingParams()],
    )
    for images in ([Image.new("RGB", (32, 32), color="red")], [Image.new("RGB", (32, 32), c) for c in ("red", "blue")]):
        engine_prompt, _ = OmniOpenAIServingChat._build_multistage_generation_inputs(
            serving_chat,
            engine=engine,
            prompt="edit me",
            extra_body=dict(extra_body),
            reference_images=images,
            gen_params=OmniDiffusionSamplingParams(seed=0),
        )
        assert engine_prompt["multi_modal_data"]
        assert "multi_modal_uuids" not in engine_prompt


def test_build_multistage_generation_inputs_propagates_seed_to_pd_decode(serving_chat):
    from vllm_omni.entrypoints.openai.serving_chat import OmniOpenAIServingChat

    engine = SimpleNamespace(
        stage_configs=[
            SimpleNamespace(stage_type="llm", is_comprehension=True),
            SimpleNamespace(stage_type="llm", is_comprehension=False),
            SimpleNamespace(stage_type="diffusion", is_comprehension=False),
        ],
        default_sampling_params_list=[
            SamplingParams(max_tokens=1, seed=11),
            SamplingParams(max_tokens=8192, seed=22),
            OmniDiffusionSamplingParams(seed=33),
        ],
        _pd_separation_pair=(0, 1),
    )

    _, sampling_params_list = OmniOpenAIServingChat._build_multistage_generation_inputs(
        serving_chat,
        engine=engine,
        prompt="draw a robot",
        extra_body={},
        reference_images=[],
        gen_params=OmniDiffusionSamplingParams(seed=1234),
    )

    assert [params.seed for params in sampling_params_list] == [1234, 1234, 1234]
    assert sampling_params_list[0].max_tokens == 1
    assert sampling_params_list[1].max_tokens == 8192


def test_prepare_multistage_multimodal_inputs_defers_downstream_modalities(serving_chat):
    from vllm_omni.entrypoints.openai.serving_chat import OmniOpenAIServingChat

    image_payload = object()
    serving_chat.engine_client = SimpleNamespace(
        stage_configs=[
            SimpleNamespace(model_stage="asr", requires_multimodal_data=True),
            SimpleNamespace(model_stage="aura", requires_multimodal_data=True),
        ]
    )
    serving_chat.model_config = SimpleNamespace(
        allowed_local_media_path="",
        allowed_media_domains=None,
    )
    request = SimpleNamespace(media_io_kwargs=None)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "audio_url", "audio_url": {"url": "data:audio/wav;base64,abc"}},
                {"type": "image_pil", "image_pil": image_payload},
                {"type": "text", "text": "What changed?"},
            ],
        }
    ]

    stripped_messages, deferred_data = asyncio.run(
        OmniOpenAIServingChat._prepare_multistage_multimodal_inputs(
            serving_chat,
            messages,
            request,
        )
    )

    assert deferred_data == {"image": [image_payload]}
    stripped_content = stripped_messages[0]["content"]
    assert {"type": "image_pil", "image_pil": image_payload} not in stripped_content
    assert {"type": "text", "text": "What changed?"} in stripped_content


def test_needs_multistage_multimodal_split_noops_for_single_stage(serving_chat):
    serving_chat.engine_client = SimpleNamespace(
        stage_configs=[
            SimpleNamespace(model_stage="thinker", requires_multimodal_data=True),
        ]
    )

    assert serving_chat._needs_multistage_multimodal_split() is False


def test_needs_multistage_multimodal_split_noops_for_qwen3_omni(serving_chat):
    serving_chat.engine_client = SimpleNamespace(
        stage_configs=[
            SimpleNamespace(model_stage="thinker", requires_multimodal_data=True),
            SimpleNamespace(model_stage="talker", requires_multimodal_data=False),
            SimpleNamespace(model_stage="code2wav", requires_multimodal_data=False),
        ]
    )

    assert serving_chat._needs_multistage_multimodal_split() is False


def test_needs_multistage_multimodal_split_detects_aura_handoff(serving_chat):
    serving_chat.engine_client = SimpleNamespace(
        stage_configs=[
            SimpleNamespace(model_stage="asr", requires_multimodal_data=True),
            SimpleNamespace(model_stage="aura", requires_multimodal_data=True),
        ]
    )

    assert serving_chat._needs_multistage_multimodal_split() is True


def test_joyai_asr_profile_bypasses_asr_without_audio(serving_chat):
    from vllm_omni.entrypoints.async_omni import AsyncOmni
    from vllm_omni.model_executor.models.joyai_vl_interaction.pipeline import JOYAI_VL_INTERACTION_ASR_PIPELINE

    engine_client = object.__new__(AsyncOmni)
    engine_client.engine = SimpleNamespace(stage_configs=list(JOYAI_VL_INTERACTION_ASR_PIPELINE.stages))
    serving_chat.engine_client = engine_client
    image = {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,abc"}}
    audio = {"type": "input_audio", "input_audio": {"data": "abc", "format": "wav"}}

    def entry_stage_id(content):
        modalities = serving_chat._input_modalities([{"role": "user", "content": content}])
        return engine_client.resolve_entry_stage_id(modalities)

    # Audio enters at Qwen3-ASR, which defers the image/video parts to JoyAI.
    assert entry_stage_id([audio, image]) == 0
    assert serving_chat._deferred_multimodal_modalities() == {"image", "video"}
    # Without audio the request enters at JoyAI directly.
    assert entry_stage_id([image]) == 1
    assert entry_stage_id("What happened?") == 1


def test_build_multistage_generation_inputs_multi_image_emits_n_img_placeholders(serving_chat):
    """N reference images with bot_task set must emit N <img> placeholders.

    Regression: prior to the multi-image online fix, build_prompt was
    called without num_images, defaulting to 1. A 2-image edit request
    would only get a single <img> placeholder in the AR prompt; vLLMs
    _process_multimodal then raised
    AssertionError(Failed to apply prompt replacement for mm_items[image][1])
    when trying to replace the second image (no placeholder left for it).

    Pins the contract that build_prompt() is invoked with the actual image
    count so multi-image IT2I is wired correctly through the online
    /v1/images/edits path.
    """
    from vllm_omni.entrypoints.openai.serving_chat import OmniOpenAIServingChat

    engine = SimpleNamespace(
        stage_configs=[
            SimpleNamespace(stage_type="llm", is_comprehension=True),
            SimpleNamespace(stage_type="diffusion", is_comprehension=False),
        ],
        default_sampling_params_list=[
            SamplingParams(temperature=0.0),
            OmniDiffusionSamplingParams(),
        ],
    )
    IMG = "<img>"
    images = [Image.new("RGB", (32, 32), color="red") for _ in range(3)]

    for n in (1, 2, 3):
        engine_prompt, _ = OmniOpenAIServingChat._build_multistage_generation_inputs(
            serving_chat,
            engine=engine,
            prompt="edit me",
            extra_body={"bot_task": "think"},
            reference_images=images[:n],
            gen_params=OmniDiffusionSamplingParams(),
        )
        prompt_str = engine_prompt["prompt"]
        assert prompt_str.count("<img>") == n, (
            f"N={n}: expected {n} <img> placeholders, got {prompt_str.count(IMG)} -- prompt: {prompt_str!r}"
        )


def test_build_multistage_generation_inputs_tokenizer_path_emits_prompt_token_ids(serving_chat):
    """When a tokenizer is provided, the helper must emit HF byte-for-byte
    prompt_token_ids and forward use_system_prompt to the engine prompt.

    Regression: prior to the HF-byte-equivalent fix, online IT2I always
    passed the prompt as a single string. The engine then BPE-merged across
    chat-template segment boundaries (e.g. user_prompt-ending punctuation
    plus the trailing \n\n before \"Assistant: \") producing a token
    sequence that differs from HF apply_chat_template / offline
    end2end.py. AR generated different cot_text (706 tokens / 1190 chars
    vs offline 661 / 1118 for the same inputs) and DiT produced a visually
    different image (yin-yang on brushed-metal vs three-blue swirl on
    canvas) under the same seed.

    Pins:
      1. engine_prompt[\"prompt_token_ids\"] is set when tokenizer is passed.
      2. engine_prompt[\"prompt\"] stays as the raw user prompt -- the DiT
         side rebuilds its own system prefix via use_system_prompt.
      3. engine_prompt[\"use_system_prompt\"] == \"en_unified\" so
         ar2diffusion forwards the matching system prompt to DiT.
      4. N reference images emit N <img> token ids in the AR sequence.
    """
    from vllm_omni.entrypoints.openai.serving_chat import OmniOpenAIServingChat

    # Minimal FakeTokenizer mirroring tests/diffusion/.../test_hunyuan_image3_it2i_multi_image.py
    class FakeTokenizer:
        SPECIAL = {
            "<|startoftext|>": 1,
            "<img>": 2,
            "<think>": 3,
            "<recaption>": 4,
        }

        def convert_tokens_to_ids(self, tok: str) -> int:
            return self.SPECIAL.get(tok, 0)

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return list(range(100, 100 + len(text)))

    engine = SimpleNamespace(
        stage_configs=[
            SimpleNamespace(stage_type="llm", is_comprehension=True),
            SimpleNamespace(stage_type="diffusion", is_comprehension=False),
        ],
        default_sampling_params_list=[
            SamplingParams(temperature=0.0),
            OmniDiffusionSamplingParams(),
        ],
    )
    PROMPT_KEY = "prompt"
    USP_KEY = "use_system_prompt"
    images = [Image.new("RGB", (32, 32), color="red") for _ in range(3)]

    for n in (1, 2, 3):
        tok = FakeTokenizer()
        engine_prompt, _ = OmniOpenAIServingChat._build_multistage_generation_inputs(
            serving_chat,
            engine=engine,
            prompt="edit me",
            extra_body={"bot_task": "think"},
            reference_images=images[:n],
            gen_params=OmniDiffusionSamplingParams(),
            tokenizer=tok,
        )
        # (1) prompt_token_ids must be set and non-empty
        assert "prompt_token_ids" in engine_prompt, f"N={n}: prompt_token_ids missing"
        token_ids = engine_prompt["prompt_token_ids"]
        assert isinstance(token_ids, list) and len(token_ids) > 0, f"N={n}: prompt_token_ids empty"
        # (2) raw prompt preserved (DiT bridge needs raw user text)
        assert engine_prompt["prompt"] == "edit me", (
            f"N={n}: prompt must stay raw user text, got {engine_prompt[PROMPT_KEY]!r}"
        )
        # (3) use_system_prompt forwarded for ar2diffusion bridge
        assert engine_prompt.get("use_system_prompt") == "en_unified", (
            f"N={n}: use_system_prompt must be en_unified, got {engine_prompt.get(USP_KEY)!r}"
        )
        # (4) N <img> token ids (id=2 in FakeTokenizer)
        img_count = token_ids.count(2)
        assert img_count == n, f"N={n}: expected {n} <img> token ids in prompt_token_ids, got {img_count}"


def test_build_multistage_generation_inputs_hunyuan_pd_default_builds_prompt_tokens(serving_chat):
    """Default Hunyuan PD API requests must also use the Hunyuan prompt builder.

    Omitting all prompt knobs used to bypass ``build_prompt_tokens``. AR then
    tokenized raw text (no BOS/system/user/Assistant prefix) while DiT always
    applied the Hunyuan chat template. Under KV reuse the transferred prefix
    could not match the layout and the request failed or injected mismatched
    KV. Default T2I is plain mode with the unified system prompt.
    """
    from vllm_omni.diffusion.models.hunyuan_image3.prompt_utils import build_prompt_tokens, resolve_stop_token_ids
    from vllm_omni.entrypoints.openai.serving_chat import OmniOpenAIServingChat

    class FakeTokenizer:
        SPECIAL = {
            "<|startoftext|>": 1,
            "<img>": 2,
            " thinking": 3,
            "<recaption>": 4,
        }

        def convert_tokens_to_ids(self, tok: str) -> int:
            return self.SPECIAL.get(tok, 0)

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return list(range(100, 100 + len(text)))

    engine = SimpleNamespace(
        stage_configs=[
            SimpleNamespace(stage_type="llm", is_comprehension=True),
            SimpleNamespace(stage_type="llm", is_comprehension=False),
            SimpleNamespace(stage_type="diffusion", is_comprehension=False),
        ],
        default_sampling_params_list=[
            SamplingParams(temperature=0.0),
            SamplingParams(temperature=0.0),
            OmniDiffusionSamplingParams(),
        ],
        _pd_separation_pair=(0, 1),
    )
    serving_chat._multistage_model_class_name = "HunyuanImage3ForCausalMM"
    tokenizer = FakeTokenizer()
    engine_prompt, sampling_params_list = OmniOpenAIServingChat._build_multistage_generation_inputs(
        serving_chat,
        engine=engine,
        prompt="draw a cat",
        extra_body={},
        reference_images=[],
        gen_params=OmniDiffusionSamplingParams(),
        tokenizer=tokenizer,
    )

    expected = build_prompt_tokens("draw a cat", tokenizer, task="t2i")
    assert engine_prompt["prompt_token_ids"] == expected.token_ids
    assert engine_prompt["use_system_prompt"] == "en_unified"
    assert "bot_task" not in engine_prompt
    # Normal requests retain the model-derived Hunyuan stops.
    assert sampling_params_list[0].stop_token_ids == resolve_stop_token_ids(task="t2i")


@pytest.mark.parametrize("explicit_stop_token_ids", [[], [17, 18]])
def test_build_multistage_generation_inputs_hunyuan_explicit_stops_replace_model_stops(
    serving_chat, explicit_stop_token_ids
):
    """An explicit stop list must win over Hunyuan's model-derived stops.

    This splits prompt construction from stop policy: prompt tokens still come
    from the Hunyuan builder, while fixed-length/throughput requests can pass
    ``stop_token_ids=[]`` so ``max_tokens`` controls the output length.
    """
    from vllm_omni.diffusion.models.hunyuan_image3.prompt_utils import build_prompt_tokens
    from vllm_omni.entrypoints.openai.serving_chat import OmniOpenAIServingChat

    class FakeTokenizer:
        SPECIAL = {
            "<|startoftext|>": 1,
            "<img>": 2,
            " thinking": 3,
            "<recaption>": 4,
        }

        def convert_tokens_to_ids(self, tok: str) -> int:
            return self.SPECIAL.get(tok, 0)

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return list(range(100, 100 + len(text)))

    engine = SimpleNamespace(
        stage_configs=[
            SimpleNamespace(stage_type="llm", is_comprehension=True),
            SimpleNamespace(stage_type="diffusion", is_comprehension=False),
        ],
        default_sampling_params_list=[
            SamplingParams(max_tokens=1024, ignore_eos=True),
            OmniDiffusionSamplingParams(),
        ],
    )
    serving_chat._multistage_model_class_name = "HunyuanImage3ForCausalMM"
    tokenizer = FakeTokenizer()
    engine_prompt, sampling_params_list = OmniOpenAIServingChat._build_multistage_generation_inputs(
        serving_chat,
        engine=engine,
        prompt="draw a cat",
        extra_body={
            "use_system_prompt": "custom",
            "system_prompt": "",
            "stop_token_ids": explicit_stop_token_ids,
        },
        reference_images=[],
        gen_params=OmniDiffusionSamplingParams(),
        tokenizer=tokenizer,
    )

    expected = build_prompt_tokens("draw a cat", tokenizer, task="t2i", sys_type="custom", custom_system_prompt="")
    assert engine_prompt["prompt_token_ids"] == expected.token_ids
    assert engine_prompt["use_system_prompt"] == "custom"
    assert "bot_task" not in engine_prompt
    assert sampling_params_list[0].stop_token_ids == explicit_stop_token_ids
    assert sampling_params_list[0].max_tokens == 1024


def test_build_multistage_generation_inputs_hunyuan_nonpd_request_sampling_overrides(serving_chat):
    """Non-PD Hunyuan AR stages honor explicit request sampling overrides."""
    from vllm_omni.entrypoints.openai.serving_chat import OmniOpenAIServingChat

    engine = SimpleNamespace(
        stage_configs=[
            SimpleNamespace(stage_type="llm", is_comprehension=True),
            SimpleNamespace(stage_type="diffusion", is_comprehension=False),
        ],
        default_sampling_params_list=[
            SamplingParams(max_tokens=1024, temperature=0.0, stop_token_ids=[7]),
            OmniDiffusionSamplingParams(),
        ],
    )
    serving_chat._multistage_model_class_name = "HunyuanImage3ForCausalMM"
    _, sampling_params_list = OmniOpenAIServingChat._build_multistage_generation_inputs(
        serving_chat,
        engine=engine,
        prompt="draw a cat",
        extra_body={"max_tokens": 3, "temperature": 1.0, "stop_token_ids": []},
        reference_images=[],
        gen_params=OmniDiffusionSamplingParams(),
    )

    assert sampling_params_list[0].max_tokens == 3
    assert sampling_params_list[0].temperature == 1.0
    assert sampling_params_list[0].stop_token_ids == []
    assert getattr(sampling_params_list[1], "stop_token_ids", None) is None


def test_build_multistage_generation_inputs_hunyuan_pd_request_sampling_overrides(serving_chat):
    """PD Hunyuan applies request sampling controls to both AR stages."""
    from vllm_omni.entrypoints.openai.serving_chat import OmniOpenAIServingChat

    engine = SimpleNamespace(
        stage_configs=[
            SimpleNamespace(stage_type="llm", is_comprehension=True),
            SimpleNamespace(stage_type="llm", is_comprehension=False),
            SimpleNamespace(stage_type="diffusion", is_comprehension=False),
        ],
        default_sampling_params_list=[
            SamplingParams(max_tokens=1024, temperature=0.0, stop_token_ids=[7]),
            SamplingParams(
                max_tokens=1024,
                temperature=0.0,
                stop_token_ids=[7],
                extra_args={"pd_resume_from_prefill": True},
            ),
            OmniDiffusionSamplingParams(),
        ],
        _pd_separation_pair=(0, 1),
    )
    serving_chat._multistage_model_class_name = "HunyuanImage3ForCausalMM"
    _, sampling_params_list = OmniOpenAIServingChat._build_multistage_generation_inputs(
        serving_chat,
        engine=engine,
        prompt="draw a cat",
        extra_body={"max_tokens": 3, "temperature": 1.0, "stop_token_ids": []},
        reference_images=[],
        gen_params=OmniDiffusionSamplingParams(),
    )

    for index in (0, 1):
        assert sampling_params_list[index].max_tokens == 3
        assert sampling_params_list[index].temperature == 1.0
        assert sampling_params_list[index].stop_token_ids == []
    assert getattr(sampling_params_list[2], "stop_token_ids", None) is None


@pytest.mark.parametrize(
    ("extra_body", "match"),
    [
        ({"max_tokens": 0}, "max_tokens"),
        ({"max_tokens": "many"}, "max_tokens"),
        ({"temperature": -1}, "temperature"),
        ({"temperature": "hot"}, "temperature"),
        ({"temperature": float("nan")}, "temperature"),
    ],
)
def test_build_multistage_generation_inputs_rejects_invalid_hunyuan_sampling_overrides(serving_chat, extra_body, match):
    from vllm_omni.entrypoints.openai.serving_chat import OmniOpenAIServingChat

    engine = SimpleNamespace(
        stage_configs=[
            SimpleNamespace(stage_type="llm", is_comprehension=True),
            SimpleNamespace(stage_type="diffusion", is_comprehension=False),
        ],
        default_sampling_params_list=[
            SamplingParams(max_tokens=1024, temperature=0.0, stop_token_ids=[7]),
            OmniDiffusionSamplingParams(),
        ],
    )
    serving_chat._multistage_model_class_name = "HunyuanImage3ForCausalMM"
    with pytest.raises(ValueError, match=match):
        OmniOpenAIServingChat._build_multistage_generation_inputs(
            serving_chat,
            engine=engine,
            prompt="draw a cat",
            extra_body=extra_body,
            reference_images=[],
            gen_params=OmniDiffusionSamplingParams(),
        )


def test_build_multistage_generation_inputs_hunyuan_pd_default_reference_prompt_tokens(serving_chat):
    """Default PD image-editing requests keep the task's ``think`` AR default."""
    from vllm_omni.diffusion.models.hunyuan_image3.prompt_utils import build_prompt_tokens
    from vllm_omni.entrypoints.openai.serving_chat import OmniOpenAIServingChat

    class FakeTokenizer:
        SPECIAL = {
            "<|startoftext|>": 1,
            "<img>": 2,
            " thinking": 3,
            "<recaption>": 4,
        }

        def convert_tokens_to_ids(self, tok: str) -> int:
            return self.SPECIAL.get(tok, 0)

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return list(range(100, 100 + len(text)))

    engine = SimpleNamespace(
        stage_configs=[
            SimpleNamespace(stage_type="llm", is_comprehension=True),
            SimpleNamespace(stage_type="llm", is_comprehension=False),
            SimpleNamespace(stage_type="diffusion", is_comprehension=False),
        ],
        default_sampling_params_list=[
            SamplingParams(temperature=0.0),
            SamplingParams(temperature=0.0),
            OmniDiffusionSamplingParams(),
        ],
        _pd_separation_pair=(0, 1),
    )
    serving_chat._multistage_model_class_name = "HunyuanImage3ForCausalMM"
    tokenizer = FakeTokenizer()
    engine_prompt, _ = OmniOpenAIServingChat._build_multistage_generation_inputs(
        serving_chat,
        engine=engine,
        prompt="edit me",
        extra_body={},
        reference_images=[Image.new("RGB", (32, 32), color="red")],
        gen_params=OmniDiffusionSamplingParams(),
        tokenizer=tokenizer,
    )

    expected = build_prompt_tokens("edit me", tokenizer, task="it2i", num_images=1)
    assert engine_prompt["prompt_token_ids"] == expected.token_ids
    assert engine_prompt["use_system_prompt"] == "en_unified"
    assert engine_prompt["bot_task"] == "think"


def test_build_multistage_generation_inputs_hunyuan_nonpd_default_reference_prompt_unchanged(serving_chat):
    """Non-PD default image editing keeps its existing raw-prompt path."""
    from vllm_omni.entrypoints.openai.serving_chat import OmniOpenAIServingChat

    engine = SimpleNamespace(
        stage_configs=[
            SimpleNamespace(stage_type="llm", is_comprehension=True),
            SimpleNamespace(stage_type="diffusion", is_comprehension=False),
        ],
        default_sampling_params_list=[
            SamplingParams(temperature=0.0),
            OmniDiffusionSamplingParams(),
        ],
    )
    serving_chat._multistage_model_class_name = "HunyuanImage3ForCausalMM"
    engine_prompt, _ = OmniOpenAIServingChat._build_multistage_generation_inputs(
        serving_chat,
        engine=engine,
        prompt="edit me",
        extra_body={},
        reference_images=[Image.new("RGB", (32, 32), color="red")],
        gen_params=OmniDiffusionSamplingParams(),
    )

    assert "prompt_token_ids" not in engine_prompt
    assert "use_system_prompt" not in engine_prompt
    assert "bot_task" not in engine_prompt


@pytest.mark.parametrize(
    ("reference_images", "expected_bot_task"),
    [
        ([], None),
        ([Image.new("RGB", (32, 32), color="red")], "think"),
    ],
)
def test_build_multistage_generation_inputs_matches_prompt_builder_bot_task_default(
    serving_chat, reference_images, expected_bot_task
):
    """An omitted bot_task must follow the prompt builder's task default.

    Text-to-image uses plain mode (no bot_task); image editing defaults to
    ``think``. Forcing one default for both made DiT rebuild a different
    trigger/system-prompt prefix than AR tokenized.
    """
    from vllm_omni.entrypoints.openai.serving_chat import OmniOpenAIServingChat

    engine = SimpleNamespace(
        stage_configs=[
            SimpleNamespace(stage_type="llm", is_comprehension=True),
            SimpleNamespace(stage_type="diffusion", is_comprehension=False),
        ],
        default_sampling_params_list=[
            SamplingParams(temperature=0.0),
            OmniDiffusionSamplingParams(),
        ],
    )
    serving_chat._multistage_model_class_name = "HunyuanImage3ForCausalMM"
    engine_prompt, _ = OmniOpenAIServingChat._build_multistage_generation_inputs(
        serving_chat,
        engine=engine,
        prompt="edit me",
        extra_body={"use_system_prompt": "en_recaption"},
        reference_images=reference_images,
        gen_params=OmniDiffusionSamplingParams(),
    )
    assert engine_prompt.get("bot_task") == expected_bot_task


def test_build_multistage_generation_inputs_bot_task_semantic_changes_trigger_and_sys(serving_chat):
    """Passing bot_task=think_recaption (vs default "think") must flip the
    resolved sys_type to en_think_recaption (and trigger tag is still
    <think>). Pins that the API actually plumbs the bot_task semantic
    through to build_prompt rather than ignoring it.
    """
    from vllm_omni.entrypoints.openai.serving_chat import OmniOpenAIServingChat

    engine = SimpleNamespace(
        stage_configs=[
            SimpleNamespace(stage_type="llm", is_comprehension=True),
            SimpleNamespace(stage_type="diffusion", is_comprehension=False),
        ],
        default_sampling_params_list=[
            SamplingParams(temperature=0.0),
            OmniDiffusionSamplingParams(),
        ],
    )
    images = [Image.new("RGB", (32, 32), color="red")]

    # Default bot_task (think) -> en_unified system prompt baked into the
    # legacy string path. Use legacy build_prompt (tokenizer=None) so the
    # rendered prompt is a string we can grep.
    think_prompt, _ = OmniOpenAIServingChat._build_multistage_generation_inputs(
        serving_chat,
        engine=engine,
        prompt="edit me",
        extra_body={"task": "it2i", "bot_task": "think"},
        reference_images=images,
        gen_params=OmniDiffusionSamplingParams(),
    )
    # think_recaption -> en_think_recaption system prompt (different content).
    recap_prompt, _ = OmniOpenAIServingChat._build_multistage_generation_inputs(
        serving_chat,
        engine=engine,
        prompt="edit me",
        extra_body={"task": "it2i", "bot_task": "think_recaption"},
        reference_images=images,
        gen_params=OmniDiffusionSamplingParams(),
    )
    assert think_prompt["prompt"] != recap_prompt["prompt"], (
        "bot_task semantic must change the rendered system prompt: "
        f"think/think_recaption produced identical strings (len={len(think_prompt['prompt'])})"
    )


def test_build_multistage_generation_inputs_sys_type_override(serving_chat):
    """Caller-supplied sys_type must override the bot_task-derived default.
    Mirrors offline `--bot-task think_recaption --sys-type en_unified`
    where the user wants think_recaptions trigger but the unified system
    prompt body.
    """
    from vllm_omni.entrypoints.openai.serving_chat import OmniOpenAIServingChat

    engine = SimpleNamespace(
        stage_configs=[
            SimpleNamespace(stage_type="llm", is_comprehension=True),
            SimpleNamespace(stage_type="diffusion", is_comprehension=False),
        ],
        default_sampling_params_list=[
            SamplingParams(temperature=0.0),
            OmniDiffusionSamplingParams(),
        ],
    )
    images = [Image.new("RGB", (32, 32), color="red")]

    # think_recaption defaults sys_type -> en_think_recaption.
    default_sys, _ = OmniOpenAIServingChat._build_multistage_generation_inputs(
        serving_chat,
        engine=engine,
        prompt="edit me",
        extra_body={"task": "it2i", "bot_task": "think_recaption"},
        reference_images=images,
        gen_params=OmniDiffusionSamplingParams(),
    )
    # sys_type=en_unified overrides -> same system body as bot_task=think.
    overridden, _ = OmniOpenAIServingChat._build_multistage_generation_inputs(
        serving_chat,
        engine=engine,
        prompt="edit me",
        extra_body={"task": "it2i", "bot_task": "think_recaption", "sys_type": "en_unified"},
        reference_images=images,
        gen_params=OmniDiffusionSamplingParams(),
    )
    plain_think, _ = OmniOpenAIServingChat._build_multistage_generation_inputs(
        serving_chat,
        engine=engine,
        prompt="edit me",
        extra_body={"task": "it2i", "bot_task": "think"},
        reference_images=images,
        gen_params=OmniDiffusionSamplingParams(),
    )

    # Override must (a) differ from the no-override default, and (b) equal
    # the prompt that bot_task=think produces (both end up with
    # en_unified system body + <think> trigger).
    assert overridden["prompt"] != default_sys["prompt"], (
        "sys_type override must change the rendered prompt body vs the bot_task default"
    )
    assert overridden["prompt"] == plain_think["prompt"], (
        "sys_type=en_unified + bot_task=think_recaption must produce the same prompt as "
        "bot_task=think (both = en_unified system body + <think> trigger)"
    )


def test_build_multistage_generation_inputs_custom_system_prompt(serving_chat):
    """`extra_body["system_prompt"]` must reach build_prompt as
    `custom_system_prompt`, enabling sys_type="custom" callers to inject
    a verbatim system body. Without this plumbing the sys_type="custom"
    branch in get_system_prompt() returns None and silently drops the
    user-supplied content.
    """
    from vllm_omni.entrypoints.openai.serving_chat import OmniOpenAIServingChat

    engine = SimpleNamespace(
        stage_configs=[
            SimpleNamespace(stage_type="llm", is_comprehension=True),
            SimpleNamespace(stage_type="diffusion", is_comprehension=False),
        ],
        default_sampling_params_list=[
            SamplingParams(temperature=0.0),
            OmniDiffusionSamplingParams(),
        ],
    )
    images = [Image.new("RGB", (32, 32), color="red")]

    marker = "ZZZ_CUSTOM_SYSTEM_PROMPT_MARKER_ZZZ"

    out, _ = OmniOpenAIServingChat._build_multistage_generation_inputs(
        serving_chat,
        engine=engine,
        prompt="edit me",
        extra_body={
            "task": "it2i",
            "bot_task": "think",
            "sys_type": "custom",
            "system_prompt": marker,
        },
        reference_images=images,
        gen_params=OmniDiffusionSamplingParams(),
    )
    assert marker in out["prompt"], (
        f"custom system_prompt content must reach the rendered prompt; "
        f"marker {marker!r} not found in prompt of length {len(out['prompt'])}"
    )


def test_build_multistage_generation_inputs_sets_ar_stop_token_ids_with_explicit_size(serving_chat):
    """When height+width are provided with bot_task, the AR (llm) stage
    must receive stop_token_ids from resolve_stop_token_ids so AR stops
    at the correct terminator instead of generating until max_tokens.

    Without this, AR would generate past the cot boundary and produce
    garbage that the DiT bridge cannot parse.
    """
    from vllm_omni.entrypoints.openai.serving_chat import OmniOpenAIServingChat

    class FakeTokenizer:
        SPECIAL = {
            "<|startoftext|>": 1,
            "<img>": 2,
            "<recaption>": 4,
        }

        def convert_tokens_to_ids(self, tok: str) -> int:
            return self.SPECIAL.get(tok, 0)

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return list(range(100, 100 + len(text)))

    engine = SimpleNamespace(
        stage_configs=[
            SimpleNamespace(stage_type="llm", is_comprehension=True),
            SimpleNamespace(stage_type="diffusion", is_comprehension=False),
        ],
        default_sampling_params_list=[
            SamplingParams(temperature=0.0),
            OmniDiffusionSamplingParams(),
        ],
    )
    images = [Image.new("RGB", (32, 32), color="red")]

    # With height+width and bot_task=think, ar_image_size="1024x768" ->
    # need_ratio=False -> stop_token_ids=[end_of_think, end_of_recaption]
    _, sampling_params_list = OmniOpenAIServingChat._build_multistage_generation_inputs(
        serving_chat,
        engine=engine,
        prompt="draw a cat",
        extra_body={"bot_task": "think"},
        reference_images=images,
        gen_params=OmniDiffusionSamplingParams(height=768, width=1024),
        tokenizer=FakeTokenizer(),
    )

    # AR stage (index 0) must have stop_token_ids set.
    ar_params = sampling_params_list[0]
    assert ar_params.stop_token_ids is not None, (
        "AR stage must have stop_token_ids set when height+width and bot_task are provided"
    )
    assert len(ar_params.stop_token_ids) > 0, "stop_token_ids must be non-empty"

    # Diffusion stage (index 1) must NOT have stop_token_ids set.
    diff_params = sampling_params_list[1]
    assert getattr(diff_params, "stop_token_ids", None) is None, "Diffusion stage must not have stop_token_ids set"


def test_build_multistage_generation_inputs_no_stop_token_ids_without_size(serving_chat):
    """Without height+width, ar_image_size=None -> need_ratio=True ->
    stop_token_ids is set to the ratio range (AR predicts ratio).
    This still assigns stop_token_ids, but the set is the ratio range,
    not the terminator.

    Without bot_task at all, ar_stop_token_ids stays None and
    stop_token_ids is not set on any stage.
    """
    from vllm_omni.entrypoints.openai.serving_chat import OmniOpenAIServingChat

    engine = SimpleNamespace(
        stage_configs=[
            SimpleNamespace(stage_type="llm", is_comprehension=True),
            SimpleNamespace(stage_type="diffusion", is_comprehension=False),
        ],
        default_sampling_params_list=[
            SamplingParams(temperature=0.0),
            OmniDiffusionSamplingParams(),
        ],
    )
    images = [Image.new("RGB", (32, 32), color="red")]

    # No height/width, no bot_task -> ar_stop_token_ids=None ->
    # stop_token_ids not set on any stage.
    _, sampling_params_list = OmniOpenAIServingChat._build_multistage_generation_inputs(
        serving_chat,
        engine=engine,
        prompt="draw a cat",
        extra_body={},
        reference_images=images,
        gen_params=OmniDiffusionSamplingParams(),
    )

    # SamplingParams defaults stop_token_ids=[], not None.
    # The key contract: it was NOT set by resolve_stop_token_ids,
    # so it stays as the SamplingParams default (empty list).
    assert sampling_params_list[0].stop_token_ids == [], (
        "Without bot_task, AR stage stop_token_ids must be the default empty list"
    )


def test_build_multistage_generation_inputs_omitted_bot_task_matches_prompt_default(serving_chat):
    """Regression: an omitted bot_task must resolve identically for the AR
    prompt and for its stop_token_ids.

    ``build_prompt_tokens``/``build_prompt`` default an omitted bot_task
    per-task via the ``_DEFAULT_BOT_TASK`` sentinel (``"think"`` for the base
    ``it2i`` task, which isn't itself a key in ``_TASK_PRESETS``).
    ``resolve_stop_token_ids`` must normalize from that same omitted-or-not
    starting point. Passing the raw -- still ``None`` -- outer ``bot_task``
    variable instead of mirroring ``build_kwargs``'s own omitted-or-not
    ``"bot_task"`` entry made it normalize ``bot_task=None`` (plain mode), so
    it fell through to the full ``<img_ratio_*>`` range instead of the
    think/recaption terminator pair.

    An explicit (non-"auto") size is required to observe this: with
    ``need_ratio=True`` the ratio range is returned regardless of bot_task, so
    the two paths only visibly disagree once a concrete size selects the
    narrower stop set.
    """
    from vllm_omni.diffusion.models.hunyuan_image3.prompt_utils import (
        HUNYUAN_IMAGE3_SPECIAL_TOKEN_IDS,
    )
    from vllm_omni.entrypoints.openai.serving_chat import OmniOpenAIServingChat

    class FakeTokenizer:
        SPECIAL = {
            "<|startoftext|>": 1,
            "<img>": 2,
            "<recaption>": 4,
        }

        def convert_tokens_to_ids(self, tok: str) -> int:
            return self.SPECIAL.get(tok, 0)

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return list(range(100, 100 + len(text)))

    def _build(extra_body):
        engine = SimpleNamespace(
            stage_configs=[
                SimpleNamespace(stage_type="llm", is_comprehension=True),
                SimpleNamespace(stage_type="diffusion", is_comprehension=False),
            ],
            default_sampling_params_list=[
                SamplingParams(temperature=0.0),
                OmniDiffusionSamplingParams(),
            ],
        )
        _, sampling_params_list = OmniOpenAIServingChat._build_multistage_generation_inputs(
            serving_chat,
            engine=engine,
            prompt="draw a cat",
            extra_body=extra_body,
            reference_images=[Image.new("RGB", (32, 32), color="red")],
            gen_params=OmniDiffusionSamplingParams(height=768, width=1024),
            tokenizer=FakeTokenizer(),
        )
        return sampling_params_list[0].stop_token_ids

    # bot_task omitted entirely; use_system_prompt is what carries the request
    # into the AR-prompt path.
    omitted = _build({"use_system_prompt": "en_recaption"})
    # Same request with the default spelled out explicitly.
    explicit = _build({"bot_task": "think", "use_system_prompt": "en_recaption"})

    expected = [
        HUNYUAN_IMAGE3_SPECIAL_TOKEN_IDS["</think>"],
        HUNYUAN_IMAGE3_SPECIAL_TOKEN_IDS["</recaption>"],
    ]
    assert omitted == expected, (
        f"omitted bot_task with an explicit size must resolve stop_token_ids for the "
        f"default 'think' bot_task ({expected}); got {omitted}. A long list here is the "
        f"full <img_ratio_*> range, meaning resolve_stop_token_ids normalized bot_task=None "
        f"(plain mode) instead of agreeing with build_prompt_tokens's default."
    )
    assert omitted == explicit, (
        "omitting bot_task must resolve the same stop_token_ids as passing the default "
        f"explicitly; omitted={omitted} explicit={explicit}"
    )
