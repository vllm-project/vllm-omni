# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Regression tests for the SenseNova-Vision end2end example formatters.

Guards the #2/#3 divergence bug class permanently: every formatter's prompt
must carry exactly the scaffold markers its ``multi_modal_data`` requires, so

* N ``<|image_pad|>`` markers  <-> N items under ``multi_modal_data["image"]``
  (understanding path, ViT-only),
* N ``<|fim_middle|>`` markers <-> N items under ``multi_modal_data["img2img"]``
  (generation-conditioning path, VAE+ViT),

and feeding each formatted prompt through the registered AR multimodal
processor leaves zero unmatched placeholders (vLLM raises ``RuntimeError`` on a
mm item with no placeholder at request time).

These CPU tests use a synthetic tokenizer and require no model download.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from PIL import Image
from vllm.multimodal.inputs import MultiModalKwargsItems
from vllm.multimodal.parse import ImageProcessorItems, MultiModalDataItems

from tests.helpers.sensenova_vision import make_sensenova_tokenizer
from vllm_omni.model_executor.models.bagel.bagel import Img2ImgProcessorItems
from vllm_omni.model_executor.models.sensenova_vision.prompt_utils import build_prompt
from vllm_omni.model_executor.stage_input_processors.bagel import (
    GEN_THINK_SYSTEM_PROMPT,
    VLM_THINK_SYSTEM_PROMPT,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_IM_START = "<|im_start|>"
_IM_END = "<|im_end|>"
_FIM_MIDDLE = "<|fim_middle|>"
_IMAGE_PAD = "<|image_pad|>"


@pytest.fixture(scope="module")
def tokenizer(tmp_path_factory):
    return make_sensenova_tokenizer(tmp_path_factory.mktemp("sensenova"))


@pytest.fixture(scope="module")
def hf_config():
    """Faithful stand-in for the merged SenseNovaVision BagelConfig."""
    return SimpleNamespace(
        vit_max_num_patch_per_side=70,
        latent_patch_size=2,
        max_latent_size=64,
        vae_config={"downsample": 8, "z_channels": 16},
        vit_config=SimpleNamespace(image_size=980, patch_size=14),
    )


class _StubCtx(SimpleNamespace):
    """Duck-typed ``InputProcessingContext``: only what the processing-info /
    processor paths under test actually touch."""

    def get_tokenizer(self):
        return self.tokenizer

    def get_hf_config(self):
        return self.hf_config


@pytest.fixture()
def info_ctx(tokenizer, hf_config):
    return _StubCtx(
        tokenizer=tokenizer,
        hf_config=hf_config,
        model_config=SimpleNamespace(
            model=tokenizer.name_or_path,
            get_multimodal_config=lambda: SimpleNamespace(enable_mm_embeds=False),
        ),
    )


def _make_processor(info):
    from vllm_omni.model_executor.models.sensenova_vision.sensenova_vision import OmniSenseNovaVisionMultiModalProcessor

    proc = object.__new__(OmniSenseNovaVisionMultiModalProcessor)
    proc.info = info
    proc.dummy_inputs = None
    proc.cache = None
    proc.data_parser = info.get_data_parser()
    return proc


def _assert_prompt_matches_mm_data(prompt: dict) -> tuple[int, int]:
    """Scaffold-vs-mm-data consistency checks shared by every formatter test.

    Returns ``(num_pads, num_fims)`` found in the prompt string.
    """
    text = prompt["prompt"]
    num_pads = text.count(_IMAGE_PAD)
    num_fims = text.count(_FIM_MIDDLE)
    mm_data = prompt.get("multi_modal_data") or {}
    modalities = prompt["modalities"]

    n_images = len(mm_data.get("image", [])) if isinstance(mm_data.get("image"), list) else int("image" in mm_data)
    n_img2img = (
        len(mm_data.get("img2img", [])) if isinstance(mm_data.get("img2img"), list) else int("img2img" in mm_data)
    )

    assert num_pads == n_images, f"{num_pads} <|image_pad|> markers must bind {n_images} image items"
    assert num_fims == n_img2img, f"{num_fims} <|fim_middle|> markers must bind {n_img2img} img2img items"

    if "image" in mm_data:
        assert modalities == ["text"], "the <|image_pad|> understanding path runs under modalities=['text']"
    if "img2img" in mm_data:
        assert modalities == ["img2img"], "the <|fim_middle|> conditioning path must declare modalities=['img2img']"
    if not mm_data:
        assert "image" not in modalities or modalities == ["image"], "generation scaffolds carry no mm data"
    return num_pads, num_fims


def _placeholders_bind_all_items(prompt: dict, tokenizer, info_ctx) -> None:
    """Feed the formatted prompt through the registered processor expansion.

    Asserts every mm item binds to exactly one placeholder range (no unmatched
    placeholders -> no RuntimeError at request time).
    """
    from vllm_omni.model_executor.models.sensenova_vision.sensenova_vision import (
        OmniSenseNovaVisionProcessingInfo,
    )

    text = prompt["prompt"]
    prompt_ids = tokenizer.encode(text)
    mm_data = prompt.get("multi_modal_data") or {}

    image_items = mm_data.get("image") or []
    img2img_items = mm_data.get("img2img") or []
    if not image_items and not img2img_items:
        # Text-only prompts have nothing to bind; just require the chat
        # markers survive tokenization as single special tokens.
        assert tokenizer.convert_tokens_to_ids(_IM_START) in prompt_ids
        return

    images = [image_items] if not isinstance(image_items, list) else list(image_items)
    img2imgs = [img2img_items] if not isinstance(img2img_items, list) else list(img2img_items)

    info = OmniSenseNovaVisionProcessingInfo(info_ctx)
    proc = _make_processor(info)
    parsed: dict[str, object] = {}
    if images:
        parsed["image"] = ImageProcessorItems(images)
    if img2imgs:
        parsed["img2img"] = Img2ImgProcessorItems(img2imgs)
    mm_items = MultiModalDataItems(parsed)

    updates = proc._get_prompt_updates(mm_items, prompt.get("mm_processor_kwargs", {}), MultiModalKwargsItems())
    mm_prompt_updates = proc._bind_and_group_updates(updates, mm_items.get_all_counts())
    new_ids, placeholders = proc._apply_prompt_updates(prompt_ids, mm_prompt_updates)

    expected = {"image": len(images), "img2img": len(img2imgs)}
    for modality, count in expected.items():
        phs = placeholders.get(modality, [])
        assert len(phs) == count, (
            f"{count} {modality} item(s) must bind to {count} placeholder ranges, got {len(phs)} (prompt={text!r})"
        )
        for i, ph in enumerate(phs):
            assert ph.item_idx == i
    # Expansion must produce non-empty placeholder ranges for each modality.
    for modality in ("image", "img2img"):
        if modality not in placeholders:
            continue
        covered: set[int] = set()
        for ph in placeholders[modality]:
            covered.update(range(ph.start_idx, ph.start_idx + len(ph.tokens)))
        assert covered, f"{modality}: placeholder ranges must be non-empty"


# ---------------------------------------------------------------------------
# Scaffold shape assertions per formatter (cheap, always run)
# ---------------------------------------------------------------------------


def test_text2text_scaffold():
    p = build_prompt("text2text", "What is the capital of France?")
    num_pads, num_fims = _assert_prompt_matches_mm_data(p)
    assert (num_pads, num_fims) == (0, 0)
    assert p["prompt"].startswith(f"{_IM_START}user\n")
    assert p["prompt"].endswith(f"{_IM_END}\n{_IM_START}assistant\n")


@pytest.mark.parametrize("question", ["describe", "<image> describe "])
def test_img2text_scaffold(question):
    img = Image.new("RGB", (32, 32))
    p = build_prompt("img2text", question, [img])
    assert p["prompt"] == f"{_IMAGE_PAD}{_IM_START}describe{_IM_END}{_IM_START}"
    num_pads, num_fims = _assert_prompt_matches_mm_data(p)
    assert (num_pads, num_fims) == (1, 0)


@pytest.mark.parametrize(
    "modality",
    ["dense_detection", "dense_OCR"],
)
def test_dense_understanding_scaffolds(modality):
    img = Image.new("RGB", (32, 32))
    p = build_prompt(modality, "detect things", [img])
    assert p["mode"] == modality
    num_pads, num_fims = _assert_prompt_matches_mm_data(p)
    assert (num_pads, num_fims) == (1, 0)


def test_official_text_drops_only_the_image_placeholder():
    """The builder must behave like upstream generate()'s split:
    drop <image>, keep every other byte of the template."""
    official_det = (
        "<image> Please detect all instances of <p>bird</p>, <p>boat</p>, "
        "<p>person</p>, <p>cell phone</p>, <p>backpack</p>, <p>handbag</p> in the "
        "image. Output the results as a structured text list with each detection "
        "including category and bounding box coordinates in <bbox> format."
    )
    # The detection scaffold carries the FULL official <p>/<bbox> template.
    img = Image.new("RGB", (32, 32))
    p = build_prompt("dense_detection", official_det, [img])
    question = official_det.removeprefix("<image> ")
    assert p["prompt"] == f"{_IMAGE_PAD}{_IM_START}{question}{_IM_END}{_IM_START}"


def test_official_seg_template_passes_through_verbatim():
    """Regression for the {p} insertion bug: seg/gcg_seg use '<p>{}</p>' bodies
    upstream; the port must pass the full sentence through, not a fragment."""
    official_seg = (
        "<image> Could you return the binary segmentation masks for the specified "
        "categories: <p>person furthest to the right</p>?"
    )
    img = Image.new("RGB", (32, 32))
    p = build_prompt("dense_detection", official_seg, [img])
    assert "<p>person furthest to the right</p>?" in p["prompt"]


def test_text2img_scaffold():
    p = build_prompt("text2img", "a corgi astronaut")
    num_pads, num_fims = _assert_prompt_matches_mm_data(p)
    assert (num_pads, num_fims) == (0, 0)
    # Generation scaffold has NO user/assistant turns.
    assert p["prompt"] == f"{_IM_START}a corgi astronaut{_IM_END}"


def test_img2img_scaffold():
    img = Image.new("RGB", (32, 32))
    p = build_prompt("img2img", "edit this", [img])
    num_pads, num_fims = _assert_prompt_matches_mm_data(p)
    assert (num_pads, num_fims) == (0, 1)
    assert p["prompt"].startswith(_FIM_MIDDLE)


def test_img2dense_scaffold():
    img = Image.new("RGB", (32, 32))
    p = build_prompt("img2dense", "depth map", [img])
    num_pads, num_fims = _assert_prompt_matches_mm_data(p)
    assert (num_pads, num_fims) == (0, 1)


def test_multi_img2text_one_pad_per_view():
    imgs = [Image.new("RGB", (32, 32)) for _ in range(3)]
    p = build_prompt("multi-img2text", "<image>" * 3 + "camera pose", imgs)
    assert p["prompt"] == _IMAGE_PAD * 3 + f"{_IM_START}camera pose{_IM_END}{_IM_START}"
    assert p["mm_processor_kwargs"] == {"camera_pose": True}
    num_pads, num_fims = _assert_prompt_matches_mm_data(p)
    assert (num_pads, num_fims) == (3, 0)


def test_recon3d_one_fim_per_view():
    imgs = [Image.new("RGB", (32, 32)) for _ in range(4)]
    p = build_prompt("recon3d", "reconstruct", imgs)
    num_pads, num_fims = _assert_prompt_matches_mm_data(p)
    assert (num_pads, num_fims) == (0, 4)
    # All fim markers precede the chat-wrapped prompt (upstream interleaves
    # [*images, prompt]).
    assert p["prompt"].startswith(_FIM_MIDDLE * 4)
    assert p["modalities"] == ["img2img"]


@pytest.mark.parametrize(
    "modality, mode, count, output, budget",
    [
        ("text2text", "understanding", 0, "text", 37),
        ("img2text", "understanding", 1, "text", 37),
        ("multi-img2text", "understanding", 2, "text", 37),
        ("dense_detection", "dense_detection", 1, "text", 37),
        ("dense_OCR", "dense_OCR", 1, "text", 37),
        ("text2img", "generate", 0, "image", 1),
        ("img2img", "edit", 1, "image", 1),
        ("img2dense", "dense_perception", 1, "image", 1),
        ("mixed", "caption_generate", 1, "image", 37),
    ],
)
def test_client_task_contract(mocker, tokenizer, modality, mode, count, output, budget):
    from examples.online_serving.sensenova_vision import openai_chat_client as client

    images = [object() for _ in range(count)]
    offline = build_prompt(modality, "test", images)
    post = mocker.patch.object(client.requests, "post")
    post.return_value.json.return_value = {"choices": []}
    client.generate("test", modality=modality, image_url=["https://example.org/image"] * count, max_think_tokens=37)
    payload = post.call_args.kwargs["json"]
    assert payload["extra_args"]["sensenova_vision_mode"] == offline["mode"] == mode
    assert payload["modalities"] == [output]
    assert payload["max_tokens"] == budget
    content = payload["messages"][0]["content"]
    assert len(content) == count + 1
    if modality in {"img2text", "dense_detection", "dense_OCR", "multi-img2text"}:
        from vllm.renderers.hf import safe_apply_chat_template

        message = {"role": "user", "content": "test" + ("\n" + _IMAGE_PAD) * count}
        rendered = safe_apply_chat_template(
            SimpleNamespace(),
            tokenizer,
            [message],
            chat_template="{{ messages[0].content }}",
            tokenize=False,
            **payload["chat_template_kwargs"],
        )
        assert rendered == offline["prompt"]
        assert payload.get("mm_processor_kwargs") == offline.get("mm_processor_kwargs")
        assert content[0]["text"] == "test"
        assert offline["prompt"] == "<|image_pad|>" * count + "<|im_start|>test<|im_end|><|im_start|>"
    elif output == "text":
        assert content[0]["text"] == "test"
        assert (
            offline["prompt"]
            == "<|im_start|>user\n" + "<|image_pad|>\n" * count + "test<|im_end|>\n<|im_start|>assistant\n"
        )
    elif modality == "mixed":
        assert content[0]["text"] == offline["prompt"] == "<|fim_middle|><|im_start|>test<|im_end|><|im_start|>"
    else:
        assert content[0]["text"] == "<|im_start|>test<|im_end|>"
        assert offline["prompt"] == _FIM_MIDDLE * count + content[0]["text"]


@pytest.mark.parametrize("modality, count", [("img2img", 0), ("mixed", 0), ("multi-img2text", 1), ("recon3d", 1)])
def test_missing_views(modality, count):
    with pytest.raises(ValueError, match=modality):
        build_prompt(modality, "test", [object()] * count)


@pytest.mark.parametrize("modality, count", [("mixed", 1), ("recon3d", 3)])
def test_think_companions(modality, count):
    from vllm_omni.model_executor.models.sensenova_vision.cfg_expand import expand_sensenova_cfg_prompts_think

    prompt = build_prompt(modality, "test", [Image.new("RGB", (32, 32)) for _ in range(count)])
    companions = expand_sensenova_cfg_prompts_think(prompt, None)
    assert {c.role for c in companions} == {"cfg_text", "cfg_img"}
    for companion in companions:
        assert companion.sampling_params_override == {"max_tokens": 1}
        expected = 0 if companion.role == "cfg_img" else count
        if not expected:
            assert "multi_modal_data" not in companion.prompt
            assert companion.prompt["prompt"] == f"{_IM_START}test{_IM_END}"
        assert companion.prompt["prompt"].count(_FIM_MIDDLE) == expected


@pytest.mark.parametrize(
    "modality,limit,expected",
    [
        ("text2img", 37, 1),
        ("img2img", 37, 1),
        ("img2dense", 37, 1),
        ("recon3d", 37, 1),
        ("mixed", 37, 37),
        ("think-text2img", 37, 37),
        ("img2text", 37, 37),
        ("dense_OCR", 37, 37),
        ("dense_OCR", None, 20000),
        ("img2text", None, 4096),
    ],
)
def test_offline_text_budget(modality, limit, expected, mocker, tmp_path):
    from types import SimpleNamespace

    from examples.offline_inference.sensenova_vision import end2end

    argv = ["example", "--modality", modality, "--output", str(tmp_path)]
    if limit is not None:
        argv.extend(["--max-text-tokens", str(limit)])
    mocker.patch("sys.argv", argv)
    mocker.patch.object(end2end, "_load_images", return_value=[Image.new("RGB", (32, 32))] * 2)
    engine = mocker.patch.object(end2end, "Omni")
    defaults = [SimpleNamespace(max_tokens=4096), SimpleNamespace(extra_args={})]
    engine.return_value.default_sampling_params_list = defaults
    engine.return_value.generate.return_value = []
    end2end.main()
    assert engine.call_args.kwargs["deploy_config"].endswith("/sensenova_vision.yaml")
    params = engine.return_value.generate.call_args.kwargs["sampling_params_list"]
    assert params[0].max_tokens == expected
    assert defaults[0].max_tokens == 4096


def test_mixed_prompt_carries_official_caption_text():
    """The mixed/caption_generate user segment must be the FULL official caption
    prompt (minus only <image>), matching upstream generate()'s enqueue."""
    official_caption = (
        "<image> Please briefly describe the contents of the image. Please respond "
        "with interleaved segmentation masks for the corresponding parts of the "
        "answer."
    )
    img = Image.new("RGB", (32, 32))
    p = build_prompt("mixed", official_caption, [img])
    tail = f"{_IM_START}Please briefly describe the contents of the image. Please respond with interleaved segmentation masks for the corresponding parts of the answer.{_IM_END}{_IM_START}"
    assert p["prompt"].endswith(tail)


def test_mixed_scaffold_conditions_via_img2img():
    """mixed = one bos/eos-wrapped segment + trailing bare bos opener.

    Upstream never emits chat role words; <|im_start|>/<|im_end|> ARE its
    bos/eos special tokens, wrapped exactly once per text segment, and caption
    decoding starts from a freshly fed <|im_start|> (prepare_start_tokens).
    So the scaffold must reproduce that layout -- NOT open an assistant turn
    (role words are OOD -> truncated captions) and NOT end at <|im_end|> with
    no opener (sampling after EOS -> degenerate loops).
    """
    img = Image.new("RGB", (32, 32))
    p = build_prompt("mixed", "caption it", [img])
    num_pads, num_fims = _assert_prompt_matches_mm_data(p)
    assert (num_pads, num_fims) == (0, 1)
    assert p["mode"] == "caption_generate"
    assert p["modalities"] == ["img2img"]
    assert p["prompt"].startswith(_FIM_MIDDLE)
    # Exactly ONE wrapped segment, then a trailing bare <|im_start|> opener.
    assert p["prompt"].endswith(f"{_IM_START}caption it{_IM_END}{_IM_START}")
    assert p["prompt"].count(_IM_START) == 2
    assert p["prompt"].count(_IM_END) == 1
    # No role words / newlines / <image> placeholder: upstream never emits them.
    for banned in ("user", "assistant", "\n", "<image>"):
        assert banned not in p["prompt"]


def test_think_text2text_wraps_with_vlm_system_prompt():
    p = build_prompt("think-text2text", "what is here?")
    num_pads, num_fims = _assert_prompt_matches_mm_data(p)
    assert (num_pads, num_fims) == (0, 0)
    assert p["mode"] == "think_understanding"
    assert VLM_THINK_SYSTEM_PROMPT in p["prompt"]
    assert GEN_THINK_SYSTEM_PROMPT not in p["prompt"]
    assert p["prompt"] == f"{_IM_START}{VLM_THINK_SYSTEM_PROMPT}{_IM_END}{_IM_START}what is here?{_IM_END}{_IM_START}"


def test_think_text2img_wraps_with_gen_system_prompt():
    p = build_prompt("think-text2img", "a corgi astronaut")
    num_pads, num_fims = _assert_prompt_matches_mm_data(p)
    assert (num_pads, num_fims) == (0, 0)
    assert p["mode"] == "think_generate"
    assert GEN_THINK_SYSTEM_PROMPT in p["prompt"]
    assert VLM_THINK_SYSTEM_PROMPT not in p["prompt"]
    assert (
        p["prompt"] == f"{_IM_START}{GEN_THINK_SYSTEM_PROMPT}{_IM_END}{_IM_START}a corgi astronaut{_IM_END}{_IM_START}"
    )


def test_think_img2img_keeps_conditioning_marker():
    img = Image.new("RGB", (32, 32))
    p = build_prompt("think-img2img", "make it cartoon", [img])
    num_pads, num_fims = _assert_prompt_matches_mm_data(p)
    assert (num_pads, num_fims) == (0, 1)
    assert p["mode"] == "think_edit"
    assert (
        p["prompt"]
        == f"{_IM_START}{GEN_THINK_SYSTEM_PROMPT}{_IM_END}{_FIM_MIDDLE}{_IM_START}make it cartoon{_IM_END}{_IM_START}"
    )


# ---------------------------------------------------------------------------
# Processor-binding regression (real tokenizer + real expansion rules)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("modality", ["img2text", "dense_detection"])
def test_processor_binds_single_image_understanding(tokenizer, info_ctx, modality):
    img = Image.new("RGB", (64, 64))
    p = build_prompt(modality, "describe this image", [img])
    _placeholders_bind_all_items(p, tokenizer, info_ctx)


def test_processor_binds_single_image_generation_conditioning(tokenizer, info_ctx):
    img = Image.new("RGB", (64, 64))
    p = build_prompt("img2img", "turn into a cartoon", [img])
    _placeholders_bind_all_items(p, tokenizer, info_ctx)


def test_processor_binds_multi_view_camera_pose(tokenizer, info_ctx):
    imgs = [Image.new("RGB", (64, 64)) for _ in range(3)]
    p = build_prompt("multi-img2text", "estimate camera pose", imgs)
    _placeholders_bind_all_items(p, tokenizer, info_ctx)


def test_processor_binds_mixed_caption_conditioning(tokenizer, info_ctx):
    img = Image.new("RGB", (64, 64))
    p = build_prompt("mixed", "briefly describe this image", [img])
    _placeholders_bind_all_items(p, tokenizer, info_ctx)


def test_processor_binds_multi_view_recon3d(tokenizer, info_ctx):
    imgs = [Image.new("RGB", (512, 512)) for _ in range(4)]
    p = build_prompt("recon3d", "reconstruct the scene", imgs)
    _placeholders_bind_all_items(p, tokenizer, info_ctx)


@pytest.mark.parametrize("modality", ["think-text2img", "think-img2img"])
def test_thinking_guidance_keeps_system_prompt(modality):
    from vllm_omni.model_executor.models.sensenova_vision.cfg_expand import expand_sensenova_cfg_prompts_think

    edit = modality == "think-img2img"
    p = build_prompt(modality, "draw", [object()] if edit else [])
    p["negative_prompt"] = "blur"
    companions = {c.role: c.prompt for c in expand_sensenova_cfg_prompts_think(p, None)}
    system = f"{_IM_START}{GEN_THINK_SYSTEM_PROMPT}{_IM_END}"
    marker = _FIM_MIDDLE if edit else ""
    assert companions["cfg_text"]["prompt"] == f"{system}{marker}{_IM_START}blur{_IM_END}"
    if edit:
        assert companions["cfg_img"]["prompt"] == f"{system}{_IM_START}draw{_IM_END}"
        assert "multi_modal_data" not in companions["cfg_img"]


def test_camera_and_ocr_client_defaults(mocker):
    from examples.offline_inference.sensenova_vision import end2end
    from examples.online_serving.sensenova_vision import openai_chat_client as client

    assert client.CAMERA_POSE_PROMPT == end2end.CAMERA_POSE_PROMPT
    assert client.OCR_PROMPT == end2end.OCR_PROMPT
    post = mocker.patch.object(client.requests, "post")
    post.return_value.json.return_value = {"choices": []}
    client.generate("read", modality="dense_OCR", image_url="https://example.org/image")
    assert post.call_args.kwargs["json"]["max_tokens"] == 20000


def test_plain_visual_template_is_opt_in(tokenizer):
    messages = [{"role": "user", "content": "<|image_pad|>read"}]
    template = "user: {{ messages[0].content }}"
    assert tokenizer.apply_chat_template(messages, chat_template=template, tokenize=False) == "user: <|image_pad|>read"
    with pytest.raises(ValueError, match="one user message"):
        tokenizer.apply_chat_template(messages * 2, sensenova_plain=True, tokenize=False)


@pytest.mark.parametrize(
    "modality, size_args, expected",
    [
        ("img2dense", [], {}),
        ("mixed", [], {}),
        ("img2img", [], {}),
        ("text2img", [], {"height": 1024, "width": 1024}),
        ("img2dense", ["--height", "512", "--width", "672"], {"height": 512, "width": 672}),
        ("mixed", ["--height", "688", "--width", "512"], {"height": 688, "width": 512}),
    ],
)
def test_online_cli_image_size(modality, size_args, expected, mocker, tmp_path):
    from examples.online_serving.sensenova_vision import openai_chat_client as client

    argv = ["example", "--modality", modality, "--output", str(tmp_path / "result.png"), *size_args]
    if modality != "text2img":
        argv.extend(["--image-url", "https://example.org/view.jpg"])
    mocker.patch("sys.argv", argv)
    post = mocker.patch.object(client.requests, "post")
    image = {"image_url": {"url": "data:image/png;base64,AA=="}}
    post.return_value.json.return_value = {"choices": [{"message": {"content": [image]}}]}
    client.main()
    payload = post.call_args.kwargs["json"]
    assert {k: payload[k] for k in ("height", "width") if k in payload} == expected
    assert payload["seed"] == 42
    assert payload["num_inference_steps"] == 50
