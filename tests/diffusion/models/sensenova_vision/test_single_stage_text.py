# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU coverage for SenseNova topology, text routing, and offline caption output."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch
from PIL import Image
from vllm import ir
from vllm.outputs import CompletionOutput, RequestOutput

from vllm_omni.config.pipeline_registry import OMNI_PIPELINES, resolve_pipeline_config
from vllm_omni.config.stage_config import StageExecutionType
from vllm_omni.diffusion import output_formatter
from vllm_omni.diffusion.data import DiffusionOutput
from vllm_omni.diffusion.models.bagel.bagel_transformer import BagelRotaryEmbedding, NaiveCache
from vllm_omni.diffusion.models.bagel.pipeline_bagel import BagelPipeline
from vllm_omni.diffusion.models.sensenova_vision import single_stage as snv_single_stage
from vllm_omni.diffusion.models.sensenova_vision.pipeline_sensenova_vision import (
    SenseNovaVisionPipeline,
    build_sensenova_vision_diffusion_output,
)
from vllm_omni.diffusion.output_formatter import (
    format_diffusion_outputs,
    normalize_diffusion_postprocess_output,
)
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.model_executor.models.sensenova_vision.pipeline import (
    SENSENOVA_VISION_PIPELINE,
    SENSENOVA_VISION_SINGLE_STAGE_PIPELINE,
    SENSENOVA_VISION_THINK_PIPELINE,
)
from vllm_omni.model_executor.models.sensenova_vision.prompt_utils import (
    bridge_think_text_to_image,
)

_CAPTION = "a red car parked in front of a brick wall"

pytestmark = [pytest.mark.diffusion, pytest.mark.core_model, pytest.mark.cpu]


def _pipeline() -> SenseNovaVisionPipeline:
    pipeline = object.__new__(SenseNovaVisionPipeline)
    torch.nn.Module.__init__(pipeline)
    return pipeline


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_sensenova_rotary_precision_under_autocast(dtype):
    config = SimpleNamespace(hidden_size=3584, num_attention_heads=28, rope_theta=1_000_000.0)
    model = SimpleNamespace(config=config, rotary_emb=BagelRotaryEmbedding(config))
    pipeline = _pipeline()
    pipeline.bagel = SimpleNamespace(
        language_model=SimpleNamespace(model=model), config=SimpleNamespace(), latent_pos_embed=SimpleNamespace()
    )
    positions = torch.tensor([[0, 182, 255, 256, 257, 274, 281, 8191]])
    x = torch.zeros(1, dtype=dtype)
    expected = model.rotary_emb(x, positions)

    pipeline._apply_sensenova_vision_defaults()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = model.rotary_emb(x, positions)
        assert torch.is_autocast_enabled("cpu")

    for result, reference in zip(actual, expected, strict=True):
        assert result.dtype == dtype
        assert not torch.equal(result[:, 3], result[:, 4])
        torch.testing.assert_close(result, reference, atol=0, rtol=0)


@pytest.mark.parametrize("source", ["mode", "sensenova_vision_mode", "extras"])
@pytest.mark.parametrize(
    ("mode", "key", "expected"),
    [
        ("edit", "cfg_img_scale", 2.0),
        ("caption_generate", "think", True),
        ("dense_perception", "cfg_renorm_type", "text_channel"),
        ("recon3d", "cfg_text_scale", 1.0),
    ],
)
def test_request_mode(source, mode, key, expected):
    from vllm_omni.entrypoints.openai.diffusion_request_utils import normalize_diffusion_request_args

    prompt = {} if source == "extras" else {source: mode}
    extras, _ = normalize_diffusion_request_args(
        root={"extra_args": {"sensenova_vision_mode": mode} if not prompt else {}}
    )
    params = OmniDiffusionSamplingParams(extra_args={**extras, "timestep_shift": 7}, num_inference_steps=9)
    req = SimpleNamespace(prompts=[prompt], requests=[SimpleNamespace(sampling_params=params)], sampling_params=params)
    bridge_think_text_to_image(
        [SimpleNamespace(outputs=[SimpleNamespace(text=_CAPTION)])], prompt, sampling_params=params
    )
    _pipeline()._apply_mode_defaults(req)
    assert params.extra_args[key] == expected
    assert params.extra_args["timestep_shift"] == 7 and params.num_inference_steps == 9
    assert params.extra_args.get("text_output") == (_CAPTION if mode == "caption_generate" else None)
    assert _pipeline()._is_recon3d(req) == (mode == "recon3d")


def test_online_client_sampling_overrides():
    from vllm_omni.entrypoints.openai.diffusion_request_utils import normalize_diffusion_request_args
    from vllm_omni.entrypoints.openai.serving_chat import OmniOpenAIServingChat
    from vllm_omni.model_extras.registry import get_extra_body_params
    from vllm_omni.model_extras.sensenova_vision import build_chat_request

    urls = ["https://example.org/image.jpg"]
    knobs = dict(cfg_text_scale=0.0, cfg_img_scale=3.0, timestep_shift=8, max_think_tokens=30)
    payload = build_chat_request("mixed", "caption", urls, seed=0, steps=5, **knobs)
    assert payload["max_tokens"] == 30
    extras, common = normalize_diffusion_request_args(
        root=payload,
        serving_root_fields=OmniOpenAIServingChat._diffusion_serving_root_fields,
        registered_extra_fields=get_extra_body_params("SenseNovaVisionPipeline"),
    )
    assert extras == {"sensenova_vision_mode": "caption_generate", **knobs}
    assert common["seed"] == 0 and common["num_inference_steps"] == 5

    for modality in ("text2img", "img2img", "img2dense"):
        payload = build_chat_request(modality, "image", [] if modality == "text2img" else urls)
        assert payload["max_tokens"] == 1
    payload = build_chat_request("img2img", "image", urls, max_completion_tokens=64)
    assert "max_completion_tokens" not in payload
    assert payload["max_tokens"] == 1
    assert build_chat_request("img2text", "describe", urls, max_think_tokens=64)["max_tokens"] == 64
    assert "max_tokens" not in build_chat_request("mixed", "caption", urls)


def test_mode_defaults_are_request_local():
    from vllm_omni.model_executor.models.sensenova_vision.tasks import THINK_TEXT_MODES, SenseNovaVisionGenParams

    assert THINK_TEXT_MODES == {"caption_generate", "think_generate", "think_edit", "think_understanding"}
    assert SenseNovaVisionGenParams.from_base_params("unknown") == SenseNovaVisionGenParams()
    for mode, limit in [("dense_OCR", 20000), ("caption_generate", 8192), ("think_edit", 1000)]:
        for overrides in ({"cfg_text_scale": 0.0, "max_think_tokens": 37}, {}):
            params = OmniDiffusionSamplingParams(extra_args=overrides.copy())
            req = SimpleNamespace(prompts=[{"mode": mode}], requests=[SimpleNamespace(sampling_params=params)])
            _pipeline()._apply_mode_defaults(req)
            assert params.extra_args["cfg_text_scale"] == overrides.get("cfg_text_scale", 4.0)
            assert params.extra_args["max_think_tokens"] == overrides.get("max_think_tokens", limit)


def test_request_mode_conflict():
    params = OmniDiffusionSamplingParams(extra_args={"sensenova_vision_mode": "edit"})
    req = SimpleNamespace(prompts=[{"mode": "recon3d"}], requests=[SimpleNamespace(sampling_params=params)])
    with pytest.raises(ValueError, match="Conflicting"):
        _pipeline()._apply_mode_defaults(req)


@pytest.mark.parametrize("source", ["relative", "absolute", "remote"])
@pytest.mark.parametrize("preprocessor", [False, True])
def test_checkpoint_root(tmp_path, monkeypatch, mocker, source, preprocessor):
    from dataclasses import dataclass

    from vllm_omni.diffusion.models.sensenova_vision import pipeline_sensenova_vision as module

    @dataclass
    class Config:
        model: str
        revision: str = "pinned"

    monkeypatch.chdir(tmp_path)
    root = tmp_path / "snapshot"
    root.mkdir()
    (root / "config.json").write_text("{}")
    if preprocessor:
        (root / "preprocessor_config.json").write_text("{}")
    before = list(root.iterdir())
    model = {"relative": root.name, "absolute": str(root), "remote": "org/model"}[source]
    config = Config(model)
    download = mocker.patch.object(module, "download_weights_from_hf_specific", return_value=str(root))
    tokenizer = mocker.patch.object(module.VLLMSenseNovaVisionTokenizer, "from_pretrained")
    base = mocker.patch.object(BagelPipeline, "__init__", return_value=None)
    mocker.patch.object(SenseNovaVisionPipeline, "_apply_sensenova_vision_defaults")
    SenseNovaVisionPipeline(od_config=config)
    tokenizer.assert_called_once_with(str(root), local_files_only=True, trust_remote_code=True)
    assert base.call_args.kwargs["od_config"] == Config(str(root))
    assert base.call_args.kwargs["tokenizer"] is tokenizer.return_value
    assert config.model == model and list(root.iterdir()) == before
    if source == "remote":
        download.assert_called_once_with(model, cache_dir=None, allow_patterns=["*"], revision="pinned")
    else:
        download.assert_not_called()


def test_streaming_keeps_sensenova_request_execution():
    from vllm_omni.diffusion.diffusion_engine import DiffusionEngine, DiffusionExecutionMode
    from vllm_omni.diffusion.models.interface import supports_step_execution

    assert supports_step_execution(BagelPipeline)
    assert not supports_step_execution(SenseNovaVisionPipeline)
    assert not supports_step_execution(_pipeline())
    config = SimpleNamespace(model_class_name="SenseNovaVisionPipeline", streaming_output=True, step_execution=False)
    engine = object.__new__(DiffusionEngine)
    assert engine._resolve_execution_mode(config) == DiffusionExecutionMode.REQUEST_BATCH
    assert not config.step_execution


def test_explicit_step_execution_rejected_before_loading():
    with pytest.raises(ValueError, match="step_execution=False"):
        SenseNovaVisionPipeline(od_config=SimpleNamespace(step_execution=True))


def _contexts() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], tuple[int, int]]:
    cache = SimpleNamespace(seq_lens=[8])
    context = {"kv_lens": [8], "ropes": [8], "past_key_values": cache}
    return context, dict(context), dict(context), (16, 16)


@pytest.mark.parametrize("seq_len", [0, 8])
@pytest.mark.parametrize("with_lengths", [False, True])
def test_single_stage_context_clone_isolates_branch_owned_state(seq_len: int, with_lengths: bool) -> None:
    cache = NaiveCache(2)
    if seq_len:
        for layer in range(cache.num_layers):
            cache.key_cache[layer] = torch.zeros(seq_len, 1, 2)
            cache.value_cache[layer] = torch.ones(seq_len, 1, 2)
    cache.key_values_lens = [seq_len] if with_lengths else None
    context: snv_single_stage.SingleStageGenerationContext = {
        "kv_lens": [seq_len],
        "ropes": [12],
        "past_key_values": cache,
    }
    clone = snv_single_stage._clone_single_stage_context(context)
    sibling = snv_single_stage._clone_single_stage_context(context)
    cloned_cache = clone["past_key_values"]

    assert isinstance(cloned_cache, NaiveCache)
    assert cloned_cache is not cache
    assert cloned_cache is not sibling["past_key_values"]
    assert cloned_cache.num_layers == cache.num_layers
    assert cloned_cache.seq_lens == seq_len
    assert cloned_cache.key_cache is not cache.key_cache
    assert cloned_cache.value_cache is not cache.value_cache
    assert cloned_cache.key_values_lens == cache.key_values_lens
    if with_lengths:
        assert cloned_cache.key_values_lens is not None
        assert cloned_cache.key_values_lens is not cache.key_values_lens
        cloned_cache.key_values_lens.append(4)
        assert cache.key_values_lens == [seq_len]
        assert sibling["past_key_values"].key_values_lens == [seq_len]
    for layer in range(cache.num_layers):
        # Existing tensors are shared; updates replace entries, not tensor data.
        assert cloned_cache.key_cache[layer] is cache.key_cache[layer]
        assert cloned_cache.value_cache[layer] is cache.value_cache[layer]
        cloned_cache.key_cache[layer] = torch.zeros(seq_len + 1, 1, 2)
        cloned_cache.value_cache[layer] = torch.ones(seq_len + 1, 1, 2)
        assert cloned_cache.key_cache[layer] is not cache.key_cache[layer]
        assert cloned_cache.value_cache[layer] is not cache.value_cache[layer]
        assert sibling["past_key_values"].key_cache[layer] is cache.key_cache[layer]
        assert sibling["past_key_values"].value_cache[layer] is cache.value_cache[layer]

    clone["kv_lens"].append(4)
    clone["ropes"][0] = 99
    assert context["kv_lens"] == [seq_len]
    assert context["ropes"] == [12]
    assert sibling["kv_lens"] == [seq_len]
    assert sibling["ropes"] == [12]
    assert cache.seq_lens == seq_len
    assert cloned_cache.seq_lens == seq_len + 1


def test_single_stage_img2text_decodes_from_sensenova_local_context(monkeypatch: pytest.MonkeyPatch, mocker) -> None:
    """Text output does not fall back to BAGEL's generic image prefill."""
    pipeline = _pipeline()
    contexts = _contexts()
    rms_norm = ir.ops.rms_norm
    previous = rms_norm.get_priority()
    priority = mocker.spy(rms_norm, "set_priority")

    def prepare(prompt, sampling):
        assert rms_norm.get_priority() == ["native"]
        return contexts

    def decode(context, sampling):
        assert context is contexts[0]
        assert rms_norm.get_priority() == ["native"]
        return "a giraffe beside a fence"

    monkeypatch.setattr(pipeline, "_prepare_single_stage_contexts", prepare)
    monkeypatch.setattr(pipeline, "_decode_single_stage_text", decode)

    output = pipeline._forward_single(
        {"prompt": "describe", "modalities": ["text"]},
        OmniDiffusionSamplingParams(extra_args={"max_think_tokens": 8192}),
    )

    priority.assert_called_once_with(["native"])
    assert rms_norm.get_priority() == previous
    assert output.output["payload"] == {"text": "a giraffe beside a fence"}


def test_single_stage_caption_generate_decodes_before_injected_kv_denoising(
    monkeypatch: pytest.MonkeyPatch,
    mocker,
) -> None:
    """Thinking image modes retain their locally decoded caption for merging."""
    pipeline = _pipeline()
    contexts = _contexts()
    captured: dict[str, Any] = {}
    priority = mocker.spy(ir.ops.rms_norm, "set_priority")
    monkeypatch.setattr(pipeline, "_prepare_single_stage_contexts", lambda prompt, sampling: contexts)
    monkeypatch.setattr(pipeline, "_decode_single_stage_text", lambda context, sampling: "interleaved caption")
    monkeypatch.setattr(
        pipeline,
        "_update_single_stage_text_context",
        lambda context, text: captured.setdefault("reencoded", (context, text)),
    )

    def fake_base_forward(self, prompt, sampling, *, prepare_only=False):
        captured["sampling"] = sampling
        return DiffusionOutput(output={"payload": {"image": "image"}})

    monkeypatch.setattr(BagelPipeline, "_forward_single", fake_base_forward)
    sampling = OmniDiffusionSamplingParams(extra_args={"think": True, "max_think_tokens": 8192})

    output = pipeline._forward_single(
        {"prompt": "caption", "modalities": ["img2img"]},
        sampling,
    )

    priority.assert_not_called()
    assert output.output["payload"] == {"image": "image"}
    assert captured["sampling"].past_key_values is contexts[0]["past_key_values"]
    assert captured["reencoded"] == (contexts[0], "interleaved caption")
    assert sampling.extra_args["text_output"] == "interleaved caption"


@pytest.mark.parametrize("text", ["user interface mockup", "assistant holding a book", "username", "user\nprofile"])
def test_literal_generation_prompt(text):
    from vllm_omni.model_executor.models.sensenova_vision.prompt_utils import build_prompt

    pipeline = _pipeline()
    for modality in ("text2img", "text2text"):
        assert pipeline._single_stage_terms(build_prompt(modality, text))[0] == [text]
    mixed = build_prompt("mixed", text, [Image.new("RGB", (16, 16))])
    assert pipeline._single_stage_terms(mixed)[0] == ["", text]


def test_single_stage_prefill_normalizes_transport_markers_and_uses_vit_only_for_understanding() -> None:
    """Understanding converts the two-stage prompt into upstream raw terms."""
    calls: dict[str, Any] = {"vae": 0, "vit": 0, "texts": []}
    pipeline = _pipeline()
    pipeline.tokenizer = SimpleNamespace()
    pipeline.device = torch.device("cpu")
    pipeline.od_config = SimpleNamespace(dtype=torch.bfloat16)
    pipeline.new_token_ids = {}
    pipeline.bagel = SimpleNamespace(
        config=SimpleNamespace(llm_config=SimpleNamespace(num_hidden_layers=1)),
        max_latent_size=64,
        latent_downsample=8,
        prepare_prompts=lambda curr_kvlens, curr_rope, prompts, tokenizer, new_token_ids: (
            calls["texts"].append(prompts[0]) or {"text": torch.tensor([1])},
            [curr_kvlens[0] + 3],
            [curr_rope[0] + 3],
        ),
        prepare_vit_images=lambda curr_kvlens, curr_rope, images, transforms, new_token_ids: (
            (calls.update({"vit": calls["vit"] + 1}) or {"vit": torch.tensor([1])}),
            [curr_kvlens[0] + 3],
            [curr_rope[0] + 1],
        ),
        forward_cache_update_vit=lambda cache, **kwargs: cache,
        forward_cache_update_text=lambda cache, **kwargs: cache,
        prepare_vae_images=lambda *args, **kwargs: calls.update({"vae": calls["vae"] + 1}),
    )
    pipeline._resize_context_image = lambda image, **kwargs: image
    pipeline._context_vit_transform = lambda image, **kwargs: torch.zeros(3, 14, 14)
    prompt = "<|im_start|>user\n<|image_pad|>\nfind birds<|im_end|>\n<|im_start|>assistant\n"
    pipeline._prepare_single_stage_contexts(
        {"prompt": prompt, "multi_modal_data": {"image": Image.new("RGB", (16, 16))}},
        OmniDiffusionSamplingParams(),
    )

    # Positive and image-CFG contexts both receive only the raw user term;
    # Bagel.prepare_prompts owns its BOS/EOS wrapper.
    assert calls["texts"] == ["find birds", "find birds"]
    assert calls["vae"] == 0
    assert calls["vit"] == 1


@pytest.mark.parametrize(
    "name, config",
    [
        ("sensenova_vision", SENSENOVA_VISION_PIPELINE),
        ("sensenova_vision_think", SENSENOVA_VISION_THINK_PIPELINE),
        ("sensenova_vision_single_stage", SENSENOVA_VISION_SINGLE_STAGE_PIPELINE),
    ],
)
def test_pipeline_topology(name, config):
    assert OMNI_PIPELINES[name] is config
    assert resolve_pipeline_config(name) is config
    assert config.default_deploy_config_name == name + ".yaml"
    stage0 = config.get_stage(0)
    assert stage0 is not None
    if config is SENSENOVA_VISION_SINGLE_STAGE_PIPELINE:
        assert stage0.execution_type == StageExecutionType.DIFFUSION
        assert stage0.input_sources == ()
        assert config.get_stage(1) is None
        return
    kv = stage0.omni_kv_config or {}
    assert kv["need_send_cache"] is True
    assert stage0.prompt_expand_func.endswith(".expand_sensenova_cfg_prompts_think")
    assert "kv_transfer_criteria" not in kv
    stage1 = config.get_stage(1)
    assert stage1.execution_type == StageExecutionType.DIFFUSION
    assert stage1.input_sources == (0,)
    assert stage1.omni_kv_config["need_recv_cache"] is True
    assert stage1.custom_process_input_func.endswith(".bridge_think_text_to_image")


def _source_outputs(text: str) -> list[SimpleNamespace]:
    completion = CompletionOutput(
        index=0,
        text=text,
        token_ids=[1, 2, 3],
        cumulative_logprob=None,
        logprobs=None,
        finish_reason="length",
        stop_reason=None,
    )
    return [
        RequestOutput(
            request_id="req-ar",
            prompt="prompt",
            prompt_token_ids=[101],
            prompt_logprobs=None,
            outputs=[completion],
            finished=True,
            metrics=None,
            lora_request=None,
        )
    ]


@pytest.mark.parametrize(
    "mode, thinking",
    [
        ("caption_generate", True),
        ("think_generate", True),
        ("dense_perception", False),
        ("recon3d", False),
    ],
)
def test_bridge_and_merge_caption_output(mode, thinking):
    params = OmniDiffusionSamplingParams(extra_args={"think": thinking})
    prompt = {"mode": mode}
    assert bridge_think_text_to_image(_source_outputs("caption"), prompt=prompt, sampling_params=params) is prompt
    assert params.extra_args.get("text_output") == ("caption" if thinking else None)
    # Exercise the DiT gate even when a non-thinking request contains stray AR text.
    params.extra_args["text_output"] = "caption"
    output = DiffusionOutput(output={"payload": {"image": Image.new("RGB", (8, 8))}, "metadata": {}})
    merged = _pipeline()._merge_mixed_task_text(SimpleNamespace(sampling_params=params), output)
    if thinking:
        assert merged.output["payload"]["text"] == "caption"
        assert merged.output["metadata"]["text"]["text_output"] == "caption"
    else:
        assert merged is output
        assert "text" not in output.output["payload"]


@pytest.mark.parametrize(
    "prompt, params, outputs",
    [
        ("bare string", OmniDiffusionSamplingParams(), _source_outputs("text")),
        ({"mode": "caption_generate"}, None, _source_outputs("text")),
        ({"mode": "caption_generate"}, OmniDiffusionSamplingParams(), []),
    ],
)
def test_bridge_without_caption_is_passthrough(prompt, params, outputs):
    assert bridge_think_text_to_image(outputs, prompt=prompt, sampling_params=params) is prompt
    if params is not None:
        assert "text_output" not in params.extra_args


def test_merge_prefers_metadata_caption():
    image = _image()
    output = DiffusionOutput(output={"payload": {"image": image}, "metadata": {"text": {"think_text": "caption"}}})
    params = OmniDiffusionSamplingParams(extra_args={"think": True, "text_output": "fallback"})
    merged = _pipeline()._merge_mixed_task_text(SimpleNamespace(sampling_params=params), output)
    assert merged.output["payload"] == {"image": image, "text": "caption"}
    assert merged.output["metadata"]["text"] == {"think_text": "caption", "text_output": "caption"}


def _image() -> Image.Image:
    return Image.new("RGB", (8, 8), color=(200, 40, 40))


def _request() -> OmniDiffusionRequest:
    return OmniDiffusionRequest(
        prompt="generate an image",
        request_id="req-mixed",
        sampling_params=OmniDiffusionSamplingParams(
            num_inference_steps=1,
            num_outputs_per_prompt=1,
            resolution=512,
        ),
    )


def _config() -> SimpleNamespace:
    return SimpleNamespace(model_class_name="SenseNovaVisionPipeline")


@pytest.mark.parametrize(
    ("mode", "finish", "tokens", "cached", "append"),
    [
        ("caption_generate", "stop", [1, 2, 3], 16, True),
        ("caption_generate", "stop", [1, 2, 3], 17, False),  # EOS already cached
        ("caption_generate", "stop", [1, 2, 3], 15, False),  # missing more than EOS
        ("caption_generate", "length", [1, 2, 3], 16, False),
        ("caption_generate", "stop", [1, 2, 4], 16, False),
        ("caption_generate", "stop", [3], 14, False),
        ("dense_perception", "stop", [1, 2, 3], 16, False),
    ],
)
def test_transferred_caption_eos(monkeypatch, mode, finish, tokens, cached, append):
    pipeline = _pipeline()
    pipeline.device = torch.device("cpu")
    pipeline.od_config = SimpleNamespace(dtype=torch.bfloat16)
    pipeline.new_token_ids = {"eos_token_id": 3}
    request = _request()
    params = request.sampling_params
    prefix = torch.zeros(cached, 1, 2)
    params.past_key_values = SimpleNamespace(key_cache=[prefix], value_cache=[prefix])
    params.kv_metadata = {"prefill_position_count": 14, "ropes": [7], "seq_len": cached}
    params.cfg_text_kv_metadata = {"ropes": [2]}
    prompt = {"mode": mode}
    outputs = _source_outputs("caption")
    outputs[0].outputs[0].finish_reason = finish
    outputs[0].outputs[0].token_ids = tokens
    bridge_think_text_to_image(outputs, prompt=prompt, sampling_params=params)
    batch = SimpleNamespace(prompts=[prompt], requests=[request], sampling_params=params)

    def update(cache, packed_text_ids, packed_text_position_ids, text_token_lens):
        assert append and cache.seq_lens == cached
        assert packed_text_ids.tolist() == [3]
        assert packed_text_position_ids.tolist() == [7]
        assert text_token_lens.tolist() == [1]
        cache.key_cache[0] = cache.value_cache[0] = torch.zeros(cached + 1, 1, 2)
        return cache

    pipeline.bagel = SimpleNamespace(forward_cache_update_text=update)
    monkeypatch.setattr(
        BagelPipeline, "forward", lambda self, req: build_sensenova_vision_diffusion_output(image=_image())
    )
    pipeline.forward(batch)
    pipeline._complete_caption_cache(params)  # Reusing a completed cache must not append twice.
    assert params.past_key_values.key_cache[0].shape[0] == cached + int(append)
    assert params.kv_metadata == {
        "prefill_position_count": 14,
        "ropes": [7 + int(append)],
        "seq_len": cached + int(append),
    }
    assert params.cfg_text_kv_metadata == {"ropes": [2]}


def test_long_caption_survives_ar_bridge_and_offline_formatting(monkeypatch):
    from vllm_omni.model_extras.sensenova_vision import extract_text

    monkeypatch.setattr(output_formatter, "supports_audio_output", lambda _: False)
    caption = " ".join(f"object {i} <{i}>" for i in range(600)) + " final object."
    request = _request()
    params = request.sampling_params
    prompt = {"mode": "caption_generate"}
    bridge_think_text_to_image(_source_outputs(caption), prompt=prompt, sampling_params=params)
    pipeline = _pipeline()
    batch = SimpleNamespace(prompts=[prompt], requests=[request], sampling_params=params)
    pipeline._apply_mode_defaults(batch)
    assert params.extra_args["max_think_tokens"] == 8192
    output = pipeline._merge_mixed_task_text(batch, build_sensenova_vision_diffusion_output(image=_image()))
    [result] = format_diffusion_outputs(
        request=request,
        od_config=_config(),
        diffusion_output=output,
        output_data=output.output,
        postprocess_output=normalize_diffusion_postprocess_output(output.output),
    )
    assert extract_text(result) == caption


def test_mixed_payload_formats_to_image_with_caption_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A mixed payload formats as an image with offline caption metadata.

    The shared formatter does not promote secondary text to a top-level
    multimodal output. Offline consumers recover it from ``metadata.text``.
    """
    monkeypatch.setattr(output_formatter, "supports_audio_output", lambda _: False)
    image = _image()
    diffusion_output = build_sensenova_vision_diffusion_output(
        text=_CAPTION,
        image=image,
        think_text="thinking before caption",
    )
    postprocess_output = normalize_diffusion_postprocess_output(diffusion_output.output)

    assert postprocess_output.primary_key == "image"
    assert postprocess_output.outputs == {"text": _CAPTION, "image": image}

    [result] = format_diffusion_outputs(
        request=_request(),
        od_config=_config(),
        diffusion_output=diffusion_output,
        output_data=diffusion_output.output,
        postprocess_output=postprocess_output,
    )

    assert result.images == [image]
    assert result.final_output_type == "image"
    assert "text" not in result.multimodal_output
    assert result.multimodal_output["metadata"]["text"] == {
        "text_output": _CAPTION,
        "think_text": "thinking before caption",
    }
    # The multimodal output must not gain any SenseNovaVision-specific modality keys.
    assert not ({"depth", "normal", "segmentation", "camera_pose", "point_map"} & set(result.multimodal_output))


def test_merge_is_additive_when_text_already_present() -> None:
    """Outputs that already carry a text payload are returned unchanged."""
    pipeline = _pipeline()
    existing = DiffusionOutput(
        output={
            "payload": {"text": "keep me", "image": _image()},
            "metadata": {"text": {"text_output": "keep me"}},
        }
    )
    req = DiffusionRequestBatch(requests=[_request()])

    merged = pipeline._merge_mixed_task_text(req, existing)

    assert merged is existing
    assert merged.output["payload"]["text"] == "keep me"


def _merged_output(think_text: str | None = None) -> DiffusionOutput:
    payload: dict[str, object] = {"image": _image()}
    metadata: dict[str, object] = {}
    if think_text is not None:
        metadata["text"] = {"think_text": think_text}
    return DiffusionOutput(output={"payload": payload, "metadata": metadata}, stage_durations={"execute": 0.5})


def test_merge_leaves_payload_unchanged_without_text() -> None:
    """No caption available anywhere -> the image-only payload is unchanged."""
    output = _merged_output()
    req = DiffusionRequestBatch(requests=[_request()])

    merged = _pipeline()._merge_mixed_task_text(req, output)

    assert merged is output
    assert "text" not in merged.output["payload"]
    assert merged.output["metadata"] == {}


def test_caption_bridge_isolates_shared_defaults():
    shared = {"cfg_text_scale": 3.5}
    first, second = (OmniDiffusionSamplingParams(extra_args=shared) for _ in range(2))
    prompt = {"mode": "caption_generate"}
    outputs = _source_outputs("first")
    outputs[0].outputs[0].finish_reason = "stop"
    bridge_think_text_to_image(outputs, prompt=prompt, sampling_params=first)
    bridge_think_text_to_image(_source_outputs("second"), prompt=prompt, sampling_params=second)
    assert shared == {"cfg_text_scale": 3.5}
    assert first.extra_args["text_output"] == "first"
    assert first.extra_args["sensenova_ar_stop"]["output_length"] == 3
    assert second.extra_args == {"cfg_text_scale": 3.5, "text_output": "second"}


@pytest.mark.parametrize("modality", ["think-text2img", "think-img2img", "think-text2text"])
def test_single_stage_think_context_order(modality):
    from vllm_omni.model_executor.models.sensenova_vision.prompt_utils import (
        GEN_THINK_SYSTEM_PROMPT,
        VLM_THINK_SYSTEM_PROMPT,
        build_prompt,
    )

    pipeline = _pipeline()
    pipeline.bagel = SimpleNamespace(
        config=SimpleNamespace(llm_config=SimpleNamespace(num_hidden_layers=1)),
        max_latent_size=64,
        latent_downsample=16,
    )

    def text(context, value):
        if value:
            context["kv_lens"].append(value)

    def image(context, view, **kwargs):
        context["kv_lens"].append("image")
        return (512, 512)

    pipeline._update_single_stage_text_context = text
    pipeline._prefill_single_stage_image = image
    edit = modality == "think-img2img"
    prompt = build_prompt(modality, "question", [Image.new("RGB", (64, 64))] if edit else [])
    gen, cfg_text, cfg_img, _ = pipeline._prepare_single_stage_contexts(prompt, OmniDiffusionSamplingParams())
    system = VLM_THINK_SYSTEM_PROMPT if modality == "think-text2text" else GEN_THINK_SYSTEM_PROMPT
    prefix = [0, system, "image"] if edit else [0, system]
    assert gen["kv_lens"] == [*prefix, "question"]
    assert cfg_text["kv_lens"] == prefix
    assert cfg_img["kv_lens"] == [0, system, "question"]


def test_single_stage_source_vae_uses_request_seed_per_view():
    from vllm_omni.diffusion.models.bagel.autoencoder import DiagonalGaussian
    from vllm_omni.diffusion.models.bagel.pipeline_bagel import _VAE_SEED_MASK

    pipeline = _pipeline()
    pipeline.device = torch.device("cpu")
    pipeline.od_config = SimpleNamespace(dtype=torch.float32)
    pipeline.new_token_ids = {}
    pipeline.vae = DiagonalGaussian()
    moments = torch.zeros(1, 4, 8, 8)
    latents = []

    def prepare(curr_kvlens, curr_rope, **kwargs):
        return {}, curr_kvlens, curr_rope

    def encode(vae, cache, *, vae_seed=None):
        latents.append(vae(moments, seed=vae_seed))
        return cache

    pipeline.bagel = SimpleNamespace(
        config=SimpleNamespace(llm_config=SimpleNamespace(num_hidden_layers=1)),
        max_latent_size=64,
        latent_downsample=16,
        prepare_vae_images=prepare,
        forward_cache_update_vae=encode,
        prepare_vit_images=prepare,
        forward_cache_update_vit=lambda cache, **kwargs: cache,
    )
    pipeline._update_single_stage_text_context = lambda *args: None
    prompt = {"multi_modal_data": {"img2img": [Image.new("RGB", (256, 256))] * 2}}

    def prefill(seed):
        latents.clear()
        pipeline._prepare_single_stage_contexts(prompt, OmniDiffusionSamplingParams(seed=seed))
        return torch.stack(latents)

    with torch.random.fork_rng(devices=[]):
        state = torch.get_rng_state()
        first = prefill(0)
        assert torch.equal(state, torch.get_rng_state())
        assert torch.equal(first[0], pipeline.vae(moments, seed=_VAE_SEED_MASK))
        assert not torch.equal(first[0], first[1])
        assert not torch.equal(first, prefill(42))
        assert not torch.equal(prefill(None), prefill(None))
        assert torch.equal(first, prefill(0))


def test_single_stage_camera_uses_reference_resize_for_each_view():
    from vllm_omni.model_executor.models.sensenova_vision.prompt_utils import build_prompt

    pipeline = _pipeline()
    pipeline.device = torch.device("cpu")
    pipeline.od_config = SimpleNamespace(dtype=torch.bfloat16)
    pipeline.new_token_ids = {}
    sizes = []

    def prepare(curr_kvlens, curr_rope, images, transforms, new_token_ids):
        sizes.append((images[0].size, tuple(transforms(images[0]).shape)))
        return {}, curr_kvlens, curr_rope

    pipeline.bagel = SimpleNamespace(
        config=SimpleNamespace(llm_config=SimpleNamespace(num_hidden_layers=1)),
        max_latent_size=64,
        latent_downsample=16,
        prepare_vit_images=prepare,
        forward_cache_update_vit=lambda cache, **kwargs: cache,
    )
    pipeline._update_single_stage_text_context = lambda *args: None
    images = [Image.new("RGB", size) for size in ((640, 480), (480, 640))]
    prompt = build_prompt("multi-img2text", "pose", images)
    pipeline._prepare_single_stage_contexts(prompt, OmniDiffusionSamplingParams())
    assert sizes == [((688, 512), (3, 420, 560)), ((512, 688), (3, 560, 420))]
