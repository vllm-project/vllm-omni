# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from types import SimpleNamespace

import pytest
import torch
import yaml
from vllm.multimodal.processing import ProcessorInputs

import vllm_omni
from vllm_omni.config.stage_config import load_deploy_config, merge_pipeline_deploy
from vllm_omni.diffusion.data import DiffusionOutput, DiffusionParallelConfig, OmniDiffusionConfig
from vllm_omni.diffusion.models.ming_flash_omni import condition_encoder
from vllm_omni.diffusion.models.ming_image.pipeline import (
    MingImageDiffusionPipeline,
    _validate_variant_config,
)
from vllm_omni.diffusion.models.z_image.pipeline_z_image import ZImagePipeline
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.worker import diffusion_model_runner as model_runner_module
from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.engine.async_omni_engine import AsyncOmniEngine
from vllm_omni.errors import OmniClientError
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.model_executor.models.ming_flash_omni.ming_flash_omni_thinker import (
    MingFlashOmniThinkerForConditionalGeneration,
    MingFlashOmniThinkerMultiModalProcessor,
)
from vllm_omni.model_executor.models.ming_image import checkpoint
from vllm_omni.model_executor.models.ming_image.model import (
    MingImageForConditionalGeneration,
    MingImageMultiModalProcessor,
    _MingImageDataParser,
)
from vllm_omni.model_executor.models.ming_image.pipeline import MING_IMAGE_PIPELINE
from vllm_omni.model_executor.stage_input_processors.ming_image import thinker2image
from vllm_omni.model_extras import (
    get_extra_body_params,
    should_init_extra_args_for_non_diffusion_stages,
)
from vllm_omni.platforms import current_omni_platform
from vllm_omni.transformers_utils.configs.ming_flash_omni import (
    BailingMM2Config,
    MingImageGenConfig,
)
from vllm_omni.transformers_utils.processors.ming import MingImageProcessor

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@dataclass
class _ConnectorOutput:
    hidden_states: list[torch.Tensor]


@pytest.mark.parametrize("is_npu", [False, True])
@pytest.mark.parametrize("use_2d_mask", [False, True], ids=["default", "2d-ones"])
def test_query_connector_mask_keeps_all_tokens_visible(monkeypatch, is_npu, use_2d_mask):
    monkeypatch.setattr(condition_encoder.current_omni_platform, "is_npu", lambda: is_npu)

    class Connector(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mask: torch.Tensor | None = None

        def forward(
            self,
            inputs_embeds: torch.Tensor,
            attention_mask: torch.Tensor,
            use_cache: bool,
            output_hidden_states: bool,
            return_dict: bool,
        ) -> _ConnectorOutput:
            assert not use_cache and output_hidden_states and return_dict
            self.mask = attention_mask
            return _ConnectorOutput(hidden_states=[inputs_embeds])

    encoder = condition_encoder.MingConditionEncoder(
        MingImageGenConfig(text_encoder_norm=False), normalize_output=False
    )
    encoder.connector = Connector()
    hidden = torch.randn(1, 3, 4, dtype=torch.bfloat16)
    attention_mask = torch.ones(hidden.shape[:2]) if use_2d_mask else None
    assert torch.equal(encoder(hidden, attention_mask=attention_mask), hidden)
    mask = encoder.connector.mask
    assert mask is not None
    assert mask.shape == (1, 1, 3, 3)
    assert mask.dtype == (torch.bool if is_npu else hidden.dtype)
    assert mask.all()
    if is_npu:
        effective_mask = mask if mask.dtype == torch.bool else torch.logical_not(mask.bool())
        assert effective_mask.all()


def test_config_selects_qwen25_vision_tower():
    config = BailingMM2Config(vision_config={"model_type": "qwen2_5_vit"}, llm_config={})

    assert type(config.vision_config).__name__ == "Qwen2_5_VLVisionConfig"


@pytest.mark.parametrize(
    ("transformer_config", "layered"),
    (
        (
            SimpleNamespace(
                _class_name="DiffusionTransformer",
                alignment_padding_mode="zero_masked",
                multi_frame_output=False,
            ),
            False,
        ),
        (
            SimpleNamespace(
                _class_name="DiffusionTransformer",
                alignment_padding_mode="learned",
                multi_frame_output=True,
            ),
            True,
        ),
    ),
)
def test_variant_config_without_model_index(transformer_config, layered):
    assert _validate_variant_config(None, transformer_config) is layered


def test_variant_config_rejects_mixed_semantics():
    with pytest.raises(ValueError, match="must use either"):
        _validate_variant_config(
            {"_class_name": "MingImageDiffusionPipeline"},
            SimpleNamespace(
                _class_name="DiffusionTransformer",
                alignment_padding_mode="learned",
                multi_frame_output=False,
            ),
        )


def test_layer_latent_frames_flatten_once_in_frame_major_order():
    latents = torch.arange(2 * 4 * 3 * 2 * 2).reshape(2, 4, 3, 2, 2)

    pipeline = MingImageDiffusionPipeline.__new__(MingImageDiffusionPipeline)
    flat = pipeline._flatten_latent_frames(latents)

    assert flat.shape == (6, 4, 2, 2)
    assert torch.equal(flat[0], latents[0, :, 0])
    assert torch.equal(flat[1], latents[1, :, 0])
    assert torch.equal(flat[2], latents[0, :, 1])


def test_layer_decode_preserves_composite_and_layer_order():
    pipeline = MingImageDiffusionPipeline.__new__(MingImageDiffusionPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.is_layer_decomposition = True
    pipeline._configure_output_frames(reference=object(), num_layers=6, is_dummy_run=False)
    frames = pipeline._num_frames_per_prompt
    latents = torch.arange(frames, dtype=torch.float32).reshape(1, 1, frames, 1, 1)

    class FakeVae(torch.nn.Module):
        dtype = torch.float32
        config = SimpleNamespace(scaling_factor=1.0, shift_factor=0.0)

        def decode(self, z, return_dict=False):
            assert z.shape == (frames, 1, 1, 1, 1)
            return (z.repeat(1, 4, 1, 1, 1),)

    pipeline.vae = FakeVae()
    decoded = pipeline._decode_latent_frames(latents)
    assert decoded.shape == (frames, 4, 1, 1)
    assert decoded[:, 0, 0, 0].tolist() == list(range(frames))


@pytest.mark.parametrize("profiled", [False, True])
def test_layer_forward_returns_decode_duration_only_when_profiled(monkeypatch, profiled):
    pipeline = MingImageDiffusionPipeline.__new__(MingImageDiffusionPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.device = torch.device("cpu")
    pipeline.od_config = SimpleNamespace(dtype=torch.float32)
    pipeline.default_num_inference_steps = 12
    pipeline.default_guidance_scale = 2.0
    pipeline.conditioning = lambda query, direct: (query, direct)
    pipeline.is_layer_decomposition = True
    pipeline._encode_reference = lambda *args: None
    if profiled:
        pipeline._profiler_lock = Lock()
        pipeline._stage_durations = {"diffuse": 1.0}
    pipeline.vae = torch.nn.Identity()

    def denoise(self, req):
        assert req.sampling_params.output_type == "latent"
        return DiffusionOutput(output=torch.zeros((1, 1, 2, 1, 1)), stage_durations={"diffuse": 1.0})

    def decode(latents):
        if profiled:
            pipeline._stage_durations["MingImageDiffusionPipeline.vae.decode"] = 0.5
        return torch.zeros((2, 4, 1, 1))

    monkeypatch.setattr(ZImagePipeline, "forward", denoise)
    pipeline._decode_latent_frames = decode
    request = DiffusionRequestBatch(
        requests=[
            OmniDiffusionRequest(
                prompt={
                    "extra": {
                        "query_hidden_states": torch.zeros(1, 1),
                        "direct_hidden_states": torch.zeros(1, 1),
                        "reference_image": object(),
                    }
                },
                sampling_params=OmniDiffusionSamplingParams(extra_args={"num_layers": 1}),
                request_id="layers",
            )
        ]
    )
    result = pipeline.forward(request)
    if profiled:
        assert result.stage_durations["MingImageDiffusionPipeline.vae.decode"] == 0.5
    else:
        assert result.stage_durations is None


@pytest.mark.parametrize(
    ("filename", "devices", "vae_parallel", "mode"),
    [
        ("ming_image_layer_tiled.yaml", "1", 1, "tile"),
        ("ming_image_layer_tile_parallel.yaml", "1,2", 2, "tile"),
        ("ming_image_layer_spatial_shard.yaml", "1,2", 2, "spatial_shard_height"),
        ("ming_image_layer_spatial_shard_width.yaml", "1,2", 2, "spatial_shard_width"),
    ],
)
def test_layer_vae_deploy_topology(filename, devices, vae_parallel, mode):
    path = Path(__file__).resolve().parents[4] / "vllm_omni" / "deploy" / filename
    load_deploy_config(path)
    config = yaml.safe_load(path.read_text())
    stage = next(stage for stage in config["stages"] if stage["stage_id"] == 1)
    assert stage["enforce_eager"] is True
    assert stage["devices"] == devices
    assert stage["vae_use_tiling"] is (mode == "tile")
    parallel = DiffusionParallelConfig(**stage.get("parallel_config", {}))
    assert parallel.vae_patch_parallel_size == vae_parallel
    assert parallel.vae_parallel_mode == mode
    group_size = (
        parallel.tensor_parallel_size * parallel.ulysses_degree * parallel.ring_degree * parallel.allgather_degree
    )
    assert len(stage["devices"].split(",")) == group_size == parallel.vae_patch_parallel_size


def test_layer_pipeline_allows_missing_reference_only_for_dummy_run():
    pipeline = MingImageDiffusionPipeline.__new__(MingImageDiffusionPipeline)
    pipeline.is_layer_decomposition = True
    pipeline._configure_output_frames(
        reference=None,
        num_layers=1,
        is_dummy_run=True,
    )
    assert pipeline._num_frames_per_prompt == 2

    with pytest.raises(ValueError, match="requires a reference image"):
        pipeline._configure_output_frames(
            reference=None,
            num_layers=1,
            is_dummy_run=False,
        )


def test_pipeline_rejects_multiple_outputs_per_prompt():
    pipeline = MingImageDiffusionPipeline.__new__(MingImageDiffusionPipeline)
    request = DiffusionRequestBatch(
        requests=[
            OmniDiffusionRequest(
                prompt="test",
                sampling_params=OmniDiffusionSamplingParams(num_outputs_per_prompt=2),
                request_id="test-request",
            )
        ]
    )

    with pytest.raises(ValueError, match="num_outputs_per_prompt=1 only, got 2"):
        pipeline.forward(request)


@pytest.mark.parametrize(
    ("guidance_scale", "ming_expected", "z_image_expected"),
    ((0.0, False, False), (1.0, False, True), (1.0001, True, True), (2.0, True, True)),
)
def test_ming_cfg_is_only_enabled_above_one(guidance_scale, ming_expected, z_image_expected):
    # Ming-Image follows the vendor threshold; the shared Z-Image base keeps diffusers semantics.
    ming_pipeline = MingImageDiffusionPipeline.__new__(MingImageDiffusionPipeline)
    ming_pipeline._guidance_scale = guidance_scale
    z_image_pipeline = ZImagePipeline.__new__(ZImagePipeline)
    z_image_pipeline._guidance_scale = guidance_scale

    assert ming_pipeline.do_classifier_free_guidance is ming_expected
    assert z_image_pipeline.do_classifier_free_guidance is z_image_expected


def _source_output(prefix_len: int = 4):
    prompt_ids = [11] * prefix_len + [157158] + [157157] * 256 + [157159]
    length = len(prompt_ids)
    multimodal = {
        "final_hidden_states": torch.arange(length * 2048).view(length, 2048),
    }
    for layer in (5, 12, 20):
        multimodal[f"hidden_states_{layer}"] = torch.full((length, 2048), layer)
    return SimpleNamespace(
        prompt_token_ids=prompt_ids,
        outputs=[SimpleNamespace(multimodal_output=multimodal)],
    )


@pytest.mark.parametrize(("extra_args", "num_layers"), (({}, 1), ({"num_layers": 1}, 1), ({"num_layers": 3}, 3)))
def test_bridge_extracts_query_and_direct_conditions(extra_args, num_layers):
    result = thinker2image(
        [_source_output()],
        prompt={"multi_modal_data": {"img2img": "reference"}},
        sampling_params=SimpleNamespace(extra_args=extra_args),
    )

    extra = result[0]["extra"]
    assert extra["query_hidden_states"].shape == (256, 2048)
    assert extra["direct_hidden_states"].shape == (4, 6144)
    assert extra["reference_image"] == "reference"
    assert extra["num_layers"] == num_layers
    assert set(extra["direct_hidden_states"][:, :2048].unique().tolist()) == {5}


@pytest.mark.parametrize("num_layers", ("abc", "2", None, 2.7, 2.0, True, False, 0, -1, [], {}))
def test_bridge_rejects_invalid_num_layers_before_extracting_conditions(num_layers, monkeypatch):
    def unexpected_extract(_source_output):
        pytest.fail("Invalid num_layers must be rejected before extracting conditions")

    monkeypatch.setattr(
        "vllm_omni.model_executor.stage_input_processors.ming_image._extract_conditions",
        unexpected_extract,
    )

    with pytest.raises(OmniClientError, match="num_layers must be a positive integer") as exc_info:
        thinker2image(
            [SimpleNamespace()],
            sampling_params=SimpleNamespace(extra_args={"num_layers": num_layers}),
        )

    assert exc_info.value.status_code == 400


def test_bridge_rejects_text_negative_condition():
    with pytest.raises(OmniClientError, match="does not accept negative_prompt"):
        thinker2image(
            [_source_output()],
            prompt={"negative_prompt": "bad"},
            sampling_params=SimpleNamespace(extra_args={}),
        )


def test_image_generation_template_matches_upstream_layout():
    processor = MingImageProcessor.__new__(MingImageProcessor)
    processor.tokenizer = SimpleNamespace(eos_token="<eos>")

    text = processor._apply_image_generation_template("draw a cabin")
    assert text == (
        "<role>SYSTEM</role>你是一个友好的AI助手。\n\ndetailed thinking off"
        "<eos><role>HUMAN</role>draw a cabin"
        "<eos><role>ASSISTANT</role>"
    )
    assert processor._apply_image_generation_template(text) == text
    assert "<role>HUMAN</role><IMAGE>edit this image<eos>" in processor._apply_image_generation_template(
        "edit this image",
        has_reference_image=True,
    )


@pytest.mark.parametrize(
    ("mm_data", "expected_images"),
    [
        ({"img2img": "ref"}, ["ref"]),
        ({"image": ["a"], "img2img": "ref"}, ["a", "ref"]),
        ({"image": "a", "img2img": ["ref"]}, ["a", "ref"]),
    ],
)
def test_data_parser_moves_img2img_into_image_in_callers_dict(
    monkeypatch: pytest.MonkeyPatch, mm_data, expected_images
):
    """vLLM validates the request's multi_modal_data keys against the parsed items.

    The parser must rename ``img2img`` in the caller's dict (as the Ming-flash-omni
    thinker parser does); renaming a copy leaves ``img2img`` with no parsed items
    and /v1/images/edits fails multi_modal_uuids validation.
    """
    from vllm.multimodal.parse import MultiModalDataParser

    monkeypatch.setattr(MultiModalDataParser, "parse_mm_data", lambda self, mm_data: None)

    _MingImageDataParser.parse_mm_data(object.__new__(_MingImageDataParser), mm_data)

    assert mm_data == {"image": expected_images}


def test_multimodal_processor_applies_generation_template(monkeypatch: pytest.MonkeyPatch):
    template_calls = []

    def _format(prompt, *, has_reference_image):
        template_calls.append((prompt, has_reference_image))
        return "formatted prompt"

    tokenizer = SimpleNamespace(
        decode=lambda token_ids, **kwargs: "edit this image",
        encode=lambda text, **kwargs: [101, 102],
    )
    processor = MingImageMultiModalProcessor.__new__(MingImageMultiModalProcessor)
    processor.info = SimpleNamespace(
        get_tokenizer=lambda: tokenizer,
        get_hf_processor=lambda: SimpleNamespace(_apply_image_generation_template=_format),
    )
    captured = {}

    def _parent_apply(_self, inputs, timing_ctx):
        captured["inputs"] = inputs
        return "processed"

    monkeypatch.setattr(MingFlashOmniThinkerMultiModalProcessor, "apply", _parent_apply)
    inputs = ProcessorInputs(
        prompt=[11, 12],
        mm_data_items=None,
        hf_processor_mm_kwargs={"modalities": ["img2img"]},
    )

    assert processor.apply(inputs, None) == "processed"
    assert template_calls == [("edit this image", True)]
    assert captured["inputs"].prompt == [101, 102]
    assert captured["inputs"].hf_processor_mm_kwargs["modalities"] == ["image"]


@pytest.mark.parametrize(
    ("pipeline_config", "expected_class_name"),
    ((MING_IMAGE_PIPELINE, "MingImageDiffusionPipeline"), (None, None)),
)
def test_engine_od_config_falls_back_to_registered_pipeline_class(monkeypatch, pipeline_config, expected_class_name):
    # Ming-Image ships neither a root config.json nor model_index.json for now,
    # so class-name resolution returns None; serving must still find the extras (e.g. num_layers).
    monkeypatch.setattr("vllm_omni.diffusion.data.resolve_model_class_name", lambda model, **kwargs: None)
    engine = object.__new__(AsyncOmniEngine)
    engine.model = "inclusionAI/Ming-Image-0.1-Design-Layer"
    engine.pipeline_config = pipeline_config
    engine._diffusion_od_config_view = None

    od_config = engine.get_diffusion_od_config()

    assert od_config.model_class_name == expected_class_name
    assert ("num_layers" in get_extra_body_params(od_config.model_class_name)) is (expected_class_name is not None)
    assert engine.get_diffusion_od_config() is od_config


def test_two_stage_topology_and_request_metadata():
    assert MING_IMAGE_PIPELINE.model_type == "ming_image"
    assert [stage.model_stage for stage in MING_IMAGE_PIPELINE.stages] == ["mllm", "dit"]
    assert MING_IMAGE_PIPELINE.diffusers_class_name == "MingImageDiffusionPipeline"
    assert MING_IMAGE_PIPELINE.diffusers_class_aliases == ("MingImageLayeredDiffusionPipeline",)
    assert MING_IMAGE_PIPELINE.stages[0].model_subdir == "mllm"
    assert MING_IMAGE_PIPELINE.stages[0].model_path_resolver.endswith(".resolve_ming_image_model_root")
    assert MING_IMAGE_PIPELINE.stages[1].model_arch == "MingImageDiffusionPipeline"
    assert MING_IMAGE_PIPELINE.hf_architectures == ("MingImageForConditionalGeneration",)
    for class_name in MING_IMAGE_PIPELINE.diffusers_class_aliases + (MING_IMAGE_PIPELINE.diffusers_class_name,):
        assert "num_layers" in get_extra_body_params(class_name)
        assert "steps" not in get_extra_body_params(class_name)
        assert "cfg" not in get_extra_body_params(class_name)
        assert should_init_extra_args_for_non_diffusion_stages(class_name)


def test_stage1_compile_uses_configured_dynamic_regional_cuda_graph(monkeypatch):
    pipeline = MingImageDiffusionPipeline.__new__(MingImageDiffusionPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.od_config = SimpleNamespace(
        diffusion_compile_granularity="regional",
        diffusion_compile_dynamic=True,
    )
    pipeline.transformer = torch.nn.Identity()
    captured = {}

    def _regionally_compile(model, **kwargs):
        captured.update(kwargs)
        return model

    monkeypatch.setattr(
        "vllm_omni.diffusion.models.ming_image.pipeline.regionally_compile",
        _regionally_compile,
    )

    pipeline.setup_compile()

    assert captured == {
        "mode": "reduce-overhead",
        "fullgraph": True,
        "dynamic": True,
    }
    assert pipeline._uses_cudagraph_trees


def test_npu_deploy_overlay_enforces_eager_and_skips_stage1_compile(monkeypatch):
    deploy_path = Path(vllm_omni.__file__).resolve().parent / "deploy" / "ming_image.yaml"
    monkeypatch.setattr(current_omni_platform, "device_name", "npu")
    stages = merge_pipeline_deploy(MING_IMAGE_PIPELINE, load_deploy_config(deploy_path))

    assert stages[0].yaml_engine_args["enforce_eager"] is True
    assert stages[0].yaml_engine_args["gpu_memory_utilization"] == 0.80
    assert stages[1].yaml_engine_args["enforce_eager"] is True
    assert stages[1].yaml_engine_args["diffusion_compile_dynamic"] is False
    assert stages[1].yaml_engine_args["diffusion_attention_config"] == {"default": {"backend": "TORCH_SDPA"}}

    pipeline = MingImageDiffusionPipeline.__new__(MingImageDiffusionPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline._uses_cudagraph_trees = False
    compile_calls = 0

    def _fail_setup_compile() -> None:
        nonlocal compile_calls
        compile_calls += 1

    monkeypatch.setattr(pipeline, "setup_compile", _fail_setup_compile)

    class _FakeLoader:
        def __init__(self, _load_config: object, od_config: OmniDiffusionConfig) -> None:
            self.od_config = od_config

        def load_model(
            self,
            load_device: str,
            load_format: str,
            custom_pipeline_name: str | None,
            device: torch.device,
            weight_sharing_backend: object,
        ) -> MingImageDiffusionPipeline:
            del load_device, load_format, custom_pipeline_name, device, weight_sharing_backend
            return pipeline

    class _FakeProfiler:
        consumed_memory = 0

        def __enter__(self) -> "_FakeProfiler":
            return self

        def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
            del exc_type, exc, tb

    def _noop_init_runtime(vllm_config: object, od_config: object, device: object) -> None:
        del vllm_config, od_config, device

    def _noop_offload(
        config: object,
        loaded_pipeline: MingImageDiffusionPipeline,
        device: object,
    ) -> tuple[MingImageDiffusionPipeline, None]:
        del config, device
        return loaded_pipeline, None

    def _noop_cache(cache_backend: object, cache_config: object) -> None:
        del cache_backend, cache_config

    runner = object.__new__(DiffusionModelRunner)
    runner.vllm_config = None
    runner.od_config = OmniDiffusionConfig(
        model="org/model",
        model_class_name="MingImageDiffusionPipeline",
        enforce_eager=stages[1].yaml_engine_args["enforce_eager"],
        diffusion_compile_granularity=stages[1].yaml_engine_args["diffusion_compile_granularity"],
        diffusion_compile_dynamic=stages[1].yaml_engine_args["diffusion_compile_dynamic"],
    )
    runner.device = torch.device("cpu")
    runner.cache_backend = None
    runner.offload_backend = None

    monkeypatch.setattr(model_runner_module, "DiffusersPipelineLoader", _FakeLoader)
    monkeypatch.setattr(model_runner_module, "DeviceMemoryProfiler", _FakeProfiler)
    monkeypatch.setattr(
        model_runner_module.current_omni_platform,
        "init_diffusion_model_runner_runtime",
        _noop_init_runtime,
    )
    monkeypatch.setattr(model_runner_module.current_omni_platform, "supports_torch_inductor", lambda: True)
    monkeypatch.setattr(model_runner_module, "enable_offload_backend", _noop_offload)
    monkeypatch.setattr(model_runner_module, "get_cache_backend", _noop_cache)
    monkeypatch.setattr(model_runner_module.InteractionCoordinator, "build", lambda _p, _c: None)

    DiffusionModelRunner.load_model(runner)

    assert compile_calls == 0
    assert pipeline._uses_cudagraph_trees is False
    assert runner.pipeline is pipeline


@pytest.mark.parametrize(
    "model_class_name",
    ["MingImageDiffusionPipeline", "MingImageLayeredDiffusionPipeline"],
)
@pytest.mark.parametrize(
    "root_config",
    [None, {"architectures": ["BailingMM2NativeForConditionalGeneration"], "model_type": "bailingmm_moe_v2_lite"}],
)
def test_explicit_pipeline_loads_component_config_without_model_index(monkeypatch, model_class_name, root_config):
    transformer_config = {
        "_class_name": "DiffusionTransformer",
        "alignment_padding_mode": "zero_masked",
        "multi_frame_output": False,
    }

    def _get_hf_file_to_dict(filename, model, revision=None):
        del model, revision
        if filename == "transformer/config.json":
            return transformer_config
        return root_config if filename == "config.json" else None

    monkeypatch.setattr(
        "vllm_omni.diffusion.utils.hf_utils.get_diffusion_model_index",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        "vllm.transformers_utils.config.get_hf_file_to_dict",
        _get_hf_file_to_dict,
    )

    config = OmniDiffusionConfig(
        model="org/model",
        model_class_name=model_class_name,
    )
    config.enrich_config()

    assert config.model_class_name == model_class_name
    assert config.tf_model_config.alignment_padding_mode == "zero_masked"
    assert config.tf_model_config.multi_frame_output is False


def test_checkpoint_resolver_downloads_mllm_and_sibling_mlp(monkeypatch):
    captured = {}

    def _download(**kwargs):
        captured.update(kwargs)
        return "/cache/model"

    monkeypatch.setattr(checkpoint, "download_weights_from_hf_specific", _download)

    assert checkpoint.resolve_ming_image_model_root("org/model", "rev", None) == "/cache/model"
    assert captured["allow_patterns"] == ["mllm/**", "mlp/**"]
    assert captured["revision"] == "rev"
    assert captured["require_all"] is True


def test_compute_logits_accepts_vllm_v1_signature():
    class _LanguageModel(torch.nn.Module):
        def compute_logits(self, hidden_states, sampling_metadata):
            assert sampling_metadata is None
            return hidden_states + 1

    model = MingImageForConditionalGeneration.__new__(MingImageForConditionalGeneration)
    torch.nn.Module.__init__(model)
    model.language_model = _LanguageModel()

    hidden_states = torch.zeros(2, 3)
    assert torch.equal(model.compute_logits(hidden_states), hidden_states + 1)


def test_embedding_only_run_uses_empty_modality_masks():
    model = MingImageForConditionalGeneration.__new__(MingImageForConditionalGeneration)
    torch.nn.Module.__init__(model)
    image_mask, audio_mask = model._compute_modality_masks(None, torch.empty(7, 2048))

    assert image_mask.shape == (7,)
    assert not image_mask.any()
    assert torch.equal(audio_mask, image_mask)


def test_mllm_reports_root_mlp_query_tokens_as_loaded(monkeypatch):
    model = MingImageForConditionalGeneration.__new__(MingImageForConditionalGeneration)
    torch.nn.Module.__init__(model)
    model.query_tokens_dict = torch.nn.ParameterDict({"16x16": torch.nn.Parameter(torch.empty(1), requires_grad=False)})
    monkeypatch.setattr(
        MingFlashOmniThinkerForConditionalGeneration,
        "load_weights",
        lambda self, weights: {"language_model.weight"},
    )

    assert model.load_weights([]) == {
        "language_model.weight",
        "query_tokens_dict.16x16",
    }
